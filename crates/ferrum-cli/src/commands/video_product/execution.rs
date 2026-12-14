use super::{
    directory::{self, Usage},
    VideoProductError, VideoReferencePath, VideoRunRequest, VideoSource,
};
use anyhow::{ensure, Context, Result};
use ferrum_engine::video_generation::{
    VideoGenerationRequest, VideoOutputPlan, VideoReference, VideoReferenceKind,
    VideoRequestPreflight, VideoServiceRun,
};
use ferrum_models::image_input::ImageInputLimits;
use ferrum_runtime::{HostMemoryAccount, HostMemoryClass};
use std::{
    fs::{File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::Arc,
};

fn reference_files(
    paths: &[VideoReferencePath],
    limits: ferrum_engine::video_generation::VideoReferenceLimits,
) -> Result<Vec<(VideoReferenceKind, File, usize)>> {
    limits.validate_kinds(paths.iter().map(|p| p.kind))?;
    let mut files = Vec::with_capacity(paths.len());
    let mut total = 0usize;
    for path in paths {
        let (file, length) = open_reference(&path.path)?;
        total = total
            .checked_add(length)
            .context("reference byte total overflow")?;
        ensure!(
            total <= ImageInputLimits::DEFAULT_MAXIMUM_ENCODED_BYTES,
            "ordered video references exceed the total ingress byte limit"
        );
        files.push((path.kind, file, length));
    }
    Ok(files)
}

fn open_reference(path: &Path) -> Result<(File, usize)> {
    let file = File::open(path).context("open video media reference")?;
    let metadata = file.metadata()?;
    let length =
        usize::try_from(metadata.len()).context("reference length exceeds address space")?;
    ensure!(
        metadata.is_file()
            && (1..=ImageInputLimits::DEFAULT_MAXIMUM_ENCODED_BYTES).contains(&length),
        "video reference must be a nonempty regular file within the ingress byte limit"
    );
    Ok((file, length))
}

fn read_reference(
    host: &HostMemoryAccount,
    kind: VideoReferenceKind,
    mut file: File,
    length: usize,
) -> Result<VideoReference> {
    let mut bytes = host.allocate_zeroed(HostMemoryClass::InputPreprocess, length)?;
    file.read_exact(bytes.as_mut())?;
    let mut extra = [0u8];
    ensure!(
        file.read(&mut extra)? == 0,
        "video reference changed length during read"
    );
    let bytes = bytes.freeze();
    match kind {
        VideoReferenceKind::Image => {
            ferrum_models::image_input::ManagedRgba8Image::decode_video_reference(
                host,
                &bytes,
                ImageInputLimits::default(),
            )?;
        }
        VideoReferenceKind::Audio => {
            ferrum_models::audio_input::WaveAudioPlan::parse(
                bytes.clone(),
                ferrum_models::audio_input::AudioInputLimits::default(),
            )?;
        }
        // The shared conditioner probes video metadata once while planning;
        // decoded frames are allocated only after request Host admission.
        VideoReferenceKind::Video => {}
    }
    Ok(VideoReference::from_encoded(kind, bytes))
}

pub(super) async fn run(request: VideoRunRequest<VideoSource>) -> Result<(), VideoProductError> {
    let mut document = request.config.document(Usage::Run)?;
    let limits = document.product()?.service.ingress();
    if let Some(motion) = &request.motion_control {
        motion
            .validate(limits.supports_motion_control, limits.maximum_prompt_bytes)
            .map_err(anyhow::Error::from)?;
    }
    let files = reference_files(&request.references, limits.references)?;
    ensure_destination(&request.destination)?;
    request.config.prepare(&mut document)?;
    let config = document.product()?;
    let service_config = config.service;
    let output = config.output.prepare(config.audio_profiles).await?;
    let staging = match &request.config {
        VideoSource::ExplicitConfig(_) => {
            config.output.directory.join(directory::REFERENCE_DIRECTORY)
        }
        _ => config.output.directory.clone(),
    };
    let input = config.input.prepare(staging, &output.encoder.ffmpeg)?;
    super::media::check_run_input(
        files.iter().map(|(kind, _, _)| *kind),
        &input.config().ffmpeg,
        &input.config().ffprobe,
    )
    .await?;
    let pipeline = document.open(input)?;
    let references = files
        .into_iter()
        .map(|(kind, file, length)| read_reference(pipeline.host_account(), kind, file, length))
        .collect::<Result<Vec<_>>>()?;
    let motion_control = request
        .motion_control
        .map(|motion| {
            motion.try_map_anchor(|path| -> Result<_> {
                let (file, len) = open_reference(&path)?;
                let anchor = read_reference(
                    pipeline.host_account(),
                    VideoReferenceKind::Image,
                    file,
                    len,
                )?;
                Ok(anchor.bytes().clone())
            })
        })
        .transpose()?;
    let input = VideoGenerationRequest {
        motion_control,
        parameters: request
            .geometry
            .resolve(config.defaults, request.prompt, request.seed),
        references,
    };
    let spec = (pipeline.output_spec_resolver())(&input)?;
    let plan = VideoOutputPlan::new(spec, output.encoder, output.spool, &output.budget)
        .map_err(anyhow::Error::from)?;
    let started = std::time::Instant::now();
    let service = pipeline
        .into_service(service_config)
        .map_err(anyhow::Error::from)?;
    let job = service.try_submit(input, plan);
    let result = match job {
        Ok(job) => {
            let cancellation = job.cancellation_handle();
            let result = job.wait();
            tokio::pin!(result);
            tokio::select! {
                result = &mut result => result,
                _ = crate::commands::serve::serve_shutdown_signal() => {
                    cancellation.cancel();
                    // Keep observing the original job through native fences
                    // and codec kill/reap, even after a terminal signal.
                    result.await
                }
            }
        }
        Err(error) => Err(ferrum_engine::video_generation::VideoJobError::Generation(
            error,
        )),
    };
    let shutdown = match service.shutdown().await {
        Ok(shutdown) => shutdown,
        Err(error) => {
            return Err(VideoProductError::retain(
                "video worker shutdown failed",
                (error, result, service),
            ))
        }
    };
    let run = VideoServiceRun { result, shutdown };
    if run.shutdown.has_failure() {
        return Err(VideoProductError::retain(
            "video worker retirement failed",
            run,
        ));
    }
    let result = match run.result {
        Ok(result) => result,
        Err(error) => return Err(VideoProductError::retain_error("video generation", error)),
    };
    let receipt = result.artifact.receipt();
    let mut reader = result
        .artifact
        .open()
        .map_err(|e| VideoProductError::retain_error("open completed video", e))?;
    publish(&mut reader, &request.destination)?;
    println!(
        "{}",
        serde_json::json!({
            "model": config.model,
            "request_id": result.correlation.request_id,
            "seed": result.seed,
            "output": request.destination,
            "width": spec.width, "height": spec.height, "frames": spec.frames,
            "fps": {"numerator": spec.fps_numerator, "denominator": spec.fps_denominator},
            "audio_sample_rate": spec.audio.map(|track| track.sample_rate),
            "audio_sample_frames": spec.audio.map(|track| track.sample_frames),
            "container_profile": receipt.container_profile,
            "request_seconds": started.elapsed().as_secs_f64(),
        })
    );
    Ok(())
}

fn ensure_destination(path: &Path) -> Result<()> {
    ensure!(!path.try_exists()?, "video destination already exists");
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    ensure!(
        parent.is_dir(),
        "video destination parent is not a directory"
    );
    Ok(())
}

/// Same-directory publication keeps partial bytes out of the destination and
/// never replaces a file created by another process after the preflight check.
fn publish(reader: &mut impl Read, destination: &Path) -> Result<()> {
    let parent = destination
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let temporary = parent.join(format!(".ferrum-video-{}.partial", uuid::Uuid::new_v4()));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let _cleanup = Cleanup(temporary.clone());
    std::io::copy(reader, &mut file)?;
    file.flush()?;
    drop(file);
    std::fs::hard_link(&temporary, destination)
        .context("publish video without replacing an existing destination")?;
    Ok(())
}

pub(super) async fn serve(
    source: VideoSource,
    host: String,
    port: u16,
    aliases: Vec<String>,
    api_key: Option<ferrum_server::ApiKey>,
    storage: Option<ferrum_server::storage::S3ObjectStore>,
) -> Result<(), VideoProductError> {
    use ferrum_server::{
        axum_server::AppState, AxumServer, BoundHttpListener, ServerConfig, VideoHttpConfig,
        VideoHttpService, VideoOutputPlanResolver, VideoPlanError,
    };
    if let Some(key) = &api_key {
        key.validate().map_err(anyhow::Error::from)?;
    }
    let mut document = source.document(Usage::Serve)?;
    source.prepare(&mut document)?;
    let config = document.product()?;
    ensure_aliases(&aliases)?;
    let model = aliases
        .into_iter()
        .next()
        .unwrap_or_else(|| config.model.to_owned());
    ferrum_server::ServedModelRegistry::try_new(
        model.clone(),
        ferrum_server::ServedModelKind::VideoGeneration,
        vec![model.clone()],
        vec![],
    )
    .map_err(anyhow::Error::from)?;
    let service_config = config.service;
    let output = config.output.prepare(config.audio_profiles).await?;
    let maximum_body_bytes = ImageInputLimits::DEFAULT_MAXIMUM_ENCODED_BYTES
        .checked_mul(4)
        .and_then(|n| n.checked_div(3))
        .and_then(|n| n.checked_add(config.serving.maximum_prompt_bytes))
        .and_then(|n| n.checked_add(64 << 10))
        .context("video body limit overflow")?;
    let listener = BoundHttpListener::bind(&host, port)
        .await
        .map_err(anyhow::Error::from)?;
    let input = config.input.prepare(
        config.output.directory.join(directory::REFERENCE_DIRECTORY),
        &output.encoder.ffmpeg,
    )?;
    let tools =
        directory::check_service_tools(&document, &input.config().ffmpeg, &input.config().ffprobe)
            .await?;
    let pipeline = document.open(input)?;
    // Multipart and remote requests are accepted asynchronously after the
    // static preflight. Inline requests go straight to the output planner.
    let preflight: VideoRequestPreflight = {
        let geometry = pipeline.request_preflight();
        let tools = tools.clone();
        Arc::new(move |parameters, motion, kinds| {
            tools.check_http_input(kinds.iter().copied())?;
            geometry(parameters, motion, kinds)
        })
    };
    let geometry = pipeline.output_spec_resolver();
    let resolve: VideoOutputPlanResolver = Arc::new(move |parameters| {
        tools
            .check_http_input(parameters.references.iter().map(VideoReference::kind))
            .map_err(|error| VideoPlanError::Invalid(error.to_string()))?;
        let spec = geometry(parameters).map_err(|e| VideoPlanError::Invalid(e.to_string()))?;
        Ok(VideoOutputPlan::new(
            spec,
            output.encoder.clone(),
            output.spool.clone(),
            &output.budget,
        )?)
    });
    let service = Arc::new(
        pipeline
            .into_service(service_config)
            .map_err(anyhow::Error::from)?,
    );
    let videos = match VideoHttpService::new(
        model,
        service.clone(),
        VideoHttpConfig {
            maximum_jobs: config.output.maximum_jobs,
            job_directory: config.output.directory.join(directory::JOB_DIRECTORY),
            retention: ferrum_server::VideoJobRetention {
                maximum_jobs: config.output.maximum_retained_jobs,
                maximum_bytes: config.output.maximum_retained_bytes,
                ttl: std::time::Duration::from_secs(config.output.retention_seconds),
            },
            maximum_body_bytes,
            reference_download_concurrency: config.serving.reference_download_concurrency,
            upload_idle_timeout: std::time::Duration::from_secs(
                config.serving.upload_idle_timeout_seconds,
            ),
            upload_timeout: std::time::Duration::from_secs(config.serving.upload_timeout_seconds),
            maximum_prompt_bytes: config.serving.maximum_prompt_bytes,
            references: service_config.ingress().references,
            geometry_defaults: config.defaults,
            supports_motion_control: service_config.ingress().supports_motion_control,
            image_limits: ImageInputLimits::default(),
            audio_limits: ferrum_models::audio_input::AudioInputLimits::default(),
            maximum_readers: 4,
            read_buffer_bytes: 64 << 10,
        },
        resolve,
    )
    .map(|service| service.with_request_preflight(preflight))
    .and_then(|service| match storage {
        Some(store) => service.with_s3(store),
        None => Ok(service),
    }) {
        Ok(videos) => videos,
        Err(error) => {
            let shutdown = service.shutdown().await;
            return Err(VideoProductError::retain(
                format!(
                    "video HTTP initialization failed for {}: {error:#}",
                    config.output.directory.display()
                ),
                (error, service, shutdown),
            ));
        }
    };
    let server = Arc::new(AxumServer::from_state(
        AppState::default().with_videos(videos.clone()),
    ));
    let server_config = ServerConfig {
        api_key,
        host,
        port,
        ..Default::default()
    };
    tracing::info!(scheduler=?service_config.service(), model=videos.model_name(),
        "video service uses the shared iterative worker");
    let mut task = {
        let server = server.clone();
        tokio::spawn(async move {
            server
                .start_with_listener(&server_config, listener, |_| {})
                .await
        })
    };
    let joined = tokio::select! {
        joined = &mut task => Some(joined),
        _ = crate::commands::serve::serve_shutdown_signal() => None,
    };
    let stop = server.finish_stop().await;
    let joined = match joined {
        Some(joined) => joined,
        None => task.await,
    };
    let shutdown = videos.take_shutdown().await;
    let start = joined
        .map_err(anyhow::Error::from)
        .and_then(|r| r.map_err(anyhow::Error::from));
    if start.is_err() || stop.is_err() || shutdown.as_ref().is_some_and(|s| s.has_failure()) {
        return Err(VideoProductError::retain(
            "video HTTP or worker shutdown failed",
            (start, stop, videos, shutdown),
        ));
    }
    Ok(())
}

fn ensure_aliases(aliases: &[String]) -> Result<()> {
    ensure!(
        aliases.len() <= 1 && aliases.first().is_none_or(|name| !name.trim().is_empty()),
        "video serve accepts at most one nonempty --served-model-name"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrum_runtime::{HostMemoryClassLimits, HostMemoryLimits};
    use std::io::Seek;

    #[tokio::test]
    async fn missing_visual_reference_and_existing_destination_fail_before_backend_setup() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("preset.json");
        std::fs::write(
            &path,
            serde_json::json!({
                "preset": "rtx5090_ref2va_v1",
                "model_directory": dir.path(),
                "output_directory": dir.path().join("store"),
            })
            .to_string(),
        )
        .unwrap();
        let request = |references| VideoRunRequest {
            config: VideoSource::ExplicitConfig(path.clone()),
            prompt: "turn".to_owned(),
            motion_control: None,
            seed: 0,
            geometry: Default::default(),
            references,
            destination: path.clone(),
        };
        let error = run(request(vec![])).await.unwrap_err();
        assert!(error.to_string().contains("visual reference"));
        let reference = VideoReferencePath {
            kind: VideoReferenceKind::Image,
            path: path.clone(),
        };
        let error = run(request(vec![reference])).await.unwrap_err();
        assert!(error.to_string().contains("destination already exists"));
        assert!(!dir.path().join("store").exists());
    }

    #[test]
    fn cli_accepts_webp_reference_and_preserves_its_encoded_backing() {
        // A lossless WebP of a solid red 2×2 image.
        let encoded =
            b"RIFF\x1c\0\0\0WEBPVP8L\x0f\0\0\0/\x01@\0\0\x07\x10\xfd\x8f\xfe\x07\"\xa2\xff\x01\0";
        let limit = 128 << 20;
        let host = HostMemoryAccount::new(
            HostMemoryLimits::new(
                limit,
                HostMemoryClassLimits {
                    input_preprocess_bytes: limit,
                    transfer_staging_bytes: 0,
                    output_bytes: 0,
                    weight_backing_bytes: 0,
                },
            )
            .unwrap(),
        );
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(encoded).unwrap();
        file.rewind().unwrap();
        let reference =
            read_reference(&host, VideoReferenceKind::Image, file, encoded.len()).unwrap();
        assert_eq!(reference.bytes().bytes(), encoded);
        assert_eq!(host.usage().unwrap().allocated_bytes(), encoded.len());
        drop(reference);
        assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    }
}
