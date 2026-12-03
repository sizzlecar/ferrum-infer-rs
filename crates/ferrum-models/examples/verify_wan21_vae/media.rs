use anyhow::{ensure, Context, Result};
use ferrum_execution::component::ComponentInitializationConfig;
use ferrum_models::{
    image_input::{ImageInputLimits, ManagedRgba8Image},
    video_input::{VideoInputCodec, VideoInputCodecConfig, VideoSegmentRequest},
    wan::vae::{WanVaeCheckpoint, WanVaeConfig, WanVaeExecution, WanVaeFrame, WanVaeRunReport},
};
use ferrum_runtime::{DeviceRuntime, HostMemoryClass};
use std::{
    fs::File,
    io::Read,
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
    time::Duration,
};

/// Feed the original encoded PNG or driving MP4 through the product's real
/// RGBA decoder, center/area fit and bounded temporal VAE executor.
pub(super) fn encode<R: DeviceRuntime>(
    path: &Path,
    engine: &WanVaeExecution<'_, R>,
    config: &WanVaeConfig,
    weights: &WanVaeCheckpoint<'_>,
    init: &ComponentInitializationConfig,
    mu: &mut [f32],
) -> Result<WanVaeRunReport> {
    let limits = ImageInputLimits::default();
    let mut source = File::open(path)?;
    let size = usize::try_from(source.metadata()?.len())?;
    ensure!(
        size > 0 && size <= limits.maximum_encoded_bytes(),
        "invalid encoded media length"
    );
    let mut bytes = engine
        .host
        .allocate_zeroed(HostMemoryClass::InputPreprocess, size)?;
    source.read_exact(bytes.as_mut())?;
    let bytes = bytes.freeze();
    let frames = usize::try_from(config.input_dims()[0])?;
    if bytes.bytes().starts_with(b"\x89PNG\r\n\x1a\n") {
        ensure!(frames == 1, "PNG selects a single reference frame");
        let image = ManagedRgba8Image::decode_png(engine.host, &bytes, limits)?;
        return engine.encode_media(
            config,
            weights,
            init,
            |_| Ok(WanVaeFrame::Image(image.clone())),
            mu,
        );
    }
    fn binary(name: &str) -> Result<PathBuf> {
        std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default())
            .map(|dir| dir.join(name))
            .find(|path| path.is_file())
            .with_context(|| format!("cannot locate {name}"))?
            .canonicalize()
            .map_err(Into::into)
    }
    let dir = tempfile::tempdir()?;
    let codec = VideoInputCodec::new(VideoInputCodecConfig {
        ffmpeg: binary("ffmpeg")?,
        ffprobe: binary("ffprobe")?,
        staging_directory: dir.path().canonicalize()?,
        threads: 2,
        timeout: Duration::from_secs(900),
        maximum_duration: Duration::from_secs(16),
        maximum_source_duration: Duration::from_secs(900),
        maximum_encoded_bytes: limits.maximum_encoded_bytes(),
        maximum_metadata_bytes: 64 << 10,
        maximum_stderr_bytes: 16 << 10,
        maximum_source_frames: 8192,
        image: limits,
    })?;
    let cancelled = AtomicBool::new(false);
    let plan = codec.inspect_segment(
        bytes,
        VideoSegmentRequest {
            source_frame_offset: 0,
            overlap_source_frames: 0,
            output_fps: 24,
            output_frames: u32::try_from(frames)?,
            trim_output_frames: 0,
        },
        &cancelled,
    )?;
    plan.with_source_color_frames(frames, engine.host, &cancelled, |reader| {
        engine.encode_media(
            config,
            weights,
            init,
            |t| Ok(reader.read_color(t)?.into()),
            mu,
        )
    })
}
