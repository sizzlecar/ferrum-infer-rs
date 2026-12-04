use super::super::media_url;
use super::registry::{PreparationError, PreparationStage};
use super::*;
mod multipart;
use axum::{extract::Request, http::header};
use base64::{engine::general_purpose::STANDARD, Engine};
use ferrum_engine::video_generation::{
    VideoGenerationParameters, VideoGenerationRequest, VideoMotionControl, VideoReference,
    VideoReferenceKind,
};
use ferrum_models::audio_input::WaveAudioPlan;
use ferrum_models::image_input::{ImageInputError, ManagedRgba8Image};
use ferrum_runtime::{HostMemoryAccount, HostMemoryClass, ManagedHostBuffer, ManagedHostBytes};
use futures::{stream, StreamExt, TryStreamExt};
use serde::Deserialize;
use std::borrow::Cow;
use tokio::sync::OwnedSemaphorePermit;
use tracing::Instrument;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire<'a> {
    #[serde(borrow)]
    model: Cow<'a, str>,
    #[serde(borrow)]
    prompt: Cow<'a, str>,
    seed: u64,
    #[serde(borrow)]
    motion_control: Option<ferrum_engine::video_generation::VideoMotionControl<AnchorUrl<'a>>>,
    width: Option<u32>,
    height: Option<u32>,
    num_frames: Option<u32>,
    fps: Option<u32>,
    #[serde(default, borrow)]
    image_reference: Option<Vec<Reference<'a>>>,
    #[serde(default, borrow)]
    references: Option<Vec<MediaReference<'a>>>,
}
#[derive(Deserialize)]
#[serde(transparent)]
struct AnchorUrl<'a>(#[serde(borrow)] Cow<'a, str>);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reference<'a> {
    #[serde(borrow)]
    image_url: Cow<'a, str>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MediaReference<'a> {
    #[serde(rename = "type")]
    kind: VideoReferenceKind,
    #[serde(borrow, alias = "url")]
    data_url: Cow<'a, str>,
}

pub(super) async fn parse(
    request: Request,
    videos: &VideoHttpService,
    slot: Arc<OwnedSemaphorePermit>,
) -> Result<Submission, ServerError> {
    Ingress {
        host: videos.service.host_account().clone(),
        config: videos.config.clone(),
        media_urls: videos.media_urls.clone(),
        model: videos.model_name.clone(),
        slot,
        closing: videos.shutdown_signal.subscribe(),
    }
    .parse(request)
    .await
}

/// Owns admission through upload and blocking media validation. Cancelling or
/// timing out an upload drops both its original slot and partial Host backing.
#[derive(Clone)]
struct Ingress {
    media_urls: media_url::MediaUrlPolicy,
    host: HostMemoryAccount,
    config: VideoHttpConfig,
    model: Arc<str>,
    slot: Arc<OwnedSemaphorePermit>,
    closing: tokio::sync::watch::Receiver<bool>,
}
#[derive(Clone)]
struct PreparationSignal {
    receiver: tokio::sync::watch::Receiver<bool>,
    error: fn() -> ServerError,
}
impl PreparationSignal {
    fn check(&self) -> Result<(), ServerError> {
        if *self.receiver.borrow() {
            Err((self.error)())
        } else {
            Ok(())
        }
    }
}

impl Ingress {
    #[cfg(test)]
    async fn read(
        self,
        request: Request,
    ) -> Result<(VideoGenerationRequest, Arc<OwnedSemaphorePermit>), ServerError> {
        self.parse(request)
            .await?
            .resolve_unaccepted()
            .await
            .map_err(PreparationError::into_server_error)
    }

    async fn parse(self, request: Request) -> Result<Submission, ServerError> {
        let deadline = tokio::time::Instant::now() + self.config.upload_timeout;
        let content_type = request
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.parse::<mime::Mime>().ok())
            .ok_or_else(|| invalid("expected a JSON or multipart video request"))?;
        let boundary = match (content_type.type_(), content_type.subtype()) {
            (mime::APPLICATION, mime::JSON) => None,
            (mime::MULTIPART, mime::FORM_DATA) => {
                let value = multer::parse_boundary(content_type.as_ref())
                    .map_err(|_| invalid("invalid multipart boundary"))?;
                if value.is_empty() || value.len() > 70 || !value.is_ascii() {
                    return Err(invalid("invalid multipart boundary"));
                }
                Some(value)
            }
            _ => return Err(invalid("expected a JSON or multipart video request")),
        };
        let body = read_body(
            request,
            &self.host,
            self.config.maximum_body_bytes,
            self.config.upload_idle_timeout,
            self.config.upload_timeout,
            self.closing.clone(),
        )
        .await?;
        let input = if let Some(boundary) = boundary {
            multipart::parse(body, boundary, &self).await?
        } else {
            let validation = self.clone();
            tokio::task::spawn_blocking(move || prepare_json(body, &validation))
                .await
                .map_err(internal)??
        };
        Ok(Submission {
            input,
            ingress: self,
            deadline,
        })
    }

    async fn resolve_references(
        &self,
        inputs: Vec<MediaInput>,
        parameters: &VideoGenerationParameters,
        deadline: tokio::time::Instant,
        cancelled: PreparationSignal,
    ) -> Result<Vec<VideoReference>, PreparationError> {
        let validation_error = |error| PreparationStage::ReferenceValidation.wrap(error);
        let budget = media_url::PayloadBudget::new(self.config.maximum_body_bytes);
        let mut downloads = Vec::with_capacity(inputs.len());
        let mut ordered = Vec::with_capacity(inputs.len());
        for (index, input) in inputs.into_iter().enumerate() {
            let kind = input.kind();
            if let MediaInput::Encoded(_, bytes) = &input {
                if bytes.is_empty() || bytes.len() > encoded_limit(kind, &self.config) {
                    return Err(validation_error(invalid(
                        "reference exceeds configured media limit",
                    )));
                }
                if !budget.claim(bytes.len()) {
                    return Err(validation_error(invalid(
                        "reference payloads exceed configured request limit",
                    )));
                }
            }
            let (sender, receiver) = tokio::sync::oneshot::channel();
            ordered.push((index, kind, receiver));
            downloads.push((index, input, sender));
        }
        let fetch = stream::iter(downloads.into_iter().map(Ok)).try_for_each_concurrent(
            self.config.reference_download_concurrency.get(),
            |(index, input, sender)| {
                self.fetch_reference(index, input, sender, &budget, deadline, cancelled.clone())
            },
        );
        // Decode/probe in wire order while the other URL downloads. Keeping a
        // single validator retains the original decoded-host-memory bound.
        let validate = async {
            let mut references = Vec::with_capacity(ordered.len());
            for (index, kind, receiver) in ordered {
                let (bytes, validated) = receiver
                    .await
                    .map_err(|_| validation_error(internal("reference download stopped")))?;
                cancelled.check().map_err(validation_error)?;
                let encoded_bytes = bytes.len();
                let validation = self.clone();
                let parameters = parameters.clone();
                let reference = tokio::task::spawn_blocking(move || {
                    validate_reference(
                        &validation.host,
                        &validation.config,
                        &parameters,
                        kind,
                        bytes,
                    )
                })
                .await
                .map_err(|e| validation_error(internal(e)))?
                .inspect_err(|error| {
                    tracing::warn!(target: "ferrum_video_jobs", event = "reference_validation_failed",
                        media_index = index, media_kind = ?kind, encoded_bytes, reason = error.reason,
                        "video reference validation failed");
                })?;
                references.push(reference);
                let _ = validated.send(());
            }
            Ok(references)
        };
        tokio::pin!(validate);
        let fetched = tokio::select! {
            biased;
            result = fetch => result,
            result = &mut validate => return result,
        };
        // A sibling fetch may fail while a blocking codec probe is in flight.
        // Keep the admission slot until that probe has actually returned.
        let references = validate.await;
        fetched?;
        references
    }

    async fn fetch_reference(
        &self,
        index: usize,
        input: MediaInput,
        sender: tokio::sync::oneshot::Sender<(ManagedHostBytes, tokio::sync::oneshot::Sender<()>)>,
        budget: &media_url::PayloadBudget,
        deadline: tokio::time::Instant,
        mut cancelled: PreparationSignal,
    ) -> Result<(), PreparationError> {
        cancelled
            .check()
            .map_err(|error| PreparationStage::ReferenceValidation.wrap(error))?;
        let bytes = match input {
            MediaInput::Encoded(_, bytes) => bytes,
            MediaInput::Url(kind, url) => self
                .download(index, kind, url, budget, deadline, &mut cancelled)
                .await
                .map_err(|e| PreparationStage::ReferenceDownload.wrap(e))?,
        };
        let (ack, validated) = tokio::sync::oneshot::channel();
        if sender.send((bytes, ack)).is_ok() {
            // Bound completed bodies waiting for earlier references to validate.
            let _ = validated.await;
        }
        Ok(())
    }

    async fn download(
        &self,
        index: usize,
        kind: VideoReferenceKind,
        url: reqwest::Url,
        budget: &media_url::PayloadBudget,
        deadline: tokio::time::Instant,
        cancelled: &mut PreparationSignal,
    ) -> Result<ManagedHostBytes, ServerError> {
        let started = std::time::Instant::now();
        let span = tracing::info_span!(target: "ferrum_video_jobs", "video_reference", media_index = index, media_kind = ?kind);
        async {
            tracing::info!(target: "ferrum_video_jobs", event = "reference_download_started", "video reference download started");
            let result = tokio::select! {
                biased;
                _=cancelled.receiver.changed()=>Err((cancelled.error)()),
                result=self.media_urls.download_with_budget(url, &self.host, encoded_limit(kind, &self.config).min(self.config.maximum_body_bytes), budget, deadline, self.config.upload_idle_timeout)=>result,
            };
            tracing::info!(target: "ferrum_video_jobs", event = "reference_download_finished", success = result.is_ok(),
                bytes = result.as_ref().ok().map(|b| b.len()), elapsed_ms = started.elapsed().as_millis() as u64,
                "video reference download finished");
            result
        }.instrument(span).await
    }
}

/// A bounded, parsed request. Reading remote media and probing the codec can
/// proceed in the background after the server acknowledges the job.
pub(super) struct Submission {
    input: ParsedVideo,
    ingress: Ingress,
    deadline: tokio::time::Instant,
}
impl Submission {
    pub(super) fn parameters(&self) -> &VideoGenerationParameters {
        &self.input.parameters
    }

    pub(super) fn has_remote_reference(&self) -> bool {
        self.input
            .media
            .iter()
            .any(|source| matches!(source, MediaInput::Url(..)))
    }

    pub(super) fn preflight(
        &self,
        preflight: &ferrum_engine::video_generation::VideoRequestPreflight,
    ) -> Result<ferrum_engine::video_generation::VideoOutputGeometry, ServerError> {
        let motion = self.input.motion.as_ref();
        let anchor = motion.is_some_and(|m| m.continue_motion.is_some());
        // A continuation anchor follows the ordered references on the wire.
        let kinds: Vec<_> = self
            .input
            .media
            .iter()
            .take(self.input.media.len() - usize::from(anchor))
            .map(MediaInput::kind)
            .collect();
        preflight(self.parameters(), motion, &kinds).map_err(invalid)
    }

    pub(super) async fn resolve(
        self,
        cancelled: tokio::sync::watch::Receiver<bool>,
    ) -> Result<(VideoGenerationRequest, Arc<OwnedSemaphorePermit>), PreparationError> {
        self.resolve_with(PreparationSignal {
            receiver: cancelled,
            error: || invalid("video preparation cancelled"),
        })
        .await
    }

    pub(super) async fn resolve_unaccepted(
        self,
    ) -> Result<(VideoGenerationRequest, Arc<OwnedSemaphorePermit>), PreparationError> {
        let receiver = self.ingress.closing.clone();
        self.resolve_with(PreparationSignal {
            receiver,
            error: || ServerError::ServiceUnavailable("video service is shutting down".into()),
        })
        .await
    }

    async fn resolve_with(
        self,
        cancelled: PreparationSignal,
    ) -> Result<(VideoGenerationRequest, Arc<OwnedSemaphorePermit>), PreparationError> {
        let Self {
            input,
            ingress,
            deadline,
        } = self;
        let mut references = ingress
            .resolve_references(input.media, &input.parameters, deadline, cancelled)
            .await?;
        let motion_control = input
            .motion
            .map(|m| {
                m.try_map_anchor(|()| {
                    references
                        .pop()
                        .map(|r| r.bytes().clone())
                        .ok_or_else(|| internal("missing validated motion anchor"))
                })
            })
            .transpose()
            .map_err(|e| PreparationStage::ReferenceValidation.wrap(e))?;
        Ok((
            VideoGenerationRequest {
                parameters: input.parameters,
                references,
                motion_control,
            },
            ingress.slot,
        ))
    }
}

async fn read_body(
    request: Request,
    host: &HostMemoryAccount,
    maximum: usize,
    idle_timeout: std::time::Duration,
    timeout: std::time::Duration,
    mut closing: tokio::sync::watch::Receiver<bool>,
) -> Result<ManagedHostBytes, ServerError> {
    let started = tokio::time::Instant::now();
    let deadline = started + timeout;
    let mut idle_deadline = started + idle_timeout;
    if let Some(length) = request.headers().get(header::CONTENT_LENGTH) {
        let length = length
            .to_str()
            .map_err(invalid)?
            .parse::<u64>()
            .map_err(invalid)?;
        if length > maximum as u64 {
            return Err(invalid("video request body exceeds configured limit"));
        }
    }
    let mut stream = request.into_body().into_data_stream();
    let mut backing: Option<ManagedHostBuffer> = None;
    let mut used = 0usize;
    loop {
        if *closing.borrow() {
            return Err(ServerError::ServiceUnavailable(
                "video service is shutting down".into(),
            ));
        }
        let next = tokio::select! {
            // A continuously ready body must not starve shutdown or the total
            // deadline. Empty chunks do not extend the idle deadline.
            biased;
            changed = closing.changed() => {
                let _ = changed;
                return Err(ServerError::ServiceUnavailable("video service is shutting down".into()));
            },
            _ = tokio::time::sleep_until(deadline) => {
                return Err(ServerError::RequestTimeout("video upload exceeded its total time limit".into()));
            },
            _ = tokio::time::sleep_until(idle_deadline) => {
                return Err(ServerError::RequestTimeout("video upload stopped receiving data".into()));
            },
            next = stream.next() => next,
        };
        let Some(chunk) = next else {
            break;
        };
        let chunk = chunk.map_err(invalid)?;
        if chunk.is_empty() {
            continue;
        }
        idle_deadline = tokio::time::Instant::now() + idle_timeout;
        let end = used
            .checked_add(chunk.len())
            .filter(|n| *n <= maximum)
            .ok_or_else(|| invalid("video request body exceeds configured limit"))?;
        if backing.as_ref().map_or(0, |b| b.len()) < end {
            let length = backing
                .as_ref()
                .map_or(4096, |b| b.len().saturating_mul(2))
                .max(end)
                .min(maximum);
            let mut next = host
                .allocate_zeroed(HostMemoryClass::InputPreprocess, length)
                .map_err(capacity)?;
            if let Some(old) = backing.as_ref() {
                next.as_mut()[..used].copy_from_slice(&old.as_ref()[..used]);
            }
            backing = Some(next);
        }
        backing.as_mut().expect("admitted body").as_mut()[used..end].copy_from_slice(&chunk);
        used = end;
    }
    backing
        .ok_or_else(|| invalid("empty video request"))?
        .freeze()
        .slice(0..used)
        .map_err(internal)
}

enum MediaInput {
    Encoded(VideoReferenceKind, ManagedHostBytes),
    Url(VideoReferenceKind, reqwest::Url),
}
impl MediaInput {
    fn kind(&self) -> VideoReferenceKind {
        match self {
            Self::Encoded(kind, _) | Self::Url(kind, _) => *kind,
        }
    }

    fn from_url(
        kind: VideoReferenceKind,
        value: &str,
        ingress: &Ingress,
    ) -> Result<Self, ServerError> {
        if value.starts_with("data:") {
            return decode_data_url(&ingress.host, &ingress.config, kind, value)
                .map(|bytes| Self::Encoded(kind, bytes));
        }
        media_url::parse_http(value).map(|url| Self::Url(kind, url))
    }
}
struct ParsedVideo {
    parameters: VideoGenerationParameters,
    motion: Option<VideoMotionControl<()>>,
    media: Vec<MediaInput>,
}
fn prepare_json(body: ManagedHostBytes, ingress: &Ingress) -> Result<ParsedVideo, ServerError> {
    let config = &ingress.config;
    let model = ingress.model.as_ref();
    let wire: Wire<'_> = serde_json::from_slice(body.bytes()).map_err(invalid)?;
    if wire.model != model {
        return Err(invalid("unknown video model"));
    }
    if wire.prompt.trim().is_empty() || wire.prompt.len() > config.maximum_prompt_bytes {
        return Err(invalid("video prompt is empty or exceeds configured limit"));
    }
    if let Some(motion) = &wire.motion_control {
        motion
            .validate(config.supports_motion_control, config.maximum_prompt_bytes)
            .map_err(invalid)?;
    }
    let parameters = ferrum_engine::video_generation::VideoGeometryOverrides {
        width: wire.width,
        height: wire.height,
        num_frames: wire.num_frames,
        fps: wire.fps,
    }
    .resolve(
        config.geometry_defaults,
        wire.prompt.into_owned(),
        wire.seed,
    );
    if parameters.width == 0
        || parameters.height == 0
        || parameters.num_frames == 0
        || parameters.frame_rate.numerator == 0
    {
        return Err(invalid("video dimensions, frames and fps must be positive"));
    }
    let media = match (wire.references, wire.image_reference) {
        (Some(media), None) => media,
        (None, Some(images)) => images
            .into_iter()
            .map(|image| MediaReference {
                kind: VideoReferenceKind::Image,
                data_url: image.image_url,
            })
            .collect(),
        _ => {
            return Err(invalid(
                "supply exactly one ordered references or image_reference list",
            ))
        }
    };
    config
        .references
        .validate_kinds(media.iter().map(|r| r.kind))
        .map_err(invalid)?;
    let mut sources = media
        .into_iter()
        .map(|r| MediaInput::from_url(r.kind, &r.data_url, ingress))
        .collect::<Result<Vec<_>, _>>()?;
    let motion = wire
        .motion_control
        .map(|m| {
            m.try_map_anchor(|url| {
                sources.push(MediaInput::from_url(
                    VideoReferenceKind::Image,
                    &url.0,
                    ingress,
                )?);
                Ok::<_, ServerError>(())
            })
        })
        .transpose()?;
    Ok(ParsedVideo {
        parameters,
        motion,
        media: sources,
    })
}

fn encoded_limit(kind: VideoReferenceKind, config: &VideoHttpConfig) -> usize {
    match kind {
        VideoReferenceKind::Audio => config.audio_limits.maximum_encoded_bytes,
        VideoReferenceKind::Image | VideoReferenceKind::Video => {
            config.image_limits.maximum_encoded_bytes()
        }
    }
}
fn decode_data_url(
    host: &HostMemoryAccount,
    config: &VideoHttpConfig,
    kind: VideoReferenceKind,
    data_url: &str,
) -> Result<ManagedHostBytes, ServerError> {
    let encoded = match kind {
        VideoReferenceKind::Image => [
            "data:image/png;base64,",
            "data:image/jpeg;base64,",
            "data:image/webp;base64,",
        ]
        .into_iter()
        .find_map(|prefix| data_url.strip_prefix(prefix)),
        VideoReferenceKind::Audio => data_url
            .strip_prefix("data:audio/wav;base64,")
            .or_else(|| data_url.strip_prefix("data:audio/x-wav;base64,")),

        VideoReferenceKind::Video => [
            "data:video/mp4;base64,",
            "data:video/webm;base64,",
            "data:video/quicktime;base64,",
            "data:video/x-matroska;base64,",
        ]
        .into_iter()
        .find_map(|prefix| data_url.strip_prefix(prefix)),
    };
    let encoded = encoded.ok_or_else(|| invalid("reference requires a matching JPEG, PNG, WebP, video container or WAVE base64 data URL; unexpected inline media type"))?;
    let byte_limit = encoded_limit(kind, config);
    let maximum = base64::decoded_len_estimate(encoded.len());
    // This estimate includes at most two padding bytes. The decoded extent
    // is checked separately; even temporary backing has original Host credit.
    if maximum == 0 || maximum > byte_limit.saturating_add(2) {
        return Err(invalid("encoded reference exceeds configured limit"));
    }
    let mut decoded = host
        .allocate_zeroed(HostMemoryClass::InputPreprocess, maximum)
        .map_err(capacity)?;
    let length = STANDARD
        .decode_slice(encoded, decoded.as_mut())
        .map_err(invalid)?;
    if length == 0 || length > byte_limit {
        return Err(invalid("encoded reference exceeds configured limit"));
    }
    decoded.freeze().slice(0..length).map_err(internal)
}
fn validate_reference(
    host: &HostMemoryAccount,
    config: &VideoHttpConfig,
    parameters: &VideoGenerationParameters,
    kind: VideoReferenceKind,
    encoded: ManagedHostBytes,
) -> Result<VideoReference, PreparationError> {
    let stage = PreparationStage::ReferenceValidation;
    match kind {
        VideoReferenceKind::Image => {
            // Validate the pixels before inference; only the original compressed
            // bytes remain in the queue. Error details returned here must be public.
            ManagedRgba8Image::decode_video_reference(host, &encoded, config.image_limits)
                .map_err(|error| match error {
                    ImageInputError::Invalid(reason)
                    | ImageInputError::Unsupported(reason)
                    | ImageInputError::Limit(reason) => PreparationError::invalid_image(reason),
                    ImageInputError::Host(error) => stage.wrap(capacity(error)),
                    _ => PreparationError::invalid_image("reference image could not be decoded"),
                })?;
        }
        VideoReferenceKind::Audio => {
            let plan = WaveAudioPlan::parse(encoded.clone(), config.audio_limits)
                .map_err(|error| stage.wrap(invalid(error)))?;
            let maximum_samples = u64::from(parameters.num_frames)
                * u64::from(plan.sampling_rate())
                / u64::from(parameters.frame_rate.numerator);
            let maximum_samples =
                usize::try_from(maximum_samples).map_err(|error| stage.wrap(invalid(error)))?;
            plan.validate_samples(maximum_samples)
                .map_err(|error| stage.wrap(invalid(error)))?;
        }
        // The shared worker validates container geometry before admission;
        // the HTTP task does not launch a second codec or retain raw frames.
        VideoReferenceKind::Video => {}
    }
    Ok(VideoReference::from_encoded(kind, encoded))
}

#[cfg(test)]
mod tests;
