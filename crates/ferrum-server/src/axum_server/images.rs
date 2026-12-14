//! Image-only HTTP admission and a managed PNG/base64 response path.
//!
//! The generator uses explicit cold functional limits and reports its scheduler.
//! G3 readiness and throughput require separate runtime measurements.

use super::{json_rejection_detail, AppState, ServerError};
use crate::model_registry::{ServedModelKind, ServedModelRegistry};
use crate::storage::S3ObjectStore;
use axum::{
    extract::{rejection::JsonRejection, State},
    http::header,
    response::{IntoResponse, Response},
    Json,
};
use ferrum_engine::image_generation::{
    service::{ImageService, ImageServiceError, ImageServiceErrorKind, ImageServiceShutdown},
    ImageGenerationRequest,
};
use ferrum_output::{
    png::{PngDimensions, PngLimits},
    OutputBudget,
};
use ferrum_types::OutputConfig;
use serde::Deserialize;
use std::{sync::Arc, time::Instant};

mod correlation;
mod edits;
pub(super) mod playground;
mod response;
pub(super) use edits::{edit_body_limit, edits_handler};

/// Explicit image response limits, independent of the text engine's output
/// budget. `max_event_bytes` bounds the complete JSON/base64 response here.
/// The same generator Host account must cover raw BF16 RGBA, conversion scratch
/// and the final encoded response simultaneously. Codec-internal workspace is
/// separately bounded as documented by `ferrum_output::png`. Known scratch and
/// encoded bytes are reserved only for selected execution candidates; retained HTTP bodies
/// keep their backing and output credit until their last byte owner drops.
#[derive(Debug, Clone)]
pub struct ImageHttpConfig {
    pub output: OutputConfig,
    pub default_width: u32,
    pub default_height: u32,
    pub default_seed: u64,
    pub rgba_scratch_bytes: usize,
    pub png_limits: PngLimits,
}

/// Owns one generator service and its independent output admission pool.
#[derive(Clone)]
pub struct ImageHttpService {
    model_name: Arc<str>,
    media_urls: super::MediaUrlPolicy,
    service: Arc<ImageService>,
    config: ImageHttpConfig,
    output: OutputBudget,
    storage: Option<S3ObjectStore>,
    registry: ServedModelRegistry,
    shutdown: Arc<tokio::sync::Mutex<ImageShutdownState>>,
}

#[derive(Default)]
struct ImageShutdownState {
    completed: bool,
    failed: bool,
    task: Option<tokio::task::JoinHandle<Result<ImageServiceShutdown, ImageServiceError>>>,
    error: Option<String>,
    owner: Option<ImageServiceShutdown>,
}

impl ImageHttpService {
    /// Applies the server-configured trust boundary for remote reference media.
    pub fn with_media_url_policy(mut self, policy: super::MediaUrlPolicy) -> Self {
        self.media_urls = policy;
        self
    }

    pub fn new(
        model_name: impl Into<String>,
        service: impl Into<Arc<ImageService>>,
        config: ImageHttpConfig,
    ) -> anyhow::Result<Self> {
        let model_name = model_name.into();
        let service = service.into();
        let registry = ServedModelRegistry::try_new(
            model_name.clone(),
            ServedModelKind::ImageGeneration,
            vec![model_name.clone()],
            vec![],
        )?;
        anyhow::ensure!(
            (1..=64 * 1024).contains(&config.rgba_scratch_bytes),
            "image RGBA conversion scratch must be within 1..=65536 bytes"
        );
        let dimensions =
            PngDimensions::new(config.default_width.into(), config.default_height.into())?;
        config.png_limits.validate(dimensions)?;
        service.validate_request(&ImageGenerationRequest {
            prompt: String::new(),
            width: config.default_width,
            height: config.default_height,
            seed: config.default_seed,
            n: 1,
        })?;
        let output = OutputBudget::new(config.output.clone())?;
        Ok(Self {
            model_name: model_name.into(),
            media_urls: Default::default(),
            service,
            config,
            output,
            storage: None,
            registry,
            shutdown: Arc::new(tokio::sync::Mutex::new(ImageShutdownState::default())),
        })
    }

    pub fn with_s3(mut self, storage: S3ObjectStore) -> anyhow::Result<Self> {
        let policy = crate::MediaUrlPolicy::for_storage(&storage)?;
        self = self.with_media_url_policy(policy);
        self.storage = Some(storage);
        Ok(self)
    }
    pub fn model_name(&self) -> &str {
        &self.model_name
    }
    pub fn service(&self) -> &ImageService {
        &self.service
    }
    pub fn output_usage(&self) -> ferrum_output::OutputUsage {
        self.output.usage()
    }
    pub(super) fn registry(&self) -> ServedModelRegistry {
        self.registry.clone()
    }

    /// Join once and retain the actual generator/failure owner for diagnostics
    /// or explicit recovery. Repeated server shutdown observations are safe.
    pub async fn shutdown(&self) -> ferrum_types::Result<()> {
        let mut state = self.shutdown.lock().await;
        if !state.completed {
            if state.task.is_none() {
                let service = self.service.clone();
                state.task = Some(tokio::spawn(async move { service.shutdown().await }));
            }
            // The task stays in shared state while observed. Cancelling an
            // observer leaves the sole join and its original owners recoverable.
            let result = state
                .task
                .as_mut()
                .expect("image shutdown task installed")
                .await;
            state.task.take();
            match result {
                Ok(Ok(owner)) => {
                    state.failed = owner.has_failure();
                    state.owner = Some(owner);
                }
                Ok(Err(error)) => {
                    state.failed = true;
                    state.error = Some(error.to_string());
                }
                Err(error) => {
                    state.failed = true;
                    state.error = Some(error.to_string());
                }
            }
            state.completed = true;
        }
        if state.failed {
            Err(ferrum_types::FerrumError::internal(state.error.clone().unwrap_or_else(||
                "image worker stopped with a retained failure owner; inspect take_shutdown()".into())))
        } else {
            Ok(())
        }
    }

    /// Transfer the original shutdown owner after shutdown completes. A failed
    /// receipt retains the typed native failure; dropping it uses engine-defined
    /// quarantine rather than presenting normal resource retirement.
    pub async fn take_shutdown(&self) -> Option<ImageServiceShutdown> {
        self.shutdown.lock().await.owner.take()
    }

    pub(super) fn health(&self) -> serde_json::Value {
        serde_json::json!({
            "model":self.model_name(), "ready":self.service.is_accepting(),
            "profile":"experimental_functional",
            "qualification":"functional pipeline only; not G3 or measured throughput",
            "capabilities":{
                "generations":true,
                "edits":self.service.supports_edits(),
                "maximum_edit_batch_size":self.service.maximum_edit_batch_size(),
                "maximum_reference_images":self.service.maximum_reference_images(),
                "edit_input":if self.service.supports_edits() { Some("ordered static RGB/RGBA8 PNG images; no mask") } else { None },
            },
            "scheduler":self.service.snapshot(),
            "output":{
                "sessions":self.output.usage().sessions,
                "encoded_bytes":self.output.usage().encoded_bytes,
            },
            "host":self.service.host_account().usage().ok().map(|usage| serde_json::json!({
                "committed_bytes":usage.committed_bytes(), "allocated_bytes":usage.allocated_bytes(),
            })),
        })
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ImageRequest {
    model: String,
    prompt: String,
    #[serde(default = "one")]
    n: u32,
    #[serde(default)]
    size: Option<String>,
    #[serde(default)]
    response_format: Option<String>,
    #[serde(default)]
    seed: Option<u64>,
}

fn one() -> u32 {
    1
}

impl ImageRequest {
    fn output_store(
        &self,
        storage: Option<&S3ObjectStore>,
    ) -> Result<Option<S3ObjectStore>, ServerError> {
        match self.response_format.as_deref() {
            None => Ok(storage.cloned()),
            Some("b64_json") => Ok(None),
            Some("url") if storage.is_some() => Ok(storage.cloned()),
            Some("url") => Err(ServerError::unsupported_feature(
                "URL output requires configured S3 storage",
                Some("response_format"),
            )),
            Some(_) => Err(ServerError::invalid_request(
                "response_format must be url or b64_json",
                Some("response_format"),
            )),
        }
    }

    fn convert(
        self,
        model_name: &str,
        config: &ImageHttpConfig,
    ) -> Result<ImageGenerationRequest, ServerError> {
        if self.model != model_name {
            return Err(ServerError::invalid_request(
                "unknown image model",
                Some("model"),
            ));
        }
        if self.n != 1 {
            return Err(ServerError::unsupported_feature(
                "image generation supports n=1 only",
                Some("n"),
            ));
        }
        let (width, height) = match self.size {
            Some(size) => parse_size(&size)?,
            None => (config.default_width, config.default_height),
        };
        let dimensions = PngDimensions::new(width.into(), height.into())
            .map_err(|error| ServerError::invalid_request(error.to_string(), Some("size")))?;
        config
            .png_limits
            .validate(dimensions)
            .map_err(|error| ServerError::invalid_request(error.to_string(), Some("size")))?;
        Ok(ImageGenerationRequest {
            prompt: self.prompt,
            width,
            height,
            seed: self.seed.unwrap_or(config.default_seed),
            n: 1,
        })
    }
}

fn parse_size(size: &str) -> Result<(u32, u32), ServerError> {
    let invalid =
        || ServerError::invalid_request("size must be positive decimal WIDTHxHEIGHT", Some("size"));
    let (width, height) = size.split_once('x').ok_or_else(invalid)?;
    let parse = |part: &str| -> Result<u32, ServerError> {
        if part.is_empty() || !part.bytes().all(|c| c.is_ascii_digit()) {
            return Err(invalid());
        }
        part.parse::<u32>()
            .ok()
            .filter(|value| *value > 0)
            .ok_or_else(invalid)
    };
    Ok((parse(width)?, parse(height)?))
}

fn service_error(error: ImageServiceError) -> ServerError {
    if matches!(
        error.kind(),
        ImageServiceErrorKind::Generation | ImageServiceErrorKind::WorkerPanic
    ) {
        tracing::error!(error = %error, "image generation failed");
    }
    match error.kind() {
        ImageServiceErrorKind::InvalidRequest => {
            ServerError::invalid_request(error.to_string(), None)
        }
        ImageServiceErrorKind::QueueFull => ServerError::CapacityExceeded(error.to_string()),
        ImageServiceErrorKind::Stopped
        | ImageServiceErrorKind::Cancelled
        | ImageServiceErrorKind::Shutdown => ServerError::ServiceUnavailable(error.to_string()),
        ImageServiceErrorKind::Generation | ImageServiceErrorKind::WorkerPanic => {
            ServerError::InternalError(error.to_string())
        }
    }
}

pub(super) async fn generations_handler(
    State(state): State<AppState>,
    headers: axum::http::HeaderMap,
    request: Result<Json<ImageRequest>, JsonRejection>,
) -> Result<Response, correlation::HttpError> {
    let client_attempt = correlation::attempt(&headers)?;
    let Json(request) = request.map_err(|error| {
        ServerError::invalid_request(
            format!("invalid image request: {}", json_rejection_detail(&error)),
            None,
        )
    })?;
    let images = state
        .images
        .as_ref()
        .ok_or_else(|| ServerError::ServiceUnavailable("image generator not loaded".into()))?;
    let storage = request.output_store(images.storage.as_ref())?;
    let request = request.convert(images.model_name(), &images.config)?;
    images
        .service
        .validate_request(&request)
        .map_err(service_error)?;
    // This small session permit bounds HTTP lifetimes. The queue holds only
    // response metadata; the selected candidate later acquires encoded bytes.
    let session = images
        .output
        .try_open_session()
        .map_err(|error| ServerError::CapacityExceeded(error.to_string()))?;
    let response = admit_response(images, session, &request, storage.is_some())?;
    let wait_started = Instant::now();
    let job = images
        .service
        .try_submit_with_output_and_client_attempt(request, response, client_attempt)
        .map_err(|error| correlation::service_failure(images, error))?;
    let identity = job.correlation();
    let correlation = correlation::Context::for_job(images, identity);
    let (result, grant) = job
        .wait_with_output()
        .await
        .map_err(|error| correlation.error(service_error(error)))?;
    let queue_and_generation_wait_us =
        u64::try_from(wait_started.elapsed().as_micros()).unwrap_or(u64::MAX);
    let admission = grant.into_inner::<response::Admission>().map_err(|_| {
        correlation.error(ServerError::InternalError(
            "image response grant belongs to another output gate".into(),
        ))
    })?;
    encode_result(
        identity.request_id,
        admission,
        result,
        queue_and_generation_wait_us,
        storage.as_ref(),
    )
    .await
    .map(|response| correlation.response(response))
    .map_err(|error| correlation.error(error))
}

fn admit_response(
    images: &ImageHttpService,
    session: ferrum_output::OutputSession,
    request: &ImageGenerationRequest,
    png: bool,
) -> Result<Arc<response::ResponseGate>, ServerError> {
    response::ResponseGate::for_delivery(
        session,
        images.service.host_account().clone(),
        PngDimensions::new(request.width.into(), request.height.into())
            .map_err(|error| ServerError::InternalError(error.to_string()))?,
        images.config.png_limits,
        images.config.rgba_scratch_bytes,
        images.service.retained_output_bytes(),
        png,
    )
    .map(Arc::new)
}

async fn encode_result(
    request_id: uuid::Uuid,
    response: response::Admission,
    result: ferrum_engine::image_generation::ImageGenerationOutput,
    queue_and_generation_wait_us: u64,
    storage: Option<&S3ObjectStore>,
) -> Result<Response, ServerError> {
    let encode_started = Instant::now();
    let created = response.created();
    let session = response.session();
    let encoded = response.encode(result.rgba.clone()).await;
    let response_encode_us =
        u64::try_from(encode_started.elapsed().as_micros()).unwrap_or(u64::MAX);
    // Includes encoding and blocking-pool scheduling. This stops before the
    // HTTP body is delivered to the client; output admission preceded execution.
    tracing::debug!(
        target: "ferrum_server::image_generation::timing",
        %request_id,
        job = result.receipt.job,
        batch_index = result.receipt.batch_index,
        batch_size = result.receipt.batch_size,
        queue_and_generation_wait_us,
        response_encode_us,
        encoding_succeeded = encoded.is_ok(),
        "image HTTP response timing"
    );
    let bytes = encoded?;
    let job = result.receipt.job;
    let release_started = Instant::now();
    drop(result);
    let response_release_us =
        u64::try_from(release_started.elapsed().as_micros()).unwrap_or(u64::MAX);
    let response = if let Some(storage) = storage {
        let key = format!("images/{}.png", uuid::Uuid::new_v4());
        let object = storage
            .upload_bytes(&key, "image/png", bytes)
            .await
            .map_err(|error| ServerError::ServiceUnavailable(error.to_string()))?;
        Json(serde_json::json!({"created":created,"data":[{"url":object.url}]})).into_response()
    } else {
        (
            [(header::CONTENT_TYPE, "application/json")],
            super::output::retained_body(session, axum::body::Body::from(bytes)),
        )
            .into_response()
    };
    // Encoding completion alone does not prove the response reached Axum:
    // releasing the original pixels runs before the body can be returned.
    tracing::debug!(
        target: "ferrum_server::image_generation::timing",
        %request_id,
        job,
        uploaded = storage.is_some(),
        response_release_us,
        response_ready_us = u64::try_from(encode_started.elapsed().as_micros()).unwrap_or(u64::MAX),
        "image HTTP response ready"
    );
    Ok(response)
}

#[cfg(test)]
mod tests;
