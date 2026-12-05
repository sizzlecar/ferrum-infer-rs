//! Bounded asynchronous video jobs. Multipart requests use the OpenAI Videos
//! wire format. Existing JSON submissions retain their Ferrum response shape.
//! Both paths share model admission, durable job records and MP4 downloads.
use super::{AppState, ServerError};
use crate::model_registry::{ServedModelKind, ServedModelRegistry};
use axum::{
    extract::{Path, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use ferrum_engine::{
    iterative_service::{ServiceError, ServiceErrorKind},
    video_generation::{
        VideoGenerationRequest, VideoGeometryDefaults, VideoOutputPlan, VideoReferenceLimits,
        VideoRequestPreflight, VideoService, VideoServiceShutdown, VideoSubmissionIdentity,
    },
};
use ferrum_models::audio_input::AudioInputLimits;
use ferrum_models::image_input::ImageInputLimits;
use std::{sync::Arc, time::Instant};
use tracing::Instrument;

pub(super) mod content;
mod publication;
mod registry;
mod request;
mod sdk;
#[cfg(test)]
mod tests;

/// Bounds HTTP metadata and concurrent ingress/downloads. Encoded/decoded PNG
/// and download backing use the original generator Host account. Framework
/// network buffers, JSON control allocations and codec-internal workspace are
/// independently bounded here, not represented as total process RSS.
#[derive(Debug, Clone)]
pub struct VideoHttpConfig {
    /// Counts uploading/running jobs and retained unsafe failure owners.
    pub maximum_jobs: usize,
    /// Exclusively owned, stable directory for restartable records and MP4s.
    pub job_directory: std::path::PathBuf,
    pub retention: VideoJobRetention,
    pub maximum_body_bytes: usize,
    /// Maximum reference downloads that may be in flight for one job.
    pub reference_download_concurrency: std::num::NonZeroUsize,
    /// Idle interval for request uploads and for existing MP4 downloads during shutdown.
    pub upload_idle_timeout: std::time::Duration,
    /// Total deadline for an incoming body or for HTTP flush after accepted jobs retire.
    pub upload_timeout: std::time::Duration,
    pub maximum_prompt_bytes: usize,
    pub references: VideoReferenceLimits,
    pub geometry_defaults: VideoGeometryDefaults,
    pub supports_motion_control: bool,
    pub image_limits: ImageInputLimits,
    pub audio_limits: AudioInputLimits,
    pub maximum_readers: u32,
    pub read_buffer_bytes: usize,
}

/// Terminal job storage is separate from upload/running admission and the
/// encoder's temporary spool. Capacity pressure may shorten the retention TTL.
#[derive(Debug, Clone, Copy)]
pub struct VideoJobRetention {
    pub maximum_jobs: usize,
    pub maximum_bytes: u64,
    pub ttl: std::time::Duration,
}
impl Default for VideoJobRetention {
    fn default() -> Self {
        Self {
            maximum_jobs: 128,
            maximum_bytes: 8 << 30,
            ttl: std::time::Duration::from_secs(24 * 60 * 60),
        }
    }
}
impl VideoHttpConfig {
    fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.maximum_jobs > 0 && self.maximum_jobs <= tokio::sync::Semaphore::MAX_PERMITS,
            "invalid video registry capacity"
        );
        anyhow::ensure!(
            self.job_directory.is_absolute()
                && self.retention.maximum_jobs > 0
                && self.retention.maximum_jobs <= tokio::sync::Semaphore::MAX_PERMITS
                && self.retention.maximum_bytes >= 12
                && self.retention.ttl.as_secs() > 0
                && self.retention.ttl.as_secs() <= i64::MAX as u64,
            "video job storage requires an absolute directory and positive retention bounds"
        );
        anyhow::ensure!(
            self.maximum_body_bytes > 0 && self.maximum_body_bytes <= isize::MAX as usize,
            "invalid video request body capacity"
        );
        anyhow::ensure!(
            !self.upload_idle_timeout.is_zero()
                && !self.upload_timeout.is_zero()
                && tokio::time::Instant::now()
                    .checked_add(self.upload_idle_timeout)
                    .is_some()
                && tokio::time::Instant::now()
                    .checked_add(self.upload_timeout)
                    .is_some(),
            "video upload deadlines must be positive and representable"
        );
        anyhow::ensure!(
            self.maximum_prompt_bytes > 0 && self.maximum_prompt_bytes <= self.maximum_body_bytes,
            "invalid video prompt capacity"
        );
        self.references.validate()?;
        anyhow::ensure!(
            self.references.maximum_total <= self.maximum_body_bytes,
            "invalid video reference count"
        );
        anyhow::ensure!(
            self.audio_limits.maximum_encoded_bytes > 0
                && self.audio_limits.maximum_decoded_bytes > 0,
            "invalid audio reference capacities"
        );
        anyhow::ensure!(
            self.maximum_readers > 0
                && self.maximum_readers as usize <= tokio::sync::Semaphore::MAX_PERMITS,
            "invalid video reader capacity"
        );
        anyhow::ensure!(
            (1..=1024 * 1024).contains(&self.read_buffer_bytes),
            "video download buffer must be within 1..=1048576 bytes"
        );
        Ok(())
    }
}

/// Resolves an actual model output plan and opens its one original output
/// session. In particular the model declares the precise audio sample count;
/// the HTTP layer never computes it by truncating video frames / fps.
pub type VideoOutputPlanResolver =
    Arc<dyn Fn(&VideoGenerationRequest) -> Result<VideoOutputPlan, VideoPlanError> + Send + Sync>;

/// The composition root can reject unsupported geometry without constructing
/// an engine-private ServiceError. Original output admission errors keep their
/// typed capacity / stopped classification.
#[derive(Debug, thiserror::Error)]
pub enum VideoPlanError {
    #[error("{0}")]
    Invalid(String),
    #[error(transparent)]
    Service(#[from] ServiceError),
}

#[derive(Clone)]
pub struct VideoHttpService {
    model_name: Arc<str>,
    media_urls: super::MediaUrlPolicy,
    service: Arc<VideoService>,
    config: VideoHttpConfig,
    output_plan: VideoOutputPlanResolver,
    preflight: Option<VideoRequestPreflight>,
    registry: ServedModelRegistry,
    jobs: Arc<registry::Registry>,
    storage: Option<crate::storage::S3ObjectStore>,
    readers: Arc<tokio::sync::Semaphore>,
    reader_shutdown: tokio::sync::watch::Sender<bool>,
    shutdown_signal: tokio::sync::watch::Sender<bool>,
    shutdown: Arc<tokio::sync::Mutex<Shutdown>>,
}
#[derive(Default)]
struct Shutdown {
    jobs: Option<tokio::task::JoinHandle<()>>,
    jobs_drained: bool,
    task: Option<tokio::task::JoinHandle<Result<VideoServiceShutdown, String>>>,
    completed: bool,
    owner: Option<VideoServiceShutdown>,
    error: Option<String>,
}
impl VideoHttpService {
    /// Use the model's media-independent checks to accept SDK and remote-input
    /// jobs before fetching references and opening an input codec.
    pub fn with_request_preflight(mut self, preflight: VideoRequestPreflight) -> Self {
        self.preflight = Some(preflight);
        self
    }

    /// Applies the server-configured trust boundary for remote reference media.
    pub fn with_media_url_policy(mut self, policy: super::MediaUrlPolicy) -> Self {
        self.media_urls = policy;
        self
    }

    pub fn new(
        model_name: impl Into<String>,
        service: impl Into<Arc<VideoService>>,
        config: VideoHttpConfig,
        output_plan: VideoOutputPlanResolver,
    ) -> anyhow::Result<Self> {
        config.validate()?;
        let model_name = model_name.into();
        let registry = ServedModelRegistry::try_new(
            model_name.clone(),
            ServedModelKind::VideoGeneration,
            vec![model_name.clone()],
            vec![],
        )?;
        let (shutdown_signal, _) = tokio::sync::watch::channel(false);
        Ok(Self {
            model_name: model_name.into(),
            media_urls: Default::default(),
            service: service.into(),
            output_plan,
            preflight: None,
            registry,
            jobs: Arc::new(registry::Registry::new(
                config.maximum_jobs,
                &config.job_directory,
                config.retention,
                config.maximum_readers as usize,
            )?),
            storage: None,
            readers: Arc::new(tokio::sync::Semaphore::new(config.maximum_readers as usize)),
            reader_shutdown: tokio::sync::watch::channel(false).0,
            shutdown_signal,
            shutdown: Default::default(),
            config,
        })
    }
    pub fn model_name(&self) -> &str {
        &self.model_name
    }
    pub fn service(&self) -> &VideoService {
        &self.service
    }
    pub(super) fn is_accepting(&self) -> bool {
        self.service.snapshot().accepting && !self.jobs.is_closing()
    }
    pub(super) fn reader_shutdown(&self) -> tokio::sync::watch::Receiver<bool> {
        self.reader_shutdown.subscribe()
    }
    pub(super) fn shutdown_transfer_limits(&self) -> (std::time::Duration, std::time::Duration) {
        (self.config.upload_idle_timeout, self.config.upload_timeout)
    }
    pub(super) fn registry(&self) -> ServedModelRegistry {
        self.registry.clone()
    }
    pub(super) fn health(&self) -> serde_json::Value {
        let mut scheduler = self.service.snapshot();
        scheduler.accepting &= !self.jobs.is_closing();
        let active_jobs = self
            .config
            .maximum_jobs
            .saturating_sub(self.jobs.available_slots());
        let idle =
            active_jobs == 0 && scheduler.active_requests == 0 && scheduler.pending_requests == 0;
        let memory = match self.service.memory_observation(idle) {
            Ok(snapshot) => serde_json::json!(snapshot),
            Err(error) => serde_json::json!({"error":error.to_string()}),
        };
        serde_json::json!({
            "model": self.model_name(),
            "ready": self.is_accepting(),
            "protocol": "ferrum-video-jobs-v1",
            "jobs": self.jobs.len(),
            "active_jobs": active_jobs,
            "preparing_jobs": self.jobs.preparing_jobs(),
            "memory": memory,
            "maximum_jobs": self.config.maximum_jobs,
            "retained_jobs": self.jobs.retained_jobs(),
            "retained_bytes": self.jobs.retained_bytes(),
            "maximum_retained_jobs": self.config.retention.maximum_jobs,
            "maximum_retained_bytes": self.config.retention.maximum_bytes,
            "retention_seconds": self.config.retention.ttl.as_secs(),
            "scheduler": scheduler,
        })
    }
    /// Keep the original drain alive even when an observer times out or disconnects.
    pub(super) async fn drain_jobs(&self) {
        let mut state = self.shutdown.lock().await;
        if state.jobs_drained {
            return;
        }
        let task = state.jobs.get_or_insert_with(|| {
            let tasks = self.jobs.close();
            // Body uploads have no accepted ID yet. Accepted reference downloads
            // observe their own explicit cancellation handle instead.
            self.shutdown_signal.send_replace(true);
            let jobs = self.jobs.clone();
            let storage = self.storage.clone();
            tokio::spawn(async move {
                for task in tasks {
                    if let Err(error) = task.await {
                        jobs.record_drain_error(format!("video waiter failed: {error}"));
                    }
                }
                if let Some(storage) = storage {
                    jobs.drain_first_publications(&storage).await;
                }
            })
        });
        if let Err(error) = task.await {
            self.jobs
                .record_drain_error(format!("video drain failed: {error}"));
        }
        state.jobs.take();
        state.jobs_drained = true;
        self.jobs.close_readers();
        self.reader_shutdown.send_replace(true);
    }

    /// Retire readers and the iterative worker after the accepted jobs and their uploads.
    pub async fn shutdown(&self) -> ferrum_types::Result<()> {
        self.drain_jobs().await;
        let mut state = self.shutdown.lock().await;
        if !state.completed {
            if state.task.is_none() {
                let service = self.clone();
                state.task = Some(tokio::spawn(async move {
                    // A cancelled Body may leave one blocking file read. Its
                    // original reader permit remains inside that operation.
                    let _readers = service
                        .readers
                        .clone()
                        .acquire_many_owned(service.config.maximum_readers)
                        .await
                        .map_err(|e| e.to_string())?;
                    let owner = service
                        .service
                        .shutdown()
                        .await
                        .map_err(|e| e.to_string())?;
                    service.jobs.clear_retired();
                    Ok(owner)
                }));
            }
            match state.task.as_mut().expect("installed video shutdown").await {
                Ok(Ok(owner)) => {
                    if owner.has_failure() {
                        state.error = Some("video worker has a retained failure owner".into());
                    }
                    state.owner = Some(owner);
                }
                Ok(Err(e)) => state.error = Some(e),
                Err(e) => state.error = Some(format!("video shutdown task failed: {e}")),
            }
            state.task.take();
            state.error = state.error.take().or_else(|| self.jobs.drain_error());
            state.completed = true;
        }
        match &state.error {
            Some(e) => Err(ferrum_types::FerrumError::internal(e.clone())),
            None => Ok(()),
        }
    }
    /// Transfers a completed retirement receipt. This does not start shutdown;
    /// call `shutdown().await` first, including when that call reports failure.
    pub async fn take_shutdown(&self) -> Option<VideoServiceShutdown> {
        self.shutdown.lock().await.owner.take()
    }
}

pub(super) async fn create(
    State(state): State<AppState>,
    request: axum::extract::Request,
) -> Response {
    let identity = VideoSubmissionIdentity::new(None);
    let span = tracing::info_span!(target: "ferrum_video_jobs", "video_job", job_id = %identity.request_id());
    async move {
        let started = Instant::now();
        tracing::info!(target: "ferrum_video_jobs", event = "submission_received", "video submission received");
        let response = create_job(&state, request, identity).await.into_response();
        tracing::info!(target: "ferrum_video_jobs", event = "submission_response", http_status = response.status().as_u16(),
            elapsed_ms = started.elapsed().as_millis() as u64, "video submission response ready");
        response
    }.instrument(span).await
}

async fn create_job(
    state: &AppState,
    request: axum::extract::Request,
    identity: VideoSubmissionIdentity,
) -> Result<Response, ServerError> {
    let videos = available(state)?;
    if !videos.service.snapshot().accepting {
        return Err(ServerError::ServiceUnavailable(
            "video worker is not accepting jobs".into(),
        ));
    }
    let reservation = videos.jobs.reserve()?;
    let sdk_request = request
        .headers()
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<mime::Mime>().ok())
        .is_some_and(|v| v.type_() == mime::MULTIPART && v.subtype() == mime::FORM_DATA);
    let submission = request::parse(request, videos, reservation.clone()).await?;
    let seed = submission.parameters().seed;
    let geometry = videos.config.geometry_defaults.duration;
    let response = if let Some(preflight) = videos
        .preflight
        .as_ref()
        .filter(|_| sdk_request || submission.has_remote_reference())
    {
        let spec = submission.preflight(preflight)?;
        let presentation =
            sdk::Presentation::from_geometry(videos.model_name(), spec, sdk_request, geometry);
        let service = videos.service.clone();
        let resolve = videos.output_plan.clone();
        let jobs = videos.jobs.clone();
        let storage = videos.storage.clone();
        jobs.accept(
            identity,
            reservation,
            seed,
            presentation,
            storage,
            move |identity, cancelled| async move {
                let (input, slot) = submission.resolve(cancelled.clone()).await?;
                if *cancelled.borrow() {
                    return Err(registry::PreparationStage::ReferenceValidation
                        .wrap(invalid("video preparation cancelled")));
                }
                let (input, output, _slot) = prepare_output(input, slot, resolve)
                    .await
                    .map_err(|e| registry::PreparationStage::OutputProbe.wrap(e))?;
                Ok(move || service.try_submit_with_identity(identity, input, output))
            },
        )?
    } else {
        let (input, slot) = submission
            .resolve_unaccepted()
            .await
            .map_err(registry::PreparationError::into_server_error)?;
        let (input, output, slot) = prepare_output(input, slot, videos.output_plan.clone()).await?;
        let videos = videos.clone();
        tokio::task::spawn_blocking(move || {
            let presentation =
                sdk::Presentation::new(videos.model_name(), output.spec(), sdk_request, geometry);
            videos
                .jobs
                .submit(slot, seed, presentation, videos.storage.clone(), || {
                    videos
                        .service
                        .try_submit_with_identity(identity, input, output)
                })
        })
        .await
        .map_err(internal)??
    };
    let status = if sdk_request {
        StatusCode::OK
    } else {
        StatusCode::ACCEPTED
    };
    Ok((status, Json(sdk::view(response, sdk_request)?)).into_response())
}

// Keep the admission permit with the blocking codec through completion, even
// when a synchronous HTTP client disconnects during the probe.
async fn prepare_output(
    input: VideoGenerationRequest,
    slot: Arc<tokio::sync::OwnedSemaphorePermit>,
    resolve: VideoOutputPlanResolver,
) -> Result<
    (
        VideoGenerationRequest,
        VideoOutputPlan,
        Arc<tokio::sync::OwnedSemaphorePermit>,
    ),
    ServerError,
> {
    let span = tracing::Span::current();
    tokio::task::spawn_blocking(move || {
        let _entered = span.enter();
        let output = resolve(&input).map_err(|e| match e {
            VideoPlanError::Invalid(message) => invalid(message),
            VideoPlanError::Service(error) => service_error(error),
        })?;
        Ok((input, output, slot))
    })
    .await
    .map_err(internal)?
}
pub(super) async fn get(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Response, ServerError> {
    let videos = available(&state)?;
    let Ok(id) = id.parse() else {
        return Ok(missing());
    };
    Ok(match videos.jobs.get(id) {
        Some(value) => {
            let sdk = value.presentation.as_ref().is_some_and(|p| p.sdk);
            Json(sdk::view(
                videos
                    .jobs
                    .with_output_url(
                        videos.storage.as_ref(),
                        value,
                        publication::UrlRead::Retrieve,
                    )
                    .await?,
                sdk,
            )?)
            .into_response()
        }
        None => missing(),
    })
}
pub(super) async fn delete(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Response, ServerError> {
    let videos = available(&state)?;
    let Ok(id) = id.parse() else {
        return Ok(missing());
    };
    videos.delete_output(id).await?;
    let jobs = videos.jobs.clone();
    let snapshot = tokio::task::spawn_blocking(move || {
        let snapshot = jobs.delete(id)?;
        Ok::<_, ServerError>(snapshot.map(|job| {
            let deleted = jobs.get(id).is_none();
            (job, deleted)
        }))
    })
    .await
    .map_err(internal)??;
    Ok(match snapshot {
        Some((value, deleted)) if value.presentation.as_ref().is_some_and(|p| p.sdk) => {
            Json(serde_json::json!({"id":value.id,"object":"video.deleted","deleted":deleted}))
                .into_response()
        }
        Some((value, _)) => Json(sdk::view(value, false)?).into_response(),
        None => missing(),
    })
}
pub(super) async fn list(
    State(state): State<AppState>,
    query: Result<axum::extract::Query<sdk::ListQuery>, axum::extract::rejection::QueryRejection>,
) -> Result<Response, ServerError> {
    let videos = available(&state)?;
    let axum::extract::Query(query) = query.map_err(invalid)?;
    let limit = query.limit.unwrap_or(20);
    if !(1..=100).contains(&limit) {
        return Err(invalid("limit must be between 1 and 100"));
    }
    let (snapshots, more) = videos.jobs.list(
        query.after,
        matches!(query.order, Some(sdk::Order::Asc)),
        limit,
    )?;
    let first = snapshots.first().map(|s| s.id);
    let last = snapshots.last().map(|s| s.id);
    let mut data = Vec::with_capacity(snapshots.len());
    for snapshot in snapshots {
        data.push(sdk::view(
            videos
                .jobs
                .with_output_url(
                    videos.storage.as_ref(),
                    snapshot,
                    publication::UrlRead::List,
                )
                .await?,
            true,
        )?);
    }
    Ok(Json(serde_json::json!({"object":"list","data":data,"first_id":first,"last_id":last,"has_more":more})).into_response())
}
fn available(state: &AppState) -> Result<&VideoHttpService, ServerError> {
    state
        .videos
        .as_ref()
        .ok_or_else(|| ServerError::ServiceUnavailable("video generator not loaded".into()))
}
fn missing() -> Response {
    (
        StatusCode::NOT_FOUND,
        Json(serde_json::json!({"error":{"message":"video job not found","type":"not_found"}})),
    )
        .into_response()
}
fn invalid(e: impl std::fmt::Display) -> ServerError {
    ServerError::invalid_request(e.to_string(), None)
}
fn capacity(e: impl std::fmt::Display) -> ServerError {
    ServerError::CapacityExceeded(e.to_string())
}
fn internal(e: impl std::fmt::Display) -> ServerError {
    ServerError::InternalError(e.to_string())
}
fn service_error(e: ServiceError) -> ServerError {
    match e.kind() {
        ServiceErrorKind::InvalidRequest => invalid(e),
        ServiceErrorKind::QueueFull => capacity(e),
        ServiceErrorKind::Stopped => ServerError::ServiceUnavailable(e.to_string()),
        _ => internal(e),
    }
}
