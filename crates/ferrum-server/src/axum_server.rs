//! Axum-based HTTP server implementation for Ferrum
//!
//! This module provides a concrete implementation of the HttpServer trait
//! using the Axum web framework, with OpenAI-shaped endpoint compatibility.

use crate::{
    chat_template::{
        render_chat_prompt_with_model_template_options_and_compatibility_with_prefill,
        render_chat_prompt_with_tools_and_model_template_compatibility_with_prefill,
        ChatTemplateOptions, ModelChatTemplate, ModelReasoningProtocol, ReasoningEffort,
    },
    model_registry::{LoraAdapterModel, ServedModelKind, ServedModelRegistry},
    openai::*,
    traits::HttpServer,
    types::*,
};
use async_trait::async_trait;
use axum::{
    extract::{rejection::JsonRejection, State},
    http::{HeaderMap, StatusCode as AxumStatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use ferrum_interfaces::{adapter::AdapterExecutionSupport, engine::LlmInferenceEngine};
use ferrum_types::{
    has_unclosed_model_reasoning_block, model_reasoning_markers,
    parse_harmony_response_for_finish_reason, parse_model_reasoning_response,
    should_defer_model_reasoning_stream_delta, EngineMetrics, EngineStatus, FerrumConfigBuilder,
    FerrumError as Error, FerrumProfileEvent, FinishReason, InferenceExecutionEvidence,
    InferenceRequest, InferenceResponse, ModelId, ModelOutputProtocol, ParsedReasoningResponse,
    Priority, ProcessMemoryObservation, ProcessMemorySample, ProcessMemorySampler,
    ProfileEntrypoint, ProfileError, ProfileEventKind, ProfileStatus, ReplayReference, RequestId,
    RequestIngressAnchor, RequestIngressBoundary, ResolvedFerrumConfig, ResourceAction,
    ResourceTraceEvent, ResponseCompletionBoundary, RuntimeConfigSnapshot, SamplingParams,
    StructuredOutputStart, TokenId, TokenUsage, DEFAULT_CHAT_REPETITION_PENALTY,
    DEFAULT_MAX_TOKENS_METADATA_KEY, OBSERVABILITY_PROFILE_SCHEMA_VERSION,
    PROMPT_OPENED_REASONING_METADATA_KEY, THINK_END_TAG, THINK_START_TAG,
};
use ferrum_types::{
    BenchmarkRequestCorrelation, BENCHMARK_CELL_ID_HEADER, BENCHMARK_PHASE_HEADER,
    BENCHMARK_REPEAT_INDEX_HEADER, BENCHMARK_REQUEST_INDEX_HEADER, BENCHMARK_RUN_ID_HEADER,
};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap},
    error::Error as StdError,
    fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, OnceLock,
    },
};
use tokio::sync::Notify;
use tokio_stream::StreamExt;
use tower::ServiceBuilder;
use tower_http::{cors::CorsLayer, trace::TraceLayer};
use tracing::{debug, error, info, span, warn, Level};
use uuid::Uuid;

mod chat;
mod chat_request;
mod chat_stream;
mod completions;
mod images;
mod listener;
mod media_url;
mod output;
mod profile;
mod profile_delivery;
mod projection;
mod replay;
mod responses;
mod session;
mod status;
mod structured;
mod videos;
pub use media_url::MediaUrlPolicy;

pub use images::{ImageHttpConfig, ImageHttpService};
pub use listener::BoundHttpListener;
pub use videos::{
    VideoHttpConfig, VideoHttpService, VideoJobRetention, VideoOutputPlanResolver, VideoPlanError,
};

use chat::{
    chat_completions_handler, chat_completions_handler_with_projection, parse_chat_model_output,
    ChatSyncOutput, ParsedChatModelOutput,
};
use chat_request::{
    convert_chat_request_with_template_model_and_default, request_started_in_reasoning,
    tool_choice_none, tool_choice_required, validate_chat_request, EffectiveChatOutputContract,
};
use completions::completions_handler;
use profile::{
    benchmark_request_correlation, elapsed_us_since, maybe_write_first_request_memory_stage,
    request_memory_sample_before, write_chat_request_profile_event, ChatRequestProfileTiming,
};
use profile_delivery::HttpProfileDelivery;
pub use profile_delivery::{
    HttpJournalScopes, HttpProfileDeliveryReport, HttpProfileJournalReport,
};
use projection::{
    api_chat_request, chat_api_response_from_parsed_generated_text,
    finish_reason_allows_structured_api_response, log_required_tool_choice_failure,
    normalize_structured_response_content, openai_chat_delta_from_api,
    openai_chat_message_from_api, openai_usage_from_token_usage,
    project_typed_tool_response_content, stream_text_delta, strip_after_stop,
};
use replay::{
    chat_resource_failure_kind, replay_curl_command, sha256_hex, write_chat_prompt_token_evidence,
    write_chat_request_completion_replay_bundle, write_chat_request_failure_diagnostics,
    write_chat_request_failure_diagnostics_at_root, write_chat_request_replay_bundle,
};
use session::{CachePolicy, CacheRuntimeState, SessionContext};
use status::{health_handler, metrics_handler, models_handler, root_handler};
use structured::{
    ensure_response_format_supported, structured_response_error_param,
    validate_hard_structured_response, validate_structured_tool_response,
};

const HTTP_TRACE_TARGET: &str = module_path!();
const DEFAULT_SAMPLING_TEMPERATURE: f32 = 0.0;
const DEFAULT_SAMPLING_TOP_P: f32 = 1.0;
const DEFAULT_COMPLETION_MAX_TOKENS: u32 = 4096;

/// Product defaults used when an OpenAI chat request omits sampling fields.
/// The engine composition root consumes the same typed value so its resolved
/// startup plan cannot describe different defaults from the HTTP endpoint.
pub fn default_chat_sampling_params() -> SamplingParams {
    SamplingParams {
        max_tokens: DEFAULT_COMPLETION_MAX_TOKENS as usize,
        temperature: DEFAULT_SAMPLING_TEMPERATURE,
        top_p: DEFAULT_SAMPLING_TOP_P,
        repetition_penalty: DEFAULT_CHAT_REPETITION_PENALTY,
        ..SamplingParams::default()
    }
}

/// Shared Prometheus recorder handle for rendering metrics.
static PROM_HANDLE: std::sync::OnceLock<metrics_exporter_prometheus::PrometheusHandle> =
    std::sync::OnceLock::new();

/// Initialize the Prometheus metrics recorder.
///
/// Must be called once before any `metrics::counter!()` / `histogram!()` calls.
/// Safe to call multiple times — subsequent calls are no-ops.
pub fn init_prometheus_recorder() {
    PROM_HANDLE.get_or_init(|| {
        let builder = metrics_exporter_prometheus::PrometheusBuilder::new();
        let handle = builder
            .install_recorder()
            .expect("Failed to install Prometheus recorder");
        info!("Prometheus metrics recorder installed");
        handle
    });
}

/// Axum-based server implementation.
///
/// The server is built around [`AppState`], which holds the text inference
/// engine. Text handlers return 503 when no engine is loaded.
pub struct AxumServer {
    state: AppState,
    lifecycle: Arc<AxumServerLifecycle>,
}

#[derive(Default)]
struct AxumServerLifecycle {
    shutdown_requested: AtomicBool,
    running: AtomicBool,
    bound_address: Mutex<Option<std::net::SocketAddr>>,
    engines_stopped: AtomicBool,
    shutdown_notify: Notify,
    stopped_notify: Notify,
    stop_lock: tokio::sync::Mutex<()>,
    engine_shutdown: tokio::sync::Mutex<LoadedEngineShutdown>,
    engine_shutdown_error: Mutex<Option<ferrum_types::FerrumError>>,
    profile_detail: Mutex<Option<ferrum_types::ObservabilityProfileDetail>>,
    profile_delivery: Mutex<Option<Arc<HttpProfileDelivery>>>,
    profile_scopes: Mutex<Option<HttpJournalScopes>>,
}

#[derive(Default)]
enum LoadedEngineShutdown {
    #[default]
    Idle,
    Running(tokio::task::JoinHandle<ferrum_types::Result<()>>),
    Finished(ferrum_types::Result<()>),
}

impl AxumServerLifecycle {
    fn request_shutdown(&self) {
        self.shutdown_requested.store(true, Ordering::Release);
        self.shutdown_notify.notify_waiters();
    }

    async fn wait_for_shutdown(&self) {
        loop {
            let notified = self.shutdown_notify.notified();
            if self.shutdown_requested.load(Ordering::Acquire) {
                return;
            }
            notified.await;
        }
    }

    async fn wait_until_stopped(&self) {
        loop {
            let notified = self.stopped_notify.notified();
            if !self.running.load(Ordering::Acquire) {
                return;
            }
            notified.await;
        }
    }
}

struct AxumServerRunGuard {
    lifecycle: Arc<AxumServerLifecycle>,
}

impl Drop for AxumServerRunGuard {
    fn drop(&mut self) {
        *self
            .lifecycle
            .bound_address
            .lock()
            .expect("HTTP bound address") = None;
        self.lifecycle.running.store(false, Ordering::Release);
        self.lifecycle.stopped_notify.notify_waiters();
    }
}

fn single_model_registry(engine_model_id: ModelId, kind: ServedModelKind) -> ServedModelRegistry {
    let public_name = engine_model_id.to_string();
    ServedModelRegistry::try_new(engine_model_id, kind, vec![public_name], vec![])
        .expect("engine config must contain a valid model id")
}

impl AxumServer {
    /// Create a server with a fully populated AppState.
    pub fn from_state(state: AppState) -> Self {
        Self {
            state,
            lifecycle: Arc::new(AxumServerLifecycle::default()),
        }
    }

    /// Convenience constructor for an LLM-only server (chat / completions).
    pub fn from_llm(engine: Arc<dyn LlmInferenceEngine + Send + Sync>) -> Self {
        Self::from_state(AppState::default().with_llm(engine))
    }

    /// Attach the startup auto-configuration decision trace exposed by
    /// `/health`. Constructors keep this optional so tests and embedded
    /// deployments can use the server without a model-specific resolver.
    pub fn with_auto_config(mut self, auto_config: ResolvedFerrumConfig) -> Self {
        self.state = self.state.with_auto_config(auto_config);
        self
    }

    /// Attach the loaded model's prompt template, if available. This keeps
    /// OpenAI request aliases from driving prompt-family selection.
    pub fn with_prompt_template(mut self, prompt_template: Option<ModelChatTemplate>) -> Self {
        self.state = self.state.with_prompt_template(prompt_template);
        self
    }

    /// Set the server-wide reasoning default. Explicit standard effort or
    /// `chat_template_kwargs.enable_thinking` overrides this default.
    pub fn with_default_enable_thinking(mut self, enable_thinking: Option<bool>) -> Self {
        self.state = self.state.with_default_enable_thinking(enable_thinking);
        self
    }

    /// Control the compatibility retry for model templates that reject
    /// non-leading system messages. It is enabled by default.
    pub fn with_interleaved_system_coalescing(mut self, enabled: bool) -> Self {
        self.state = self.state.with_interleaved_system_coalescing(enabled);
        self
    }

    /// Install the public OpenAI model namespace used for request routing and
    /// `/v1/models`. The registry keeps public aliases separate from the
    /// engine's internal model id.
    pub fn with_served_model_registry(mut self, registry: ServedModelRegistry) -> Self {
        self.state = self.state.with_served_model_registry(registry);
        self
    }

    /// Attach startup-loaded LoRA adapter model ids.
    pub fn with_lora_adapters(
        mut self,
        base_model_id: impl Into<String>,
        adapters: Vec<LoraAdapterModel>,
    ) -> ferrum_types::Result<Self> {
        self.state
            .validate_lora_execution_support(!adapters.is_empty())?;
        let base_model_id = base_model_id.into();
        let registry = if self.state.served_model_registry.is_empty() {
            ServedModelRegistry::try_new(
                base_model_id.clone(),
                ServedModelKind::Llm,
                vec![base_model_id],
                adapters,
            )
        } else {
            self.state
                .served_model_registry
                .try_with_lora_adapters(&base_model_id, adapters)
        }
        .map_err(|error| Error::config(error.to_string()))?;
        self.state = self.state.with_served_model_registry(registry);
        Ok(self)
    }

    async fn shutdown_loaded_engines(&self, wait_for_completion: bool) -> ferrum_types::Result<()> {
        let first_result = {
            let mut state = self.lifecycle.engine_shutdown.lock().await;
            if matches!(*state, LoadedEngineShutdown::Idle) {
                let engine = self.state.llm.clone();
                let images = self.state.images.clone();
                let videos = self.state.videos.clone();
                *state = LoadedEngineShutdown::Running(tokio::spawn(async move {
                    let text = match engine {
                        Some(engine) => engine.shutdown().await,
                        None => Ok(()),
                    };
                    let image = match images {
                        Some(images) => images.shutdown().await,
                        None => Ok(()),
                    };
                    let video = match videos {
                        Some(videos) => videos.shutdown().await,
                        None => Ok(()),
                    };
                    text.and(image).and(video)
                }));
            }
            if let LoadedEngineShutdown::Running(task) = &mut *state {
                let result = task.await.unwrap_or_else(|error| {
                    Err(Error::internal(format!(
                        "loaded engine shutdown task failed: {error}"
                    )))
                });
                *state = LoadedEngineShutdown::Finished(result);
            }
            let LoadedEngineShutdown::Finished(result) = &*state else {
                unreachable!("joined original shutdown");
            };
            result.clone()
        };
        let settled = if wait_for_completion {
            // Timeouts and earlier errors leave the original operation intact.
            // Finish observes its terminal cleanup instead of starting it again.
            match &self.state.llm {
                Some(engine) => engine.wait_for_shutdown_completion().await,
                None => Ok(()),
            }
        } else {
            Ok(())
        };
        if wait_for_completion || first_result.is_ok() {
            self.lifecycle
                .engines_stopped
                .store(true, Ordering::Release);
        }
        let result = first_result.and(settled);
        if let Err(error) = &result {
            self.lifecycle
                .engine_shutdown_error
                .lock()
                .unwrap()
                .get_or_insert_with(|| error.clone());
        }
        result
    }

    /// Finish the original shutdown without abandoning its waits at a timeout.
    /// A caller may time out an observation of this future and then continue
    /// awaiting the same future; no second cleanup task or journal is created.
    pub async fn finish_stop(&self) -> ferrum_types::Result<()> {
        self.stop_inner(None).await
    }

    async fn stop_inner(&self, timeout: Option<std::time::Duration>) -> ferrum_types::Result<()> {
        let _stop_guard = self.lifecycle.stop_lock.lock().await;
        info!("Stopping Axum server");
        self.lifecycle.request_shutdown();

        let mut first_error = self.lifecycle.engine_shutdown_error.lock().unwrap().clone();
        if self.lifecycle.running.load(Ordering::Acquire) {
            if let Some(timeout) = timeout {
                if tokio::time::timeout(timeout, self.lifecycle.wait_until_stopped())
                    .await
                    .is_err()
                {
                    first_error.get_or_insert_with(|| {
                        Error::internal(format!(
                            "Axum server did not drain within {} ms",
                            timeout.as_millis()
                        ))
                    });
                }
            } else {
                self.lifecycle.wait_until_stopped().await;
            }
        }

        if !self.lifecycle.engines_stopped.load(Ordering::Acquire) {
            let result = match timeout {
                Some(timeout) => {
                    match tokio::time::timeout(timeout, self.shutdown_loaded_engines(false)).await {
                        Ok(result) => result,
                        Err(_) => Err(Error::internal(format!(
                            "engine shutdown did not complete within {} ms",
                            timeout.as_millis()
                        ))),
                    }
                }
                None => self.shutdown_loaded_engines(true).await,
            };
            match result {
                Ok(()) => self
                    .lifecycle
                    .engines_stopped
                    .store(true, Ordering::Release),
                Err(error) => {
                    if first_error.is_some() {
                        warn!(%error, "additional engine shutdown failure");
                    }
                    first_error.get_or_insert(error);
                }
            }
        }

        // Only drained or never-started HTTP may retire its scopes. An engine
        // error is independent of this component's publication authority.
        if !self.lifecycle.running.load(Ordering::Acquire) {
            let result = match timeout {
                Some(timeout) => {
                    match tokio::time::timeout(timeout, self.close_profile_delivery()).await {
                        Ok(result) => result,
                        Err(_) => Err(Error::internal(format!(
                            "HTTP profile journal close did not finish within {} ms",
                            timeout.as_millis()
                        ))),
                    }
                }
                None => self.close_profile_delivery().await,
            };
            if let Err(error) = result {
                if first_error.is_some() {
                    warn!(%error, "additional HTTP profile close failure");
                }
                first_error.get_or_insert(error);
            }
        }
        first_error.map_or(Ok(()), Err)
    }

    /// Build the router with all routes
    #[allow(dead_code)]
    fn build_router(&self) -> ferrum_types::Result<Router> {
        self.state.validate_image_configuration()?;
        let state = self.prepare_profile_state(self.state.clone())?;
        Ok(self.build_router_with_state(state))
    }

    fn build_router_with_state(&self, app_state: AppState) -> Router {
        let edit_body_limit = images::edit_body_limit(
            app_state
                .images
                .as_ref()
                .map_or(0, |images| images.service().maximum_reference_images()),
        );
        let mut chat = post(chat_completions_handler);
        if app_state
            .prompt_template
            .as_ref()
            .is_some_and(|t| t.supports_image_input)
        {
            // Allow a full-size base64 image plus the ordinary JSON/text envelope.
            let limit = crate::chat_media::image_byte_limit().div_ceil(3) * 4 + 2 * 1024 * 1024;
            chat = chat.layer(axum::extract::DefaultBodyLimit::max(limit));
        }
        Router::new()
            // OpenAI API routes
            .route("/v1/chat/completions", chat)
            .route("/v1/responses", post(responses::responses_handler))
            .route("/v1/completions", post(completions_handler))
            .route("/v1/images/generations", post(images::generations_handler))
            .route("/v1/videos", post(videos::create).get(videos::list))
            .route("/v1/videos/:id", get(videos::get).delete(videos::delete))
            .route("/v1/videos/:id/content", get(videos::content::get))
            .route(
                "/v1/images/edits",
                post(images::edits_handler)
                    .layer(axum::extract::DefaultBodyLimit::max(edit_body_limit)),
            )
            .route("/playground", get(images::playground::page))
            .route("/playground/config", get(images::playground::config))
            .route("/playground/app.js", get(images::playground::javascript))
            .route("/playground/style.css", get(images::playground::stylesheet))
            .route("/v1/models", get(models_handler))
            // Health & observability
            .route("/health", get(health_handler))
            .route("/metrics", get(metrics_handler))
            .route("/", get(root_handler))
            // Apply middleware
            .layer(
                ServiceBuilder::new()
                    .layer(TraceLayer::new_for_http())
                    .layer(CorsLayer::permissive()), // For MVP, allow all origins
            )
            .with_state(app_state)
    }
}

/// Application state for independent text/image services and observability.
#[derive(Clone, Default)]
pub struct AppState {
    pub llm: Option<Arc<dyn LlmInferenceEngine + Send + Sync>>,
    pub images: Option<ImageHttpService>,
    pub videos: Option<VideoHttpService>,
    pub auto_config: Option<ResolvedFerrumConfig>,
    pub prompt_template: Option<Arc<ModelChatTemplate>>,
    pub default_enable_thinking: Option<bool>,
    interleaved_system_coalescing: Option<bool>,
    pub served_model_registry: Arc<ServedModelRegistry>,
    pub request_dump_dir: Option<Arc<PathBuf>>,
    pub profile_jsonl: Option<Arc<PathBuf>>,
    pub profile_detail: ferrum_types::ObservabilityProfileDetail,
    pub profile_journal: ferrum_types::ObservabilityJournalConfig,
    pub memory_profile_jsonl: Option<Arc<PathBuf>>,
    pub first_request_memory_recorded: Arc<AtomicBool>,
    profile_delivery: Option<Arc<HttpProfileDelivery>>,
    cache: Arc<CacheRuntimeState>,
    #[cfg(test)]
    request_construction_observer:
        Option<Arc<dyn Fn(RequestIngressAnchor, &'static str) + Send + Sync>>,
}

impl AppState {
    /// Installs a concrete video service; no model worker is constructed by HTTP.
    pub fn with_videos(mut self, videos: VideoHttpService) -> Self {
        if self.served_model_registry.is_empty() {
            self.served_model_registry = Arc::new(videos.registry());
        }
        self.videos = Some(videos);
        self
    }
    /// Installs the image registry only when no registry was provided. Existing
    /// aliases are never silently rewritten; startup checks their image binding.
    pub fn with_images(mut self, images: ImageHttpService) -> Self {
        if self.served_model_registry.is_empty() {
            self.served_model_registry = Arc::new(images.registry());
        }
        self.images = Some(images);
        self
    }

    fn validate_image_configuration(&self) -> ferrum_types::Result<()> {
        if let Some(videos) = &self.videos {
            let entry = self
                .served_model_registry
                .resolve(videos.model_name(), ServedModelKind::VideoGeneration)
                .ok_or_else(|| {
                    Error::config(
                        "video service requires its explicit VideoGeneration registry entry",
                    )
                })?;
            if entry.adapter().is_some() {
                return Err(Error::config("video service does not support LoRA routing"));
            }
        }
        if self.served_model_registry.entries().iter().any(|entry| {
            entry.kind() == ServedModelKind::VideoGeneration
                && !self
                    .videos
                    .as_ref()
                    .is_some_and(|v| entry.public_name().as_str() == v.model_name())
        }) {
            return Err(Error::config(
                "video registry entry has no matching video service",
            ));
        }
        if let Some(images) = &self.images {
            let entry = self
                .served_model_registry
                .resolve(images.model_name(), ServedModelKind::ImageGeneration)
                .ok_or_else(|| {
                    Error::config(
                        "image service requires its explicit ImageGeneration registry entry",
                    )
                })?;
            if entry.adapter().is_some() {
                return Err(Error::config("image service does not support LoRA routing"));
            }
        }
        if self.served_model_registry.entries().iter().any(|entry| {
            entry.kind() == ServedModelKind::ImageGeneration
                && !self
                    .images
                    .as_ref()
                    .is_some_and(|images| entry.public_name().as_str() == images.model_name())
        }) {
            return Err(Error::config(
                "image registry entry has no matching image service",
            ));
        }
        Ok(())
    }

    fn validate_lora_execution_support(&self, has_adapters: bool) -> ferrum_types::Result<()> {
        if has_adapters {
            self.llm
                .as_ref()
                .map(|engine| engine.adapter_execution_support())
                .unwrap_or(AdapterExecutionSupport::Unsupported)
                .require_lora()?;
        }
        Ok(())
    }

    pub fn with_llm(mut self, engine: Arc<dyn LlmInferenceEngine + Send + Sync>) -> Self {
        if self.served_model_registry.is_empty() {
            self.served_model_registry = Arc::new(single_model_registry(
                engine.config().model.model_id.clone(),
                ServedModelKind::Llm,
            ));
        }
        self.llm = Some(engine);
        self
    }
    pub fn with_auto_config(mut self, auto_config: ResolvedFerrumConfig) -> Self {
        self.auto_config = Some(auto_config);
        self
    }

    pub fn with_prompt_template(mut self, prompt_template: Option<ModelChatTemplate>) -> Self {
        self.prompt_template = prompt_template.map(Arc::new);
        self
    }

    pub fn with_default_enable_thinking(mut self, enable_thinking: Option<bool>) -> Self {
        self.default_enable_thinking = enable_thinking;
        self
    }

    pub fn with_interleaved_system_coalescing(mut self, enabled: bool) -> Self {
        self.interleaved_system_coalescing = Some(enabled);
        self
    }

    pub fn with_served_model_registry(mut self, registry: ServedModelRegistry) -> Self {
        self.served_model_registry = Arc::new(registry);
        self
    }

    pub fn with_request_dump_dir(mut self, request_dump_dir: Option<PathBuf>) -> Self {
        self.request_dump_dir = request_dump_dir.map(Arc::new);
        self
    }

    pub fn with_profile_jsonl(mut self, profile_jsonl: Option<PathBuf>) -> Self {
        self.profile_jsonl = profile_jsonl.map(Arc::new);
        self.profile_delivery = None;
        self
    }

    pub fn with_profile_detail(
        mut self,
        profile_detail: ferrum_types::ObservabilityProfileDetail,
    ) -> Self {
        self.profile_detail = profile_detail;
        self.profile_delivery = None;
        self
    }

    pub fn with_profile_journal(
        mut self,
        config: ferrum_types::ObservabilityJournalConfig,
    ) -> Self {
        self.profile_journal = config;
        self.profile_delivery = None;
        self
    }

    pub fn with_memory_profile_jsonl(mut self, memory_profile_jsonl: Option<PathBuf>) -> Self {
        self.memory_profile_jsonl = memory_profile_jsonl.map(Arc::new);
        self.profile_delivery = None;
        self
    }

    /// Report the loaded text engine status, or an unavailable status.
    async fn status(&self) -> EngineStatus {
        if let Some(e) = &self.llm {
            return e.status().await;
        }
        EngineStatus {
            is_ready: false,
            loaded_models: vec![],
            active_requests: 0,
            queued_requests: 0,
            memory_usage: ferrum_types::MemoryObservation::Unknown,
            uptime_seconds: 0,
            last_heartbeat: chrono::Utc::now(),
            version: env!("CARGO_PKG_VERSION").to_string(),
        }
    }

    fn metrics(&self) -> EngineMetrics {
        if let Some(e) = &self.llm {
            return e.metrics();
        }
        EngineMetrics {
            total_requests: 0,
            successful_requests: 0,
            failed_requests: 0,
            avg_request_latency_ms: 0.0,
            p95_request_latency_ms: 0.0,
            p99_request_latency_ms: 0.0,
            throughput_rps: 0.0,
            tokens_per_second: 0.0,
            queue_metrics: Default::default(),
            resource_utilization: Default::default(),
            error_stats: Default::default(),
            performance_breakdown: Default::default(),
        }
    }
}

#[async_trait]
impl HttpServer for AxumServer {
    async fn start(&self, config: &ServerConfig) -> ferrum_types::Result<()> {
        self.start_inner(config, None, |_| {}).await
    }

    async fn stop(&self, timeout: std::time::Duration) -> ferrum_types::Result<()> {
        self.stop_inner(Some(timeout)).await
    }

    fn is_running(&self) -> bool {
        self.lifecycle.running.load(Ordering::Acquire)
    }

    fn address(&self) -> Option<std::net::SocketAddr> {
        *self
            .lifecycle
            .bound_address
            .lock()
            .expect("HTTP bound address")
    }

    fn register_handler(
        &mut self,
        _path: &str,
        _method: HttpMethod,
        _handler: Box<dyn crate::traits::RequestHandler>,
    ) {
        // For MVP, routes are static
        unimplemented!("Dynamic handler registration not implemented in MVP")
    }

    fn register_middleware(&mut self, _middleware: Box<dyn crate::traits::Middleware>) {
        // For MVP, middleware is static
        unimplemented!("Dynamic middleware registration not implemented in MVP")
    }

    fn get_metrics(&self) -> ServerMetrics {
        // Return empty metrics for MVP
        ServerMetrics {
            total_requests: 0,
            requests_by_endpoint: std::collections::HashMap::new(),
            requests_by_status: std::collections::HashMap::new(),
            avg_response_time_ms: 0.0,
            p95_response_time_ms: 0.0,
            p99_response_time_ms: 0.0,
            active_connections: 0,
            bytes_sent: 0,
            bytes_received: 0,
            error_rate: 0.0,
            uptime_seconds: 0,
        }
    }

    async fn health_check(&self) -> HealthStatus {
        if self
            .state
            .images
            .as_ref()
            .is_some_and(|images| !images.service().is_accepting())
            || self
                .state
                .videos
                .as_ref()
                .is_some_and(|videos| !videos.is_accepting())
        {
            return HealthStatus::Unhealthy;
        }
        match self.profile_delivery_report() {
            Some(report) if report.required_error.is_some() => HealthStatus::Unhealthy,
            Some(report) if report.is_degraded() => HealthStatus::Degraded,
            _ => HealthStatus::Healthy,
        }
    }
}

fn json_rejection_detail(rejection: &JsonRejection) -> String {
    const MAX_DETAIL_CHARS: usize = 512;

    let mut details = Vec::new();
    let mut current: Option<&(dyn StdError + 'static)> = Some(rejection);
    while let Some(error) = current {
        let detail = error.to_string();
        if !detail.is_empty() && details.last() != Some(&detail) {
            details.push(detail);
        }
        current = error.source();
    }

    details.join(": ").chars().take(MAX_DETAIL_CHARS).collect()
}

fn stream_validation_error_message(error: ServerError) -> String {
    match error {
        ServerError::InternalError(message)
        | ServerError::ServiceUnavailable(message)
        | ServerError::ContextLengthExceeded(message)
        | ServerError::InvalidRequest { message, .. }
        | ServerError::UnsupportedFeature { message, .. }
        | ServerError::CapacityExceeded(message)
        | ServerError::RequestTimeout(message) => message,
    }
}

fn server_error_from_ferrum_error(error: Error) -> ServerError {
    match error {
        Error::RequestValidation { message } => ServerError::invalid_request(message, None),
        error @ Error::ContextLengthExceeded { .. } => {
            ServerError::ContextLengthExceeded(error.to_string())
        }
        Error::ResourceExhausted { message } => ServerError::ServiceUnavailable(message),
        other => ServerError::InternalError(other.to_string()),
    }
}

fn stream_error_payload(
    message: impl Into<String>,
    error_type: &str,
    param: Option<&str>,
) -> OpenAiError {
    OpenAiError {
        error: OpenAiErrorDetail {
            message: message.into(),
            error_type: error_type.to_string(),
            param: param.map(str::to_string),
            code: None,
        },
    }
}

fn resolve_request_model<'a>(
    state: &'a AppState,
    request_model: &str,
    required_kind: ServedModelKind,
) -> std::result::Result<(ModelId, Option<&'a LoraAdapterModel>), ServerError> {
    let registry = &state.served_model_registry;
    if registry.is_empty() {
        return Ok((ModelId::new(request_model), None));
    }
    let entry = registry
        .resolve(request_model, required_kind)
        .ok_or_else(|| {
            ServerError::invalid_request(format!("unknown model: {request_model}"), Some("model"))
        })?;
    state
        .validate_lora_execution_support(entry.adapter().is_some())
        .map_err(|error| ServerError::unsupported_feature(error.to_string(), Some("model")))?;
    Ok((entry.engine_model_id().clone(), entry.adapter()))
}

fn apply_served_model_resolution(
    inference_request: &mut InferenceRequest,
    engine_model_id: ModelId,
    adapter: Option<&LoraAdapterModel>,
) {
    inference_request.model_id = engine_model_id;
    if let Some(adapter) = adapter {
        inference_request.metadata.insert(
            "ferrum_lora_adapter".to_string(),
            serde_json::json!(adapter.name),
        );
        inference_request.metadata.insert(
            "ferrum_lora_model_id".to_string(),
            serde_json::json!(adapter.model_id),
        );
        inference_request.metadata.insert(
            "ferrum_lora_path".to_string(),
            serde_json::json!(adapter.path),
        );
    }
}

/// Server error type for HTTP responses
#[derive(Debug)]
enum ServerError {
    InvalidRequest {
        message: String,
        param: Option<String>,
    },
    UnsupportedFeature {
        message: String,
        param: Option<String>,
    },
    InternalError(String),
    ContextLengthExceeded(String),
    ServiceUnavailable(String),
    CapacityExceeded(String),
    RequestTimeout(String),
}

impl ServerError {
    fn invalid_request(message: impl Into<String>, param: Option<&str>) -> Self {
        Self::InvalidRequest {
            message: message.into(),
            param: param.map(str::to_string),
        }
    }

    fn unsupported_feature(message: impl Into<String>, param: Option<&str>) -> Self {
        Self::UnsupportedFeature {
            message: message.into(),
            param: param.map(str::to_string),
        }
    }
}

impl IntoResponse for ServerError {
    fn into_response(self) -> Response {
        let code = matches!(&self, ServerError::ContextLengthExceeded(_))
            .then(|| "context_length_exceeded".to_owned());
        let (status, message, error_type, param) = match self {
            ServerError::ContextLengthExceeded(message) => (
                AxumStatusCode::BAD_REQUEST,
                message,
                "invalid_request_error",
                None,
            ),
            ServerError::InvalidRequest { message, param } => (
                AxumStatusCode::BAD_REQUEST,
                message,
                "invalid_request_error",
                param,
            ),
            ServerError::UnsupportedFeature { message, param } => (
                AxumStatusCode::BAD_REQUEST,
                message,
                "invalid_request_error",
                param,
            ),
            ServerError::InternalError(msg) => (
                AxumStatusCode::INTERNAL_SERVER_ERROR,
                msg,
                "internal_server_error",
                None,
            ),
            ServerError::ServiceUnavailable(msg) => (
                AxumStatusCode::SERVICE_UNAVAILABLE,
                msg,
                "service_unavailable_error",
                None,
            ),
            ServerError::CapacityExceeded(msg) => (
                AxumStatusCode::TOO_MANY_REQUESTS,
                msg,
                "rate_limit_error",
                None,
            ),
            ServerError::RequestTimeout(msg) => (
                AxumStatusCode::REQUEST_TIMEOUT,
                msg,
                "request_timeout_error",
                None,
            ),
        };

        let error = OpenAiError {
            error: OpenAiErrorDetail {
                message,
                error_type: error_type.to_string(),
                param,
                code,
            },
        };

        (status, Json(error)).into_response()
    }
}

impl std::fmt::Display for MessageRole {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MessageRole::System => write!(f, "system"),
            MessageRole::User => write!(f, "user"),
            MessageRole::Assistant => write!(f, "assistant"),
            MessageRole::Function => write!(f, "function"),
            MessageRole::Tool => write!(f, "tool"),
        }
    }
}

/// Convert FinishReason to OpenAI API string
fn finish_reason_to_string(reason: &FinishReason) -> String {
    match reason {
        FinishReason::Length => "length".to_string(),
        FinishReason::Stop => "stop".to_string(),
        FinishReason::EOS => "stop".to_string(),
        FinishReason::Cancelled => "cancelled".to_string(),
        FinishReason::Error => "error".to_string(),
        FinishReason::ContentFilter => "content_filter".to_string(),
    }
}

#[cfg(test)]
mod tests;
