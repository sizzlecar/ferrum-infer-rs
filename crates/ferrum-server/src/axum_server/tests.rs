mod auto_tools_json;
mod chat_options;
mod completions;
mod diagnostics;
mod engine_stop_contract;
mod gemma_thought;
mod harmony_stops;
mod health;
mod history;
mod json_output;
mod lora_execution_support;
mod model_reasoning_metadata;
mod models;
mod multimodal;
mod native_tool_stream;
mod profile_delivery_tests;
mod reasoning_controls;
mod reasoning_json;
mod request_clock_tests;
mod responses_routes;
mod retired_routes;
mod semantic_output;
mod streaming;
mod tool_argument_strictness;
mod tool_calls;
mod tool_length;
mod tool_requests;
mod tool_stream;
mod validation;

use super::chat_request::{
    convert_chat_request, convert_chat_request_with_template_model,
    DEFAULT_GUIDED_TOOL_ARGUMENT_STRING_MAX_LENGTH, INITIAL_FORBIDDEN_TOKEN_TEXTS_METADATA_KEY,
};
use super::replay::{chat_resource_failure_diagnostics, sanitized_chat_request_body};
use super::status::admission_health_json;
use super::structured::validate_json_text_against_schema;
use super::*;
use async_trait::async_trait;
use axum::{
    body::{to_bytes, Body},
    http::{header, Request},
    response::Response,
};
use ferrum_interfaces::engine::{InferenceEngine, LlmInferenceEngine};
use ferrum_types::{
    has_unclosed_thinking_block, parse_reasoning_response_started_in_think, EngineConfig,
    EngineMetrics, EngineStatus, EngineTokenTimingEvidence, ExecutionPlanningModel, FinishReason,
    HealthStatus as EngineHealthStatus, InferenceRequest, InferenceResponse, MemoryUsage, ModelId,
    StreamChunk, TokenId, TokenUsage,
};
use futures::{stream, Stream};
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    pin::Pin,
    sync::{atomic::AtomicUsize, Arc, Mutex},
};
use tower::ServiceExt;

#[test]
fn strip_after_stop_removes_first_boundary() {
    assert_eq!(
        strip_after_stop(
            "KS0214Z\nS0225\nEND0214Z0214Z\nS0225\n",
            &["END0214Z".to_string()]
        ),
        "KS0214Z\nS0225\n"
    );
}

#[test]
fn gpt_oss_harmony_final_is_split_into_reasoning_and_visible_content() {
    let parsed = parse_chat_model_output(
        ModelOutputProtocol::HarmonyGptOss,
        "<|channel|>analysis<|message|>Reason.<|end|>\
             <|start|>assistant<|channel|>final<|message|>Answer.<|return|>",
        false,
        FinishReason::Stop,
    )
    .unwrap();
    assert_eq!(parsed.visible.content, "Answer.");
    assert_eq!(parsed.visible.reasoning.as_deref(), Some("Reason."));
    assert!(parsed.harmony_response.is_none());
}

#[test]
fn gpt_oss_harmony_tool_call_becomes_openai_structured_response() {
    let parsed = parse_chat_model_output(
        ModelOutputProtocol::HarmonyGptOss,
        "<|channel|>analysis<|message|>Need weather.<|end|>\
             <|start|>assistant<|channel|>commentary to=functions.weather\
             <|constrain|>json<|message|>{\"city\":\"Paris\"}<|call|>",
        false,
        FinishReason::Stop,
    )
    .unwrap();
    let response = parsed.harmony_response.unwrap();
    assert_eq!(response.finish_reason.as_deref(), Some("tool_calls"));
    assert_eq!(response.message.tool_calls.len(), 1);
    assert_eq!(response.message.tool_calls[0].function.name, "weather");
    assert_eq!(
        response.message.tool_calls[0].function.arguments,
        "{\"city\":\"Paris\"}"
    );
    assert!(response.message.tool_calls[0].id.starts_with("call_"));
}

#[test]
fn gpt_oss_harmony_accepts_missing_text_terminal_only_for_explicit_truncation() {
    let output = "<|channel|>analysis<|message|>Still reasoning";
    for finish_reason in [FinishReason::Stop, FinishReason::Length] {
        let parsed = parse_chat_model_output(
            ModelOutputProtocol::HarmonyGptOss,
            output,
            false,
            finish_reason,
        )
        .unwrap();
        assert_eq!(parsed.visible.reasoning.as_deref(), Some("Still reasoning"));
        assert!(parsed.visible.content.is_empty());
    }
    for finish_reason in [
        FinishReason::EOS,
        FinishReason::Cancelled,
        FinishReason::Error,
        FinishReason::ContentFilter,
    ] {
        assert!(parse_chat_model_output(
            ModelOutputProtocol::HarmonyGptOss,
            output,
            false,
            finish_reason,
        )
        .is_err());
    }
}

#[tokio::test]
async fn stop_drains_running_server_and_shuts_down_loaded_engine_once() {
    let engine = Arc::new(StubLlm::new("ok"));
    let server = Arc::new(AxumServer::from_llm(engine.clone()));
    let config = ServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        ..ServerConfig::default()
    };
    let server_task = {
        let server = Arc::clone(&server);
        tokio::spawn(async move { server.start(&config).await })
    };
    tokio::time::timeout(std::time::Duration::from_secs(1), async {
        while !server.is_running() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();

    server
        .stop(std::time::Duration::from_secs(1))
        .await
        .unwrap();
    server
        .stop(std::time::Duration::from_secs(1))
        .await
        .unwrap();
    server_task.await.unwrap().unwrap();

    assert_eq!(engine.shutdown_count.load(Ordering::Acquire), 1);
    assert!(!server.is_running());
}

struct StubLlm {
    output_budget: ferrum_output::OutputBudget,
    config: EngineConfig,
    adapter_support: AdapterExecutionSupport,
    planning_model: ExecutionPlanningModel,
    context_capacity: Option<usize>,
    text: String,
    stream_chunks: Option<Vec<String>>,
    stream_final_chunk_separate: bool,
    stream_tail_without_token: bool,
    stream_usage: Option<TokenUsage>,
    api_response: Option<ferrum_types::ApiResponse>,
    finish_reason: FinishReason,
    execution_attribution: Option<Value>,
    cache_metrics: Option<Value>,
    lora_metrics: Option<Value>,
    pending_stream_drop_notify: Option<Arc<Notify>>,
    stream_after_first_gate: Option<Arc<StreamGate>>,
    stream_terminal_error: bool,
    shutdown_count: AtomicUsize,
}

impl StubLlm {
    fn new(text: &str) -> Self {
        let mut config = EngineConfig::default();
        config.model.model_id = ModelId::new("stub-model");
        Self {
            output_budget: ferrum_output::OutputBudget::new(config.output.clone()).unwrap(),
            config,
            adapter_support: AdapterExecutionSupport::Unsupported,
            planning_model: ExecutionPlanningModel::ExecutorManaged,
            text: text.to_string(),
            context_capacity: None,
            stream_chunks: None,
            stream_final_chunk_separate: false,
            stream_tail_without_token: false,
            stream_usage: Some(TokenUsage::new(5, 1)),
            api_response: None,
            finish_reason: FinishReason::EOS,
            execution_attribution: None,
            cache_metrics: None,
            lora_metrics: None,
            pending_stream_drop_notify: None,
            stream_after_first_gate: None,
            stream_terminal_error: false,
            shutdown_count: AtomicUsize::new(0),
        }
    }

    fn without_stream_usage(text: &str) -> Self {
        Self {
            stream_usage: None,
            ..Self::new(text)
        }
    }

    fn with_stream_chunks(chunks: &[&str]) -> Self {
        Self {
            text: chunks.concat(),
            stream_chunks: Some(chunks.iter().map(|chunk| (*chunk).to_string()).collect()),
            stream_usage: Some(TokenUsage::new(5, chunks.len())),
            ..Self::new("")
        }
    }

    fn with_separate_final_stream_chunk(chunks: &[&str]) -> Self {
        Self {
            text: chunks.concat(),
            stream_chunks: Some(chunks.iter().map(|chunk| (*chunk).to_string()).collect()),
            stream_final_chunk_separate: true,
            stream_usage: Some(TokenUsage::new(5, chunks.len())),
            ..Self::new("")
        }
    }

    fn with_tokenless_tail(chunks: &[&str]) -> Self {
        Self {
            stream_tail_without_token: true,
            ..Self::with_separate_final_stream_chunk(chunks)
        }
    }

    fn with_api_response(text: &str, api_response: ferrum_types::ApiResponse) -> Self {
        Self {
            api_response: Some(api_response),
            ..Self::new(text)
        }
    }

    fn with_api_response_and_finish_reason(
        text: &str,
        api_response: ferrum_types::ApiResponse,
        finish_reason: FinishReason,
    ) -> Self {
        Self {
            api_response: Some(api_response),
            finish_reason,
            ..Self::new(text)
        }
    }

    fn with_lora_metrics(text: &str, lora_metrics: Value) -> Self {
        Self {
            lora_metrics: Some(lora_metrics),
            ..Self::new(text)
        }
    }

    fn with_adapter_support(mut self, support: AdapterExecutionSupport) -> Self {
        self.adapter_support = support;
        self
    }

    fn with_execution_attribution(text: &str, execution_attribution: Value) -> Self {
        Self {
            execution_attribution: Some(execution_attribution),
            ..Self::new(text)
        }
    }

    fn with_pending_stream(drop_notify: Arc<Notify>) -> Self {
        Self {
            pending_stream_drop_notify: Some(drop_notify),
            ..Self::new("")
        }
    }
}

fn test_inference_stream(
    source: impl Stream<Item = ferrum_types::Result<StreamChunk>> + Send + 'static,
) -> ferrum_types::Result<ferrum_output::InferenceStream> {
    let budget = ferrum_output::OutputBudget::new(ferrum_types::OutputConfig::default())?;
    let session = budget.try_open_session()?;
    let producer_session = session.clone();
    let mut source = Box::pin(source);
    let wrapped = async_stream::try_stream! {
        while let Some(chunk) = source.next().await {
            yield producer_session.wrap_chunk(chunk?).await?;
        }
    };
    Ok(ferrum_output::InferenceStream::new(
        session,
        Box::pin(wrapped),
    ))
}

fn inference_stream_with_budget(
    budget: &ferrum_output::OutputBudget,
    source: impl Stream<Item = ferrum_types::Result<StreamChunk>> + Send + 'static,
) -> ferrum_types::Result<ferrum_output::InferenceStream> {
    let session = budget.try_open_session()?;
    let producer_session = session.clone();
    let mut source = Box::pin(source);
    let wrapped = async_stream::try_stream! {
        while let Some(chunk) = source.next().await {
            yield producer_session.wrap_chunk(chunk?).await?;
        }
    };
    Ok(ferrum_output::InferenceStream::new(
        session,
        Box::pin(wrapped),
    ))
}

struct PendingDropStream {
    drop_notify: Arc<Notify>,
}

#[derive(Default)]
struct StreamGate {
    entered: Notify,
    resume: Notify,
}

impl Stream for PendingDropStream {
    type Item = ferrum_types::Result<StreamChunk>;

    fn poll_next(
        self: Pin<&mut Self>,
        _cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        std::task::Poll::Pending
    }
}

impl Drop for PendingDropStream {
    fn drop(&mut self) {
        self.drop_notify.notify_one();
    }
}

struct FailingLlm {
    config: EngineConfig,
    fail_after_stream_start: bool,
    infer_failure: ferrum_types::FerrumError,
    stream_start_failure: ferrum_types::FerrumError,
    stream_chunk_failure: ferrum_types::FerrumError,
    output_session: Option<ferrum_output::OutputSession>,
}

impl FailingLlm {
    fn new() -> Self {
        let mut config = EngineConfig::default();
        config.model.model_id = ModelId::new("failing-model");
        Self {
            config,
            fail_after_stream_start: false,
            infer_failure: ferrum_types::FerrumError::internal("stub generation failed"),
            stream_start_failure: ferrum_types::FerrumError::internal("stub stream failed"),
            stream_chunk_failure: ferrum_types::FerrumError::internal("stub stream chunk failed"),
            output_session: None,
        }
    }

    fn after_stream_start() -> Self {
        Self {
            fail_after_stream_start: true,
            ..Self::new()
        }
    }

    fn resource_exhausted() -> Self {
        let failure = ferrum_types::FerrumError::resource_exhausted(
            "admission capacity exhausted while reserving request resources",
        );
        Self {
            infer_failure: failure.clone(),
            stream_start_failure: failure.clone(),
            stream_chunk_failure: failure,
            ..Self::new()
        }
    }

    fn context_length_exceeded() -> Self {
        let failure = ferrum_types::FerrumError::ContextLengthExceeded {
            capacity: 512,
            input_tokens: 500,
            output_tokens: 100,
        };
        Self {
            infer_failure: failure.clone(),
            stream_start_failure: failure,
            ..Self::new()
        }
    }
}

struct CapturingLlm {
    output_budget: ferrum_output::OutputBudget,
    config: EngineConfig,
    adapter_support: AdapterExecutionSupport,
    last_request: Mutex<Option<InferenceRequest>>,
}

impl CapturingLlm {
    fn new() -> Self {
        let mut config = EngineConfig::default();
        config.model.model_id = ModelId::new("qwen3");
        Self {
            output_budget: ferrum_output::OutputBudget::new(config.output.clone()).unwrap(),
            config,
            adapter_support: AdapterExecutionSupport::Unsupported,
            last_request: Mutex::new(None),
        }
    }

    fn with_adapter_support(mut self, support: AdapterExecutionSupport) -> Self {
        self.adapter_support = support;
        self
    }

    fn last_request(&self) -> InferenceRequest {
        self.last_request
            .lock()
            .expect("capture lock")
            .clone()
            .expect("request captured")
    }

    fn has_captured_request(&self) -> bool {
        self.last_request.lock().expect("capture lock").is_some()
    }
}

#[async_trait]
impl InferenceEngine for StubLlm {
    fn cache_metrics_snapshot(&self) -> Option<Value> {
        self.cache_metrics.clone()
    }

    async fn status(&self) -> EngineStatus {
        EngineStatus {
            is_ready: true,
            loaded_models: vec![self.config.model.model_id.clone()],
            active_requests: 0,
            queued_requests: 0,
            memory_usage: ferrum_types::MemoryObservation::Known(MemoryUsage {
                total_bytes: 0,
                used_bytes: 0,
                free_bytes: 0,
                gpu_memory_bytes: None,
                cpu_memory_bytes: None,
                cache_memory_bytes: 0,
                utilization_percent: 0.0,
            }),
            uptime_seconds: 0,
            last_heartbeat: chrono::Utc::now(),
            version: "test".to_string(),
        }
    }

    async fn shutdown(&self) -> ferrum_types::Result<()> {
        self.shutdown_count.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    async fn wait_for_shutdown_completion(&self) -> ferrum_types::Result<()> {
        // This HTTP response fixture has no background execution owners.
        Ok(())
    }

    fn config(&self) -> &EngineConfig {
        &self.config
    }

    fn metrics(&self) -> EngineMetrics {
        EngineMetrics::default()
    }

    async fn health_check(&self) -> EngineHealthStatus {
        EngineHealthStatus::healthy()
    }

    fn execution_attribution_snapshot(&self) -> Option<Value> {
        self.execution_attribution.clone()
    }

    fn lora_metrics_snapshot(&self) -> Option<Value> {
        self.lora_metrics.clone()
    }
}

#[async_trait]
impl InferenceEngine for FailingLlm {
    async fn status(&self) -> EngineStatus {
        EngineStatus {
            is_ready: true,
            loaded_models: vec![self.config.model.model_id.clone()],
            active_requests: 0,
            queued_requests: 0,
            memory_usage: ferrum_types::MemoryObservation::Known(MemoryUsage {
                total_bytes: 0,
                used_bytes: 0,
                free_bytes: 0,
                gpu_memory_bytes: None,
                cpu_memory_bytes: None,
                cache_memory_bytes: 0,
                utilization_percent: 0.0,
            }),
            uptime_seconds: 0,
            last_heartbeat: chrono::Utc::now(),
            version: "test".to_string(),
        }
    }

    async fn shutdown(&self) -> ferrum_types::Result<()> {
        Ok(())
    }

    async fn wait_for_shutdown_completion(&self) -> ferrum_types::Result<()> {
        Ok(())
    }

    fn config(&self) -> &EngineConfig {
        &self.config
    }

    fn metrics(&self) -> EngineMetrics {
        EngineMetrics::default()
    }

    async fn health_check(&self) -> EngineHealthStatus {
        EngineHealthStatus::healthy()
    }
}

#[async_trait]
impl InferenceEngine for CapturingLlm {
    async fn status(&self) -> EngineStatus {
        EngineStatus {
            is_ready: true,
            loaded_models: vec![self.config.model.model_id.clone()],
            active_requests: 0,
            queued_requests: 0,
            memory_usage: ferrum_types::MemoryObservation::Known(MemoryUsage {
                total_bytes: 0,
                used_bytes: 0,
                free_bytes: 0,
                gpu_memory_bytes: None,
                cpu_memory_bytes: None,
                cache_memory_bytes: 0,
                utilization_percent: 0.0,
            }),
            uptime_seconds: 0,
            last_heartbeat: chrono::Utc::now(),
            version: "test".to_string(),
        }
    }

    async fn shutdown(&self) -> ferrum_types::Result<()> {
        Ok(())
    }

    async fn wait_for_shutdown_completion(&self) -> ferrum_types::Result<()> {
        Ok(())
    }

    fn config(&self) -> &EngineConfig {
        &self.config
    }

    fn metrics(&self) -> EngineMetrics {
        EngineMetrics::default()
    }

    async fn health_check(&self) -> EngineHealthStatus {
        EngineHealthStatus::healthy()
    }
}

fn stub_execution_evidence(
    request: &InferenceRequest,
    output_token_count: usize,
) -> Option<InferenceExecutionEvidence> {
    let requested = &request.evidence_request;
    if !requested.capture_prompt_token_ids && !requested.capture_engine_token_timing {
        return None;
    }
    Some(InferenceExecutionEvidence {
        prompt_token_ids: requested
            .capture_prompt_token_ids
            .then(|| vec![TokenId::new(101), TokenId::new(202), TokenId::new(303)])
            .unwrap_or_default(),
        output_token_ids: (0..output_token_count)
            .map(|index| TokenId::new(11 + index as u32))
            .collect(),
        engine_token_timing: requested.capture_engine_token_timing.then(|| {
            EngineTokenTimingEvidence {
                clock_source: "rust_std_instant".to_string(),
                request_start_boundary: request.ingress.map(|anchor| anchor.boundary()),
                wall_anchor_unix_nanos: 1_700_000_000_000_000_000,
                wall_anchor_max_error_nanos: 500,
                decode_ready_nanos_since_request_start: Some(1_000_000),
                token_commit_nanos_since_request_start: (1..=output_token_count)
                    .map(|ordinal| ordinal as u64 * 1_000_000)
                    .collect(),
                decode_stage_intervals: Vec::new(),
            }
        }),
    })
}

#[async_trait]
impl LlmInferenceEngine for StubLlm {
    fn adapter_execution_support(&self) -> AdapterExecutionSupport {
        self.adapter_support
    }

    fn execution_planning_model(&self) -> ExecutionPlanningModel {
        self.planning_model
    }

    fn context_capacity(&self) -> Option<usize> {
        self.context_capacity
    }

    async fn infer(
        &self,
        request: InferenceRequest,
    ) -> ferrum_types::Result<ferrum_output::InferenceOutput> {
        let execution_evidence = stub_execution_evidence(&request, 2);
        ferrum_output::InferenceOutput::new(
            InferenceResponse {
                request_id: request.id,
                text: self.text.clone(),
                tokens: vec![TokenId::new(11), TokenId::new(12)],
                finish_reason: self.finish_reason,
                usage: TokenUsage::new(7, 2),
                latency_ms: 1,
                created_at: chrono::Utc::now(),
                metadata: HashMap::new(),
                api_response: self.api_response.clone(),
                execution_evidence,
            },
            self.output_budget
                .try_open_session()?
                .try_reserve_semantic(0)?,
        )
    }

    async fn infer_stream(
        &self,
        request: InferenceRequest,
    ) -> ferrum_types::Result<ferrum_output::InferenceStream> {
        if let Some(drop_notify) = self.pending_stream_drop_notify.as_ref() {
            return inference_stream_with_budget(
                &self.output_budget,
                PendingDropStream {
                    drop_notify: Arc::clone(drop_notify),
                },
            );
        }
        if let Some(chunks) = &self.stream_chunks {
            let completion_token_count = self
                .stream_usage
                .as_ref()
                .map(|usage| usage.completion_tokens)
                .unwrap_or(chunks.len());
            let execution_evidence = stub_execution_evidence(&request, completion_token_count);
            let request_id = request.id;
            let mut stream_chunks =
                Vec::with_capacity(chunks.len() + usize::from(self.stream_final_chunk_separate));
            let last = chunks.len().saturating_sub(1);
            for (index, text) in chunks.iter().enumerate() {
                let is_final_text_chunk = index == last && !self.stream_final_chunk_separate;
                stream_chunks.push(Ok(StreamChunk {
                    request_id: request_id.clone(),
                    text: text.clone(),
                    token: (!(self.stream_tail_without_token && index == last))
                        .then_some(TokenId::new(11 + index as u32)),
                    finish_reason: is_final_text_chunk.then_some(self.finish_reason),
                    usage: is_final_text_chunk
                        .then(|| self.stream_usage.clone())
                        .flatten(),
                    created_at: chrono::Utc::now(),
                    metadata: HashMap::new(),
                    api_response: is_final_text_chunk
                        .then(|| self.api_response.clone())
                        .flatten(),
                    execution_evidence: is_final_text_chunk
                        .then(|| execution_evidence.clone())
                        .flatten(),
                }));
            }
            if self.stream_final_chunk_separate {
                stream_chunks.push(Ok(StreamChunk {
                    request_id,
                    text: String::new(),
                    token: None,
                    finish_reason: Some(self.finish_reason),
                    usage: self.stream_usage.clone(),
                    created_at: chrono::Utc::now(),
                    metadata: HashMap::new(),
                    api_response: self.api_response.clone(),
                    execution_evidence,
                }));
            }
            if self.stream_terminal_error {
                *stream_chunks.last_mut().expect("nonempty fixture stream") = Err(
                    ferrum_types::FerrumError::internal("fixture generation failed"),
                );
            }
            if let Some(gate) = self.stream_after_first_gate.clone() {
                return inference_stream_with_budget(
                    &self.output_budget,
                    stream::unfold(
                        (stream_chunks.into_iter().enumerate(), gate),
                        |(mut chunks, gate)| async move {
                            let (index, chunk) = chunks.next()?;
                            if index == 1 {
                                gate.entered.notify_one();
                                gate.resume.notified().await;
                            }
                            Some((chunk, (chunks, gate)))
                        },
                    ),
                );
            }
            return inference_stream_with_budget(&self.output_budget, stream::iter(stream_chunks));
        }

        let execution_evidence = stub_execution_evidence(&request, 1);
        let chunk = StreamChunk {
            request_id: request.id,
            text: self.text.clone(),
            token: Some(TokenId::new(11)),
            finish_reason: Some(self.finish_reason),
            usage: self.stream_usage.clone(),
            created_at: chrono::Utc::now(),
            metadata: HashMap::new(),
            api_response: self.api_response.clone(),
            execution_evidence,
        };
        inference_stream_with_budget(&self.output_budget, stream::iter(vec![Ok(chunk)]))
    }
}

#[async_trait]
impl LlmInferenceEngine for FailingLlm {
    async fn infer(
        &self,
        _request: InferenceRequest,
    ) -> ferrum_types::Result<ferrum_output::InferenceOutput> {
        Err(self.infer_failure.clone())
    }

    async fn infer_stream(
        &self,
        request: InferenceRequest,
    ) -> ferrum_types::Result<ferrum_output::InferenceStream> {
        if self.fail_after_stream_start {
            let _request_id = request.id;
            if let Some(session) = &self.output_session {
                return Ok(ferrum_output::InferenceStream::new(
                    session.clone(),
                    Box::pin(stream::iter([Err(self.stream_chunk_failure.clone())])),
                ));
            }
            return test_inference_stream(stream::iter(vec![Err(self
                .stream_chunk_failure
                .clone())]));
        }
        Err(self.stream_start_failure.clone())
    }
}

#[async_trait]
impl LlmInferenceEngine for CapturingLlm {
    fn adapter_execution_support(&self) -> AdapterExecutionSupport {
        self.adapter_support
    }

    async fn infer(
        &self,
        request: InferenceRequest,
    ) -> ferrum_types::Result<ferrum_output::InferenceOutput> {
        *self.last_request.lock().expect("capture lock") = Some(request.clone());
        ferrum_output::InferenceOutput::new(
            InferenceResponse {
                request_id: request.id,
                text: "captured".to_string(),
                tokens: vec![TokenId::new(21)],
                finish_reason: FinishReason::Stop,
                usage: TokenUsage::new(9, 1),
                latency_ms: 1,
                created_at: chrono::Utc::now(),
                metadata: HashMap::new(),
                api_response: None,
                execution_evidence: None,
            },
            self.output_budget
                .try_open_session()?
                .try_reserve_semantic(0)?,
        )
    }

    async fn infer_stream(
        &self,
        request: InferenceRequest,
    ) -> ferrum_types::Result<ferrum_output::InferenceStream> {
        *self.last_request.lock().expect("capture lock") = Some(request.clone());
        let chunk = StreamChunk {
            request_id: request.id,
            text: "captured".to_string(),
            token: Some(TokenId::new(21)),
            finish_reason: Some(FinishReason::Stop),
            usage: Some(TokenUsage::new(9, 1)),
            created_at: chrono::Utc::now(),
            metadata: HashMap::new(),
            api_response: None,
            execution_evidence: None,
        };
        inference_stream_with_budget(&self.output_budget, stream::iter(vec![Ok(chunk)]))
    }
}

fn state_with_stub(text: &str) -> AppState {
    AppState::default().with_llm(Arc::new(StubLlm::new(text)))
}

fn router_with_stub(text: &str) -> Router {
    AxumServer::from_llm(Arc::new(StubLlm::new(text)))
        .build_router()
        .unwrap()
}

fn router_with_stub_and_template(text: &str, template: ModelChatTemplate) -> Router {
    AxumServer::from_llm(Arc::new(StubLlm::new(text)))
        .with_prompt_template(Some(template))
        .build_router()
        .unwrap()
}

fn router_with_stub_and_request_dump_dir(text: &str, request_dump_dir: PathBuf) -> Router {
    AxumServer::from_state(
        AppState::default()
            .with_llm(Arc::new(StubLlm::new(text)))
            .with_request_dump_dir(Some(request_dump_dir)),
    )
    .build_router()
    .unwrap()
}

fn router_with_stub_request_dump_and_profile(
    text: &str,
    request_dump_dir: PathBuf,
    profile_jsonl: PathBuf,
) -> (AxumServer, Router) {
    let server = AxumServer::from_state(
        AppState::default()
            .with_llm(Arc::new(StubLlm::new(text)))
            .with_request_dump_dir(Some(request_dump_dir))
            .with_profile_detail(ferrum_types::ObservabilityProfileDetail::Latency)
            .with_profile_jsonl(Some(profile_jsonl)),
    );
    let router = server.build_router().unwrap();
    (server, router)
}

fn router_with_stub_stream_chunks(chunks: &[&str]) -> Router {
    AxumServer::from_llm(Arc::new(StubLlm::with_stream_chunks(chunks)))
        .build_router()
        .unwrap()
}

fn router_with_stub_finish_reason(text: &str, finish_reason: FinishReason) -> Router {
    AxumServer::from_llm(Arc::new(StubLlm {
        finish_reason,
        ..StubLlm::new(text)
    }))
    .build_router()
    .unwrap()
}

fn router_with_stub_stream_chunks_and_request_dump_dir(
    chunks: &[&str],
    request_dump_dir: PathBuf,
) -> Router {
    AxumServer::from_state(
        AppState::default()
            .with_llm(Arc::new(StubLlm::with_stream_chunks(chunks)))
            .with_request_dump_dir(Some(request_dump_dir)),
    )
    .build_router()
    .unwrap()
}

fn router_with_stub_stream_request_dump_and_profile(
    chunks: &[&str],
    request_dump_dir: PathBuf,
    profile_jsonl: PathBuf,
) -> (AxumServer, Router) {
    let server = AxumServer::from_state(
        AppState::default()
            .with_llm(Arc::new(StubLlm::with_stream_chunks(chunks)))
            .with_request_dump_dir(Some(request_dump_dir))
            .with_profile_detail(ferrum_types::ObservabilityProfileDetail::Latency)
            .with_profile_jsonl(Some(profile_jsonl)),
    );
    let router = server.build_router().unwrap();
    (server, router)
}

fn router_with_stub_separate_final_stream_chunk(chunks: &[&str]) -> Router {
    AxumServer::from_llm(Arc::new(StubLlm::with_separate_final_stream_chunk(chunks)))
        .build_router()
        .unwrap()
}

fn router_with_stub_api_response(text: &str, api_response: ferrum_types::ApiResponse) -> Router {
    AxumServer::from_llm(Arc::new(StubLlm::with_api_response(text, api_response)))
        .build_router()
        .unwrap()
}

fn router_with_stub_api_response_and_finish_reason(
    text: &str,
    api_response: ferrum_types::ApiResponse,
    finish_reason: FinishReason,
) -> Router {
    AxumServer::from_llm(Arc::new(StubLlm::with_api_response_and_finish_reason(
        text,
        api_response,
        finish_reason,
    )))
    .build_router()
    .unwrap()
}

fn weather_tool_api_response() -> ferrum_types::ApiResponse {
    ferrum_types::ApiResponse::Chat(ferrum_types::ApiChatResponse {
        message: ferrum_types::ApiChatMessage {
            role: ferrum_types::ApiMessageRole::Assistant,
            content: String::new(),
            name: None,
            tool_calls: vec![ferrum_types::ApiToolCall {
                id: "call_1".to_string(),
                tool_type: "function".to_string(),
                function: ferrum_types::ApiFunctionCall {
                    name: "weather".to_string(),
                    arguments: "{\"city\":\"Paris\"}".to_string(),
                },
            }],
            tool_call_id: None,
            function_call: None,
        },
        finish_reason: Some("tool_calls".to_string()),
    })
}

fn weather_tool_api_response_with_commentary() -> ferrum_types::ApiResponse {
    let mut response = weather_tool_api_response();
    let ferrum_types::ApiResponse::Chat(chat) = &mut response else {
        unreachable!("weather response is chat")
    };
    chat.message.content = "I will check.".to_string();
    response
}

fn namespaced_tool_api_response() -> ferrum_types::ApiResponse {
    ferrum_types::ApiResponse::Chat(ferrum_types::ApiChatResponse {
        message: ferrum_types::ApiChatMessage {
            role: ferrum_types::ApiMessageRole::Assistant,
            content: String::new(),
            name: None,
            tool_calls: vec![ferrum_types::ApiToolCall {
                id: "call_ns_1".to_string(),
                tool_type: "function".to_string(),
                function: ferrum_types::ApiFunctionCall {
                    name: "collaboration__wait_agent".to_string(),
                    arguments: "{}".to_string(),
                },
            }],
            tool_call_id: None,
            function_call: None,
        },
        finish_reason: Some("tool_calls".to_string()),
    })
}

fn two_tool_api_response() -> ferrum_types::ApiResponse {
    ferrum_types::ApiResponse::Chat(ferrum_types::ApiChatResponse {
        message: ferrum_types::ApiChatMessage {
            role: ferrum_types::ApiMessageRole::Assistant,
            content: String::new(),
            name: None,
            tool_calls: vec![
                ferrum_types::ApiToolCall {
                    id: "call_1".to_string(),
                    tool_type: "function".to_string(),
                    function: ferrum_types::ApiFunctionCall {
                        name: "weather".to_string(),
                        arguments: "{}".to_string(),
                    },
                },
                ferrum_types::ApiToolCall {
                    id: "call_2".to_string(),
                    tool_type: "function".to_string(),
                    function: ferrum_types::ApiFunctionCall {
                        name: "clock".to_string(),
                        arguments: "{}".to_string(),
                    },
                },
            ],
            tool_call_id: None,
            function_call: None,
        },
        finish_reason: Some("tool_calls".to_string()),
    })
}

fn router_with_stub_without_stream_usage(text: &str) -> Router {
    AxumServer::from_llm(Arc::new(StubLlm::without_stream_usage(text)))
        .build_router()
        .unwrap()
}

fn router_without_llm() -> Router {
    AxumServer::from_state(AppState::default())
        .build_router()
        .unwrap()
}

fn router_with_failing_llm() -> Router {
    AxumServer::from_llm(Arc::new(FailingLlm::new()))
        .build_router()
        .unwrap()
}

fn router_with_failing_llm_and_request_dump_dir(request_dump_dir: PathBuf) -> Router {
    AxumServer::from_state(
        AppState::default()
            .with_llm(Arc::new(FailingLlm::new()))
            .with_request_dump_dir(Some(request_dump_dir)),
    )
    .build_router()
    .unwrap()
}

fn router_with_failing_llm_request_dump_and_profile(
    request_dump_dir: PathBuf,
    profile_jsonl: PathBuf,
) -> (AxumServer, Router) {
    let server = AxumServer::from_state(
        AppState::default()
            .with_llm(Arc::new(FailingLlm::new()))
            .with_request_dump_dir(Some(request_dump_dir))
            .with_profile_detail(ferrum_types::ObservabilityProfileDetail::Latency)
            .with_profile_jsonl(Some(profile_jsonl)),
    );
    let router = server.build_router().unwrap();
    (server, router)
}

fn router_with_resource_exhausted_llm_and_request_dump_dir(request_dump_dir: PathBuf) -> Router {
    AxumServer::from_state(
        AppState::default()
            .with_llm(Arc::new(FailingLlm::resource_exhausted()))
            .with_request_dump_dir(Some(request_dump_dir)),
    )
    .build_router()
    .unwrap()
}

fn router_with_stream_chunk_failing_llm() -> Router {
    AxumServer::from_llm(Arc::new(FailingLlm::after_stream_start()))
        .build_router()
        .unwrap()
}

fn router_with_stream_chunk_failing_llm_and_request_dump_dir(request_dump_dir: PathBuf) -> Router {
    AxumServer::from_state(
        AppState::default()
            .with_llm(Arc::new(FailingLlm::after_stream_start()))
            .with_request_dump_dir(Some(request_dump_dir)),
    )
    .build_router()
    .unwrap()
}

fn router_with_capturing_llm() -> (Router, Arc<CapturingLlm>) {
    let engine = Arc::new(CapturingLlm::new());
    let registry = ServedModelRegistry::try_new(
        "qwen3",
        ServedModelKind::Llm,
        vec![
            "qwen3".to_string(),
            "stub-model".to_string(),
            "served-alias".to_string(),
        ],
        vec![],
    )
    .unwrap();
    let router = AxumServer::from_llm(engine.clone())
        .with_served_model_registry(registry)
        .build_router()
        .unwrap();
    (router, engine)
}

fn unique_request_dump_dir(test_name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("ferrum-server-{test_name}-{}", Uuid::new_v4()));
    fs::create_dir_all(&path).expect("create request dump dir");
    path
}

fn unique_profile_jsonl(test_name: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "ferrum-server-{test_name}-{}.jsonl",
        Uuid::new_v4()
    ))
}

fn only_replay_bundle(root: &Path) -> PathBuf {
    let mut dirs = fs::read_dir(root)
        .expect("read request dump dir")
        .filter_map(|entry| {
            let path = entry.expect("dir entry").path();
            path.is_dir().then_some(path)
        })
        .collect::<Vec<_>>();
    dirs.sort();
    assert_eq!(
        dirs.len(),
        1,
        "expected exactly one replay bundle in {root:?}"
    );
    dirs.remove(0)
}

fn read_json_file(path: impl AsRef<Path>) -> Value {
    let path = path.as_ref();
    let text = fs::read_to_string(path).unwrap_or_else(|err| {
        panic!("failed to read {}: {}", path.display(), err);
    });
    serde_json::from_str(&text).unwrap_or_else(|err| {
        panic!("failed to parse {}: {}", path.display(), err);
    })
}

fn read_profile_events(path: &Path) -> Vec<Value> {
    let text = fs::read_to_string(path)
        .unwrap_or_else(|err| panic!("failed to read {}: {}", path.display(), err));
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str::<Value>(line).expect("profile event json"))
        .collect()
}

fn assert_chat_failure_replay_bundle(
    root: &Path,
    expected_phase: &str,
    expected_error_kind: &str,
    expected_message: &str,
) {
    let bundle = only_replay_bundle(root);
    let request = read_json_file(bundle.join("request.json"));
    let request_id = request["request_id"]
        .as_str()
        .expect("request id")
        .to_string();
    let bad_scan = read_json_file(bundle.join("bad_output_scan.json"));
    assert_eq!(bad_scan["request_id"], request_id);
    assert_eq!(bad_scan["failure_kind"], "error");
    assert_eq!(bad_scan["failure_phase"], expected_phase);
    assert_eq!(bad_scan["error_kind"], expected_error_kind);

    let diagnostics = read_json_file(bundle.join("failure_diagnostics.json"));
    assert_eq!(diagnostics["request_id"], request_id);
    assert_eq!(diagnostics["failure_kind"], "error");
    assert_eq!(diagnostics["first_failure_event"]["phase"], expected_phase);
    assert_eq!(
        diagnostics["first_failure_event"]["error_kind"],
        expected_error_kind
    );
    assert_eq!(diagnostics["nearest_request_id"], request_id);
    assert!(diagnostics["log_excerpt"]
        .as_str()
        .expect("log excerpt")
        .contains(expected_message));
    assert!(bundle.join("replay.command.json").is_file());
}

fn assert_chat_success_replay_bundle(
    root: &Path,
    expected_token_ids: &[u32],
    expected_finish_reason: &str,
    expected_output_text: &str,
) {
    let bundle = only_replay_bundle(root);
    let request = read_json_file(bundle.join("request.json"));
    let request_id = request["request_id"]
        .as_str()
        .expect("request id")
        .to_string();
    let prompt_tokens = read_json_file(bundle.join("prompt_token_ids.json"));
    assert_eq!(prompt_tokens["request_id"], request_id);
    assert_eq!(prompt_tokens["token_ids"], json!([101, 202, 303]));
    assert_eq!(prompt_tokens["token_count"], 3);
    assert!(prompt_tokens["unavailable_reason"].is_null());
    let output_tokens = read_json_file(bundle.join("output_token_ids.json"));
    assert_eq!(output_tokens["request_id"], request_id);
    assert_eq!(output_tokens["token_ids"], json!(expected_token_ids));
    assert_eq!(output_tokens["token_count"], expected_token_ids.len());
    assert_eq!(output_tokens["finish_reason"], expected_finish_reason);
    assert!(output_tokens["unavailable_reason"].is_null());

    let bad_scan = read_json_file(bundle.join("bad_output_scan.json"));
    assert_eq!(bad_scan["request_id"], request_id);
    assert_eq!(bad_scan["bad_output"], false);
    assert_eq!(bad_scan["failure_kind"], serde_json::Value::Null);
    assert_eq!(
        bad_scan["output_chars"],
        expected_output_text.chars().count()
    );
    assert_eq!(
        bad_scan["classified_output_sha256"],
        sha256_hex(expected_output_text.as_bytes())
    );

    let output_text_bytes = fs::read(bundle.join("output_text.txt")).unwrap();
    assert_eq!(bad_scan["output_sha256"], sha256_hex(&output_text_bytes));
    let output_text = String::from_utf8(output_text_bytes).unwrap();
    assert!(output_text.contains("[redacted actual output]"));
    assert!(output_text.contains(&format!(
        "sha256={}",
        sha256_hex(expected_output_text.as_bytes())
    )));
    assert!(output_text.contains(&format!("chars={}", expected_output_text.chars().count())));

    let replay_body = read_json_file(bundle.join("replay_body.json"));
    assert_eq!(replay_body["messages"][0]["role"], "user");
    assert_eq!(replay_body["messages"][0]["content"], "[redacted]");
    assert_eq!(replay_body["messages"][0]["content_redacted"], true);

    let replay = read_json_file(bundle.join("replay.command.json"));
    assert_eq!(replay["requires_running_server"], true);
    let argv = replay["argv"].as_array().expect("replay argv");
    assert!(argv.iter().any(|item| item == "--data-binary"));
    assert!(argv.iter().any(|item| {
        item.as_str()
            .is_some_and(|value| value.starts_with('@') && value.ends_with("replay_body.json"))
    }));
    assert_eq!(replay["engine_replay"]["requires_http_server"], false);
    let engine_argv = replay["engine_replay"]["argv"]
        .as_array()
        .expect("engine replay argv");
    assert!(engine_argv.iter().any(|item| item == "replay-bundle"));
}

fn router_with_capturing_llm_and_template(
    template: ModelChatTemplate,
) -> (Router, Arc<CapturingLlm>) {
    router_with_capturing_llm_and_template_default(template, None)
}

fn router_with_capturing_llm_and_template_default(
    template: ModelChatTemplate,
    default_enable_thinking: Option<bool>,
) -> (Router, Arc<CapturingLlm>) {
    let engine = Arc::new(CapturingLlm::new());
    let registry = ServedModelRegistry::try_new(
        "qwen3",
        ServedModelKind::Llm,
        vec!["served-alias".to_string()],
        vec![],
    )
    .unwrap();
    let router = AxumServer::from_llm(engine.clone())
        .with_served_model_registry(registry)
        .with_prompt_template(Some(template))
        .with_default_enable_thinking(default_enable_thinking)
        .build_router()
        .unwrap();
    (router, engine)
}

fn harmony_json_template() -> ModelChatTemplate {
    let mut template = ModelChatTemplate::new(
            "{% for message in messages %}<|start|>{{ message.role }}<|message|>{{ message.content }}<|end|>{% endfor %}{% if add_generation_prompt %}<|start|>assistant{% endif %}",
            "harmony-structured-template",
        );
    template.output_protocol = ModelOutputProtocol::HarmonyGptOss;
    template
}

fn harmony_json_request(stream: bool) -> Value {
    json!({
        "model": "stub-model",
        "messages": [{"role": "user", "content": "Return an answer object."}],
        "stream": stream,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {"answer": {"type": "integer"}},
                    "required": ["answer"],
                    "additionalProperties": false
                }
            }
        }
    })
}

fn prompt_opened_literal_json_template() -> ModelChatTemplate {
    let template = ModelChatTemplate::new(
            "{% for message in messages %}[{{ message.role }}]{{ message.content }}{% endfor %}{% if add_generation_prompt %}<assistant><think>{% endif %}",
            "prompt-opened-text-test",
        );
    assert_eq!(template.output_protocol, ModelOutputProtocol::Text);
    assert_eq!(
        template.reasoning_protocol,
        ModelReasoningProtocol::PromptOpened
    );
    let request = chat_request(json!({"response_format": {"type": "json_object"}}));
    let internal =
        convert_chat_request_with_template_model(&request, "stub-model", Some(&template))
            .expect("convert prompt-opened Text request");
    assert!(internal.prompt.ends_with("<think>"));
    template
}

fn qwen36_chat_template() -> ModelChatTemplate {
    ModelChatTemplate::new(
        include_str!("../../tests/fixtures/chat_template/Qwen__Qwen3.6-35B-A3B/template.jinja"),
        "Qwen/Qwen3.6-35B-A3B",
    )
}

async fn capture_qwen36_tool_history_request(
    reasoning_fields: Value,
    stream: bool,
) -> InferenceRequest {
    let mut assistant = json!({
        "role": "assistant",
        "content": null,
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": {"name": "weather", "arguments": "{\"city\":\"Paris\"}"}
        }]
    });
    assistant
        .as_object_mut()
        .expect("assistant message object")
        .extend(
            reasoning_fields
                .as_object()
                .expect("reasoning fields object")
                .clone(),
        );
    let (router, engine) = router_with_capturing_llm_and_template(qwen36_chat_template());
    let response = post_json(
        router,
        "/v1/chat/completions",
        json!({
            "model": "served-alias",
            "messages": [
                {"role": "user", "content": "Use the weather tool."},
                assistant,
                {"role": "tool", "tool_call_id": "call_1", "content": "sunny"}
            ],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "weather",
                    "description": "Get weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"]
                    }
                }
            }],
            "stream": stream
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    if stream {
        assert!(response_text(response).await.contains("[DONE]"));
    }
    engine.last_request()
}

fn router_with_capturing_lora_llm() -> (Router, Arc<CapturingLlm>) {
    // This fixture proves routing only; numerical adapter application is
    // covered by the model executor's real tensor tests.
    let engine = Arc::new(
        CapturingLlm::new().with_adapter_support(AdapterExecutionSupport::PerSequenceLora),
    );
    let router = AxumServer::from_llm(engine.clone())
        .with_lora_adapters(
            "qwen3",
            vec![LoraAdapterModel::new(
                "sql",
                "qwen3:sql",
                "/tmp/sql-adapter",
            )],
        )
        .unwrap()
        .build_router()
        .unwrap();
    (router, engine)
}

async fn post_json(app: Router, path: &str, body: Value) -> Response {
    app.oneshot(
        Request::builder()
            .method("POST")
            .uri(path)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .expect("request"),
    )
    .await
    .expect("route response")
}

async fn post_json_with_benchmark_correlation(
    app: Router,
    path: &str,
    body: Value,
    correlation: &BenchmarkRequestCorrelation,
) -> Response {
    app.oneshot(
        Request::builder()
            .method("POST")
            .uri(path)
            .header(header::CONTENT_TYPE, "application/json")
            .header(BENCHMARK_RUN_ID_HEADER, &correlation.benchmark_run_id)
            .header(BENCHMARK_CELL_ID_HEADER, &correlation.cell_id)
            .header(
                BENCHMARK_REPEAT_INDEX_HEADER,
                correlation.repeat_index.to_string(),
            )
            .header(BENCHMARK_PHASE_HEADER, correlation.phase.as_str())
            .header(
                BENCHMARK_REQUEST_INDEX_HEADER,
                correlation.request_index.to_string(),
            )
            .body(Body::from(body.to_string()))
            .expect("request"),
    )
    .await
    .expect("route response")
}

async fn post_raw_json(app: Router, path: &str, body: &str) -> Response {
    app.oneshot(
        Request::builder()
            .method("POST")
            .uri(path)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .expect("request"),
    )
    .await
    .expect("route response")
}

async fn get(app: Router, path: &str) -> Response {
    app.oneshot(
        Request::builder()
            .method("GET")
            .uri(path)
            .body(Body::empty())
            .expect("request"),
    )
    .await
    .expect("route response")
}

async fn response_json(response: Response) -> Value {
    let bytes = to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body bytes");
    serde_json::from_slice(&bytes).expect("json body")
}

async fn response_text(response: Response) -> String {
    let bytes = to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body bytes");
    String::from_utf8(bytes.to_vec()).expect("utf8 body")
}

fn responses_sse_json_events(body: &str) -> Vec<Value> {
    body.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).expect("Responses SSE JSON event"))
        .collect()
}

async fn error_json(error: ServerError) -> (AxumStatusCode, Value) {
    let response = error.into_response();
    let status = response.status();
    (status, response_json(response).await)
}

fn assert_openai_stream_error(body: &str, expected_message: &str) {
    assert!(body.contains("data: [DONE]"), "missing DONE: {body}");
    assert!(
        body.contains("\"error\":{\"message\":\""),
        "stream failure should emit OpenAI error envelope: {body}"
    );
    assert!(
        body.contains(expected_message),
        "stream failure should include engine error message {expected_message:?}: {body}"
    );
    assert!(
        body.contains("\"type\":\"internal_server_error\""),
        "stream failure should use internal_server_error: {body}"
    );
    assert!(
        !body.contains("{\"error\":\""),
        "stream failure must not use legacy bare error payload: {body}"
    );
}

fn chat_request(extra: Value) -> ChatCompletionsRequest {
    let mut value = json!({
        "model": "stub-model",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 8
    });
    let obj = value.as_object_mut().unwrap();
    for (k, v) in extra.as_object().unwrap() {
        obj.insert(k.clone(), v.clone());
    }
    serde_json::from_value(value).expect("chat request")
}

fn required_tool_with_strict_response_format_request(stream: bool) -> Value {
    json!({
        "model": "stub-model",
        "messages": [{"role": "user", "content": "Use the weather tool."}],
        "stream": stream,
        "stream_options": stream.then_some(json!({"include_usage": true})),
        "tools": [{
            "type": "function",
            "function": {
                "name": "weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string", "const": "Paris"}},
                    "required": ["city"],
                    "additionalProperties": false
                }
            }
        }],
        "tool_choice": "required",
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "content_answer",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {"answer": {"type": "string", "const": "IGNORED"}},
                    "required": ["answer"],
                    "additionalProperties": false
                }
            }
        }
    })
}
