//! Request timing, benchmark correlation and memory observations.

use super::*;

pub(super) fn benchmark_request_correlation(
    headers: &HeaderMap,
) -> std::result::Result<Option<BenchmarkRequestCorrelation>, ServerError> {
    let header_value = |name: &'static str| {
        headers
            .get(name)
            .map(|value| {
                value.to_str().map_err(|_| {
                    ServerError::invalid_request(
                        format!("{name} must contain visible ASCII text"),
                        Some(name),
                    )
                })
            })
            .transpose()
    };
    BenchmarkRequestCorrelation::from_header_values(
        header_value(BENCHMARK_RUN_ID_HEADER)?,
        header_value(BENCHMARK_CELL_ID_HEADER)?,
        header_value(BENCHMARK_REPEAT_INDEX_HEADER)?,
        header_value(BENCHMARK_PHASE_HEADER)?,
        header_value(BENCHMARK_REQUEST_INDEX_HEADER)?,
    )
    .map_err(|error| ServerError::invalid_request(error, Some(BENCHMARK_RUN_ID_HEADER)))
}

fn extend_benchmark_profile_attributes(
    attributes: &mut BTreeMap<String, serde_json::Value>,
    correlation: Option<&BenchmarkRequestCorrelation>,
) {
    let Some(correlation) = correlation else {
        return;
    };
    attributes.extend([
        (
            "benchmark_run_id".to_string(),
            serde_json::json!(correlation.benchmark_run_id),
        ),
        (
            "cell_id".to_string(),
            serde_json::json!(correlation.cell_id),
        ),
        (
            "repeat_index".to_string(),
            serde_json::json!(correlation.repeat_index),
        ),
        (
            "phase".to_string(),
            serde_json::json!(correlation.phase.as_str()),
        ),
        (
            "request_index".to_string(),
            serde_json::json!(correlation.request_index),
        ),
    ]);
}

#[derive(Clone, Copy, Default)]
pub(super) struct ChatRequestProfileTiming<'a> {
    pub(super) engine_evidence: Option<&'a InferenceExecutionEvidence>,
    pub(super) first_engine_chunk_received_us: Option<u64>,
    pub(super) first_sse_enqueue_us: Option<u64>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn write_chat_request_profile_event(
    state: &AppState,
    request_id: &str,
    benchmark_correlation: Option<&BenchmarkRequestCorrelation>,
    model: &str,
    stream: bool,
    phase: &str,
    started_at: RequestIngressAnchor,
    timing: ChatRequestProfileTiming<'_>,
    output_token_count: usize,
    usage: Option<&TokenUsage>,
    finish_reason: Option<&str>,
    error: Option<ProfileError>,
) -> std::result::Result<(), String> {
    if state.profile_jsonl.is_none() {
        return Ok(());
    }
    let timestamp = chrono::Utc::now();
    let status = if error.is_some() {
        ProfileStatus::Failure
    } else {
        ProfileStatus::Ok
    };
    let duration_us = elapsed_us_since(started_at);
    let mut attributes = BTreeMap::from([
        ("actual_model_smoke".to_string(), serde_json::json!(true)),
        (
            "diagnostic_only".to_string(),
            serde_json::json!(state.profile_detail.diagnostic_only()),
        ),
        (
            "endpoint".to_string(),
            serde_json::json!("/v1/chat/completions"),
        ),
        (
            "e2e_duration_us".to_string(),
            serde_json::json!(duration_us),
        ),
        (
            "request_start_boundary".to_string(),
            serde_json::json!(started_at.boundary().as_str()),
        ),
        (
            "request_start_excludes".to_string(),
            serde_json::json!(
                "body reception, JSON extraction, network transport and client-visible latency"
            ),
        ),
        ("l0_only".to_string(), serde_json::json!(false)),
        (
            "profile_detail".to_string(),
            serde_json::json!(state.profile_detail.as_str()),
        ),
        ("stream".to_string(), serde_json::json!(stream)),
        (
            "output_token_count".to_string(),
            serde_json::json!(output_token_count),
        ),
        (
            "execution_request_id".to_string(),
            serde_json::json!(format!("request.product.{request_id}")),
        ),
    ]);
    extend_benchmark_profile_attributes(&mut attributes, benchmark_correlation);
    if let Some(usage) = usage {
        attributes.insert(
            "prompt_token_count".to_string(),
            serde_json::json!(usage.prompt_tokens),
        );
        attributes.insert(
            "completion_token_count".to_string(),
            serde_json::json!(usage.completion_tokens),
        );
        attributes.insert(
            "total_token_count".to_string(),
            serde_json::json!(usage.total_tokens),
        );
        attributes.insert("token_count_source".to_string(), serde_json::json!("usage"));
    } else {
        attributes.insert(
            "completion_token_count".to_string(),
            serde_json::json!(output_token_count),
        );
        attributes.insert(
            "total_token_count".to_string(),
            serde_json::json!(output_token_count),
        );
        attributes.insert(
            "token_count_source".to_string(),
            serde_json::json!("generated_tokens"),
        );
    }
    if let Some(engine_timing) = timing
        .engine_evidence
        .and_then(|evidence| evidence.engine_token_timing.as_ref())
    {
        engine_timing
            .validate(output_token_count)
            .map_err(|error| format!("invalid engine token timing evidence: {error}"))?;
        attributes.extend(ferrum_types::engine_token_timing_profile_attributes(
            engine_timing,
        ));
    } else if status == ProfileStatus::Ok && state.profile_detail.captures_engine_token_timing() {
        return Err(format!(
            "{} profile completed without required engine token timing evidence",
            state.profile_detail.as_str()
        ));
    }
    if let Some(received_us) = timing.first_engine_chunk_received_us {
        attributes.insert(
            "engine_stream_first_chunk_received_us".to_string(),
            serde_json::json!(received_us),
        );
    }
    if let Some(enqueue_us) = timing.first_sse_enqueue_us {
        attributes.insert(
            "http_first_sse_enqueue_us".to_string(),
            serde_json::json!(enqueue_us),
        );
    }
    if stream {
        attributes.insert(
            "http_stream_flush_unavailable_reason".to_string(),
            serde_json::json!(
                "socket flush completion is outside the axum handler observation boundary"
            ),
        );
    }
    if let Some(reason) = finish_reason {
        attributes.insert("finish_reason".to_string(), serde_json::json!(reason));
    }
    if let Some(error) = error.as_ref() {
        attributes.insert(
            if error.blocking {
                "first_failure_event"
            } else {
                "terminal_failure_event"
            }
            .to_string(),
            serde_json::json!(true),
        );
    }

    let replay = state.request_dump_dir.as_ref().map(|root| {
        let bundle_dir = root.join(request_id);
        ReplayReference {
            command: replay_curl_command(&bundle_dir),
            bundle_dir: Some(root.to_string_lossy().to_string()),
        }
    });
    let resource = error.as_ref().map(|error| ResourceTraceEvent {
        owner_kind: "request".to_string(),
        owner_id: request_id.to_string(),
        resource_kind: "chat_request".to_string(),
        action: ResourceAction::Reject,
        amount: None,
        before: None,
        after: None,
        capacity: Some(1),
        underflow_amount: None,
        reason: Some(error.message.clone()),
        error_kind: Some(error.kind.clone()),
        message: Some(error.message.clone()),
        resource_error_kind: Some(error.kind.clone()),
    });
    let event = FerrumProfileEvent {
        schema_version: OBSERVABILITY_PROFILE_SCHEMA_VERSION,
        ts_unix_nanos: timestamp
            .timestamp_nanos_opt()
            .unwrap_or_else(|| timestamp.timestamp_micros() * 1_000),
        event_id: format!(
            "evt-server-chat-{}-{request_id}",
            if stream { "stream" } else { "sync" }
        ),
        request_id: request_id.to_string(),
        correlation_id: Some(request_id.to_string()),
        entrypoint: ProfileEntrypoint::Serve,
        backend: "actual".to_string(),
        runtime_preset_hash: state
            .auto_config
            .as_ref()
            .map(ResolvedFerrumConfig::runtime_env_hash)
            .unwrap_or_else(|| format!("sha256:{}", sha256_hex(b"serve-profile"))),
        phase: phase.to_string(),
        event_kind: ProfileEventKind::TimedSpan,
        timestamp,
        status,
        model: Some(model.to_string()),
        duration_us: Some(duration_us),
        memory: None,
        resource,
        error,
        replay,
        shape: BTreeMap::from([("batch_size".to_string(), serde_json::json!(1))]),
        backend_detail: None,
        attributes,
    };
    append_profile_event(state, event, false)
}

pub(super) fn maybe_write_first_request_memory_stage(
    state: &AppState,
    request_id: &str,
    benchmark_correlation: Option<&BenchmarkRequestCorrelation>,
    model: &str,
    stream: bool,
    started_at: RequestIngressAnchor,
    before: Option<ProcessMemorySample>,
) -> std::result::Result<(), String> {
    if state.profile_jsonl.is_none() && state.memory_profile_jsonl.is_none() {
        return Ok(());
    }
    if state
        .first_request_memory_recorded
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return Ok(());
    }
    let after = ProcessMemorySampler.sample();
    let memory = after.map(|after| ProcessMemoryObservation::from_samples(before, after));
    let timestamp = chrono::Utc::now();
    let mut attributes = BTreeMap::from([
        ("actual_model_smoke".to_string(), serde_json::json!(true)),
        (
            "diagnostic_only".to_string(),
            serde_json::json!(state.profile_detail.diagnostic_only()),
        ),
        (
            "endpoint".to_string(),
            serde_json::json!("/v1/chat/completions"),
        ),
        ("l0_only".to_string(), serde_json::json!(false)),
        (
            "memory_stage".to_string(),
            serde_json::json!("first_request_done"),
        ),
        (
            "request_start_boundary".to_string(),
            serde_json::json!(started_at.boundary().as_str()),
        ),
        (
            "memory_before_boundary".to_string(),
            serde_json::json!("before_engine_call_after_request_preparation"),
        ),
        (
            "profile_detail".to_string(),
            serde_json::json!(state.profile_detail.as_str()),
        ),
        ("stream".to_string(), serde_json::json!(stream)),
    ]);
    extend_benchmark_profile_attributes(&mut attributes, benchmark_correlation);
    let memory_snapshot = if let Some(memory) = &memory {
        attributes.insert(
            "memory_measurement".to_string(),
            serde_json::json!("process_rss"),
        );
        attributes.insert(
            "process_memory_source".to_string(),
            serde_json::json!(memory.source),
        );
        memory.to_snapshot("process", Some("actual"))
    } else {
        attributes.insert(
            "memory_measurement".to_string(),
            serde_json::json!("not_collected"),
        );
        ferrum_types::MemorySnapshot {
            scope: "process".to_string(),
            backend: Some("actual".to_string()),
            before_bytes: Some(0),
            after_bytes: Some(0),
            current_bytes: Some(0),
            high_water_bytes: Some(0),
            available_bytes: None,
        }
    };
    let replay = state.request_dump_dir.as_ref().map(|root| {
        let bundle_dir = root.join(request_id);
        ReplayReference {
            command: replay_curl_command(&bundle_dir),
            bundle_dir: Some(root.to_string_lossy().to_string()),
        }
    });
    let event = FerrumProfileEvent {
        schema_version: OBSERVABILITY_PROFILE_SCHEMA_VERSION,
        ts_unix_nanos: timestamp
            .timestamp_nanos_opt()
            .unwrap_or_else(|| timestamp.timestamp_micros() * 1_000),
        event_id: format!("evt-server-chat-memory-first-request-{request_id}"),
        request_id: request_id.to_string(),
        correlation_id: Some(request_id.to_string()),
        entrypoint: ProfileEntrypoint::Serve,
        backend: "actual".to_string(),
        runtime_preset_hash: state
            .auto_config
            .as_ref()
            .map(ResolvedFerrumConfig::runtime_env_hash)
            .unwrap_or_else(|| format!("sha256:{}", sha256_hex(b"serve-profile"))),
        phase: "actual_serve_first_request_done".to_string(),
        event_kind: ProfileEventKind::Memory,
        timestamp,
        status: ProfileStatus::Ok,
        model: Some(model.to_string()),
        duration_us: Some(elapsed_us_since(started_at)),
        memory: Some(memory_snapshot),
        resource: None,
        error: None,
        replay,
        shape: BTreeMap::from([("batch_size".to_string(), serde_json::json!(1))]),
        backend_detail: None,
        attributes,
    };
    append_profile_event(state, event, true)
}

pub(super) fn request_memory_sample_before(state: &AppState) -> Option<ProcessMemorySample> {
    (state.profile_jsonl.is_some() || state.memory_profile_jsonl.is_some())
        .then(|| ProcessMemorySampler.sample())
        .flatten()
}

fn append_profile_event(
    state: &AppState,
    event: FerrumProfileEvent,
    include_memory: bool,
) -> std::result::Result<(), String> {
    state
        .profile_delivery
        .as_ref()
        .ok_or_else(|| "HTTP profile delivery was not prepared before publication".to_string())?
        .enqueue(event, include_memory)
        .map_err(|error| error.to_string())
}

pub(super) fn elapsed_us_since(started_at: RequestIngressAnchor) -> u64 {
    started_at
        .instant()
        .elapsed()
        .as_micros()
        .max(1)
        .try_into()
        .unwrap_or(u64::MAX)
}
