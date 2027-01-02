//! Model listing, health and metrics endpoints.

use super::*;

fn auto_config_health_value(auto_config: Option<&ResolvedFerrumConfig>) -> serde_json::Value {
    match auto_config {
        Some(auto_config) => auto_config.effective_config_document(),
        None => {
            match FerrumConfigBuilder::new(RuntimeConfigSnapshot::capture_current()).resolve() {
                Ok(auto_config) => auto_config.effective_config_document(),
                Err(err) => serde_json::json!({
                    "schema_version": 1,
                    "error": err.to_string(),
                }),
            }
        }
    }
}

pub(super) fn admission_health_json(
    engine_status: &EngineStatus,
    scheduler_metrics: &EngineMetrics,
    auto_config: &serde_json::Value,
    runtime_snapshot: Option<&ferrum_types::ExecutorAdmissionSnapshot>,
    runtime_error: Option<&str>,
) -> serde_json::Value {
    let configured = auto_config
        .get("admission")
        .and_then(|value| value.as_object());
    let preflight_effective_max_concurrent = configured
        .and_then(|value| value.get("effective_max_concurrent"))
        .and_then(|value| value.as_u64());
    let effective_max_concurrent = if runtime_error.is_some() {
        None
    } else {
        Some(
            runtime_snapshot
                .map(|snapshot| u64::from(snapshot.maximum_active_sequences()))
                .or(preflight_effective_max_concurrent)
                .unwrap_or_else(|| {
                    (engine_status.active_requests + engine_status.queued_requests)
                        .max(1)
                        .try_into()
                        .unwrap_or(u64::MAX)
                }),
        )
    };
    let active_sequences = runtime_error.is_none().then(|| {
        runtime_snapshot
            .map(|snapshot| u64::from(snapshot.active_sequences()))
            .unwrap_or_else(|| engine_status.active_requests as u64)
    });
    let waiting_requests = runtime_error.is_none().then(|| {
        runtime_snapshot
            .map(|snapshot| u64::from(snapshot.waiting_requests()))
            .unwrap_or_else(|| engine_status.queued_requests as u64)
    });
    serde_json::json!({
        "schema_version": 2,
        "source": if runtime_error.is_some() {
            "runtime_error"
        } else if runtime_snapshot.is_some() {
            "runtime_executor"
        } else {
            "startup_preflight_and_engine_status"
        },
        "runtime_snapshot_available": runtime_snapshot.is_some(),
        "runtime_contract_error": runtime_error,
        "resource_authority": runtime_snapshot
            .and_then(|snapshot| serde_json::to_value(snapshot.planning_model()).ok())
            .unwrap_or(serde_json::Value::Null),
        "effective_max_concurrent": effective_max_concurrent,
        "maximum_active_sequences": runtime_snapshot
            .map(|snapshot| u64::from(snapshot.maximum_active_sequences())),
        "maximum_scheduled_tokens": runtime_snapshot
            .map(|snapshot| snapshot.maximum_scheduled_tokens()),
        "preflight_effective_max_concurrent": preflight_effective_max_concurrent,
        "queue_depth": waiting_requests,
        "active_sequences": active_sequences,
        "active_prefill": runtime_snapshot
            .map(|snapshot| u64::from(snapshot.active_prefill_sequences())),
        "active_decode": runtime_snapshot
            .map(|snapshot| u64::from(snapshot.active_decode_sequences())),
        "current_batch_size": runtime_snapshot
            .and_then(|snapshot| snapshot.current_batch_size())
            .map(u64::from),
        "capacity_blocked_requests": runtime_snapshot
            .and_then(|snapshot| snapshot.capacity_blocked_requests())
            .map(u64::from),
        "rejected_requests_total": 0u64,
        "failed_requests_total": scheduler_metrics.failed_requests,
        "completed_requests_total": scheduler_metrics.successful_requests,
        "avg_queue_wait_time_ms": scheduler_metrics.queue_metrics.avg_queue_wait_time_ms,
        "scheduler_policy": configured
            .and_then(|value| value.get("scheduler_policy"))
            .and_then(|value| value.as_str())
            .unwrap_or("unknown"),
        "phase_detail_source": if runtime_snapshot.is_some() {
            "scheduler_request_index_single_read"
        } else {
            "unavailable"
        },
    })
}

fn admission_prometheus_metrics(admission: &serde_json::Value) -> String {
    let snapshot_available = u8::from(
        admission
            .get("runtime_snapshot_available")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false),
    );
    let mut output = format!("ferrum_admission_runtime_snapshot_available {snapshot_available}\n");
    for (field, metric) in [
        (
            "effective_max_concurrent",
            "ferrum_admission_effective_max_concurrent",
        ),
        (
            "maximum_active_sequences",
            "ferrum_admission_maximum_active_sequences",
        ),
        (
            "maximum_scheduled_tokens",
            "ferrum_admission_maximum_scheduled_tokens",
        ),
        ("queue_depth", "ferrum_admission_queue_depth"),
        (
            "capacity_blocked_requests",
            "ferrum_admission_capacity_blocked_requests",
        ),
        ("active_sequences", "ferrum_admission_active_sequences"),
        ("active_prefill", "ferrum_admission_active_prefill"),
        ("active_decode", "ferrum_admission_active_decode"),
        ("current_batch_size", "ferrum_admission_current_batch_size"),
        (
            "rejected_requests_total",
            "ferrum_admission_rejected_requests_total",
        ),
        (
            "failed_requests_total",
            "ferrum_admission_failed_requests_total",
        ),
        (
            "completed_requests_total",
            "ferrum_admission_completed_requests_total",
        ),
    ] {
        if let Some(value) = admission.get(field).and_then(serde_json::Value::as_u64) {
            output.push_str(&format!("{metric} {value}\n"));
        }
    }
    output
}

pub(super) async fn models_handler(
    State(state): State<AppState>,
) -> std::result::Result<Response, ServerError> {
    let now = chrono::Utc::now().timestamp() as u64;
    let reasoning = state.prompt_template.as_ref().and_then(|template| {
        let supported_efforts = template
            .reasoning_effort_support
            .declared_efforts()
            .map(|efforts| efforts.iter().copied().collect());
        let thinking =
            template
                .supports_thinking_control()
                .then(|| crate::openai::ModelThinkingCapability {
                    default_enabled: state
                        .default_enable_thinking
                        .unwrap_or(template.reasoning_default_enabled),
                });
        (supported_efforts.is_some() || thinking.is_some()).then_some(
            crate::openai::ModelReasoningCapabilities {
                supported_efforts,
                thinking,
            },
        )
    });
    let data = state
        .served_model_registry
        .entries()
        .iter()
        .map(|entry| crate::openai::ModelInfo {
            id: entry.public_name().to_string(),
            object: "model".to_string(),
            created: now,
            owned_by: "ferrum".to_string(),
            max_model_len: (entry.kind() == ServedModelKind::Llm)
                .then(|| state.llm.as_ref().and_then(|llm| llm.context_capacity()))
                .flatten(),
            reasoning: if entry.kind() == ServedModelKind::Llm
                && state
                    .llm
                    .as_ref()
                    .is_some_and(|llm| &llm.config().model.model_id == entry.engine_model_id())
            {
                reasoning.clone()
            } else {
                None
            },
            modalities: entry
                .kind()
                .modalities()
                .iter()
                .map(ToString::to_string)
                .collect(),
            permission: vec![],
            root: entry.parent_public_name().map(ToString::to_string),
            parent: entry.parent_public_name().map(ToString::to_string),
        })
        .collect();

    let models = ModelListResponse {
        object: "list".to_string(),
        data,
    };

    Ok(Json(models).into_response())
}

pub(super) async fn health_handler(
    State(state): State<AppState>,
) -> std::result::Result<Response, ServerError> {
    let engine_status = state.status().await;
    let runtime_admission = match state.llm.as_ref() {
        Some(engine) => engine.admission_snapshot(),
        None => Ok(None),
    };
    let (runtime_admission_snapshot, runtime_admission_error) = match &runtime_admission {
        Ok(snapshot) => (snapshot.as_ref(), None),
        Err(error) => (None, Some(error.to_string())),
    };
    let profile_report = state
        .profile_delivery
        .as_ref()
        .map(|delivery| delivery.report());
    let profile_failed = profile_report
        .as_ref()
        .is_some_and(|report| report.required_error.is_some());
    let profile_degraded = profile_report
        .as_ref()
        .is_some_and(HttpProfileDeliveryReport::is_degraded);
    let unhealthy = runtime_admission_error.is_some()
        || profile_failed
        || state
            .images
            .as_ref()
            .is_some_and(|images| !images.service().is_accepting())
        || state
            .videos
            .as_ref()
            .is_some_and(|videos| !videos.is_accepting());
    let mut health = serde_json::json!({
        "status": if unhealthy { "unhealthy" }
            else if profile_degraded { "degraded" } else { "healthy" },
        "profile_delivery": profile_report.as_ref().map(HttpProfileDeliveryReport::health_json),
        "timestamp": chrono::Utc::now().to_rfc3339(),
        "version": env!("CARGO_PKG_VERSION"),
        "engine": {
            "text_loaded": state.llm.is_some(),
            "text_ready": engine_status.is_ready,
            "active_requests": engine_status.active_requests,
            "queued_requests": engine_status.queued_requests,
        },
        "images":state.images.as_ref().map(ImageHttpService::health),
        "videos":state.videos.as_ref().map(VideoHttpService::health),
    });

    // These snapshots describe the text engine. Without one, their fallback
    // defaults are not evidence of the image runtime, backend, or admission
    // authority. Keep the existing text-health schema when an LLM is loaded.
    if let Some(engine) = &state.llm {
        let scheduler_metrics = state.metrics();
        let runtime_config = RuntimeConfigSnapshot::capture_current();
        let cache_policy = CachePolicy::current();
        let engine_cache = engine.cache_metrics_snapshot();
        let auto_config = auto_config_health_value(state.auto_config.as_ref());
        let admission = admission_health_json(
            &engine_status,
            &scheduler_metrics,
            &auto_config,
            runtime_admission_snapshot,
            runtime_admission_error.as_deref(),
        );
        let text_health = serde_json::json!({
            "reasoning_protocol": state.prompt_template.as_deref().map(ModelChatTemplate::reasoning_capability).unwrap_or_default(),
            "scheduler": {
                "slo": engine.scheduler_slo_snapshot(),
                "total_requests": scheduler_metrics.total_requests,
                "successful_requests": scheduler_metrics.successful_requests,
                "failed_requests": scheduler_metrics.failed_requests,
                "throughput_rps": scheduler_metrics.throughput_rps,
                "avg_wait_time_ms": scheduler_metrics.queue_metrics.avg_queue_wait_time_ms,
                "scheduling_time_ms": scheduler_metrics.performance_breakdown.scheduling_time_ms,
                "model_execution_time_ms": scheduler_metrics
                    .performance_breakdown
                    .model_execution_time_ms,
                "iteration_lock_wait_time_ms": scheduler_metrics
                    .performance_breakdown
                    .other_overhead_time_ms,
            },
            "config": runtime_config,
            "auto_config": auto_config,
            "admission": admission,
            "numerical_execution": engine_cache.as_ref().and_then(|snapshot| snapshot.get("numerical_execution")),
            "kv_storage": engine_cache.as_ref().and_then(|snapshot| snapshot.get("kv_storage")),
            "cache": state.cache.health_json(&cache_policy, engine_cache.as_ref()),
            "execution_attribution": engine.execution_attribution_snapshot(),
            "lora": engine.lora_metrics_snapshot().unwrap_or_else(|| serde_json::json!({
                "enabled": state.served_model_registry.adapter_count() > 0,
                "adapter_count": state.served_model_registry.adapter_count() as u64,
                "active_cache_bindings": 0u64,
                "projection_applications": 0u64,
                "position": "startup-routing",
                "source": "server-lora-registry",
            })),
        });
        if let (Some(health), Some(text_health)) = (health.as_object_mut(), text_health.as_object())
        {
            health.extend(text_health.clone());
        }
    }

    let status = if unhealthy {
        axum::http::StatusCode::SERVICE_UNAVAILABLE
    } else {
        axum::http::StatusCode::OK
    };
    Ok((status, Json(health)).into_response())
}

/// Prometheus metrics endpoint — returns metrics in Prometheus text format.
pub(super) async fn metrics_handler(
    State(state): State<AppState>,
) -> std::result::Result<Response, ServerError> {
    let mut body = match PROM_HANDLE.get() {
        Some(handle) => handle.render(),
        None => "# Prometheus recorder not initialized\n".to_string(),
    };
    if !body.ends_with('\n') {
        body.push('\n');
    }
    let engine_cache = state
        .llm
        .as_ref()
        .and_then(|engine| engine.cache_metrics_snapshot());
    body.push_str(&state.cache.prometheus_metrics(engine_cache.as_ref()));
    let engine_status = state.status().await;
    let scheduler_metrics = state.metrics();
    let auto_config = auto_config_health_value(state.auto_config.as_ref());
    let runtime_admission = match state.llm.as_ref() {
        Some(engine) => engine.admission_snapshot(),
        None => Ok(None),
    };
    let (runtime_admission_snapshot, runtime_admission_error) = match &runtime_admission {
        Ok(snapshot) => (snapshot.as_ref(), None),
        Err(error) => (None, Some(error.to_string())),
    };
    let admission = admission_health_json(
        &engine_status,
        &scheduler_metrics,
        &auto_config,
        runtime_admission_snapshot,
        runtime_admission_error.as_deref(),
    );
    body.push_str(&admission_prometheus_metrics(&admission));

    Ok((
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
        .into_response())
}

pub(super) async fn root_handler() -> std::result::Result<Response, ServerError> {
    let info = serde_json::json!({
        "name": "Ferrum Inference Server",
        "version": env!("CARGO_PKG_VERSION"),
        "api_version": "v1",
        "status": "running"
    });

    Ok(Json(info).into_response())
}
