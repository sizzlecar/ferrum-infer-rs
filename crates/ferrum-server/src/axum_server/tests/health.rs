use super::*;

#[test]
fn unknown_owner_memory_is_not_zero_or_unhealthy() {
    let status = EngineStatus {
        is_ready: true,
        loaded_models: Vec::new(),
        active_requests: 0,
        queued_requests: 0,
        memory_usage: ferrum_types::MemoryObservation::Unknown,
        uptime_seconds: 0,
        last_heartbeat: chrono::Utc::now(),
        version: "test".into(),
    };
    let diagnostic = chat_resource_failure_diagnostics(
        "request",
        "oom",
        "execute",
        "resource_exhausted",
        "device allocation failed",
        1,
        None,
        Some(&status),
    );
    let memory = &diagnostic["nearest_memory_snapshot"];
    assert_eq!(memory["source"], "unavailable");
    assert!(memory["current_bytes"].is_null());
    assert!(memory["high_water_bytes"].is_null());
    for key in ["needed", "available", "capacity"] {
        assert!(diagnostic["capacity"][key].is_null(), "fabricated {key}");
    }
    assert!(status.is_ready);
    assert!(serde_json::to_value(status).unwrap()["memory_usage"].is_null());
}

#[test]
fn admission_health_prefers_runtime_authority_over_preflight_estimate() {
    let engine_status = EngineStatus {
        is_ready: true,
        loaded_models: Vec::new(),
        active_requests: 2,
        queued_requests: 1,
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
        version: "test".to_owned(),
    };
    let runtime = ferrum_types::ExecutorAdmissionSnapshot::new(
        ferrum_types::ExecutionPlanningModel::CompiledPlan,
        ferrum_types::ExecutorAdmissionLimits::new(32, 4096).unwrap(),
        2,
        7,
        23,
        None,
        Some(3),
    )
    .unwrap();
    let admission = admission_health_json(
        &engine_status,
        &EngineMetrics::default(),
        &json!({
            "admission": {
                "effective_max_concurrent": 16,
                "scheduler_policy": "continuous"
            }
        }),
        Some(&runtime),
        None,
    );

    assert_eq!(admission["source"], "runtime_executor");
    assert_eq!(admission["runtime_snapshot_available"], true);
    assert_eq!(admission["resource_authority"], "plan_runtime");
    assert_eq!(admission["effective_max_concurrent"], 32);
    assert_eq!(admission["maximum_active_sequences"], 32);
    assert_eq!(admission["maximum_scheduled_tokens"], 4096);
    assert_eq!(admission["preflight_effective_max_concurrent"], 16);
    assert_eq!(admission["active_sequences"], 30);
    assert_eq!(admission["active_prefill"], 7);
    assert_eq!(admission["active_decode"], 23);
    assert!(admission["current_batch_size"].is_null());
    assert_eq!(admission["queue_depth"], 2);
    assert_eq!(admission["capacity_blocked_requests"], 3);
}

#[test]
fn admission_health_surfaces_runtime_contract_failure_without_preflight_fallback() {
    let engine_status = EngineStatus {
        is_ready: true,
        loaded_models: Vec::new(),
        active_requests: 32,
        queued_requests: 1,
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
        version: "test".to_owned(),
    };
    let admission = admission_health_json(
        &engine_status,
        &EngineMetrics::default(),
        &json!({
            "admission": {
                "effective_max_concurrent": 16,
                "scheduler_policy": "continuous"
            }
        }),
        None,
        Some("active phase count exceeded the runtime ceiling"),
    );

    assert_eq!(admission["source"], "runtime_error");
    assert_eq!(admission["runtime_snapshot_available"], false);
    assert_eq!(admission["preflight_effective_max_concurrent"], 16);
    assert!(admission["effective_max_concurrent"].is_null());
    assert!(admission["queue_depth"].is_null());
    assert_eq!(
        admission["runtime_contract_error"],
        "active phase count exceeded the runtime ceiling"
    );
}

#[tokio::test]
async fn route_health_includes_runtime_config_snapshot() {
    let response = get(router_with_stub("ok"), "/health").await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_json(response).await;
    assert_eq!(body["status"], "healthy");
    assert!(body["config"]["entries"].is_array(), "body: {body}");
    assert_eq!(body["auto_config"]["schema_version"], 1);
    assert!(body["auto_config"]["entries"].is_array(), "body: {body}");
    assert!(body["auto_config"]["admission"].is_object(), "body: {body}");
    assert_eq!(body["admission"]["schema_version"], 2);
    assert!(body["admission"]["effective_max_concurrent"].is_number());
    assert!(body["admission"]["queue_depth"].is_number());
    assert!(body["admission"]["active_sequences"].is_number());
    assert!(body["admission"]["active_prefill"].is_null());
    assert!(body["admission"]["active_decode"].is_null());
    assert!(body["admission"]["current_batch_size"].is_null());
    assert!(body["admission"]["rejected_requests_total"].is_number());
    assert!(body["admission"]["failed_requests_total"].is_number());
    assert!(body["admission"]["completed_requests_total"].is_number());
    assert!(body["admission"]["avg_queue_wait_time_ms"].is_number());
    assert!(body["scheduler"]["avg_wait_time_ms"].is_number());
    assert!(body["scheduler"]["scheduling_time_ms"].is_number());
    assert!(body["scheduler"]["model_execution_time_ms"].is_number());
    assert!(body["scheduler"]["iteration_lock_wait_time_ms"].is_number());
    assert!(
        body["auto_config"]["decisions"].is_array() || body["auto_config"]["error"].is_string(),
        "body: {body}"
    );
}

#[tokio::test]
async fn route_metrics_includes_admission_counters() {
    let response = get(router_with_stub("ok"), "/metrics").await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    for metric in [
        "ferrum_admission_runtime_snapshot_available",
        "ferrum_admission_effective_max_concurrent",
        "ferrum_admission_queue_depth",
        "ferrum_admission_active_sequences",
        "ferrum_admission_rejected_requests_total",
        "ferrum_admission_failed_requests_total",
        "ferrum_admission_completed_requests_total",
    ] {
        assert!(body.contains(metric), "missing {metric}:\n{body}");
    }
    for unavailable_metric in [
        "ferrum_admission_maximum_active_sequences ",
        "ferrum_admission_maximum_scheduled_tokens ",
        "ferrum_admission_capacity_blocked_requests ",
        "ferrum_admission_active_prefill ",
        "ferrum_admission_active_decode ",
        "ferrum_admission_current_batch_size ",
    ] {
        assert!(
            !body.contains(unavailable_metric),
            "unknown metric was encoded as a real value: {unavailable_metric}\n{body}"
        );
    }
}

#[tokio::test]
async fn route_health_includes_engine_lora_metrics_snapshot() {
    let router = AxumServer::from_llm(Arc::new(
        StubLlm::with_lora_metrics(
            "ok",
            json!({
                "enabled": true,
                "adapter_count": 1,
                "active_cache_bindings": 0,
                "projection_applications": 7,
                "position": "real-inference",
                "source": "test-lora",
            }),
        )
        .with_adapter_support(AdapterExecutionSupport::PerSequenceLora),
    ))
    .with_lora_adapters(
        "stub-model",
        vec![LoraAdapterModel::new(
            "sql",
            "stub-model:sql",
            "/tmp/sql-adapter",
        )],
    )
    .unwrap()
    .build_router()
    .unwrap();
    let response = get(router, "/health").await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_json(response).await;
    assert_eq!(body["lora"]["enabled"], true);
    assert_eq!(body["lora"]["adapter_count"], 1);
    assert_eq!(body["lora"]["projection_applications"], 7);
    assert_eq!(body["lora"]["position"], "real-inference");
    assert_eq!(body["lora"]["source"], "test-lora");
}

#[tokio::test]
async fn route_health_includes_engine_execution_attribution_snapshot() {
    let router = AxumServer::from_llm(Arc::new(StubLlm::with_execution_attribution(
            "ok",
            json!({
                "schema": "ferrum.vnext.provider-attribution.v1",
                "attribution_basis": "resolved_plan_and_completed_static_initialization",
                "provider_attribution": {
                    "expected_quant_tensor_count": 400,
                    "attributed_quant_tensor_count": 400,
                    "expected_operation_count": 3,
                    "attributed_operation_count": 3,
                    "expected_item_count": 403,
                    "attributed_item_count": 403,
                    "percent": 100.0,
                    "denominator_sha256": "5e366997e15e1a94d90b1ae07281269e8a46f75904306564d56354c8ebea2e4e"
                },
                "fallback_counts": {"silent": 0, "dense": 0, "legacy": 0}
            }),
        )))
        .build_router().unwrap();
    let response = get(router, "/health").await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_json(response).await;
    assert_eq!(
        body["execution_attribution"]["provider_attribution"]["expected_item_count"],
        403
    );
    assert_eq!(
        body["execution_attribution"]["provider_attribution"]["denominator_sha256"],
        "5e366997e15e1a94d90b1ae07281269e8a46f75904306564d56354c8ebea2e4e"
    );
    assert_eq!(
        body["execution_attribution"]["fallback_counts"],
        json!({"silent": 0, "dense": 0, "legacy": 0})
    );
}

#[tokio::test]
async fn route_overlapping_prompts_without_owner_leave_prefix_metrics_unavailable() {
    for authority in [
        ExecutionPlanningModel::CompiledPlan,
        ExecutionPlanningModel::ExecutorManaged,
    ] {
        let engine = Arc::new(StubLlm {
            planning_model: authority,
            ..StubLlm::new("ok")
        });
        assert!(engine.cache_metrics_snapshot().is_none());
        let state = AppState::default().with_llm(engine.clone());
        let cache = state.cache.clone();
        let router = AxumServer::from_state(state).build_router().unwrap();
        for prompt in ["alpha beta gamma", "alpha beta delta"] {
            let response = post_json(
                router.clone(),
                "/v1/chat/completions",
                json!({
                    "model": "stub-model",
                    "messages": [{"role": "user", "content": prompt}],
                }),
            )
            .await;
            assert_eq!(response.status(), AxumStatusCode::OK);
            let body = response_json(response).await;
            assert_eq!(body["choices"][0]["message"]["content"], "ok");
        }

        let health = response_json(get(router.clone(), "/health").await).await;
        assert_eq!(health["status"], "healthy");
        assert_eq!(health["cache"]["prefix_cache"], Value::Null);
        assert_eq!(health["cache"]["session_cache"]["entries"], 0);
        assert!(cache.sessions.lock().unwrap().is_empty());
        assert_eq!(engine.output_budget.usage().sessions, 0);
        let metrics = response_text(get(router, "/metrics").await).await;
        assert!(!metrics.contains("ferrum_prefix_cache_"), "{metrics}");
        assert!(metrics.contains("ferrum_session_cache_entries 0\n"));
    }
}

#[tokio::test]
async fn route_cache_metrics_preserve_owner_snapshot() {
    let engine_snapshot = json!({
        "position": "real-kv-reuse",
        "source": "llama-family-paged-block-prefix-cache",
        "enabled": true,
        "hits": 7,
        "misses": 3,
        "evictions": 1,
        "saved_prefill_tokens": 64,
        "entries": 5,
        "bytes": 8192,
        "block_size": 16,
        "kv_dtype": "fp16",
        "selected_pipeline_mode": "batch",
        "selected_stage_bridge": "host",
        "stage_count": 2,
    });
    let router = AxumServer::from_llm(Arc::new(StubLlm {
        cache_metrics: Some(engine_snapshot.clone()),
        ..StubLlm::new("ok")
    }))
    .build_router()
    .unwrap();
    let health = response_json(get(router.clone(), "/health").await).await;
    assert_eq!(health["status"], "healthy");
    assert_eq!(health["cache"]["prefix_cache"], engine_snapshot);

    let metrics = response_text(get(router, "/metrics").await).await;
    assert!(metrics.contains("ferrum_prefix_cache_hits_total 7\n"));
    assert!(metrics.contains("ferrum_prefix_cache_misses_total 3\n"));
    assert!(metrics.contains("ferrum_prefix_cache_evictions_total 1\n"));
    assert!(metrics.contains("ferrum_prefix_cache_saved_prefill_tokens_total 64\n"));
    assert!(metrics.contains("ferrum_prefix_cache_entries 5\n"));
    assert!(metrics.contains("ferrum_prefix_cache_bytes 8192\n"));
}

#[tokio::test]
async fn route_cache_metrics_preserve_partial_owner_snapshot_without_filling_gaps() {
    let engine_snapshot = json!({
        "source": "test-owner",
        "enabled": false,
        "hits": 0,
        "bytes": null,
        "reason": "cache disabled",
    });
    let router = AxumServer::from_llm(Arc::new(StubLlm {
        cache_metrics: Some(engine_snapshot.clone()),
        ..StubLlm::new("ok")
    }))
    .build_router()
    .unwrap();
    let health = response_json(get(router.clone(), "/health").await).await;
    assert_eq!(health["status"], "healthy");
    assert_eq!(health["cache"]["prefix_cache"], engine_snapshot);
    let metrics = response_text(get(router, "/metrics").await).await;
    let prefix_metrics: Vec<_> = metrics
        .lines()
        .filter(|line| line.starts_with("ferrum_prefix_cache_"))
        .collect();
    assert_eq!(prefix_metrics, ["ferrum_prefix_cache_hits_total 0"]);
}
