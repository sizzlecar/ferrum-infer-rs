use super::*;

#[test]
#[should_panic(expected = "request slot lease dropped without explicit reject or close")]
fn request_slot_lease_drop_without_consumption_panics_in_tests() {
    let engine = test_continuous_engine();
    let _lease = RequestSlotLease::open(
        &engine.active_inner().expect("engine execution is open"),
        RequestId::new(),
    );
}

#[test]
#[should_panic(expected = "sequence state dropped with owned request slot")]
fn sequence_state_drop_with_owned_request_slot_panics_in_tests() {
    let engine = test_continuous_engine();
    let request = policy_request();
    let mut sequence = SequenceState::new(request.clone(), vec![TokenId::new(1)]);
    sequence.request_slot = Some(RequestSlotLease::open(
        &engine.active_inner().expect("engine execution is open"),
        request.id,
    ));
}

#[tokio::test]
async fn scheduler_trace_plan_stats_reports_request_details() {
    let engine = test_continuous_engine();
    let request = policy_request();
    let request_id = request.id.clone();

    engine.scheduler.submit(request.clone()).await.unwrap();
    let batch = engine
        .scheduler
        .next_batch(ferrum_interfaces::BatchHint {
            max_batch_size: 4,
            max_tokens: 4,
            target_latency_ms: None,
            available_memory: None,
            resource_constraints: Default::default(),
        })
        .await
        .expect("batch should schedule submitted request");

    let mut seq = SequenceState::new(
        request,
        vec![
            TokenId::new(10),
            TokenId::new(11),
            TokenId::new(12),
            TokenId::new(13),
        ],
    );
    seq.prefill_tokens_processed = 1;
    {
        let sequences = &engine
            .active_inner()
            .expect("engine execution is open")
            .sequences;
        sequences.insert(request_id.clone(), seq);
    }

    let stats = engine
        .active_inner()
        .expect("engine execution is open")
        .scheduler_trace_plan_stats(&batch);
    assert_eq!(stats.batch_size, 1);
    assert_eq!(stats.prefill_items, 1);
    assert_eq!(stats.prefill_tokens, 4);
    assert_eq!(stats.requests.len(), 1);

    let request_stats = &stats.requests[0];
    assert_eq!(request_stats.request_id, request_id.to_string());
    assert_eq!(request_stats.phase.as_deref(), Some("Prefilling"));
    assert_eq!(request_stats.scheduled_tokens, 4);
    assert_eq!(request_stats.prompt_tokens, Some(4));
    assert_eq!(request_stats.generated_tokens, Some(0));
    assert_eq!(request_stats.prefill_tokens_processed, Some(1));
    assert_eq!(request_stats.prefill_tokens_remaining_before, Some(3));
    assert_eq!(request_stats.is_final_prefill_chunk, Some(true));
}

#[tokio::test]
async fn scheduler_trace_jsonl_resource_events_balance_successful_infer() {
    let trace_path = resource_trace_temp_path("successful-infer");
    let _ = std::fs::remove_file(&trace_path);
    let mut config = EngineConfig::default();
    config.runtime.scheduler_trace_jsonl = Some(trace_path.clone());
    config.runtime.profile_entrypoint = Some(ProfileEntrypoint::Run);
    config.runtime.profile_detail = ObservabilityProfileDetail::Replay;
    config.kv_cache.max_blocks = 128;
    let engine = test_continuous_engine_with_config(config);

    let mut request = policy_request();
    request.sampling_params.max_tokens = 1;
    let request_id = request.id.clone();
    let response = engine.infer(request).await.unwrap();

    assert_eq!(response.response().request_id, request_id);
    assert_eq!(response.response().finish_reason, FinishReason::Length);

    engine.shutdown().await.unwrap();
    let resources = assert_engine_resource_trace_balanced(&trace_path);
    let saw = |kind: &str, action: ResourceAction| {
        resources
            .iter()
            .any(|resource| resource.resource_kind == kind && resource.action == action)
    };

    assert!(saw("request_slot", ResourceAction::RequestOpen));
    assert!(saw("request_slot", ResourceAction::Reserve));
    assert!(saw("request_slot", ResourceAction::Commit));
    assert!(saw("request_slot", ResourceAction::Release));
    assert!(saw("request_slot", ResourceAction::RequestClose));
    assert!(resources
        .iter()
        .all(|resource| resource.resource_kind == "request_slot"));

    let events = read_engine_profile_events(&trace_path);
    let request_open = events
        .iter()
        .find(|event| event.phase == "engine_request_open")
        .expect("request-open timeline event");
    let request_close = events
        .iter()
        .find(|event| event.phase == "engine_request_close")
        .expect("request-close timeline event");
    let terminal_evidence = events
        .iter()
        .find(|event| {
            event.request_id == request_id.to_string()
                && event.phase == "engine_sequence_terminal_evidence"
        })
        .expect("completion token evidence must be traced in replay mode");
    for event in [request_open, request_close] {
        assert!(event
            .attributes
            .get("monotonic_nanos")
            .and_then(serde_json::Value::as_u64)
            .is_some());
        assert!(event
            .attributes
            .get("active_sequence_count")
            .and_then(serde_json::Value::as_u64)
            .is_some());
        assert!(event
            .attributes
            .get("scheduler_snapshot")
            .and_then(serde_json::Value::as_object)
            .is_some());
        assert_eq!(
            event.attributes["active_sequence_count"],
            event.attributes["scheduler_snapshot"]["active_len"]
        );
    }
    assert_eq!(
        request_close.attributes["active_sequence_count"],
        serde_json::json!(0)
    );
    assert_eq!(
        request_close.attributes["scheduler_snapshot"]["active_len"],
        serde_json::json!(0)
    );
    assert_eq!(
        request_close.attributes["scheduler_snapshot"]["completed_total"],
        serde_json::json!(1)
    );
    assert_eq!(
        terminal_evidence.attributes["termination"],
        serde_json::json!("completed")
    );
    assert_eq!(
        terminal_evidence.attributes["finish_reason"],
        serde_json::json!("length")
    );
    assert_eq!(
        terminal_evidence.shape["generated_token_count"],
        serde_json::json!(1)
    );

    let _ = std::fs::remove_file(trace_path);
}
