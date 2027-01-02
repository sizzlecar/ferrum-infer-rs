use super::*;

pub(super) fn vnext_profile_test_event() -> (
    ferrum_runtime::RunId,
    ferrum_runtime::RequestIdentity,
    ferrum_runtime::ExecutionEvent,
) {
    vnext_profile_test_event_for_request("request.vnext.engine-profile-test")
}

fn vnext_profile_test_event_for_request(
    request_identity: &str,
) -> (
    ferrum_runtime::RunId,
    ferrum_runtime::RequestIdentity,
    ferrum_runtime::ExecutionEvent,
) {
    use ferrum_runtime::{
        ExecutionEvent, ExecutionEventDetail, ExecutionEventKind, ExecutionIdentityEnvelope,
        ExecutionIdentityParts, ExecutionPhase, MonotonicTimestamp, RequestIdentity, RunId, SpanId,
        EXECUTION_IDENTITY_VERSION,
    };

    let run_id = RunId::new("run.vnext.engine-profile-test").unwrap();
    let request_id = RequestIdentity::new(request_identity).unwrap();
    let event = ExecutionEvent::new(
        MonotonicTimestamp {
            nanos_since_run_start: 1,
        },
        ExecutionPhase::Resolution,
        ExecutionEventKind::RequestAccepted,
        ExecutionIdentityEnvelope::new(ExecutionIdentityParts {
            version: EXECUTION_IDENTITY_VERSION,
            run_id: run_id.clone(),
            request_id: request_id.clone(),
            sequence: 1,
            plan_id: None,
            plan_hash: None,
            frame_id: None,
            node_invocation_id: None,
            node_id: None,
            operation_id: None,
            provider_id: None,
            device_id: None,
            resource_pool_id: None,
            resource_pool_identity_fingerprint: None,
            provisioning_run_id: None,
            provisioning_request_id: None,
            transaction_id: None,
            active_sequence_slot: None,
            admission_generation: None,
            activation_epoch: None,
            runtime_implementation_fingerprint: None,
            active_sequence_fingerprint: None,
            completed_sequence_fingerprint: None,
            aborted_sequence_fingerprint: None,
            resource_id: None,
            resource_generation: None,
            resource_batch_fingerprint: None,
            span_id: SpanId::new("vnext/request/engine-profile-test").unwrap(),
            parent_span_id: None,
            async_links: Vec::new(),
        })
        .unwrap(),
        ExecutionEventDetail::MonotonicClockAnchor {
            clock_source: "rust_std_instant".to_string(),
            wall_anchor_unix_nanos: 1_700_000_000_000_000_000,
            max_error_nanos: 400,
        },
    )
    .unwrap();
    (run_id, request_id, event)
}

fn vnext_profile_test_operation_event() -> ferrum_runtime::ExecutionEvent {
    use ferrum_runtime::{
        DeviceId, ExecutionEvent, ExecutionEventDetail, ExecutionEventKind, ExecutionFrameId,
        ExecutionIdentityEnvelope, ExecutionIdentityParts, ExecutionPhase, MonotonicTimestamp,
        NodeId, NodeInvocationId, OperationId, PlanHash, PlanId, ProviderId, RequestIdentity,
        ResourcePoolId, RunId, SpanId, TransactionId, EXECUTION_IDENTITY_VERSION,
    };

    let fingerprint = |digit: char| digit.to_string().repeat(64);
    let plan_hash: PlanHash = serde_json::from_value(serde_json::json!(fingerprint('0'))).unwrap();
    ExecutionEvent::new(
        MonotonicTimestamp {
            nanos_since_run_start: 3,
        },
        ExecutionPhase::Execution,
        ExecutionEventKind::OperationSubmitted,
        ExecutionIdentityEnvelope::new(ExecutionIdentityParts {
            version: EXECUTION_IDENTITY_VERSION,
            run_id: RunId::new("run.vnext.engine-profile-test").unwrap(),
            request_id: RequestIdentity::new("request.vnext.engine-profile-test").unwrap(),
            sequence: 3,
            plan_id: Some(PlanId::new("plan/vnext/engine-profile-test").unwrap()),
            plan_hash: Some(plan_hash),
            frame_id: Some(ExecutionFrameId::try_from(1).unwrap()),
            node_invocation_id: Some(NodeInvocationId::try_from(1).unwrap()),
            node_id: Some(NodeId::new("node/vnext/engine-profile-test").unwrap()),
            operation_id: Some(OperationId::new("operation/vnext/engine-profile-test").unwrap()),
            provider_id: Some(ProviderId::new("provider/vnext/engine-profile-test").unwrap()),
            device_id: Some(DeviceId::new("device/vnext/engine-profile-test").unwrap()),
            resource_pool_id: Some(ResourcePoolId::try_from(7).unwrap()),
            resource_pool_identity_fingerprint: Some(fingerprint('3')),
            provisioning_run_id: Some(RunId::new("run.vnext.pool-provisioning").unwrap()),
            provisioning_request_id: Some(
                RequestIdentity::new("request.vnext.pool-provisioning").unwrap(),
            ),
            transaction_id: Some(
                TransactionId::new("transaction.vnext.pool-provisioning").unwrap(),
            ),
            active_sequence_slot: Some(1),
            admission_generation: Some(1),
            activation_epoch: Some(1),
            runtime_implementation_fingerprint: Some(fingerprint('1')),
            active_sequence_fingerprint: Some(fingerprint('2')),
            completed_sequence_fingerprint: None,
            aborted_sequence_fingerprint: None,
            resource_id: None,
            resource_generation: None,
            resource_batch_fingerprint: None,
            span_id: SpanId::new("vnext/request/engine-profile-test/operation/1").unwrap(),
            parent_span_id: Some(SpanId::new("vnext/request/engine-profile-test/node/1").unwrap()),
            async_links: vec![SpanId::new("vnext/request/engine-profile-test/async/1").unwrap()],
        })
        .unwrap(),
        ExecutionEventDetail::None,
    )
    .unwrap()
}

fn vnext_profile_test_node_event(
    kind: ferrum_runtime::ExecutionEventKind,
) -> ferrum_runtime::ExecutionEvent {
    use ferrum_runtime::{
        ExecutionEvent, ExecutionEventDetail, ExecutionEventKind, ExecutionIdentityEnvelope,
        ExecutionPhase, MonotonicTimestamp, SpanId,
    };

    assert!(matches!(
        kind,
        ExecutionEventKind::NodeStarted | ExecutionEventKind::NodeRetired
    ));
    let mut identity = vnext_profile_test_operation_event()
        .identity()
        .parts()
        .clone();
    identity.sequence = if kind == ExecutionEventKind::NodeStarted {
        2
    } else {
        4
    };
    identity.span_id = SpanId::new("vnext/request/engine-profile-test/node/1").unwrap();
    identity.parent_span_id =
        Some(SpanId::new("vnext/request/engine-profile-test/frame/1").unwrap());
    identity.async_links.clear();
    ExecutionEvent::new(
        MonotonicTimestamp {
            nanos_since_run_start: identity.sequence,
        },
        ExecutionPhase::Execution,
        kind,
        ExecutionIdentityEnvelope::new(identity).unwrap(),
        ExecutionEventDetail::None,
    )
    .unwrap()
}

fn vnext_profile_test_resource_failure_event() -> ferrum_runtime::ExecutionEvent {
    use ferrum_runtime::{
        ExecutionEvent, ExecutionEventDetail, ExecutionEventKind, ExecutionIdentityEnvelope,
        ExecutionPhase, FailureDomain, FailureEnvelope, IdentifiedFailure, MonotonicTimestamp,
        SpanId,
    };

    let submitted = vnext_profile_test_operation_event();
    let failure = IdentifiedFailure::new(
        submitted.identity().clone(),
        FailureEnvelope::new(
            FailureDomain::Resource,
            "diagnostic_resource_after_submit",
            "injected resource failure after operation submission",
            false,
        )
        .unwrap()
        .with_resource_snapshot(
            PlanRuntimeResourceSnapshot::new(1_000, 900, 700, 700, 400, 300, 200, 0, 0).unwrap(),
        )
        .unwrap(),
    )
    .unwrap();
    let mut observation = submitted.identity().parts().clone();
    observation.sequence = 4;
    observation.parent_span_id = Some(observation.span_id.clone());
    observation.span_id = SpanId::new("vnext/request/engine-profile-test/failure/1").unwrap();

    ExecutionEvent::new(
        MonotonicTimestamp {
            nanos_since_run_start: 4,
        },
        ExecutionPhase::Execution,
        ExecutionEventKind::FailureObserved,
        ExecutionIdentityEnvelope::new(observation).unwrap(),
        ExecutionEventDetail::Failure(failure),
    )
    .unwrap()
}

#[test]
fn vnext_profile_preserves_the_complete_canonical_execution_identity() {
    let trace_path = resource_trace_temp_path("vnext-complete-execution-identity");
    let journal = create_scheduler_trace_sink(Some(&trace_path)).unwrap();
    let mut config = EngineConfig::default();
    config.runtime.profile_detail = ObservabilityProfileDetail::Latency;
    let sink =
        VNextProfileExecutionEventSink::new(journal.clone(), ProfileEntrypoint::Run, &config);

    let profile = sink
        .profile_event(&vnext_profile_test_operation_event())
        .unwrap();
    let identity = &profile.attributes["execution_identity"];

    assert_eq!(
        profile.attributes["execution_identity_version"],
        ferrum_runtime::EXECUTION_IDENTITY_VERSION.to_string()
    );
    assert_eq!(profile.attributes["resource_pool_id"], "resource-pool:7");
    assert_eq!(profile.attributes["active_sequence_slot"], 1);
    assert_eq!(profile.attributes["admission_generation"], 1);
    assert_eq!(profile.attributes["activation_epoch"], 1);
    assert_eq!(
        profile.attributes["async_links"].as_array().unwrap().len(),
        1
    );
    assert_eq!(identity["resource_pool_id"], 7);
    assert_eq!(identity["active_sequence_slot"], 1);
    assert_eq!(identity["resource_id"], serde_json::Value::Null);
    assert_eq!(identity["async_links"], profile.attributes["async_links"]);

    drop(sink);
    journal.close().unwrap();
    let _ = std::fs::remove_file(trace_path);
}

#[test]
fn basic_vnext_profile_serializes_identity_once_and_stays_within_request_budget() {
    assert_compact_vnext_profile(ObservabilityProfileDetail::Basic);
}

#[test]
fn off_vnext_profile_compacts_nodes_and_preserves_lifecycle_identity() {
    assert_compact_vnext_profile(ObservabilityProfileDetail::Off);
}

fn assert_compact_vnext_profile(detail: ObservabilityProfileDetail) {
    use ferrum_runtime::ExecutionEventKind;

    const NODES_PER_REQUEST: usize = 132;
    const LIFECYCLE_EVENTS_PER_REQUEST: usize = 6;
    const MAX_BYTES_PER_REQUEST: usize = 1024 * 1024;

    let trace_path = resource_trace_temp_path(&format!(
        "vnext-{}-compact-execution-identity",
        detail.as_str()
    ));
    let journal = create_scheduler_trace_sink(Some(&trace_path)).unwrap();
    let mut config = EngineConfig::default();
    config.runtime.profile_detail = detail;
    let sink =
        VNextProfileExecutionEventSink::new(journal.clone(), ProfileEntrypoint::Serve, &config);

    assert_eq!(
        sink.capture_policy(),
        ExecutionEventCapturePolicy::FirstFramePerRequest
    );
    assert_eq!(
        sink.device_timing_mode(),
        match detail {
            ObservabilityProfileDetail::Off => ferrum_runtime::DeviceTimingMode::Off,
            ObservabilityProfileDetail::Basic => ferrum_runtime::DeviceTimingMode::Completion,
            _ => unreachable!("this helper checks Off and Basic projections"),
        }
    );
    assert_eq!(
        sink.execution_facts_capture(),
        ferrum_runtime::ExecutionFactsCapture::Off
    );

    let operation = sink
        .profile_event(&vnext_profile_test_operation_event())
        .unwrap();
    operation.validate().unwrap();
    for field in [
        "execution_identity",
        "execution_request_id",
        "backend_device",
        "backend_type",
    ] {
        assert_eq!(
            operation.attributes.contains_key(field),
            detail == ObservabilityProfileDetail::Off,
            "{detail:?} operation projection changed {field}"
        );
    }
    assert_eq!(
        operation.attributes["execution_identity_version"],
        ferrum_runtime::EXECUTION_IDENTITY_VERSION.to_string()
    );
    assert_eq!(operation.request_id, "request.vnext.engine-profile-test");
    assert_eq!(operation.shape["execution_sequence"], 3);
    assert_eq!(operation.shape["frame_id"], 1);
    assert_eq!(operation.shape["node_invocation_id"], 1);
    for field in [
        "plan_id",
        "plan_hash",
        "node_id",
        "operation_id",
        "provider_id",
        "device_id",
        "resource_pool_id",
        "resource_pool_identity_fingerprint",
        "provisioning_run_id",
        "provisioning_request_id",
        "transaction_id",
        "runtime_implementation_fingerprint",
        "active_sequence_fingerprint",
        "run_id",
        "span_id",
        "parent_span_id",
        "async_links",
    ] {
        assert!(
            operation.attributes.contains_key(field),
            "basic operation identity omitted {field}"
        );
    }
    assert_eq!(
        operation.backend_detail.as_ref().unwrap()["backend_device"],
        serde_json::json!(format!("{:?}", config.backend.device))
    );

    let started = sink
        .profile_event(&vnext_profile_test_node_event(
            ExecutionEventKind::NodeStarted,
        ))
        .unwrap();
    let retired = sink
        .profile_event(&vnext_profile_test_node_event(
            ExecutionEventKind::NodeRetired,
        ))
        .unwrap();
    for event in [&started, &retired] {
        event.validate().unwrap();
        assert_eq!(event.request_id, operation.request_id);
        assert_eq!(event.shape["frame_id"], operation.shape["frame_id"]);
        assert_eq!(
            event.shape["node_invocation_id"],
            operation.shape["node_invocation_id"]
        );
        for field in [
            "plan_id",
            "plan_hash",
            "node_id",
            "operation_id",
            "provider_id",
            "device_id",
            "resource_pool_id",
            "active_sequence_slot",
            "admission_generation",
            "activation_epoch",
            "run_id",
            "span_id",
            "parent_span_id",
        ] {
            assert!(
                event.attributes.contains_key(field),
                "node linkage omitted {field}"
            );
        }
        for field in [
            "execution_identity",
            "execution_request_id",
            "backend_device",
            "backend_type",
            "resource_pool_identity_fingerprint",
            "provisioning_run_id",
            "provisioning_request_id",
            "transaction_id",
            "runtime_implementation_fingerprint",
            "active_sequence_fingerprint",
            "async_links",
        ] {
            assert!(
                !event.attributes.contains_key(field),
                "repeated node identity retained {field}"
            );
        }
    }

    let (_, _, accepted) = vnext_profile_test_event();
    let lifecycle = sink.profile_event(&accepted).unwrap();
    lifecycle.validate().unwrap();
    assert_eq!(lifecycle.phase, "vnext.request_accepted");
    assert_eq!(
        lifecycle.attributes["vnext_monotonic_wall_anchor_unix_nanos"],
        1_700_000_000_000_000_000_i64
    );
    assert_eq!(
        lifecycle.attributes.contains_key("execution_identity"),
        detail == ObservabilityProfileDetail::Off
    );
    let serialized_request_upper_bound = NODES_PER_REQUEST
        * (serde_json::to_vec(&started).unwrap().len()
            + serde_json::to_vec(&operation).unwrap().len()
            + serde_json::to_vec(&retired).unwrap().len())
        + LIFECYCLE_EVENTS_PER_REQUEST
            * serde_json::to_vec(&operation)
                .unwrap()
                .len()
                .max(serde_json::to_vec(&lifecycle).unwrap().len());
    if detail == ObservabilityProfileDetail::Basic {
        assert!(
            serialized_request_upper_bound <= MAX_BYTES_PER_REQUEST,
            "basic execution trace upper bound is {serialized_request_upper_bound} bytes"
        );
    }

    let failure = sink
        .profile_event(&vnext_profile_test_resource_failure_event())
        .unwrap();
    assert!(failure.attributes.contains_key("execution_identity"));
    assert!(failure.attributes.contains_key("execution_request_id"));

    let mut terminal_identity = accepted.identity().parts().clone();
    terminal_identity.sequence = 5;
    let terminal = ferrum_runtime::ExecutionEvent::new(
        ferrum_runtime::MonotonicTimestamp {
            nanos_since_run_start: 5,
        },
        ferrum_runtime::ExecutionPhase::Completion,
        ExecutionEventKind::RequestFailed,
        ferrum_runtime::ExecutionIdentityEnvelope::new(terminal_identity).unwrap(),
        ferrum_runtime::ExecutionEventDetail::FailureTerminal {
            first_failure_fingerprint: failure.attributes["first_failure_fingerprint"]
                .as_str()
                .unwrap()
                .to_owned(),
        },
    )
    .unwrap();
    let terminal = sink.profile_event(&terminal).unwrap();
    terminal.validate().unwrap();
    assert_eq!(terminal.phase, "vnext.request_failed");
    assert_eq!(terminal.status, ProfileStatus::Failure);
    assert_eq!(
        terminal.attributes["first_failure_fingerprint"],
        failure.attributes["first_failure_fingerprint"]
    );
    assert!(terminal.attributes.contains_key("execution_identity"));
    assert!(terminal.attributes.contains_key("execution_request_id"));

    drop(sink);
    journal.close().unwrap();
    let _ = std::fs::remove_file(trace_path);
}

#[test]
fn vnext_profile_preserves_real_resource_failure_evidence() {
    let trace_path = resource_trace_temp_path("vnext-resource-failure-evidence");
    let journal = create_scheduler_trace_sink(Some(&trace_path)).unwrap();
    let mut config = EngineConfig::default();
    config.runtime.profile_detail = ObservabilityProfileDetail::Latency;
    let sink =
        VNextProfileExecutionEventSink::new(journal.clone(), ProfileEntrypoint::Serve, &config);

    let profile = sink
        .profile_event(&vnext_profile_test_resource_failure_event())
        .unwrap();
    let resource = profile.resource.as_ref().expect("resource trace evidence");
    let snapshot = &profile.attributes["plan_runtime_resource_snapshot"];

    profile.validate().unwrap();
    assert_eq!(profile.phase, "vnext.failure_observed");
    assert_eq!(profile.status, ProfileStatus::Failure);
    assert_eq!(resource.action, ResourceAction::Reject);
    assert_eq!(resource.owner_kind, "resource_pool");
    assert_eq!(resource.owner_id, "resource-pool:7");
    assert_eq!(resource.before, Some(400));
    assert_eq!(resource.after, Some(400));
    assert_eq!(resource.capacity, Some(900));
    assert_eq!(snapshot["device_capacity_bytes"], 1_000);
    assert_eq!(snapshot["usable_capacity_bytes"], 900);
    assert_eq!(snapshot["dynamic_resident_bytes"], 300);
    assert_eq!(
        profile.error.as_ref().unwrap().kind,
        "diagnostic_resource_after_submit"
    );

    drop(sink);
    journal.close().unwrap();
    let _ = std::fs::remove_file(trace_path);
}

#[test]
fn vnext_execution_events_use_the_canonical_scheduler_trace_schema() {
    use ferrum_runtime::{ExecutionEventEmitter, TrustedExecutionEventContext};

    let trace_path = resource_trace_temp_path("vnext-execution-event");
    let _ = std::fs::remove_file(&trace_path);
    let journal = create_scheduler_trace_sink(Some(&trace_path)).unwrap();
    let config = EngineConfig::default();
    let sink =
        VNextProfileExecutionEventSink::new(journal.clone(), ProfileEntrypoint::Run, &config);
    assert_eq!(
        sink.capture_policy(),
        ExecutionEventCapturePolicy::FirstFramePerRequest
    );
    assert_eq!(
        sink.device_timing_mode(),
        ferrum_runtime::DeviceTimingMode::Off
    );
    assert_eq!(sink.capture_policy().as_str(), "first_frame_per_request");
    let (run_id, request_id, event) = vnext_profile_test_event();
    let mut emitter = ExecutionEventEmitter::new(&sink, run_id.clone(), request_id.clone());
    emitter
        .emit(
            event,
            &TrustedExecutionEventContext::pre_plan(&run_id, &request_id),
        )
        .unwrap();
    journal.flush().unwrap();

    let rows = std::fs::read_to_string(&trace_path).unwrap();
    let profile: FerrumProfileEvent = serde_json::from_str(rows.trim()).unwrap();
    profile.validate().unwrap();
    assert_eq!(profile.phase, "vnext.request_accepted");
    assert_eq!(profile.event_kind, ProfileEventKind::Instant);
    assert_eq!(profile.request_id, request_id.to_string());
    assert_eq!(
        profile.attributes.get("execution_trace_source"),
        Some(&serde_json::json!("vnext"))
    );
    assert_eq!(
        profile.attributes.get("execution_capture_policy"),
        Some(&serde_json::json!("first_frame_per_request"))
    );
    assert_eq!(
        profile.attributes.get("vnext_monotonic_clock_source"),
        Some(&serde_json::json!("rust_std_instant"))
    );
    assert_eq!(
        profile
            .attributes
            .get("vnext_monotonic_wall_anchor_unix_nanos"),
        Some(&serde_json::json!(1_700_000_000_000_000_000_i64))
    );
    assert_eq!(
        profile
            .attributes
            .get("vnext_clock_conversion_max_error_nanos"),
        Some(&serde_json::json!(400))
    );

    let _ = std::fs::remove_file(trace_path);
}

#[test]
fn basic_vnext_profile_keeps_startup_lifecycle_without_repeated_frame_detail() {
    let trace_path = resource_trace_temp_path("vnext-startup-lifecycle-profile");
    let _ = std::fs::remove_file(&trace_path);
    let journal = create_scheduler_trace_sink(Some(&trace_path)).unwrap();
    let mut config = EngineConfig::default();
    config.runtime.profile_detail = ObservabilityProfileDetail::Basic;
    let sink =
        VNextProfileExecutionEventSink::new(journal.clone(), ProfileEntrypoint::Run, &config);

    assert_eq!(
        sink.capture_policy_for_request(ExecutorRequestOrigin::Startup),
        ExecutionEventCapturePolicy::LifecycleOnly
    );
    assert_eq!(
        sink.capture_policy_for_request(ExecutorRequestOrigin::Product),
        ExecutionEventCapturePolicy::FirstFramePerRequest
    );
    let (_, _, startup) =
        vnext_profile_test_event_for_request("request.startup.engine-profile-test");
    let profile = sink.profile_event(&startup).unwrap();
    assert_eq!(
        profile.attributes.get("execution_request_origin"),
        Some(&serde_json::json!("startup"))
    );
    assert_eq!(
        profile.attributes.get("execution_capture_policy"),
        Some(&serde_json::json!("lifecycle_only"))
    );

    drop(sink);
    journal.close().unwrap();
    let _ = std::fs::remove_file(trace_path);
}

#[test]
fn staged_vnext_profiles_separate_resource_latency_and_kernel_costs() {
    let cases = [
        (
            ObservabilityProfileDetail::Resource,
            ExecutionEventCapturePolicy::AllFrames,
            ferrum_runtime::DeviceTimingMode::Off,
            false,
        ),
        (
            ObservabilityProfileDetail::Latency,
            ExecutionEventCapturePolicy::FirstFramePerRequest,
            ferrum_runtime::DeviceTimingMode::Off,
            false,
        ),
        (
            ObservabilityProfileDetail::Kernel,
            ExecutionEventCapturePolicy::AllFrames,
            ferrum_runtime::DeviceTimingMode::Kernel,
            true,
        ),
    ];

    for (detail, expected_capture_policy, expected_timing, diagnostic_only) in cases {
        let trace_path = resource_trace_temp_path(detail.as_str());
        let _ = std::fs::remove_file(&trace_path);
        let journal = create_scheduler_trace_sink(Some(&trace_path)).unwrap();
        let mut config = EngineConfig::default();
        config.runtime.profile_detail = detail;
        let sink =
            VNextProfileExecutionEventSink::new(journal.clone(), ProfileEntrypoint::Run, &config);

        assert_eq!(sink.capture_policy(), expected_capture_policy);
        assert_eq!(sink.device_timing_mode(), expected_timing);
        let (_, _, accepted) = vnext_profile_test_event();
        let profile = sink.profile_event(&accepted).unwrap();
        assert_eq!(
            profile.attributes.get("profile_detail"),
            Some(&serde_json::json!(detail.as_str()))
        );
        assert_eq!(
            profile.attributes.get("diagnostic_only"),
            Some(&serde_json::json!(diagnostic_only))
        );

        drop(sink);
        journal.close().unwrap();
        let _ = std::fs::remove_file(trace_path);
    }
}

#[test]
fn sequence_engine_timing_is_opt_in_and_matches_committed_tokens() {
    let input = vec![TokenId::new(1), TokenId::new(2)];
    let mut disabled = SequenceState::new(policy_request(), input.clone());
    disabled.generated_tokens.push(TokenId::new(3));
    disabled.record_generated_token_commit();
    assert!(disabled.take_execution_evidence().unwrap().is_none());

    let mut request = policy_request();
    request.evidence_request.capture_prompt_token_ids = true;
    request.evidence_request.capture_engine_token_timing = true;
    let mut enabled = SequenceState::new(request, input.clone());
    enabled.record_decode_ready();
    enabled.generated_tokens.push(TokenId::new(3));
    enabled.record_generated_token_commit();
    let execution_started_at = Instant::now();
    enabled.close_decode_scheduling(execution_started_at);
    let execution_ended_at = Instant::now();
    enabled.record_decode_execution(execution_started_at, execution_ended_at);
    enabled.generated_tokens.push(TokenId::new(4));
    enabled.record_generated_token_commit_with_decode_postprocess(Some(execution_ended_at));

    let evidence = enabled
        .take_execution_evidence()
        .unwrap()
        .expect("requested execution evidence");
    assert_eq!(evidence.prompt_token_ids, input);
    assert_eq!(
        evidence.output_token_ids,
        vec![TokenId::new(3), TokenId::new(4)]
    );
    let timing = evidence.engine_token_timing.expect("engine token timing");
    timing.validate(2).unwrap();
    assert_eq!(timing.token_commit_nanos_since_request_start.len(), 2);
    assert!(
        timing.token_commit_nanos_since_request_start[1]
            >= timing.token_commit_nanos_since_request_start[0]
    );
    assert!(timing.decode_wall_nanos().is_some());
    assert_eq!(timing.decode_stage_intervals.len(), 3);
    assert_eq!(
        timing.decode_stage_intervals[0].stage,
        EngineDecodeStage::DecodeScheduling
    );
    assert_eq!(
        timing.decode_stage_intervals[1].stage,
        EngineDecodeStage::DecodeExecution
    );
    assert_eq!(
        timing.decode_stage_intervals[2].stage,
        EngineDecodeStage::DecodePostprocess
    );
    assert_eq!(
        timing.decode_stage_intervals[2].end_nanos_since_request_start,
        timing.token_commit_nanos_since_request_start[1]
    );
}

#[test]
fn vnext_profile_marks_only_failure_observed_as_blocking_first_failure() {
    use ferrum_runtime::{
        ExecutionEvent, ExecutionEventDetail, ExecutionEventKind, ExecutionIdentityEnvelope,
        ExecutionPhase, FailureDomain, FailureEnvelope, IdentifiedFailure, MonotonicTimestamp,
    };

    let trace_path = resource_trace_temp_path("vnext-first-failure");
    let journal = create_scheduler_trace_sink(Some(&trace_path)).unwrap();
    let config = EngineConfig::default();
    let sink =
        VNextProfileExecutionEventSink::new(journal.clone(), ProfileEntrypoint::Run, &config);
    let (_, _, accepted) =
        vnext_profile_test_event_for_request("request.product.engine-profile-test");
    let mut observed_parts = accepted.identity().parts().clone();
    observed_parts.sequence = 2;
    let observed_identity = ExecutionIdentityEnvelope::new(observed_parts).unwrap();
    let failure = IdentifiedFailure::new(
        observed_identity.clone(),
        FailureEnvelope::new(
            FailureDomain::Product,
            "capacity_exhausted",
            "capacity exhausted before admission",
            false,
        )
        .unwrap(),
    )
    .unwrap();
    let fingerprint = failure.fingerprint();
    let observed = ExecutionEvent::new(
        MonotonicTimestamp {
            nanos_since_run_start: 2,
        },
        ExecutionPhase::Resolution,
        ExecutionEventKind::FailureObserved,
        observed_identity,
        ExecutionEventDetail::Failure(failure),
    )
    .unwrap();

    let mut terminal_parts = accepted.identity().parts().clone();
    terminal_parts.sequence = 3;
    let terminal = ExecutionEvent::new(
        MonotonicTimestamp {
            nanos_since_run_start: 3,
        },
        ExecutionPhase::Resolution,
        ExecutionEventKind::RequestFailed,
        ExecutionIdentityEnvelope::new(terminal_parts).unwrap(),
        ExecutionEventDetail::FailureTerminal {
            first_failure_fingerprint: fingerprint.clone(),
        },
    )
    .unwrap();

    let observed_profile = sink.profile_event(&observed).unwrap();
    assert!(observed_profile.error.as_ref().unwrap().blocking);
    assert_eq!(
        observed_profile.attributes["first_failure_event"],
        serde_json::json!(true)
    );
    assert_eq!(
        observed_profile.attributes["first_failure_fingerprint"],
        serde_json::json!(fingerprint)
    );
    assert_eq!(
        observed_profile.attributes["failure_domain"],
        serde_json::json!("product")
    );
    assert_eq!(
        observed_profile.attributes["execution_request_origin"],
        serde_json::json!("product")
    );
    assert_eq!(
        observed_profile.attributes["execution_request_id"],
        serde_json::json!("request.product.engine-profile-test")
    );

    let terminal_profile = sink.profile_event(&terminal).unwrap();
    assert!(!terminal_profile.error.as_ref().unwrap().blocking);
    assert!(terminal_profile
        .attributes
        .get("first_failure_event")
        .is_none());
    assert_eq!(
        terminal_profile.attributes["terminal_failure_event"],
        serde_json::json!(true)
    );
    drop(sink);
    journal.close().unwrap();
    let _ = std::fs::remove_file(trace_path);
}

#[test]
fn vnext_execution_events_fan_out_to_profile_and_scheduler_journals() {
    let profile_path = resource_trace_temp_path("vnext-profile-fanout");
    let scheduler_path = resource_trace_temp_path("vnext-scheduler-fanout");
    let _ = std::fs::remove_file(&profile_path);
    let _ = std::fs::remove_file(&scheduler_path);
    let profile_journal = create_scheduler_trace_sink(Some(&profile_path)).unwrap();
    let scheduler_journal = create_scheduler_trace_sink(Some(&scheduler_path)).unwrap();
    let config = EngineConfig::default();
    let sink = VNextProfileExecutionEventSink::with_journals(
        vec![profile_journal.clone(), scheduler_journal.clone()],
        ProfileEntrypoint::Run,
        &config,
    );
    let (_, _, event) = vnext_profile_test_event();

    sink.enqueue_events(vec![event]).unwrap();
    profile_journal.flush().unwrap();
    scheduler_journal.flush().unwrap();

    let profile_events = read_engine_profile_events(&profile_path);
    let scheduler_events = read_engine_profile_events(&scheduler_path);
    assert_eq!(profile_events, scheduler_events);
    assert_eq!(profile_events.len(), 1);
    assert_eq!(profile_events[0].phase, "vnext.request_accepted");

    profile_journal.close().unwrap();
    scheduler_journal.close().unwrap();
    let _ = std::fs::remove_file(profile_path);
    let _ = std::fs::remove_file(scheduler_path);
}

#[test]
fn full_vnext_profile_enables_kernel_attribution_and_all_frames() {
    let trace_path = resource_trace_temp_path("vnext-full-profile");
    let _ = std::fs::remove_file(&trace_path);
    let journal = create_scheduler_trace_sink(Some(&trace_path)).unwrap();
    let mut config = EngineConfig::default();
    config.runtime.profile_detail = ObservabilityProfileDetail::Full;
    let sink =
        VNextProfileExecutionEventSink::new(journal.clone(), ProfileEntrypoint::Run, &config);

    assert_eq!(
        sink.capture_policy(),
        ExecutionEventCapturePolicy::AllFrames
    );
    assert_eq!(
        sink.device_timing_mode(),
        ferrum_runtime::DeviceTimingMode::Kernel
    );
    let (_, _, accepted) = vnext_profile_test_event();
    let profile = sink.profile_event(&accepted).unwrap();
    assert_eq!(
        profile.attributes.get("profile_detail"),
        Some(&serde_json::json!("full"))
    );
    assert_eq!(
        profile.attributes.get("diagnostic_only"),
        Some(&serde_json::json!(true))
    );

    drop(sink);
    journal.close().unwrap();
    let _ = std::fs::remove_file(trace_path);
}

#[test]
fn replay_vnext_profile_preserves_physical_timing_without_kernel_attribution() {
    let trace_path = resource_trace_temp_path("vnext-replay-profile");
    let _ = std::fs::remove_file(&trace_path);
    let journal = create_scheduler_trace_sink(Some(&trace_path)).unwrap();
    let mut config = EngineConfig::default();
    config.runtime.profile_detail = ObservabilityProfileDetail::Replay;
    let sink =
        VNextProfileExecutionEventSink::new(journal.clone(), ProfileEntrypoint::Run, &config);

    assert_eq!(
        sink.capture_policy(),
        ExecutionEventCapturePolicy::AllFrames
    );
    assert_eq!(
        sink.device_timing_mode(),
        ferrum_runtime::DeviceTimingMode::Replay
    );
    assert!(sink
        .device_timing_mode()
        .physical_span_attribution_enabled());
    assert!(!sink.device_timing_mode().kernel_attribution_enabled());

    drop(sink);
    journal.close().unwrap();
    let _ = std::fs::remove_file(trace_path);
}

#[test]
fn verification_vnext_profile_requires_eager_kernel_attribution() {
    let trace_path = resource_trace_temp_path("vnext-verification-profile");
    let _ = std::fs::remove_file(&trace_path);
    let journal = create_scheduler_trace_sink(Some(&trace_path)).unwrap();
    let mut config = EngineConfig::default();
    config.runtime.profile_detail = ObservabilityProfileDetail::Verify;
    let sink =
        VNextProfileExecutionEventSink::new(journal.clone(), ProfileEntrypoint::Run, &config);

    assert_eq!(
        sink.capture_policy(),
        ExecutionEventCapturePolicy::AllFrames
    );
    assert_eq!(
        sink.device_timing_mode(),
        ferrum_runtime::DeviceTimingMode::Verification
    );
    assert!(sink.device_timing_mode().kernel_attribution_enabled());
    assert!(!sink
        .device_timing_mode()
        .direct_reusable_execution_allowed());

    drop(sink);
    journal.close().unwrap();
    let _ = std::fs::remove_file(trace_path);
}

#[test]
fn replay_device_timing_is_owned_once_by_its_physical_span() {
    use ferrum_runtime::{DeviceExecutionInterval, DeviceExecutionIntervalKind};

    let eager = DeviceSubmissionExecutionSpan::measured(
        0,
        1,
        DeviceExecutionSpanKind::EagerCommand,
        vec![DeviceExecutionInterval::new(DeviceExecutionIntervalKind::Transfer, 0, 10).unwrap()],
    )
    .unwrap();
    let replay = DeviceSubmissionExecutionSpan::measured(
        1,
        4,
        DeviceExecutionSpanKind::ReusableExecutable,
        vec![DeviceExecutionInterval::new(DeviceExecutionIntervalKind::Compute, 10, 40).unwrap()],
    )
    .unwrap()
    .with_reusable_executable_fingerprint("a".repeat(64))
    .unwrap();
    let timing = DeviceSubmissionExecutionTiming::from_spans(4, vec![eager, replay]).unwrap();
    let terminal = DeviceTimingMeasurement::Measured(timing);

    let eager_projection = project_device_command_timing(&terminal, 0);
    assert_eq!(eager_projection.status, "measured");
    assert_eq!(
        eager_projection
            .command_measurement
            .and_then(DeviceExecutionSpanMeasurement::elapsed_ns),
        Some(10)
    );

    for command_index in 1..4 {
        let replay_projection = project_device_command_timing(&terminal, command_index);
        assert_eq!(replay_projection.status, "covered_by_physical_span");
        assert!(replay_projection.command_measurement.is_none());
        assert_eq!(
            replay_projection
                .physical_span
                .and_then(|span| span.measurement().elapsed_ns()),
            Some(30)
        );
        assert_eq!(
            replay_projection
                .physical_span
                .and_then(DeviceSubmissionExecutionSpan::reusable_executable_fingerprint),
            Some("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
        );
    }

    let DeviceTimingMeasurement::Measured(timing) = &terminal else {
        unreachable!()
    };
    assert_eq!(
        timing
            .spans()
            .iter()
            .filter_map(|span| span.measurement().elapsed_ns())
            .sum::<u64>(),
        40
    );
}

#[test]
fn scheduler_trace_journal_preserves_ready_and_deferred_fifo_order() {
    let trace_path = resource_trace_temp_path("vnext-deferred-fifo");
    let _ = std::fs::remove_file(&trace_path);
    let journal = create_scheduler_trace_sink(Some(&trace_path)).unwrap();
    let config = EngineConfig::default();
    let sink =
        VNextProfileExecutionEventSink::new(journal.clone(), ProfileEntrypoint::Run, &config);
    let (_, _, accepted) = vnext_profile_test_event();
    let operation = vnext_profile_test_operation_event();

    journal
        .enqueue(sink.profile_event(&accepted).unwrap())
        .unwrap();
    sink.enqueue_events(vec![operation]).unwrap();
    journal
        .enqueue(sink.profile_event(&accepted).unwrap())
        .unwrap();
    journal.flush().unwrap();

    let phases = std::fs::read_to_string(&trace_path)
        .unwrap()
        .lines()
        .map(|line| {
            serde_json::from_str::<FerrumProfileEvent>(line)
                .unwrap()
                .phase
        })
        .collect::<Vec<_>>();
    assert_eq!(
        phases,
        [
            "vnext.request_accepted",
            "vnext.operation_submitted",
            "vnext.request_accepted",
        ]
    );

    let _ = std::fs::remove_file(trace_path);
}

#[test]
#[ignore = "release-mode diagnostic for the canonical trace producer"]
fn vnext_profile_event_producer_cost_probe() {
    const EVENTS_PER_FRAME: usize = 399;
    const SAMPLE_COUNT: usize = 11;

    let trace_path = resource_trace_temp_path("vnext-profile-producer-cost");
    let _ = std::fs::remove_file(&trace_path);
    let journal = create_scheduler_trace_sink(Some(&trace_path)).unwrap();
    let config = EngineConfig::default();
    let sink =
        VNextProfileExecutionEventSink::new(journal.clone(), ProfileEntrypoint::Run, &config);
    let event = vnext_profile_test_operation_event();
    let mut materialize_nanos = Vec::with_capacity(SAMPLE_COUNT);
    let mut enqueue_nanos = Vec::with_capacity(SAMPLE_COUNT);
    let mut deferred_enqueue_nanos = Vec::with_capacity(SAMPLE_COUNT);

    for _ in 0..SAMPLE_COUNT {
        let started = std::time::Instant::now();
        let mut profiles = Vec::with_capacity(EVENTS_PER_FRAME);
        for _ in 0..EVENTS_PER_FRAME {
            profiles.push(
                sink.profile_event(std::hint::black_box(&event))
                    .expect("profile event materialization must remain valid"),
            );
        }
        materialize_nanos.push(started.elapsed().as_nanos());

        let started = std::time::Instant::now();
        journal
            .enqueue_batch(std::hint::black_box(profiles))
            .expect("profile batch enqueue must succeed");
        enqueue_nanos.push(started.elapsed().as_nanos());
    }

    let deferred_batches = (0..SAMPLE_COUNT)
        .map(|_| vec![event.clone(); EVENTS_PER_FRAME])
        .collect::<Vec<_>>();
    for events in deferred_batches {
        let started = std::time::Instant::now();
        sink.enqueue_events(std::hint::black_box(events))
            .expect("deferred profile batch enqueue must succeed");
        deferred_enqueue_nanos.push(started.elapsed().as_nanos());
    }

    let started = std::time::Instant::now();
    journal.flush().unwrap();
    let drain_nanos = started.elapsed().as_nanos();
    materialize_nanos.sort_unstable();
    enqueue_nanos.sort_unstable();
    deferred_enqueue_nanos.sort_unstable();
    let median_index = SAMPLE_COUNT / 2;
    let receipt = serde_json::json!({
        "schema_version": 1,
        "artifact_type": "runtime_vnext_trace_producer_cost",
        "representative_event": "operation_submitted",
        "events_per_frame": EVENTS_PER_FRAME,
        "samples": SAMPLE_COUNT,
        "materialize_validate_median_ns_per_frame": materialize_nanos[median_index],
        "materialize_validate_median_ns_per_event": materialize_nanos[median_index]
            / EVENTS_PER_FRAME as u128,
        "enqueue_median_ns_per_frame": enqueue_nanos[median_index],
        "deferred_capture_enqueue_median_ns_per_frame": deferred_enqueue_nanos[median_index],
        "producer_cost_reduction_ratio": materialize_nanos[median_index] as f64
            / deferred_enqueue_nanos[median_index] as f64,
        "writer_drain_ns": drain_nanos,
        "diagnostic_only": true,
    });
    println!("FERRUM RUNTIME VNEXT TRACE PRODUCER COST: {receipt}");

    let _ = std::fs::remove_file(trace_path);
}
