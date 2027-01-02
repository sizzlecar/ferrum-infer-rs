use super::*;

#[tokio::test]
async fn token_lone_decode_self_recompute_releases_exact_incarnation_before_requeue() {
    let (engine, scheduler, executor, tokenizer) =
        plan_runtime_batch_decode_test_engine(PlanRuntimeBatchDecodeBehavior::Exact);
    let (ids, initial_tokens, incarnations) =
        install_plan_runtime_decode_frontiers(&engine, &scheduler, tokenizer, &["test"]).await;
    let id = &ids[0];
    let mut availability = Vec::new();
    let epochs = engine
        .active_inner()
        .expect("engine execution is open")
        .model_executor
        .write_execution_capacity_snapshot(&mut availability)
        .unwrap()
        .unwrap();
    let condition = ferrum_runtime::CapacityWaitCondition::from_observation(
        epochs.coordinator_id.get(),
        availability,
    )
    .unwrap();
    let deferral = AdmissionDeferral::new(
        DeferredAction::WaitForRelease,
        AdmissionWakeEpochs::new(
            epochs.coordinator_id,
            epochs.release_epoch,
            epochs.capacity_epoch,
            0,
        ),
        condition,
    );
    let action = scheduler
        .defer_decode_for_execution_capacity(
            &ids,
            deferral,
            &engine
                .active_inner()
                .expect("engine execution is open")
                .execution_capacity_release_snapshot()
                .unwrap(),
        )
        .unwrap();
    let ExecutionCapacityAction::YieldPlanned { transaction } = action else {
        panic!("self recompute must be planned");
    };
    assert_eq!(transaction.kind(), PressureYieldKind::SelfRecompute);
    assert_eq!(transaction.victim_request_id(), id);
    assert!(!engine
        .active_inner()
        .expect("engine execution is open")
        .execute_capacity_yield(&transaction, 1, None)
        .await
        .unwrap());
    engine
        .active_inner()
        .expect("engine execution is open")
        .execution_closes
        .join_observers()
        .await;
    engine
        .active_inner()
        .expect("engine execution is open")
        .drain_execution_closes()
        .unwrap();
    assert!(incarnations[0].observed_end().is_some());
    assert!(executor.token_frontier_for_request(id).is_none());
    assert_eq!(executor.released_cache_count.load(Ordering::Acquire), 1);
    let trace = scheduler.trace_snapshot();
    assert_eq!(trace.active_len, 0);
    assert_eq!(trace.waiting_queue_len, 1);
    assert_eq!(trace.pressure_pending_release_fences, 0);
    assert_eq!(trace.capacity_release_epoch, 1);
    let sequences = &engine
        .active_inner()
        .expect("engine execution is open")
        .sequences;
    let sequence_handle = sequences.get(id).unwrap();
    let sequence_guard = sequence_handle.lock();
    let sequence = sequence_guard.as_ref().unwrap();
    assert!(sequence.execution_frontier.is_none());
    assert_eq!(sequence.generated_tokens, initial_tokens);
    assert_eq!(sequence.phase, RequestPhase::Waiting);
    assert_eq!(sequence.preemption_count, 1);
}

#[tokio::test]
async fn plan_runtime_batch_decode_process_batch_submits_one_cohort() {
    let trace_path = resource_trace_temp_path("plan-runtime-authoritative-batch-decode");
    let _ = std::fs::remove_file(&trace_path);
    let (engine, scheduler, executor, tokenizer) = plan_runtime_batch_decode_test_engine_with_trace(
        PlanRuntimeBatchDecodeBehavior::Exact,
        Some(trace_path.clone()),
    );
    let (request_ids, initial_tokens, cache_ids) =
        install_plan_runtime_decode_cohort(&engine, &scheduler, tokenizer).await;
    let decode_batch = scheduler
        .next_batch(ferrum_interfaces::BatchHint::simple(2))
        .await
        .expect("ready decode cohort");

    engine
        .active_inner()
        .expect("engine execution is open")
        .process_batch(&decode_batch)
        .await
        .unwrap();

    assert_eq!(executor.batch_decode_calls.load(Ordering::Relaxed), 1);
    assert_eq!(executor.decode_calls.load(Ordering::Relaxed), 0);
    let sequences = &engine
        .active_inner()
        .expect("engine execution is open")
        .sequences;
    for ((request_id, initial_token), cache_id) in
        request_ids.iter().zip(initial_tokens).zip(cache_ids)
    {
        let sequence_handle = sequences.get(request_id).expect("decoded sequence");
        let sequence_guard = sequence_handle.lock();
        let sequence = sequence_guard.as_ref().unwrap();
        assert_eq!(sequence.generated_tokens.first(), Some(&initial_token));
        assert_eq!(sequence.generated_tokens.len(), 2);
        assert_eq!(
            sequence.execution_frontier.as_ref().unwrap().sequence(),
            &cache_id
        );
        assert_eq!(sequence.tokens_this_iteration, 1);
    }

    flush_engine_profile_events(&engine);
    let trace = std::fs::read_to_string(&trace_path).unwrap();
    let events = trace
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str::<FerrumProfileEvent>(line).unwrap())
        .collect::<Vec<_>>();
    assert!(
        events.iter().all(|event| {
            event
                .resource
                .as_ref()
                .is_none_or(|resource| resource.resource_kind != "backend_workspace")
        }),
        "PlanRuntime must not publish the legacy synthetic backend_workspace ledger"
    );
    let _ = std::fs::remove_file(trace_path);
}

#[tokio::test]
async fn token_capacity_unproved_close_keeps_the_release_fence_and_original_owner() {
    let (engine, scheduler, executor, tokenizer) = plan_runtime_batch_decode_test_engine(
        PlanRuntimeBatchDecodeBehavior::DeferThenPreemptionFails,
    );
    let (_, _, incarnations) =
        install_plan_runtime_decode_cohort(&engine, &scheduler, tokenizer).await;
    let batch = scheduler
        .next_batch(ferrum_interfaces::BatchHint::simple(2))
        .await
        .unwrap();
    engine
        .active_inner()
        .expect("engine execution is open")
        .process_batch(&batch)
        .await
        .unwrap();
    engine
        .active_inner()
        .expect("engine execution is open")
        .execution_closes
        .join_observers()
        .await;
    engine
        .active_inner()
        .expect("engine execution is open")
        .output_tasks
        .join_current()
        .await;
    let error = engine
        .active_inner()
        .expect("engine execution is open")
        .run_iteration()
        .await
        .err()
        .expect("the driver must observe the managed close failure");
    assert!(error
        .to_string()
        .contains("synthetic request-scoped close failure"));
    let _ = engine
        .active_inner()
        .expect("engine execution is open")
        .drain_execution_closes();
    assert_eq!(executor.released_cache_count.load(Ordering::Acquire), 0);
    assert!(incarnations
        .iter()
        .all(|identity| identity.observed_end().is_none()));
    assert_eq!(scheduler.trace_snapshot().capacity_release_epoch, 0);
    assert!(
        engine
            .active_inner()
            .expect("engine execution is open")
            .execution_closes
            .unreclaimed_count()
            > 0
    );
    assert!(scheduler.trace_snapshot().pressure_pending_release_fences > 0);
}

#[tokio::test]
async fn plan_runtime_profile_records_only_explicit_decode_host_stages() {
    for (profile_detail, expected_stage_count) in [
        (ObservabilityProfileDetail::Full, 3),
        (ObservabilityProfileDetail::Latency, 3),
        (ObservabilityProfileDetail::Off, 0),
    ] {
        let (engine, scheduler, executor, tokenizer) =
            plan_runtime_batch_decode_profile_test_engine(profile_detail);
        let request_id =
            install_profiled_plan_runtime_decode_frontier(&engine, &scheduler, tokenizer).await;

        let batch = scheduler
            .next_batch(ferrum_interfaces::BatchHint::simple(1))
            .await
            .unwrap();
        engine
            .active_inner()
            .expect("engine execution is open")
            .process_batch(&batch)
            .await
            .unwrap();

        assert_eq!(executor.batch_decode_calls.load(Ordering::Relaxed), 1);
        let timing = engine
            .active_inner()
            .expect("engine execution is open")
            .sequences
            .get(&request_id)
            .unwrap()
            .lock()
            .as_mut()
            .unwrap()
            .take_execution_evidence()
            .unwrap()
            .unwrap()
            .engine_token_timing
            .unwrap();
        assert_eq!(timing.token_commit_nanos_since_request_start.len(), 2);
        assert_eq!(
            timing.decode_stage_intervals.len(),
            expected_stage_count,
            "profile detail {} stage capture",
            profile_detail.as_str()
        );
        if matches!(
            profile_detail,
            ObservabilityProfileDetail::Full | ObservabilityProfileDetail::Latency
        ) {
            let scheduling = &timing.decode_stage_intervals[0];
            let execution = &timing.decode_stage_intervals[1];
            let postprocess = &timing.decode_stage_intervals[2];
            assert_eq!(scheduling.stage, EngineDecodeStage::DecodeScheduling);
            assert_eq!(execution.stage, EngineDecodeStage::DecodeExecution);
            assert_eq!(postprocess.stage, EngineDecodeStage::DecodePostprocess);
            assert_eq!(
                scheduling.start_nanos_since_request_start,
                timing.token_commit_nanos_since_request_start[0]
            );
            assert_eq!(
                scheduling.end_nanos_since_request_start,
                execution.start_nanos_since_request_start
            );
            assert_eq!(
                execution.end_nanos_since_request_start,
                postprocess.start_nanos_since_request_start
            );
            assert_eq!(
                postprocess.end_nanos_since_request_start,
                timing.token_commit_nanos_since_request_start[1]
            );
        }
    }
}

#[tokio::test]
async fn plan_runtime_batch_decode_commits_original_executor_cohort() {
    let (engine, scheduler, executor, tokenizer) = plan_runtime_batch_decode_test_engine_with_trace(
        PlanRuntimeBatchDecodeBehavior::Exact,
        None,
    );
    let (request_ids, _, _) =
        install_plan_runtime_decode_cohort(&engine, &scheduler, tokenizer).await;

    let batch = scheduler
        .next_batch(ferrum_interfaces::BatchHint::simple(request_ids.len()))
        .await
        .unwrap();
    engine
        .active_inner()
        .expect("engine execution is open")
        .process_batch(&batch)
        .await
        .expect("common token decode completes through the original executor");

    assert_eq!(executor.batch_decode_calls.load(Ordering::Relaxed), 1);
    assert_eq!(executor.decode_calls.load(Ordering::Relaxed), 0);
    let sequences = &engine
        .active_inner()
        .expect("engine execution is open")
        .sequences;
    for request_id in request_ids {
        assert_eq!(
            sequences
                .get(&request_id)
                .expect("decoded sequence must remain active")
                .lock()
                .as_ref()
                .unwrap()
                .generated_tokens
                .len(),
            2
        );
    }
}

#[tokio::test]
async fn owner_memory_missing_required_plan_snapshot_is_a_contract_error() {
    let mut executor = PlanRuntimeAdmissionTestExecutor::new(128);
    executor.missing_resource_snapshot = true;
    let error = executor.memory_observation().unwrap_err();
    assert!(error.to_string().contains("required resource snapshot"));
    let engine = ContinuousBatchEngine::new(
        EngineConfig::default(),
        Arc::new(ContinuousBatchScheduler::new(Default::default())),
        Arc::new(ferrum_testkit::MockTokenizer::new(128)),
        Arc::new(ferrum_testkit::MockSampler),
        ExecutorOwner::new(Box::new(executor)),
    )
    .unwrap();
    let observer = engine.start_loop().unwrap();
    let status = engine.status().await;
    assert!(!status.is_ready);
    assert!(matches!(
        status.memory_usage,
        ferrum_types::MemoryObservation::Unknown
    ));
    engine.shutdown().await.unwrap();
    engine.wait_for_shutdown_completion().await.unwrap();
    observer.wait().await.result().unwrap();
}

#[tokio::test]
async fn plan_runtime_status_separates_static_and_dynamic_memory() {
    let mut config = EngineConfig::default();
    // A configured device cannot relabel the actual owner's CPU accounting.
    config.backend.device = Device::CUDA(0);
    let scheduler = Arc::new(ContinuousBatchScheduler::new(config.scheduler.clone()));
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> =
        Arc::new(ferrum_testkit::MockTokenizer::new(128));
    let sampler: Arc<dyn Sampler + Send + Sync> = Arc::new(ferrum_testkit::MockSampler);
    let executor = ExecutorOwner::new(Box::new(PlanRuntimeAdmissionTestExecutor::new(128)));

    let engine =
        ContinuousBatchEngine::new(config, scheduler, tokenizer, sampler, executor).unwrap();

    let status = engine.status().await;

    assert_eq!(status.memory_usage.known().unwrap().total_bytes, 900);
    assert_eq!(status.memory_usage.known().unwrap().used_bytes, 500);
    assert_eq!(status.memory_usage.known().unwrap().free_bytes, 400);
    assert_eq!(status.memory_usage.known().unwrap().cache_memory_bytes, 100);
    assert_eq!(
        status.memory_usage.known().unwrap().cpu_memory_bytes,
        Some(500)
    );
    assert_eq!(status.memory_usage.known().unwrap().gpu_memory_bytes, None);
    assert!((status.memory_usage.known().unwrap().utilization_percent - 55.555557).abs() < 0.001);
}
