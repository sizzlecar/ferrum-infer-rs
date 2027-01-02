use super::*;

#[tokio::test]
async fn plan_runtime_backing_maintenance_advances_epoch_before_prefill() {
    let trace_path = resource_trace_temp_path("executor-prefill-maintenance");
    let _ = std::fs::remove_file(&trace_path);
    let mut config = EngineConfig::default();
    config.runtime.scheduler_trace_jsonl = Some(trace_path.clone());
    config.runtime.profile_entrypoint = Some(ProfileEntrypoint::Serve);
    config.kv_cache.max_blocks = 128;
    let scheduler = Arc::new(ContinuousBatchScheduler::new(config.scheduler.clone()));
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> =
        Arc::new(ferrum_testkit::MockTokenizer::new(128));
    let sampler: Arc<dyn Sampler + Send + Sync> = Arc::new(ferrum_testkit::MockSampler);
    let executor = PlanRuntimeMaintenanceTestExecutor::new(128);
    let observation = executor.observer();
    let executor_owner = ExecutorOwner::new(Box::new(executor));
    let executor = observation;

    let engine = ContinuousBatchEngine::new(
        config,
        Arc::clone(&scheduler),
        tokenizer,
        sampler,
        executor_owner,
    )
    .unwrap();
    let mut request = policy_request();
    request.sampling_params.max_tokens = 1;
    let request_id = request.id.clone();

    let response = engine.infer(request).await.unwrap();

    assert_eq!(response.response().finish_reason, FinishReason::Length);
    assert_eq!(executor.admission_probes.load(Ordering::Relaxed), 2);
    assert_eq!(executor.maintenance_calls.load(Ordering::Relaxed), 1);
    assert_eq!(executor.prefill_calls.load(Ordering::Relaxed), 1);
    assert_eq!(
        *executor
            .call_order
            .lock()
            .expect("call order mutex poisoned"),
        vec!["defer", "maintain", "admit", "prefill"]
    );
    assert!(executor
        .retained
        .lock()
        .expect("retained admission mutex poisoned")
        .is_empty());
    let snapshot = scheduler.trace_snapshot();
    assert_eq!(snapshot.legacy_waiting_admission_ticks, 0);
    assert_eq!(snapshot.dynamic_backing_growth_requested, 1);
    assert_eq!(snapshot.dynamic_admission_deferred, 1);

    flush_engine_profile_events(&engine);
    let events = read_engine_profile_events(&trace_path);
    assert!(
        events.iter().all(|event| {
            event
                .resource
                .as_ref()
                .is_none_or(|resource| resource.resource_kind != "backend_workspace")
        }),
        "PlanRuntime must not publish the legacy synthetic backend_workspace ledger"
    );
    let deferred_index = events
        .iter()
        .position(|event| {
            event.request_id == request_id.to_string()
                && event.phase == "vnext.prefill_admission"
                && event.shape.get("decision") == Some(&serde_json::json!("maintenance_deferred"))
        })
        .expect("maintenance deferral trace event");
    let maintenance_index = events
        .iter()
        .position(|event| {
            event.request_id == request_id.to_string()
                && event.phase == "vnext.prefill_backing_maintenance"
                && event.shape.get("outcome") == Some(&serde_json::json!("maintained"))
        })
        .expect("maintenance completion trace event");
    let admitted_index = events
        .iter()
        .position(|event| {
            event.request_id == request_id.to_string()
                && event.phase == "vnext.prefill_admission"
                && event.shape.get("decision") == Some(&serde_json::json!("admitted"))
        })
        .expect("admitted trace event");
    assert!(deferred_index < maintenance_index);
    assert!(maintenance_index < admitted_index);
    assert_eq!(
        events[deferred_index].shape.get("prefill_submit_observed"),
        Some(&serde_json::json!(false))
    );
    let input_token_count = events[deferred_index]
        .shape
        .get("input_token_count")
        .and_then(serde_json::Value::as_u64)
        .expect("typed prefill input token count");
    let maximum_sequence_tokens = events[deferred_index]
        .shape
        .get("maximum_sequence_tokens")
        .and_then(serde_json::Value::as_u64)
        .expect("typed maximum sequence horizon");
    assert!(input_token_count > 0);
    assert!(maximum_sequence_tokens >= input_token_count);
    assert_eq!(
        events[maintenance_index]
            .attributes
            .get("maintenance_evidence")
            .and_then(|evidence| evidence.get("rebalance")),
        Some(&serde_json::Value::Null)
    );
    assert!(events[deferred_index]
        .attributes
        .get("monotonic_nanos")
        .and_then(serde_json::Value::as_u64)
        .is_some());

    let _ = std::fs::remove_file(trace_path);
}

fn plan_runtime_wait_for_release_engine() -> (
    Arc<ContinuousBatchEngine>,
    Arc<ContinuousBatchScheduler>,
    Arc<PlanRuntimeMaintenanceObservation>,
) {
    let mut config = EngineConfig::default();
    config.kv_cache.max_blocks = 128;
    let scheduler = Arc::new(ContinuousBatchScheduler::new(config.scheduler.clone()));
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> =
        Arc::new(ferrum_testkit::MockTokenizer::new(128));
    let sampler: Arc<dyn Sampler + Send + Sync> = Arc::new(ferrum_testkit::MockSampler);
    let executor = PlanRuntimeMaintenanceTestExecutor::with_behavior(
        128,
        TestMaintenanceBehavior::WaitForRelease,
    );
    let observation = executor.observer();
    let executor_owner = ExecutorOwner::new(Box::new(executor));
    let executor = observation;

    let engine = Arc::new(
        ContinuousBatchEngine::new(
            config,
            Arc::clone(&scheduler),
            tokenizer,
            sampler,
            executor_owner,
        )
        .unwrap(),
    );
    (engine, scheduler, executor)
}

async fn wait_for_capacity_wait(executor: &PlanRuntimeMaintenanceObservation) {
    tokio::time::timeout(Duration::from_secs(1), async {
        while executor.maintenance_calls.load(Ordering::Acquire) == 0
            || executor.capacity_wait_registrations.load(Ordering::Acquire) == 0
        {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("typed capacity maintenance must park the request");
}

#[tokio::test]
async fn plan_runtime_capacity_pressure_waits_without_spinning_then_retries_on_release() {
    let (engine, scheduler, executor) = plan_runtime_wait_for_release_engine();
    let mut request = policy_request();
    request.sampling_params.max_tokens = 1;
    let infer_engine = Arc::clone(&engine);
    let inference = tokio::spawn(async move { infer_engine.infer(request).await });

    wait_for_capacity_wait(&executor).await;
    let parked_iteration = engine
        .active_inner()
        .expect("engine execution is open")
        .iteration_count
        .load(Ordering::Acquire);
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert_eq!(
        engine
            .active_inner()
            .expect("engine execution is open")
            .iteration_count
            .load(Ordering::Acquire),
        parked_iteration,
        "a registered capacity wait must park the background loop"
    );
    assert_eq!(executor.admission_probes.load(Ordering::Relaxed), 1);
    assert_eq!(executor.maintenance_calls.load(Ordering::Relaxed), 1);
    assert_eq!(executor.prefill_calls.load(Ordering::Relaxed), 0);
    assert_eq!(scheduler.waiting_count(), 1);
    assert_eq!(scheduler.trace_snapshot().dynamic_admission_failed, 0);

    executor.publish_release();
    let response = tokio::time::timeout(Duration::from_secs(2), inference)
        .await
        .expect("release epoch must wake the waiting request")
        .expect("inference task must not panic")
        .unwrap();
    assert_eq!(response.response().finish_reason, FinishReason::Length);
    assert_eq!(executor.admission_probes.load(Ordering::Relaxed), 2);
    assert_eq!(executor.maintenance_calls.load(Ordering::Relaxed), 1);
    assert_eq!(executor.prefill_calls.load(Ordering::Relaxed), 1);
    assert_eq!(scheduler.waiting_count(), 0);
    assert_eq!(
        *executor
            .call_order
            .lock()
            .expect("call order mutex poisoned"),
        vec!["defer", "maintain", "admit", "prefill"]
    );
    engine.shutdown().await.unwrap();
}

#[tokio::test]
async fn plan_runtime_capacity_wait_wakes_and_cancels_when_stream_is_dropped() {
    let (engine, scheduler, executor) = plan_runtime_wait_for_release_engine();
    let mut request = policy_request();
    request.sampling_params.max_tokens = 1;
    let request_id = request.id.clone();
    let stream = engine.infer_stream(request).await.unwrap();

    wait_for_capacity_wait(&executor).await;
    let parked_iteration = engine
        .active_inner()
        .expect("engine execution is open")
        .iteration_count
        .load(Ordering::Acquire);
    drop(stream);

    tokio::time::timeout(Duration::from_secs(1), async {
        while engine
            .active_inner()
            .expect("engine execution is open")
            .sequences
            .get(&request_id)
            .is_some()
        {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("dropping the stream must wake cancellation without a capacity release");
    assert!(
        engine
            .active_inner()
            .expect("engine execution is open")
            .iteration_count
            .load(Ordering::Acquire)
            > parked_iteration
    );
    assert_eq!(scheduler.trace_phase(&request_id), None);
    assert_eq!(scheduler.trace_snapshot().cancelled_total, 1);
    assert_eq!(scheduler.waiting_count(), 0);
    engine.shutdown().await.unwrap();
}

#[tokio::test]
async fn plan_runtime_capacity_wait_wakes_and_cancels_when_sync_future_is_aborted() {
    let (engine, scheduler, executor) = plan_runtime_wait_for_release_engine();
    let mut request = policy_request();
    request.sampling_params.max_tokens = 1;
    let request_id = request.id.clone();
    let infer_engine = Arc::clone(&engine);
    let inference = tokio::spawn(async move { infer_engine.infer(request).await });

    wait_for_capacity_wait(&executor).await;
    inference.abort();
    assert!(inference
        .await
        .expect_err("inference task must be cancelled")
        .is_cancelled());

    tokio::time::timeout(Duration::from_secs(1), async {
        while engine
            .active_inner()
            .expect("engine execution is open")
            .sequences
            .get(&request_id)
            .is_some()
        {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("aborting sync inference must wake cancellation without a capacity release");
    assert_eq!(scheduler.trace_phase(&request_id), None);
    assert_eq!(scheduler.trace_snapshot().cancelled_total, 1);
    assert_eq!(scheduler.waiting_count(), 0);
    engine.shutdown().await.unwrap();
}

#[tokio::test]
async fn plan_runtime_capacity_wait_accepts_new_work_and_shutdown_without_reprobing_old_work() {
    let mut config = EngineConfig::default();
    config.kv_cache.max_blocks = 128;
    let scheduler = Arc::new(ContinuousBatchScheduler::new(config.scheduler.clone()));
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> =
        Arc::new(ferrum_testkit::MockTokenizer::new(128));
    let sampler: Arc<dyn Sampler + Send + Sync> = Arc::new(ferrum_testkit::MockSampler);
    let executor = PlanRuntimeMaintenanceTestExecutor::with_behavior(
        128,
        TestMaintenanceBehavior::WaitForRelease,
    );
    let observation = executor.observer();
    let executor_owner = ExecutorOwner::new(Box::new(executor));
    let executor = observation;

    let engine = Arc::new(
        ContinuousBatchEngine::new(config, scheduler, tokenizer, sampler, executor_owner).unwrap(),
    );
    let original_inner = Arc::downgrade(&engine.active_inner().expect("engine execution is open"));
    let background = engine.start_loop().unwrap();

    let mut first = policy_request();
    first.sampling_params.max_tokens = 1;
    let first_engine = Arc::clone(&engine);
    let first_task = tokio::spawn(async move { first_engine.infer(first).await });
    tokio::time::timeout(Duration::from_secs(1), async {
        while executor.capacity_wait_registrations.load(Ordering::Acquire) < 1 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("first request must park on capacity");
    assert_eq!(executor.admission_probes.load(Ordering::Acquire), 1);

    let mut second = policy_request();
    second.sampling_params.max_tokens = 1;
    let second_engine = Arc::clone(&engine);
    let second_task = tokio::spawn(async move { second_engine.infer(second).await });
    tokio::time::timeout(Duration::from_secs(1), async {
        while executor.admission_probes.load(Ordering::Acquire) < 2
            || executor.capacity_wait_registrations.load(Ordering::Acquire) < 2
        {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("new work must interrupt and then rebuild the aggregate capacity wait");
    assert_eq!(
        executor.admission_probes.load(Ordering::Acquire),
        2,
        "the first unchanged request must not be probed again"
    );
    assert_eq!(executor.prefill_calls.load(Ordering::Acquire), 0);

    engine.shutdown().await.unwrap();
    let report = tokio::time::timeout(Duration::from_secs(1), background.wait())
        .await
        .expect("shutdown must interrupt the capacity waiter");
    report
        .result()
        .expect("capacity-waiting background loop must not panic");
    assert_eq!(
        report
            .executor_shutdown()
            .expect("standalone Engine closes its original executor")
            .snapshot()
            .phase(),
        ferrum_execution::executor_lifecycle::ExecutorShutdownPhase::Retired,
    );
    for task in [first_task, second_task] {
        assert!(tokio::time::timeout(Duration::from_secs(1), task)
            .await
            .expect("shutdown must notify every parked request")
            .expect("inference task must not panic")
            .is_err());
    }
    assert!(matches!(
        engine.active_inner(),
        Err(FerrumError::Scheduler { message }) if message.contains("engine is closing")
    ));
    assert!(
        original_inner.upgrade().is_none(),
        "the original sequence registry and Engine scope are retired"
    );
    assert!(
        executor.tokens.0.upgrade().is_none(),
        "observation must not keep the original executor token state alive"
    );
    assert!(executor.retained.lock().unwrap().is_empty());
    assert_eq!(engine.scheduler.waiting_count(), 0);
    assert_eq!(engine.scheduler.trace_snapshot().active_len, 0);
    assert_eq!(executor.admission_probes.load(Ordering::Acquire), 2);
    assert_eq!(executor.prefill_calls.load(Ordering::Acquire), 0);
}

#[tokio::test]
async fn plan_runtime_retry_admission_does_not_require_a_published_epoch() {
    let mut config = EngineConfig::default();
    config.kv_cache.max_blocks = 128;
    let scheduler = Arc::new(ContinuousBatchScheduler::new(config.scheduler.clone()));
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> =
        Arc::new(ferrum_testkit::MockTokenizer::new(128));
    let sampler: Arc<dyn Sampler + Send + Sync> = Arc::new(ferrum_testkit::MockSampler);
    let executor = PlanRuntimeMaintenanceTestExecutor::with_behavior(
        128,
        TestMaintenanceBehavior::RetryAdmission,
    );
    let observation = executor.observer();
    let executor_owner = ExecutorOwner::new(Box::new(executor));
    let executor = observation;

    let engine = ContinuousBatchEngine::new(
        config,
        Arc::clone(&scheduler),
        tokenizer,
        sampler,
        executor_owner,
    )
    .unwrap();
    let mut request = policy_request();
    request.sampling_params.max_tokens = 1;

    let response = tokio::time::timeout(Duration::from_secs(2), engine.infer(request))
        .await
        .expect("physical recheck must force a bounded admission retry")
        .unwrap();

    assert_eq!(response.response().finish_reason, FinishReason::Length);
    assert_eq!(executor.admission_probes.load(Ordering::Relaxed), 2);
    assert_eq!(executor.maintenance_calls.load(Ordering::Relaxed), 1);
    assert_eq!(executor.prefill_calls.load(Ordering::Relaxed), 1);
    assert_eq!(scheduler.waiting_count(), 0);
    assert_eq!(scheduler.trace_snapshot().dynamic_admission_failed, 0);
    engine.shutdown().await.unwrap();
}

#[tokio::test]
async fn plan_runtime_invalid_maintenance_fails_waiting_request_without_retry_loop() {
    for behavior in [
        TestMaintenanceBehavior::Fail,
        TestMaintenanceBehavior::IncoherentRebalance,
    ] {
        let mut config = EngineConfig::default();
        config.kv_cache.max_blocks = 128;
        let scheduler = Arc::new(ContinuousBatchScheduler::new(config.scheduler.clone()));
        let tokenizer: Arc<dyn Tokenizer + Send + Sync> =
            Arc::new(ferrum_testkit::MockTokenizer::new(128));
        let sampler: Arc<dyn Sampler + Send + Sync> = Arc::new(ferrum_testkit::MockSampler);
        let executor = PlanRuntimeMaintenanceTestExecutor::with_behavior(128, behavior);
        let observation = executor.observer();
        let executor_owner = ExecutorOwner::new(Box::new(executor));
        let executor = observation;

        let engine = ContinuousBatchEngine::new(
            config,
            Arc::clone(&scheduler),
            tokenizer,
            sampler,
            executor_owner,
        )
        .unwrap();
        let mut request = policy_request();
        request.sampling_params.max_tokens = 1;
        let request_id = request.id.clone();

        let error = tokio::time::timeout(Duration::from_secs(2), engine.infer(request))
            .await
            .expect("invalid maintenance must not leave the request waiting forever")
            .expect_err("maintenance failure must preserve the terminal error for the caller");

        match (behavior, &error) {
            (TestMaintenanceBehavior::Fail, FerrumError::Backend { message }) => {
                assert_eq!(message, "synthetic backing allocation failure");
            }
            (TestMaintenanceBehavior::IncoherentRebalance, FerrumError::Internal { message }) => {
                assert!(message.contains("reported growth without installed capacity"));
            }
            _ => panic!("maintenance returned an unrelated terminal error: {error:?}"),
        }
        assert_eq!(executor.admission_probes.load(Ordering::Relaxed), 1);
        assert_eq!(executor.maintenance_calls.load(Ordering::Relaxed), 1);
        assert_eq!(executor.prefill_calls.load(Ordering::Relaxed), 0);
        assert_eq!(
            executor.capacity_wait_registrations.load(Ordering::Relaxed),
            0
        );
        assert!(executor.tokens.frontier_for_request(&request_id).is_none());
        assert!(!engine
            .active_inner()
            .expect("engine execution is open")
            .sequences
            .get(&request_id)
            .is_some());
        assert_eq!(
            engine
                .active_inner()
                .expect("engine execution is open")
                .execution_closes
                .unreclaimed_count(),
            0
        );
        assert_eq!(scheduler.active_count(), 0);
        assert_eq!(scheduler.waiting_count(), 0);
        assert_eq!(scheduler.trace_snapshot().dynamic_admission_failed, 1);
        assert!(executor
            .retained
            .lock()
            .expect("retained admission mutex poisoned")
            .is_empty());
        engine.shutdown().await.unwrap();
    }
}
