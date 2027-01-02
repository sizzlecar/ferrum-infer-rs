use super::*;

#[test]
fn continuous_engine_runtime_config_parses_env_snapshot() {
    let cfg = ContinuousEngineRuntimeConfig::from_env_vars(
        Some(64),
        [
            (BATCH_DECODE_PROF_ENV, "1"),
            (CHUNKED_PREFILL_ENV, "128"),
            (KV_CAPACITY_ENV, "2048"),
            (MAX_MODEL_LEN_ENV, "4096"),
            ("FERRUM_PROFILE_JSONL", "/tmp/profile.jsonl"),
            ("FERRUM_SCHEDULER_TRACE_JSONL", "/tmp/scheduler-trace.jsonl"),
        ],
    );

    assert_eq!(cfg.active_decode_prefill_chunk, Some(64));
    assert!(cfg.batch_decode_prof);
    assert!(cfg.chunked_prefill_present);
    assert_eq!(cfg.chunked_prefill_size, Some(128));
    // This snapshot preserves resolved configuration. Chunk extent now comes
    // from the scheduler's typed work and is tested at that execution boundary.
    let mut typed = EngineConfig::default();
    typed.scheduler.active_decode_prefill_chunk = Some(64);
    typed.runtime.chunked_prefill_size = Some(128);
    let resolved = ContinuousEngineRuntimeConfig::from_engine_config(&typed);
    assert_eq!(
        resolved.active_decode_prefill_chunk,
        cfg.active_decode_prefill_chunk
    );
    assert_eq!(resolved.chunked_prefill_size, cfg.chunked_prefill_size);
    assert_eq!(
        resolved.chunked_prefill_present,
        cfg.chunked_prefill_present
    );
    assert_eq!(cfg.kv_capacity, Some(2048));
    assert_eq!(cfg.max_model_len, Some(4096));
    assert_eq!(
        cfg.profile_jsonl.as_deref(),
        Some(std::path::Path::new("/tmp/profile.jsonl"))
    );
    assert_eq!(
        cfg.scheduler_trace_jsonl.as_deref(),
        Some(std::path::Path::new("/tmp/scheduler-trace.jsonl"))
    );
}

#[test]
fn continuous_engine_runtime_config_keeps_invalid_chunk_presence() {
    for value in ["invalid", "", "0"] {
        let cfg =
            ContinuousEngineRuntimeConfig::from_env_vars(None, [(CHUNKED_PREFILL_ENV, value)]);
        assert!(cfg.chunked_prefill_present);
        assert_eq!(cfg.chunked_prefill_size, None);
    }
    let absent = ContinuousEngineRuntimeConfig::from_env_vars(None, [] as [(&str, &str); 0]);
    assert!(!absent.chunked_prefill_present);
    assert_eq!(absent.chunked_prefill_size, None);
}

#[test]
fn performance_breakdown_reports_engine_timing_counters() {
    let config = EngineConfig::default();
    let scheduler = Arc::new(ContinuousBatchScheduler::new(config.scheduler.clone()));
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> =
        Arc::new(ferrum_testkit::MockTokenizer::new(128));
    let sampler: Arc<dyn Sampler + Send + Sync> = Arc::new(ferrum_testkit::MockSampler);

    let model_executor =
        ExecutorOwner::new(Box::new(ferrum_testkit::MockModelExecutor::instant(128)));
    let engine = ContinuousBatchEngine::new(config, scheduler, tokenizer, sampler, model_executor)
        .expect("legacy engine composition must match executor authority");

    engine
        .active_inner()
        .expect("engine execution is open")
        .record_scheduling_time(Duration::from_micros(1500));
    engine
        .active_inner()
        .expect("engine execution is open")
        .record_scheduling_time(Duration::from_micros(2500));
    engine
        .active_inner()
        .expect("engine execution is open")
        .record_model_execution_time(Duration::from_micros(10_000));
    engine
        .active_inner()
        .expect("engine execution is open")
        .record_model_execution_time(Duration::from_micros(14_000));
    engine
        .active_inner()
        .expect("engine execution is open")
        .record_iteration_lock_wait(Duration::from_micros(300));
    engine
        .active_inner()
        .expect("engine execution is open")
        .record_iteration_lock_wait(Duration::from_micros(700));

    let breakdown = engine.metrics().performance_breakdown;
    assert_eq!(breakdown.scheduling_time_ms, 2.0);
    assert_eq!(breakdown.model_execution_time_ms, 12.0);
    assert_eq!(breakdown.other_overhead_time_ms, 0.5);
}

#[test]
fn cache_metrics_do_not_claim_a_retired_whole_prompt_cache() {
    let engine = test_continuous_engine();
    assert!(engine.cache_metrics_snapshot().is_none());
    assert_eq!(engine.prefix_cache_hits(), 0);
}

#[test]
fn product_profile_path_constructs_a_vnext_execution_journal() {
    let trace_path = resource_trace_temp_path("profile-runtime-journal");
    let _ = std::fs::remove_file(&trace_path);
    let mut config = EngineConfig::default();
    config.runtime.profile_jsonl = Some(trace_path.clone());

    let engine = test_continuous_engine_with_config(config);

    assert!(engine
        .active_inner()
        .expect("engine execution is open")
        .profile_trace_journal()
        .is_some());
    assert!(engine
        .active_inner()
        .expect("engine execution is open")
        .scheduler_trace_jsonl
        .is_none());
    assert!(trace_path.exists());
    drop(engine);
    let _ = std::fs::remove_file(trace_path);
}

#[test]
fn profile_journal_budget_reaches_profile_scheduler_and_legacy_writers() {
    let directory = tempfile::tempdir().unwrap();
    let paths = ["profile.jsonl", "scheduler.jsonl", "legacy.jsonl"]
        .map(|name| directory.path().join(name));
    let mut config = EngineConfig::default();
    config.runtime.profile_journal.queue_capacity = 2;
    config.runtime.profile_journal.max_batch_records = 2048;
    let expected: ferrum_journal::JsonlJournalConfig = config.runtime.profile_journal.into();
    config.runtime.profile_jsonl = Some(paths[0].clone());
    config.runtime.scheduler_trace_jsonl = Some(paths[1].clone());
    config.runtime.legacy_scheduler_trace_jsonl = Some(paths[2].clone());
    let engine = test_continuous_engine_with_config(config);
    assert!(engine
        .active_inner()
        .expect("engine execution is open")
        .profile_trace_journal()
        .is_some());
    assert!(engine
        .active_inner()
        .expect("engine execution is open")
        .scheduler_trace_jsonl
        .is_some());
    assert!(engine
        .active_inner()
        .expect("engine execution is open")
        .legacy_scheduler_trace_jsonl
        .is_some());
    for path in &paths {
        let original = engine
            .active_inner()
            .expect("engine execution is open")
            .journal_scopes
            .lock()
            .producer::<serde_json::Value>(path)
            .unwrap();
        assert_eq!(original.config(), expected);
    }
    drop(engine);
}

#[tokio::test]
async fn idle_background_loop_parks_and_new_work_resumes_it() {
    let engine = Arc::new(test_continuous_engine());
    let mut first = policy_request();
    first.sampling_params.max_tokens = 1;
    tokio::time::timeout(Duration::from_secs(2), engine.infer(first))
        .await
        .expect("first request must complete")
        .unwrap();

    let parked_iteration = tokio::time::timeout(Duration::from_secs(1), async {
        loop {
            let before = engine
                .active_inner()
                .expect("engine execution is open")
                .iteration_count
                .load(Ordering::Acquire);
            tokio::time::sleep(Duration::from_millis(10)).await;
            let after = engine
                .active_inner()
                .expect("engine execution is open")
                .iteration_count
                .load(Ordering::Acquire);
            if before == after {
                break after;
            }
        }
    })
    .await
    .expect("background loop must reach its idle wait");
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert_eq!(
        engine
            .active_inner()
            .expect("engine execution is open")
            .iteration_count
            .load(Ordering::Acquire),
        parked_iteration,
        "an idle engine must not poll for work"
    );

    let mut second = policy_request();
    second.sampling_params.max_tokens = 1;
    tokio::time::timeout(Duration::from_secs(2), engine.infer(second))
        .await
        .expect("new work must wake the parked background loop")
        .unwrap();
    assert!(
        engine
            .active_inner()
            .expect("engine execution is open")
            .iteration_count
            .load(Ordering::Acquire)
            > parked_iteration
    );
    engine.shutdown().await.unwrap();
}

#[tokio::test]
async fn shutdown_wakes_an_idle_background_loop() {
    let engine = test_continuous_engine();
    let background = engine.start_loop().unwrap();
    tokio::time::timeout(Duration::from_secs(1), async {
        while engine
            .active_inner()
            .expect("engine execution is open")
            .iteration_count
            .load(Ordering::Acquire)
            == 0
        {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("background loop must enter one idle iteration");

    engine.shutdown().await.unwrap();
    tokio::time::timeout(Duration::from_secs(1), background.wait())
        .await
        .expect("shutdown must wake the idle loop")
        .result()
        .expect("background loop must not panic");
}

#[tokio::test]
async fn shutdown_signal_retains_wakes_before_wait_registration() {
    let engine = test_continuous_engine();

    let observer = engine
        .driver
        .shutdown(&engine.active_inner().expect("engine execution is open"))
        .unwrap();

    assert!(engine.driver.is_closing());
    assert!(!engine.driver.is_running());
    tokio::time::timeout(
        Duration::from_millis(100),
        engine
            .active_inner()
            .expect("engine execution is open")
            .shutdown_notify
            .notified(),
    )
    .await
    .expect("shutdown wake must survive registration after the signal");
    tokio::time::timeout(
        Duration::from_millis(100),
        engine
            .active_inner()
            .expect("engine execution is open")
            .work_notify
            .notified(),
    )
    .await
    .expect("work wake must survive registration after the signal");
    observer.wait().await.result().unwrap();
}

#[tokio::test]
async fn process_batch_rejects_a_scheduler_item_without_published_sequence_state() {
    let engine = test_continuous_engine_with_config(EngineConfig::default());
    let request = policy_request();
    let request_id = request.id.clone();
    let batch = ferrum_interfaces::BatchPlan {
        batch_id: ferrum_types::BatchId::new(),
        requests: vec![ferrum_interfaces::scheduler::ScheduledRequest::new(request)],
        max_sequence_length: 1,
        estimated_time_ms: None,
        resource_requirements: ferrum_interfaces::scheduler::BatchResourceRequirements::default(),
        created_at: chrono::Utc::now(),
    };

    let error = engine
        .active_inner()
        .expect("engine execution is open")
        .process_batch(&batch)
        .await
        .expect_err("batch processing must not create a second tokenized request state");

    assert!(matches!(error, FerrumError::Internal { .. }));
    assert!(engine
        .active_inner()
        .expect("engine execution is open")
        .sequences
        .get(&request_id)
        .is_none());
    assert_eq!(
        engine
            .active_inner()
            .expect("engine execution is open")
            .execution_closes
            .unreclaimed_count(),
        0
    );
}

#[tokio::test]
async fn owner_memory_unknown_preserves_engine_readiness_and_shutdown() {
    let engine = ContinuousBatchEngine::new(
        EngineConfig::default(),
        Arc::new(ContinuousBatchScheduler::new(Default::default())),
        Arc::new(ferrum_testkit::MockTokenizer::new(128)),
        Arc::new(ferrum_testkit::MockSampler),
        ExecutorOwner::new(Box::new(MockModelExecutor::instant(128))),
    )
    .unwrap();
    let observer = engine.start_loop().unwrap();
    let status = engine.status().await;
    assert!(status.is_ready);
    assert!(matches!(
        status.memory_usage,
        ferrum_types::MemoryObservation::Unknown
    ));
    engine.shutdown().await.unwrap();
    engine.wait_for_shutdown_completion().await.unwrap();
    observer.wait().await.result().unwrap();
    let status = engine.status().await;
    assert!(!status.is_ready);
    assert!(matches!(
        status.memory_usage,
        ferrum_types::MemoryObservation::Unknown
    ));
}

#[test]
fn public_engine_planning_model_reports_the_original_executor_contract() {
    let config = EngineConfig::default();
    let legacy = ContinuousBatchEngine::new(
        config.clone(),
        Arc::new(ContinuousBatchScheduler::new(config.scheduler)),
        Arc::new(ferrum_testkit::MockTokenizer::new(128)),
        Arc::new(ferrum_testkit::MockSampler),
        ExecutorOwner::new(Box::new(MockModelExecutor::instant(128))),
    )
    .unwrap();
    let (native, _, _, _) =
        plan_runtime_batch_decode_test_engine(PlanRuntimeBatchDecodeBehavior::Exact);
    for (engine, expected) in [
        (&legacy, ExecutionPlanningModel::ExecutorManaged),
        (&native, ExecutionPlanningModel::CompiledPlan),
    ] {
        let engine: &dyn LlmInferenceEngine = engine;
        assert_eq!(engine.execution_planning_model(), expected);
    }
}
