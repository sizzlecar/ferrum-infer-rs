use super::*;

#[tokio::test]
async fn plan_runtime_product_path_requires_typed_admission_before_prefill() {
    let mut config = EngineConfig::default();
    config.kv_cache.max_blocks = 128;
    let scheduler = Arc::new(ContinuousBatchScheduler::new(config.scheduler.clone()));
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> =
        Arc::new(ferrum_testkit::MockTokenizer::new(128));
    let sampler: Arc<dyn Sampler + Send + Sync> = Arc::new(ferrum_testkit::MockSampler);
    let executor = PlanRuntimeAdmissionTestExecutor::new(128);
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

    let response = engine.infer(request).await.unwrap();

    assert_eq!(response.response().finish_reason, FinishReason::Length);
    assert_eq!(executor.admission_probes.load(Ordering::Relaxed), 1);
    assert_eq!(executor.prefill_calls.load(Ordering::Relaxed), 1);
    let completions = executor
        .completions
        .lock()
        .expect("completion receipt mutex poisoned");
    assert_eq!(completions.len(), 1);
    assert_eq!(completions[0].request_id(), &response.response().request_id);
    assert_eq!(
        completions[0].input_tokens(),
        response.response().usage.prompt_tokens as u64
    );
    assert_eq!(
        completions[0].output_tokens(),
        response.response().usage.completion_tokens as u64
    );
    drop(completions);
    assert!(executor
        .retained
        .lock()
        .expect("retained admission mutex poisoned")
        .is_empty());
    let trace = scheduler.trace_snapshot();
    assert_eq!(trace.legacy_waiting_admission_ticks, 0);
    assert!(trace.dynamic_admission_ticks >= 1);
}

#[tokio::test]
async fn plan_runtime_prefill_resource_failure_preserves_terminal_error_and_releases_request() {
    let mut config = EngineConfig::default();
    config.kv_cache.max_blocks = 128;
    let scheduler = Arc::new(ContinuousBatchScheduler::new(config.scheduler.clone()));
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> =
        Arc::new(ferrum_testkit::MockTokenizer::new(128));
    let sampler: Arc<dyn Sampler + Send + Sync> = Arc::new(ferrum_testkit::MockSampler);
    let executor = PlanRuntimeAdmissionTestExecutor::new_with_resource_prefill_failure(128);
    let observation = executor.observer();
    let executor_owner = ExecutorOwner::new(Box::new(executor));
    let executor = observation;

    let engine =
        ContinuousBatchEngine::new(config, scheduler, tokenizer, sampler, executor_owner).unwrap();
    let mut request = policy_request();
    request.sampling_params.max_tokens = 1;
    let request_id = request.id.clone();

    let error = engine
        .infer(request)
        .await
        .expect_err("injected resource failure must terminate the request");

    assert!(
        matches!(error, FerrumError::ResourceExhausted { .. }),
        "unexpected terminal error: {error:?}"
    );
    assert!(error
        .to_string()
        .contains("typed diagnostic resource failure after prefill submission"));
    assert!(!engine
        .active_inner()
        .expect("engine execution is open")
        .sequences
        .get(&request_id)
        .is_some());
    assert!(executor
        .retained
        .lock()
        .expect("retained admission mutex poisoned")
        .is_empty());
    assert_eq!(executor.prefill_calls.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn plan_runtime_recompute_admission_preserves_product_usage_accounting() {
    let mut config = EngineConfig::default();
    config.kv_cache.max_blocks = 128;
    let scheduler = Arc::new(ContinuousBatchScheduler::new(config.scheduler.clone()));
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> =
        Arc::new(ferrum_testkit::MockTokenizer::new(128));
    let sampler: Arc<dyn Sampler + Send + Sync> = Arc::new(ferrum_testkit::MockSampler);
    let executor = PlanRuntimeAdmissionTestExecutor::new(128);
    let observation = executor.observer();
    let executor_owner = ExecutorOwner::new(Box::new(executor));
    let executor = observation;

    let engine =
        ContinuousBatchEngine::new(config, scheduler, tokenizer, sampler, executor_owner).unwrap();
    let mut request = policy_request();
    request.sampling_params.max_tokens = 8;
    let request_id = request.id.clone();
    let mut sequence =
        SequenceState::new(request.clone(), vec![TokenId::new(11), TokenId::new(12)]);
    sequence.generated_tokens.push(TokenId::new(13));
    sequence.phase = RequestPhase::Waiting;
    engine
        .active_inner()
        .expect("engine execution is open")
        .sequences
        .insert(request_id.clone(), sequence);

    let admitted = engine
        .active_inner()
        .expect("engine execution is open")
        .probe_executor_prefill_admission_for_test(&request)
        .await;

    assert!(admitted);
    assert_eq!(
        executor
            .admission_accounting
            .lock()
            .expect("admission accounting mutex poisoned")
            .as_slice(),
        &[(request_id.clone(), 3, 2, 1)]
    );
    let frontier = executor
        .tokens
        .frontier_for_request(&request_id)
        .expect("admitted identity");
    let close = engine
        .active_inner()
        .expect("engine execution is open")
        .model_executor
        .cancel_tokens(frontier.sequence())
        .expect("close exact admission");
    assert!(matches!(
        close.disposition,
        ferrum_execution::token_execution::ExecutionCloseDisposition::Ended(_)
    ));
    assert!(executor.tokens.frontier_for_request(&request_id).is_none());
}

#[tokio::test]
async fn plan_runtime_prefill_cohort_uses_one_capacity_aware_batch() {
    let mut config = EngineConfig::default();
    config.kv_cache.max_blocks = 128;
    config.scheduler.max_running_requests = 2;
    let scheduler = Arc::new(ContinuousBatchScheduler::new(config.scheduler.clone()));
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(PolicyTokenizer::new(
        128,
        &[("test", 5), ("ok", 6), ("generated", 42)],
    ));
    let sampler: Arc<dyn Sampler + Send + Sync> = Arc::new(crate::registry::GreedySampler);
    let executor = PlanRuntimeAdmissionTestExecutor::new(128);
    let observation = executor.observer();
    let executor_owner = ExecutorOwner::new(Box::new(executor));
    let executor = observation;

    let engine = ContinuousBatchEngine::new(
        config,
        Arc::clone(&scheduler),
        Arc::clone(&tokenizer),
        sampler,
        executor_owner,
    )
    .unwrap();

    let mut request_ids = Vec::new();
    for prompt in ["test", "ok"] {
        let mut request = policy_request();
        request.prompt = prompt.to_string();
        request.sampling_params.max_tokens = 2;
        request
            .metadata
            .insert(PROMPT_TOKENS_METADATA_KEY.to_string(), serde_json::json!(1));
        scheduler.submit(request.clone()).await.unwrap();
        let tokens = tokenizer.encode(&request.prompt, true).unwrap();
        let mut sequence = SequenceState::new_with_tokenizer_and_model_vocab_size(
            request.clone(),
            tokens.clone(),
            Some(Arc::clone(&tokenizer)),
            Some(128),
        );
        let TokenAdmissionOutcome::Admitted(frontier) = engine
            .active_inner()
            .expect("engine execution is open")
            .model_executor
            .admit_tokens(ExecutionAdmission {
                context: ExecutorPrefillAdmission::for_product_request(
                    &request.id,
                    &tokens,
                    sequence.model_maximum_sequence_tokens(),
                    tokens.len(),
                    0,
                )
                .unwrap(),
                adapter: None,
            })
            .await
            .unwrap()
        else {
            panic!("fixture batch admission must succeed");
        };
        sequence.execution_frontier = Some(frontier);
        request_ids.push(request.id.clone());
        engine
            .active_inner()
            .expect("engine execution is open")
            .sequences
            .insert(request.id.clone(), sequence);
    }
    let batch = scheduler
        .next_batch(ferrum_interfaces::BatchHint::simple(2))
        .await
        .expect("two admitted prefills should form one scheduler cohort");
    assert_eq!(batch.requests.len(), 2);

    engine
        .active_inner()
        .expect("engine execution is open")
        .process_batch(&batch)
        .await
        .unwrap();

    assert_eq!(executor.batch_prefill_calls.load(Ordering::Relaxed), 1);
    assert_eq!(executor.prefill_calls.load(Ordering::Relaxed), 0);
    assert!(executor
        .retained
        .lock()
        .expect("retained admission mutex poisoned")
        .is_empty());
    let sequences = &engine
        .active_inner()
        .expect("engine execution is open")
        .sequences;
    let remaining_request_ids = sequences
        .snapshot()
        .iter()
        .map(|handle| handle.request_id().clone())
        .collect::<Vec<_>>();
    let scheduler_trace = scheduler.trace_snapshot();
    for request_id in request_ids {
        let sequence_handle = sequences.get(&request_id).unwrap_or_else(|| {
            panic!(
                "prefilled sequence {request_id} disappeared; remaining={remaining_request_ids:?}; scheduler={scheduler_trace:?}"
            )
        });
        let sequence_guard = sequence_handle.lock();
        let sequence = sequence_guard.as_ref().unwrap();
        assert!(sequence.prefill_complete);
        assert_eq!(sequence.generated_tokens.len(), 1);
        assert!(sequence.execution_frontier.is_some());
    }
}

#[tokio::test]
async fn plan_runtime_batch_prefill_deferral_falls_back_without_failing_requests() {
    let mut config = EngineConfig::default();
    config.kv_cache.max_blocks = 128;
    config.scheduler.max_running_requests = 2;
    let scheduler = Arc::new(ContinuousBatchScheduler::new(config.scheduler.clone()));
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(PolicyTokenizer::new(
        128,
        &[("test", 5), ("ok", 6), ("generated", 42)],
    ));
    let sampler: Arc<dyn Sampler + Send + Sync> = Arc::new(crate::registry::GreedySampler);
    let executor = PlanRuntimeAdmissionTestExecutor::new_with_batch_prefill_deferral(128);
    let observation = executor.observer();
    let executor_owner = ExecutorOwner::new(Box::new(executor));
    let executor = observation;

    let engine = ContinuousBatchEngine::new(
        config,
        Arc::clone(&scheduler),
        Arc::clone(&tokenizer),
        sampler,
        executor_owner,
    )
    .unwrap();

    let mut request_ids = Vec::new();
    for prompt in ["test", "ok"] {
        let mut request = policy_request();
        request.prompt = prompt.to_string();
        request.sampling_params.max_tokens = 2;
        request
            .metadata
            .insert(PROMPT_TOKENS_METADATA_KEY.to_string(), serde_json::json!(1));
        scheduler.submit(request.clone()).await.unwrap();
        let tokens = tokenizer.encode(&request.prompt, true).unwrap();
        let mut sequence = SequenceState::new_with_tokenizer_and_model_vocab_size(
            request.clone(),
            tokens.clone(),
            Some(Arc::clone(&tokenizer)),
            Some(128),
        );
        let TokenAdmissionOutcome::Admitted(frontier) = engine
            .active_inner()
            .expect("engine execution is open")
            .model_executor
            .admit_tokens(ExecutionAdmission {
                context: ExecutorPrefillAdmission::for_product_request(
                    &request.id,
                    &tokens,
                    sequence.model_maximum_sequence_tokens(),
                    tokens.len(),
                    0,
                )
                .unwrap(),
                adapter: None,
            })
            .await
            .unwrap()
        else {
            panic!("fixture batch admission must succeed");
        };
        sequence.execution_frontier = Some(frontier);
        request_ids.push(request.id.clone());
        engine
            .active_inner()
            .expect("engine execution is open")
            .sequences
            .insert(request.id.clone(), sequence);
    }
    let batch = scheduler
        .next_batch(ferrum_interfaces::BatchHint::simple(2))
        .await
        .expect("two admitted prefills should form one scheduler cohort");

    engine
        .active_inner()
        .expect("engine execution is open")
        .process_batch(&batch)
        .await
        .unwrap();

    assert_eq!(executor.batch_prefill_calls.load(Ordering::Relaxed), 1);
    assert_eq!(executor.prefill_calls.load(Ordering::Relaxed), 2);
    assert!(executor
        .retained
        .lock()
        .expect("retained admission mutex poisoned")
        .is_empty());
    let sequences = &engine
        .active_inner()
        .expect("engine execution is open")
        .sequences;
    for request_id in request_ids {
        let sequence_handle = sequences
            .get(&request_id)
            .expect("deferred batch participant must survive per-request fallback");
        let sequence_guard = sequence_handle.lock();
        let sequence = sequence_guard.as_ref().unwrap();
        assert!(sequence.prefill_complete);
        assert_eq!(sequence.generated_tokens.len(), 1);
    }
}

#[tokio::test]
async fn plan_runtime_serial_backing_growth_converges_before_batch_submission() {
    let mut config = EngineConfig::default();
    config.kv_cache.max_blocks = 128;
    config.scheduler.max_running_requests = 2;
    config.scheduler.prefill_first_until_active = Some(2);
    config.batching.max_batch_size = 2;
    config.batching.max_num_batched_tokens = 16;
    let scheduler = Arc::new(ContinuousBatchScheduler::new(config.scheduler.clone()));
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(PolicyTokenizer::new(
        128,
        &[("test", 5), ("ok", 6), ("generated", 42)],
    ));
    let sampler: Arc<dyn Sampler + Send + Sync> = Arc::new(crate::registry::GreedySampler);
    let executor = PlanRuntimeAdmissionTestExecutor::new_with_serial_backing_growth(128);
    let observation = executor.observer();
    let executor_owner = ExecutorOwner::new(Box::new(executor));
    let executor = observation;

    let engine = ContinuousBatchEngine::new(
        config,
        Arc::clone(&scheduler),
        Arc::clone(&tokenizer),
        sampler,
        executor_owner,
    )
    .unwrap();

    for prompt in ["test", "ok"] {
        let mut request = policy_request();
        request.prompt = prompt.to_string();
        request.sampling_params.max_tokens = 2;
        request
            .metadata
            .insert(PROMPT_TOKENS_METADATA_KEY.to_string(), serde_json::json!(1));
        scheduler.submit(request.clone()).await.unwrap();
        let tokens = tokenizer.encode(&request.prompt, true).unwrap();
        engine
            .active_inner()
            .expect("engine execution is open")
            .sequences
            .insert(
                request.id.clone(),
                SequenceState::new_with_tokenizer_and_model_vocab_size(
                    request,
                    tokens,
                    Some(Arc::clone(&tokenizer)),
                    Some(128),
                ),
            );
    }

    engine
        .active_inner()
        .expect("engine execution is open")
        .run_iteration()
        .await
        .unwrap();

    assert_eq!(executor.maintenance_calls.load(Ordering::Relaxed), 3);
    assert_eq!(executor.batch_prefill_calls.load(Ordering::Relaxed), 1);
    assert_eq!(executor.prefill_calls.load(Ordering::Relaxed), 0);
    assert!(executor
        .retained
        .lock()
        .expect("retained admission mutex poisoned")
        .is_empty());
    assert_eq!(scheduler.prefilling_count(), 0);
    assert_eq!(scheduler.decoding_count(), 2);
}

#[tokio::test]
async fn fill_first_priority_precedes_general_admission_without_starving_decode() {
    let mut config = EngineConfig::default();
    config.kv_cache.max_blocks = 128;
    config.scheduler.max_running_requests = 4;
    config.scheduler.prefill_first_until_active = Some(4);
    config.scheduler.prompt_token_estimate = true;
    config.batching.max_batch_size = 4;
    config.batching.max_num_batched_tokens = 2;
    let scheduler = Arc::new(ContinuousBatchScheduler::new(config.scheduler.clone()));
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(PolicyTokenizer::new(
        128,
        &[("test", 5), ("ok", 6), ("generated", 42)],
    ));
    let engine = ContinuousBatchEngine::new(
        config,
        Arc::clone(&scheduler),
        Arc::clone(&tokenizer),
        Arc::new(crate::registry::GreedySampler),
        ExecutorOwner::new(Box::new(PlanRuntimeChunkedPrefillTestExecutor::new(false))),
    )
    .unwrap();

    let mut incumbent = None;
    for prompts in [vec!["test"], vec!["test ok", "ok test", "ok ok"]] {
        for prompt in prompts {
            let mut request = policy_request();
            request.prompt = prompt.to_owned();
            request.sampling_params.max_tokens = 8;
            let tokens = tokenizer.encode(prompt, true).unwrap();
            request.metadata.insert(
                PROMPT_TOKENS_METADATA_KEY.to_owned(),
                serde_json::json!(tokens.len()),
            );
            incumbent.get_or_insert_with(|| request.id.clone());
            scheduler.submit(request.clone()).await.unwrap();
            engine.active_inner().unwrap().sequences.insert(
                request.id.clone(),
                SequenceState::new_with_tokenizer_and_model_vocab_size(
                    request,
                    tokens,
                    Some(Arc::clone(&tokenizer)),
                    Some(128),
                ),
            );
        }
        if scheduler.decoding_count() == 0 {
            for _ in 0..2 {
                engine
                    .active_inner()
                    .unwrap()
                    .run_iteration()
                    .await
                    .unwrap();
                if scheduler.decoding_count() == 1 {
                    break;
                }
            }
            assert_eq!(scheduler.decoding_count(), 1);
        }
    }
    let incumbent = incumbent.unwrap();
    let generated = || {
        let inner = engine.active_inner().unwrap();
        let sequence = inner.sequences.get(&incumbent).unwrap();
        let state = sequence.lock();
        state.as_ref().unwrap().generated_tokens.len()
    };
    assert_eq!(generated(), 1);

    engine
        .active_inner()
        .unwrap()
        .run_iteration()
        .await
        .unwrap();
    assert_eq!(scheduler.active_count(), 4);
    assert_eq!(scheduler.waiting_count(), 0);
    assert_eq!(scheduler.decoding_count(), 2);
    assert_eq!(scheduler.prefilling_count(), 2);
    assert_eq!(
        generated(),
        1,
        "general admission must not overturn this iteration's fill-first priority"
    );

    engine
        .active_inner()
        .unwrap()
        .run_iteration()
        .await
        .unwrap();
    assert_eq!(
        generated(),
        2,
        "the following iteration must resume decode at the active target"
    );
    engine.shutdown().await.unwrap();
}

#[tokio::test]
async fn request_publication_lock_is_released_during_device_execution() {
    let mut config = EngineConfig::default();
    config.kv_cache.max_blocks = 128;
    config.scheduler.max_running_requests = 2;
    let scheduler = Arc::new(ContinuousBatchScheduler::new(config.scheduler.clone()));
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> =
        Arc::new(PolicyTokenizer::new(128, &[("test", 5)]));
    let sampler: Arc<dyn Sampler + Send + Sync> = Arc::new(crate::registry::GreedySampler);
    let executor =
        PlanRuntimeAdmissionTestExecutor::new_with_prefill_latency(128, Duration::from_millis(100));
    let observation = executor.observer();
    let executor_owner = ExecutorOwner::new(Box::new(executor));
    let executor = observation;

    let engine = ContinuousBatchEngine::new(
        config,
        Arc::clone(&scheduler),
        Arc::clone(&tokenizer),
        sampler,
        executor_owner,
    )
    .unwrap();

    let mut request = policy_request();
    request.prompt = "test".to_string();
    request.sampling_params.max_tokens = 2;
    request
        .metadata
        .insert(PROMPT_TOKENS_METADATA_KEY.to_string(), serde_json::json!(1));
    scheduler.submit(request.clone()).await.unwrap();
    let tokens = tokenizer.encode(&request.prompt, true).unwrap();
    engine
        .active_inner()
        .expect("engine execution is open")
        .sequences
        .insert(
            request.id.clone(),
            SequenceState::new_with_tokenizer_and_model_vocab_size(
                request,
                tokens,
                Some(tokenizer),
                Some(128),
            ),
        );

    let inner = Arc::clone(&engine.active_inner().expect("engine execution is open"));
    let iteration = tokio::spawn(async move { inner.run_iteration().await });
    tokio::time::timeout(Duration::from_millis(50), async {
        while executor.prefill_calls.load(Ordering::Acquire) == 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("test prefill must enter device execution");

    let publication_inner = engine.active_inner().expect("engine execution is open");
    let publication_guard = tokio::time::timeout(
        Duration::from_millis(20),
        publication_inner.iteration_lock.lock(),
    )
    .await
    .expect("request publication must not wait for the device wave");
    drop(publication_guard);
    drop(publication_inner);
    iteration.await.unwrap().unwrap();
}

#[tokio::test]
async fn plan_runtime_chunked_prefill_retries_exact_chunk_and_samples_only_final_chunk() {
    let mut config = EngineConfig::default();
    config.kv_cache.max_blocks = 128;
    config.scheduler.max_running_requests = 1;
    config.scheduler.prefill_step_chunk = Some(2);
    let scheduler = Arc::new(ContinuousBatchScheduler::new(config.scheduler.clone()));
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> =
        Arc::new(ferrum_testkit::MockTokenizer::new(128));
    let sampler: Arc<dyn Sampler + Send + Sync> = Arc::new(ferrum_testkit::MockSampler);
    let executor = PlanRuntimeChunkedPrefillTestExecutor::new(true);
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
    let mut request = policy_request();
    request.prompt = "one two three four".to_string();
    request.sampling_params.max_tokens = 1;
    let request_id = request.id.clone();
    let infer_engine = Arc::clone(&engine);
    let inference = tokio::spawn(async move { infer_engine.infer(request).await });

    tokio::time::timeout(Duration::from_secs(1), async {
        while executor.capacity_wait_registrations.load(Ordering::Acquire) == 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("first prefill chunk must park on exact execution capacity");

    assert_eq!(
        *executor
            .attempted_chunks
            .lock()
            .expect("chunked prefill attempt mutex poisoned"),
        vec![PrefillChunk::new(0, 2, 5).unwrap()]
    );
    {
        let sequences = &engine
            .active_inner()
            .expect("engine execution is open")
            .sequences;
        let sequence_handle = sequences
            .get(&request_id)
            .expect("deferred prefill retains engine sequence state");
        let sequence_guard = sequence_handle.lock();
        let sequence = sequence_guard.as_ref().unwrap();
        assert_eq!(sequence.prefill_tokens_processed, 0);
        assert!(sequence.generated_tokens.is_empty());
    }
    assert_eq!(scheduler.prefilling_count(), 1);
    assert_eq!(
        scheduler
            .trace_snapshot()
            .execution_capacity_blocked_prefill_len,
        1
    );

    executor.publish_release();
    let response = tokio::time::timeout(Duration::from_secs(2), inference)
        .await
        .expect("capacity release must resume the exact prefill chunk")
        .expect("chunked prefill inference task must not panic")
        .unwrap();

    assert_eq!(response.response().finish_reason, FinishReason::Length);
    assert_eq!(
        response.response().tokens.len(),
        1,
        "only the final chunk may sample"
    );
    assert_eq!(executor.completed_chunks.load(Ordering::Relaxed), 3);
    assert_eq!(
        *executor
            .attempted_chunks
            .lock()
            .expect("chunked prefill attempt mutex poisoned"),
        vec![
            PrefillChunk::new(0, 2, 5).unwrap(),
            PrefillChunk::new(0, 2, 5).unwrap(),
            PrefillChunk::new(2, 2, 5).unwrap(),
            PrefillChunk::new(4, 1, 5).unwrap(),
        ]
    );
    assert!(executor
        .retained
        .lock()
        .expect("chunked prefill retained mutex poisoned")
        .is_empty());
    assert_eq!(
        scheduler
            .trace_snapshot()
            .execution_capacity_blocked_prefill_len,
        0
    );
    engine.shutdown().await.unwrap();
}

#[tokio::test]
async fn plan_runtime_partial_prefill_completion_commits_only_the_executor_prefix() {
    let mut config = EngineConfig::default();
    config.kv_cache.max_blocks = 128;
    config.scheduler.max_running_requests = 1;
    config.scheduler.prefill_step_chunk = Some(4);
    let scheduler = Arc::new(ContinuousBatchScheduler::new(config.scheduler.clone()));
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> =
        Arc::new(ferrum_testkit::MockTokenizer::new(128));
    let sampler: Arc<dyn Sampler + Send + Sync> = Arc::new(ferrum_testkit::MockSampler);
    let executor = PlanRuntimeChunkedPrefillTestExecutor::new_with_partial_first_prefill();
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
    request.prompt = "one two three four".to_string();
    request.sampling_params.max_tokens = 1;

    let response = engine.infer(request).await.unwrap();

    assert_eq!(response.response().finish_reason, FinishReason::Length);
    assert_eq!(
        response.response().tokens.len(),
        1,
        "only the final prefix may sample"
    );
    assert_eq!(executor.completed_chunks.load(Ordering::Relaxed), 3);
    assert_eq!(
        *executor
            .attempted_chunks
            .lock()
            .expect("chunked prefill attempt mutex poisoned"),
        vec![
            PrefillChunk::new(0, 4, 5).unwrap(),
            PrefillChunk::new(2, 2, 5).unwrap(),
            PrefillChunk::new(4, 1, 5).unwrap(),
        ]
    );
    assert!(executor
        .retained
        .lock()
        .expect("chunked prefill retained mutex poisoned")
        .is_empty());
    assert_eq!(
        scheduler
            .trace_snapshot()
            .execution_capacity_blocked_prefill_len,
        0
    );
    engine.shutdown().await.unwrap();
}

#[tokio::test]
async fn plan_runtime_one_token_prefill_without_external_releaser_fails_closed() {
    let mut config = EngineConfig::default();
    config.kv_cache.max_blocks = 128;
    config.scheduler.max_running_requests = 1;
    config.scheduler.prefill_step_chunk = Some(1);
    let scheduler = Arc::new(ContinuousBatchScheduler::new(config.scheduler.clone()));
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> =
        Arc::new(ferrum_testkit::MockTokenizer::new(128));
    let sampler: Arc<dyn Sampler + Send + Sync> = Arc::new(ferrum_testkit::MockSampler);
    let executor = PlanRuntimeChunkedPrefillTestExecutor::new(true);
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
    request.prompt = "one two three four".to_string();
    request.sampling_params.max_tokens = 1;
    let request_id = request.id.clone();

    let error = tokio::time::timeout(Duration::from_secs(2), engine.infer(request))
        .await
        .expect("minimum prefill frontier must not wait on itself")
        .expect_err("a minimum prefill frontier without an external releaser must fail closed");

    assert!(
        matches!(error, FerrumError::ResourceExhausted { .. }),
        "unexpected terminal error: {error:?}"
    );
    assert!(error
        .to_string()
        .contains("one-token prefill does not fit and has no external capacity releaser"));
    assert_eq!(
        executor.capacity_wait_registrations.load(Ordering::Relaxed),
        0,
        "self-only capacity failure must not register a passive waiter"
    );
    assert_eq!(
        scheduler
            .trace_snapshot()
            .execution_capacity_blocked_prefill_len,
        0
    );
    assert_eq!(executor.completed_chunks.load(Ordering::Relaxed), 0);
    assert_eq!(
        executor
            .attempted_chunks
            .lock()
            .expect("chunked prefill attempt mutex poisoned")
            .len(),
        1,
        "a terminal minimum frontier must not be retried"
    );
    assert!(executor.tokens.frontier_for_request(&request_id).is_none());
    assert!(executor
        .retained
        .lock()
        .expect("chunked prefill retained mutex poisoned")
        .is_empty());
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
    engine.shutdown().await.unwrap();
}
