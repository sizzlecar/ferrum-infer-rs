use super::*;

#[tokio::test]
async fn partial_prefill_completion_limits_the_next_scheduled_frontier() {
    use ferrum_runtime::{CapacityAvailabilityEpoch, CapacityAvailabilitySource};
    use std::num::NonZeroU64;

    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        max_running_requests: 1,
        prefill_step_chunk: Some(4),
        ..SchedulerConfig::default()
    });
    let request = create_test_request_with_prompt_tokens(Priority::Normal, 8);
    let request_id = request.id.clone();
    scheduler.submit(request).await.unwrap();
    let availability =
        [
            CapacityAvailabilityEpoch::new(CapacityAvailabilitySource::ActiveSequenceSlots, 1)
                .unwrap(),
        ];
    let wake = AdmissionWakeSnapshot::new(
        AdmissionWakeEpochs::new(NonZeroU64::new(31).unwrap(), 0, 0, 0),
        &availability,
    );

    let first = scheduler
        .next_batch_with_dynamic_admission(BatchHint::simple(1), wake, &mut |request| {
            AdmissionProbeOutcome::Admitted(ExecutorPrefillAdmissionReceipt {
                request_id: request.id.clone(),
            })
        })
        .unwrap()
        .unwrap();
    assert_eq!(first.requests[0].tokens_to_process, Some(4));
    assert!(!scheduler
        .mark_prefill_chunk_processed_with_capacity_feedback(&request_id, 8, 4, 2)
        .unwrap());

    let second = scheduler
        .next_batch_with_dynamic_admission(BatchHint::simple(1), wake, &mut |_| {
            panic!("active prefill must not re-enter admission")
        })
        .unwrap()
        .unwrap();
    assert_eq!(second.requests[0].tokens_processed, 2);
    assert_eq!(second.requests[0].tokens_to_process, Some(2));
    assert!(!scheduler
        .mark_prefill_chunk_processed_with_capacity_feedback(&request_id, 8, 2, 2)
        .unwrap());

    let third = scheduler
        .next_batch_with_dynamic_admission(BatchHint::simple(1), wake, &mut |_| {
            panic!("active prefill must not re-enter admission")
        })
        .unwrap()
        .unwrap();
    assert_eq!(third.requests[0].tokens_processed, 4);
    assert_eq!(third.requests[0].tokens_to_process, Some(4));
}

#[test]
fn prefill_step_chunk_caps_prefill_first_batches() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        prompt_token_estimate: true,
        prefill_first_until_active: Some(4),
        prefill_step_chunk: Some(128),
        ..SchedulerConfig::default()
    });

    for _ in 0..4 {
        enqueue_waiting(
            &scheduler,
            create_test_request_with_prompt_tokens(Priority::Normal, 512),
        );
    }

    let batch = scheduler
        .create_iteration_batch(BatchHint {
            max_batch_size: 8,
            max_tokens: 2048,
            target_latency_ms: None,
            available_memory: None,
            resource_constraints: Default::default(),
        })
        .unwrap();

    assert_eq!(batch.requests.len(), 4);
    assert_eq!(
        batch
            .requests
            .iter()
            .map(|request| request.tokens_to_process)
            .collect::<Vec<_>>(),
        vec![Some(128), Some(128), Some(128), Some(128)]
    );
    assert_eq!(batch.resource_requirements.gpu_memory, (4 * 128) * 16);
}

#[test]
fn elastic_prefill_budget_uses_live_capacity_not_configured_concurrency() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        max_running_requests: 16,
        prompt_token_estimate: true,
        prefill_first_until_active: Some(16),
        prefill_step_chunk: None,
        ..SchedulerConfig::default()
    });

    enqueue_waiting(
        &scheduler,
        create_test_request_with_prompt_tokens(Priority::Normal, 64),
    );

    let batch = scheduler
        .create_iteration_batch(BatchHint {
            max_batch_size: 16,
            max_tokens: 192,
            target_latency_ms: None,
            available_memory: None,
            resource_constraints: Default::default(),
        })
        .unwrap();

    assert_eq!(batch.requests.len(), 1);
    assert_eq!(batch.requests[0].tokens_to_process, Some(64));
    assert_eq!(batch.resource_requirements.gpu_memory, 64 * 16);
}

#[test]
fn active_decode_prefill_chunk_only_caps_when_decode_is_active() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        prompt_token_estimate: true,
        active_decode_prefill_chunk: Some(64),
        ..SchedulerConfig::default()
    });
    let hint = BatchHint {
        max_batch_size: 2,
        max_tokens: 512,
        target_latency_ms: None,
        available_memory: None,
        resource_constraints: Default::default(),
    };

    let first = create_test_request_with_prompt_tokens(Priority::Normal, 256);
    let first_id = first.id.clone();
    enqueue_waiting(&scheduler, first);
    let initial_batch = scheduler.create_iteration_batch(hint.clone()).unwrap();
    assert_eq!(initial_batch.requests.len(), 1);
    assert_eq!(initial_batch.resource_requirements.gpu_memory, 256 * 16);
    scheduler.mark_prefill_complete(&first_id, 256);

    enqueue_waiting(
        &scheduler,
        create_test_request_with_prompt_tokens(Priority::Normal, 256),
    );
    let mixed_batch = scheduler.create_iteration_batch(hint).unwrap();
    assert_eq!(mixed_batch.requests.len(), 2);
    assert_eq!(mixed_batch.resource_requirements.gpu_memory, (1 + 64) * 16);
}

#[tokio::test]
async fn metal_plan_default_limits_low_concurrency_prefill_until_decoder_finishes() {
    let mut hardware = ferrum_types::HardwareCapabilities::unknown();
    hardware.backend = "metal".into();
    let mut workload = ferrum_types::WorkloadProfile::serving_default();
    workload.target_concurrency = 16;
    let resolved = ferrum_types::FerrumConfigBuilder::new(
        ferrum_types::RuntimeConfigSnapshot::from_env_vars(std::iter::empty::<(&str, &str)>()),
    )
    .with_hardware_capabilities(hardware)
    .with_workload_profile(workload)
    .with_execution_planning_model(ferrum_types::ExecutionPlanningModel::CompiledPlan)
    .resolve()
    .unwrap();
    let mut engine = ferrum_types::EngineConfig::default();
    engine
        .apply_runtime_config_snapshot(&resolved.runtime_config)
        .unwrap();
    let cap = engine.scheduler.active_decode_prefill_chunk.unwrap();
    let scheduler = ContinuousBatchScheduler::new(engine.scheduler);
    let hint = BatchHint {
        max_batch_size: 16,
        max_tokens: cap * 16,
        target_latency_ms: None,
        available_memory: None,
        resource_constraints: Default::default(),
    };
    let cold_tokens = cap * 4 + 3;
    let decoder = create_test_request_with_prompt_tokens(Priority::Normal, cold_tokens);
    let decoder_id = decoder.id.clone();
    enqueue_waiting(&scheduler, decoder);
    let cold = scheduler.create_iteration_batch(hint.clone()).unwrap();
    assert_eq!(cold.requests.len(), 1);
    assert_eq!(cold.requests[0].tokens_to_process, Some(cold_tokens));
    scheduler.mark_prefill_complete(&decoder_id, cold_tokens);
    let decoding = scheduler.create_iteration_batch(hint.clone()).unwrap();
    assert_eq!(decoding.requests.len(), 1);
    assert_eq!(decoding.requests[0].request.id, decoder_id);
    scheduler.update_decode_progress(&decoder_id, 1);

    let long_tokens = cap * 8 + 7;
    let prefill = create_test_request_with_prompt_tokens(Priority::Normal, long_tokens);
    let prefill_id = prefill.id.clone();
    enqueue_waiting(&scheduler, prefill);
    let mixed = scheduler.create_iteration_batch(hint.clone()).unwrap();
    assert!(mixed.requests.iter().any(|r| r.request.id == decoder_id));
    let first_chunk = mixed
        .requests
        .iter()
        .find(|r| r.request.id == prefill_id)
        .unwrap()
        .tokens_to_process
        .unwrap();
    assert!(first_chunk > 0 && first_chunk <= cap && first_chunk < long_tokens);
    assert!(!scheduler.mark_prefill_chunk_processed(&prefill_id, long_tokens, first_chunk));

    scheduler
        .complete(
            decoder_id.clone(),
            &InferenceResponse {
                request_id: decoder_id,
                text: String::new(),
                tokens: Vec::new(),
                finish_reason: ferrum_types::FinishReason::Length,
                usage: ferrum_types::TokenUsage::new(cold_tokens, 1),
                latency_ms: 0,
                created_at: chrono::Utc::now(),
                metadata: Default::default(),
                api_response: None,
                execution_evidence: None,
            },
        )
        .await
        .unwrap();
    let resumed = scheduler.create_iteration_batch(hint).unwrap();
    assert_eq!(resumed.requests.len(), 1);
    assert_eq!(resumed.requests[0].request.id, prefill_id);
    assert_eq!(
        resumed.requests[0].tokens_to_process,
        Some(long_tokens - first_chunk)
    );
}

#[test]
fn active_decode_prefill_chunk_caps_aggregate_mixed_prefill_tokens() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        prompt_token_estimate: true,
        active_decode_prefill_chunk: Some(64),
        ..SchedulerConfig::default()
    });
    let hint = BatchHint {
        max_batch_size: 8,
        max_tokens: 2048,
        target_latency_ms: None,
        available_memory: None,
        resource_constraints: Default::default(),
    };

    let first = create_test_request_with_prompt_tokens(Priority::Normal, 256);
    let first_id = first.id.clone();
    enqueue_waiting(&scheduler, first);
    let initial_batch = scheduler.create_iteration_batch(hint.clone()).unwrap();
    assert_eq!(initial_batch.requests.len(), 1);
    scheduler.mark_prefill_complete(&first_id, 256);

    for _ in 0..4 {
        enqueue_waiting(
            &scheduler,
            create_test_request_with_prompt_tokens(Priority::Normal, 256),
        );
    }

    let mixed_batch = scheduler.create_iteration_batch(hint).unwrap();
    assert_eq!(
        mixed_batch.requests.len(),
        5,
        "low decode pressure should admit more prefill chunks from batch headroom"
    );
    assert_eq!(mixed_batch.resource_requirements.gpu_memory, (1 + 256) * 16);
    assert_eq!(
        scheduler.prefilling_count(),
        4,
        "waiting requests may be promoted, but scheduling must respect the mixed-prefill budget"
    );
}

#[test]
fn active_decode_prefill_budget_scales_down_with_decode_pressure() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        prompt_token_estimate: true,
        active_decode_prefill_chunk: Some(64),
        ..SchedulerConfig::default()
    });
    let hint = BatchHint {
        max_batch_size: 8,
        max_tokens: 2048,
        target_latency_ms: None,
        available_memory: None,
        resource_constraints: Default::default(),
    };

    let mut decode_ids = Vec::new();
    for _ in 0..6 {
        let request = create_test_request_with_prompt_tokens(Priority::Normal, 128);
        decode_ids.push(request.id.clone());
        enqueue_waiting(&scheduler, request);
    }
    let initial_batch = scheduler.create_iteration_batch(hint.clone()).unwrap();
    assert_eq!(initial_batch.requests.len(), 6);
    for id in &decode_ids {
        scheduler.mark_prefill_complete(id, 128);
    }

    for _ in 0..4 {
        enqueue_waiting(
            &scheduler,
            create_test_request_with_prompt_tokens(Priority::Normal, 256),
        );
    }

    let mixed_batch = scheduler.create_iteration_batch(hint).unwrap();
    assert_eq!(
        mixed_batch.requests.len(),
        8,
        "high decode pressure should admit bounded partial prefills up to available slots"
    );
    assert_eq!(mixed_batch.resource_requirements.gpu_memory, (6 + 128) * 16);
}

#[test]
fn active_decode_prefill_budget_uses_all_live_headroom_for_small_final_chunks() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        max_running_requests: 32,
        prompt_token_estimate: true,
        prefill_step_chunk: Some(6),
        ..SchedulerConfig::default()
    });
    let hint = BatchHint {
        max_batch_size: 32,
        max_tokens: 192,
        target_latency_ms: None,
        available_memory: None,
        resource_constraints: Default::default(),
    };

    let mut decode_ids = Vec::new();
    for _ in 0..19 {
        let request = create_test_request_with_prompt_tokens(Priority::Normal, 1);
        decode_ids.push(request.id.clone());
        enqueue_waiting(&scheduler, request);
    }
    let initial_batch = scheduler.create_iteration_batch(hint.clone()).unwrap();
    assert_eq!(initial_batch.requests.len(), 19);
    for id in &decode_ids {
        scheduler.mark_prefill_complete(id, 1);
    }

    for _ in 0..13 {
        enqueue_waiting(
            &scheduler,
            create_test_request_with_prompt_tokens(Priority::Normal, 1),
        );
    }

    let mixed_batch = scheduler.create_iteration_batch(hint).unwrap();
    let prefill_tokens: Vec<_> = mixed_batch
        .requests
        .iter()
        .filter(|request| !decode_ids.contains(&request.request.id))
        .map(|request| request.tokens_to_process)
        .collect();

    assert_eq!(
        mixed_batch.requests.len(),
        32,
        "small final prefill chunks should spend all live batch headroom"
    );
    assert_eq!(prefill_tokens, vec![Some(1); 13]);
}

#[test]
fn active_decode_prefill_budget_uses_all_live_headroom_when_token_budget_allows() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        max_running_requests: 32,
        prompt_token_estimate: true,
        active_decode_prefill_chunk: Some(8192),
        prefill_step_chunk: Some(64),
        ..SchedulerConfig::default()
    });
    let hint = BatchHint {
        max_batch_size: 32,
        max_tokens: 8192,
        target_latency_ms: None,
        available_memory: None,
        resource_constraints: Default::default(),
    };

    let mut decode_ids = Vec::new();
    for _ in 0..7 {
        let request = create_test_request_with_prompt_tokens(Priority::Normal, 128);
        decode_ids.push(request.id.clone());
        enqueue_waiting(&scheduler, request);
    }
    let initial_batch = scheduler.create_iteration_batch(hint.clone()).unwrap();
    assert_eq!(initial_batch.requests.len(), 7);
    for id in &decode_ids {
        scheduler.mark_prefill_complete(id, 128);
    }

    for _ in 0..25 {
        enqueue_waiting(
            &scheduler,
            create_test_request_with_prompt_tokens(Priority::Normal, 256),
        );
    }

    let mixed_batch = scheduler.create_iteration_batch(hint).unwrap();
    let prefill_tokens: Vec<_> = mixed_batch
        .requests
        .iter()
        .filter(|request| request.tokens_to_process != Some(1))
        .map(|request| request.tokens_to_process)
        .collect();
    assert_eq!(
        mixed_batch.requests.len(),
        32,
        "mixed prefill should spend live sequence headroom while respecting the token budget"
    );
    assert_eq!(prefill_tokens, vec![Some(64); 25]);
    assert_eq!(
        mixed_batch.resource_requirements.gpu_memory,
        (7 + 1600) * 16
    );
}

#[test]
fn active_decode_prefill_budget_stops_at_live_token_budget() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        max_running_requests: 32,
        prompt_token_estimate: true,
        active_decode_prefill_chunk: Some(64),
        prefill_step_chunk: Some(64),
        ..SchedulerConfig::default()
    });
    let initial_hint = BatchHint {
        max_batch_size: 32,
        max_tokens: 8192,
        target_latency_ms: None,
        available_memory: None,
        resource_constraints: Default::default(),
    };

    let mut decode_ids = Vec::new();
    for _ in 0..7 {
        let request = create_test_request_with_prompt_tokens(Priority::Normal, 128);
        decode_ids.push(request.id.clone());
        enqueue_waiting(&scheduler, request);
    }
    let initial_batch = scheduler.create_iteration_batch(initial_hint).unwrap();
    assert_eq!(initial_batch.requests.len(), 7);
    for id in &decode_ids {
        scheduler.mark_prefill_complete(id, 128);
    }

    for _ in 0..25 {
        enqueue_waiting(
            &scheduler,
            create_test_request_with_prompt_tokens(Priority::Normal, 256),
        );
    }

    let mixed_batch = scheduler
        .create_iteration_batch(BatchHint {
            max_batch_size: 32,
            max_tokens: 199,
            target_latency_ms: None,
            available_memory: None,
            resource_constraints: Default::default(),
        })
        .unwrap();
    let prefill_tokens: Vec<_> = mixed_batch
        .requests
        .iter()
        .filter(|request| request.tokens_to_process != Some(1))
        .map(|request| request.tokens_to_process)
        .collect();

    assert_eq!(mixed_batch.requests.len(), 10);
    assert_eq!(prefill_tokens, vec![Some(64); 3]);
    assert_eq!(mixed_batch.resource_requirements.gpu_memory, 199 * 16);
}

/// Chunked prefill state machine: advance across multiple iterations,
/// transition Prefilling → Decoding only on the final chunk.
#[tokio::test]
async fn chunked_prefill_advances_across_iterations() {
    let cb_cfg = ContinuousBatchConfig {
        enable_chunked_prefill: true,
        prefill_chunk_size: 128,
        ..ContinuousBatchConfig::default()
    };
    let scheduler = ContinuousBatchScheduler::with_cb_config(SchedulerConfig::default(), cb_cfg);

    let request = create_test_request(Priority::Normal);
    let req_id = request.id.clone();
    scheduler.submit(request).await.unwrap();

    // Pull a batch to promote waiting → prefilling
    let _ = scheduler.next_batch(BatchHint::simple(1024)).await;
    assert_eq!(scheduler.prefilling_count(), 1);
    assert_eq!(scheduler.decoding_count(), 0);

    // Engine reports: prompt is 400 tokens, first chunk processed 128.
    // 128 < 400 → still prefilling, no phase transition.
    let done = scheduler.mark_prefill_chunk_processed(&req_id, 400, 128);
    assert!(!done, "first chunk should not finish prefill");
    assert_eq!(scheduler.prefilling_count(), 1);
    assert_eq!(scheduler.decoding_count(), 0);

    // Second chunk — 256 of 400.
    let done = scheduler.mark_prefill_chunk_processed(&req_id, 400, 128);
    assert!(!done);
    assert_eq!(scheduler.prefilling_count(), 1);
    assert_eq!(scheduler.decoding_count(), 0);

    // Final chunk — covers remaining 144 (saturates at 400).
    let done = scheduler.mark_prefill_chunk_processed(&req_id, 400, 200);
    assert!(done, "last chunk should complete prefill");
    assert_eq!(scheduler.prefilling_count(), 0);
    assert_eq!(scheduler.decoding_count(), 1);
}

/// Legacy one-shot `mark_prefill_complete` still promotes correctly and
/// sets offset to total (so the request won't be double-scheduled for
/// more prefill if somehow still in the queue).
#[tokio::test]
async fn mark_prefill_complete_sets_offset_to_total() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig::default());
    let request = create_test_request(Priority::Normal);
    let req_id = request.id.clone();
    scheduler.submit(request).await.unwrap();
    let _ = scheduler.next_batch(BatchHint::simple(1024)).await;

    scheduler.mark_prefill_complete(&req_id, 256);

    assert_eq!(scheduler.prefilling_count(), 0);
    assert_eq!(scheduler.decoding_count(), 1);
}
