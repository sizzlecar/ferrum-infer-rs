use super::*;

#[tokio::test]
async fn test_batch_creation() {
    let config = SchedulerConfig::default();
    let scheduler = ContinuousBatchScheduler::new(config);

    // Submit some requests
    for _ in 0..5 {
        scheduler
            .submit(create_test_request(Priority::Normal))
            .await
            .unwrap();
    }

    // Get batch
    let batch = scheduler.next_batch(BatchHint::simple(10)).await;
    assert!(batch.is_some());

    // Requests should have been promoted
    assert!(scheduler.prefilling_count() > 0 || scheduler.decoding_count() > 0);
}

#[test]
fn prompt_token_metadata_expands_prefill_admission() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        prompt_token_estimate: true,
        ..SchedulerConfig::default()
    });

    for _ in 0..16 {
        enqueue_waiting(
            &scheduler,
            create_test_request_with_prompt_tokens(Priority::Normal, 256),
        );
    }

    let hint = BatchHint {
        max_batch_size: 32,
        max_tokens: 2048,
        target_latency_ms: None,
        available_memory: None,
        resource_constraints: Default::default(),
    };
    let first_batch = scheduler.create_iteration_batch(hint.clone()).unwrap();
    assert_eq!(first_batch.requests.len(), 8);

    for request in first_batch.requests {
        scheduler.mark_prefill_complete(&request.request.id, 256);
    }

    let mixed_batch = scheduler.create_iteration_batch(hint).unwrap();
    assert_eq!(mixed_batch.requests.len(), 16);
    assert_eq!(mixed_batch.resource_requirements.gpu_memory, 2048 * 16);
}

#[test]
fn prompt_token_metadata_can_be_disabled_for_prefill_admission() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        prompt_token_estimate: false,
        ..SchedulerConfig::default()
    });

    for _ in 0..16 {
        enqueue_waiting(
            &scheduler,
            create_test_request_with_prompt_tokens(Priority::Normal, 256),
        );
    }

    let batch = scheduler
        .create_iteration_batch(BatchHint {
            max_batch_size: 32,
            max_tokens: 2048,
            target_latency_ms: None,
            available_memory: None,
            resource_constraints: Default::default(),
        })
        .unwrap();
    assert_eq!(batch.requests.len(), 4);
}

#[test]
fn scheduler_runtime_config_is_captured_at_construction() {
    let mut config = SchedulerConfig {
        prompt_token_estimate: true,
        ..SchedulerConfig::default()
    };
    let scheduler = ContinuousBatchScheduler::new(config.clone());
    config.prompt_token_estimate = false;

    for _ in 0..16 {
        enqueue_waiting(
            &scheduler,
            create_test_request_with_prompt_tokens(Priority::Normal, 256),
        );
    }

    let batch = scheduler
        .create_iteration_batch(BatchHint {
            max_batch_size: 32,
            max_tokens: 2048,
            target_latency_ms: None,
            available_memory: None,
            resource_constraints: Default::default(),
        })
        .unwrap();
    assert_eq!(batch.requests.len(), 8);
}

#[test]
fn max_running_requests_limits_waiting_admission() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        max_running_requests: 1,
        prompt_token_estimate: true,
        ..SchedulerConfig::default()
    });

    for _ in 0..3 {
        enqueue_waiting(
            &scheduler,
            create_test_request_with_prompt_tokens(Priority::Normal, 128),
        );
    }

    let hint = BatchHint {
        max_batch_size: 8,
        max_tokens: 1024,
        target_latency_ms: None,
        available_memory: None,
        resource_constraints: Default::default(),
    };
    let first_batch = scheduler.create_iteration_batch(hint.clone()).unwrap();
    assert_eq!(first_batch.requests.len(), 1);
    assert_eq!(scheduler.prefilling_count(), 1);
    assert_eq!(scheduler.waiting_count(), 2);

    let active_batch = scheduler.create_iteration_batch(hint).unwrap();
    assert_eq!(active_batch.requests.len(), 1);
    assert_eq!(
        active_batch.requests[0].request.id, first_batch.requests[0].request.id,
        "scheduler must not admit another waiting request while the active cap is full"
    );
    assert_eq!(scheduler.prefilling_count(), 1);
    assert_eq!(scheduler.waiting_count(), 2);
}

#[test]
fn newly_admitted_prefill_uses_remaining_budget_with_decode() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        prompt_token_estimate: true,
        ..SchedulerConfig::default()
    });
    let hint = BatchHint {
        max_batch_size: 4,
        max_tokens: 4,
        target_latency_ms: None,
        available_memory: None,
        resource_constraints: Default::default(),
    };

    let first = create_test_request_with_prompt_tokens(Priority::Normal, 2);
    let first_id = first.id.clone();
    enqueue_waiting(&scheduler, first);
    let first_batch = scheduler.create_iteration_batch(hint.clone()).unwrap();
    assert_eq!(first_batch.requests.len(), 1);
    scheduler.mark_prefill_complete(&first_id, 2);

    let second = create_test_request_with_prompt_tokens(Priority::Normal, 2);
    let second_id = second.id.clone();
    enqueue_waiting(&scheduler, second);

    let mixed_batch = scheduler.create_iteration_batch(hint).unwrap();
    let ids: HashSet<RequestId> = mixed_batch
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    assert_eq!(mixed_batch.requests.len(), 2);
    assert!(
        ids.contains(&first_id),
        "decode request should remain scheduled"
    );
    assert!(
        ids.contains(&second_id),
        "newly admitted prefill should use remaining same-iteration budget"
    );
    assert_eq!(mixed_batch.resource_requirements.gpu_memory, 3 * 16);
}

#[test]
fn default_scheduler_caps_mixed_prefill_only_under_decode_pressure() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        max_running_requests: 8,
        prompt_token_estimate: true,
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
    let first_batch = scheduler.create_iteration_batch(hint.clone()).unwrap();
    assert_eq!(first_batch.requests.len(), 1);
    scheduler.mark_prefill_complete(&first_id, 256);

    for _ in 0..4 {
        enqueue_waiting(
            &scheduler,
            create_test_request_with_prompt_tokens(Priority::Normal, 256),
        );
    }

    let low_decode_pressure = scheduler.create_iteration_batch(hint.clone()).unwrap();
    assert_eq!(
        low_decode_pressure.requests.len(),
        5,
        "small decode cohorts should use remaining token budget to build concurrency"
    );
    assert_eq!(
        low_decode_pressure.resource_requirements.gpu_memory,
        (1 + 4 * 256) * 16
    );
    assert_eq!(
        low_decode_pressure
            .requests
            .iter()
            .filter(|request| request.request.id != first_id)
            .map(|request| request.tokens_to_process)
            .collect::<Vec<_>>(),
        vec![Some(256), Some(256), Some(256), Some(256)]
    );

    for request in low_decode_pressure
        .requests
        .iter()
        .filter(|request| request.request.id != first_id)
    {
        scheduler.mark_prefill_complete(&request.request.id, 256);
    }
    assert_eq!(scheduler.decoding_count(), 5);

    for _ in 0..4 {
        enqueue_waiting(
            &scheduler,
            create_test_request_with_prompt_tokens(Priority::Normal, 256),
        );
    }

    let high_decode_pressure = scheduler.create_iteration_batch(hint).unwrap();
    let prefill_tokens: Vec<_> = high_decode_pressure
        .requests
        .iter()
        .filter(|request| request.tokens_to_process != Some(1))
        .map(|request| request.tokens_to_process)
        .collect();
    assert_eq!(
        high_decode_pressure.requests.len(),
        8,
        "high decode pressure should admit bounded partial prefills up to available slots"
    );
    assert_eq!(prefill_tokens, vec![Some(64), Some(64), Some(64)]);
    assert_eq!(
        high_decode_pressure.resource_requirements.gpu_memory,
        (5 + 192) * 16
    );
}

#[test]
fn max_batched_tokens_limits_prefill_admission_by_prompt_tokens() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        prompt_token_estimate: true,
        ..SchedulerConfig::default()
    });

    for _ in 0..4 {
        enqueue_waiting(
            &scheduler,
            create_test_request_with_prompt_tokens(Priority::Normal, 256),
        );
    }

    let batch = scheduler
        .create_iteration_batch(BatchHint {
            max_batch_size: 8,
            max_tokens: 512,
            target_latency_ms: None,
            available_memory: None,
            resource_constraints: Default::default(),
        })
        .unwrap();

    assert_eq!(batch.requests.len(), 2);
    assert_eq!(batch.resource_requirements.gpu_memory, 512 * 16);
    assert_eq!(
        scheduler.prefilling_count(),
        4,
        "max_tokens limits the emitted iteration batch, not waiting-to-prefill promotion"
    );
    assert_eq!(scheduler.waiting_count(), 0);
}

#[test]
fn long_prefill_uses_remaining_step_budget_instead_of_fixed_chunk() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        prompt_token_estimate: true,
        ..SchedulerConfig::default()
    });

    for _ in 0..2 {
        enqueue_waiting(
            &scheduler,
            create_test_request_with_prompt_tokens(Priority::Normal, 1536),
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

    assert_eq!(batch.requests.len(), 2);
    assert_eq!(
        batch
            .requests
            .iter()
            .map(|request| request.tokens_to_process)
            .collect::<Vec<_>>(),
        vec![Some(1536), Some(512)]
    );
    assert_eq!(batch.resource_requirements.gpu_memory, 2048 * 16);
}
