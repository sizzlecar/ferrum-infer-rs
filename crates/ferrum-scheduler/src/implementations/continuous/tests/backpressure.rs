use super::*;

#[tokio::test]
async fn capacity_backpressure_survives_partial_prefill_and_waits_for_release() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        max_running_requests: 4,
        prompt_token_estimate: true,
        ..SchedulerConfig::default()
    });
    let hint = BatchHint {
        max_batch_size: 4,
        max_tokens: 1024,
        target_latency_ms: None,
        available_memory: None,
        resource_constraints: Default::default(),
    };

    for _ in 0..4 {
        enqueue_waiting(
            &scheduler,
            create_test_request_with_prompt_tokens(Priority::Normal, 128),
        );
    }

    let first_batch = scheduler.create_iteration_batch(hint.clone()).unwrap();
    let first_ids: Vec<RequestId> = first_batch
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    for request in &first_batch.requests {
        assert!(scheduler.defer_prefill_to_waiting(&request.request.id));
    }
    assert_eq!(
        scheduler.trace_snapshot().capacity_backpressure_admit_limit,
        Some(2)
    );

    let second_batch = scheduler.create_iteration_batch(hint.clone()).unwrap();
    assert_eq!(second_batch.requests.len(), 2);
    let second_ids: HashSet<RequestId> = second_batch
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    let progressed_id = second_batch.requests[0].request.id.clone();
    assert!(!scheduler.mark_prefill_chunk_processed(&progressed_id, 128, 1));
    assert_eq!(
        scheduler.trace_snapshot().capacity_backpressure_admit_limit,
        Some(2),
        "partial prefill progress still consumes capacity and should not reopen the failed width"
    );
    assert!(scheduler.mark_prefill_chunk_processed(&progressed_id, 128, 127));
    assert_eq!(
        scheduler.trace_snapshot().capacity_backpressure_admit_limit,
        None,
        "full prefill completion should relax the capacity backpressure window"
    );

    let third_batch = scheduler.create_iteration_batch(hint).unwrap();
    assert_eq!(
        third_batch.requests.len(),
        2,
        "prefill completion may continue existing active work but must not release blocked waiting prefills"
    );
    let after = scheduler.trace_snapshot();
    assert_eq!(after.waiting_queue_len, 2);
    assert_eq!(after.active_len, 2);

    let response = InferenceResponse {
        request_id: progressed_id.clone(),
        text: String::new(),
        tokens: Vec::new(),
        finish_reason: ferrum_types::FinishReason::Length,
        usage: ferrum_types::TokenUsage::new(0, 0),
        latency_ms: 0,
        created_at: chrono::Utc::now(),
        metadata: Default::default(),
        api_response: None,
        execution_evidence: None,
    };
    scheduler.complete(progressed_id, &response).await.unwrap();
    scheduler.record_external_capacity_release();

    let after_release_batch = scheduler
        .create_iteration_batch(BatchHint {
            max_batch_size: 4,
            max_tokens: 1024,
            target_latency_ms: None,
            available_memory: None,
            resource_constraints: Default::default(),
        })
        .unwrap();
    let after_release_ids: HashSet<RequestId> = after_release_batch
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    assert!(
        first_ids
            .iter()
            .any(|id| !second_ids.contains(id) && after_release_ids.contains(id)),
        "confirmed physical release after completion should reopen blocked waiting prefills"
    );
}

#[tokio::test]
async fn capacity_backpressure_survives_cancel_without_token_progress() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        max_running_requests: 4,
        prompt_token_estimate: true,
        ..SchedulerConfig::default()
    });
    let hint = BatchHint {
        max_batch_size: 4,
        max_tokens: 1024,
        target_latency_ms: None,
        available_memory: None,
        resource_constraints: Default::default(),
    };

    for _ in 0..4 {
        enqueue_waiting(
            &scheduler,
            create_test_request_with_prompt_tokens(Priority::Normal, 128),
        );
    }

    let first_batch = scheduler.create_iteration_batch(hint).unwrap();
    let first_ids: Vec<_> = first_batch
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    for request_id in &first_ids {
        assert!(scheduler.defer_prefill_to_waiting(request_id));
    }
    assert_eq!(
        scheduler.trace_snapshot().capacity_backpressure_admit_limit,
        Some(2)
    );

    assert!(scheduler.cancel(first_ids[0].clone()).await.unwrap());
    let after_cancel = scheduler.trace_snapshot();
    assert_eq!(after_cancel.cancelled_total, 1);
    assert_eq!(
        after_cancel.capacity_backpressure_admit_limit,
        Some(2),
        "logical cancellation is not evidence that physical capacity or the failed admission width now fits"
    );
}

#[tokio::test]
async fn prefill_capacity_defer_waits_for_release_while_decode_active() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        max_running_requests: 4,
        prompt_token_estimate: true,
        prefill_first_until_active: Some(4),
        ..SchedulerConfig::default()
    });

    for _ in 0..4 {
        enqueue_waiting(
            &scheduler,
            create_test_request_with_prompt_tokens(Priority::Normal, 128),
        );
    }

    let hint = BatchHint {
        max_batch_size: 4,
        max_tokens: 512,
        target_latency_ms: None,
        available_memory: None,
        resource_constraints: Default::default(),
    };
    let first_batch = scheduler.create_iteration_batch(hint.clone()).unwrap();
    assert_eq!(first_batch.requests.len(), 4);
    let first_ids: Vec<RequestId> = first_batch
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    for id in first_ids.iter().take(3) {
        scheduler.mark_prefill_complete(id, 128);
    }
    assert!(scheduler.defer_prefill_to_waiting(&first_ids[3]));

    let deferred = scheduler.trace_snapshot();
    assert_eq!(deferred.decode_queue_len, 3);
    assert_eq!(deferred.waiting_queue_len, 1);
    assert_eq!(deferred.capacity_blocked_waiting_len, 1);

    let blocked_batch = scheduler.create_iteration_batch(hint.clone()).unwrap();
    let blocked_ids: HashSet<RequestId> = blocked_batch
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    assert!(
        !blocked_ids.contains(&first_ids[3]),
        "failed prefill must not be retried while only decode progress has happened"
    );
    assert_eq!(blocked_batch.requests.len(), 3);

    let response = InferenceResponse {
        request_id: first_ids[0].clone(),
        text: String::new(),
        tokens: Vec::new(),
        finish_reason: ferrum_types::FinishReason::Length,
        usage: ferrum_types::TokenUsage::new(0, 0),
        latency_ms: 0,
        created_at: chrono::Utc::now(),
        metadata: Default::default(),
        api_response: None,
        execution_evidence: None,
    };
    scheduler
        .complete(first_ids[0].clone(), &response)
        .await
        .unwrap();
    // The execution owner reports physical release separately from completion.
    scheduler.record_external_capacity_release();

    let after_release = scheduler.create_iteration_batch(hint).unwrap();
    let after_release_ids: HashSet<RequestId> = after_release
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    assert!(
        after_release_ids.contains(&first_ids[3]),
        "real capacity release should make the blocked prefill eligible again"
    );
}

#[test]
fn decode_progress_does_not_relax_capacity_backpressure() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        max_running_requests: 4,
        prompt_token_estimate: true,
        prefill_first_until_active: Some(4),
        ..SchedulerConfig::default()
    });

    for _ in 0..4 {
        enqueue_waiting(
            &scheduler,
            create_test_request_with_prompt_tokens(Priority::Normal, 128),
        );
    }

    let hint = BatchHint {
        max_batch_size: 4,
        max_tokens: 512,
        target_latency_ms: None,
        available_memory: None,
        resource_constraints: Default::default(),
    };
    let first_batch = scheduler.create_iteration_batch(hint.clone()).unwrap();
    assert_eq!(first_batch.requests.len(), 4);
    let first_ids: Vec<RequestId> = first_batch
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    for id in first_ids.iter().take(3) {
        scheduler.mark_prefill_complete(id, 128);
    }
    assert!(scheduler.defer_prefill_to_waiting(&first_ids[3]));
    assert_eq!(
        scheduler.trace_snapshot().capacity_backpressure_admit_limit,
        Some(1)
    );

    for id in first_ids.iter().take(3) {
        scheduler.update_decode_progress(id, 1);
    }
    assert_eq!(
        scheduler.trace_snapshot().capacity_backpressure_admit_limit,
        Some(1),
        "decode progress consumes KV capacity and must not reopen waiting admission"
    );

    let second_batch = scheduler.create_iteration_batch(hint).unwrap();
    let scheduled_decodes = second_batch
        .requests
        .iter()
        .filter(|request| {
            first_ids[..3].contains(&request.request.id) && request.tokens_to_process == Some(1)
        })
        .count();
    assert_eq!(
        scheduled_decodes, 3,
        "capacity backpressure should keep fill-first from skipping decode after decode progress"
    );
    assert_eq!(
        second_batch.requests.len(),
        3,
        "decode progress alone must not make a capacity-limited prefill refill the remaining batch slot"
    );
}

#[test]
fn capacity_backpressure_keeps_decode_survivors_wide_after_decode_defer() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        max_running_requests: 8,
        prompt_token_estimate: true,
        ..SchedulerConfig::default()
    });
    let hint = BatchHint {
        max_batch_size: 8,
        max_tokens: 1024,
        target_latency_ms: None,
        available_memory: None,
        resource_constraints: Default::default(),
    };

    for _ in 0..8 {
        enqueue_waiting(
            &scheduler,
            create_test_request_with_prompt_tokens(Priority::Normal, 128),
        );
    }

    let first_batch = scheduler.create_iteration_batch(hint.clone()).unwrap();
    let first_ids: Vec<_> = first_batch
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    for request_id in &first_ids {
        scheduler.mark_prefill_complete(request_id, 128);
    }

    assert!(scheduler.defer_decode_to_waiting_for_capacity(&first_ids[0], 8));
    assert_eq!(
        scheduler.trace_snapshot().capacity_backpressure_admit_limit,
        Some(4)
    );

    let capped = scheduler.create_iteration_batch(hint).unwrap();
    let scheduled_decodes = capped
        .requests
        .iter()
        .filter(|request| request.tokens_to_process == Some(1))
        .count();

    assert_eq!(
        scheduled_decodes, 7,
        "decode scheduling should keep decode-ready survivors wide after a decode KV failure"
    );
}

#[test]
fn decode_capacity_backpressure_uses_structured_free_blocks_when_nearly_fit() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        max_running_requests: 16,
        prompt_token_estimate: true,
        ..SchedulerConfig::default()
    });
    let hint = BatchHint {
        max_batch_size: 16,
        max_tokens: 2048,
        target_latency_ms: None,
        available_memory: None,
        resource_constraints: Default::default(),
    };

    for _ in 0..16 {
        enqueue_waiting(
            &scheduler,
            create_test_request_with_prompt_tokens(Priority::Normal, 128),
        );
    }

    let first_batch = scheduler.create_iteration_batch(hint.clone()).unwrap();
    let first_ids: Vec<_> = first_batch
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    for request_id in &first_ids {
        scheduler.mark_prefill_complete(request_id, 128);
    }

    scheduler.record_decode_capacity_pressure(16, Some(12));
    let capped = scheduler.create_iteration_batch(hint).unwrap();
    let scheduled_decodes = capped
        .requests
        .iter()
        .filter(|request| request.tokens_to_process == Some(1))
        .count();

    assert_eq!(
        scheduled_decodes, 11,
        "near-fit KV pressure should cap to usable free blocks instead of blindly halving"
    );
}
