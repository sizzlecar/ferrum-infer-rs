use super::*;

#[tokio::test]
async fn capacity_deferred_mixed_recompute_waits_after_capacity_feedback_until_release() {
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

    assert!(scheduler.defer_decode_to_waiting_for_capacity(&first_ids[0], 4));
    assert!(scheduler.defer_decode_to_waiting_for_capacity(&first_ids[1], 4));

    let first_mixed = scheduler.create_iteration_batch(hint.clone()).unwrap();
    let first_mixed_ids: HashSet<RequestId> = first_mixed
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    assert!(first_mixed_ids.contains(&first_ids[0]));

    scheduler.defer_capacity_deferred_mixed_recompute_until_release();
    assert!(scheduler.defer_prefill_to_waiting(&first_ids[0]));

    let blocked_batch = scheduler.create_iteration_batch(hint.clone()).unwrap();
    let blocked_ids: HashSet<RequestId> = blocked_batch
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    assert!(
        !blocked_ids.contains(&first_ids[0]) && !blocked_ids.contains(&first_ids[1]),
        "mixed recompute should wait after capacity feedback until a real release"
    );
    assert_eq!(
        blocked_batch.requests.len(),
        6,
        "decode-ready survivors should continue while blocked recomputes wait for capacity release"
    );

    let response = InferenceResponse {
        request_id: first_ids[2].clone(),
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
        .complete(first_ids[2].clone(), &response)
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
        after_release_ids.contains(&first_ids[0]) || after_release_ids.contains(&first_ids[1]),
        "capacity release should reopen bounded mixed recompute scanning"
    );
}

#[tokio::test]
async fn capacity_deferred_mixed_recompute_resumes_after_decode_capacity_release() {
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

    assert!(scheduler.defer_decode_to_waiting_for_capacity(&first_ids[0], 4));
    assert!(scheduler.defer_decode_to_waiting_for_capacity(&first_ids[1], 4));

    let first_mixed = scheduler.create_iteration_batch(hint.clone()).unwrap();
    let first_mixed_ids: HashSet<RequestId> = first_mixed
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    assert!(first_mixed_ids.contains(&first_ids[0]) || first_mixed_ids.contains(&first_ids[1]));

    scheduler.defer_capacity_deferred_mixed_recompute_until_release();
    assert!(scheduler.defer_prefill_to_waiting(&first_ids[0]));

    let blocked_batch = scheduler.create_iteration_batch(hint.clone()).unwrap();
    let blocked_ids: HashSet<RequestId> = blocked_batch
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    assert!(
        !blocked_ids.contains(&first_ids[0]) && !blocked_ids.contains(&first_ids[1]),
        "mixed recompute should stay blocked until fresh capacity evidence"
    );

    assert!(scheduler.defer_decode_to_waiting_for_capacity(&first_ids[2], 4));
    scheduler.record_capacity_deferred_mixed_recompute_release_evidence();
    let after_decode_defer = scheduler.trace_snapshot();
    assert_eq!(after_decode_defer.capacity_blocked_waiting_len, 2);

    let after_physical_release = scheduler.create_iteration_batch(hint).unwrap();
    let recompute_ids: Vec<_> = after_physical_release
        .requests
        .iter()
        .filter(|request| {
            first_ids[..3].contains(&request.request.id) && request.tokens_to_process != Some(1)
        })
        .map(|request| request.request.id.clone())
        .collect();
    assert_eq!(
        recompute_ids.len(),
        2,
        "physical KV release should reopen older recomputes that fit active capacity"
    );
    assert!(recompute_ids.contains(&first_ids[0]));
    assert!(recompute_ids.contains(&first_ids[1]));
    assert!(
        !recompute_ids.contains(&first_ids[2]),
        "the just-deferred decode should wait behind older blocked recomputes when active capacity is limited"
    );
}

#[tokio::test]
async fn capacity_deferred_mixed_recompute_waits_until_kv_snapshot_has_required_free_blocks() {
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

    assert!(scheduler.defer_decode_to_waiting_for_capacity(&first_ids[0], 4));
    assert!(scheduler.defer_decode_to_waiting_for_capacity(&first_ids[1], 4));

    let first_mixed = scheduler.create_iteration_batch(hint.clone()).unwrap();
    let first_mixed_ids: HashSet<RequestId> = first_mixed
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    assert!(first_mixed_ids.contains(&first_ids[0]) || first_mixed_ids.contains(&first_ids[1]));

    scheduler.defer_capacity_deferred_mixed_recompute_until_kv_capacity(Some(4), Some(0), Some(1));
    let blocked_snapshot = scheduler.trace_snapshot();
    assert_eq!(
        blocked_snapshot.capacity_mixed_recompute_required_blocks_per_slot,
        Some(4)
    );
    assert_eq!(
        blocked_snapshot.capacity_mixed_recompute_observed_free_blocks,
        Some(0)
    );
    assert_eq!(
        blocked_snapshot.capacity_mixed_recompute_blocked_until_epoch,
        blocked_snapshot.capacity_mixed_recompute_epoch + 1
    );
    assert!(scheduler.defer_prefill_to_waiting(&first_ids[0]));

    assert!(scheduler.defer_decode_to_waiting_for_capacity(&first_ids[2], 4));
    scheduler.record_capacity_deferred_mixed_recompute_kv_capacity_snapshot(3);

    let still_blocked = scheduler.create_iteration_batch(hint.clone()).unwrap();
    let still_blocked_ids: HashSet<RequestId> = still_blocked
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    assert!(
        !still_blocked_ids.contains(&first_ids[0]) && !still_blocked_ids.contains(&first_ids[1]),
        "insufficient paged-KV free blocks must not reopen failed mixed recompute"
    );

    scheduler.record_capacity_deferred_mixed_recompute_kv_capacity_snapshot(4);
    let exact_without_headroom = scheduler.create_iteration_batch(hint.clone()).unwrap();
    let exact_without_headroom_ids: HashSet<RequestId> = exact_without_headroom
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    assert!(
        !exact_without_headroom_ids.contains(&first_ids[0])
            && !exact_without_headroom_ids.contains(&first_ids[1]),
        "a KV snapshot must leave allocator headroom before reopening mixed recompute"
    );

    scheduler.record_capacity_deferred_mixed_recompute_kv_capacity_snapshot(5);
    let reopened_snapshot = scheduler.trace_snapshot();
    assert_eq!(
        reopened_snapshot.capacity_mixed_recompute_observed_free_blocks,
        Some(5)
    );
    assert!(
        reopened_snapshot.capacity_mixed_recompute_epoch
            >= reopened_snapshot.capacity_mixed_recompute_blocked_until_epoch
    );
    let after_enough_free = scheduler.create_iteration_batch(hint).unwrap();
    let after_enough_ids: HashSet<RequestId> = after_enough_free
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    assert!(
        after_enough_ids.contains(&first_ids[0]) || after_enough_ids.contains(&first_ids[1]),
        "mixed recompute should reopen once the model-owned KV snapshot reaches the failed admission need"
    );
}

#[tokio::test]
async fn capacity_deferred_mixed_recompute_reopens_from_capacity_feedback_when_fit() {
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

    assert!(scheduler.defer_decode_to_waiting_for_capacity(&first_ids[0], 4));

    let first_mixed = scheduler.create_iteration_batch(hint.clone()).unwrap();
    let first_mixed_ids: HashSet<RequestId> = first_mixed
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    assert!(first_mixed_ids.contains(&first_ids[0]));

    scheduler.defer_capacity_deferred_mixed_recompute_until_kv_capacity(Some(4), Some(0), Some(1));
    assert!(scheduler.defer_prefill_to_waiting(&first_ids[0]));

    scheduler.defer_capacity_deferred_mixed_recompute_until_kv_capacity(Some(4), Some(5), Some(1));

    let reopened = scheduler.create_iteration_batch(hint).unwrap();
    let reopened_ids: HashSet<RequestId> = reopened
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    assert!(
        reopened_ids.contains(&first_ids[0]),
        "structured capacity feedback with enough free blocks should reopen a narrower recompute without waiting for a separate snapshot call"
    );
}

#[tokio::test]
async fn capacity_deferred_mixed_recompute_paces_width_by_kv_snapshot() {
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

    for request_id in first_ids.iter().take(4) {
        assert!(scheduler.defer_decode_to_waiting_for_capacity(request_id, 8));
    }

    scheduler.defer_capacity_deferred_mixed_recompute_until_kv_capacity(Some(16), Some(0), Some(4));
    scheduler.record_capacity_deferred_mixed_recompute_kv_capacity_snapshot(9);

    let paced_mixed = scheduler.create_iteration_batch(hint).unwrap();
    let scheduled_recomputes = paced_mixed
        .requests
        .iter()
        .filter(|request| {
            first_ids[..4].contains(&request.request.id) && request.tokens_to_process != Some(1)
        })
        .count();
    let scheduled_decodes = paced_mixed
        .requests
        .iter()
        .filter(|request| {
            first_ids[4..].contains(&request.request.id) && request.tokens_to_process == Some(1)
        })
        .count();

    assert_eq!(scheduled_decodes, 4);
    assert_eq!(
        scheduled_recomputes, 2,
        "free KV blocks should pace the number of reopened capacity-blocked recomputes"
    );
    assert_eq!(scheduler.trace_snapshot().capacity_blocked_waiting_len, 2);
}

#[tokio::test]
async fn release_ready_capacity_deferred_recompute_still_uses_kv_budget_under_decode_pressure() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        max_running_requests: 8,
        prompt_token_estimate: true,
        ..SchedulerConfig::default()
    });
    let init_hint = BatchHint {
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

    let first_batch = scheduler.create_iteration_batch(init_hint.clone()).unwrap();
    let first_ids: Vec<_> = first_batch
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    for request_id in &first_ids {
        scheduler.mark_prefill_complete(request_id, 128);
    }

    for request_id in first_ids.iter().take(4) {
        assert!(scheduler.defer_decode_to_waiting_for_capacity(request_id, 8));
    }

    scheduler.record_external_capacity_release();

    scheduler.defer_capacity_deferred_mixed_recompute_until_kv_capacity(Some(16), Some(0), Some(4));
    scheduler.record_capacity_deferred_mixed_recompute_kv_capacity_snapshot(9);

    let paced_mixed = scheduler.create_iteration_batch(init_hint).unwrap();
    let scheduled_recomputes = paced_mixed
        .requests
        .iter()
        .filter(|request| {
            first_ids[..4].contains(&request.request.id) && request.tokens_to_process != Some(1)
        })
        .count();
    let scheduled_decodes = paced_mixed
        .requests
        .iter()
        .filter(|request| {
            first_ids[4..].contains(&request.request.id) && request.tokens_to_process == Some(1)
        })
        .count();

    assert_eq!(scheduled_decodes, 4);
    assert_eq!(
        scheduled_recomputes, 2,
        "release-ready recomputes under decode pressure must still obey the KV snapshot budget"
    );
    assert_eq!(scheduler.trace_snapshot().capacity_blocked_waiting_len, 0);
    assert_eq!(
        scheduler.trace_snapshot().waiting_queue_len,
        2,
        "the remaining capacity-deferred recomputes should stay waiting for a later KV window"
    );
}

#[tokio::test]
async fn capacity_deferred_decode_waits_for_release_without_bounded_mixed_budget() {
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

    for _ in 0..2 {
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

    assert!(scheduler.defer_decode_to_waiting_for_capacity(&first_ids[0], 4));
    let deferred = scheduler.trace_snapshot();
    assert_eq!(deferred.waiting_queue_len, 1);
    assert_eq!(deferred.decode_queue_len, 1);
    assert_eq!(deferred.active_len, 1);
    assert_eq!(deferred.capacity_blocked_waiting_len, 1);

    let response = InferenceResponse {
        request_id: first_ids[1].clone(),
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
        .complete(first_ids[1].clone(), &response)
        .await
        .unwrap();
    // The execution owner reports physical release separately from completion.
    scheduler.record_external_capacity_release();

    let after_release = scheduler.create_iteration_batch(hint).unwrap();
    let scheduled_ids: HashSet<RequestId> = after_release
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    assert!(
        scheduled_ids.contains(&first_ids[0]),
        "a real capacity release should make the deferred recompute eligible again"
    );
    assert_eq!(scheduler.trace_snapshot().capacity_blocked_waiting_len, 0);
}
