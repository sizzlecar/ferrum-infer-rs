use super::*;

#[test]
fn capacity_deferred_decode_recomputes_as_bounded_mixed_prefill_under_decode_pressure() {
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
    assert_eq!(deferred.decode_queue_len, 3);
    assert_eq!(deferred.active_len, 3);
    assert_eq!(deferred.capacity_blocked_waiting_len, 1);
    assert_eq!(deferred.capacity_backpressure_admit_limit, Some(2));

    let decode_only = scheduler.create_iteration_batch(hint.clone()).unwrap();
    let scheduled_ids: HashSet<RequestId> = decode_only
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    let scheduled_decodes = decode_only
        .requests
        .iter()
        .filter(|request| request.tokens_to_process == Some(1))
        .count();
    assert_eq!(
        scheduled_decodes, 3,
        "decode KV pressure should not globally cap decode-ready survivors while recompute runs"
    );
    assert!(
        !scheduler
            .trace_snapshot()
            .decode_execution_pressure_enforced
    );
    assert_eq!(decode_only.requests.len(), 4);
    assert!(
        scheduled_ids.contains(&first_ids[0]),
        "capacity-deferred recompute should use bounded mixed prefill budget under decode pressure"
    );
    let prefill_tokens = decode_only
        .requests
        .iter()
        .find(|request| request.request.id == first_ids[0])
        .and_then(|request| request.tokens_to_process);
    assert_eq!(
        prefill_tokens,
        Some(64),
        "the recompute prefill should still be capped by the mixed-prefill token budget"
    );
    assert_eq!(scheduler.trace_snapshot().capacity_blocked_waiting_len, 0);
}

#[test]
fn execution_capacity_pressure_caps_decode_survivors_while_recompute_runs() {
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
    let first_ids: Vec<_> = first_batch
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    for request_id in &first_ids {
        scheduler.mark_prefill_complete(request_id, 128);
    }

    assert!(scheduler.defer_decode_to_waiting_for_capacity(&first_ids[0], 4));
    scheduler.record_decode_execution_capacity_pressure(3);

    let bounded = scheduler.create_iteration_batch(hint).unwrap();
    let scheduled_decodes = bounded
        .requests
        .iter()
        .filter(|request| request.tokens_to_process == Some(1))
        .count();
    assert_eq!(
        scheduled_decodes, 2,
        "plan-runtime execution pressure must remain effective while a recompute backlog exists"
    );
    assert!(
        scheduler
            .trace_snapshot()
            .decode_execution_pressure_enforced
    );
    assert!(
        bounded.requests.iter().any(|request| {
            request.request.id == first_ids[0] && request.tokens_to_process == Some(64)
        }),
        "execution pressure must not block the bounded mixed recompute"
    );

    let before_release = scheduler.trace_snapshot();
    assert_eq!(
        before_release.decode_capacity_backpressure_admit_limit,
        Some(2)
    );
    assert!(before_release.decode_execution_pressure_enforced);

    assert!(!scheduler.record_decode_execution_capacity_success(2));
    assert_eq!(
        scheduler
            .trace_snapshot()
            .decode_capacity_backpressure_admit_limit,
        Some(2)
    );

    scheduler.record_external_capacity_release();
    let still_bounded = scheduler.trace_snapshot();
    assert_eq!(
        still_bounded.decode_capacity_backpressure_admit_limit,
        Some(2)
    );
    assert!(still_bounded.decode_execution_pressure_enforced);

    assert!(!scheduler.record_decode_execution_capacity_success(1));
    assert_eq!(
        scheduler
            .trace_snapshot()
            .decode_capacity_backpressure_admit_limit,
        Some(2)
    );
    assert!(scheduler.record_decode_execution_capacity_success(2));
    assert_eq!(
        scheduler
            .trace_snapshot()
            .decode_capacity_backpressure_admit_limit,
        Some(3)
    );
    assert!(!scheduler.record_decode_execution_capacity_success(3));
    assert_eq!(
        scheduler
            .trace_snapshot()
            .decode_capacity_backpressure_admit_limit,
        Some(3)
    );
    scheduler.record_external_capacity_release();
    assert!(scheduler.record_decode_execution_capacity_success(3));
    let recovered = scheduler.trace_snapshot();
    assert_eq!(recovered.decode_capacity_backpressure_admit_limit, None);
    assert!(!recovered.decode_execution_pressure_enforced);
}

#[test]
fn execution_capacity_pressure_survives_prefill_progress_and_no_backlog_selection() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        max_running_requests: 16,
        prompt_token_estimate: true,
        ..SchedulerConfig::default()
    });
    let hint = BatchHint {
        max_batch_size: 16,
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
    let prefill = scheduler.create_iteration_batch(hint.clone()).unwrap();
    let request_ids = prefill
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect::<Vec<_>>();
    assert_eq!(request_ids.len(), 8);

    scheduler.record_decode_execution_capacity_pressure(11);
    for request_id in &request_ids {
        scheduler.mark_prefill_complete(request_id, 128);
    }
    let after_prefill = scheduler.trace_snapshot();
    assert_eq!(
        after_prefill.decode_capacity_backpressure_admit_limit,
        Some(6)
    );
    assert!(after_prefill.decode_execution_pressure_enforced);

    let decode = scheduler.create_iteration_batch(hint).unwrap();
    assert_eq!(decode.requests.len(), 6);
    let after_no_backlog_selection = scheduler.trace_snapshot();
    assert_eq!(
        after_no_backlog_selection.decode_capacity_backpressure_admit_limit,
        Some(6)
    );
    assert!(after_no_backlog_selection.decode_execution_pressure_enforced);
}

#[test]
fn capacity_deferred_decode_recompute_spends_available_mixed_slots() {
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
    let deferred = scheduler.trace_snapshot();
    assert_eq!(deferred.waiting_queue_len, 4);
    assert_eq!(deferred.decode_queue_len, 4);
    assert_eq!(deferred.active_len, 4);
    assert_eq!(deferred.capacity_blocked_waiting_len, 4);

    let mixed_batch = scheduler.create_iteration_batch(hint).unwrap();
    let scheduled_deferred = mixed_batch
        .requests
        .iter()
        .filter(|request| first_ids[..4].contains(&request.request.id))
        .count();
    let scheduled_decodes = mixed_batch
        .requests
        .iter()
        .filter(|request| {
            first_ids[4..].contains(&request.request.id) && request.tokens_to_process == Some(1)
        })
        .count();
    let prefill_tokens: Vec<_> = mixed_batch
        .requests
        .iter()
        .filter(|request| first_ids[..4].contains(&request.request.id))
        .map(|request| request.tokens_to_process)
        .collect();

    assert_eq!(scheduled_decodes, 4);
    assert_eq!(
        scheduled_deferred, 4,
        "bounded mixed recompute should spend available mixed-prefill slots"
    );
    assert_eq!(prefill_tokens, vec![Some(64), Some(64), Some(64), Some(64)]);
    assert_eq!(scheduler.trace_snapshot().capacity_blocked_waiting_len, 0);
}

#[test]
fn capacity_deferred_recompute_waits_after_no_progress_attempt() {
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
    let first_scheduled_ids: HashSet<RequestId> = first_mixed
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    assert!(
        first_scheduled_ids.contains(&first_ids[0]),
        "the first mixed iteration may spend its bounded recompute slot"
    );
    assert_eq!(scheduler.trace_snapshot().capacity_blocked_waiting_len, 0);
    assert_eq!(scheduler.trace_snapshot().prefill_queue_len, 1);

    let no_progress_retry = scheduler.create_iteration_batch(hint.clone()).unwrap();
    let retry_ids: HashSet<RequestId> = no_progress_retry
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    assert!(
        !retry_ids.contains(&first_ids[0]),
        "a release-blocked recompute must not be retried in the same release epoch without progress"
    );
    assert_eq!(
        no_progress_retry.requests.len(),
        3,
        "decode-ready survivors should continue at full width while the failed recompute waits"
    );
    assert_eq!(scheduler.trace_snapshot().prefill_queue_len, 1);

    assert!(!scheduler.mark_prefill_chunk_processed(&first_ids[0], 128, 64));
    let after_progress = scheduler.create_iteration_batch(hint).unwrap();
    let progressed_tokens = after_progress
        .requests
        .iter()
        .find(|request| request.request.id == first_ids[0])
        .and_then(|request| request.tokens_to_process);
    assert_eq!(
        progressed_tokens,
        Some(64),
        "recorded prefill progress should make the next recompute chunk eligible again"
    );
}

#[test]
fn capacity_deferred_recompute_skips_marked_requests_without_blocking_later_candidates() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        max_running_requests: 10,
        prompt_token_estimate: true,
        ..SchedulerConfig::default()
    });
    let init_hint = BatchHint {
        max_batch_size: 10,
        max_tokens: 2048,
        target_latency_ms: None,
        available_memory: None,
        resource_constraints: Default::default(),
    };
    let mixed_hint = BatchHint {
        max_batch_size: 8,
        max_tokens: 1024,
        target_latency_ms: None,
        available_memory: None,
        resource_constraints: Default::default(),
    };

    for _ in 0..10 {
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
        assert!(scheduler.defer_decode_to_waiting_for_capacity(request_id, 10));
    }

    let first_mixed = scheduler
        .create_iteration_batch(mixed_hint.clone())
        .unwrap();
    let first_mixed_ids: HashSet<RequestId> = first_mixed
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    assert!(first_mixed_ids.contains(&first_ids[0]));
    assert!(first_mixed_ids.contains(&first_ids[1]));
    assert!(!first_mixed_ids.contains(&first_ids[2]));
    assert!(!first_mixed_ids.contains(&first_ids[3]));
    assert!(scheduler.defer_prefill_to_waiting(&first_ids[0]));
    assert!(scheduler.defer_prefill_to_waiting(&first_ids[1]));

    let second_mixed = scheduler.create_iteration_batch(mixed_hint).unwrap();
    let second_mixed_ids: HashSet<RequestId> = second_mixed
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    assert!(
        !second_mixed_ids.contains(&first_ids[0]),
        "the first failed recompute must still be skipped in the same release epoch"
    );
    assert!(
        !second_mixed_ids.contains(&first_ids[1]),
        "already failed blocked recomputes must not consume the later candidate's slot"
    );
    assert!(
        second_mixed_ids.contains(&first_ids[2]),
        "marked queue-head requests should not block a later untried recompute candidate"
    );
    assert_eq!(
        second_mixed.requests.len(),
        7,
        "six decode-ready survivors plus one later recompute should be scheduled after same-epoch failures"
    );
}
