use super::*;

#[test]
fn prefill_first_until_active_skips_early_decodes() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        prefill_first_until_active: Some(4),
        ..SchedulerConfig::default()
    });

    for _ in 0..3 {
        enqueue_waiting(&scheduler, create_test_request(Priority::Normal));
    }

    let hint = BatchHint {
        max_batch_size: 8,
        max_tokens: 1024,
        target_latency_ms: None,
        available_memory: None,
        resource_constraints: Default::default(),
    };
    let first_batch = scheduler.create_iteration_batch(hint.clone()).unwrap();
    assert_eq!(first_batch.requests.len(), 2);
    let first_ids: Vec<RequestId> = first_batch
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    for id in &first_ids {
        scheduler.mark_prefill_complete(id, 512);
    }
    assert_eq!(scheduler.decoding_count(), 2);

    let second_batch = scheduler.create_iteration_batch(hint).unwrap();
    assert_eq!(second_batch.requests.len(), 1);
    assert!(
        second_batch
            .requests
            .iter()
            .all(|request| !first_ids.contains(&request.request.id)),
        "fill-first should schedule more prefills before decoding early requests"
    );
}

#[test]
fn prefill_first_until_active_resumes_decodes_at_active_target() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        prefill_first_until_active: Some(4),
        ..SchedulerConfig::default()
    });

    for _ in 0..4 {
        enqueue_waiting(&scheduler, create_test_request(Priority::Normal));
    }

    let hint = BatchHint {
        max_batch_size: 8,
        max_tokens: 1024,
        target_latency_ms: None,
        available_memory: None,
        resource_constraints: Default::default(),
    };
    let first_batch = scheduler.create_iteration_batch(hint.clone()).unwrap();
    assert_eq!(first_batch.requests.len(), 2);
    let first_ids: Vec<RequestId> = first_batch
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    for id in &first_ids {
        scheduler.mark_prefill_complete(id, 512);
    }

    assert_eq!(scheduler.decoding_count(), 2);
    assert_eq!(scheduler.prefilling_count(), 2);
    assert_eq!(scheduler.active_count(), 4);

    let second_batch = scheduler.create_iteration_batch(hint).unwrap();
    let scheduled_decodes = second_batch
        .requests
        .iter()
        .filter(|request| {
            first_ids.contains(&request.request.id) && request.tokens_to_process == Some(1)
        })
        .count();
    assert_eq!(
        scheduled_decodes, 2,
        "fill-first must not starve decode once the active target is reached"
    );
}

#[test]
fn late_prefill_does_not_rearm_fill_first_during_steady_decode() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        prompt_token_estimate: true,
        prefill_first_until_active: Some(4),
        ..SchedulerConfig::default()
    });
    let hint = BatchHint {
        max_batch_size: 4,
        max_tokens: 512,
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

    let initial_prefill = scheduler.create_iteration_batch(hint.clone()).unwrap();
    let incumbent_ids: Vec<RequestId> = initial_prefill
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    assert_eq!(incumbent_ids.len(), 2);
    for request_id in &incumbent_ids {
        scheduler.mark_prefill_complete(request_id, 128);
    }

    let first_decode = scheduler.create_iteration_batch(hint.clone()).unwrap();
    assert_eq!(
        first_decode
            .requests
            .iter()
            .filter(|request| request.tokens_to_process == Some(1))
            .count(),
        2
    );

    enqueue_waiting(
        &scheduler,
        create_test_request_with_prompt_tokens(Priority::Normal, 512),
    );
    assert_eq!(
        scheduler.fill_first_dynamic_admission_limit(&hint, 4),
        0,
        "PlanRuntime admission must observe the same disarmed steady-state policy"
    );
    let with_late_prefill = scheduler.create_iteration_batch(hint).unwrap();
    let scheduled_incumbent_decodes = with_late_prefill
        .requests
        .iter()
        .filter(|request| {
            incumbent_ids.contains(&request.request.id) && request.tokens_to_process == Some(1)
        })
        .count();

    assert_eq!(
        scheduled_incumbent_decodes, 2,
        "a late prefill must not restart fill-first and starve active decodes"
    );
}

#[tokio::test]
async fn fill_first_rearms_after_last_active_request_is_cancelled() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        prompt_token_estimate: true,
        prefill_first_until_active: Some(4),
        ..SchedulerConfig::default()
    });
    let hint = BatchHint {
        max_batch_size: 4,
        max_tokens: 256,
        target_latency_ms: None,
        available_memory: None,
        resource_constraints: Default::default(),
    };

    let cold_request = create_test_request_with_prompt_tokens(Priority::Normal, 128);
    let cold_id = cold_request.id.clone();
    scheduler.submit(cold_request).await.unwrap();
    let cold_prefill = scheduler.create_iteration_batch(hint.clone()).unwrap();
    assert_eq!(cold_prefill.requests.len(), 1);
    scheduler.mark_prefill_complete(&cold_id, 128);
    let cold_decode = scheduler.create_iteration_batch(hint.clone()).unwrap();
    assert_eq!(cold_decode.requests[0].tokens_to_process, Some(1));
    assert!(scheduler.cancel(cold_id).await.unwrap());
    assert_eq!(scheduler.active_count(), 0);
    assert_eq!(scheduler.waiting_count(), 0);

    let mut next_ids = Vec::new();
    for _ in 0..3 {
        let request = create_test_request_with_prompt_tokens(Priority::Normal, 128);
        next_ids.push(request.id.clone());
        scheduler.submit(request).await.unwrap();
    }
    let next_prefill = scheduler.create_iteration_batch(hint.clone()).unwrap();
    assert_eq!(next_prefill.requests.len(), 2);
    let first_next_ids: Vec<RequestId> = next_prefill
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    for request_id in &first_next_ids {
        scheduler.mark_prefill_complete(request_id, 128);
    }

    let fill_batch = scheduler.create_iteration_batch(hint).unwrap();
    assert_eq!(fill_batch.requests.len(), 1);
    assert!(next_ids.contains(&fill_batch.requests[0].request.id));
    assert_eq!(fill_batch.requests[0].tokens_to_process, Some(128));
    assert!(
        fill_batch
            .requests
            .iter()
            .all(|request| !first_next_ids.contains(&request.request.id)),
        "a new cohort after full idle should receive fill-first behavior again"
    );
}

#[test]
fn capacity_backpressure_disables_prefill_first_decode_skip() {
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

    let after_defer = scheduler.trace_snapshot();
    assert_eq!(after_defer.decode_queue_len, 3);
    assert_eq!(after_defer.waiting_queue_len, 1);
    assert_eq!(after_defer.active_len, 3);
    assert_eq!(after_defer.capacity_backpressure_admit_limit, Some(1));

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
        "capacity backpressure must let decode-ready requests run instead of repeatedly admitting a capacity-blocked prefill"
    );
    assert_eq!(
        second_batch.requests.len(),
        3,
        "a capacity-blocked prefill must wait for capacity evidence instead of refilling an empty batch slot"
    );
    assert_eq!(scheduler.trace_snapshot().capacity_blocked_waiting_len, 1);
}
