use super::*;

async fn collect_constrained_decode_membership() -> Vec<Vec<RequestId>> {
    const REQUEST_COUNT: usize = 8;
    const BATCH_LIMIT: usize = 3;
    const ROUND_COUNT: usize = 4;

    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        max_running_requests: REQUEST_COUNT,
        ..SchedulerConfig::default()
    });
    let request_ids = (0..REQUEST_COUNT)
        .map(|ordinal| RequestId(uuid::Uuid::from_u128(0x100 + ordinal as u128)))
        .collect::<Vec<_>>();
    for request_id in &request_ids {
        let mut request = create_test_request(Priority::Normal);
        request.id = request_id.clone();
        scheduler.submit(request).await.unwrap();
    }

    let initial = scheduler
        .create_iteration_batch(BatchHint::simple(REQUEST_COUNT))
        .expect("all constrained-decode fixtures must enter prefill");
    assert_eq!(
        initial
            .requests
            .iter()
            .map(|request| request.request.id.clone())
            .collect::<Vec<_>>(),
        request_ids,
        "initial admission must preserve the scheduler-owned queue order"
    );
    for request_id in &request_ids {
        scheduler.mark_prefill_complete(request_id, 1);
    }

    let mut progress = HashMap::<RequestId, usize>::new();
    let mut memberships = Vec::new();
    for _ in 0..ROUND_COUNT {
        let batch = scheduler
            .create_iteration_batch(BatchHint::simple(BATCH_LIMIT))
            .expect("eligible decode work must fill every constrained batch");
        let membership = batch
            .requests
            .iter()
            .map(|request| request.request.id.clone())
            .collect::<Vec<_>>();
        assert_eq!(membership.len(), BATCH_LIMIT);
        assert_eq!(membership.iter().collect::<HashSet<_>>().len(), BATCH_LIMIT);
        for request_id in &membership {
            let generated = progress.entry(request_id.clone()).or_default();
            *generated += 1;
            scheduler.update_decode_progress(request_id, *generated);
        }
        memberships.push(membership);
    }
    assert!(
        request_ids
            .iter()
            .all(|request_id| progress.contains_key(request_id)),
        "round-robin decode selection must schedule every eligible frontier"
    );
    memberships
}

#[tokio::test]
async fn constrained_decode_membership_is_stable_and_fair() {
    let expected = collect_constrained_decode_membership().await;
    let mut selection_counts = HashMap::<RequestId, usize>::new();
    for request_id in expected.iter().flatten() {
        *selection_counts.entry(request_id.clone()).or_default() += 1;
    }
    let min_count = selection_counts.values().copied().min().unwrap();
    let max_count = selection_counts.values().copied().max().unwrap();
    assert!(
        max_count - min_count <= 1,
        "constrained round-robin selection must remain balanced"
    );
    assert_eq!(collect_constrained_decode_membership().await, expected);
}

#[tokio::test]
async fn decode_cursor_keeps_stable_successor_after_swap_remove() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        max_running_requests: 4,
        ..SchedulerConfig::default()
    });
    let request_ids = activate_decode_requests(&scheduler, 4);
    let first = scheduler
        .create_iteration_batch(BatchHint::simple(3))
        .expect("first constrained decode batch must be scheduled");
    assert_eq!(
        first
            .requests
            .iter()
            .map(|request| request.request.id.clone())
            .collect::<Vec<_>>(),
        request_ids[..3]
    );
    assert_eq!(
        scheduler.trace_snapshot().decode_selection_cursor,
        Some(request_ids[3].clone())
    );

    assert!(scheduler.cancel(request_ids[1].clone()).await.unwrap());
    assert_eq!(
        scheduler.trace_snapshot().decode_selection_cursor,
        Some(request_ids[3].clone()),
        "removing an earlier slot must not move the stable round-robin frontier"
    );
    let next = scheduler
        .create_iteration_batch(BatchHint::simple(1))
        .expect("cursor successor must remain runnable");
    assert_eq!(next.requests[0].request.id, request_ids[3]);
}

#[tokio::test]
async fn empty_decode_queue_resets_cursor_before_new_cohort() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        max_running_requests: 4,
        ..SchedulerConfig::default()
    });
    let old_ids = activate_decode_requests(&scheduler, 4);
    let first = scheduler
        .create_iteration_batch(BatchHint::simple(1))
        .expect("old cohort must establish a nonzero cursor");
    assert_eq!(first.requests[0].request.id, old_ids[0]);
    assert_eq!(
        scheduler.trace_snapshot().decode_selection_cursor,
        Some(old_ids[1].clone())
    );
    for request_id in old_ids {
        assert!(scheduler.cancel(request_id).await.unwrap());
    }
    assert_eq!(scheduler.trace_snapshot().decode_selection_cursor, None);

    let new_ids = activate_decode_requests(&scheduler, 3);
    let new_first = scheduler
        .create_iteration_batch(BatchHint::simple(1))
        .expect("new cohort must start from its first admission");
    assert_eq!(new_first.requests[0].request.id, new_ids[0]);
}

#[test]
fn readiness_blocked_decode_rejoins_within_one_round_robin_rotation() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        max_running_requests: 4,
        ..SchedulerConfig::default()
    });
    let request_ids = activate_decode_requests(&scheduler, 4);
    let first = scheduler
        .create_iteration_batch(BatchHint::simple(1))
        .expect("first decode frontier must run");
    assert_eq!(first.requests[0].request.id, request_ids[0]);
    scheduler.update_decode_progress(&request_ids[0], 1);

    let blocked = scheduler
        .defer_for_execution_readiness(std::slice::from_ref(&request_ids[1]))
        .unwrap();
    for expected_id in [&request_ids[2], &request_ids[3], &request_ids[0]] {
        let batch = scheduler
            .create_iteration_batch(BatchHint::simple(1))
            .expect("an eligible peer must keep decode progressing");
        assert_eq!(&batch.requests[0].request.id, expected_id);
        scheduler.update_decode_progress(expected_id, 2);
    }

    assert!(blocked.wake().mark_ready());
    let resumed = scheduler
        .create_iteration_batch(BatchHint::simple(1))
        .expect("ready frontier must rejoin at its preserved cursor");
    assert_eq!(resumed.requests[0].request.id, request_ids[1]);
}
