use super::*;

#[tokio::test]
async fn execution_maintenance_retry_yields_one_iteration_without_opening_pressure() {
    let mut config = SchedulerConfig::default();
    config.max_running_requests = 2;
    let scheduler = ContinuousBatchScheduler::new(config);
    let maintained = create_test_request(Priority::Normal);
    let maintained_id = maintained.id.clone();
    let peer = create_test_request(Priority::Normal);
    let peer_id = peer.id.clone();
    scheduler.submit(maintained).await.unwrap();
    scheduler.submit(peer).await.unwrap();

    let initial = scheduler
        .create_iteration_batch(BatchHint::simple(2))
        .unwrap();
    assert_eq!(initial.requests.len(), 2);

    let receipt = scheduler
        .defer_retry_after_execution_maintenance_epoch(std::slice::from_ref(&maintained_id), 7)
        .unwrap();
    assert_eq!(receipt.deferred_count(), 1);
    assert_eq!(receipt.latest_capacity_epoch(), 7);

    let fairness_iteration = scheduler
        .create_iteration_batch(BatchHint::simple(1))
        .unwrap();
    assert_eq!(fairness_iteration.requests.len(), 1);
    assert_eq!(fairness_iteration.requests[0].request.id, peer_id);
    let pressure = scheduler.trace_snapshot();
    assert_eq!(pressure.pressure_active_episodes, 0);
    assert_eq!(pressure.pressure_pending_release_fences, 0);

    let retry_iteration = scheduler
        .create_iteration_batch(BatchHint::simple(1))
        .unwrap();
    assert_eq!(retry_iteration.requests.len(), 1);
    assert_eq!(retry_iteration.requests[0].request.id, maintained_id);

    let replay = scheduler
        .defer_retry_after_execution_maintenance_epoch(std::slice::from_ref(&maintained_id), 7)
        .unwrap_err();
    assert!(replay
        .to_string()
        .contains("stale or concurrently blocked evidence"));
}

#[tokio::test]
async fn execution_maintenance_retry_is_atomic_when_queue_identity_is_inconsistent() {
    let mut config = SchedulerConfig::default();
    config.max_running_requests = 2;
    let scheduler = ContinuousBatchScheduler::new(config);
    let first = create_test_request(Priority::Normal);
    let first_id = first.id.clone();
    let second = create_test_request(Priority::Normal);
    let second_id = second.id.clone();
    scheduler.submit(first).await.unwrap();
    scheduler.submit(second).await.unwrap();
    scheduler
        .create_iteration_batch(BatchHint::simple(2))
        .unwrap();

    let removed = {
        let mut prefill = scheduler.prefill_queue.write();
        let position = prefill
            .iter()
            .position(|request| request.inner.request.id == second_id)
            .unwrap();
        prefill.remove(position).unwrap()
    };
    let error = scheduler
        .defer_retry_after_execution_maintenance_epoch(&[first_id.clone(), second_id], 11)
        .unwrap_err();
    assert!(error
        .to_string()
        .contains("lost an exact active logical frontier"));
    let prefill = scheduler.prefill_queue.read();
    let first = prefill
        .iter()
        .find(|request| request.inner.request.id == first_id)
        .unwrap();
    assert!(first.execution_maintenance_retry.is_none());
    assert!(first.last_execution_maintenance_capacity_epoch.is_none());
    drop(prefill);
    drop(removed);
}

#[test]
fn execution_readiness_blocks_only_the_exact_frontier() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig::default());
    let request_ids = activate_decode_requests(&scheduler, 2);
    let receipt = scheduler
        .defer_for_execution_readiness(std::slice::from_ref(&request_ids[0]))
        .unwrap();

    let batch = scheduler
        .create_iteration_batch(BatchHint::simple(2))
        .expect("unrelated decode must remain runnable");
    let scheduled = batch
        .requests
        .iter()
        .map(|request| &request.request.id)
        .collect::<Vec<_>>();
    assert!(!scheduled.contains(&&request_ids[0]));
    assert!(scheduled.contains(&&request_ids[1]));
    assert!(!scheduler.all_active_execution_readiness_blocked());

    assert!(receipt.wake().mark_ready());
    let resumed = scheduler
        .create_iteration_batch(BatchHint::simple(2))
        .expect("ready ticket must authorize an exact reprobe");
    assert!(resumed
        .requests
        .iter()
        .any(|request| request.request.id == request_ids[0]));
}

#[test]
fn stale_execution_readiness_wake_cannot_unblock_replacement_ticket() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig::default());
    let request_id = activate_decode_requests(&scheduler, 1).remove(0);
    let first = scheduler
        .defer_for_execution_readiness(std::slice::from_ref(&request_id))
        .unwrap();
    let stale = first.wake().clone();
    assert!(stale.mark_ready());
    assert!(scheduler
        .create_iteration_batch(BatchHint::simple(1))
        .is_some());

    let replacement = scheduler
        .defer_for_execution_readiness(std::slice::from_ref(&request_id))
        .unwrap();
    assert_ne!(stale.ticket_id(), replacement.wake().ticket_id());
    assert!(!stale.mark_ready());
    assert!(scheduler
        .create_iteration_batch(BatchHint::simple(1))
        .is_none());
    assert!(scheduler.all_active_execution_readiness_blocked());

    assert!(replacement.wake().mark_ready());
    assert!(scheduler
        .create_iteration_batch(BatchHint::simple(1))
        .is_some());
}

#[test]
fn failed_execution_readiness_ticket_remains_parked_for_terminal_owner() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig::default());
    let request_id = activate_decode_requests(&scheduler, 1).remove(0);
    let receipt = scheduler
        .defer_for_execution_readiness(std::slice::from_ref(&request_id))
        .unwrap();
    assert!(receipt.wake().mark_failed());

    assert!(scheduler
        .create_iteration_batch(BatchHint::simple(1))
        .is_none());
    assert!(scheduler.all_active_execution_readiness_blocked());
    let snapshot = scheduler.trace_snapshot();
    assert_eq!(snapshot.execution_readiness_deferred_total, 1);
    assert_eq!(snapshot.execution_readiness_blocked_decode_len, 1);
}

#[test]
fn execution_readiness_install_is_all_or_nothing() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig::default());
    let request_id = activate_decode_requests(&scheduler, 1).remove(0);
    let missing = RequestId::new();
    assert!(scheduler
        .defer_for_execution_readiness(&[request_id.clone(), missing])
        .is_err());

    let batch = scheduler
        .create_iteration_batch(BatchHint::simple(1))
        .expect("failed cohort install must not retain a partial block");
    assert_eq!(batch.requests[0].request.id, request_id);
}
