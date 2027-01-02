use super::*;

#[tokio::test]
async fn lone_active_decode_capacity_deferral_self_recomputes_to_release_its_source() {
    use ferrum_runtime::{
        CapacityAvailabilityEpoch, CapacityAvailabilitySource, CapacityWaitCondition,
        DeferredAction,
    };
    use std::num::NonZeroU64;

    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig::default());
    let request = create_test_request(Priority::Normal);
    let request_id = request.id.clone();
    scheduler.submit(request).await.unwrap();

    let source = CapacityAvailabilitySource::ActiveSequenceSlots;
    let availability0 = [CapacityAvailabilityEpoch::new(source, 3).unwrap()];
    let wake0 = AdmissionWakeEpochs::new(NonZeroU64::new(37).unwrap(), 0, 0, 0);
    scheduler
        .next_batch_with_dynamic_admission(
            BatchHint::simple(1),
            AdmissionWakeSnapshot::new(wake0, &availability0),
            &mut |request| {
                AdmissionProbeOutcome::Admitted(ExecutorPrefillAdmissionReceipt {
                    request_id: request.id.clone(),
                })
            },
        )
        .unwrap()
        .expect("request must enter prefill before decode");
    scheduler.mark_prefill_complete(&request_id, 1);

    let condition = CapacityWaitCondition::from_observation(37, availability0.to_vec()).unwrap();
    let deferral = AdmissionDeferral::new(DeferredAction::WaitForRelease, wake0, condition.clone());
    let action = scheduler
        .defer_decode_for_execution_capacity(
            std::slice::from_ref(&request_id),
            deferral,
            &execution_capacity_release_snapshot([&request_id], &condition),
        )
        .unwrap();
    let ExecutionCapacityAction::YieldPlanned { transaction } = action else {
        panic!("a lone releasable decode must plan a typed self recompute");
    };
    assert_eq!(transaction.kind(), PressureYieldKind::SelfRecompute);
    assert_eq!(transaction.victim_request_id(), &request_id);
    assert_eq!(transaction.progress_owner_id(), &request_id);

    scheduler
        .arm_execution_capacity_yield(&transaction)
        .unwrap();
    let completion = scheduler
        .complete_execution_capacity_yield(&transaction, 1, None)
        .unwrap();
    assert!(completion.victim_requeued());
    assert!(!completion.progress_owner_resumable());
    assert_eq!(
        completion.disposition(),
        ExecutionCapacityYieldDisposition::SelfRecomputeQueued
    );
    assert!(completion.closed_transition_ordinal().is_some());
    assert_eq!(completion.closed_reason(), None);

    let snapshot = scheduler.trace_snapshot();
    assert_eq!(snapshot.decode_queue_len, 0);
    assert_eq!(snapshot.waiting_queue_len, 1);
    assert_eq!(snapshot.pressure_active_episodes, 0);
    assert_eq!(snapshot.pressure_pending_release_fences, 0);
}

#[tokio::test]
async fn active_prefill_capacity_deferral_retries_the_exact_chunk_after_source_change() {
    use ferrum_runtime::{
        CapacityAvailabilityEpoch, CapacityAvailabilitySource, CapacityWaitCondition,
        DeferredAction,
    };
    use std::num::NonZeroU64;

    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        max_running_requests: 1,
        prefill_step_chunk: Some(3),
        ..SchedulerConfig::default()
    });
    let request = create_test_request_with_prompt_tokens(Priority::Normal, 8);
    let request_id = request.id.clone();
    scheduler.submit(request).await.unwrap();

    let source = CapacityAvailabilitySource::ActiveSequenceSlots;
    let availability0 = [CapacityAvailabilityEpoch::new(source, 1).unwrap()];
    let wake0 = AdmissionWakeEpochs::new(NonZeroU64::new(31).unwrap(), 0, 0, 0);
    let first = scheduler
        .next_batch_with_dynamic_admission(
            BatchHint::simple(1),
            AdmissionWakeSnapshot::new(wake0, &availability0),
            &mut |request| {
                AdmissionProbeOutcome::Admitted(ExecutorPrefillAdmissionReceipt {
                    request_id: request.id.clone(),
                })
            },
        )
        .unwrap()
        .unwrap();
    assert_eq!(first.requests[0].tokens_processed, 0);
    assert_eq!(first.requests[0].tokens_to_process, Some(3));
    assert!(!scheduler.mark_prefill_chunk_processed(&request_id, 8, 3));

    let condition = CapacityWaitCondition::from_observation(31, availability0.to_vec()).unwrap();
    let deferral = AdmissionDeferral::new(DeferredAction::WaitForRelease, wake0, condition.clone());
    assert_eq!(
        scheduler
            .defer_prefill_for_execution_capacity(
                &request_id,
                deferral,
                &execution_capacity_release_snapshot([&request_id], &condition),
            )
            .unwrap(),
        ExecutionCapacityAction::Deferred { count: 1 }
    );

    let mut observations = Vec::new();
    assert!(scheduler
        .next_batch_with_dynamic_admission_observed(
            BatchHint::simple(1),
            AdmissionWakeSnapshot::new(wake0, &availability0),
            &mut |_| panic!("active prefill must not re-enter admission"),
            &mut |observation| observations.push(observation),
        )
        .unwrap()
        .is_none());
    assert!(observations.iter().any(|observation| matches!(
        observation,
        ExecutorAdmissionQueueObservation::PrefillSkippedUnchanged {
            request_id: observed_id,
            current_wait_sources,
            ..
        } if observed_id == &request_id && current_wait_sources == &availability0
    )));
    assert_eq!(
        scheduler.passive_capacity_wait_condition().unwrap(),
        Some(condition)
    );
    assert_eq!(
        scheduler
            .trace_snapshot()
            .execution_capacity_blocked_prefill_len,
        1
    );

    let availability1 = [CapacityAvailabilityEpoch::new(source, 2).unwrap()];
    let wake1 = AdmissionWakeEpochs::new(NonZeroU64::new(31).unwrap(), 1, 0, 0);
    observations.clear();
    let resumed = scheduler
        .next_batch_with_dynamic_admission_observed(
            BatchHint::simple(1),
            AdmissionWakeSnapshot::new(wake1, &availability1),
            &mut |_| panic!("active prefill resume must not re-enter admission"),
            &mut |observation| observations.push(observation),
        )
        .unwrap()
        .expect("source movement must resume the deferred prefill");
    assert_eq!(resumed.requests[0].request.id, request_id);
    assert_eq!(resumed.requests[0].tokens_processed, 3);
    assert_eq!(resumed.requests[0].tokens_to_process, Some(3));
    assert!(observations.iter().any(|observation| matches!(
        observation,
        ExecutorAdmissionQueueObservation::PrefillResumed {
            exact_source_changed: true,
            policy_epoch_changed: false,
            ..
        }
    )));
    assert_eq!(
        scheduler
            .trace_snapshot()
            .execution_capacity_blocked_prefill_len,
        0
    );
}

#[tokio::test]
async fn defer_prefill_to_waiting_frees_active_slot_without_cancelling() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig::default());
    let request = create_test_request(Priority::Normal);
    let request_id = request.id.clone();
    scheduler.submit(request).await.unwrap();

    let batch = scheduler.next_batch(BatchHint::simple(4)).await.unwrap();
    assert_eq!(batch.size(), 1);
    let active = scheduler.trace_snapshot();
    assert_eq!(active.waiting_queue_len, 0);
    assert_eq!(active.prefill_queue_len, 1);
    assert_eq!(active.active_len, 1);

    assert!(scheduler.defer_prefill_to_waiting(&request_id));
    let deferred = scheduler.trace_snapshot();
    assert_eq!(deferred.waiting_queue_len, 1);
    assert_eq!(deferred.prefill_queue_len, 0);
    assert_eq!(deferred.active_len, 0);
    assert_eq!(deferred.cancelled_total, 0);
    assert_eq!(
        scheduler.trace_phase(&request_id),
        Some(RequestPhase::Waiting)
    );
    assert_eq!(
        scheduler.request_state(&request_id),
        Some(RequestState::Waiting)
    );
}

#[test]
fn defer_prefill_to_waiting_resets_chunk_progress_after_capacity_loss() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        max_running_requests: 1,
        prompt_token_estimate: true,
        ..SchedulerConfig::default()
    });
    let hint = BatchHint {
        max_batch_size: 1,
        max_tokens: 1024,
        target_latency_ms: None,
        available_memory: None,
        resource_constraints: Default::default(),
    };

    let request = create_test_request_with_prompt_tokens(Priority::Normal, 128);
    let request_id = request.id.clone();
    enqueue_waiting(&scheduler, request);

    let first_batch = scheduler.create_iteration_batch(hint.clone()).unwrap();
    assert_eq!(first_batch.requests[0].request.id, request_id);
    assert!(!scheduler.mark_prefill_chunk_processed(&request_id, 128, 64));

    assert!(scheduler.defer_prefill_to_waiting(&request_id));
    let waiting = scheduler.waiting_queue.read();
    let deferred = waiting
        .iter()
        .find(|req| req.inner.request.id == request_id)
        .expect("request should be back in waiting queue");
    assert_eq!(deferred.prefill_tokens, 0);
    assert_eq!(deferred.prefill_chunk_offset, 0);
    assert!(!deferred.chunked_prefill);
    drop(waiting);

    let retry_batch = scheduler.create_iteration_batch(hint).unwrap();
    assert_eq!(retry_batch.requests[0].request.id, request_id);
    assert_eq!(
        retry_batch.requests[0].tokens_to_process,
        Some(128),
        "released physical prefill state must be rebuilt from the start"
    );
}

#[test]
fn capacity_defer_halves_next_waiting_admission_width() {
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
    assert_eq!(first_batch.requests.len(), 4);
    let first_ids: Vec<_> = first_batch
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    for request_id in &first_ids {
        assert!(scheduler.defer_prefill_to_waiting(request_id));
    }

    let deferred = scheduler.trace_snapshot();
    assert_eq!(deferred.waiting_queue_len, 4);
    assert_eq!(deferred.active_len, 0);
    assert_eq!(deferred.capacity_deferred_total, 4);
    assert_eq!(deferred.capacity_backpressure_admit_limit, Some(2));

    let second_batch = scheduler.create_iteration_batch(hint).unwrap();
    assert_eq!(
        second_batch.requests.len(),
        2,
        "capacity-deferred waiting requests should not be immediately re-admitted at the failed width"
    );
    let after = scheduler.trace_snapshot();
    assert_eq!(after.waiting_queue_len, 2);
    assert_eq!(after.prefill_queue_len, 2);
    assert_eq!(after.active_len, 2);
    assert_eq!(after.admitted_total, 6);
    assert_eq!(after.capacity_backpressure_admit_limit, Some(2));
}

#[test]
fn recompute_release_preserves_fresh_pressure_and_unrelated_release_recovers() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        max_running_requests: 16,
        prompt_token_estimate: true,
        ..SchedulerConfig::default()
    });
    for _ in 0..8 {
        enqueue_waiting(
            &scheduler,
            create_test_request_with_prompt_tokens(Priority::Normal, 128),
        );
    }
    let batch = scheduler
        .create_iteration_batch(BatchHint::simple(8))
        .unwrap();
    assert_eq!(batch.requests.len(), 8);
    for request in &batch.requests {
        scheduler.mark_prefill_complete(&request.request.id, 128);
        assert_eq!(
            scheduler.trace_phase(&request.request.id),
            Some(RequestPhase::Decoding)
        );
    }
    let victim = &batch.requests[0].request.id;
    assert!(scheduler.defer_decode_to_waiting_for_capacity(victim, 8));
    let before = scheduler.trace_snapshot();
    assert_eq!(before.decode_capacity_backpressure_admit_limit, Some(4));
    assert_eq!(before.capacity_backpressure_admit_limit, Some(4));
    assert_eq!(before.capacity_blocked_waiting_len, 1);
    assert_eq!(before.capacity_release_epoch, 0);

    scheduler.record_external_capacity_release_after_recompute();
    let released = scheduler.trace_snapshot();
    assert_eq!(released.capacity_release_epoch, 1);
    assert_eq!(released.capacity_blocked_waiting_len, 0);
    assert_eq!(released.decode_capacity_backpressure_admit_limit, Some(4));
    assert_eq!(released.capacity_backpressure_admit_limit, Some(4));
    assert!(!released.decode_execution_pressure_enforced);

    scheduler.record_external_capacity_release();
    let recovered = scheduler.trace_snapshot();
    assert_eq!(recovered.capacity_release_epoch, 2);
    assert_eq!(recovered.decode_capacity_backpressure_admit_limit, Some(8));
    assert_eq!(recovered.capacity_backpressure_admit_limit, Some(8));
}

#[test]
fn capacity_deferred_prefill_retries_once_without_release_then_parks() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        max_running_requests: 1,
        prompt_token_estimate: true,
        ..SchedulerConfig::default()
    });
    let hint = BatchHint {
        max_batch_size: 1,
        max_tokens: 1024,
        target_latency_ms: None,
        available_memory: None,
        resource_constraints: Default::default(),
    };
    let request = create_test_request_with_prompt_tokens(Priority::Normal, 128);
    let request_id = request.id.clone();
    enqueue_waiting(&scheduler, request);

    let first = scheduler.create_iteration_batch(hint.clone()).unwrap();
    assert_eq!(first.requests[0].request.id, request_id);
    assert!(scheduler.defer_prefill_to_waiting(&request_id));

    let reduced_retry = scheduler.create_iteration_batch(hint.clone()).unwrap();
    assert_eq!(reduced_retry.requests[0].request.id, request_id);
    assert!(scheduler.defer_prefill_to_waiting(&request_id));

    assert!(scheduler.create_iteration_batch(hint.clone()).is_none());
    let parked = scheduler.trace_snapshot();
    assert_eq!(parked.waiting_queue_len, 1);
    assert_eq!(parked.active_len, 0);
    assert_eq!(parked.capacity_blocked_waiting_len, 1);
    assert_eq!(parked.admitted_total, 2);
    assert_eq!(parked.capacity_deferred_total, 2);

    scheduler.record_external_capacity_release();
    let after_release = scheduler.create_iteration_batch(hint).unwrap();
    assert_eq!(after_release.requests[0].request.id, request_id);
}

#[test]
fn decode_capacity_defer_requeues_for_recompute_without_cancelling() {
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
    assert_eq!(first_batch.requests.len(), 4);
    let first_ids: Vec<_> = first_batch
        .requests
        .iter()
        .map(|request| request.request.id.clone())
        .collect();
    assert_eq!(first_ids.len(), 4);
    for request_id in &first_ids {
        scheduler.mark_prefill_complete(request_id, 128);
    }
    assert_eq!(scheduler.trace_snapshot().decode_queue_len, 4);

    for request_id in &first_ids {
        assert!(scheduler.defer_decode_to_waiting_for_capacity(request_id, 4));
    }

    let deferred = scheduler.trace_snapshot();
    assert_eq!(deferred.waiting_queue_len, 4);
    assert_eq!(deferred.decode_queue_len, 0);
    assert_eq!(deferred.active_len, 0);
    assert_eq!(deferred.cancelled_total, 0);
    assert_eq!(deferred.capacity_deferred_total, 4);
    assert_eq!(deferred.capacity_backpressure_admit_limit, Some(2));
    for request_id in &first_ids {
        assert_eq!(
            scheduler.trace_phase(request_id),
            Some(RequestPhase::Waiting)
        );
        assert_eq!(
            scheduler.request_state(request_id),
            Some(RequestState::Waiting)
        );
    }

    let second_batch = scheduler.create_iteration_batch(hint).unwrap();
    assert_eq!(
        second_batch.requests.len(),
        2,
        "capacity-deferred decodes should recompute at a lower admission width"
    );
    let after = scheduler.trace_snapshot();
    assert_eq!(after.waiting_queue_len, 2);
    assert_eq!(after.prefill_queue_len, 2);
    assert_eq!(after.active_len, 2);
    assert_eq!(after.capacity_backpressure_admit_limit, Some(2));
}
