use super::*;

#[tokio::test]
async fn disjoint_release_footprints_self_recompute_without_stranded_episode() {
    use ferrum_runtime::{
        CapacityAvailabilityEpoch, CapacityAvailabilitySource, CapacityDomainId,
        CapacityWaitCondition, DeferredAction,
    };
    use std::num::NonZeroU64;

    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig::default());
    let first = create_test_request(Priority::Normal);
    let first_id = first.id.clone();
    let second = create_test_request(Priority::Normal);
    let second_id = second.id.clone();
    scheduler.submit(first).await.unwrap();
    scheduler.submit(second).await.unwrap();

    let domain_two = CapacityAvailabilitySource::Domain(CapacityDomainId::new(2).unwrap());
    let domain_four = CapacityAvailabilitySource::Domain(CapacityDomainId::new(4).unwrap());
    let plan_budget = CapacityAvailabilitySource::PlanDeviceBudget;
    let availability = [
        CapacityAvailabilityEpoch::new(domain_two, 176).unwrap(),
        CapacityAvailabilityEpoch::new(domain_four, 136).unwrap(),
        CapacityAvailabilityEpoch::new(plan_budget, 1).unwrap(),
    ];
    let wake = AdmissionWakeEpochs::new(NonZeroU64::new(41).unwrap(), 0, 0, 0);
    scheduler
        .next_batch_with_dynamic_admission(
            BatchHint::simple(2),
            AdmissionWakeSnapshot::new(wake, &availability),
            &mut |request| {
                AdmissionProbeOutcome::Admitted(ExecutorPrefillAdmissionReceipt {
                    request_id: request.id.clone(),
                })
            },
        )
        .unwrap()
        .unwrap();
    scheduler.mark_prefill_complete(&first_id, 1);
    scheduler.mark_prefill_complete(&second_id, 1);

    let wait_for = |source, epoch| {
        CapacityWaitCondition::from_observation(
            41,
            vec![
                CapacityAvailabilityEpoch::new(source, epoch).unwrap(),
                CapacityAvailabilityEpoch::new(plan_budget, 1).unwrap(),
            ],
        )
        .unwrap()
    };
    let first_wait = wait_for(domain_four, 136);
    let second_wait = wait_for(domain_two, 176);
    let release_snapshot = ExecutionCapacityReleaseSnapshot::new([
        (first_id.clone(), vec![domain_four]),
        (second_id.clone(), vec![domain_two]),
    ]);

    let first_action = scheduler
        .defer_decode_for_execution_capacity(
            std::slice::from_ref(&first_id),
            AdmissionDeferral::new(DeferredAction::WaitForRelease, wake, first_wait),
            &release_snapshot,
        )
        .unwrap();
    let ExecutionCapacityAction::YieldPlanned {
        transaction: first_transaction,
    } = first_action
    else {
        panic!("a disjoint runnable footprint must not suppress exact-source self recompute");
    };
    assert_eq!(first_transaction.kind(), PressureYieldKind::SelfRecompute);
    assert_eq!(first_transaction.victim_request_id(), &first_id);
    assert_eq!(
        scheduler.trace_snapshot().pressure_pending_release_fences,
        1
    );
    scheduler
        .arm_execution_capacity_yield(&first_transaction)
        .unwrap();
    assert!(scheduler
        .complete_execution_capacity_yield(&first_transaction, 1, None)
        .unwrap()
        .victim_requeued());

    let second_action = scheduler
        .defer_decode_for_execution_capacity(
            std::slice::from_ref(&second_id),
            AdmissionDeferral::new(DeferredAction::WaitForRelease, wake, second_wait),
            &release_snapshot,
        )
        .unwrap();
    let ExecutionCapacityAction::YieldPlanned {
        transaction: second_transaction,
    } = second_action
    else {
        panic!("the remaining exact-source owner must self recompute");
    };
    assert_eq!(second_transaction.kind(), PressureYieldKind::SelfRecompute);
    assert_eq!(second_transaction.victim_request_id(), &second_id);
    scheduler
        .arm_execution_capacity_yield(&second_transaction)
        .unwrap();
    assert!(scheduler
        .complete_execution_capacity_yield(&second_transaction, 1, None)
        .unwrap()
        .victim_requeued());

    let snapshot = scheduler.trace_snapshot();
    assert_eq!(snapshot.pressure_active_episodes, 0);
    assert_eq!(snapshot.pressure_pending_release_fences, 0);
    assert_eq!(snapshot.waiting_queue_len, 2);
    assert_eq!(snapshot.execution_capacity_blocked_decode_len, 0);
}

#[tokio::test]
async fn release_fence_preserves_stable_owner_across_retargeted_condition() {
    use ferrum_runtime::{
        CapacityAvailabilityEpoch, CapacityAvailabilitySource, CapacityDomainId,
        CapacityWaitCondition, DeferredAction,
    };
    use std::num::NonZeroU64;

    let mut config = SchedulerConfig::default();
    config.max_running_requests = 2;
    let scheduler = ContinuousBatchScheduler::new(config);
    let owner = create_test_request(Priority::Normal);
    let owner_id = owner.id.clone();
    let victim = create_test_request(Priority::Normal);
    let victim_id = victim.id.clone();
    scheduler.submit(owner).await.unwrap();
    scheduler.submit(victim).await.unwrap();

    let wait_for = |domain: u32, epoch: u64| {
        CapacityWaitCondition::from_observation(
            41,
            vec![
                CapacityAvailabilityEpoch::new(
                    CapacityAvailabilitySource::Domain(CapacityDomainId::new(domain).unwrap()),
                    epoch,
                )
                .unwrap(),
                CapacityAvailabilityEpoch::new(CapacityAvailabilitySource::PlanDeviceBudget, 1)
                    .unwrap(),
            ],
        )
        .unwrap()
    };
    let original_wait = wait_for(4, 136);
    let retargeted_wait = wait_for(2, 178);
    let availability = [
        CapacityAvailabilityEpoch::new(
            CapacityAvailabilitySource::Domain(CapacityDomainId::new(2).unwrap()),
            178,
        )
        .unwrap(),
        CapacityAvailabilityEpoch::new(
            CapacityAvailabilitySource::Domain(CapacityDomainId::new(4).unwrap()),
            136,
        )
        .unwrap(),
        CapacityAvailabilityEpoch::new(CapacityAvailabilitySource::PlanDeviceBudget, 1).unwrap(),
    ];
    let wake = AdmissionWakeEpochs::new(NonZeroU64::new(41).unwrap(), 0, 0, 0);
    scheduler
        .next_batch_with_dynamic_admission(
            BatchHint::simple(2),
            AdmissionWakeSnapshot::new(wake, &availability),
            &mut |request| {
                AdmissionProbeOutcome::Admitted(ExecutorPrefillAdmissionReceipt {
                    request_id: request.id.clone(),
                })
            },
        )
        .unwrap()
        .unwrap();
    scheduler.mark_prefill_complete(&owner_id, 1);
    scheduler.mark_prefill_complete(&victim_id, 1);

    let original_deferral =
        AdmissionDeferral::new(DeferredAction::WaitForRelease, wake, original_wait.clone());
    assert_eq!(
        scheduler
            .defer_decode_for_execution_capacity(
                std::slice::from_ref(&owner_id),
                original_deferral.clone(),
                &execution_capacity_release_snapshot([&owner_id, &victim_id], &original_wait,),
            )
            .unwrap(),
        ExecutionCapacityAction::Deferred { count: 1 }
    );
    let action = scheduler
        .defer_decode_for_execution_capacity(
            std::slice::from_ref(&victim_id),
            original_deferral,
            &execution_capacity_release_snapshot([&owner_id, &victim_id], &original_wait),
        )
        .unwrap();
    let ExecutionCapacityAction::YieldPlanned { transaction } = action else {
        panic!("all-blocked original domain must plan a typed yield");
    };
    assert_eq!(transaction.progress_owner_id(), &owner_id);
    assert_eq!(transaction.victim_request_id(), &victim_id);
    scheduler
        .arm_execution_capacity_yield(&transaction)
        .unwrap();

    let retargeted_deferral = AdmissionDeferral::new(
        DeferredAction::WaitForRelease,
        wake,
        retargeted_wait.clone(),
    );
    assert_eq!(
        scheduler
            .defer_decode_for_execution_capacity(
                std::slice::from_ref(&owner_id),
                retargeted_deferral,
                &execution_capacity_release_snapshot([&owner_id, &victim_id], &retargeted_wait,),
            )
            .unwrap(),
        ExecutionCapacityAction::Deferred { count: 1 }
    );

    let completion = scheduler
        .complete_execution_capacity_yield(&transaction, 1, Some(0))
        .unwrap();
    assert!(completion.victim_requeued());
    assert!(completion.progress_owner_resumable());
    assert!(completion.resumable_transition_ordinal().is_some());
    assert!(completion.closed_transition_ordinal().is_none());
    assert_eq!(completion.closed_reason(), None);
    assert!(matches!(
        scheduler
            .pressure_coordinator
            .lock()
            .hold_status(&victim_id),
        PressureHoldStatus::Held { .. }
    ));
}

#[tokio::test]
async fn pressure_yield_releases_after_phase_independent_owner_terminal() {
    use ferrum_runtime::{
        CapacityAvailabilityEpoch, CapacityAvailabilitySource, CapacityWaitCondition,
        DeferredAction,
    };
    use std::num::NonZeroU64;

    let mut config = SchedulerConfig::default();
    config.max_running_requests = 2;
    let scheduler = ContinuousBatchScheduler::new(config);
    let victim = create_test_request(Priority::Normal);
    let victim_id = victim.id.clone();
    let owner = create_test_request(Priority::Normal);
    let owner_id = owner.id.clone();
    scheduler.submit(victim).await.unwrap();
    scheduler.submit(owner).await.unwrap();

    let source = CapacityAvailabilitySource::ActiveSequenceSlots;
    let availability = [CapacityAvailabilityEpoch::new(source, 1).unwrap()];
    let wake = AdmissionWakeEpochs::new(NonZeroU64::new(41).unwrap(), 0, 0, 0);
    scheduler
        .next_batch_with_dynamic_admission(
            BatchHint::simple(4),
            AdmissionWakeSnapshot::new(wake, &availability),
            &mut |request| {
                AdmissionProbeOutcome::Admitted(ExecutorPrefillAdmissionReceipt {
                    request_id: request.id.clone(),
                })
            },
        )
        .unwrap()
        .unwrap();
    scheduler.mark_prefill_complete(&victim_id, 1);
    scheduler.mark_prefill_complete(&owner_id, 1);
    let condition = CapacityWaitCondition::from_observation(41, availability.to_vec()).unwrap();
    let deferral = AdmissionDeferral::new(DeferredAction::WaitForRelease, wake, condition.clone());
    assert_eq!(
        scheduler
            .defer_decode_for_execution_capacity(
                std::slice::from_ref(&victim_id),
                deferral.clone(),
                &execution_capacity_release_snapshot([&victim_id, &owner_id], &condition,),
            )
            .unwrap(),
        ExecutionCapacityAction::Deferred { count: 1 }
    );
    let action = scheduler
        .defer_decode_for_execution_capacity(
            std::slice::from_ref(&owner_id),
            deferral,
            &execution_capacity_release_snapshot([&victim_id, &owner_id], &condition),
        )
        .unwrap();
    let ExecutionCapacityAction::YieldPlanned { transaction } = action else {
        panic!("capacity pressure must plan a typed yield");
    };
    assert_eq!(transaction.progress_owner_id(), &victim_id);
    assert_eq!(transaction.victim_request_id(), &owner_id);
    scheduler
        .arm_execution_capacity_yield(&transaction)
        .unwrap();
    assert!(scheduler
        .complete_execution_capacity_yield(&transaction, 1, None)
        .unwrap()
        .victim_requeued());
    assert!(scheduler.cancel(victim_id.clone()).await.unwrap());

    let mut probes = Vec::new();
    let mut observations = Vec::new();
    let released = scheduler
        .next_batch_with_dynamic_admission_observed(
            BatchHint::simple(1),
            AdmissionWakeSnapshot::new(wake, &availability),
            &mut |request| {
                probes.push(request.id.clone());
                AdmissionProbeOutcome::Admitted(ExecutorPrefillAdmissionReceipt {
                    request_id: request.id.clone(),
                })
            },
            &mut |observation| observations.push(observation),
        )
        .unwrap()
        .expect("owner terminal state must release the yielded frontier");
    assert_eq!(probes, vec![owner_id.clone()]);
    assert!(released
        .requests
        .iter()
        .any(|request| request.request.id == owner_id));
    assert!(observations.iter().any(|observation| matches!(
        observation,
        ExecutorAdmissionQueueObservation::PressureHoldReleased {
            request_id,
            progress_owner_id,
            reason: PressureHoldReleaseReason::OwnerTerminal,
            ..
        } if request_id == &owner_id && progress_owner_id == &victim_id
    )));
}

#[tokio::test]
async fn failed_yield_completion_preserves_actual_requeue_feedback() {
    use ferrum_runtime::{
        CapacityAvailabilityEpoch, CapacityAvailabilitySource, CapacityWaitCondition,
        DeferredAction,
    };
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig::default());
    let request = create_test_request(Priority::Normal);
    let request_id = request.id.clone();
    scheduler.submit(request).await.unwrap();
    let source = CapacityAvailabilitySource::ActiveSequenceSlots;
    let availability = [CapacityAvailabilityEpoch::new(source, 1).unwrap()];
    let wake = AdmissionWakeEpochs::new(std::num::NonZeroU64::new(37).unwrap(), 0, 0, 0);
    scheduler
        .next_batch_with_dynamic_admission(
            BatchHint::simple(1),
            AdmissionWakeSnapshot::new(wake, &availability),
            &mut |request| {
                AdmissionProbeOutcome::Admitted(ExecutorPrefillAdmissionReceipt {
                    request_id: request.id.clone(),
                })
            },
        )
        .unwrap()
        .unwrap();
    scheduler.mark_prefill_complete(&request_id, 1);
    assert_eq!(
        scheduler.trace_phase(&request_id),
        Some(RequestPhase::Decoding)
    );
    let condition = CapacityWaitCondition::from_observation(37, availability.to_vec()).unwrap();
    let action = scheduler
        .defer_decode_for_execution_capacity(
            std::slice::from_ref(&request_id),
            AdmissionDeferral::new(DeferredAction::WaitForRelease, wake, condition.clone()),
            &execution_capacity_release_snapshot([&request_id], &condition),
        )
        .unwrap();
    let ExecutionCapacityAction::YieldPlanned { transaction } = action else {
        panic!("the exact source owner must yield");
    };
    // The real queue mutation precedes the deliberately missing fence arm.
    // Its evidence must survive the subsequent coordinator rejection.
    let failure = scheduler
        .complete_execution_capacity_yield(&transaction, 1, None)
        .expect_err("an unarmed release fence cannot complete");
    let (requeued, _error) = failure.into_parts();
    assert!(requeued);
    assert_eq!(
        scheduler.trace_phase(&request_id),
        Some(RequestPhase::Waiting)
    );
    assert_eq!(scheduler.trace_snapshot().capacity_release_epoch, 0);
    scheduler.record_external_capacity_release_after_recompute();
    let released = scheduler.trace_snapshot();
    assert_eq!(released.capacity_release_epoch, 1);
    assert_eq!(released.decode_capacity_backpressure_admit_limit, Some(1));
    assert_eq!(released.capacity_backpressure_admit_limit, Some(1));
}
