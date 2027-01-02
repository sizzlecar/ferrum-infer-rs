use super::*;

#[tokio::test]
async fn open_pressure_episode_closes_after_resumed_decode_commits_progress() {
    use ferrum_runtime::{
        CapacityAvailabilityEpoch, CapacityAvailabilitySource, CapacityDomainId,
        CapacityWaitCondition, DeferredAction,
    };
    use std::num::NonZeroU64;

    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig::default());
    let blocked = create_test_request(Priority::Normal);
    let blocked_id = blocked.id.clone();
    let peer = create_test_request(Priority::Normal);
    let peer_id = peer.id.clone();
    scheduler.submit(blocked).await.unwrap();
    scheduler.submit(peer).await.unwrap();

    let source = CapacityAvailabilitySource::Domain(CapacityDomainId::new(8).unwrap());
    let availability0 = [CapacityAvailabilityEpoch::new(source, 1).unwrap()];
    let wake0 = AdmissionWakeEpochs::new(NonZeroU64::new(29).unwrap(), 0, 0, 0);
    let admitted = scheduler
        .next_batch_with_dynamic_admission(
            BatchHint::simple(2),
            AdmissionWakeSnapshot::new(wake0, &availability0),
            &mut |request| {
                AdmissionProbeOutcome::Admitted(ExecutorPrefillAdmissionReceipt {
                    request_id: request.id.clone(),
                })
            },
        )
        .unwrap()
        .unwrap();
    assert_eq!(admitted.size(), 2);
    scheduler.mark_prefill_complete(&blocked_id, 1);
    scheduler.mark_prefill_complete(&peer_id, 1);

    let condition = CapacityWaitCondition::from_observation(29, availability0.to_vec()).unwrap();
    assert_eq!(
        scheduler
            .defer_decode_for_execution_capacity(
                std::slice::from_ref(&blocked_id),
                AdmissionDeferral::new(DeferredAction::WaitForRelease, wake0, condition),
                &ExecutionCapacityReleaseSnapshot::default(),
            )
            .unwrap(),
        ExecutionCapacityAction::Deferred { count: 1 }
    );
    assert_eq!(scheduler.trace_snapshot().pressure_active_episodes, 1);

    let availability1 = [CapacityAvailabilityEpoch::new(source, 2).unwrap()];
    let wake1 = AdmissionWakeEpochs::new(NonZeroU64::new(29).unwrap(), 1, 0, 0);
    let resumed = scheduler
        .next_batch_with_dynamic_admission(
            BatchHint::simple(2),
            AdmissionWakeSnapshot::new(wake1, &availability1),
            &mut |_| panic!("decode resume must not probe waiting admission"),
        )
        .unwrap()
        .expect("the exact-source wake must make the blocked decode schedulable");
    assert!(resumed
        .requests
        .iter()
        .any(|request| request.request.id == blocked_id));
    assert_eq!(
        scheduler.trace_snapshot().pressure_active_episodes,
        1,
        "an epoch change permits retry but is not execution-success evidence"
    );

    scheduler.update_decode_progress(&blocked_id, 1);
    let snapshot = scheduler.trace_snapshot();
    assert_eq!(snapshot.pressure_active_episodes, 0);
    let journal = scheduler.pressure_transition_journal();
    let satisfied = journal
        .iter()
        .find(|transition| transition.kind() == PressureTransitionKind::WaitSatisfied)
        .unwrap();
    let closed = journal
        .iter()
        .find(|transition| transition.kind() == PressureTransitionKind::Closed)
        .unwrap();
    assert!(satisfied.ordinal() < closed.ordinal());
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SchedulerReplayRole {
    Blocked,
    Runnable,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SchedulerReplayBatchMember {
    role: SchedulerReplayRole,
    tokens_processed: usize,
    tokens_to_process: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SchedulerReplayProjection {
    batches: Vec<Vec<SchedulerReplayBatchMember>>,
    traces: Vec<ContinuousSchedulerTraceSnapshot>,
    observations: Vec<Vec<ExecutorAdmissionQueueObservation>>,
    journal: Vec<PressureTransition>,
}

fn scheduler_replay_batch(
    batch: &BatchPlan,
    blocked_id: &RequestId,
    runnable_id: &RequestId,
) -> Vec<SchedulerReplayBatchMember> {
    batch
        .requests
        .iter()
        .map(|request| {
            let role = if request.request.id == *blocked_id {
                SchedulerReplayRole::Blocked
            } else if request.request.id == *runnable_id {
                SchedulerReplayRole::Runnable
            } else {
                panic!("unexpected scheduler replay request {}", request.request.id);
            };
            SchedulerReplayBatchMember {
                role,
                tokens_processed: request.tokens_processed,
                tokens_to_process: request.tokens_to_process,
            }
        })
        .collect()
}

async fn collect_cross_phase_pressure_replay() -> SchedulerReplayProjection {
    use ferrum_runtime::{
        CapacityAvailabilityEpoch, CapacityAvailabilitySource, CapacityWaitCondition,
        DeferredAction,
    };
    use std::num::NonZeroU64;

    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig::default());
    let mut blocked = create_test_request(Priority::Normal);
    blocked.id = RequestId(uuid::Uuid::from_u128(1));
    let blocked_id = blocked.id.clone();
    let mut runnable = create_test_request(Priority::Normal);
    runnable.id = RequestId(uuid::Uuid::from_u128(2));
    let runnable_id = runnable.id.clone();
    let mut batches = Vec::new();
    let mut traces = Vec::new();
    let mut observation_batches = Vec::new();
    scheduler.submit(blocked).await.unwrap();
    scheduler.submit(runnable).await.unwrap();

    let source = CapacityAvailabilitySource::ActiveSequenceSlots;
    let availability0 = [CapacityAvailabilityEpoch::new(source, 1).unwrap()];
    let wake0 = AdmissionWakeEpochs::new(NonZeroU64::new(29).unwrap(), 0, 0, 0);
    let admitted = scheduler
        .next_batch_with_dynamic_admission(
            BatchHint::simple(2),
            AdmissionWakeSnapshot::new(wake0, &availability0),
            &mut |request| {
                AdmissionProbeOutcome::Admitted(ExecutorPrefillAdmissionReceipt {
                    request_id: request.id.clone(),
                })
            },
        )
        .unwrap()
        .unwrap();
    assert_eq!(admitted.size(), 2);
    batches.push(scheduler_replay_batch(&admitted, &blocked_id, &runnable_id));
    scheduler.mark_prefill_complete(&blocked_id, 1);
    scheduler.mark_prefill_complete(&runnable_id, 1);
    traces.push(scheduler.trace_snapshot());

    let condition = CapacityWaitCondition::from_observation(29, availability0.to_vec()).unwrap();
    let deferral = AdmissionDeferral::new(DeferredAction::WaitForRelease, wake0, condition.clone());
    assert_eq!(
        scheduler
            .defer_decode_for_execution_capacity(
                std::slice::from_ref(&blocked_id),
                deferral.clone(),
                &execution_capacity_release_snapshot([&blocked_id, &runnable_id], &condition,),
            )
            .unwrap(),
        ExecutionCapacityAction::Deferred { count: 1 }
    );
    traces.push(scheduler.trace_snapshot());
    let mut observations = Vec::new();
    let bypass = scheduler
        .next_batch_with_dynamic_admission_observed(
            BatchHint::simple(2),
            AdmissionWakeSnapshot::new(wake0, &availability0),
            &mut |_| panic!("no waiting admission probe is allowed"),
            &mut |observation| observations.push(observation),
        )
        .unwrap()
        .expect("runnable decode must bypass an unchanged blocked decode");
    assert_eq!(bypass.requests.len(), 1);
    assert_eq!(bypass.requests[0].request.id, runnable_id);
    batches.push(scheduler_replay_batch(&bypass, &blocked_id, &runnable_id));
    assert!(matches!(
        observations.as_slice(),
        [ExecutorAdmissionQueueObservation::DecodeSkippedUnchanged {
            request_id,
            current_wait_sources,
            ..
        }] if request_id == &blocked_id && current_wait_sources == &availability0
    ));
    observation_batches.push(observations.clone());

    let unavailable_action = scheduler
        .defer_decode_for_execution_capacity(
            std::slice::from_ref(&runnable_id),
            deferral.clone(),
            &ExecutionCapacityReleaseSnapshot::default(),
        )
        .unwrap();
    assert!(matches!(
        unavailable_action,
        ExecutionCapacityAction::InvariantViolation {
            violation
        } if violation.class() == PressureInvariantViolationClass::NoReleasableFrontier
    ));

    let action = scheduler
        .defer_decode_for_execution_capacity(
            std::slice::from_ref(&runnable_id),
            deferral,
            &execution_capacity_release_snapshot([&blocked_id, &runnable_id], &condition),
        )
        .unwrap();
    let ExecutionCapacityAction::YieldPlanned { transaction } = action else {
        panic!("the last runnable frontier must produce a pressure yield");
    };
    assert_eq!(transaction.victim_request_id(), &runnable_id);
    assert_eq!(transaction.progress_owner_id(), &blocked_id);
    let armed = scheduler
        .arm_execution_capacity_yield(&transaction)
        .unwrap();
    let completion = scheduler
        .complete_execution_capacity_yield(&transaction, 1, Some(0))
        .unwrap();
    let released = completion.release_transition_ordinal();
    let resumable = completion
        .resumable_transition_ordinal()
        .expect("live progress owner must become resumable");
    assert!(completion.victim_requeued());
    assert!(completion.progress_owner_resumable());
    assert!(completion.closed_transition_ordinal().is_none());
    assert!(transaction.planned_ordinal() < armed);
    assert!(armed < released);
    assert!(released < resumable);
    assert_eq!(
        scheduler
            .trace_snapshot()
            .execution_capacity_blocked_decode_len,
        1
    );
    assert_eq!(
        scheduler.trace_phase(&runnable_id),
        Some(RequestPhase::Waiting)
    );
    assert!(scheduler
        .passive_capacity_wait_condition()
        .unwrap()
        .is_some());
    traces.push(scheduler.trace_snapshot());

    let availability1 = [CapacityAvailabilityEpoch::new(source, 2).unwrap()];
    let released = AdmissionWakeEpochs::new(NonZeroU64::new(29).unwrap(), 2, 0, 0);
    observations.clear();
    let resumed = scheduler
        .next_batch_with_dynamic_admission_observed(
            BatchHint::simple(2),
            AdmissionWakeSnapshot::new(released, &availability1),
            &mut |_| panic!("decode resume does not probe waiting admission"),
            &mut |observation| observations.push(observation),
        )
        .unwrap()
        .expect("relevant source change must resume the selected progress owner");
    assert_eq!(resumed.requests.len(), 1);
    assert_eq!(resumed.requests[0].request.id, blocked_id);
    batches.push(scheduler_replay_batch(&resumed, &blocked_id, &runnable_id));
    let resumed_ids = observations
        .iter()
        .filter_map(|observation| match observation {
            ExecutorAdmissionQueueObservation::DecodeResumed {
                request_id,
                current_wait_sources,
                exact_source_changed: true,
                policy_epoch_changed: false,
                ..
            } if current_wait_sources == &availability1 => Some(request_id.clone()),
            _ => None,
        })
        .collect::<HashSet<_>>();
    assert_eq!(resumed_ids, HashSet::from([blocked_id.clone()]));
    observation_batches.push(observations.clone());
    assert_eq!(
        scheduler
            .trace_snapshot()
            .execution_capacity_blocked_decode_len,
        0
    );

    scheduler.update_decode_progress(&blocked_id, 1);
    observations.clear();
    let owner_only = scheduler
        .next_batch_with_dynamic_admission_observed(
            BatchHint::simple(2),
            AdmissionWakeSnapshot::new(released, &availability1),
            &mut |_| panic!("owner token progress must not probe a held victim"),
            &mut |observation| observations.push(observation),
        )
        .unwrap()
        .expect("progress owner must continue while the victim remains held");
    assert_eq!(owner_only.requests.len(), 1);
    assert_eq!(owner_only.requests[0].request.id, blocked_id);
    batches.push(scheduler_replay_batch(
        &owner_only,
        &blocked_id,
        &runnable_id,
    ));
    assert!(!observations.iter().any(|observation| matches!(
        observation,
        ExecutorAdmissionQueueObservation::PressureHoldReleased {
            request_id,
            ..
        } if request_id == &runnable_id
    )));
    observation_batches.push(observations.clone());
    assert_eq!(scheduler.trace_snapshot().pressure_active_episodes, 1);
    traces.push(scheduler.trace_snapshot());

    let availability2 = [CapacityAvailabilityEpoch::new(source, 3).unwrap()];
    let wake2 = AdmissionWakeEpochs::new(NonZeroU64::new(29).unwrap(), 3, 0, 0);
    let owner_pressure =
        CapacityWaitCondition::from_observation(29, availability2.to_vec()).unwrap();
    let owner_deferral = AdmissionDeferral::new(
        DeferredAction::WaitForRelease,
        wake2,
        owner_pressure.clone(),
    );
    let owner_action = scheduler
        .defer_decode_for_execution_capacity(
            std::slice::from_ref(&blocked_id),
            owner_deferral,
            &execution_capacity_release_snapshot([&blocked_id], &owner_pressure),
        )
        .unwrap();
    let ExecutionCapacityAction::YieldPlanned {
        transaction: owner_transaction,
    } = owner_action
    else {
        panic!("the progressed owner must rotate at renewed pressure");
    };
    assert_eq!(owner_transaction.kind(), PressureYieldKind::PeerHandoff);
    assert_eq!(owner_transaction.progress_owner_id(), &runnable_id);
    assert_eq!(owner_transaction.victim_request_id(), &blocked_id);
    assert_eq!(
        owner_transaction.rotated_from_progress_owner_id(),
        Some(&blocked_id)
    );
    assert!(owner_transaction
        .rotated_from_progress_current()
        .is_some_and(
            |current| current > owner_transaction.rotated_from_progress_baseline().unwrap()
        ));
    scheduler
        .arm_execution_capacity_yield(&owner_transaction)
        .unwrap();
    let owner_completion = scheduler
        .complete_execution_capacity_yield(&owner_transaction, 1, Some(0))
        .unwrap();
    assert_eq!(
        owner_completion.disposition(),
        ExecutionCapacityYieldDisposition::ProgressOwnerAdmissionPending
    );
    assert!(owner_completion
        .owner_admission_pending_transition_ordinal()
        .is_some());
    assert!(owner_completion.closed_transition_ordinal().is_none());
    assert_eq!(scheduler.trace_snapshot().waiting_queue_len, 2);

    let mut owner_recompute_probes = Vec::new();
    let rotated_owner = scheduler
        .next_batch_with_dynamic_admission(
            BatchHint::simple(2),
            AdmissionWakeSnapshot::new(wake2, &availability2),
            &mut |request| {
                owner_recompute_probes.push(request.id.clone());
                AdmissionProbeOutcome::Admitted(ExecutorPrefillAdmissionReceipt {
                    request_id: request.id.clone(),
                })
            },
        )
        .unwrap()
        .expect("the oldest held peer must be the only admission-eligible recompute");
    assert_eq!(owner_recompute_probes, vec![runnable_id.clone()]);
    assert_eq!(rotated_owner.requests.len(), 1);
    assert_eq!(rotated_owner.requests[0].request.id, runnable_id);
    batches.push(scheduler_replay_batch(
        &rotated_owner,
        &blocked_id,
        &runnable_id,
    ));
    assert!(matches!(
        scheduler
            .pressure_coordinator
            .lock()
            .hold_status(&blocked_id),
        PressureHoldStatus::Held { .. }
    ));
    let journal = scheduler.pressure_transition_journal();
    let admission_pending = journal
        .iter()
        .find(|event| event.kind() == PressureTransitionKind::OwnerAdmissionPending)
        .expect("owner rotation must publish admission-pending state");
    let owner_admitted = journal
        .iter()
        .find(|event| event.kind() == PressureTransitionKind::OwnerAdmitted)
        .expect("typed admission receipt must commit owner admission");
    assert!(admission_pending.ordinal() < owner_admitted.ordinal());
    scheduler.mark_prefill_complete(&runnable_id, 1);

    let response = InferenceResponse {
        request_id: runnable_id.clone(),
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
        .complete(runnable_id.clone(), &response)
        .await
        .unwrap();

    observations.clear();
    let callback_order = std::cell::RefCell::new(Vec::new());
    let admitted = scheduler
        .next_batch_with_dynamic_admission_observed(
            BatchHint::simple(2),
            AdmissionWakeSnapshot::new(wake2, &availability2),
            &mut |request| {
                callback_order.borrow_mut().push("admission_probe");
                AdmissionProbeOutcome::Admitted(ExecutorPrefillAdmissionReceipt {
                    request_id: request.id.clone(),
                })
            },
            &mut |observation| {
                if matches!(
                    observation,
                    ExecutorAdmissionQueueObservation::PressureHoldReleased { .. }
                ) {
                    callback_order.borrow_mut().push("pressure_hold_released");
                }
                observations.push(observation);
            },
        )
        .unwrap()
        .expect("rotated owner terminal release must admit the prior owner");
    assert_eq!(
        callback_order.into_inner(),
        vec!["pressure_hold_released", "admission_probe"],
        "the trace capture boundary must observe causal hold release before re-admission"
    );
    assert_eq!(admitted.requests.len(), 1);
    assert_eq!(admitted.requests[0].request.id, blocked_id);
    batches.push(scheduler_replay_batch(&admitted, &blocked_id, &runnable_id));
    assert!(observations.iter().any(|observation| matches!(
        observation,
        ExecutorAdmissionQueueObservation::PressureHoldReleased {
            request_id,
            progress_owner_id,
            reason: PressureHoldReleaseReason::OwnerTerminal,
            ..
        } if request_id == &blocked_id && progress_owner_id == &runnable_id
    )));
    observation_batches.push(observations.clone());
    let journal = scheduler.pressure_transition_journal();
    assert!(journal
        .windows(2)
        .all(|pair| pair[0].ordinal() < pair[1].ordinal()));
    let final_trace = scheduler.trace_snapshot();
    assert_eq!(final_trace.pressure_active_episodes, 0);
    assert_eq!(final_trace.pressure_dropped_journal_entries, 0);
    traces.push(final_trace);
    SchedulerReplayProjection {
        batches,
        traces,
        observations: observation_batches,
        journal,
    }
}

#[tokio::test]
async fn cross_phase_pressure_yield_rotates_progressed_owner_to_oldest_held_peer() {
    let projection = collect_cross_phase_pressure_replay().await;
    assert_eq!(projection.batches.len(), 6);
    assert!(!projection.journal.is_empty());
}

#[tokio::test]
async fn cross_phase_scheduler_is_deterministic() {
    let expected = collect_cross_phase_pressure_replay().await;
    assert_eq!(collect_cross_phase_pressure_replay().await, expected);
}
