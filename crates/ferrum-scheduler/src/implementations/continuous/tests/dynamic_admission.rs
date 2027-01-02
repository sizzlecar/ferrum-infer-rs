use super::*;

#[tokio::test]
async fn typed_dynamic_admission_defers_without_blocking_decode_or_smaller_work() {
    use ferrum_runtime::{
        CapacityAvailabilityEpoch, CapacityAvailabilitySource, CapacityWaitCondition,
        DeferredAction,
    };
    use std::num::NonZeroU64;

    let mut config = SchedulerConfig::default();
    config.max_running_requests = 2;
    let scheduler = ContinuousBatchScheduler::new(config);
    let large = create_test_request_with_prompt_tokens(Priority::Normal, 512);
    let large_id = large.id.clone();
    let small = create_test_request_with_prompt_tokens(Priority::Normal, 8);
    let small_id = small.id.clone();
    scheduler.submit(large).await.unwrap();
    scheduler.submit(small).await.unwrap();

    let wake0 = AdmissionWakeEpochs::new(NonZeroU64::new(19).unwrap(), 0, 0, 0);
    let availability0 =
        [
            CapacityAvailabilityEpoch::new(CapacityAvailabilitySource::ActiveSequenceSlots, 1)
                .unwrap(),
        ];
    let condition0 = CapacityWaitCondition::from_observation(19, availability0.to_vec()).unwrap();
    let mut first_probes = Vec::new();
    let mut first_probe = |request: &InferenceRequest| {
        first_probes.push(request.id.clone());
        if request.id == large_id {
            AdmissionProbeOutcome::Deferred(crate::vnext::AdmissionDeferral::new(
                DeferredAction::WaitForRelease,
                wake0,
                condition0.clone(),
            ))
        } else {
            AdmissionProbeOutcome::Admitted(ExecutorPrefillAdmissionReceipt {
                request_id: request.id.clone(),
            })
        }
    };
    let first = scheduler
        .next_batch_with_dynamic_admission(
            BatchHint::simple(2),
            AdmissionWakeSnapshot::new(wake0, &availability0),
            &mut first_probe,
        )
        .unwrap()
        .unwrap();
    assert_eq!(first_probes, vec![large_id.clone(), small_id.clone()]);
    assert_eq!(first.requests.len(), 1);
    assert_eq!(first.requests[0].request.id, small_id);
    assert_eq!(
        scheduler.trace_phase(&large_id),
        Some(RequestPhase::Waiting)
    );

    scheduler.mark_prefill_complete(&small_id, 8);
    let mut unchanged_probe_count = 0;
    let mut unchanged_probe = |request: &InferenceRequest| {
        unchanged_probe_count += 1;
        AdmissionProbeOutcome::Admitted(ExecutorPrefillAdmissionReceipt {
            request_id: request.id.clone(),
        })
    };
    let mut observations = Vec::new();
    let unchanged = scheduler
        .next_batch_with_dynamic_admission_observed(
            BatchHint::simple(2),
            AdmissionWakeSnapshot::new(wake0, &availability0),
            &mut unchanged_probe,
            &mut |observation| observations.push(observation),
        )
        .unwrap()
        .unwrap();
    assert_eq!(unchanged_probe_count, 0);
    assert_eq!(unchanged.requests.len(), 1);
    assert_eq!(unchanged.requests[0].request.id, small_id);
    assert!(matches!(
        observations.as_slice(),
        [ExecutorAdmissionQueueObservation::SkippedUnchanged {
            request_id,
            deferral,
            current,
            ..
        }] if request_id == &large_id
            && deferral.observed() == wake0
            && *current == wake0
    ));

    let wake1 = AdmissionWakeEpochs::new(NonZeroU64::new(19).unwrap(), 1, 0, 0);
    let availability1 =
        [
            CapacityAvailabilityEpoch::new(CapacityAvailabilitySource::ActiveSequenceSlots, 2)
                .unwrap(),
        ];
    let mut released_probe_count = 0;
    let mut released_probe = |request: &InferenceRequest| {
        released_probe_count += 1;
        AdmissionProbeOutcome::Admitted(ExecutorPrefillAdmissionReceipt {
            request_id: request.id.clone(),
        })
    };
    let released = scheduler
        .next_batch_with_dynamic_admission(
            BatchHint::simple(2),
            AdmissionWakeSnapshot::new(wake1, &availability1),
            &mut released_probe,
        )
        .unwrap()
        .unwrap();
    assert_eq!(released_probe_count, 1);
    assert_eq!(released.requests.len(), 2);
    assert!(released
        .requests
        .iter()
        .any(|request| request.request.id == large_id));
    let trace = scheduler.trace_snapshot();
    assert_eq!(trace.legacy_waiting_admission_ticks, 0);
    assert_eq!(trace.dynamic_admission_probes, 3);
    assert_eq!(trace.dynamic_admission_skipped_unchanged, 1);
    assert_eq!(trace.dynamic_admission_deferred, 1);
}

#[tokio::test]
async fn typed_wait_for_release_does_not_make_prefill_first_starve_decode() {
    use ferrum_runtime::{
        CapacityAvailabilityEpoch, CapacityAvailabilitySource, CapacityWaitCondition,
        DeferredAction,
    };
    use std::num::NonZeroU64;

    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        max_running_requests: 4,
        prefill_first_until_active: Some(4),
        ..SchedulerConfig::default()
    });
    let blocked = create_test_request(Priority::Normal);
    let blocked_id = blocked.id.clone();
    let runnable = create_test_request(Priority::Normal);
    let runnable_id = runnable.id.clone();
    scheduler.submit(blocked).await.unwrap();
    scheduler.submit(runnable).await.unwrap();

    let wake = AdmissionWakeEpochs::new(NonZeroU64::new(23).unwrap(), 7, 11, 0);
    let availability =
        [
            CapacityAvailabilityEpoch::new(CapacityAvailabilitySource::ActiveSequenceSlots, 19)
                .unwrap(),
        ];
    let condition = CapacityWaitCondition::from_observation(23, availability.to_vec()).unwrap();
    let first = scheduler
        .next_batch_with_dynamic_admission(
            BatchHint::simple(4),
            AdmissionWakeSnapshot::new(wake, &availability),
            &mut |request| {
                if request.id == blocked_id {
                    AdmissionProbeOutcome::Deferred(crate::vnext::AdmissionDeferral::new(
                        DeferredAction::WaitForRelease,
                        wake,
                        condition.clone(),
                    ))
                } else {
                    AdmissionProbeOutcome::Admitted(ExecutorPrefillAdmissionReceipt {
                        request_id: request.id.clone(),
                    })
                }
            },
        )
        .unwrap()
        .unwrap();
    assert_eq!(first.requests.len(), 1);
    assert_eq!(first.requests[0].request.id, runnable_id);
    scheduler.mark_prefill_complete(&runnable_id, 1);

    let mut probes = 0;
    let mut observations = Vec::new();
    let unchanged = scheduler
        .next_batch_with_dynamic_admission_observed(
            BatchHint::simple(4),
            AdmissionWakeSnapshot::new(wake, &availability),
            &mut |request| {
                probes += 1;
                AdmissionProbeOutcome::Admitted(ExecutorPrefillAdmissionReceipt {
                    request_id: request.id.clone(),
                })
            },
            &mut |observation| observations.push(observation),
        )
        .unwrap()
        .expect("unchanged capacity wait must not suppress runnable decode work");

    assert_eq!(probes, 0);
    assert_eq!(unchanged.requests.len(), 1);
    assert_eq!(unchanged.requests[0].request.id, runnable_id);
    assert_eq!(unchanged.requests[0].tokens_to_process, Some(1));
    assert!(matches!(
        observations.as_slice(),
        [ExecutorAdmissionQueueObservation::SkippedUnchanged {
            request_id,
            current,
            ..
        }] if request_id == &blocked_id && *current == wake
    ));

    let released_wake = AdmissionWakeEpochs::new(NonZeroU64::new(23).unwrap(), 8, 11, 0);
    let released_availability =
        [
            CapacityAvailabilityEpoch::new(CapacityAvailabilitySource::ActiveSequenceSlots, 20)
                .unwrap(),
        ];
    let mut released_probes = 0;
    let after_release = scheduler
        .next_batch_with_dynamic_admission(
            BatchHint::simple(4),
            AdmissionWakeSnapshot::new(released_wake, &released_availability),
            &mut |request| {
                released_probes += 1;
                assert_eq!(request.id, blocked_id);
                AdmissionProbeOutcome::Admitted(ExecutorPrefillAdmissionReceipt {
                    request_id: request.id.clone(),
                })
            },
        )
        .unwrap()
        .expect("released prefill and survivor decode should both remain runnable");

    assert_eq!(released_probes, 1);
    assert!(after_release.requests.iter().any(|request| {
        request.request.id == runnable_id && request.tokens_to_process == Some(1)
    }));
    assert!(after_release
        .requests
        .iter()
        .any(|request| request.request.id == blocked_id));
}
