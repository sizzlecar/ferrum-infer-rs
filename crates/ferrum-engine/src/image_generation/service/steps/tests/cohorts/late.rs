//! Real FIFO, Output and cancellation handling around a controlled initializer.
use super::*;

#[derive(Clone, Copy)]
pub(super) enum Offer {
    Accept,
    LimitToPair,
    Decline,
    InvalidMetadata,
    Fatal,
}

impl Cohorted {
    pub(super) fn late_offer(&self) -> Option<Offer> {
        match self.mode {
            Mode::Late(offer) => Some(offer),
            Mode::ExclusiveHandoff(_) => Some(Offer::Accept),
            Mode::Staging(_) if self.control.state.lock().unwrap().hold_after_cutoff => {
                Some(Offer::Accept)
            }
            _ => None,
        }
    }
}

// A submission does not wake an unrelated native wait. Deliver the
// initializer's own notification after the new FIFO head has arrived.
async fn next_boundary(control: &Control) -> Waker {
    control.wait(|s| s.wake.is_some()).await;
    control.state.lock().unwrap().wake.take().unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn late_member_yields_only_exclusive_work_to_a_running_original_pair() {
    for (pair, cancel) in [(true, false), (true, true), (false, false)] {
        let (service, boundary, trace, runtime, control) = start_cohort_with_capacity(
            Mode::ExclusiveHandoff(&[1.0, 0.875, 0.75, 0.5, 0.375, 0.125]),
            0,
            ImageBatchPolicy::Auto,
            Some(3),
        );
        let _release = Release(control.clone());
        let _steps = ReleaseOnDrop(boundary.clone());
        boundary.state.lock().unwrap().single_step = true;
        let first = service.try_submit(request(1)).unwrap();
        control.wait(|s| s.metadata_entered).await;
        let second = pair.then(|| service.try_submit(request(2)).unwrap());
        control.metadata();
        let wake = next_boundary(&control).await;
        let late = service.try_submit(request(3)).unwrap();
        wake.wake();
        control.wait(|s| s.late_offers.len() == 1).await;
        control.finish();

        // At the fifth real forward all recipes can have run, and neither
        // original has finished. Only the late device launch must yield.
        boundary.release(4);
        boundary.wait(5).await;
        let (recipes, started) = {
            let s = control.state.lock().unwrap();
            (
                s.events
                    .iter()
                    .filter(|&&event| event == "recipe prepared")
                    .count(),
                s.initialized.iter().any(|&(seed, _)| seed == 3),
            )
        };
        assert_eq!(recipes, 2 + usize::from(pair));
        assert_eq!(started, !pair);
        if cancel {
            late.cancel();
        }
        boundary.state.lock().unwrap().single_step = false;
        boundary.release(5);
        assert_eq!(first.wait().await.unwrap().receipt.seed, 1);
        if let Some(second) = second {
            assert_eq!(second.wait().await.unwrap().receipt.seed, 2);
        }
        if cancel {
            assert_eq!(
                late.wait().await.err().unwrap().kind(),
                ImageServiceErrorKind::Cancelled
            );
        } else {
            assert_eq!(late.wait().await.unwrap().receipt.seed, 3);
        }
        finish(&service, &runtime).await;
        let s = control.state.lock().unwrap();
        assert_eq!(
            s.groups.iter().map(Vec::len).collect::<Vec<_>>(),
            [1 + usize::from(pair)]
        );
        let waves = trace.lock().unwrap();
        let peer = if pair { 2 } else { 3 };
        assert!(waves
            .iter()
            .any(|wave| matches!(wave.as_slice(), [(1, ..), (seed, ..)] if *seed == peer)));
        if cancel {
            assert_eq!(s.cancelled_initializations, [(3, 5)]);
        } else if pair {
            let last_original = waves
                .iter()
                .rposition(|wave| wave.iter().any(|lane| lane.0 != 3))
                .unwrap();
            assert_eq!(s.initialized.last(), Some(&(3, last_original + 1)));
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn late_members_preserve_order_at_successive_boundaries_and_cancel_independently() {
    for withdrawn in [
        [true, false, false, false],
        [false, true, false, false],
        [false, false, true, false],
        [false, false, false, true],
        [true, false, true, false],
        [true; 4],
    ] {
        cancel_after_successive_appends(withdrawn).await;
    }
}

async fn cancel_after_successive_appends(withdrawn: [bool; 4]) {
    let (service, boundary, _, runtime, control) = start_cohort_with_capacity(
        Mode::Late(Offer::Accept),
        0,
        ImageBatchPolicy::Auto,
        Some(4),
    );
    let _release = Release(control.clone());
    let _steps = ReleaseOnDrop(boundary.clone());
    boundary.state.lock().unwrap().all = true;
    control.metadata();
    let first = service.try_submit(request(1)).unwrap();
    let wake = next_boundary(&control).await;
    let jobs = [
        first,
        service.try_submit(request(2)).unwrap(),
        service.try_submit(request(3)).unwrap(),
        service.try_submit(request(4)).unwrap(),
    ];
    let expected: Vec<_> = jobs
        .iter()
        .zip(withdrawn)
        .map(|(job, cancelled)| (job.correlation().request_id, cancelled))
        .collect();
    wake.wake();
    // A capacity notification can wake the same owner again without a
    // membership change. Compare the actual append boundaries, not polls.
    tokio::time::timeout(Duration::from_secs(15), async {
        loop {
            let wake = next_boundary(&control).await;
            let full = control
                .state
                .lock()
                .unwrap()
                .snapshots
                .last()
                .unwrap()
                .len()
                == 4;
            if full {
                for (job, cancel) in jobs.iter().zip(withdrawn) {
                    if cancel {
                        job.cancel();
                    }
                }
            }
            wake.wake();
            if full {
                break;
            }
        }
    })
    .await
    .expect("expected the owner to accept all three late arrivals");
    // An in-flight poll may have sampled the members before cancellation.
    // Keep the owner paused until it observes every withdrawal together.
    control
        .wait(|s| s.snapshots.last() == Some(&expected))
        .await;
    control.finish();
    for (index, job) in jobs.into_iter().enumerate() {
        let result = tokio::time::timeout(Duration::from_secs(15), job.wait())
            .await
            .expect("each owner must retire even when every member withdrew");
        if withdrawn[index] {
            assert_eq!(
                result.err().unwrap().kind(),
                ImageServiceErrorKind::Cancelled
            );
        } else {
            assert_eq!(result.unwrap().receipt.seed, index as u64 + 1);
        }
    }
    finish(&service, &runtime).await;
    // The fixture publishes in reverse order. Verify the live snapshot by
    // original ID as well as each individual response after retirement.
    let last = control.state.lock().unwrap().snapshots.last().cloned();
    assert_eq!(last.as_ref(), Some(&expected));
    let s = control.state.lock().unwrap();
    assert!(!s.live);
    assert_eq!(s.groups.len(), 1);
    assert_eq!(s.drops, 1);
    assert_eq!(s.metadata_turns, [1, 2, 3, 4]);
    assert_eq!(s.late_offers.len(), 3);
    for (index, &(before, _)) in s.late_offers.iter().enumerate() {
        let prior = &s.snapshots[before - 1];
        let after = &s.snapshots[before];
        assert_eq!(prior.len(), index + 1);
        assert_eq!(after.len(), prior.len() + 1);
        assert!(after.starts_with(prior));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn late_member_arriving_after_the_staged_cutoff_before_begin_joins_the_first_wave() {
    let (service, boundary, _, runtime, control) =
        start_cohort(Mode::Staging(staging::Behavior::Accept(1)));
    let _release = Release(control.clone());
    let _steps = ReleaseOnDrop(boundary.clone());
    boundary.state.lock().unwrap().all = true;
    control.state.lock().unwrap().hold_after_cutoff = true;
    control.metadata();
    let first = service.try_submit(request(1)).unwrap();
    // The staged prefix has been selected. Begin has not received it yet.
    control.wait(|s| s.metadata_entered).await;
    let second = service.try_submit(request(2)).unwrap();
    control.metadata();
    control.wait(|s| s.wake.is_some()).await;
    {
        let s = control.state.lock().unwrap();
        assert_eq!(s.groups[0].len(), 1);
        assert_eq!(s.late_offers.len(), 1);
        assert_eq!(s.snapshots[0].len(), 2);
        assert_eq!(s.snapshots[0][0].0, s.groups[0][0].0);
    }
    control.finish();
    assert_eq!(first.wait().await.unwrap().receipt.seed, 1);
    assert_eq!(second.wait().await.unwrap().receipt.seed, 2);
    finish(&service, &runtime).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn late_member_is_offered_once_and_decline_restores_the_fifo_preparation_and_credit() {
    for offer in [Offer::Accept, Offer::LimitToPair, Offer::Decline] {
        // The second member can reduce a wider owner's remaining capacity.
        let capacity = if matches!(offer, Offer::LimitToPair) {
            4
        } else {
            2
        };
        let (service, boundary, _, runtime, control) = start_cohort_with_capacity(
            Mode::Late(offer),
            0,
            ImageBatchPolicy::Auto,
            Some(capacity),
        );
        let _release = Release(control.clone());
        let _steps = ReleaseOnDrop(boundary.clone());
        boundary.state.lock().unwrap().all = true;
        let host = service.host_account().clone();
        let gate = Arc::new(HostOutputGate {
            host: host.clone(),
            logical: 16,
        });
        let bytes = gate.host_output_bytes(&host);
        let first = service
            .try_submit_with_output(request(1), gate.clone())
            .unwrap();
        let wake = next_boundary(&control).await;
        let second = service.try_submit_with_output(request(2), gate).unwrap();
        wake.wake();
        control.wait(|s| s.metadata_turns == [1, 2]).await;
        let third = service.try_submit(request(3)).unwrap();
        control.metadata();
        control
            .wait(|s| {
                s.late_offers
                    .first()
                    .is_some_and(|&(before, _)| s.snapshots.len() > before)
            })
            .await;
        let width = if matches!(offer, Offer::Decline) {
            1
        } else {
            2
        };
        {
            let s = control.state.lock().unwrap();
            let (before, credit) = s.late_offers[0];
            assert_eq!(credit, bytes);
            assert_eq!(s.snapshots[before].len(), width);
            assert_eq!(s.snapshots[before][0], s.snapshots[0][0]);
            assert_eq!(s.metadata_turns, [1, 2]);
        }
        assert_eq!(
            host.usage()
                .unwrap()
                .class_committed_bytes(HostMemoryClass::Output),
            width * bytes
        );
        control.finish();
        for (job, seed) in [(first, 1), (second, 2)] {
            let (output, _lease) = job.wait_with_output().await.unwrap();
            assert_eq!(output.receipt.seed, seed);
        }
        assert_eq!(third.wait().await.unwrap().receipt.seed, 3);
        {
            let s = control.state.lock().unwrap();
            assert_eq!(s.late_offers.len(), 1);
            assert_eq!(s.metadata_turns, [1, 2, 3]);
            assert_eq!(s.groups[1][0].1, if width == 2 { 3 } else { 2 });
        }
        finish(&service, &runtime).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn late_member_invalid_metadata_is_rejected_once_while_the_head_is_live() {
    let (service, boundary, _, runtime, control) = start_cohort(Mode::Late(Offer::InvalidMetadata));
    let _release = Release(control.clone());
    let _steps = ReleaseOnDrop(boundary.clone());
    boundary.state.lock().unwrap().all = true;
    let first = service.try_submit(request(1)).unwrap();
    let wake = next_boundary(&control).await;
    let second = service.try_submit(request(2)).unwrap();
    control.metadata();
    wake.wake();
    let error = tokio::time::timeout(Duration::from_secs(15), second.wait())
        .await
        .expect("invalid metadata must not wait for the original owner to retire")
        .err()
        .unwrap();
    assert_eq!(error.kind(), ImageServiceErrorKind::InvalidRequest);
    control.wait(|s| s.wake.is_some()).await;
    assert_eq!(service.snapshot().preparing_requests, 1);
    {
        let s = control.state.lock().unwrap();
        assert!(s.live);
        assert!(s.late_offers.is_empty());
        assert_eq!(s.snapshots.last().unwrap(), &s.snapshots[0]);
    }
    control.finish();
    assert_eq!(first.wait().await.unwrap().receipt.seed, 1);
    finish(&service, &runtime).await;
    assert_eq!(control.state.lock().unwrap().metadata_turns, [1, 2]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unadmitted_late_member_cancels_before_the_shared_owner_retires() {
    #[derive(Clone, Copy)]
    enum CancelDuring {
        Metadata,
        Visual,
        AfterDecline,
    }
    use CancelDuring::*;
    for phase in [Metadata, Visual, AfterDecline] {
        let offer = if matches!(phase, Visual) {
            Offer::Accept
        } else {
            Offer::Decline
        };
        let (service, boundary, _, runtime, control) = start_cohort(Mode::Late(offer));
        let _release = Release(control.clone());
        let _steps = ReleaseOnDrop(boundary.clone());
        boundary.state.lock().unwrap().all = true;
        let first = service.try_submit(request(1)).unwrap();
        let wake = next_boundary(&control).await;
        let before = service.snapshot();
        let second = service.try_submit(request(2)).unwrap();
        wake.wake();
        control.wait(|s| s.metadata_turns == [1, 2]).await;
        match phase {
            Metadata => {
                second.cancel();
                control.metadata();
            }
            Visual => {
                control.state.lock().unwrap().hold_visual = true;
                control.metadata();
                control.wait(|s| s.events.contains(&"visual")).await;
                second.cancel();
                control.complete_visual();
            }
            AfterDecline => {
                control.metadata();
                control
                    .wait(|s| !s.late_offers.is_empty() && s.wake.is_some())
                    .await;
                second.cancel();
            }
        }
        // Keep the original owner paused. Only the withdrawn job can finish.
        let error = tokio::time::timeout(Duration::from_secs(15), second.wait())
            .await
            .expect("a declined candidate owns no shared execution")
            .err()
            .unwrap();
        assert_eq!(error.kind(), ImageServiceErrorKind::Cancelled);
        let remaining = service.snapshot();
        assert_eq!(remaining.pending_requests, before.pending_requests);
        assert_eq!(remaining.pending_bytes, before.pending_bytes);
        assert_eq!(remaining.preparing_requests, before.preparing_requests);
        {
            let s = control.state.lock().unwrap();
            assert_eq!(
                s.late_offers.len(),
                usize::from(matches!(phase, AfterDecline))
            );
            assert!(s.snapshots.iter().all(|members| members.len() == 1));
        }
        control.finish();
        assert_eq!(first.wait().await.unwrap().receipt.seed, 1);
        finish(&service, &runtime).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn late_member_withdrawal_during_metadata_never_enters_the_owner() {
    for closing in [false, true] {
        let (service, boundary, _, runtime, control) = start_cohort(Mode::Late(Offer::Accept));
        let _release = Release(control.clone());
        let _steps = ReleaseOnDrop(boundary.clone());
        boundary.state.lock().unwrap().all = true;
        let first = service.try_submit(request(1)).unwrap();
        let wake = next_boundary(&control).await;
        let second = service.try_submit(request(2)).unwrap();
        wake.wake();
        control.wait(|s| s.metadata_turns == [1, 2]).await;
        let mut shutdown = closing.then(|| Box::pin(service.shutdown()));
        if let Some(shutdown) = &mut shutdown {
            assert!(futures::poll!(shutdown.as_mut()).is_pending());
        } else {
            second.cancel();
        }
        control.metadata();
        control.finish();
        if let Some(shutdown) = shutdown {
            for job in [first, second] {
                assert_eq!(
                    job.wait().await.err().unwrap().kind(),
                    ImageServiceErrorKind::Shutdown
                );
            }
            let retired = shutdown.await.unwrap();
            assert!(!retired.has_failure());
            drop(retired);
            assert_eq!(service.host_account().usage().unwrap().committed_bytes(), 0);
        } else {
            assert_eq!(first.wait().await.unwrap().receipt.seed, 1);
            assert_eq!(
                second.wait().await.err().unwrap().kind(),
                ImageServiceErrorKind::Cancelled
            );
            finish(&service, &runtime).await;
        }
        let state = control.state.lock().unwrap();
        assert!(state.late_offers.is_empty());
        assert!(state.snapshots.iter().all(|members| members.len() == 1));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn late_member_fatal_retains_both_output_credits_and_live_phase() {
    let (service, boundary, _, _, control) = start_cohort(Mode::Late(Offer::Fatal));
    let _release = Release(control.clone());
    let _steps = ReleaseOnDrop(boundary.clone());
    let host = service.host_account().clone();
    let gate = Arc::new(HostOutputGate {
        host: host.clone(),
        logical: 16,
    });
    let bytes = gate.host_output_bytes(&host);
    let first = service
        .try_submit_with_output(request(1), gate.clone())
        .unwrap();
    let wake = next_boundary(&control).await;
    let second = service.try_submit_with_output(request(2), gate).unwrap();
    wake.wake();
    control.metadata();
    for job in [first, second] {
        assert_eq!(
            job.wait().await.err().unwrap().kind(),
            ImageServiceErrorKind::Generation
        );
    }
    let retired = service.shutdown().await.unwrap();
    assert!(retired.has_failure());
    assert_eq!(control.state.lock().unwrap().drops, 0);
    assert_eq!(
        host.usage()
            .unwrap()
            .class_committed_bytes(HostMemoryClass::Output),
        2 * bytes
    );
    // The fixture has no outstanding native submissions.
    drop(retired.into_parts());
    assert_eq!(control.state.lock().unwrap().drops, 1);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}
