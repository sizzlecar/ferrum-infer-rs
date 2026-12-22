//! Real FIFO, Output and cancellation handling around a controlled initializer.
use super::*;

#[derive(Clone, Copy)]
pub(super) enum Offer {
    Accept,
    Decline,
    InvalidMetadata,
    Fatal,
}

impl Cohorted {
    pub(super) fn late_offer(&self) -> Option<Offer> {
        match self.mode {
            Mode::Late(offer) => Some(offer),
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
    for offer in [Offer::Accept, Offer::Decline] {
        let (service, boundary, _, runtime, control) = start_cohort(Mode::Late(offer));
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
        let width = if matches!(offer, Offer::Accept) { 2 } else { 1 };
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
