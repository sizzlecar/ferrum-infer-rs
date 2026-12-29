//! Reacquiring a Host-backed response can also depend on an independent
//! session signal. The original sender must survive even when the retry waits.
use super::*;

struct SessionGate {
    host: HostOutputGate,
    first: AtomicBool,
    reject: bool,
    waiting: tokio::sync::Notify,
    enabled: AtomicBool,
    subscription: Mutex<std::sync::Weak<Waker>>,
}

impl ImageOutputGate for SessionGate {
    fn host_output_bytes(&self, host: &HostMemoryAccount) -> usize {
        self.host.host_output_bytes(host)
    }

    fn try_acquire(&self) -> Result<Option<ImageOutputLease>, ImageOutputGateError> {
        if self.first.swap(false, Ordering::AcqRel) || self.enabled.load(Ordering::Acquire) {
            return self.host.try_acquire();
        }
        self.waiting.notify_one();
        if self.reject {
            Err(ImageOutputGateError::Failed("session closed".into()))
        } else {
            Ok(None)
        }
    }

    fn subscribe_capacity(&self, waker: Waker) -> ImageOutputLease {
        let subscription = Arc::new(waker);
        *self.subscription.lock().unwrap() = Arc::downgrade(&subscription);
        ImageOutputLease::new(subscription)
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn late_exclusive_handoff_lends_output_to_a_blocked_original_decoder() {
    for retry in [LateRetry::Resume, LateRetry::Cancel, LateRetry::Reject] {
        late_output_pressure(retry, false).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn both_late_handoffs_lend_output_to_a_blocked_original_decoder() {
    late_output_pressure(LateRetry::Resume, true).await;
}

#[derive(Clone, Copy)]
enum LateRetry {
    Resume,
    Cancel,
    Reject,
}

async fn late_output_pressure(retry: LateRetry, two_late: bool) {
    let (service, boundary, _, runtime, control) = start_cohort_with_capacity(
        Mode::ExclusiveHandoff(&[1.0, 0.875, 0.75, 0.5, 0.375, 0.125]),
        0,
        ImageBatchPolicy::Auto,
        Some(if two_late { 4 } else { 3 }),
    );
    let _release = Release(control.clone());
    let _steps = ReleaseOnDrop(boundary.clone());
    boundary.state.lock().unwrap().all = true;
    control.state.lock().unwrap().competing_output = true;
    // The 256 KiB pool fits every response. Either 128 KiB stage fits with
    // one response, but even two 72 KiB responses leave too little room.
    let host = service.host_account().clone();
    let output = || HostOutputGate {
        host: host.clone(),
        logical: if two_late { 72 } else { 80 } * 1024,
    };
    let gate = Arc::new(SessionGate {
        host: output(),
        first: AtomicBool::new(true),
        reject: matches!(retry, LateRetry::Reject),
        waiting: Default::default(),
        enabled: AtomicBool::new(false),
        subscription: Default::default(),
    });
    let first = service
        .try_submit_with_output(request(1), Arc::new(output()))
        .unwrap();
    control.wait(|s| s.metadata_entered).await;
    let second = service.try_submit(request(2)).unwrap();
    control.metadata();
    control.wait(|s| s.wake.is_some()).await;
    let wake = control.state.lock().unwrap().wake.take().unwrap();
    let late = service
        .try_submit_with_output(request(3), gate.clone())
        .unwrap();
    wake.wake();
    control.wait(|s| s.late_offers.len() == 1).await;
    let fourth = if two_late {
        // Wait for the native owner's actual three-member boundary before
        // offering the fourth request. It can prepare behind the third.
        control
            .wait(|s| s.wake.is_some() && s.snapshots.last().is_some_and(|m| m.len() == 3))
            .await;
        let wake = control.state.lock().unwrap().wake.take().unwrap();
        let job = service
            .try_submit_with_output(request(4), Arc::new(output()))
            .unwrap();
        wake.wake();
        control
            .wait(|s| s.late_offers.len() == 2 && s.snapshots.last().is_some_and(|m| m.len() == 4))
            .await;
        Some(job)
    } else {
        None
    };
    assert_eq!(groups(&control), [vec![1, 2]]);
    assert_eq!(
        host.usage()
            .unwrap()
            .class_committed_bytes(HostMemoryClass::Output),
        (2 + usize::from(two_late)) * gate.host_output_bytes(&host)
    );
    control.finish();
    tokio::time::timeout(Duration::from_secs(15), async {
        assert_eq!(first.wait_with_output().await.unwrap().0.receipt.seed, 1);
        assert_eq!(second.wait().await.unwrap().receipt.seed, 2);
        // Neither original needs the third member's session wake.
        gate.waiting.notified().await;
        assert!(control.state.lock().unwrap().downstream_waited);
        match retry {
            LateRetry::Resume => {
                let wake = gate.subscription.lock().unwrap().upgrade().unwrap();
                gate.enabled.store(true, Ordering::Release);
                wake.wake_by_ref();
                assert_eq!(late.wait_with_output().await.unwrap().0.receipt.seed, 3);
            }
            LateRetry::Cancel => {
                late.cancel();
                assert_eq!(
                    late.wait().await.err().unwrap().kind(),
                    ImageServiceErrorKind::Cancelled
                );
            }
            LateRetry::Reject => {
                let error = late.wait_with_output().await.err().unwrap();
                assert_eq!(error.kind(), ImageServiceErrorKind::Generation);
                assert!(error.to_string().contains("session closed"));
            }
        }
        if let Some(fourth) = fourth {
            assert_eq!(fourth.wait_with_output().await.unwrap().0.receipt.seed, 4);
        }
    })
    .await
    .expect("the completed originals and the pending late member must not wait on each other");
    assert!(gate.subscription.lock().unwrap().upgrade().is_none());
    finish(&service, &runtime).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn deferred_handoff_cannot_reclaim_output_ahead_of_a_finishing_gate() {
    let (service, boundary, _, runtime, control) = start_cohort_with_capacity(
        Mode::ExclusiveHandoff(&[1.0, 0.875, 0.75, 0.5, 0.375, 0.125]),
        0,
        ImageBatchPolicy::Auto,
        Some(3),
    );
    let _release = Release(control.clone());
    let _steps = ReleaseOnDrop(boundary.clone());
    boundary.state.lock().unwrap().all = true;
    {
        let mut s = control.state.lock().unwrap();
        s.competing_output = true;
        s.retain_decoder_work = true;
    }
    // Three responses fit in 256 KiB. After the first decoder borrows
    // 128 KiB, only one 72 KiB response can fit alongside its work.
    let host = service.host_account().clone();
    let output = || HostOutputGate {
        host: host.clone(),
        logical: 72 * 1024,
    };
    let gate = Arc::new(SessionGate {
        host: output(),
        first: AtomicBool::new(true),
        reject: false,
        waiting: Default::default(),
        enabled: AtomicBool::new(false),
        subscription: Default::default(),
    });
    let first = service
        .try_submit_with_output(request(1), Arc::new(output()))
        .unwrap();
    control.wait(|s| s.metadata_entered).await;
    let second = service
        .try_submit_with_output(request(2), gate.clone())
        .unwrap();
    control.metadata();
    control.wait(|s| s.wake.is_some()).await;
    let wake = control.state.lock().unwrap().wake.take().unwrap();
    let late = service
        .try_submit_with_output(request(3), Arc::new(output()))
        .unwrap();
    wake.wake();
    control.wait(|s| s.late_offers.len() == 1).await;
    assert_eq!(groups(&control), [vec![1, 2]]);
    control.finish();

    tokio::time::timeout(Duration::from_secs(15), async {
        assert_eq!(first.wait_with_output().await.unwrap().0.receipt.seed, 1);
        // Exercise the completion probes on both sides of initialization
        // while the session still blocks the second original's response.
        gate.waiting.notified().await;
        let subscription = gate.subscription.lock().unwrap().upgrade().unwrap();
        for _ in 0..2 {
            subscription.wake_by_ref();
            gate.waiting.notified().await;
        }
        assert!(control.state.lock().unwrap().pressure.is_some());
        gate.enabled.store(true, Ordering::Release);
        subscription.wake_by_ref();
        assert_eq!(second.wait_with_output().await.unwrap().0.receipt.seed, 2);
        assert_eq!(late.wait_with_output().await.unwrap().0.receipt.seed, 3);
    })
    .await
    .unwrap_or_else(|_| {
        panic!(
            "finishing gate did not resume, committed Output bytes = {}",
            host.usage()
                .unwrap()
                .class_committed_bytes(HostMemoryClass::Output)
        )
    });
    assert!(gate.subscription.lock().unwrap().upgrade().is_none());
    finish(&service, &runtime).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn finishing_gate_can_recover_a_larger_host_grant_after_a_partial_refund() {
    let (service, boundary, _, runtime, control) = start_cohort_with_capacity(
        Mode::ExclusiveHandoff(&[1.0, 0.875, 0.75, 0.5, 0.375, 0.125]),
        0,
        ImageBatchPolicy::Auto,
        Some(3),
    );
    let _release = Release(control.clone());
    let _steps = ReleaseOnDrop(boundary.clone());
    boundary.state.lock().unwrap().all = true;
    {
        let mut state = control.state.lock().unwrap();
        state.competing_output = true;
        state.retain_decoder_work = true;
    }
    // The 128 KiB decoder fits in 256 KiB after refunding just the second
    // response (32 + 128 + 64). Even after delivery releases the first 32,
    // the second gate needs the late grant back (80 + 128 + 64 > 256).
    let host = service.host_account().clone();
    let gate = |kib: usize| {
        Arc::new(HostOutputGate {
            host: host.clone(),
            logical: kib * 1024,
        })
    };
    let first = service
        .try_submit_with_output(request(1), gate(32))
        .unwrap();
    control.wait(|s| s.metadata_entered).await;
    let second = service
        .try_submit_with_output(request(2), gate(80))
        .unwrap();
    control.metadata();
    control.wait(|s| s.wake.is_some()).await;
    let wake = control.state.lock().unwrap().wake.take().unwrap();
    let late = service
        .try_submit_with_output(request(3), gate(64))
        .unwrap();
    wake.wake();
    control.wait(|s| s.late_offers.len() == 1).await;
    assert_eq!(groups(&control), [vec![1, 2]]);
    assert_eq!(
        host.usage()
            .unwrap()
            .class_committed_bytes(HostMemoryClass::Output),
        [32, 80, 64]
            .into_iter()
            .map(|kib| host.backing_bytes(kib * 1024).unwrap())
            .sum::<usize>()
    );
    control.finish();
    tokio::time::timeout(Duration::from_secs(15), async {
        assert_eq!(first.wait_with_output().await.unwrap().0.receipt.seed, 1);
        assert!(control.state.lock().unwrap().downstream_waited);
        assert_eq!(second.wait_with_output().await.unwrap().0.receipt.seed, 2);
        assert_eq!(late.wait_with_output().await.unwrap().0.receipt.seed, 3);
    })
    .await
    .expect("the second response must recover its grant before the late handoff");
    assert!(control.state.lock().unwrap().pressure.is_none());
    finish(&service, &runtime).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn decoder_native_refusal_after_host_refunds_retires_without_a_runnable_owner() {
    // With 48 KiB only the next completed response lends its credit. The
    // late initializer keeps its grant but cannot start its own 128 KiB work.
    // With 72 KiB both successors must lend their response credits.
    for kib in [48, 72] {
        check_decoder_native_refusal(kib).await;
    }
}

async fn check_decoder_native_refusal(kib: usize) {
    let (service, boundary, _, runtime, control) = start_cohort_with_capacity(
        Mode::HostThenNativeRefusal,
        0,
        ImageBatchPolicy::Auto,
        Some(3),
    );
    let _release = Release(control.clone());
    let _steps = ReleaseOnDrop(boundary.clone());
    boundary.state.lock().unwrap().all = true;
    {
        let mut state = control.state.lock().unwrap();
        state.competing_output = true;
        state.retain_decoder_work = true;
    }
    let gate = Arc::new(HostOutputGate {
        host: service.host_account().clone(),
        logical: kib * 1024,
    });
    let first = service
        .try_submit_with_output(request(1), gate.clone())
        .unwrap();
    control.wait(|s| s.metadata_entered).await;
    let second = service
        .try_submit_with_output(request(2), gate.clone())
        .unwrap();
    control.metadata();
    control.wait(|s| s.wake.is_some()).await;
    let wake = control.state.lock().unwrap().wake.take().unwrap();
    let late = service.try_submit_with_output(request(3), gate).unwrap();
    wake.wake();
    control.wait(|s| s.late_offers.len() == 1).await;
    assert_eq!(groups(&control), [vec![1, 2]]);
    control.finish();
    let result = tokio::time::timeout(Duration::from_secs(15), first.wait_with_output()).await;
    assert!(control.state.lock().unwrap().downstream_waited);
    assert!(
        control.decoder_denied.load(Ordering::Acquire),
        "actual decoder native admission must fail after the Host refund"
    );
    let failure = result
        .expect("a deferred handoff cannot free native capacity")
        .err()
        .expect("the pinned DiT leaves insufficient space for the decoder");
    assert_eq!(failure.kind(), ImageServiceErrorKind::QueueFull);
    tokio::time::timeout(Duration::from_secs(15), async {
        assert_eq!(second.wait_with_output().await.unwrap().0.receipt.seed, 2);
        assert_eq!(late.wait_with_output().await.unwrap().0.receipt.seed, 3);
    })
    .await
    .expect("both successors must recover their own grants");
    assert!(service.snapshot().accepting);
    finish(&service, &runtime).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ordinary_metadata_and_completion_waits_keep_admitted_peers_output() {
    for decoder in [false, true] {
        let mode = Mode::Staging(Behavior::IndependentWait { decoder });
        let (service, boundary, trace, runtime, control) = start_cohort(mode);
        let _release = Release(control.clone());
        let _steps = ReleaseOnDrop(boundary.clone());
        boundary.state.lock().unwrap().all = true;
        let host = service.host_account().clone();
        let host_gate = || HostOutputGate {
            host: host.clone(),
            logical: 16,
        };
        // Reclaiming this healthy grant would fail the second request.
        let gate = Arc::new(SessionGate {
            host: host_gate(),
            first: AtomicBool::new(true),
            reject: true,
            waiting: Default::default(),
            enabled: AtomicBool::new(false),
            subscription: Default::default(),
        });
        let first = service
            .try_submit_with_output(request(1), Arc::new(host_gate()))
            .unwrap();
        control.wait(|s| s.staging.started == [1]).await;
        let second = service.try_submit_with_output(request(2), gate).unwrap();
        control.metadata();
        control.finish();
        control.wait(|s| s.downstream_waited).await;
        control.state.lock().unwrap().recipe_ready = true;
        control.finish();
        // Decoder deferrals have no explicit waker parameter. Trigger the
        // subscribed resource signal independently of any Output grant.
        if decoder {
            drop(host.reserve(HostMemoryClass::InputPreprocess, 1).unwrap());
        }
        tokio::time::timeout(Duration::from_secs(15), async {
            for (job, expected) in [(first, 1), (second, 2)] {
                let (output, _lease) = job.wait_with_output().await.unwrap();
                assert_eq!(output.receipt.seed, expected);
            }
        })
        .await
        .expect("an independent wake must preserve both original grants");
        assert!(trace.lock().unwrap().iter().any(|wave| wave.len() == 2));
        finish(&service, &runtime).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn deferred_response_retries_with_the_original_gate_and_retires_local_failure() {
    for reject in [false, true] {
        let mode = Mode::Staging(Behavior::OutputPressure {
            staged: true,
            accept: true,
            decoder: false,
        });
        let (service, boundary, _, runtime, control) = start_cohort(mode);
        let _release = Release(control.clone());
        let _steps = ReleaseOnDrop(boundary.clone());
        boundary.state.lock().unwrap().all = true;
        let host_gate = || HostOutputGate {
            host: service.host_account().clone(),
            logical: 80 * 1024,
        };
        let gate = Arc::new(SessionGate {
            host: host_gate(),
            first: AtomicBool::new(true),
            reject,
            waiting: Default::default(),
            enabled: AtomicBool::new(false),
            subscription: Default::default(),
        });
        let first = service
            .try_submit_with_output(request(1), Arc::new(host_gate()))
            .unwrap();
        control.wait(|s| s.staging.started == [1]).await;
        let second = service
            .try_submit_with_output(request(2), gate.clone())
            .unwrap();
        control.metadata();
        control.finish();
        tokio::time::timeout(Duration::from_secs(15), async {
            let (output, _grant) = first.wait_with_output().await.unwrap();
            assert_eq!(output.receipt.seed, 1);
            gate.waiting.notified().await;
            if reject {
                let error = second.wait_with_output().await.err().unwrap();
                assert_eq!(error.kind(), ImageServiceErrorKind::Generation);
                assert!(error.to_string().contains("session closed"));
                assert_eq!(
                    control.state.lock().unwrap().cancelled_initializations[0].0,
                    2
                );
            } else {
                // No Host allocation or refund occurs between waiting and
                // this independent session wake.
                let wake = gate.subscription.lock().unwrap().upgrade().unwrap();
                gate.enabled.store(true, Ordering::Release);
                wake.wake_by_ref();
                let (output, _grant) = second.wait_with_output().await.unwrap();
                assert_eq!(output.receipt.seed, 2);
            }
            assert!(gate.subscription.lock().unwrap().upgrade().is_none());
        })
        .await
        .expect("a deferred session admission must make independent progress");
        finish(&service, &runtime).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn idle_ready_successor_waits_for_its_original_gate_after_head_rejection() {
    let (service, boundary, _, runtime, control) =
        start_cohort(Mode::Staging(Behavior::ReadyAfterRejection));
    let _release = Release(control.clone());
    let _steps = ReleaseOnDrop(boundary.clone());
    boundary.state.lock().unwrap().all = true;
    let host_gate = || HostOutputGate {
        host: service.host_account().clone(),
        logical: 80 * 1024,
    };
    let gate = Arc::new(SessionGate {
        host: host_gate(),
        first: AtomicBool::new(true),
        reject: false,
        waiting: Default::default(),
        enabled: AtomicBool::new(false),
        subscription: Default::default(),
    });
    let first = service
        .try_submit_with_output(request(1), Arc::new(host_gate()))
        .unwrap();
    control.wait(|s| s.staging.started == [1]).await;
    let second = service
        .try_submit_with_output(request(2), gate.clone())
        .unwrap();
    control.metadata();
    control.finish();
    tokio::time::timeout(Duration::from_secs(15), async {
        let error = first.wait().await.err().unwrap();
        assert!(error
            .to_string()
            .contains("invalid head after Host admission"));
        gate.waiting.notified().await;
        gate.enabled.store(true, Ordering::Release);
        if let Some(wake) = gate.subscription.lock().unwrap().upgrade() {
            wake.wake_by_ref();
        }
        let (output, _lease) = second.wait_with_output().await.unwrap();
        assert_eq!(output.receipt.seed, 2);
    })
    .await
    .expect("Ready gate wait must resume without a running solver");
    finish(&service, &runtime).await;
}
