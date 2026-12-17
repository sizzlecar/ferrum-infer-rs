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
