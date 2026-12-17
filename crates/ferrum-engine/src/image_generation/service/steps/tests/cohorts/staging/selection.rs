//! A queued peer and one arriving during production compete for the same
//! bounded extension. The head may still use its original singleton scope.
use super::*;

fn peer_output(host: &HostMemoryAccount) -> usize {
    host.backing_bytes(1024).unwrap()
}

pub(super) fn fit_prefix(
    host: &HostMemoryAccount,
    mut phase: HostMemoryScope,
    offered: usize,
) -> (usize, HostMemoryScope) {
    for peers in (1..=offered).rev() {
        let extra = [(HostMemoryClass::Output, peers * peer_output(host))];
        match host.exchange_scope(phase, &extra) {
            Ok(expanded) => return (peers, expanded),
            Err(failure) => {
                let (pressure, original) = failure.into_parts();
                assert!(pressure.is_temporary_capacity());
                phase = original;
            }
        }
    }
    (0, phase)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn queued_and_late_peers_share_one_affordable_prefix_after_the_producer() {
    for accepted in 0..=2 {
        let (service, boundary, _, runtime, control) = start_cohort_with_capacity(
            Mode::Staging(Behavior::SelectQueued),
            0,
            ImageBatchPolicy::Auto,
            Some(3),
        );
        let _release = Release(control.clone());
        let _steps = ReleaseOnDrop(boundary.clone());
        boundary.state.lock().unwrap().all = true;
        let host = service.host_account().clone();
        let gate = Arc::new(HostOutputGate {
            host: host.clone(),
            logical: 16,
        });
        let output = HostMemoryClass::Output;
        let response = gate.host_output_bytes(&host);
        // All three responses fit. The additional per-peer work grant is
        // the only constraint on the size of the shared execution.
        let held = host.limits().class_bytes(output) - 3 * response - accepted * peer_output(&host);
        let pressure = host.reserve_scope(&[(output, held)]).unwrap();
        let first = service
            .try_submit_with_output(request(1), gate.clone())
            .unwrap();
        control.wait(|s| s.staging.prepared == [1]).await;
        let second = service
            .try_submit_with_output(request(2), gate.clone())
            .unwrap();
        control.metadata();
        control.wait(|s| s.staging.started == [1]).await;
        assert_eq!(control.state.lock().unwrap().staging.prepared, [1]);
        assert_eq!(
            host.usage().unwrap().class_committed_bytes(output),
            held + response
        );
        let third = service.try_submit_with_output(request(3), gate).unwrap();
        control.metadata();
        control.wait(|s| s.wake.is_some()).await;
        assert_eq!(control.state.lock().unwrap().staging.offered, [vec![2, 3]]);
        assert_eq!(groups(&control), [vec![1, 2, 3][..=accepted].to_vec()]);
        assert_eq!(
            host.usage().unwrap().class_committed_bytes(output),
            held + (1 + accepted) * response + accepted * peer_output(&host)
        );
        drop(pressure);
        control.finish();
        for (job, seed) in [(first, 1), (second, 2), (third, 3)] {
            let (image, _credit) = job.wait_with_output().await.unwrap();
            assert_eq!(image.receipt.seed, seed);
        }
        assert_eq!(
            groups(&control).into_iter().flatten().collect::<Vec<_>>(),
            [1, 2, 3]
        );
        assert_eq!(control.state.lock().unwrap().staging.prepared, [1, 2, 3]);
        finish(&service, &runtime).await;
    }
}
