//! The real service owns the queue and prompt reservations. Only the demand
//! for the additional initialization work is supplied by this fixture.
use super::*;

#[derive(Debug, PartialEq)]
pub(super) enum Point {
    Single,
    Stage,
    Cohort,
}

#[derive(Default)]
pub(super) struct Probe {
    work: usize,
    seen: Vec<(Point, usize)>,
}

impl Cohorted {
    pub(super) fn probe_input(
        &self,
        prepared: &ImageBatchPreparation,
        point: Point,
    ) -> Result<(), ImageBatchError> {
        let held = prepared.retained_input_bytes();
        let work = {
            let mut state = self.control.state.lock().unwrap();
            let Some(probe) = &mut state.input_probe else {
                return Ok(());
            };
            probe.seen.push((point, held));
            probe.work
        };
        if work != 0 {
            let host = self.host_account();
            let input = HostMemoryClass::InputPreprocess;
            host.check_scope_capacity(&[(input, held), (input, work)])
                .map_err(|e| ImageBatchError::Overloaded(e.to_string()))?;
            // The service already owns the rest. Only new work needs a grant.
            host.reserve_scope(&[(input, work)])
                .map_err(|e| ImageBatchError::Rejected(e.to_string()))?
                .close()
                .unwrap();
        }
        Ok(())
    }
}

fn prompt_bytes(host: &HostMemoryAccount, request: &ImageGenerationRequest) -> usize {
    host.backing_bytes(ImageService::minimum_pending_request_bytes() + request.prompt.capacity())
        .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn retained_input_single_rejects_own_pressure_then_fits_exactly() {
    assert_eq!(ImageBatchPreparation::new(0u64).retained_input_bytes(), 0);
    let (service, boundary, _, runtime, control) = start_cohort(Mode::Ready);
    let _steps = ReleaseOnDrop(boundary.clone());
    boundary.state.lock().unwrap().all = true;
    let host = service.host_account();
    let input = HostMemoryClass::InputPreprocess;
    assert_eq!(host.usage().unwrap().class_committed_bytes(input), 0);
    // Seed zero takes the ordinary, non-cohort admission path.
    let short = request(0);
    let mut long = request(0);
    long.prompt = "cat".repeat(100);
    let queue = host
        .backing_bytes(ImageService::minimum_pending_request_bytes())
        .unwrap();
    let small = queue + prompt_bytes(host, &short);
    let large = queue + prompt_bytes(host, &long);
    control.state.lock().unwrap().input_probe = Some(Probe {
        work: host.limits().class_bytes(input) - small,
        ..Probe::default()
    });
    let rejected = service.try_submit(long).unwrap();
    let result = tokio::time::timeout(Duration::from_secs(15), rejected.wait())
        .await
        .expect("the job cannot await its own input reservation");
    assert_eq!(
        result.err().unwrap().kind(),
        ImageServiceErrorKind::QueueFull
    );
    assert_eq!(host.usage().unwrap().class_committed_bytes(input), queue);
    let retry = service.try_submit(short).unwrap();
    assert_eq!(retry.wait().await.unwrap().receipt.seed, 0);
    finish(&service, &runtime).await;
    let probe = control.state.lock().unwrap().input_probe.take().unwrap();
    assert_eq!(probe.seen, [(Point::Single, large), (Point::Single, small)]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn retained_input_cohort_counts_one_current_queue_and_each_selected_prompt() {
    for staged in [false, true] {
        let mode = if staged {
            Mode::Staging(staging::Behavior::Accept(1))
        } else {
            Mode::Ready
        };
        let (service, boundary, _, runtime, control) = start_cohort(mode);
        let _release = Release(control.clone());
        let _steps = ReleaseOnDrop(boundary.clone());
        boundary.state.lock().unwrap().all = true;
        control.state.lock().unwrap().input_probe = Some(Probe::default());
        let host = service.host_account();
        let gate = Arc::new(HostOutputGate {
            host: host.clone(),
            logical: 16,
        });
        let head = request(1);
        let mut peer = request(2);
        peer.prompt = "cat".repeat(100);
        let a = prompt_bytes(host, &head);
        let b = prompt_bytes(host, &peer);
        let first = service.try_submit_with_output(head, gate.clone()).unwrap();
        control
            .wait(|s| {
                if staged {
                    s.phase_bytes != 0
                } else {
                    s.metadata_entered
                }
            })
            .await;
        let mut expected = Vec::new();
        if staged {
            expected.push((Point::Stage, service.core.queue_backing_bytes() + a));
        }
        let second = service.try_submit_with_output(peer, gate).unwrap();
        expected.push((Point::Cohort, service.core.queue_backing_bytes() + a + b));
        control.metadata();
        control.finish();
        for (job, seed) in [(first, 1), (second, 2)] {
            let (image, _lease) = job.wait_with_output().await.unwrap();
            assert_eq!(image.receipt.seed, seed);
        }
        finish(&service, &runtime).await;
        let probe = control.state.lock().unwrap().input_probe.take().unwrap();
        assert_eq!(probe.seen, expected);
    }
}
