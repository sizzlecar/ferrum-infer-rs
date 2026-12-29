//! Retiring the cohort and publishing the recipe each yield a real solver
//! step. A separate launch of CPU preparation adds another boundary.
use super::*;

pub(super) struct LaunchRecipe(pub(super) u64);

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_recipe_ready_on_the_final_step_preserves_the_resident_output() {
    for policy in [ImageBatchPolicy::Auto, ImageBatchPolicy::Configured] {
        let (service, boundary, trace, runtime, control) =
            start_cohort_with_policy(Mode::ExclusiveHandoff(&[1.0, 0.75, 0.5, 0.25]), 0, policy);
        let _release = Release(control.clone());
        let _steps = ReleaseOnDrop(boundary.clone());
        let resident = service.try_submit(request(0)).unwrap();
        boundary.wait(1).await;
        let joining = service.try_submit(request(1)).unwrap();
        control.metadata();
        control.finish();
        boundary.release(2);
        let first = resident.wait().await.unwrap();
        let second = joining.wait().await.unwrap();
        let steps = first.receipt.steps.len();
        assert_eq!([first.receipt.seed, second.receipt.seed], [0, 1]);
        drop((first, second));
        let automatic = policy == ImageBatchPolicy::Auto;
        let before_device_stage = if automatic { steps } else { steps - 1 };
        assert_eq!(
            control.state.lock().unwrap().initialized,
            [(1, before_device_stage)]
        );
        assert_eq!(
            trace.lock().unwrap().iter().any(|wave| wave.len() == 2),
            !automatic
        );
        finish(&service, &runtime).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sibling_handoff_does_not_delay_a_different_cohorts_join() {
    for seed in [0, 1] {
        // Seed zero bypasses expansion. Seed one retires its own singleton
        // cohort before the other request arrives at a real solver fence.
        let (service, boundary, trace, runtime, control) = start_cohort_with_policy(
            Mode::ExclusiveHandoff(&[1.0, 0.8, 0.6, 0.4, 0.2]),
            0,
            ImageBatchPolicy::Auto,
        );
        let _release = Release(control.clone());
        let _steps = ReleaseOnDrop(boundary.clone());
        control.metadata();
        control.finish();
        let first = service.try_submit(request(seed)).unwrap();
        boundary.wait(1).await;
        let second = service.try_submit(request(2)).unwrap();
        boundary.release(2);
        let outputs = [first.wait().await.unwrap(), second.wait().await.unwrap()];
        let steps = outputs[0].receipt.steps.len();
        assert_eq!(outputs.map(|o| o.receipt.seed), [seed, 2]);
        {
            let state = control.state.lock().unwrap();
            assert_eq!(state.groups.len(), if seed == 0 { 1 } else { 2 });
            assert!(state.groups.iter().all(|group| group.len() == 1));
            assert_eq!(state.groups.last().unwrap()[0].1, 2);
            assert_eq!(state.initialized.last().copied(), Some((2, steps - 2)));
        }
        assert!(trace.lock().unwrap().iter().any(|w| w.len() == 2));
        finish(&service, &runtime).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sibling_handoff_without_a_prior_delivery_preserves_the_join() {
    for policy in [ImageBatchPolicy::Configured, ImageBatchPolicy::Auto] {
        let (service, boundary, trace, runtime, control) =
            start_cohort_with_policy(Mode::ExclusiveHandoff(&[1.0, 0.75, 0.5, 0.25]), 0, policy);
        let _release = Release(control.clone());
        let _steps = ReleaseOnDrop(boundary.clone());
        boundary.state.lock().unwrap().all = true;
        let first = service.try_submit(request(1)).unwrap();
        control.wait(|s| s.metadata_entered).await;
        let second = service.try_submit(request(2)).unwrap();
        control.metadata();
        control.finish();
        let outputs = [first.wait().await.unwrap(), second.wait().await.unwrap()];
        let steps = outputs[0].receipt.steps.len();
        assert_eq!(outputs.map(|o| o.receipt.seed), [1, 2]);
        // A solo forward is observable, but this is the first cohort in the
        // worker loop. No successful delivery has supplied a finish cost.
        {
            let state = control.state.lock().unwrap();
            assert_eq!(state.groups.iter().map(Vec::len).collect::<Vec<_>>(), [2]);
            assert_eq!(
                state.initialized.last().copied(),
                Some((2, steps - 2)),
                "policy={policy:?}"
            );
        }
        assert!(trace.lock().unwrap().iter().any(|w| w.len() == 2));
        finish(&service, &runtime).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sibling_handoff_uses_the_arrival_gap_after_a_successful_finish() {
    for (gap, cancel_peer, previous_width) in [
        (Duration::from_secs(60), false, 32),
        (Duration::ZERO, false, 32),
        (Duration::from_secs(60), true, 32),
        (Duration::from_secs(60), false, 64),
    ] {
        let leader_request = request(1);
        let expect_join = gap.is_zero() || previous_width != leader_request.width;
        let (mut service, boundary, trace, runtime, control) =
            start_cohort(Mode::ExclusiveHandoff(&[1.0, 0.75, 0.5, 0.25]));
        let _release = Release(control.clone());
        let _steps = ReleaseOnDrop(boundary.clone());
        control.metadata();
        control.finish();

        // Two staggered direct requests occupy both lanes. The final-step
        // rule drains the survivor, providing a real finish in this stream
        // before the worker can collect the next pair.
        // The preconditioned solver uses fixed latents. Allow a wider
        // generation request to exercise the scheduler's resolution key.
        service.capabilities.maximum_width = previous_width;
        let previous = ImageGenerationRequest {
            width: previous_width,
            ..request(0)
        };
        let warm = service.try_submit(previous.clone()).unwrap();
        boundary.wait(1).await;
        let survivor = service.try_submit(previous).unwrap();
        boundary.release(1);
        boundary.wait(2).await;
        let leader = service.try_submit(leader_request).unwrap();
        let peer = service.try_submit(request(2)).unwrap();
        let ids = [
            leader.correlation().request_id,
            peer.correlation().request_id,
        ];
        {
            // The worker is fenced. Model only these two submission times,
            // leaving the measured solver and decoder intervals untouched.
            let mut state = leader.inner.shared.lock();
            let queue = &mut state.queue;
            assert_eq!(queue.len(), 2);
            assert_eq!(queue[0].trace.correlation.request_id, ids[0]);
            assert_eq!(queue[1].trace.correlation.request_id, ids[1]);
            queue[0].submitted = queue[1].submitted - gap;
        }
        if cancel_peer {
            boundary.state.lock().unwrap().single_step = true;
        }
        boundary.release(2);
        if cancel_peer {
            // Two direct requests finish before the group retires. At the
            // third solo step the peer has already yielded an exclusive stage
            // and the leader has one step left.
            let mut ordinal = 3;
            loop {
                boundary.wait(ordinal).await;
                let leader_steps = trace
                    .lock()
                    .unwrap()
                    .iter()
                    .filter(|wave| wave.iter().any(|lane| lane.0 == 1))
                    .count();
                if leader_steps == 3 {
                    assert_eq!(control.state.lock().unwrap().initialized.len(), 1);
                    peer.cancel();
                    boundary.state.lock().unwrap().single_step = false;
                    boundary.release(ordinal);
                    break;
                }
                boundary.release(ordinal);
                ordinal += 1;
            }
        }
        drop(warm.wait().await.unwrap());
        drop(survivor.wait().await.unwrap());
        if cancel_peer {
            let err = peer.wait().await.err().expect("handoff cancellation");
            assert_eq!(err.kind(), ImageServiceErrorKind::Cancelled);
            let output = leader.wait().await.unwrap();
            assert_eq!(output.receipt.seed, 1);
            let steps = output.receipt.steps.len();
            drop(output);
            {
                let state = control.state.lock().unwrap();
                let [(1, start)] = state.initialized.as_slice() else {
                    panic!("the withdrawn peer must never start its device stage");
                };
                assert_eq!(state.cancelled_initializations, [(2, start + steps - 1)]);
            }
            finish(&service, &runtime).await;
            continue;
        }
        let outputs = [leader.wait().await.unwrap(), peer.wait().await.unwrap()];
        let steps = outputs[0].receipt.steps.len();
        assert_eq!(outputs.map(|o| o.receipt.seed), [1, 2]);
        let (groups, initialized) = {
            let state = control.state.lock().unwrap();
            (state.groups.clone(), state.initialized.clone())
        };
        assert_eq!(groups, [vec![(ids[0], 1), (ids[1], 2)]]);
        let [(1, start), (2, handoff)] = initialized.as_slice() else {
            panic!("both original members must initialize in FIFO order");
        };
        assert_eq!(handoff - start, if expect_join { steps - 2 } else { steps });
        let mixed = trace
            .lock()
            .unwrap()
            .iter()
            .any(|wave| matches!(wave.as_slice(), [(1, ..), (2, ..)]));
        assert_eq!(mixed, expect_join);
        finish(&service, &runtime).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn blocking_handoff_reserves_a_join_before_the_last_exclusive_step() {
    for (policy, unknown_peer, asynchronous, delay_second, defer) in [
        (ImageBatchPolicy::Auto, false, false, false, false),
        (ImageBatchPolicy::Auto, false, true, false, false),
        (ImageBatchPolicy::Auto, false, false, true, true),
        (ImageBatchPolicy::Auto, false, true, true, true),
        (ImageBatchPolicy::Configured, false, true, true, false),
        (ImageBatchPolicy::Auto, true, false, true, false),
    ] {
        let mode = Mode::BlockingHandoff {
            unknown_peer,
            asynchronous,
        };
        let (service, boundary, trace, runtime, control) =
            start_cohort_with_capacity(mode, 0, policy, Some(3));
        let _release = Release(control.clone());
        let _steps = ReleaseOnDrop(boundary.clone());
        let short = service.try_submit(request(0)).unwrap();
        boundary.wait(1).await;
        if delay_second {
            boundary.release(1);
            boundary.wait(2).await;
        }
        let long = service.try_submit(request(1)).unwrap();
        control.metadata();
        boundary.release(2);
        control.wait(|s| s.events.contains(&"begin")).await;
        // The first auxiliary cohort is sealed. Its pending recipe must
        // finish and join the original solver before the next collection.
        let newcomer = service.try_submit(request(2)).unwrap();
        control.finish();
        let outputs = [
            short.wait().await.unwrap(),
            long.wait().await.unwrap(),
            newcomer.wait().await.unwrap(),
        ];
        let steps = outputs[0].receipt.steps.len();
        assert_eq!(outputs.map(|o| o.receipt.seed), [0, 1, 2]);
        let events = control.state.lock().unwrap().events.clone();
        let second_begin = events
            .iter()
            .enumerate()
            .filter(|(_, event)| **event == "begin")
            .nth(1)
            .expect("the newcomer used its own auxiliary phase")
            .0;
        let committed = events[..second_begin]
            .iter()
            .filter(|&&event| event == "commit")
            .count();
        let actual = trace.lock().unwrap().clone();
        let together = |a, b| {
            actual.iter().position(|wave| {
                wave.iter().any(|lane| lane.0 == a) && wave.iter().any(|lane| lane.0 == b)
            })
        };
        let first_mixed = together(0, 1).expect("the first join can still overlap");
        let handoff = if asynchronous { 3 } else { 2 };
        assert_eq!(
            steps - (first_mixed + 1),
            handoff - usize::from(delay_second)
        );
        assert_eq!(committed, if defer { steps } else { first_mixed + 1 });
        assert!(
            together(1, 2).is_some(),
            "the longer survivor must still accept a compatible join"
        );
        finish(&service, &runtime).await;
    }
}
