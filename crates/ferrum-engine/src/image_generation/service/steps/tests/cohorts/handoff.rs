//! Retiring the cohort and publishing the recipe each yield a real solver
//! step. A separate launch of CPU preparation adds another boundary.
use super::*;

pub(super) struct LaunchRecipe(pub(super) u64);

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_recipe_ready_on_the_final_step_preserves_the_resident_output() {
    for policy in [ImageBatchPolicy::Auto, ImageBatchPolicy::Configured] {
        let (service, boundary, trace, runtime, control) =
            start_cohort_with_policy(Mode::ExclusiveHandoff, 0, policy);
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
