//! Control the independent producer at an explicit boundary, then exercise
//! real queue, Output and Host ownership through the image service adapter.
use super::*;

mod output;
mod selection;

#[derive(Clone, Copy)]
pub(super) enum Behavior {
    SelectQueued,
    AwaitAdmission,
    LimitToPair,
    Accept(usize),
    ReadyAfterRejection,
    IndependentWait {
        decoder: bool,
    },
    OutputPressure {
        staged: bool,
        accept: bool,
        decoder: bool,
    },
    RejectHead,
    RejectSecond,
    HoldFirst,
    HoldSecond,
    Fatal,
    Overclaim,
}

#[derive(Default)]
pub(super) struct Observations {
    prepared: Vec<u64>,
    started: Vec<u64>,
    offered: Vec<Vec<u64>>,
}

pub(super) struct Staged {
    pub(super) seed: u64,
    credit: usize,
    phase: HostMemoryScope,
}

impl Cohorted {
    pub(super) fn inspect_metadata(
        &self,
        behavior: Behavior,
        seed: u64,
    ) -> Result<(), ImageBatchError> {
        let mut state = self.control.state.lock().unwrap();
        state.staging.prepared.push(seed);
        if seed == 2 && matches!(behavior, Behavior::RejectSecond) {
            return Err(ImageBatchError::InvalidInput("invalid candidate".into()));
        }
        if matches!(
            (seed, behavior),
            (
                1,
                Behavior::HoldFirst
                    | Behavior::SelectQueued
                    | Behavior::OutputPressure { staged: false, .. }
            ) | (2, Behavior::HoldSecond)
        ) {
            state.release_metadata = false;
            self.control.changed.notify_one();
            while !state.release_metadata {
                state = self.control.gate.wait(state).unwrap();
            }
        }
        Ok(())
    }

    pub(super) fn stage_head(
        &self,
        behavior: Behavior,
        prepared: &mut ImageBatchPreparation,
        resources: ImagePreparationResources,
    ) -> Result<bool, ImageBatchError> {
        let seed = *prepared.get_mut::<u64>()?;
        let mut state = self.control.state.lock().unwrap();
        state.staging.started.push(seed);
        if seed != 1 {
            return Ok(false);
        }
        let host = self.host_account();
        let bytes = host.backing_bytes(16).unwrap();
        let phase = host
            .reserve_scope(&[(HostMemoryClass::InputPreprocess, bytes)])
            .unwrap();
        *prepared = ImageBatchPreparation::new(Staged {
            seed,
            credit: resources.output_credit_bytes,
            phase,
        });
        state.phase_bytes = bytes;
        if matches!(behavior, Behavior::SelectQueued) {
            state.release_metadata = false;
        }
        self.control.changed.notify_one();
        while !state.release_metadata {
            state = self.control.gate.wait(state).unwrap();
        }
        match behavior {
            Behavior::Fatal => Err(ImageBatchError::Fatal(Box::new(service_error(
                ImageServiceErrorKind::Generation,
                "producer failed",
            )))),
            Behavior::RejectHead => Err(ImageBatchError::InvalidInput("invalid producer".into())),
            _ => Ok(true),
        }
    }

    pub(super) fn finish_staged(
        &self,
        first: &mut ImageInitializationCohortMember,
        additional: &mut [ImageInitializationCohortMember],
    ) -> Result<(ImageBatchPreparation, usize), ImageBatchError> {
        let Mode::Staging(behavior) = self.mode else {
            unreachable!()
        };
        let staged = std::mem::take(&mut first.preparation).into_inner::<Staged>()?;
        assert_eq!(staged.credit, first.resources.output_credit_bytes);
        let offered = additional
            .iter_mut()
            .map(|member| {
                assert_eq!(member.resources.output_credit_bytes, staged.credit);
                *member.preparation.get_mut::<u64>().unwrap()
            })
            .collect();
        self.control
            .state
            .lock()
            .unwrap()
            .staging
            .offered
            .push(offered);
        let (accepted, phase) = match behavior {
            Behavior::SelectQueued => {
                selection::fit_prefix(self.host_account(), staged.phase, additional.len())
            }
            Behavior::Accept(limit) => (limit.min(additional.len()), staged.phase),
            Behavior::AwaitAdmission => (0, staged.phase),
            Behavior::OutputPressure { accept: false, .. } => (0, staged.phase),
            Behavior::Overclaim => (additional.len() + 1, staged.phase),
            _ => (additional.len(), staged.phase),
        };
        let mut members = vec![(first.request_id, staged.seed)];
        for member in additional.iter_mut().take(accepted) {
            let seed = std::mem::take(&mut member.preparation).into_inner::<u64>()?;
            members.push((member.request_id, seed));
        }
        Ok((
            ImageBatchPreparation::new(Prepared {
                members,
                phase: Some(phase),
            }),
            accepted,
        ))
    }
}

fn groups(control: &Control) -> Vec<Vec<u64>> {
    control
        .state
        .lock()
        .unwrap()
        .groups
        .iter()
        .map(|members| members.iter().map(|(_, seed)| *seed).collect())
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn staged_member_limits_both_the_initial_prefix_and_later_offers() {
    for after_cutoff in [false, true] {
        let (service, boundary, _, runtime, control) = start_cohort_with_capacity(
            Mode::Staging(Behavior::LimitToPair),
            0,
            ImageBatchPolicy::Auto,
            Some(4),
        );
        let _release = Release(control.clone());
        let _steps = ReleaseOnDrop(boundary.clone());
        boundary.state.lock().unwrap().all = true;
        control.state.lock().unwrap().hold_after_cutoff = true;
        let first = service.try_submit(request(1)).unwrap();
        control.wait(|s| s.staging.started == [1]).await;
        let second = service.try_submit(request(2)).unwrap();
        if after_cutoff {
            control.metadata();
            control.wait(|s| s.metadata_entered).await;
        }
        let third = service.try_submit(request(3)).unwrap();
        if !after_cutoff {
            control.metadata();
            control.wait(|s| s.metadata_entered).await;
        }
        control.metadata();
        control.wait(|s| s.wake.is_some()).await;
        control.finish();
        for (job, seed) in [(first, 1), (second, 2), (third, 3)] {
            assert_eq!(job.wait().await.unwrap().receipt.seed, seed);
        }
        finish(&service, &runtime).await;
        assert_eq!(groups(&control), [vec![1, 2], vec![3]]);
        let state = control.state.lock().unwrap();
        assert_eq!(state.staging.offered, [vec![2]]);
        assert!(state.late_offers.is_empty());
        assert_eq!(state.staging.prepared, [1, 2, 3]);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn producer_accepts_only_the_confirmed_prefix_and_preserves_declined_owners() {
    for accepted in [0, 1, 2] {
        let (service, boundary, _, runtime, control) = start_cohort_with_capacity(
            Mode::Staging(Behavior::Accept(accepted)),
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
        let bytes = gate.host_output_bytes(&host);
        let first = service
            .try_submit_with_output(request(1), gate.clone())
            .unwrap();
        control.wait(|s| s.staging.started == [1]).await;
        let second = service
            .try_submit_with_output(request(2), gate.clone())
            .unwrap();
        let third = service.try_submit_with_output(request(3), gate).unwrap();
        control.metadata();
        control.wait(|s| s.wake.is_some()).await;
        assert_eq!(groups(&control), vec![vec![1, 2, 3][..=accepted].to_vec()]);
        assert_eq!(control.state.lock().unwrap().staging.offered, [vec![2, 3]]);
        assert_eq!(service.snapshot().preparing_requests, 3);
        assert_eq!(
            host.usage()
                .unwrap()
                .class_committed_bytes(HostMemoryClass::Output),
            (accepted + 1) * bytes
        );
        control.finish();
        for (job, seed) in [(first, 1), (second, 2), (third, 3)] {
            let (output, _lease) = job.wait_with_output().await.unwrap();
            assert_eq!(output.receipt.seed, seed);
        }
        assert_eq!(
            groups(&control).into_iter().flatten().collect::<Vec<_>>(),
            [1, 2, 3]
        );
        assert_eq!(control.state.lock().unwrap().staging.prepared, [1, 2, 3]);
        finish(&service, &runtime).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn declined_suffix_cancels_while_staged_head_awaits_admission() {
    let (service, boundary, _, runtime, control) = start_cohort_with_capacity(
        Mode::Staging(Behavior::AwaitAdmission),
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
    let bytes = gate.host_output_bytes(&host);
    let first = service
        .try_submit_with_output(request(1), gate.clone())
        .unwrap();
    control.wait(|s| s.staging.started == [1]).await;
    let second = service
        .try_submit_with_output(request(2), gate.clone())
        .unwrap();
    let third = service.try_submit_with_output(request(3), gate).unwrap();
    control.metadata();
    control.wait(|s| s.admission_entered).await;
    assert_eq!(control.state.lock().unwrap().staging.offered, [vec![2, 3]]);
    assert_eq!(service.snapshot().preparing_requests, 3);

    // The first grant is still pending. The third job is independent of
    // both that grant and its live FIFO predecessor.
    third.cancel();
    let result = tokio::time::timeout(Duration::from_secs(15), third.wait_with_output()).await;
    let preparing = service.snapshot().preparing_requests;
    let held = host
        .usage()
        .unwrap()
        .class_committed_bytes(HostMemoryClass::Output);
    assert!(groups(&control).is_empty());
    control.finish();
    first.inner.shared.resources.notify();
    let error = result
        .expect("withdrawal must not wait for admission")
        .err()
        .unwrap();
    assert_eq!(error.kind(), ImageServiceErrorKind::Cancelled);
    assert_eq!(preparing, 2);
    assert_eq!(held, bytes);
    for (job, seed) in [(first, 1), (second, 2)] {
        let (output, _lease) = job.wait_with_output().await.unwrap();
        assert_eq!(output.receipt.seed, seed);
    }
    assert_eq!(groups(&control), [vec![1], vec![2]]);
    assert_eq!(control.state.lock().unwrap().staging.prepared, [1, 2, 3]);
    finish(&service, &runtime).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn staged_singleton_is_not_reopened_after_seal() {
    let (service, boundary, _, runtime, control) = start_cohort(Mode::Staging(Behavior::Accept(1)));
    let _release = Release(control.clone());
    let _steps = ReleaseOnDrop(boundary.clone());
    boundary.state.lock().unwrap().all = true;
    let first = service.try_submit(request(1)).unwrap();
    control.wait(|s| s.staging.started == [1]).await;
    control.metadata();
    control.wait(|s| s.wake.is_some()).await;
    assert_eq!(
        control.state.lock().unwrap().staging.offered,
        [Vec::<u64>::new()]
    );
    let second = service.try_submit(request(2)).unwrap();
    control.finish();
    assert_eq!(first.wait().await.unwrap().receipt.seed, 1);
    assert_eq!(second.wait().await.unwrap().receipt.seed, 2);
    assert_eq!(groups(&control), [vec![1], vec![2]]);
    finish(&service, &runtime).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn second_inspection_neither_waits_for_nor_chases_new_arrivals() {
    let (service, boundary, _, runtime, control) = start_cohort_with_capacity(
        Mode::Staging(Behavior::HoldSecond),
        0,
        ImageBatchPolicy::Auto,
        Some(3),
    );
    let _release = Release(control.clone());
    let _steps = ReleaseOnDrop(boundary.clone());
    boundary.state.lock().unwrap().all = true;
    let first = service.try_submit(request(1)).unwrap();
    control.wait(|s| s.staging.started == [1]).await;
    let second = service.try_submit(request(2)).unwrap();
    control.metadata();
    control.wait(|s| s.staging.prepared == [1, 2]).await;
    let third = service.try_submit(request(3)).unwrap();
    control.metadata();
    control.finish();
    for (job, seed) in [(first, 1), (second, 2), (third, 3)] {
        assert_eq!(job.wait().await.unwrap().receipt.seed, seed);
    }
    assert_eq!(groups(&control), [vec![1, 2], vec![3]]);
    finish(&service, &runtime).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn withdrawn_or_rejected_producer_leaves_the_next_job_intact() {
    for cancel in [true, false] {
        let behavior = if cancel {
            Behavior::Accept(1)
        } else {
            Behavior::RejectHead
        };
        let (service, boundary, _, runtime, control) = start_cohort(Mode::Staging(behavior));
        let _release = Release(control.clone());
        let _steps = ReleaseOnDrop(boundary.clone());
        boundary.state.lock().unwrap().all = true;
        let first = service.try_submit(request(1)).unwrap();
        control.wait(|s| s.staging.started == [1]).await;
        let second = service.try_submit(request(2)).unwrap();
        let expected = if cancel {
            first.cancel();
            ImageServiceErrorKind::Cancelled
        } else {
            ImageServiceErrorKind::InvalidRequest
        };
        control.metadata();
        control.finish();
        assert_eq!(first.wait().await.err().unwrap().kind(), expected);
        assert_eq!(second.wait().await.unwrap().receipt.seed, 2);
        assert_eq!(groups(&control), [vec![2]]);
        assert!(control.state.lock().unwrap().staging.offered.is_empty());
        finish(&service, &runtime).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rejected_or_cancelled_second_consumes_its_attempt_and_preserves_the_producer() {
    for cancel in [true, false] {
        let behavior = if cancel {
            Behavior::HoldSecond
        } else {
            Behavior::RejectSecond
        };
        let (service, boundary, _, runtime, control) = start_cohort(Mode::Staging(behavior));
        let _release = Release(control.clone());
        let _steps = ReleaseOnDrop(boundary.clone());
        boundary.state.lock().unwrap().all = true;
        let first = service.try_submit(request(1)).unwrap();
        control.wait(|s| s.staging.started == [1]).await;
        let second = service.try_submit(request(2)).unwrap();
        let third = service.try_submit(request(3)).unwrap();
        control.metadata();
        let expected = if cancel {
            control.wait(|s| s.staging.prepared == [1, 2]).await;
            second.cancel();
            control.metadata();
            ImageServiceErrorKind::Cancelled
        } else {
            ImageServiceErrorKind::InvalidRequest
        };
        control.finish();
        assert_eq!(first.wait().await.unwrap().receipt.seed, 1);
        assert_eq!(second.wait().await.err().unwrap().kind(), expected);
        assert_eq!(third.wait().await.unwrap().receipt.seed, 3);
        assert_eq!(
            control.state.lock().unwrap().staging.offered,
            [Vec::<u64>::new()]
        );
        assert_eq!(groups(&control), [vec![1], vec![3]]);
        finish(&service, &runtime).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn fatal_producer_or_invalid_acceptance_retains_the_original_grant_and_output() {
    for behavior in [Behavior::Fatal, Behavior::Overclaim] {
        let (service, boundary, _, _, control) = start_cohort(Mode::Staging(behavior));
        let _release = Release(control.clone());
        let _steps = ReleaseOnDrop(boundary.clone());
        let host = service.host_account().clone();
        let gate = Arc::new(HostOutputGate {
            host: host.clone(),
            logical: 16,
        });
        let bytes = gate.host_output_bytes(&host);
        let first = service.try_submit_with_output(request(1), gate).unwrap();
        control.wait(|s| s.staging.started == [1]).await;
        control.metadata();
        assert_eq!(
            first.wait().await.err().unwrap().kind(),
            ImageServiceErrorKind::Generation
        );
        let retired = service.shutdown().await.unwrap();
        assert!(retired.has_failure());
        assert!(groups(&control).is_empty());
        let usage = host.usage().unwrap();
        assert_eq!(usage.class_committed_bytes(HostMemoryClass::Output), bytes);
        assert!(
            usage.class_committed_bytes(HostMemoryClass::InputPreprocess)
                >= control.state.lock().unwrap().phase_bytes
        );
        // This controlled producer has no outstanding native submissions.
        // Unattended Drop deliberately quarantines failed worker owners.
        let (worker, failure) = retired.into_parts();
        drop((failure, worker));
        assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn blocked_or_incompatible_head_cannot_be_skipped_for_a_newer_arrival() {
    for pressure in [false, true] {
        let (service, boundary, _, runtime, control) = start_cohort_with_capacity(
            Mode::Staging(Behavior::Accept(2)),
            0,
            ImageBatchPolicy::Auto,
            Some(3),
        );
        let _release = Release(control.clone());
        let _steps = ReleaseOnDrop(boundary.clone());
        boundary.state.lock().unwrap().all = true;
        let first = service.try_submit(request(1)).unwrap();
        control.wait(|s| s.staging.started == [1]).await;
        let host = service.host_account().clone();
        let held = pressure.then(|| host.reserve(HostMemoryClass::Output, 192 * 1024).unwrap());
        let seed = if pressure { 2 } else { 0 };
        let second = if pressure {
            let gate = Arc::new(HostOutputGate {
                host,
                logical: 96 * 1024,
            });
            service.try_submit_with_output(request(seed), gate).unwrap()
        } else {
            service.try_submit(request(seed)).unwrap()
        };
        let third = service.try_submit(request(3)).unwrap();
        control.metadata();
        control.wait(|s| s.wake.is_some()).await;
        assert_eq!(groups(&control), [vec![1]]);
        assert_eq!(control.state.lock().unwrap().staging.prepared, [1, seed]);
        drop(held);
        control.finish();
        for (job, expected) in [(first, 1), (second, seed), (third, 3)] {
            assert_eq!(job.wait().await.unwrap().receipt.seed, expected);
        }
        finish(&service, &runtime).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn default_selection_only_stages_an_idle_unpaired_auto_head() {
    for (policy, maximum, resident, paired) in [
        (ImageBatchPolicy::Configured, 2, false, false),
        (ImageBatchPolicy::Auto, 1, false, false),
        (ImageBatchPolicy::Auto, 3, true, false),
        (ImageBatchPolicy::Auto, 2, false, true),
    ] {
        let (service, boundary, _, runtime, control) = start_cohort_with_capacity(
            Mode::Staging(Behavior::HoldFirst),
            0,
            policy,
            Some(maximum),
        );
        let _release = Release(control.clone());
        let _steps = ReleaseOnDrop(boundary.clone());
        let live = if resident {
            let job = service.try_submit(request(0)).unwrap();
            boundary.wait(1).await;
            Some(job)
        } else {
            None
        };
        let first = service.try_submit(request(1)).unwrap();
        boundary.release(2);
        control.wait(|s| s.staging.prepared.contains(&1)).await;
        let second = paired.then(|| service.try_submit(request(2)).unwrap());
        control.metadata();
        control.finish();
        if let Some(live) = live {
            assert_eq!(live.wait().await.unwrap().receipt.seed, 0);
        }
        assert_eq!(first.wait().await.unwrap().receipt.seed, 1);
        if let Some(second) = second {
            assert_eq!(second.wait().await.unwrap().receipt.seed, 2);
            assert_eq!(groups(&control), [vec![1, 2]]);
        }
        assert!(control.state.lock().unwrap().staging.started.is_empty());
        finish(&service, &runtime).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn successors_output_cannot_starve_the_heads_downstream_or_decoder() {
    for (staged, accept, decoder) in [
        (true, false, false),
        (true, true, false),
        (false, true, false),
        (true, true, true),
    ] {
        let mode = Mode::Staging(Behavior::OutputPressure {
            staged,
            accept,
            decoder,
        });
        let (service, boundary, _, runtime, control) = start_cohort(mode);
        let _release = Release(control.clone());
        let _steps = ReleaseOnDrop(boundary.clone());
        boundary.state.lock().unwrap().all = true;
        let host = service.host_account().clone();
        // Each response and the 128 KiB head phase fit in 256 KiB. Both
        // responses can coexist with expansion, but not the head phase.
        let gate = Arc::new(HostOutputGate {
            host: host.clone(),
            logical: 80 * 1024,
        });
        let bytes = gate.host_output_bytes(&host);
        let first = service
            .try_submit_with_output(request(1), gate.clone())
            .unwrap();
        control
            .wait(|s| {
                if staged {
                    s.staging.started == [1]
                } else {
                    s.staging.prepared == [1]
                }
            })
            .await;
        let second = service.try_submit_with_output(request(2), gate).unwrap();
        control.metadata();
        control.wait(|s| s.wake.is_some()).await;
        assert_eq!(groups(&control)[0].len(), 1 + usize::from(accept));
        assert_eq!(
            host.usage()
                .unwrap()
                .class_committed_bytes(HostMemoryClass::Output),
            (1 + usize::from(accept)) * bytes
        );
        control.finish();
        tokio::time::timeout(Duration::from_secs(15), async {
            for (job, expected) in [(first, 1), (second, 2)] {
                let (output, _lease) = job.wait_with_output().await.unwrap();
                assert_eq!(output.receipt.seed, expected);
            }
        })
        .await
        .expect("the worker must resolve its own Output contention");
        assert_eq!(control.state.lock().unwrap().downstream_waited, accept);
        finish(&service, &runtime).await;
    }
}
