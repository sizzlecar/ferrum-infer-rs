//! Publish a survivor plan before withdrawing its old rows. Completed lanes
//! then decode and deliver one at a time, without retaining a batch of images.
use super::*;

pub(crate) fn retire_exits<R: ServiceRequest, O: Send + 'static>(
    worker: &mut dyn BatchWorker<Request = R, Output = O>,
    shared: &Shared<R, O>,
    batch: &mut Option<DenoisingBatch>,
    running: &mut Vec<Running<R, O>>,
    finishing: &mut VecDeque<Running<R, O>>,
) -> Result<(), BatchError> {
    if !running
        .iter()
        .any(|r| r.complete || r.job.cancelled.load(Ordering::Acquire))
    {
        return Ok(());
    }
    pause(worker, batch, running)?;
    // Cancellation racing actual admission is observed at the next boundary;
    // this exact proposal determines the one newly prepared physical cohort.
    let exits = running
        .iter()
        .map(|r| r.complete || r.job.cancelled.load(Ordering::Acquire))
        .collect::<Vec<_>>();
    if exits.iter().any(|exit| !*exit) {
        let started = progress::start();
        let next = worker.denoising_generator().unwrap().try_prepare_batch(
            &mut running
                .iter_mut()
                .zip(&exits)
                .filter(|(_, exit)| !**exit)
                .map(|(r, _)| &mut r.state)
                .collect::<Vec<_>>(),
            batch.as_mut(),
        );
        if started.is_some() {
            let mut survivors = running.iter().zip(&exits).filter(|(_, exit)| !**exit);
            let (first, _) = survivors.next().expect("nonempty survivor set");
            progress::record(
                &first.job,
                "survivor_admission",
                1 + survivors.count(),
                started,
                match &next {
                    Ok(Some(_)) => "admitted",
                    Ok(None) => "unavailable",
                    Err(error) => progress::refusal(error),
                },
            );
        }
        match next {
            Ok(Some(next)) => {
                *batch = Some(next);
                // Actual survivor admission has published no request exit yet.
                // Fence this exact new owner before the first decoder stage.
                worker.denoising_generator().unwrap().pause_batch(
                    batch.as_mut().unwrap(),
                    &mut running
                        .iter_mut()
                        .zip(&exits)
                        .filter(|(_, exit)| !**exit)
                        .map(|(r, _)| &mut r.state)
                        .collect::<Vec<_>>(),
                )?;
            }
            Err(BatchError::Fatal(source)) => return Err(BatchError::Fatal(source)),
            other => {
                // The old cohort contains completed/cancelled rows and cannot
                // advance again. Fail only its un-runnable survivors finitely;
                // real completed lanes keep the old fenced work owner and can
                // still produce their independently valid images.
                let message = match other {
                    Err(source) => source.to_string(),
                    Ok(None) => {
                        "surviving cohort cannot obtain compact native/work capacity".into()
                    }
                    Ok(Some(_)) => unreachable!(),
                };
                // Keep every original member in worker custody if a fence fails.
                for r in running.iter_mut() {
                    worker
                        .denoising_generator()
                        .unwrap()
                        .retire_request(&mut r.state)
                        .map_err(BatchError::Fatal)?;
                }
                for mut r in running.drain(..) {
                    if r.job.cancelled.load(Ordering::Acquire) {
                        worker
                            .denoising_generator()
                            .unwrap()
                            .record_request_exit(&r.state, DenoisingExitReason::Cancelled);
                        cancel(shared, r);
                    } else if r.complete {
                        worker
                            .denoising_generator()
                            .unwrap()
                            .record_request_exit(&r.state, DenoisingExitReason::Completed);
                        r.job.transition("denoising_completed", None);
                        finishing.push_back(r);
                    } else {
                        worker
                            .denoising_generator()
                            .unwrap()
                            .record_request_exit(&r.state, DenoisingExitReason::Failed);
                        drop(r.state);
                        shared.lock().active -= 1;
                        reject_job(r.job, ServiceErrorKind::Generation, &message);
                    }
                }
                return Ok(());
            }
        }
    }
    let mut index = 0;
    for exit in exits {
        if !exit {
            index += 1;
            continue;
        }
        worker
            .denoising_generator()
            .unwrap()
            .retire_request(&mut running[index].state)
            .map_err(BatchError::Fatal)?;
        let mut r = running.remove(index);
        if r.job.cancelled.load(Ordering::Acquire) {
            worker
                .denoising_generator()
                .unwrap()
                .record_request_exit(&r.state, DenoisingExitReason::Cancelled);
            cancel(shared, r);
        } else {
            debug_assert!(r.complete);
            worker
                .denoising_generator()
                .unwrap()
                .record_request_exit(&r.state, DenoisingExitReason::Completed);
            r.job.transition("denoising_completed", None);
            finishing.push_back(r);
        }
    }
    Ok(())
}

/// `false` is temporary, observable completion backpressure. The original
/// lane and fenced work guard remain owned, while authorized survivors can
/// consume another real forward. No decoded canvas is buffered in this queue.
pub(crate) fn drain_finished<R: ServiceRequest, O: Send + 'static>(
    worker: &mut dyn BatchWorker<Request = R, Output = O>,
    shared: &Shared<R, O>,
    batch: &mut Option<DenoisingBatch>,
    running: &mut [Running<R, O>],
    finishing: &mut VecDeque<Running<R, O>>,
    pending: &mut VecDeque<Pending<R, O>>,
    initializing: bool,
) -> Result<bool, BatchError> {
    if finishing.is_empty() {
        return Ok(true);
    }
    // A blocked front must not retain a later cancelled lane's credit. Scan
    // every completed cancellation before trying the remaining FIFO order.
    let mut index = 0;
    while index < finishing.len() {
        if finishing[index].job.cancelled.load(Ordering::Acquire) {
            cancel(shared, finishing.remove(index).unwrap());
        } else {
            index += 1;
        }
    }
    if finishing.is_empty() {
        return Ok(true);
    }
    if !running.is_empty() {
        pause(worker, batch, running)?;
    }
    while let Some(request) = finishing.front_mut() {
        if request.job.cancelled.load(Ordering::Acquire) {
            cancel(shared, finishing.pop_front().unwrap());
            continue;
        }
        admission::waiting_head(shared, pending, Wait::Completing, request.job.id());
        let finish_started = tracing::enabled!(
            target: "ferrum_engine::image_generation::timing",
            tracing::Level::DEBUG
        )
        .then(std::time::Instant::now);
        request.state.host_wait = None;
        let output = restore_output(
            worker,
            &mut request.job,
            shared,
            &mut request.output_subscription,
        )
        .and_then(|admitted| {
            if !admitted {
                return Ok(None);
            }
            worker.denoising_generator().unwrap().try_finish_request(
                &mut request.state,
                batch
                    .as_mut()
                    .expect("completed lane retains its fenced work owner"),
            )
        });
        let finish_us = finish_started.map(|started| started.elapsed().as_micros());
        match output {
            Ok(Some(output)) => {
                let r = finishing.pop_front().unwrap();
                let retire_started = finish_us.map(|_| std::time::Instant::now());
                drop(r.state);
                let retire_us = retire_started.map(|started| started.elapsed().as_micros());
                // Move this canvas to the caller before allocating the next.
                // A cancelled receiver drops it and immediately refunds its
                // actual charge through the existing Host subscription.
                let request_id = r.job.trace.correlation.request_id;
                let delivery_started = finish_us.map(|_| std::time::Instant::now());
                deliver(shared, r.job, output);
                if let Some(finish_us) = finish_us {
                    tracing::debug!(
                        target: "ferrum_engine::image_generation::timing",
                        %request_id,
                        finish_including_decoder_us = finish_us as u64,
                        request_retirement_us = retire_us.unwrap_or_default() as u64,
                        response_delivery_us = delivery_started
                            .map(|started| started.elapsed().as_micros() as u64)
                            .unwrap_or_default(),
                        "image completed request host intervals"
                    );
                }
            }
            Ok(None) => {
                if running.is_empty()
                    && request
                        .state
                        .host_wait
                        .as_ref()
                        .zip(shared.host.as_ref())
                        .is_some_and(|(blocked, host)| blocked.same_parent(host))
                {
                    // Successors have reached their retirement fence. They
                    // cannot decode ahead of this FIFO waiter or refund their
                    // response credit by making further solver progress.
                    let mut refunded = false;
                    for successor in finishing.iter_mut().skip(1) {
                        refunded |= release_host_output(&mut successor.job, shared);
                    }
                    for successor in pending.iter_mut() {
                        if successor.state.is_some() {
                            refunded |= successor.release_idle_output(shared);
                        }
                    }
                    if refunded {
                        continue;
                    }
                }
                return Ok(false);
            }
            Err(BatchError::AwaitDenoisingProgress {
                stage: _,
                diagnostic,
            }) => {
                if initializing
                    || running
                        .iter()
                        .any(|r| !r.complete && !r.job.cancelled.load(Ordering::Acquire))
                {
                    // The worker prohibits new joins while finishing is
                    // pending. These actual live cursors therefore reach a
                    // finite fence and can release their own native pins.
                    return Ok(false);
                }
                // No uncompleted owned cursor can change native capacity and
                // this protocol has no external native-capacity notification.
                // Preserve worker usability and finish this request finitely.
                let r = finishing.pop_front().unwrap();
                drop(r.state);
                shared.lock().active -= 1;
                reject_job(r.job, ServiceErrorKind::QueueFull, &diagnostic);
            }
            Err(BatchError::Fatal(source)) => return Err(BatchError::Fatal(source)),
            Err(source) => {
                let (kind, message) = super::super::scheduler::rejection(source)
                    .map_err(|failure| BatchError::Fatal(Box::new(failure)))?;
                let r = finishing.pop_front().unwrap();
                drop(r.state);
                shared.lock().active -= 1;
                reject_job(r.job, kind, &message);
            }
        }
    }
    Ok(true)
}

fn cancel<R: ServiceRequest, O>(shared: &Shared<R, O>, r: Running<R, O>) {
    tracing::debug!(target: "ferrum_engine::request_retirement",
        job_id = %r.job.trace.correlation.request_id,
        "cancelled running request reached its retirement boundary");
    drop(r.state);
    shared.lock().active -= 1;
    reject_job(
        r.job,
        ServiceErrorKind::Cancelled,
        "image request withdrawn at a completed denoising step",
    );
}

pub(crate) fn failure_owners<R: ServiceRequest, O>(
    mut running: Vec<Running<R, O>>,
    finishing: VecDeque<Running<R, O>>,
) -> Vec<Running<R, O>> {
    running.extend(finishing);
    running
}
