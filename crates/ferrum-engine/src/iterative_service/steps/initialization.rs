//! The original worker owns every pending initialization until its terminal
//! boundary. Advancing one wave never publishes a denoising membership.
use super::*;

/// Only an independent, unstarted handoff can lend its response credit to
/// the FIFO head. An ordinary advance consumes that permission permanently.
pub(super) enum HandoffOutput {
    Bound,
    Releasable,
    Deferred(Option<OutputLease>),
    Rejected(ServiceErrorKind, String),
}

impl<R: ServiceRequest, O> Pending<R, O> {
    pub(super) fn release_idle_output(&mut self, shared: &Shared<R, O>) -> bool {
        if self.state.is_some() {
            // Ready jobs already pass through try_output before membership.
            return release_host_output(&mut self.job, shared);
        }
        if matches!(self.handoff_output, HandoffOutput::Releasable)
            && release_host_output(&mut self.job, shared)
        {
            self.handoff_output = HandoffOutput::Deferred(None);
            return true;
        }
        false
    }
}

#[must_use = "pending initialization retains its original execution and retirement owners"]
pub struct RequestInitialization {
    owner: Box<dyn Any + Send>,
    host_wait: Option<HostMemoryAccount>,
}
impl fmt::Debug for RequestInitialization {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RequestInitialization")
            .finish_non_exhaustive()
    }
}
impl RequestInitialization {
    pub fn new<T: Any + Send>(value: T) -> Self {
        Self {
            owner: Box::new(value),
            host_wait: None,
        }
    }
    /// An ordinary Pending may be an async recipe or a permit wait. A
    /// temporary Host refusal is the only reason to reclaim peer Output.
    pub(crate) fn pending_host_capacity(
        &mut self,
        host: &HostMemoryAccount,
    ) -> InitializationProgress {
        self.host_wait = Some(host.clone());
        InitializationProgress::Pending {
            made_progress: false,
        }
    }
    pub fn get<T: Any + Send>(&self) -> Result<&T, BatchError> {
        self.owner.downcast_ref().ok_or_else(|| {
            BatchError::Rejected("initialization belongs to another generator".into())
        })
    }
    pub fn get_mut<T: Any + Send>(&mut self) -> Result<&mut T, BatchError> {
        self.owner.downcast_mut().ok_or_else(|| {
            BatchError::Fatal(Box::new(service_error(
                ServiceErrorKind::Generation,
                "initialization belongs to another generator; original owner retained",
            )))
        })
    }
    /// Foreign downcasts return the original possible native owner intact.
    pub fn into_inner<T: Any + Send>(self) -> Result<T, Self> {
        match self.owner.downcast::<T>() {
            Ok(value) => Ok(*value),
            Err(owner) => Err(Self {
                owner,
                host_wait: self.host_wait,
            }),
        }
    }
}

pub enum InitializationOutcome {
    Ready(DenoisingRequest),
    Pending(RequestInitialization),
}
pub enum InitializationProgress {
    Ready(DenoisingRequest),
    Pending {
        made_progress: bool,
    },
    /// The original initialization is quiescent. The worker may now release
    /// its job's preparing/output credit and drop this opaque owner.
    Cancelled,
    /// Request-local rejection after the original native owner is retired,
    /// with no recovery obligation. This permits releasing this owner and its
    /// admission credit without poisoning other requests. An execution error
    /// with a live/unknown owner must instead remain Fatal.
    Rejected {
        diagnostic: String,
    },
}

#[derive(Default)]
pub(crate) struct Tick {
    pub advanced: bool,
    pub made_progress: bool,
}

/// Cancellation is not a Drop operation for a possible native initialization.
/// All ordinary queued/ready cancellations may still retire immediately.
pub(crate) fn advance<R: ServiceRequest, O: Send + 'static>(
    worker: &mut dyn BatchWorker<Request = R, Output = O>,
    shared: &Shared<R, O>,
    batch: &mut Option<DenoisingBatch>,
    running: &mut [Running<R, O>],
    pending: &mut VecDeque<Pending<R, O>>,
) -> Result<Tick, BatchError> {
    let closing = shared.lock().closing;
    let cancelled = |p: &Pending<R, O>| {
        closing
            || p.job.cancelled.load(Ordering::Acquire)
            || matches!(p.handoff_output, HandoffOutput::Rejected(..))
    };
    let mut index = 0;
    while index < pending.len() {
        if cancelled(&pending[index]) && pending[index].initialization.is_none() {
            let p = pending.remove(index).unwrap();
            let (kind, message) = cancellation(closing);
            reject_pending_step(worker, p, shared, kind, message)?;
        } else {
            index += 1;
        }
    }
    // Prefer an actual cancellation over ordinary initialization work, while
    // still retiring at most one original wave per worker iteration.
    let index = pending
        .iter()
        .position(|p| p.initialization.is_some() && cancelled(p))
        .or_else(|| {
            // A ready FIFO member must try joining the current cohort before
            // later initialization replaces its resident working set. If that
            // fresh admission cannot fit, the authorized cohort advances and
            // may retry after its next real step. Cancellation above still
            // retires original initialization owners across this boundary.
            // An existing native initialization that blocks denoiser restore
            // must also reach retirement; suppressing it would strand both
            // the suspended cohort and its ready FIFO waiter.
            if !running.is_empty() && pending.front().is_some_and(|p| p.state.is_some()) {
                let generator = worker.denoising_generator().unwrap();
                pending.iter().position(|p| {
                    p.initialization.as_ref().is_some_and(|initialization| {
                        generator.initialization_blocks_denoising(initialization)
                    })
                })
            } else {
                pending.iter().position(|p| p.initialization.is_some())
            }
        });
    let Some(index) = index else {
        return Ok(Tick::default());
    };
    // A CPU recipe may become ready just before a batch retires. Check the
    // actual device boundary too, before acquiring output or pausing the batch.
    // Cancellation, native retirement and suspended batches always go first.
    if index == 0
        && !cancelled(&pending[0])
        && finish_tail_before_auxiliary_initialization(worker, shared.config.batching, running)
    {
        let generator = worker.denoising_generator().unwrap();
        if generator.starts_exclusive_stage(pending[0].initialization.as_ref().unwrap())
            && !batch
                .as_ref()
                .is_some_and(|b| generator.batch_is_suspended(b))
            && !pending
                .iter()
                .filter_map(|p| p.initialization.as_ref())
                .any(|init| generator.initialization_blocks_denoising(init))
        {
            pending[0]
                .job
                .waiting(Wait::FinalStep, Some(running[0].job.id()));
            return Ok(Tick {
                advanced: true,
                made_progress: false,
            });
        }
    }
    if !cancelled(&pending[index]) {
        let candidate = &mut pending[index];
        if let HandoffOutput::Deferred(subscription) = &mut candidate.handoff_output {
            // Let an earlier Ready lane join before reclaiming its headroom.
            if index != 0 {
                return Ok(Tick::default());
            }
            match restore_output(worker, &mut candidate.job, shared, subscription) {
                Ok(true) => (),
                Ok(false) => {
                    return Ok(Tick {
                        advanced: true,
                        made_progress: false,
                    })
                }
                Err(error @ BatchError::Fatal(_)) => return Err(error),
                Err(error) => {
                    let (kind, message) = super::super::scheduler::rejection(error)
                        .map_err(|failure| BatchError::Fatal(Box::new(failure)))?;
                    // Retire the original opaque handoff through cancellation
                    // before publishing this job's gate failure.
                    candidate.handoff_output = HandoffOutput::Rejected(kind, message);
                }
            }
        }
        if !matches!(candidate.handoff_output, HandoffOutput::Rejected(..)) {
            candidate.handoff_output = HandoffOutput::Bound;
        }
    }
    if !running.is_empty() {
        pause(worker, batch, running)?;
    }
    let mut tick = advance_one(
        worker,
        shared,
        batch.as_mut(),
        running,
        pending,
        index,
        false,
    )?;
    // A later invalid recipe can hold the output credit needed by the head.
    // Only a stalled FIFO head permits this extra metadata wave. A cancellation
    // or close observed during its advance still has priority over new work.
    if index != 0
        || tick.made_progress
        || !running.is_empty()
        || pending.len() < 2
        || shared.lock().closing
        || pending.iter().any(cancelled)
    {
        return Ok(tick);
    }
    let generator = worker.denoising_generator().unwrap();
    if batch
        .as_ref()
        .is_some_and(|b| generator.batch_is_suspended(b))
        || pending
            .iter()
            .filter_map(|p| p.initialization.as_ref())
            .any(|owner| generator.initialization_blocks_denoising(owner))
    {
        return Ok(tick);
    }
    let waiter = pending[0].initialization.as_ref().unwrap();
    let Some(index) = pending.iter().enumerate().skip(1).find_map(|(index, p)| {
        let candidate = p.initialization.as_ref()?;
        generator
            .can_prepare_behind_waiter(waiter, candidate)
            .then_some(index)
    }) else {
        if waiter
            .host_wait
            .as_ref()
            .zip(shared.host.as_ref())
            .is_some_and(|(blocked, host)| blocked.same_parent(host))
        {
            // No runnable solver or independent recipe can free capacity.
            // A later handoff must not make the head wait on itself.
            for successor in pending.iter_mut().skip(1) {
                tick.made_progress |= successor.release_idle_output(shared);
            }
        }
        return Ok(tick);
    };
    // Both attempts share the resource epoch. If neither progressed, wait for
    // an actual capacity or preparation wake instead of polling the queue.
    advance_one(worker, shared, None, &mut [], pending, index, true)
}

fn advance_one<R: ServiceRequest, O: Send + 'static>(
    worker: &mut dyn BatchWorker<Request = R, Output = O>,
    shared: &Shared<R, O>,
    batch: Option<&mut DenoisingBatch>,
    running: &mut [Running<R, O>],
    pending: &mut VecDeque<Pending<R, O>>,
    index: usize,
    metadata_only: bool,
) -> Result<Tick, BatchError> {
    let mut candidate = pending.remove(index).unwrap();
    if !metadata_only {
        admission::waiting_head(
            shared,
            pending,
            Wait::InitializationActive,
            candidate.job.id(),
        );
    }
    let closing = shared.lock().closing;
    let cancel_requested = closing
        || candidate.job.cancelled.load(Ordering::Acquire)
        || matches!(candidate.handoff_output, HandoffOutput::Rejected(..));
    let span = candidate
        .job
        .trace
        .phase_started(observations::LifecyclePhase::InitializationAdvance);
    let owner = candidate.initialization.as_mut().unwrap();
    owner.host_wait = None;
    let generator = worker.denoising_generator().unwrap();
    let result = if metadata_only {
        generator.advance_initialization_metadata(
            owner,
            &candidate.job.request,
            cancel_requested,
            &shared.resources.waker(),
        )
    } else {
        generator.advance_initialization_at_boundary(
            owner,
            &candidate.job.request,
            cancel_requested,
            &shared.resources.waker(),
            batch,
            &mut running.iter_mut().map(|r| &mut r.state).collect::<Vec<_>>(),
        )
    };
    candidate.job.trace.phase_finished(
        span,
        if result.is_ok() {
            observations::PhaseOutcome::Completed
        } else {
            observations::PhaseOutcome::Failed
        },
    );
    match result {
        Ok(InitializationProgress::Pending { made_progress }) => {
            pending.insert(index, candidate);
            Ok(Tick {
                advanced: true,
                made_progress,
            })
        }
        Ok(InitializationProgress::Ready(request)) if metadata_only => {
            // A broken opt-in must never publish an out-of-order continuation.
            // Keep both original owners in the worker's fatal recovery custody.
            candidate.state = Some(request);
            pending.insert(index, candidate);
            Err(BatchError::Fatal(Box::new(service_error(
                ServiceErrorKind::Generation,
                "metadata-only preparation returned a denoising request",
            ))))
        }
        Ok(InitializationProgress::Ready(request)) => {
            candidate.job.trace.phase_finished(
                candidate.initialization_trace.take(),
                observations::PhaseOutcome::Completed,
            );
            drop(candidate.initialization.take());
            candidate.state = Some(request);
            let withdrawn = cancel_requested
                || shared.lock().closing
                || candidate.job.cancelled.load(Ordering::Acquire);
            if withdrawn {
                withdraw(worker, candidate, shared)?;
            } else {
                pending.insert(index, candidate);
            }
            Ok(Tick {
                // This request is now quiescent and may join at this exact
                // fence. Deferring its real membership until another forward
                // can finish a short survivor before it ever shares work.
                advanced: withdrawn,
                made_progress: true,
            })
        }
        Ok(InitializationProgress::Cancelled) => {
            candidate.job.trace.phase_finished(
                candidate.initialization_trace.take(),
                observations::PhaseOutcome::Cancelled,
            );
            drop(candidate.initialization.take());
            withdraw(worker, candidate, shared)?;
            Ok(Tick {
                advanced: true,
                made_progress: true,
            })
        }
        Ok(InitializationProgress::Rejected { diagnostic }) => {
            candidate.job.trace.phase_finished(
                candidate.initialization_trace.take(),
                observations::PhaseOutcome::Failed,
            );
            drop(candidate.initialization.take());
            reject_pending_step(
                worker,
                candidate,
                shared,
                ServiceErrorKind::Generation,
                &diagnostic,
            )?;
            Ok(Tick {
                advanced: true,
                made_progress: true,
            })
        }
        Err(error) => {
            candidate.job.trace.phase_finished(
                candidate.initialization_trace.take(),
                observations::PhaseOutcome::Failed,
            );
            // Even a misclassified nonfatal error cannot drop an opaque
            // owner which may hold submitted/unknown initialization work.
            pending.insert(index, candidate);
            Err(BatchError::Fatal(source(error)))
        }
    }
}

fn withdraw<R: ServiceRequest, O: Send + 'static>(
    worker: &mut dyn BatchWorker<Request = R, Output = O>,
    mut candidate: Pending<R, O>,
    shared: &Shared<R, O>,
) -> Result<(), BatchError> {
    if let HandoffOutput::Rejected(kind, message) =
        std::mem::replace(&mut candidate.handoff_output, HandoffOutput::Bound)
    {
        return reject_pending_step(worker, candidate, shared, kind, &message);
    }
    let (kind, message) = cancellation(shared.lock().closing);
    reject_pending_step(worker, candidate, shared, kind, message)
}

fn cancellation(closing: bool) -> (ServiceErrorKind, &'static str) {
    if closing {
        (ServiceErrorKind::Shutdown, "image service is shutting down")
    } else {
        (
            ServiceErrorKind::Cancelled,
            "image request cancelled before joining a step",
        )
    }
}
