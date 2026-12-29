//! The original worker owns every pending initialization until its terminal
//! boundary. Advancing one wave never publishes a denoising membership.
use super::*;

/// Only an unstarted handoff can lend its response credit to a waiting
/// initializer. A decoder at a retirement fence may also reclaim a grant
/// from an initialization stopped at a clean Host admission boundary.
pub(super) enum HandoffOutput {
    Bound,
    Releasable,
    Deferred(Option<OutputLease>),
    Rejected(ServiceErrorKind, String),
}

impl<R: ServiceRequest, O> Pending<R, O> {
    pub(super) fn release_for_decoder(
        &mut self,
        shared: &Shared<R, O>,
        generator: &mut dyn DenoisingGenerator<Request = R, Output = O>,
    ) -> bool
    where
        O: Send + 'static,
    {
        if self.state.is_some() {
            return self.release_idle_output(shared);
        }
        let Some(owner) = self.initialization.as_ref() else {
            return false;
        };
        // An unstarted successor can hold the last credit the decoder
        // needs even when the next initialization has already yielded.
        if !owner.waiting_on(shared.host.as_ref())
            && !matches!(self.handoff_output, HandoffOutput::Releasable)
        {
            return false;
        }
        !generator.initialization_blocks_denoising(owner) && self.defer_output(shared)
    }

    pub(super) fn release_idle_output(&mut self, shared: &Shared<R, O>) -> bool {
        if self.state.is_some() {
            // Ready jobs already pass through try_output before membership.
            return release_host_output(&mut self.job, shared);
        }
        matches!(self.handoff_output, HandoffOutput::Releasable) && self.defer_output(shared)
    }

    fn defer_output(&mut self, shared: &Shared<R, O>) -> bool {
        if release_host_output(&mut self.job, shared) {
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
    /// Only this request and the physical queue survive its own handoff.
    pub(crate) retained_input_bytes: usize,
}
impl fmt::Debug for RequestInitialization {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RequestInitialization")
            .finish_non_exhaustive()
    }
}
impl RequestInitialization {
    pub(super) fn waiting_on(&self, host: Option<&HostMemoryAccount>) -> bool {
        self.host_wait
            .as_ref()
            .zip(host)
            .is_some_and(|(blocked, host)| blocked.same_parent(host))
    }

    pub fn new<T: Any + Send>(value: T) -> Self {
        Self {
            owner: Box::new(value),
            host_wait: None,
            retained_input_bytes: 0,
        }
    }
    /// Report a temporary Host refusal before submitting work. The owner
    /// must be idle and able to retry once its response grant is restored.
    /// Async recipes and independent permit waits use ordinary Pending.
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
                retained_input_bytes: self.retained_input_bytes,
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

pub(super) enum RetirementScope {
    Unadmitted,
    IncludeReady,
}

fn withdrawn<R: ServiceRequest, O>(p: &Pending<R, O>, closing: bool) -> bool {
    closing
        || p.job.cancelled.load(Ordering::Acquire)
        || matches!(p.handoff_output, HandoffOutput::Rejected(..))
}

/// An active cohort can return a declined candidate's metadata and credit.
/// Ready denoising states still need their ordinary device retirement turn.
/// An opaque initialization must always retire through its own advance.
pub(super) fn retire_withdrawn<R: ServiceRequest, O: Send + 'static>(
    worker: &mut dyn BatchWorker<Request = R, Output = O>,
    shared: &Shared<R, O>,
    pending: &mut VecDeque<Pending<R, O>>,
    closing: bool,
    scope: RetirementScope,
) -> Result<(), BatchError> {
    let mut index = 0;
    while index < pending.len() {
        let p = &pending[index];
        let eligible = match scope {
            RetirementScope::Unadmitted => !p.admission_recorded && p.state.is_none(),
            RetirementScope::IncludeReady => true,
        };
        if eligible && p.initialization.is_none() && withdrawn(p, closing) {
            let (kind, message) = cancellation(closing);
            reject_pending_step(
                worker,
                pending.remove(index).unwrap(),
                shared,
                kind,
                message,
            )?;
        } else {
            index += 1;
        }
    }
    Ok(())
}

/// Compare the actual arrival gap with the entire post-retirement service.
/// Each real forward updates both elapsed time and the remaining estimate.
fn covers_solo_service(
    separation: Duration,
    since_retirement: Duration,
    sample: ForwardSample,
    remaining: usize,
    last_finish: Option<Duration>,
) -> bool {
    let Some(finish) = last_finish.filter(|d| !d.is_zero()) else {
        return false;
    };
    if remaining <= 1 || sample.width != 1 || sample.elapsed.is_zero() {
        return false;
    }
    u32::try_from(remaining)
        .ok()
        .and_then(|n| sample.elapsed.checked_mul(n))
        .and_then(|tail| since_retirement.checked_add(tail))
        .and_then(|elapsed| elapsed.checked_add(finish))
        .is_some_and(|service| separation >= service)
}

/// Yield only to members of this handoff's own group. An independent
/// cohort may already have reserved a join with a previous survivor.
/// Do not use this for queue acquisition, CPU preparation or ready joins.
fn exclusive_stage_wait<R: ServiceRequest, O: Send + 'static>(
    worker: &mut dyn BatchWorker<Request = R, Output = O>,
    policy: BatchPolicy,
    running: &[Running<R, O>],
    next: &Pending<R, O>,
    last_finish: Option<FinishSample>,
) -> Option<(Wait, Uuid)> {
    if finish_tail_before_auxiliary_initialization(worker, policy, running) {
        return Some((Wait::FinalStep, running.first()?.job.id()));
    }
    let cohort = next.retired_cohort.as_ref()?;
    if policy != BatchPolicy::Auto || running.is_empty() {
        return None;
    }
    let generator = worker.denoising_generator()?;
    if !generator.initialization_uses_auxiliary_model() {
        return None;
    }
    let (leader, retired_at) = match cohort {
        RetiredCohort::Extension { originals } => {
            return running
                .iter()
                .find(|lane| {
                    !lane.complete
                        && !lane.job.cancelled.load(Ordering::Acquire)
                        && originals.contains(&lane.job.id())
                })
                .map(|lane| (Wait::OriginalCohort, lane.job.id()));
        }
        RetiredCohort::Sibling { leader, retired_at } => (*leader, *retired_at),
    };
    let [lane] = running else {
        return None;
    };
    let finish = last_finish.filter(|s| s.successor == leader)?;
    if lane.complete || leader != lane.job.id() || lane.job.cancelled.load(Ordering::Acquire) {
        return None;
    }
    covers_solo_service(
        next.job
            .submitted
            .checked_duration_since(lane.job.submitted)?,
        Instant::now().checked_duration_since(retired_at)?,
        lane.last_forward?,
        generator.remaining_denoising_steps(&lane.state)?,
        Some(finish.elapsed),
    )
    .then_some((Wait::SoloTail, leader))
}

/// Cancellation is not a Drop operation for a possible native initialization.
/// All ordinary queued/ready cancellations may still retire immediately.
pub(crate) fn advance<R: ServiceRequest, O: Send + 'static>(
    worker: &mut dyn BatchWorker<Request = R, Output = O>,
    shared: &Shared<R, O>,
    batch: &mut Option<DenoisingBatch>,
    running: &mut [Running<R, O>],
    pending: &mut VecDeque<Pending<R, O>>,
    last_finish: Option<FinishSample>,
    finishing: &VecDeque<Running<R, O>>,
) -> Result<Tick, BatchError> {
    let closing = shared.lock().closing;
    retire_withdrawn(
        worker,
        shared,
        pending,
        closing,
        RetirementScope::IncludeReady,
    )?;
    let cancelled = |p: &Pending<R, O>| withdrawn(p, closing);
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
    let wait = (index == 0 && !cancelled(&pending[0]))
        .then(|| {
            exclusive_stage_wait(
                worker,
                shared.config.batching,
                running,
                &pending[0],
                last_finish,
            )
        })
        .flatten();
    if let Some((reason, blocker)) = wait {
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
            pending[0].job.waiting(reason, Some(blocker));
            return Ok(Tick {
                advanced: true,
                made_progress: false,
            });
        }
    }
    if !cancelled(&pending[index]) {
        let candidate = &mut pending[index];
        if let HandoffOutput::Deferred(subscription) = &mut candidate.handoff_output {
            // Restoring a lent grant while its borrower still waits would
            // repeatedly acquire and refund it without any other progress.
            if index != 0 || completion::needs_host_output(finishing, shared) {
                return Ok(Tick::default());
            }
            match restore_output(worker, &mut candidate.job, shared, subscription) {
                Ok(OutputAdmission::Ready) => (),
                Ok(wait) => {
                    let refunded = matches!(wait, OutputAdmission::HostWait)
                        && running.is_empty()
                        && pending
                            .iter_mut()
                            .skip(1)
                            .any(|peer| peer.release_idle_output(shared));
                    return Ok(Tick {
                        advanced: true,
                        made_progress: refunded,
                    });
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
        if waiter.waiting_on(shared.host.as_ref()) {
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
    let (closing, retained_input) = {
        let state = shared.lock();
        (
            state.closing,
            state.retained_input_bytes(std::iter::once(&candidate.job)),
        )
    };
    let cancel_requested = closing
        || candidate.job.cancelled.load(Ordering::Acquire)
        || matches!(candidate.handoff_output, HandoffOutput::Rejected(..));
    let span = candidate
        .job
        .trace
        .phase_started(observations::LifecyclePhase::InitializationAdvance);
    let owner = candidate.initialization.as_mut().unwrap();
    owner.host_wait = None;
    owner.retained_input_bytes = retained_input;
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
            candidate.set_ready(request);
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

#[test]
fn sibling_handoff_requires_the_gap_to_cover_all_post_retirement_work() {
    let ms = Duration::from_millis;
    let solo = ForwardSample {
        width: 1,
        elapsed: ms(10),
    };
    let finish = Some(ms(5));
    let gap = ms(115);
    assert!(covers_solo_service(gap, ms(80), solo, 3, finish));
    assert!(!covers_solo_service(
        gap - Duration::from_nanos(1),
        ms(80),
        solo,
        3,
        finish
    ));
    // A slower next step or an intervening stall can reopen the join.
    assert!(covers_solo_service(gap, ms(90), solo, 2, finish));
    assert!(!covers_solo_service(gap, ms(91), solo, 2, finish));
    assert!(!covers_solo_service(
        gap,
        ms(90),
        ForwardSample {
            elapsed: ms(11),
            ..solo
        },
        2,
        finish
    ));
    assert!(!covers_solo_service(gap, ms(80), solo, 3, Some(ms(6))));
}

#[test]
fn sibling_handoff_ignores_unmeasured_or_unrepresentable_service() {
    let ms = Duration::from_millis;
    let covers = |width, elapsed, remaining, finish| {
        covers_solo_service(
            Duration::MAX,
            ms(10),
            ForwardSample { width, elapsed },
            remaining,
            finish,
        )
    };
    let finish = Some(ms(5));
    assert!(!covers(1, ms(1), 2, None));
    assert!(!covers(1, ms(1), 2, Some(Duration::ZERO)));
    assert!(!covers(1, Duration::ZERO, 2, finish));
    assert!(!covers(2, ms(1), 2, finish));
    assert!(!covers(1, ms(1), 1, finish));
    assert!(!covers(1, ms(1), 0, finish));
    assert!(!covers(1, Duration::MAX, 2, finish));
    assert!(!covers(1, Duration::MAX / 2, 2, finish));
    assert!(!covers(1, ms(1), 2, Some(Duration::MAX)));
    #[cfg(target_pointer_width = "64")]
    assert!(!covers(1, ms(1), usize::MAX, finish));
}
