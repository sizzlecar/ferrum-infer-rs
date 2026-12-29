//! Optional, request-scoped diagnostics at the worker's actual decision points.
//! A wait starts when observed, never retroactively at arrival. A related ID
//! names the first member of the blocking group, not an exclusive resource owner.
use super::*;

pub(super) const TARGET: &str = "ferrum_engine::iterative_service::admission";

fn observe_waits() -> bool {
    tracing::enabled!(target: TARGET, tracing::Level::DEBUG)
        || tracing::enabled!(target: progress::TARGET, tracing::Level::DEBUG)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Wait {
    UnsupportedStep,
    RunningIncompatible,
    PrefixIncompatible,
    PreparationIncompatible,
    PrefixCollection,
    StagedExtensionDeclined,
    CohortAdmission,
    CohortActive,
    InitializationActive,
    InitializationAdmission,
    DeferForDenoising,
    CompletionBeforeJoin,
    ShorterThanInterruption,
    MeasureSurvivor,
    AwaitDenoisingProgress,
    DenoisingAdmission,
    DeviceCapacity,
    HostCapacity,
    OutputCredit,
    LaneLimit,
    FinalStep,
    SoloTail,
    OriginalCohort,
    SurvivorStep,
    Completing,
}
impl Wait {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::UnsupportedStep => "step_unsupported",
            Self::RunningIncompatible => "running_incompatible",
            Self::PrefixIncompatible => "prefix_incompatible",
            Self::PreparationIncompatible => "cohort_preparation_incompatible",
            Self::PrefixCollection => "prefix_collection",
            Self::StagedExtensionDeclined => "staged_extension_declined",
            Self::CohortAdmission => "cohort_admission_pending",
            Self::CohortActive => "sealed_cohort_active",
            Self::InitializationActive => "initialization_active",
            Self::InitializationAdmission => "initialization_admission_pending",
            // P-H3 uses this preference for drain_before_swap. Other adapters
            // can opt in independently, so do not infer a specific model policy.
            Self::DeferForDenoising => "defer_cohort_for_denoising",
            Self::CompletionBeforeJoin => "completion_before_cohort_join",
            Self::ShorterThanInterruption => "remaining_steps_shorter_than_interruption",
            Self::MeasureSurvivor => "measure_survivor_after_shrink",
            Self::AwaitDenoisingProgress => "await_denoising_progress",
            Self::DenoisingAdmission => "denoising_admission_pending",
            Self::DeviceCapacity => "device_capacity",
            Self::HostCapacity => "host_capacity",
            Self::OutputCredit => "output_credit",
            Self::LaneLimit => "lane_limit",
            Self::FinalStep => "final_step_before_auxiliary",
            Self::SoloTail => "solo_tail_before_exclusive_stage",
            Self::OriginalCohort => "original_cohort_before_exclusive_stage",
            Self::SurvivorStep => "survivor_step_due",
            Self::Completing => "completion_pending",
        }
    }
}

impl<R: ServiceRequest, O> Queued<R, O> {
    pub(super) fn id(&self) -> Uuid {
        self.trace.correlation.request_id
    }

    pub(super) fn waiting(&mut self, reason: Wait, blocker: Option<Uuid>) {
        if !observe_waits()
            || self
                .trace
                .last_wait
                .as_ref()
                .is_some_and(|wait| wait.reason == reason && wait.blocker == blocker)
        {
            return;
        }
        self.end_wait("wait_changed");
        self.trace.last_wait = Some(progress::ObservedWait {
            reason,
            blocker,
            start: Instant::now(),
        });
        tracing::debug!(target: TARGET,
            request_id = %self.id(), decision = "waiting", reason = reason.name(),
            blocker_request_id = blocker.map(tracing::field::display),
            since_enqueue_us = self.submitted.elapsed().as_micros() as u64,
            "iterative admission");
    }

    pub(super) fn end_wait(&mut self, boundary: &'static str) {
        if let Some(wait) = self.trace.last_wait.take() {
            wait.end(self.id(), boundary);
        }
    }

    pub(super) fn transition(&mut self, decision: &'static str, group: Option<(Uuid, usize)>) {
        self.end_wait(decision);
        tracing::debug!(target: TARGET,
            request_id = %self.id(), decision,
            group_first_request_id = group.map(|(id, _)| tracing::field::display(id)),
            group_size = group.map(|(_, size)| size),
            since_enqueue_us = self.submitted.elapsed().as_micros() as u64,
            "iterative admission");
    }
}

/// Observe only the FIFO head still waiting to initialize. Already admitted
/// owners may advance or join a step even when a fresh initializer cannot.
pub(super) fn waiting_head<R: ServiceRequest, O>(
    shared: &Shared<R, O>,
    pending: &mut VecDeque<steps::Pending<R, O>>,
    reason: Wait,
    blocker: Uuid,
) {
    if !observe_waits() {
        return;
    }
    if let Some(candidate) = pending.iter_mut().find(|p| !p.admission_recorded) {
        candidate.job.waiting(reason, Some(blocker));
    } else if let Some(job) = shared.lock().queue.front_mut() {
        job.waiting(reason, Some(blocker));
    }
}
