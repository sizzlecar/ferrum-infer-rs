//! Optional host-side intervals at worker boundaries. One event per shared
//! forward, attributed to its first member. Admission attempts identify the
//! joining job or the head of the new cohort. These are not GPU busy times.
use super::*;
mod history;
pub(super) use history::{SingleHistory, SingleWork};

pub(super) const TARGET: &str = "ferrum_engine::iterative_service::progress";

pub(super) fn start() -> Option<Instant> {
    tracing::enabled!(target: TARGET, tracing::Level::DEBUG).then(Instant::now)
}

pub(super) fn record<R: ServiceRequest, O>(
    job: &Queued<R, O>,
    phase: &'static str,
    width: usize,
    start: Option<Instant>,
    outcome: &'static str,
) {
    if let Some(start) = start.filter(|_| tracing::enabled!(target: TARGET, tracing::Level::DEBUG))
    {
        let end = Instant::now();
        tracing::debug!(target: TARGET,
            request_id = %job.id(), phase, width, outcome,
            since_enqueue_us = end.duration_since(job.submitted).as_micros() as u64,
            elapsed_us = end.duration_since(start).as_micros() as u64,
            "iterative progress");
    }
}

pub(super) fn refusal(error: &BatchError) -> &'static str {
    match error {
        BatchError::Capacity { .. } => "device_capacity",
        BatchError::AwaitHostCapacity { .. } => "host_capacity",
        BatchError::InitializationAwaitDenoisingProgress { .. }
        | BatchError::AwaitDenoisingProgress { .. } => "await_denoising_progress",
        _ => "error",
    }
}

/// This interval ends at the next observed change. Unobserved time before
/// the first check is deliberately left unattributed.
pub(super) struct ObservedWait {
    pub reason: admission::Wait,
    pub blocker: Option<Uuid>,
    pub start: Instant,
}

impl ObservedWait {
    pub fn end(&self, id: Uuid, boundary: &'static str) {
        tracing::debug!(target: TARGET, request_id = %id,
            phase = "observed_wait", reason = self.reason.name(), boundary,
            blocker_request_id = self.blocker.map(tracing::field::display),
            elapsed_us = self.start.elapsed().as_micros() as u64, "iterative progress");
    }
}
