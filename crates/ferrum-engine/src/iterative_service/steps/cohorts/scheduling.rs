//! Plan new auxiliary work before taking output credit or sealing membership.
//! A resident initializer can still monopolize the execution worker.
use super::*;

#[derive(Clone, Copy)]
enum Constraint {
    ReleaseResidentBatch,
    BlockingHandoff(usize),
}

pub(super) fn blocker<R: ServiceRequest, O: Send + 'static>(
    worker: &mut dyn BatchWorker<Request = R, Output = O>,
    running: &[Running<R, O>],
    prepared: &mut BatchPreparation,
    unpaired: impl FnOnce(&dyn BatchWorker<Request = R, Output = O>) -> bool,
) -> Result<Option<(Wait, Uuid)>, BatchError> {
    let auxiliary = generator(worker)?;
    let constraint = if auxiliary.defer_cohort_for_denoising(prepared) {
        Constraint::ReleaseResidentBatch
    } else if let Some(steps) = auxiliary.blocking_handoff_steps(prepared) {
        Constraint::BlockingHandoff(steps)
    } else {
        return Ok(None);
    };
    let solver = worker.denoising_generator().unwrap();
    if !solver.initialization_uses_auxiliary_model() {
        return Ok(None);
    }
    if let (Constraint::BlockingHandoff(join), [lane]) = (constraint, running) {
        let steps = solver.remaining_denoising_steps(&lane.state);
        if shorter_than_interruption(join, steps, lane.solo_step, lane.solo_cohort)
            && unpaired(worker)
        {
            return Ok(Some((Wait::ShorterThanInterruption, lane.job.id())));
        }
        return Ok(constraint
            .wait(std::iter::once(steps))
            .map(|(reason, _)| (reason, lane.job.id())));
    }
    let remaining = running
        .iter()
        .map(|lane| solver.remaining_denoising_steps(&lane.state));
    Ok(constraint
        .wait(remaining)
        .map(|(reason, index)| (reason, running[index].job.id())))
}

// Compare remaining solver work with the cost of one blocking phase on
// this lane. This is a latency preference, not proof of a cheaper batch.
// A compatible peer, a packed forward or a missing sample restores ordinary
// handoff planning. A deferral always spends this turn on a real forward.
fn shorter_than_interruption(
    join: usize,
    steps: Option<usize>,
    step: Option<Duration>,
    exclusive: Option<Duration>,
) -> bool {
    let (Some(n), Some(step), Some(exclusive)) = (steps, step, exclusive) else {
        return false;
    };
    n > join
        && !step.is_zero()
        && u32::try_from(n)
            .ok()
            .and_then(|n| step.checked_mul(n))
            .is_some_and(|work| work < exclusive)
}

impl Constraint {
    /// A lane finishing before the earliest join gains nothing from interruption.
    /// Also check every longer lane. Finishing the short one must leave a real
    /// shared step possible for each lane that could have joined immediately.
    fn wait(self, remaining: impl Iterator<Item = Option<usize>>) -> Option<(Wait, usize)> {
        let mut earliest = None;
        let mut join_slack = None;
        let mut longest = 0;
        for (index, count) in remaining.enumerate() {
            let steps = count.filter(|n| *n > 0)?;
            longest = longest.max(steps);
            if earliest.is_none_or(|(n, _)| steps < n) {
                earliest = Some((steps, index));
            }
            if let Self::BlockingHandoff(join) = self {
                if steps > join {
                    join_slack =
                        Some(join_slack.map_or(steps - join, |s: usize| s.min(steps - join)));
                }
            }
        }
        let (until_exit, index) = earliest?;
        match self {
            Self::ReleaseResidentBatch => Some((Wait::DeferForDenoising, 0)),
            // The final-step guard may retire the whole surviving group
            // just before an exclusive device handoff. Keep a second step
            // on at least one survivor; others can still share their last.
            Self::BlockingHandoff(join)
                if until_exit <= join
                    && join_slack.is_none_or(|slack| {
                        until_exit < slack && longest - join - until_exit > 1
                    }) =>
            {
                Some((Wait::CompletionBeforeJoin, index))
            }
            Self::BlockingHandoff(_) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interruption_estimate_requires_measured_strict_savings() {
        let step = Some(Duration::from_millis(20));
        let exclusive = Some(Duration::from_millis(100));
        let plan = |n, t, cost| shorter_than_interruption(2, n, t, cost);
        assert!(plan(Some(4), step, exclusive));
        assert!(!plan(Some(5), step, exclusive));
        assert!(!plan(Some(6), step, exclusive));
        assert!(!plan(Some(2), step, exclusive));
        assert!(!plan(None, step, exclusive));
        assert!(!plan(Some(4), None, exclusive));
        assert!(!plan(Some(4), step, None));
        assert!(!plan(Some(4), Some(Duration::ZERO), exclusive));
        assert!(!plan(Some(4), Some(Duration::MAX), exclusive));
        assert!(!plan(Some(usize::MAX), step, exclusive));
    }

    #[test]
    fn protecting_a_completion_preserves_every_possible_join() {
        let plan = Constraint::BlockingHandoff(2);
        let wait = |lanes: &[usize]| plan.wait(lanes.iter().copied().map(Some));
        assert!(wait(&[2, 4]).is_none());
        assert!(wait(&[1, 3, 9]).is_none());
        assert!(wait(&[4, 5]).is_none());
        assert!(wait(&[5, 2]).is_none());
        assert!(matches!(
            wait(&[5, 2, 6]),
            Some((Wait::CompletionBeforeJoin, 1))
        ));
        assert!(matches!(
            wait(&[2, 1]),
            Some((Wait::CompletionBeforeJoin, 1))
        ));
        assert!(matches!(wait(&[2]), Some((Wait::CompletionBeforeJoin, 0))));
    }

    #[test]
    fn no_speculation_with_unknown_or_terminal_lanes() {
        for plan in [
            Constraint::ReleaseResidentBatch,
            Constraint::BlockingHandoff(2),
        ] {
            for unknown in [None, Some(0)] {
                assert!(plan.wait([Some(2), unknown].into_iter()).is_none());
            }
            assert!(plan.wait(std::iter::empty()).is_none());
        }
    }
}
