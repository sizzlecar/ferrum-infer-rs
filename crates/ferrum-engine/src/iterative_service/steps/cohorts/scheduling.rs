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
    let costs = match constraint {
        Constraint::BlockingHandoff(_) => measured_costs(
            running.len(),
            running
                .iter()
                .map(|lane| (lane.last_forward, lane.auxiliary_elapsed)),
        ),
        Constraint::ReleaseResidentBatch => None,
    };
    let remaining = running
        .iter()
        .map(|lane| solver.remaining_denoising_steps(&lane.state));
    Ok(constraint
        .wait(remaining, costs)
        .map(|(reason, index)| (reason, running[index].job.id())))
}

// A forward advances every member together. Charge it once, and compare
// against the shortest observed auxiliary phase among the survivors. A
// departure invalidates the old width; a new member has no sample yet.
#[derive(Clone, Copy)]
struct Costs {
    step: Duration,
    auxiliary: Duration,
}

fn measured_costs(
    width: usize,
    samples: impl Iterator<Item = (Option<ForwardSample>, Option<Duration>)>,
) -> Option<Costs> {
    let mut costs = None;
    for (forward, auxiliary) in samples {
        let forward = forward.filter(|sample| sample.width == width)?;
        let auxiliary = auxiliary?;
        costs = Some(Costs {
            step: forward.elapsed,
            auxiliary: costs.map_or(auxiliary, |prior: Costs| prior.auxiliary.min(auxiliary)),
        });
    }
    costs
}

fn shorter_than_interruption(join: usize, n: usize, costs: Option<Costs>) -> bool {
    let Some(Costs { step, auxiliary }) = costs else {
        return false;
    };
    n > join
        && !step.is_zero()
        && u32::try_from(n)
            .ok()
            .and_then(|n| step.checked_mul(n))
            .is_some_and(|work| work < auxiliary)
}

impl Constraint {
    /// If whole-group completion isn't cheaper, protect a short lane only
    /// when every longer lane still has a real opportunity to share work.
    fn wait(
        self,
        remaining: impl Iterator<Item = Option<usize>>,
        costs: Option<Costs>,
    ) -> Option<(Wait, usize)> {
        let mut earliest = None;
        let mut join_slack = None;
        let mut longest = 0;
        let mut last = 0;
        for (index, count) in remaining.enumerate() {
            let steps = count.filter(|n| *n > 0)?;
            if steps > longest {
                longest = steps;
                last = index;
            }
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
            // Prefer completing the whole group only with positive, known
            // remaining counts. Re-evaluate after one real forward.
            Self::BlockingHandoff(join) if shorter_than_interruption(join, longest, costs) => {
                Some((Wait::ShorterThanInterruption, last))
            }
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
        let plan = |n, step| {
            shorter_than_interruption(
                2,
                n,
                Some(Costs {
                    step,
                    auxiliary: Duration::from_millis(100),
                }),
            )
        };
        let step = Duration::from_millis(20);
        assert!(plan(4, step));
        assert!(!plan(5, step));
        assert!(!plan(6, step));
        assert!(!plan(2, step));
        assert!(!plan(4, Duration::ZERO));
        assert!(!plan(4, Duration::MAX));
        assert!(!plan(usize::MAX, step));
        assert!(!shorter_than_interruption(2, 4, None));
    }

    #[test]
    fn packed_forward_is_charged_once_but_must_cover_the_last_lane() {
        let step = Some(ForwardSample {
            width: 2,
            elapsed: Duration::from_millis(20),
        });
        let sample = |ms| (step, Some(Duration::from_millis(ms)));
        let costs = measured_costs(2, [sample(100), sample(200)].into_iter());
        let wait =
            |second| Constraint::BlockingHandoff(2).wait([Some(3), second].into_iter(), costs);
        assert!(matches!(
            wait(Some(4)),
            Some((Wait::ShorterThanInterruption, 1))
        ));
        assert!(wait(Some(5)).is_none());
        assert!(wait(Some(6)).is_none());
        assert!(wait(None).is_none());
        assert!(wait(Some(0)).is_none());
        assert!(matches!(
            Constraint::ReleaseResidentBatch.wait([Some(3), Some(4)].into_iter(), costs),
            Some((Wait::DeferForDenoising, 0))
        ));
    }

    #[test]
    fn changed_membership_or_unmeasured_phase_disables_cost_estimation() {
        let step = Some(ForwardSample {
            width: 2,
            elapsed: Duration::from_millis(20),
        });
        let phase = Some(Duration::from_millis(100));
        let survivor = (step, phase);
        assert!(measured_costs(1, [survivor].into_iter()).is_none());
        for missing in [(None, phase), (step, None)] {
            let costs = measured_costs(2, [survivor, missing].into_iter());
            assert!(costs.is_none());
            assert!(Constraint::BlockingHandoff(2)
                .wait([Some(3), Some(4)].into_iter(), costs)
                .is_none());
        }
    }

    #[test]
    fn protecting_a_completion_preserves_every_possible_join() {
        let plan = Constraint::BlockingHandoff(2);
        let wait = |lanes: &[usize]| plan.wait(lanes.iter().copied().map(Some), None);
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
                assert!(plan.wait([Some(2), unknown].into_iter(), None).is_none());
            }
            assert!(plan.wait(std::iter::empty(), None).is_none());
        }
    }
}
