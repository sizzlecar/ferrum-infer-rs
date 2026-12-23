//! Plan new auxiliary work before taking output credit or sealing membership.
//! A resident initializer can still monopolize the execution worker.
use super::*;

#[derive(Clone, Copy)]
enum Constraint {
    ReleaseResidentBatch,
    BlockingHandoff(usize),
}

/// Count only the real inspection. Staged totals include the original head.
/// Candidates still need a sealed plan and the executor's aggregate admission.
pub(super) fn trace_prefix(
    head: Uuid,
    selection: &'static str,
    prefix_limit: usize,
    inspected: usize,
    candidates: usize,
) {
    tracing::debug!(target: admission::TARGET,
        request_id = %head, decision = "cohort_prefix", selection,
        prefix_limit, inspected, candidates, "iterative admission");
}

pub(super) fn blocker<R: ServiceRequest, O: Send + 'static>(
    worker: &mut dyn BatchWorker<Request = R, Output = O>,
    running: &[Running<R, O>],
    first: &mut Pending<R, O>,
    prefix_limit: usize,
    history: &mut progress::SingleHistory,
) -> Result<Option<(Wait, Uuid)>, BatchError> {
    let head = &first.job;
    let attempt = |reason: &'static str| {
        tracing::debug!(target: admission::TARGET,
            request_id = %head.id(), decision = "cohort_decision", action = "attempt", reason,
            running_width = running.len(), prefix_limit, sample_status = "not_evaluated",
            since_enqueue_us = head.submitted.elapsed().as_micros() as u64, "iterative admission");
        Ok(None)
    };
    if running.is_empty() {
        return attempt("idle");
    }
    let prepared = first.prepared.as_mut().unwrap();
    let auxiliary = generator(worker)?;
    let constraint = if auxiliary.defer_cohort_for_denoising(prepared) {
        Constraint::ReleaseResidentBatch
    } else if let Some(steps) = auxiliary.blocking_handoff_steps(prepared) {
        Constraint::BlockingHandoff(steps)
    } else {
        return attempt("no_handoff_constraint");
    };
    let solver = worker.denoising_generator().unwrap();
    if !solver.initialization_uses_auxiliary_model() {
        return attempt("no_auxiliary_model");
    }
    let costs = match constraint {
        Constraint::BlockingHandoff(_) => measured_costs(
            running.len(),
            running
                .iter()
                .map(|lane| (lane.last_forward, lane.auxiliary_elapsed)),
        ),
        Constraint::ReleaseResidentBatch => Err(Unavailable::ResidentRelease),
    };
    let remaining = running
        .iter()
        .map(|lane| solver.remaining_denoising_steps(&lane.state));
    let evaluation = constraint.evaluate(remaining, costs.ok());
    if let (
        [lane],
        Some(evaluation),
        Constraint::BlockingHandoff(join),
        Err(Unavailable::Width(_)),
    ) = (running, evaluation, constraint, costs)
    {
        if let (Some(work), Some(auxiliary)) = (&lane.state.workload, lane.auxiliary_elapsed) {
            history.preview(
                head.id(),
                lane.job.id(),
                work,
                evaluation.longest,
                join,
                auxiliary,
            );
        }
    }
    let blocked = evaluation
        .and_then(|e| e.wait)
        .map(|(reason, index)| (reason, running[index].job.id()));
    // A repeated decision is meaningful even if the head's wait reason is unchanged.
    // "attempt" permits inspection only. It says nothing about physical capacity.
    tracing::debug!(target: admission::TARGET,
        request_id = %head.id(), decision = "cohort_decision",
        action = if blocked.is_some() { "defer" } else { "attempt" },
        reason = match blocked {
            Some((reason, _)) => reason.name(),
            None if evaluation.is_none() => "remaining_steps_unavailable",
            None => "no_deferral",
        },
        blocker_request_id = blocked.map(|(_, id)| tracing::field::display(id)),
        running_width = running.len(), prefix_limit,
        min_remaining_steps = evaluation.map(|e| e.shortest),
        max_remaining_steps = evaluation.map(|e| e.longest),
        handoff_steps = match constraint {
            Constraint::BlockingHandoff(steps) => Some(steps),
            Constraint::ReleaseResidentBatch => None,
        },
        sample_status = match costs {
            Ok(costs) if costs.step.is_zero() => "zero_duration",
            Ok(_) => "available",
            Err(Unavailable::ResidentRelease) => "resident_release",
            Err(Unavailable::Forward) => "missing_forward",
            Err(Unavailable::Width(_)) => "width_changed",
            Err(Unavailable::Auxiliary) => "missing_auxiliary",
        },
        sampled_width = match costs {
            Err(Unavailable::Width(width)) => Some(width),
            Ok(_) => Some(running.len()),
            _ => None,
        },
        forward_us = costs.ok().map(|c| c.step.as_micros() as u64),
        auxiliary_us = costs.ok().map(|c| c.auxiliary.as_micros() as u64),
        since_enqueue_us = head.submitted.elapsed().as_micros() as u64, "iterative admission");
    Ok(blocked)
}

// A forward advances every member together. Charge it once, and compare
// against the shortest observed auxiliary phase among the survivors. A
// departure invalidates the old width; a new member has no sample yet.
#[derive(Clone, Copy)]
struct Costs {
    step: Duration,
    auxiliary: Duration,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Unavailable {
    ResidentRelease,
    Forward,
    Width(usize),
    Auxiliary,
}

fn measured_costs(
    width: usize,
    samples: impl Iterator<Item = (Option<ForwardSample>, Option<Duration>)>,
) -> Result<Costs, Unavailable> {
    let mut costs = None;
    for (forward, auxiliary) in samples {
        let forward = forward.ok_or(Unavailable::Forward)?;
        if forward.width != width {
            return Err(Unavailable::Width(forward.width));
        }
        let auxiliary = auxiliary.ok_or(Unavailable::Auxiliary)?;
        costs = Some(Costs {
            step: forward.elapsed,
            auxiliary: costs.map_or(auxiliary, |prior: Costs| prior.auxiliary.min(auxiliary)),
        });
    }
    costs.ok_or(Unavailable::Forward)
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

#[derive(Clone, Copy)]
struct Evaluation {
    shortest: usize,
    longest: usize,
    wait: Option<(Wait, usize)>,
}

impl Constraint {
    /// If whole-group completion isn't cheaper, protect a short lane only
    /// when every longer lane still has a real opportunity to share work.
    fn evaluate(
        self,
        remaining: impl Iterator<Item = Option<usize>>,
        costs: Option<Costs>,
    ) -> Option<Evaluation> {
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
        let wait = match self {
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
        };
        Some(Evaluation {
            shortest: until_exit,
            longest,
            wait,
        })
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
        let costs = measured_costs(2, [sample(100), sample(200)].into_iter()).unwrap();
        let plan = |second| {
            Constraint::BlockingHandoff(2).evaluate([Some(3), second].into_iter(), Some(costs))
        };
        let measured = plan(Some(4)).unwrap();
        assert_eq!((measured.shortest, measured.longest), (3, 4));
        assert!(matches!(
            measured.wait,
            Some((Wait::ShorterThanInterruption, 1))
        ));
        assert!(plan(Some(5)).unwrap().wait.is_none());
        assert!(plan(Some(6)).unwrap().wait.is_none());
        assert!(plan(None).is_none());
        assert!(plan(Some(0)).is_none());
        assert!(matches!(
            Constraint::ReleaseResidentBatch
                .evaluate([Some(3), Some(4)].into_iter(), None)
                .unwrap()
                .wait,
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
        assert_eq!(
            measured_costs(1, [survivor].into_iter()).err(),
            Some(Unavailable::Width(2))
        );
        for (missing, cause) in [
            ((None, phase), Unavailable::Forward),
            ((step, None), Unavailable::Auxiliary),
        ] {
            let costs = measured_costs(2, [survivor, missing].into_iter());
            assert_eq!(costs.err(), Some(cause));
            assert!(Constraint::BlockingHandoff(2)
                .evaluate([Some(3), Some(4)].into_iter(), costs.ok())
                .unwrap()
                .wait
                .is_none());
        }
    }

    #[test]
    fn protecting_a_completion_preserves_every_possible_join() {
        let plan = Constraint::BlockingHandoff(2);
        let wait = |lanes: &[usize]| {
            plan.evaluate(lanes.iter().copied().map(Some), None)
                .unwrap()
                .wait
        };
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
                assert!(plan
                    .evaluate([Some(2), unknown].into_iter(), None)
                    .is_none());
            }
            assert!(plan.evaluate(std::iter::empty(), None).is_none());
        }
    }
}
