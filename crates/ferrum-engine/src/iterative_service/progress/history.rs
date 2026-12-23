//! Shadow observations for a packed batch shrinking to a single request.
//! Scoped to one worker invocation, so an idle service, reload or generator
//! change starts cold. No history lookup affects ordering or admission.
use super::*;

pub(crate) struct SingleWork {
    shape: Vec<usize>,
    rows: u64,
}

impl SingleWork {
    pub(crate) fn new(shape: Vec<usize>, rows: u64) -> Option<Arc<Self>> {
        (!shape.is_empty() && rows != 0).then(|| Arc::new(Self { shape, rows }))
    }
}

struct Sample {
    at: Instant,
    work: Arc<SingleWork>,
    elapsed: Duration,
}

#[derive(Default)]
pub(crate) struct SingleHistory {
    samples: VecDeque<Sample>,
    pending: Option<Forecast>,
}

struct Forecast {
    head: Uuid,
    survivor: Uuid,
    estimate: Estimate,
}

struct Estimate {
    rows: u64,
    count: usize,
    min: Duration,
    max: Duration,
}

impl SingleHistory {
    // Diagnostic retention bounds. The table owns no pipeline or job handles.
    const LIMIT: usize = 32;
    const MAX_AGE: Duration = Duration::from_secs(60);

    fn estimate(&self, work: &SingleWork, now: Instant) -> Option<Estimate> {
        // Report the nearest observed row count separately. Never interpret
        // a nearby size as an exact sample or divide a shared forward by width.
        let samples = self.samples.iter().rev().filter(|sample| {
            sample.work.shape == work.shape && now.duration_since(sample.at) <= Self::MAX_AGE
        });
        let rows = samples
            .clone()
            .min_by_key(|s| s.work.rows.abs_diff(work.rows))?
            .work
            .rows;
        let mut estimate = Estimate {
            rows,
            count: 0,
            min: Duration::MAX,
            max: Duration::ZERO,
        };
        for sample in samples.filter(|s| s.work.rows == rows) {
            estimate.count += 1;
            estimate.min = estimate.min.min(sample.elapsed);
            estimate.max = estimate.max.max(sample.elapsed);
        }
        Some(estimate)
    }

    fn take_forecast(&mut self, id: Uuid, prior: Option<usize>) -> Option<Forecast> {
        self.pending
            .take()
            .filter(|forecast| forecast.survivor == id && prior.is_some_and(|width| width > 1))
    }

    pub(crate) fn completed<R: ServiceRequest, O>(
        &mut self,
        running: &[steps::Running<R, O>],
        elapsed: Option<Duration>,
    ) {
        if let ([lane], Some(elapsed)) = (running, elapsed) {
            if let Some(work) = &lane.state.workload {
                if !lane.job.cancelled.load(Ordering::Acquire) {
                    self.record(
                        work,
                        elapsed,
                        lane.last_forward.map(|s| s.width),
                        lane.job.id(),
                    );
                    return;
                }
            }
        }
        // A join or cancellation invalidates the proposed next single step.
        self.pending = None;
    }

    fn record(
        &mut self,
        work: &Arc<SingleWork>,
        elapsed: Duration,
        prior: Option<usize>,
        id: Uuid,
    ) {
        let forecast = self.take_forecast(id, prior);
        if elapsed.is_zero() {
            return;
        }
        // Keep the first step after a membership change out of steady samples.
        if prior != Some(1) {
            if let Some(Forecast { head, estimate, .. }) = forecast {
                tracing::debug!(target: TARGET, request_id = %id, phase = "single_after_shrink",
                    head_id = %head, rows = work.rows, sampled_rows = estimate.rows,
                    actual_us = elapsed.as_micros() as u64,
                    error_vs_max_us = elapsed.as_micros() as i128 - estimate.max.as_micros() as i128,
                    "iterative progress");
            }
            return;
        }
        if self.samples.len() == Self::LIMIT {
            self.samples.pop_front();
        }
        self.samples.push_back(Sample {
            at: Instant::now(),
            work: work.clone(),
            elapsed,
        });
    }

    pub(crate) fn preview(
        &mut self,
        head: Uuid,
        survivor: Uuid,
        work: &SingleWork,
        steps: usize,
        join: usize,
        auxiliary: Duration,
    ) {
        self.pending = None;
        let Some(estimate) = self.estimate(work, Instant::now()) else {
            tracing::debug!(target: TARGET, request_id = %head, survivor_id = %survivor,
                phase = "single_forecast", rows = work.rows, samples = 0, "iterative progress");
            return;
        };
        // Model only the survivor's remaining forwards. The previous
        // auxiliary duration is the existing policy's comparator, not a
        // prediction of the queued prefix, swapping or final delivery.
        let remaining = u32::try_from(steps)
            .ok()
            .and_then(|n| estimate.max.checked_mul(n));
        tracing::debug!(target: TARGET, request_id = %head, survivor_id = %survivor,
            phase = "single_forecast", rows = work.rows, sampled_rows = estimate.rows,
            samples = estimate.count, min_us = estimate.min.as_micros() as u64,
            max_us = estimate.max.as_micros() as u64, steps, handoff_steps = join,
            remaining_us = remaining.map(|d| d.as_micros() as u64),
            prior_auxiliary_us = auxiliary.as_micros() as u64,
            shorter_than_interruption = remaining.map(|d| steps > join && d < auxiliary),
            "iterative progress");
        self.pending = Some(Forecast {
            head,
            survivor,
            estimate,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forecast_belongs_only_to_the_next_matching_survivor_forward() {
        let mut history = SingleHistory::default();
        let work = SingleWork::new(vec![1], 17).unwrap();
        let survivor = Uuid::from_u128(1);
        let other = Uuid::from_u128(2);
        let step = Duration::from_millis(5);
        history.record(&work, step, Some(1), other);
        assert!(history.take_forecast(survivor, Some(2)).is_none());
        for (id, width) in [(other, 2), (survivor, 1)] {
            history.preview(other, survivor, &work, 5, 3, step * 10);
            assert!(history.take_forecast(id, Some(width)).is_none());
            assert!(history.take_forecast(survivor, Some(2)).is_none());
        }
        history.preview(other, survivor, &work, 5, 3, step * 10);
        history.samples.clear();
        let saved = history.take_forecast(survivor, Some(2)).unwrap();
        assert_eq!((saved.head, saved.estimate.max), (other, step));
        assert!(history.take_forecast(survivor, Some(2)).is_none());
    }

    #[test]
    fn only_steady_single_samples_with_matching_shape_survive() {
        let mut history = SingleHistory::default();
        let work = |size, rows| SingleWork::new(vec![size], rows).unwrap();
        let a = work(20, 90);
        let record = |h: &mut SingleHistory, prior, n, ms| {
            h.record(&work(20, n), Duration::from_millis(ms), prior, Uuid::nil());
        };
        record(&mut history, None, 90, 7);
        record(&mut history, Some(2), 90, 5);
        record(&mut history, Some(1), 90, 0);
        assert!(history.estimate(&a, Instant::now()).is_none());
        record(&mut history, Some(1), 90, 5);
        record(&mut history, Some(1), 90, 3);
        record(&mut history, Some(1), 100, 10);
        let now = Instant::now();
        assert!(history.estimate(&work(21, 90), now).is_none());
        let near = history.estimate(&work(20, 91), now).unwrap();
        assert_eq!((near.rows, near.count), (90, 2));
        assert_eq!((near.min.as_millis(), near.max.as_millis()), (3, 5));
        assert_eq!(history.estimate(&work(20, 100), now).unwrap().rows, 100);
        assert!(history
            .estimate(&a, now + SingleHistory::MAX_AGE + Duration::from_secs(1))
            .is_none());
        for _ in 0..SingleHistory::LIMIT {
            record(&mut history, Some(1), 100, 11);
        }
        assert_eq!(history.estimate(&a, Instant::now()).unwrap().rows, 100);
    }
}
