//! Absolute request clocks shared by the benchmark client and report reader.

use super::{
    invalid, ImageBenchError, ImageDataset, ImageFailureKind, ImageRequestPhase, ImageRequestRecord,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ImageArrivalPolicy {
    #[default]
    ClosedLoop,
    Burst,
    FixedInterval {
        interval_ms: f64,
    },
    /// One absolute offset per sample, in dataset order, from each round start.
    Offsets {
        offsets_ms: Vec<f64>,
        /// Empty for a trace without task metadata. Otherwise one per sample.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        tasks: Vec<ImageTaskPlan>,
    },
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageTaskPlan {
    /// Opaque identifier shared by explicit attempts of one task, per round.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    /// Absolute offset from round start. A retry cannot reset the deadline.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deadline_offset_ms: Option<f64>,
}

impl ImageArrivalPolicy {
    pub fn validate(&self, dataset: &ImageDataset) -> Result<(), ImageBenchError> {
        let sample_count = dataset.samples.len();
        match self {
            Self::ClosedLoop | Self::Burst => return Ok(()),
            Self::FixedInterval { .. } => {
                if self.offset(1).is_none_or(|interval| interval.is_zero()) {
                    return Err(invalid(
                        "arrival interval must be finite and at least one nanosecond",
                    ));
                }
            }
            Self::Offsets { offsets_ms, tasks } => {
                if offsets_ms.len() != sample_count || offsets_ms.is_empty() {
                    return Err(invalid("expected exactly one arrival offset per sample"));
                }
                let mut previous = 0.0;
                for &offset in offsets_ms {
                    if !offset.is_finite() || offset < previous {
                        return Err(invalid(
                            "arrival offsets must be finite, nonnegative and nondecreasing",
                        ));
                    }
                    previous = offset;
                }
                if !tasks.is_empty() {
                    validate_tasks(dataset, offsets_ms, tasks)?;
                }
            }
        }
        // Monotonicity means the final arrival bounds every addition.
        self.offset(sample_count.saturating_sub(1))
            .and_then(|last| Instant::now().checked_add(last))
            .ok_or_else(|| invalid("arrival schedule exceeds the clock range"))?;
        Ok(())
    }

    pub fn offset(&self, sample_index: usize) -> Option<Duration> {
        match self {
            Self::ClosedLoop => None,
            Self::Burst => Some(Duration::ZERO),
            Self::FixedInterval { interval_ms } => {
                Duration::try_from_secs_f64(interval_ms / 1000.0)
                    .ok()?
                    .checked_mul(u32::try_from(sample_index).ok()?)
            }
            Self::Offsets { offsets_ms, .. } => {
                Duration::try_from_secs_f64(offsets_ms.get(sample_index)? / 1000.0).ok()
            }
        }
    }

    pub fn is_open_loop(&self) -> bool {
        !matches!(self, Self::ClosedLoop)
    }
}

fn validate_tasks(
    dataset: &ImageDataset,
    offsets_ms: &[f64],
    tasks: &[ImageTaskPlan],
) -> Result<(), ImageBenchError> {
    if tasks.len() != offsets_ms.len() {
        return Err(invalid(
            "expected one task declaration per scheduled sample",
        ));
    }
    let mut first = BTreeMap::new();
    for (i, task) in tasks.iter().enumerate() {
        let initial = if let Some(id) = &task.task_id {
            if id.trim().is_empty() || id.len() > 256 {
                return Err(invalid("task IDs must be nonblank and at most 256 bytes"));
            }
            *first.entry(id).or_insert(i)
        } else {
            i
        };
        if task.deadline_offset_ms.is_some_and(|end| {
            Duration::try_from_secs_f64(end / 1000.0).is_err() || end <= offsets_ms[initial]
        }) {
            return Err(invalid(
                "the task deadline must follow its first scheduled submission",
            ));
        }
        let original = &dataset.samples[initial];
        let sample = &dataset.samples[i];
        if task.deadline_offset_ms != tasks[initial].deadline_offset_ms
            || (original.width, original.height) != (sample.width, sample.height)
        {
            return Err(invalid(
                "retries must retain the original deadline and output dimensions",
            ));
        }
    }
    Ok(())
}

/// Clock evidence for every intended arrival, including client-capacity drops.
/// IDs align with request records. None means no HTTP send was initiated.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageArrivalRecord {
    pub sample_index: usize,
    pub phase: ImageRequestPhase,
    pub repetition: usize,
    pub scheduled_offset_ms: Option<f64>,
    pub dispatched_offset_ms: Option<f64>,
    /// Actual dispatch lateness, distinct from server queue latency.
    pub dispatch_lag_ms: Option<f64>,
}

impl ImageArrivalRecord {
    /// Cross-check the recorded clock and request identity, including drops.
    pub(super) fn checked_dispatch(
        &self,
        policy: &ImageArrivalPolicy,
        request: &ImageRequestRecord,
    ) -> Result<Option<f64>, ImageBenchError> {
        let planned = policy
            .offset(request.sample_index)
            .map(|d| d.as_secs_f64() * 1000.0);
        let unsent = matches!(
            request.failure,
            Some(ImageFailureKind::ClientCapacity | ImageFailureKind::ClientStopped)
        );
        // Allow only round-off in converting nanoseconds to JSON milliseconds.
        let close = |a: f64, b: f64| {
            a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1.0)
        };
        let scheduled = match (self.scheduled_offset_ms, planned) {
            (None, None) => !policy.is_open_loop(),
            (Some(actual), Some(expected)) => close(actual, expected),
            _ => false,
        };
        let valid_clock = match (self.dispatched_offset_ms, self.dispatch_lag_ms, planned) {
            (None, None, _) => {
                unsent
                    && request.client_attempt_id.is_none()
                    && request.http_status.is_none()
                    && request.image.is_none()
            }
            (Some(sent), Some(lag), Some(start)) => {
                !unsent && sent >= 0.0 && lag >= 0.0 && close(sent, start + lag)
            }
            (Some(sent), None, None) => !unsent && sent.is_finite() && sent >= 0.0,
            _ => false,
        };
        if self.phase != request.phase
            || self.repetition != request.repetition
            || self.sample_index != request.sample_index
            || !scheduled
            || !valid_clock
        {
            return Err(invalid(
                "arrival disagrees with declared schedule or request",
            ));
        }
        Ok(self.dispatched_offset_ms)
    }
}
