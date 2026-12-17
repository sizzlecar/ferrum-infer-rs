//! Transport diagnostics for one replay round. Each explicit attempt is still
//! charged to the HTTP metrics. At most one decoded PNG counts per task.

use super::{
    invalid, ImageArrivalPolicy, ImageArrivalRecord, ImageBenchError, ImageDataset,
    ImageFailureKind, ImageRequestRecord,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

#[derive(Debug, Serialize, Deserialize)]
pub struct ImageDeliveryDiagnostics {
    /// The transport cannot decide if an edit matches the instruction.
    pub content_reviewed: bool,
    pub tasks: usize,
    /// Without an explicit ID each sample is treated as a separate task.
    pub samples_without_task_id: usize,
    pub tasks_without_deadline: usize,
    pub scheduled_retries: usize,
    pub dispatched_retries: usize,
    pub timeout_attempts: usize,
    #[serde(default)]
    pub transport_error_attempts: usize,
    /// Benchmark stop during an active exchange. See the run stop reason.
    #[serde(default)]
    pub client_cancelled_attempts: usize,
    /// Subset of unsent attempts withdrawn by a benchmark stop.
    #[serde(default)]
    pub stopped_before_dispatch: usize,
    pub http_429_attempts: usize,
    pub http_499_attempts: usize,
    pub invalid_response_attempts: usize,
    pub unsent_attempts: usize,
    pub decoded_tasks: usize,
    pub undelivered_tasks: usize,
    /// Interpolated P95 of the first decoded response per task, including late images.
    pub decoded_e2e_p95_ms: Option<f64>,
    /// Nearest-rank P95 over the same decoded tasks, including late images.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decoded_nearest_rank_e2e_p95_ms: Option<f64>,
    /// Withheld for interrupted rounds or missing task IDs and deadlines.
    pub deadlines: Option<ImageDeadlineMetrics>,
    pub receipts: Vec<ImageTaskReceipt>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ImageDeadlineMetrics {
    pub on_time_tasks: usize,
    pub late_tasks: usize,
    pub not_on_time_tasks: usize,
    pub on_time_fraction: f64,
    /// Interpolated P95 of first submission to on-time body receipt.
    pub on_time_e2e_p95_ms: Option<f64>,
    /// Nearest-rank P95 of the same on-time tasks. For three tasks this is the slowest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on_time_nearest_rank_e2e_p95_ms: Option<f64>,
    /// First submission to last logical completion or original expiration.
    pub window_ms: f64,
    pub on_time_decoded_images_per_minute: Option<f64>,
}

/// Indices refer to the original report. No user content is copied here.
#[derive(Debug, Serialize, Deserialize)]
pub struct ImageTaskReceipt {
    pub first_sample_index: usize,
    pub first_dispatch_offset_ms: Option<f64>,
    pub received_sample_index: Option<usize>,
    /// Complete body receipt, conditional on subsequent successful decoding.
    pub received_offset_ms: Option<f64>,
    pub e2e_ms: Option<f64>,
    pub deadline_offset_ms: Option<f64>,
}

/// The caller provides one complete round in dataset order, including unsent
/// arrivals. Retries are observed from the input trace, never generated here.
pub fn image_delivery_diagnostics(
    policy: &ImageArrivalPolicy,
    dataset: &ImageDataset,
    records: &[ImageRequestRecord],
    arrivals: &[ImageArrivalRecord],
) -> Result<Option<ImageDeliveryDiagnostics>, ImageBenchError> {
    let ImageArrivalPolicy::Offsets { offsets_ms, tasks } = policy else {
        return Ok(None);
    };
    policy.validate(dataset)?;
    if records.len() != offsets_ms.len() || arrivals.len() != records.len() {
        return Err(invalid("incomplete offset replay evidence"));
    }
    let mut groups = BTreeMap::new();
    let mut dispatched_ids = BTreeSet::new();
    let mut receipts: Vec<ImageTaskReceipt> = Vec::new();
    let mut samples_without_task_id = 0;
    let mut dispatched_retries = 0;
    let mut unsent_attempts = 0;
    for (i, (r, arrival)) in records.iter().zip(arrivals).enumerate() {
        if r.sample_index != i
            || r.sample_id != dataset.samples[i].id
            || r.phase != records[0].phase
            || r.repetition != records[0].repetition
        {
            return Err(invalid("replay requires one round in dataset order"));
        }
        let task = tasks.get(i);
        let group = if let Some(id) = task.and_then(|t| t.task_id.as_deref()) {
            *groups.entry(id).or_insert(receipts.len())
        } else {
            samples_without_task_id += 1;
            receipts.len()
        };
        if group == receipts.len() {
            receipts.push(ImageTaskReceipt {
                first_sample_index: i,
                first_dispatch_offset_ms: None,
                received_sample_index: None,
                received_offset_ms: None,
                e2e_ms: None,
                deadline_offset_ms: task.and_then(|t| t.deadline_offset_ms),
            });
        }
        let receipt = &mut receipts[group];
        let Some(sent) = arrival.checked_dispatch(policy, r)? else {
            unsent_attempts += 1;
            continue;
        };
        if !r
            .client_attempt_id
            .is_some_and(|id| dispatched_ids.insert(id))
        {
            return Err(invalid(
                "offset replay requires a unique ID for every dispatched attempt",
            ));
        }
        dispatched_retries += usize::from(i != receipt.first_sample_index);
        let first = receipt.first_dispatch_offset_ms.get_or_insert(sent);
        *first = first.min(sent);
        if r.succeeded() {
            let sample = &dataset.samples[i];
            let received = sent + r.e2e_ms;
            if !received.is_finite()
                || r.e2e_ms < 0.0
                || r.response_bytes == 0
                || !r.http_status.is_some_and(|s| (200..300).contains(&s))
                || !r.image.as_ref().is_some_and(|png| {
                    png.width == sample.width
                        && png.height == sample.height
                        && png.png_bytes > 0
                        && u64::from(png.width)
                            .checked_mul(u64::from(png.height))
                            .and_then(|pixels| pixels.checked_mul(4))
                            == Some(png.rgba8_bytes as u64)
                })
            {
                return Err(invalid("inconsistent decoded image or receipt evidence"));
            }
            if receipt
                .received_offset_ms
                .is_none_or(|prior| received < prior)
            {
                receipt.received_sample_index = Some(i);
                receipt.received_offset_ms = Some(received);
            }
        }
    }
    for receipt in &mut receipts {
        receipt.e2e_ms = receipt
            .received_offset_ms
            .zip(receipt.first_dispatch_offset_ms)
            .map(|(received, first)| received - first);
    }
    let mut decoded = receipts.iter().filter_map(|r| r.e2e_ms).collect::<Vec<_>>();
    let tasks_without_deadline = receipts
        .iter()
        .filter(|r| r.deadline_offset_ms.is_none())
        .count();
    let count = |kind| records.iter().filter(|r| r.failure == Some(kind)).count();
    let client_cancelled_attempts = count(ImageFailureKind::ClientCancelled);
    let stopped_before_dispatch = count(ImageFailureKind::ClientStopped);
    Ok(Some(ImageDeliveryDiagnostics {
        content_reviewed: false,
        tasks: receipts.len(),
        samples_without_task_id,
        tasks_without_deadline,
        scheduled_retries: records.len() - receipts.len(),
        dispatched_retries,
        timeout_attempts: count(ImageFailureKind::Timeout),
        transport_error_attempts: count(ImageFailureKind::Transport),
        client_cancelled_attempts,
        stopped_before_dispatch,
        http_429_attempts: records
            .iter()
            .filter(|r| r.http_status == Some(429))
            .count(),
        http_499_attempts: records
            .iter()
            .filter(|r| r.http_status == Some(499))
            .count(),
        invalid_response_attempts: count(ImageFailureKind::InvalidResponse),
        unsent_attempts,
        decoded_tasks: decoded.len(),
        undelivered_tasks: receipts.len() - decoded.len(),
        decoded_e2e_p95_ms: (!decoded.is_empty()).then(|| crate::percentile(&decoded, 0.95)),
        decoded_nearest_rank_e2e_p95_ms: nearest_rank_p95(&mut decoded),
        deadlines: if samples_without_task_id == 0
            && client_cancelled_attempts == 0
            && stopped_before_dispatch == 0
        {
            deadline_metrics(&receipts, offsets_ms)
        } else {
            None
        },
        receipts,
    }))
}

fn nearest_rank_p95(samples: &mut [f64]) -> Option<f64> {
    // ceil(0.95 * n) = n - floor(n / 20), exactly even at rank boundaries.
    let rank = samples.len() - samples.len() / 20;
    let (_, value, _) = samples.select_nth_unstable_by(rank.checked_sub(1)?, f64::total_cmp);
    Some(*value)
}

fn deadline_metrics(
    receipts: &[ImageTaskReceipt],
    offsets_ms: &[f64],
) -> Option<ImageDeadlineMetrics> {
    // Compare at the same nanosecond resolution as the dispatch clock. A
    // fractional-millisecond sum can otherwise fall just past an exact cutoff.
    let clock = |ms: f64| Duration::try_from_secs_f64(ms / 1000.0).ok();
    let mut first = Duration::MAX;
    let mut last = Duration::ZERO;
    let mut on_time = Vec::new();
    let mut late_tasks = 0;
    for task in receipts {
        let due = clock(task.deadline_offset_ms?)?;
        // An entirely unsent task still occupies its intended window.
        first = first.min(clock(
            task.first_dispatch_offset_ms
                .unwrap_or(offsets_ms[task.first_sample_index]),
        )?);
        if let Some(received) = task.received_offset_ms {
            let received = clock(received)?;
            last = last.max(received.min(due));
            if received <= due {
                on_time.push(task.e2e_ms?);
            } else {
                late_tasks += 1;
            }
        } else {
            last = last.max(due);
        }
    }
    let window_ms = last.saturating_sub(first).as_secs_f64() * 1000.0;
    Some(ImageDeadlineMetrics {
        on_time_tasks: on_time.len(),
        late_tasks,
        not_on_time_tasks: receipts.len() - on_time.len(),
        on_time_fraction: on_time.len() as f64 / receipts.len() as f64,
        on_time_e2e_p95_ms: (!on_time.is_empty()).then(|| crate::percentile(&on_time, 0.95)),
        on_time_nearest_rank_e2e_p95_ms: nearest_rank_p95(&mut on_time),
        window_ms,
        on_time_decoded_images_per_minute: (window_ms > 0.0)
            .then(|| on_time.len() as f64 * 60_000.0 / window_ms),
    })
}

#[cfg(test)]
mod tests {
    use super::nearest_rank_p95;

    #[test]
    fn p95_excludes_the_slowest_task_at_twenty_samples() {
        let mut samples = (1..=20).rev().map(f64::from).collect::<Vec<_>>();
        assert_eq!(nearest_rank_p95(&mut samples), Some(19.0));
    }
}
