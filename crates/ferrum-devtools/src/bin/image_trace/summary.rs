//! Only render fixed labels and aggregate measurements. Trace identities, prompt
//! captures, executor payloads and benchmark request fields stay out of this view.
use ferrum_bench_core::images::continuous_trace::{
    ImageContinuousTraceAnalysis, ImageStepEvidenceStatus, ImageTraceBenchJoin, ImageTraceInterval,
    ImageTraceJoinStatus,
};
use std::io::{self, Write};

pub(super) fn write(
    out: &mut dyn Write,
    analysis: &ImageContinuousTraceAnalysis,
    joined: Option<&[ImageTraceBenchJoin]>,
) -> io::Result<()> {
    let timing = &analysis.timing;
    writeln!(
        out,
        "Image trace v{}  |  {} events  |  host timing {:?}",
        analysis.schema_version, analysis.records, timing.status
    )?;
    if let Some(joined) = joined {
        let matched = joined
            .iter()
            .filter(|j| j.status == ImageTraceJoinStatus::Matched)
            .count();
        writeln!(
            out,
            "Bench join matched {matched}/{} attempts.",
            joined.len()
        )?;
    }
    if timing.status != ImageStepEvidenceStatus::Observed {
        writeln!(out, "Timing unavailable  {:?}", timing.unavailable_reasons)?;
        if !analysis.incomplete_reasons.is_empty() {
            writeln!(out, "Incomplete trace  {:?}", analysis.incomplete_reasons)?;
        }
        return Ok(());
    }

    writeln!(
        out,
        "Timings cover the entire trace, including any warmup and unmatched requests."
    )?;
    if !timing.requests.is_empty() {
        let completed = timing
            .requests
            .iter()
            .filter(|r| r.outcome.as_deref() == Some("completed"))
            .count();
        let rejected = timing.requests.iter().filter(|r| r.never_queued).count();
        writeln!(
            out,
            "Service requests  {} total, {completed} completed, {rejected} never queued",
            timing.requests.len()
        )?;
    }
    let excluded = timing
        .phases
        .iter()
        .filter(|p| p.outcome != "completed")
        .count();
    writeln!(
        out,
        "Host wall time in ms. Excluded {excluded} failed or cancelled phase intervals."
    )?;
    writeln!(
        out,
        "Completed phases count even if the request later failed or was cancelled."
    )?;
    writeln!(
        out,
        "{:<36} {:>6} {:>11} {:>11} {:>11} {:>11} {:>11}",
        "Stage", "n", "p50", "p95", "max", "covered", "span"
    )?;
    let mut queue = Samples::default();
    for request in &timing.requests {
        if let Some(total) = request.queue_total_ns {
            queue.durations.push(total);
            queue.intervals.extend(&request.queue_intervals);
        }
    }
    queue.row(out, "queue_per_request")?;
    for name in [
        "prompt_expansion",
        "prompt_expansion_vision",
        "prompt_expansion_weight_installation",
        "reference_encoder",
        "conditioning",
        "conditioning_vision",
        "text_encoder",
        "projection",
        "refiner",
        "packed_step",
        "decoder",
    ] {
        let mut samples = Samples::default();
        if name == "packed_step" {
            for step in &timing.steps {
                samples.add(&step.interval);
            }
        } else {
            for phase in &timing.phases {
                if phase.phase == name && phase.outcome == "completed" {
                    samples.add(&phase.interval);
                }
            }
        }
        samples.row(out, name)?;
    }
    if !timing.steps.is_empty() {
        let shared = timing
            .steps
            .iter()
            .filter(|step| step.members.len() > 1)
            .count();
        writeln!(
            out,
            "Denoising  {shared}/{} packed steps shared.",
            timing.steps.len()
        )?;
    }

    let identity = analysis.identity.as_ref();
    vision(
        out,
        "Expansion",
        identity
            .and_then(|i| i.prompt_expansion.as_ref())
            .and_then(|p| p.pointer("/identity/vision_reuse"))
            .and_then(|v| v.as_str()),
        analysis
            .prompt_expansion_observations
            .iter()
            .filter_map(|o| o.vision_binding.as_ref().map(|v| v.reused)),
    )?;
    let main_policy = identity.and_then(|i| i.pipeline["main_vision_reuse"].as_str());
    if main_policy == Some("exact_image_within_request") {
        writeln!(
            out,
            "Main vision reuse  exact image within request, per-picture counts n/a in trace. See ferrum.h3.main_vision debug logs."
        )?;
    } else {
        vision(
            out,
            "Main",
            main_policy,
            timing
                .phases
                .iter()
                .filter_map(|p| p.main_vision_binding.as_ref().map(|v| v.reused)),
        )?;
    }
    writeln!(
        out,
        "Queue totals include requeues for all queued requests, even failed or cancelled ones."
    )?;
    writeln!(
        out,
        "Prompt expansion percentiles count each participant with a completed phase. Each cold weight installation and packed step counts once."
    )?;
    writeln!(
        out,
        "Covered merges overlaps within each row. Span includes gaps."
    )?;
    writeln!(
        out,
        "Shared intervals overlap across requests. Nested stages overlap their parents."
    )?;
    write!(
        out,
        "Do not add these durations or interpret them as GPU time. n/a means no observation."
    )
}

fn vision(
    out: &mut dyn Write,
    label: &str,
    policy: Option<&str>,
    receipts: impl Iterator<Item = bool>,
) -> io::Result<()> {
    let policy = match policy {
        Some("off") => "off (bypass)",
        Some("exact_image_within_cohort") => "exact image within cohort",
        _ => "unknown",
    };
    let (mut hits, mut computed) = (0, 0);
    for reused in receipts {
        if reused {
            hits += 1;
        } else {
            computed += 1;
        }
    }
    write!(out, "{label} vision reuse  {policy}, ")?;
    if hits + computed == 0 {
        writeln!(out, "binding receipts n/a")
    } else {
        writeln!(
            out,
            "hits={hits}, computed={computed} (observed bindings only)"
        )
    }
}

#[derive(Default)]
struct Samples<'a> {
    durations: Vec<u64>,
    intervals: Vec<&'a ImageTraceInterval>,
}

impl<'a> Samples<'a> {
    fn add(&mut self, interval: &'a ImageTraceInterval) {
        self.durations.push(interval.duration_ns);
        self.intervals.push(interval);
    }

    /// Count time in overlapping windows just once, including shared prompt
    /// expansion spans that open per participant and close on a common fence.
    fn coverage(&mut self) -> Option<(u64, u64)> {
        self.intervals.sort_unstable_by_key(|i| i.start_ns);
        let first = self.intervals.first()?.start_ns;
        let mut end = first;
        let mut covered = 0;
        for interval in &self.intervals {
            covered += interval.end_ns.saturating_sub(end.max(interval.start_ns));
            end = end.max(interval.end_ns);
        }
        Some((covered, end - first))
    }

    fn row(mut self, out: &mut dyn Write, name: &str) -> io::Result<()> {
        let Some((covered, span)) = self.coverage() else {
            return writeln!(out, "{name:<36} {:>6}", "n/a");
        };
        self.durations.sort_unstable();
        let n = self.durations.len();
        let rank = |percent: usize| self.durations[(n * percent).div_ceil(100) - 1];
        write!(out, "{name:<36} {n:>6}")?;
        for ns in [rank(50), rank(95), rank(100), covered, span] {
            if (1..1000).contains(&ns) {
                write!(out, " {:>11}", "<0.001")?;
            } else {
                write!(out, " {:>11.3}", ns as f64 / 1e6)?;
            }
        }
        writeln!(out)
    }
}

#[cfg(test)]
#[path = "summary_tests.rs"]
mod tests;
