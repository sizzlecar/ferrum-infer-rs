//! Bind a replay clock to the same ordered sample IDs before starting HTTP.

use super::{read_input, ImageArrivalPolicy, ImageDataset};
use anyhow::{ensure, Context};
use clap::ValueEnum;
use ferrum_bench_core::images::ImageTaskPlan;
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum)]
pub enum ImageArrivalMode {
    #[default]
    ClosedLoop,
    Burst,
    FixedInterval,
    Offsets,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SampleOffset {
    sample_id: String,
    offset_ms: f64,
    task_id: Option<String>,
    deadline_offset_ms: Option<f64>,
}

impl ImageArrivalMode {
    pub(super) fn policy(
        self,
        interval_ms: Option<f64>,
        offsets: Option<&Path>,
        maximum_bytes: usize,
        dataset: &ImageDataset,
    ) -> anyhow::Result<ImageArrivalPolicy> {
        let policy = match (self, interval_ms, offsets) {
            (Self::ClosedLoop, None, None) => ImageArrivalPolicy::ClosedLoop,
            (Self::Burst, None, None) => ImageArrivalPolicy::Burst,
            (Self::FixedInterval, Some(interval_ms), None) => {
                ImageArrivalPolicy::FixedInterval { interval_ms }
            }
            (Self::Offsets, None, Some(path)) => {
                let bytes = read_input(path, maximum_bytes, "arrival offsets")?;
                let entries: Vec<SampleOffset> =
                    serde_json::from_slice(&bytes).context("invalid arrival offsets JSON")?;
                ensure!(
                    entries
                        .iter()
                        .map(|entry| &entry.sample_id)
                        .eq(dataset.samples.iter().map(|sample| &sample.id)),
                    "arrival offsets must match every sample ID in dataset order"
                );
                let offsets_ms = entries.iter().map(|entry| entry.offset_ms).collect();
                let tasks = if entries.iter().any(|e| e.task_id.is_some() || e.deadline_offset_ms.is_some()) {
                    entries.into_iter().map(|e| ImageTaskPlan {
                        task_id: e.task_id,
                        deadline_offset_ms: e.deadline_offset_ms,
                    }).collect()
                } else {
                    Vec::new()
                };
                ImageArrivalPolicy::Offsets { offsets_ms, tasks }
            }
            (Self::Offsets, _, None) | (_, _, Some(_)) => anyhow::bail!(
                "use --arrival-offsets only with --arrival-mode offsets and no --arrival-interval-ms"
            ),
            _ => anyhow::bail!(
                "--arrival-interval-ms is required only with --arrival-mode fixed-interval"
            ),
        };
        policy.validate(dataset)?;
        Ok(policy)
    }
}
