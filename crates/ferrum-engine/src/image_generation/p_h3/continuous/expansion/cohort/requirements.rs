//! One sequential visual/causal phase, with per-member immutable inputs kept
//! through later vision producers. Original ingress and output credits are
//! outside this grant. Materializer leases and conversion peaks stay distinct.
use super::*;
use crate::image_generation::p_h3::expansion::vision::ExpansionVisionHostRequirements;

pub(super) struct VisualRequirements {
    pub report: Option<ExpansionVisionHostRequirements>,
    pub decoded_rgba: usize,
    pub persistent_input: usize,
}
impl VisualRequirements {
    fn host_demand(&self) -> (ExecutionHostBudget, usize, usize, usize) {
        match &self.report {
            Some(report) => (
                report.budget,
                report.materializer_additional_bytes(),
                self.decoded_rgba,
                self.persistent_input,
            ),
            None => (ExecutionHostBudget::default(), 0, 0, self.persistent_input),
        }
    }
}
pub(super) enum LatePlan {
    /// No speculative allocation. Only a real FIFO arrival can resize this
    /// group, once, before its native execution authority is installed.
    BeforeInstall,
    Reserved(Box<PreparedExpansionCohort>),
}

pub(super) struct CohortRequirements {
    pub budget: ExecutionHostBudget,
    attached: ExecutionHostBudget,
    pub peak: AuxiliaryPeak,
    pub causal: ExpansionHostRequirements,
    // Sizing metadata never enters the real member or cancellation lists.
    pub late: Option<LatePlan>,
    _visual: Vec<ExpansionVisionHostRequirements>,
}
impl CohortRequirements {
    pub fn new(causal: ExpansionHostRequirements, visual: Vec<VisualRequirements>) -> Result<Self> {
        let producers = || visual.iter().map(VisualRequirements::host_demand);
        let budget = sequential_budget(
            causal.budget,
            causal.materializer_additional_bytes(),
            producers(),
        )?;
        let attached = sequential_budget(causal.attached_budget(), 0, producers())?;
        let leases = visual
            .into_iter()
            .filter_map(|member| member.report)
            .collect::<Vec<_>>();
        let peak = AuxiliaryPeak {
            program: causal.startup_device_bytes,
            program_static: causal.static_bytes,
            producer: leases
                .iter()
                .map(|report| report.startup_device_bytes)
                .max()
                .unwrap_or(0),
        };
        Ok(Self {
            budget,
            attached,
            peak,
            causal,
            late: None,
            _visual: leases,
        })
    }
    pub fn claims(&self, reuse: bool) -> [(HostMemoryClass, usize); 4] {
        if reuse { self.attached } else { self.budget }.claims()
    }
}

fn sequential_budget(
    causal: ExecutionHostBudget,
    causal_materializer: usize,
    visual: impl Iterator<Item = (ExecutionHostBudget, usize, usize, usize)>,
) -> Result<ExecutionHostBudget> {
    let mut budget = causal;
    let mut retained_input = 0usize;
    let mut persistent_weights = causal_materializer;
    let mut transient_weights = causal
        .weights
        .checked_sub(causal_materializer)
        .context("causal weight budget excludes its materializer")?;
    for (report, persistent, decoded_rgba, persistent_input) in visual {
        budget.input = budget.input.max(
            retained_input
                .checked_add(decoded_rgba)
                .and_then(|n| n.checked_add(report.input))
                .context("cohort retained inputs and visual preprocessing overflow")?,
        );
        retained_input = retained_input
            .checked_add(persistent_input)
            .context("cohort retained visual inputs overflow")?;
        budget.input = budget.input.max(retained_input);
        budget.output = budget.output.max(report.output);
        budget.staging = budget.staging.max(report.staging);
        persistent_weights = persistent_weights
            .checked_add(persistent)
            .context("cohort materializer backing overflows")?;
        transient_weights = transient_weights.max(
            report
                .weights
                .checked_sub(persistent)
                .context("visual weight budget excludes its materializer")?,
        );
    }
    budget.weights = persistent_weights
        .checked_add(transient_weights)
        .context("cohort WeightBacking capacity overflows")?;
    Ok(budget)
}
#[cfg(test)]
mod tests;
