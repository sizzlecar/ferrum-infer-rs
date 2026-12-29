//! A sealed auxiliary cohort retires each visual producer before installing
//! its one causal owner. Original members survive filtering and downstream handoff.
use super::*;
use crate::image_generation::p_h3::expansion::cohort::{
    ExpansionCohortProgress, ExpansionParticipantResult, LateMemberWindow, PreparedExpansionCohort,
};
use crate::image_generation::p_h3::expansion::product::ProductExpansionCohort;
use crate::image_generation::p_h3::PH3ImagePromptExpansionScheduling;
use crate::image_generation::service::{
    ImageDenoisingBatch, ImageInitializationCohortCompletion, ImageInitializationCohortGenerator,
    ImageInitializationCohortMember, ImageInitializationCohortOutcome,
    ImageInitializationCohortProgress, ImageInitializationCohortRequest,
};
use crate::image_generation::ImageStage;
use std::time::Instant;
use uuid::Uuid;
mod admission;
mod requirements;
mod selection;
mod state;
pub(super) mod synchronous;
#[cfg(test)]
mod tests;
use requirements::{CohortRequirements, LatePlan, VisualRequirements};
use state::{Cohort, CohortFailure, CohortPhase};

struct Member {
    request_id: Uuid,
    correlation: Option<ferrum_types::ImageRequestCorrelation>,
    identity: IngressIdentity,
    job: u64,
    output_credit: usize,
    ingress_backing_bytes: usize,
    prompt_trace: Option<u64>,
}
pub(super) struct PreparedCohort<R: DeviceRuntime> {
    late_preflight: Option<Arc<PreflightSlot<R>>>,
    pipeline: Arc<()>,
    assets: Arc<NativeTextExpansion>,
    prepared: Option<PreparedExpansionCohort>,
    visuals: Vec<Option<PreparedVisual<R>>>,
    requirements: CohortRequirements,
    phase: Option<HostMemoryScope>,
    members: Vec<Member>,
    receipts: Vec<ImageStageReceipt>,
}
fn cohort_preparation<R: DeviceRuntime>(
    prepared: &mut ImageBatchPreparation,
) -> InitResult<Option<&mut PreparedExpansion<R>>> {
    Ok(match prepared.get_mut::<PreparedInitialization<R>>()? {
        PreparedInitialization::Expansion(expansion) if expansion.phase.is_none() => {
            Some(expansion)
        }
        _ => None,
    })
}

// Use the first member's compiled peak as a lower bound. A cold refusal,
// reclaimable idle weights or an uncertain physical observation must not
// trigger deferral. Aggregate admission still checks the final cohort.
fn requires_denoiser_release(
    capacity: u64,
    opaque_allowance: u64,
    startup_peak: u64,
    pinned_denoiser: Option<u64>,
) -> bool {
    capacity
        .checked_sub(opaque_allowance)
        .and_then(|available| available.checked_sub(startup_peak))
        .is_some_and(|remaining| pinned_denoiser.is_some_and(|bytes| bytes > remaining))
}

// Only the unbound, original head can carry its own preflight into staging.
// A different prefix always computes a fresh aggregate causal budget.
enum CohortInputs<'a, R: DeviceRuntime> {
    VisualHead(&'a PreparedExpansion<R>),
    Group(&'a NativeTextExpansion, Vec<PreparedTextExpansion>),
}

impl<R: DeviceRuntime> PH3ImagePipeline<R> {
    pub(super) fn late_preflight_slot<'a>(
        &self,
        owner: &'a ImageRequestInitialization,
    ) -> Option<&'a PreflightSlot<R>> {
        let cohort = owner.get::<Cohort<R>>().ok()?;
        let slot = cohort.late_preflight.as_deref()?;
        let configured = self.execution.sources.assets.expansion.as_ref()?;
        if cohort.stage != CohortPhase::Native
            || !Arc::ptr_eq(&configured.assets, &cohort.assets)
            || !self.late_member_allowed(cohort)
        {
            return None;
        }
        Some(slot)
    }

    pub(in crate::image_generation::p_h3::continuous) fn release_late_preflight(
        &self,
        owner: &mut ImageRequestInitialization,
    ) {
        if let Ok(cohort) = owner.get_mut::<Cohort<R>>() {
            if Arc::ptr_eq(
                &cohort.pipeline,
                &self.execution.service_preparation_identity,
            ) {
                cohort.late_preflight = None;
            }
        }
    }

    fn plan_cohort<'a>(
        &self,
        inputs: CohortInputs<'_, R>,
        visuals: impl Iterator<Item = Option<&'a PreparedVisual<R>>>,
    ) -> InitResult<(PreparedExpansionCohort, CohortRequirements)> {
        let (assets, preparations, original) = match inputs {
            CohortInputs::VisualHead(head) => {
                let candidate = head
                    .prepared
                    .candidate_metadata()
                    .map_err(|e| preparation_error(e.into()))?;
                (
                    head.assets.as_ref(),
                    vec![candidate],
                    Some(&head.requirements.causal),
                )
            }
            CohortInputs::Group(assets, preparations) => (assets, preparations, None),
        };
        let mut prepared = assets
            .prepare_cohort(preparations)
            .map_err(|e| preparation_error(e.into()))?;
        let host = &self.execution.host;
        let causal = match original.and_then(|budget| budget.for_staged_head(&prepared)) {
            Some(budget) => budget,
            None => assets
                .program_requirements(
                    &self.expansion_composition(),
                    ExpansionPlanRef::Cohort(&prepared),
                    host,
                    self.execution.resident_stages.auxiliary.ready(),
                )
                .map_err(|e| preparation_error(e.into()))?,
        };
        let requirements = self.cohort_requirements(causal, &mut prepared, visuals)?;
        Ok((prepared, requirements))
    }

    fn cohort_requirements<'a>(
        &self,
        causal: ExpansionHostRequirements,
        prepared: &mut PreparedExpansionCohort,
        visuals: impl Iterator<Item = Option<&'a PreparedVisual<R>>>,
    ) -> InitResult<CohortRequirements> {
        let host = &self.execution.host;
        let visual_requirements = prepared
            .requests_mut()
            .iter()
            .zip(visuals)
            .map(|(request, producer)| -> Result<_> {
                // A bound head still owns its exact causal input even though
                // its visual producer has closed. Text-only inputs cost zero.
                Ok(VisualRequirements {
                    report: producer
                        .map(|visual| visual.requirements(host))
                        .transpose()?,
                    decoded_rgba: producer
                        .map(|visual| visual.decoded_backing_bytes(host))
                        .transpose()?
                        .unwrap_or(0),
                    persistent_input: request.retained_visual_input_bytes(host)?,
                })
            })
            .collect::<Result<Vec<_>>>()
            .map_err(preparation_error)?;
        CohortRequirements::new(causal, visual_requirements).map_err(preparation_error)
    }
}

impl<R: DeviceRuntime> ImageInitializationCohortGenerator for PH3ImagePipeline<R> {
    fn maximum_initialization_cohort_members(
        &mut self,
        prepared: &mut ImageBatchPreparation,
    ) -> InitResult<usize> {
        Ok(if cohort_preparation::<R>(prepared)?.is_some() {
            self.execution.config.maximum_batch_size
        } else {
            0
        })
    }
    fn defer_cohort_for_denoising(&mut self, prepared: &mut ImageBatchPreparation) -> bool {
        let Ok(Some(first)) = cohort_preparation::<R>(prepared) else {
            return false;
        };
        first.assets.scheduling == PH3ImagePromptExpansionScheduling::DrainBeforeSwap
            && Arc::ptr_eq(
                &first.pipeline,
                &self.execution.service_preparation_identity,
            )
            && requires_denoiser_release(
                self.execution.config.device_capacity_bytes,
                self.execution.device_opaque_allowance_bytes,
                first.requirements.peak.cold(),
                self.execution
                    .resident_stages
                    .pinned_static_bytes(ImageStage::Denoiser),
            )
    }
    fn blocking_handoff_steps(&mut self, prepared: &mut ImageBatchPreparation) -> Option<usize> {
        let first = cohort_preparation::<R>(prepared).ok()??;
        if !Arc::ptr_eq(
            &first.pipeline,
            &self.execution.service_preparation_identity,
        ) {
            return None;
        }
        // Retirement and PrepareDownstream each yield a real forward.
        // An asynchronous recipe also yields when PreparingDownstream
        // publishes its result. Only Downstream can attempt a join.
        Some(2 + usize::from(self.asynchronous_preparation()))
    }
    fn initialization_cohort_compatible(
        &mut self,
        first: &mut ImageBatchPreparation,
        next: &mut ImageBatchPreparation,
    ) -> InitResult<bool> {
        let (Some(first), Some(next)) = (
            cohort_preparation::<R>(first)?,
            cohort_preparation::<R>(next)?,
        ) else {
            return Ok(false);
        };
        if !Arc::ptr_eq(
            &first.pipeline,
            &self.execution.service_preparation_identity,
        ) || !Arc::ptr_eq(&first.pipeline, &next.pipeline)
            || !Arc::ptr_eq(&first.assets, &next.assets)
        {
            return Ok(false);
        }
        first
            .assets
            .cohort_compatible(&first.prepared, &next.prepared)
            .map_err(|e| preparation_error(e.into()))
    }
    fn stage_before_cohort_selection(&mut self, prepared: &mut ImageBatchPreparation) -> bool {
        matches!(cohort_preparation::<R>(prepared), Ok(Some(head)) if head.can_stage_visual())
    }
    fn stage_initialization_candidate(
        &mut self,
        prepared: &mut ImageBatchPreparation,
        resources: crate::image_generation::service::ImagePreparationResources,
    ) -> InitResult<bool> {
        self.stage_visual_candidate(prepared, resources)
    }

    fn prepare_staged_cohort(
        &mut self,
        first: &mut ImageInitializationCohortMember,
        additional: &mut [ImageInitializationCohortMember],
    ) -> InitResult<(ImageBatchPreparation, usize)> {
        self.finalize_visual_candidates(first, additional)
    }

    fn prepare_initialization_cohort(
        &mut self,
        members: Vec<ImageInitializationCohortMember>,
    ) -> InitResult<ImageBatchPreparation> {
        if members.is_empty() || members.len() > self.execution.config.maximum_batch_size {
            return Err(ImageBatchError::Rejected(
                "H3 expansion cohort exceeds declared capacity".into(),
            ));
        }
        let mut metadata = Vec::with_capacity(members.len());
        let mut preparations = Vec::with_capacity(members.len());
        let mut visuals = Vec::with_capacity(members.len());
        let mut receipts = Vec::new();
        let mut assets = None::<Arc<NativeTextExpansion>>;
        for member in members {
            let PreparedInitialization::Expansion(expansion) = member
                .preparation
                .into_inner::<PreparedInitialization<R>>(
            )?
            else {
                return Err(ImageBatchError::Rejected(
                    "H3 cohort requires prompt expansion".into(),
                ));
            };
            if expansion.phase.is_some()
                || !Arc::ptr_eq(
                    &expansion.pipeline,
                    &self.execution.service_preparation_identity,
                )
                || assets
                    .as_ref()
                    .is_some_and(|a| !Arc::ptr_eq(a, &expansion.assets))
                || metadata
                    .iter()
                    .any(|m: &Member| m.request_id == member.request_id)
            {
                return Err(ImageBatchError::Rejected(
                    "H3 expansion cohort source or admission identity differs".into(),
                ));
            }
            assets.get_or_insert_with(|| expansion.assets.clone());
            receipts.extend(expansion.receipts);
            preparations.push(expansion.prepared);
            visuals.push(expansion.visual);
            metadata.push(Member {
                request_id: member.request_id,
                correlation: expansion.correlation,
                identity: expansion.identity,
                job: expansion.job,
                output_credit: member.resources.output_credit_bytes,
                ingress_backing_bytes: expansion.ingress_backing_bytes,
                prompt_trace: None,
            });
        }
        let assets = assets.expect("nonempty validated cohort");
        let (prepared, requirements) = self.plan_cohort(
            CohortInputs::Group(&assets, preparations),
            visuals.iter().map(Option::as_ref),
        )?;
        Ok(ImageBatchPreparation::new(PreparedCohort {
            late_preflight: None,
            pipeline: self.execution.service_preparation_identity.clone(),
            assets,
            prepared: Some(prepared),
            visuals,
            requirements,
            phase: None,
            members: metadata,
            receipts,
        }))
    }
    fn try_admit_initialization_cohort_at_boundary(
        &mut self,
        prepared: &mut ImageBatchPreparation,
        batch: Option<&mut ImageDenoisingBatch>,
        requests: &mut [&mut ImageDenoisingRequest],
    ) -> InitResult<bool> {
        let retained_input = prepared.retained_input_bytes();
        let prepared = prepared.get_mut::<PreparedCohort<R>>()?;
        let batch = batch
            .map(|b| b.get_mut::<ContinuousBatch<R>>())
            .transpose()?;
        let mut requests = requests
            .iter_mut()
            .map(|r| r.get_mut::<ContinuousRequest<R>>())
            .collect::<InitResult<Vec<_>>>()?;
        self.admit_expansion_cohort(prepared, retained_input, batch, &mut requests)
    }
    fn begin_initialization_cohort(
        &mut self,
        opaque: &mut ImageBatchPreparation,
        requests: &[ImageInitializationCohortRequest<'_>],
    ) -> InitResult<ImageRequestInitialization> {
        let prepared = opaque.get_mut::<PreparedCohort<R>>()?;
        validate_members(
            &prepared.pipeline,
            &self.execution.service_preparation_identity,
            &prepared.members,
            requests,
        )?;
        if prepared.phase.is_none() || prepared.prepared.is_none() {
            return Err(ImageBatchError::Rejected(
                "H3 expansion cohort requires its original Host grant and plan".into(),
            ));
        }
        let old = std::mem::take(opaque).into_inner::<PreparedCohort<R>>()?;
        let mut cohort = Cohort::new(old);
        for member in &mut cohort.members {
            member.prompt_trace = self.trace_phase_started(
                member.correlation,
                None,
                crate::image_generation::continuous_trace::ImageTracePhase::PromptExpansion,
            );
        }
        self.cancel_pre_native_members(&mut cohort, requests);
        // Keep the original text path's immediate installation. Visual work
        // returns to the worker before any producer or causal native call.
        if cohort.stage == CohortPhase::Install {
            if let Err(source) = self.install_cohort(&mut cohort) {
                self.execution.stopped = true;
                return Err(ImageBatchError::Fatal(Box::new(CohortFailure::new(
                    source, cohort,
                ))));
            }
        }
        Ok(ImageRequestInitialization::new(cohort))
    }
    fn accepts_late_member(&mut self, initialization: &ImageRequestInitialization) -> bool {
        initialization
            .get::<Cohort<R>>()
            .is_ok_and(|cohort| self.late_member_allowed(cohort))
    }

    fn try_retire_unstarted_member(
        &mut self,
        initialization: &mut ImageRequestInitialization,
        request_id: Uuid,
    ) -> bool {
        let Ok(cohort) = initialization.get_mut::<Cohort<R>>() else {
            return false;
        };
        if !Arc::ptr_eq(
            &cohort.pipeline,
            &self.execution.service_preparation_identity,
        ) {
            return false;
        }
        let Some(member) = cohort.remove_unstarted_visual(request_id) else {
            return false;
        };
        cohort.late_preflight = None;
        self.trace_phase_finished_at(
            member.prompt_trace,
            crate::image_generation::continuous_trace::ImageTracePhaseOutcome::Cancelled,
            Instant::now(),
        );
        true
    }

    fn try_append_late_member(
        &mut self,
        initialization: &mut ImageRequestInitialization,
        input: &mut ImageInitializationCohortMember,
    ) -> InitResult<bool> {
        self.try_append_late_member_if_current(initialization, input, &|| false)
    }

    fn try_append_late_member_if_current(
        &mut self,
        initialization: &mut ImageRequestInitialization,
        input: &mut ImageInitializationCohortMember,
        withdrawn: &dyn Fn() -> bool,
    ) -> InitResult<bool> {
        let cohort = initialization.get_mut::<Cohort<R>>()?;
        let appended = self.append_visual_member(cohort, input, withdrawn);
        if cohort.late_preflight.is_some()
            && (appended.is_err()
                || matches!(appended, Ok(true))
                    && self.late_member_window(cohort) == LateMemberWindow::Closed)
        {
            cohort.late_preflight = None;
        }
        appended
    }

    fn advance_initialization_cohort(
        &mut self,
        opaque: &mut ImageRequestInitialization,
        requests: &[ImageInitializationCohortRequest<'_>],
        wake: &Waker,
    ) -> InitResult<ImageInitializationCohortProgress> {
        let cohort = opaque.get_mut::<Cohort<R>>()?;
        let result = (|| {
            validate_members(
                &cohort.pipeline,
                &self.execution.service_preparation_identity,
                &cohort.members,
                requests,
            )?;
            self.advance_cohort(cohort, requests, wake)
        })();
        if cohort.late_preflight.is_some()
            && (result.is_err()
                || cohort.stage == CohortPhase::Done
                || (cohort.stage == CohortPhase::Native
                    && self.late_member_window(cohort) == LateMemberWindow::Closed))
        {
            cohort.late_preflight = None;
        }
        match result {
            Ok(progress) => Ok(progress),
            Err(source) => {
                self.execution.stopped = true;
                let marker = Cohort::failed_marker(cohort.pipeline.clone(), cohort.assets.clone());
                let original = std::mem::replace(cohort, marker);
                Err(ImageBatchError::Fatal(Box::new(CohortFailure::new(
                    source, original,
                ))))
            }
        }
    }
    fn initialization_cohort_blocks_denoising(&self, opaque: &ImageRequestInitialization) -> bool {
        opaque
            .get::<Cohort<R>>()
            .map_or(true, |c| c.stage != CohortPhase::Done)
    }
}

/// Called only after the original native owner reports retirement. Close every
/// member at that one boundary before handing off any request. Speculative
/// CPU preparation cannot change the outcome of a shared expansion phase.
fn finish_retired_prompt_spans(
    members: &mut [Member],
    requests: &[ImageInitializationCohortRequest<'_>],
    outcomes: &[ExpansionParticipantResult],
    retired_at: Instant,
    mut record: impl FnMut(
        Option<u64>,
        crate::image_generation::continuous_trace::ImageTracePhaseOutcome,
        Instant,
    ),
) {
    use crate::image_generation::continuous_trace::ImageTracePhaseOutcome as TraceOutcome;
    let valid_membership = members.len() == requests.len() && members.len() == outcomes.len();
    for (index, member) in members.iter_mut().enumerate() {
        let outcome = if !valid_membership {
            // No result can be attributed to a member after a broken extent.
            // The caller preserves the original fatal protocol error.
            TraceOutcome::Failed
        } else if requests[index].cancelled {
            TraceOutcome::Cancelled
        } else {
            match &outcomes[index] {
                ExpansionParticipantResult::Expanded(_) => TraceOutcome::Completed,
                ExpansionParticipantResult::Cancelled => TraceOutcome::Cancelled,
                ExpansionParticipantResult::Failed(_) => TraceOutcome::Failed,
            }
        };
        record(member.prompt_trace.take(), outcome, retired_at);
    }
}

fn validate_members(
    pipeline: &Arc<()>,
    expected: &Arc<()>,
    members: &[Member],
    requests: &[ImageInitializationCohortRequest<'_>],
) -> InitResult<()> {
    if !Arc::ptr_eq(pipeline, expected)
        || members.len() != requests.len()
        || !members
            .iter()
            .zip(requests)
            .all(|(m, r)| m.request_id == r.request_id && m.identity.matches(r.request))
    {
        return Err(ImageBatchError::Rejected(
            "H3 expansion cohort ingress or order changed".into(),
        ));
    }
    Ok(())
}
