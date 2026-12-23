//! An optional second visual admission at a quiescent native boundary.
//! All fallible work uses metadata copies and a separate producer scope.
use super::*;
use crate::image_generation::p_h3::{
    expansion::DiagnosticContext, PH3ImagePromptExpansionDiagnosticPolicy,
};

impl<R: DeviceRuntime> PH3ImagePipeline<R> {
    pub(super) fn member_diagnostic(&self, member: &Member) -> Option<DiagnosticContext> {
        match self.prompt_expansion_diagnostics {
            PH3ImagePromptExpansionDiagnosticPolicy::Disabled => None,
            policy => self
                .execution
                .continuous_trace
                .as_ref()
                .map(|trace| DiagnosticContext {
                    policy,
                    trace: trace.handle(),
                    job: member.job,
                    request_id: member.correlation.map(|c| c.request_id),
                }),
        }
    }

    pub(in super::super) fn late_member_allowed(&self, cohort: &Cohort<R>) -> bool {
        cohort.stage == CohortPhase::Native
            && cohort.assets.reserves_late_member()
            && self.execution.config.maximum_batch_size >= 2
            && Arc::ptr_eq(
                &cohort.pipeline,
                &self.execution.service_preparation_identity,
            )
            && cohort.members.len() == 1
            && cohort.active_indices == [0]
            && cohort.phase.is_none()
            && cohort
                .native
                .as_ref()
                .is_some_and(ProductExpansionCohort::accepts_late_member)
    }

    pub(in super::super) fn append_visual_member(
        &mut self,
        cohort: &mut Cohort<R>,
        input: &mut ImageInitializationCohortMember,
    ) -> InitResult<bool> {
        if !self.late_member_allowed(cohort) || input.request_id == cohort.members[0].request_id {
            return Ok(false);
        }
        let Some(next) = cohort_preparation::<R>(&mut input.preparation)? else {
            return Ok(false);
        };
        let Some(visual) = next.visual.as_ref() else {
            return Ok(false);
        };
        if next.staged.is_some()
            || next.correlation.map(|c| c.request_id) != Some(input.request_id)
            || !Arc::ptr_eq(&cohort.pipeline, &next.pipeline)
            || !Arc::ptr_eq(&cohort.assets, &next.assets)
        {
            return Ok(false);
        }
        let native = cohort.native.as_mut().expect("eligible native owner");
        let mut candidate = next
            .prepared
            .candidate_metadata()
            .map_err(|e| preparation_error(e.into()))?;
        next.assets
            .configure_request_timing(
                &mut candidate,
                self.execution.config.executor.device_timing_mode,
            )
            .map_err(|e| preparation_error(e.into()))?;
        if !native.can_append_late_member(&candidate) {
            tracing::debug!(target: "ferrum.image.capacity", job = next.job, "late expansion metadata declined");
            return Ok(false);
        }
        let Some(program) = cohort.requirements.as_ref() else {
            return Ok(false);
        };
        // Admission keeps both the original causal grant and all of the new
        // producer's real claims. Its persistent inputs never borrow bytes
        // from the first member's reserved I/O.
        let persistent_input = candidate
            .retained_visual_input_bytes(&self.execution.host)
            .map_err(|e| preparation_error(e.into()))?;
        let claims = next
            .requirements
            .late_visual_claims(persistent_input)
            .map_err(preparation_error)?;
        let phase = match self.execution.host.reserve_scope(&claims) {
            Ok(phase) => phase,
            Err(error) => {
                tracing::debug!(target: "ferrum.image.capacity", %error, "late expansion Host scope declined");
                return Ok(false);
            }
        };
        if !self
            .execution
            .admit_live_producer(
                program.peak,
                next.requirements.peak.producer,
                &mut cohort.receipts,
            )
            .map_err(|failure| self.h3_step_error(failure))?
        {
            return Ok(false);
        }
        let phase = match self.bind_visual_input(
            &next.assets,
            &mut candidate,
            visual,
            phase,
            next.job,
            next.correlation,
        )? {
            VisualInputBinding::Bound { phase, output } => {
                drop(output);
                phase
            }
            VisualInputBinding::Rejected { diagnostic, .. } => {
                tracing::debug!(target: "ferrum.image.capacity", %diagnostic, "late expansion visual declined");
                return Ok(false);
            }
        };
        let Some(inputs) = candidate.retained_causal_inputs() else {
            return Ok(false);
        };
        // Visual sessions have acknowledged close. Return their unused credit
        // before commit. Both Arc aliases keep the actual input charged to
        // the same parent through native retirement.
        phase.close().map_err(|e| preparation_error(e.into()))?;
        let mut member = next.member(input.request_id, input.resources.output_credit_bytes);
        native
            .append_late_member(candidate, self.member_diagnostic(&member))
            .map_err(|e| preparation_error(e.into()))?;
        // The native owner has accepted the real input. Commit the identical
        // order to cancellation snapshots, outcomes and downstream handoff.
        member.prompt_trace = self.trace_phase_started(
            member.correlation,
            None,
            crate::image_generation::continuous_trace::ImageTracePhase::PromptExpansion,
        );
        cohort.receipts.append(&mut next.receipts);
        cohort.inputs.push(inputs);
        cohort.active_indices.push(cohort.members.len());
        cohort.members.push(member);
        cohort.outcomes.push(None);
        cohort.preparations.push(None);
        cohort.visuals.push(None);
        tracing::debug!(target: "ferrum.image.capacity", job = next.job, "late expansion member joined");
        drop(std::mem::take(&mut input.preparation));
        Ok(true)
    }
}
