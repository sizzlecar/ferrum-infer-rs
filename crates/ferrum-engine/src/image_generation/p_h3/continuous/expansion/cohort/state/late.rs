//! Optional visual admission at a quiescent native boundary.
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
        self.late_member_window(cohort) == LateMemberWindow::Open
    }

    pub(in super::super) fn late_member_window(&self, cohort: &Cohort<R>) -> LateMemberWindow {
        use LateMemberWindow::*;
        if !cohort.assets.reserves_late_member()
            || cohort.members.len() >= self.execution.config.maximum_batch_size
            || !Arc::ptr_eq(
                &cohort.pipeline,
                &self.execution.service_preparation_identity,
            )
        {
            return Closed;
        }
        match cohort.stage {
            CohortPhase::Install
                if matches!(
                    cohort.requirements.as_ref().and_then(|r| r.late.as_ref()),
                    Some(LatePlan::BeforeInstall)
                ) && cohort.assets.accepts_short_join()
                    && cohort.members.len() > 1
                    && cohort.phase.is_some()
                    && cohort.next_visual == cohort.members.len()
                    && cohort.preparations.iter().all(Option::is_some)
                    && cohort.retained_visual.is_none()
                    && cohort.native.is_none() =>
            {
                Open
            }
            CohortPhase::Native
                if cohort
                    .active_indices
                    .iter()
                    .copied()
                    .eq(0..cohort.members.len())
                    && cohort.phase.is_none() =>
            {
                cohort
                    .native
                    .as_ref()
                    .map_or(Closed, ProductExpansionCohort::late_member_window)
            }
            _ => Closed,
        }
    }

    pub(in super::super) fn append_visual_member(
        &mut self,
        cohort: &mut Cohort<R>,
        input: &mut ImageInitializationCohortMember,
        withdrawn: &dyn Fn() -> bool,
    ) -> InitResult<bool> {
        if withdrawn()
            || !self.late_member_allowed(cohort)
            || cohort
                .members
                .iter()
                .any(|m| input.request_id == m.request_id)
        {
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
        if cohort.stage == CohortPhase::Install {
            let accepted = self.append_before_install(
                cohort,
                next,
                input.request_id,
                input.resources.output_credit_bytes,
                withdrawn,
            )?;
            if accepted {
                drop(std::mem::take(&mut input.preparation));
            }
            return Ok(accepted);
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
        // No native member owns the new input yet. A withdrawal during the
        // visual forward can still drop both local aliases and the producer
        // claims without waiting for the original group's decode to finish.
        if withdrawn() {
            return Ok(false);
        }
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
        tracing::debug!(target: "ferrum.image.capacity", job = next.job, request_id = %input.request_id, width = cohort.members.len(), "late expansion member joined");
        drop(std::mem::take(&mut input.preparation));
        Ok(true)
    }

    // All previous producers have closed. Unlike a speculative seat, the
    // FIFO head has real geometry and may use ordinary idle-weight reclaim.
    // Keep every binding in its original grant through the admission checks.
    fn append_before_install(
        &mut self,
        cohort: &mut Cohort<R>,
        next: &mut PreparedExpansion<R>,
        request_id: Uuid,
        output_credit: usize,
        withdrawn: &dyn Fn() -> bool,
    ) -> InitResult<bool> {
        let width = cohort.members.len();
        // The late request must finish reading its prompt before every
        // original. Never add another prefill wave to the existing prefix.
        if !shorter_prefill(
            next.prepared.prefill_waves(),
            cohort
                .preparations
                .iter()
                .map(|p| p.as_ref().and_then(|r| r.prefill_waves())),
        ) {
            return Ok(false);
        }
        let mut inputs = Vec::with_capacity(width + 1);
        let mut retained = 0usize;
        for original in cohort.preparations.iter().flatten() {
            inputs.push(
                cohort
                    .assets
                    .bound_visual_metadata(original)
                    .map_err(|e| preparation_error(e.into()))?,
            );
            let bytes = original
                .retained_visual_input_bytes(&self.execution.host)
                .map_err(|e| preparation_error(e.into()))?;
            retained = retained.checked_add(bytes).ok_or_else(|| {
                ImageBatchError::Rejected("bound visual input total overflows".into())
            })?;
        }
        inputs.push(
            next.prepared
                .candidate_metadata()
                .map_err(|e| preparation_error(e.into()))?,
        );
        let visuals = std::iter::repeat_n(None, width).chain(std::iter::once(next.visual.as_ref()));
        let (plan, requirements) =
            self.plan_cohort(CohortInputs::Group(&cohort.assets, inputs), visuals)?;
        let candidate = plan.into_requests().pop().expect("nonempty visual group");
        if withdrawn()
            || !self.admit_visual_extension(
                retained,
                &requirements,
                &mut cohort.phase,
                &mut cohort.receipts,
            )?
        {
            return Ok(false);
        }
        // Reclaim and scope exchange can block. The replacement scope
        // preserves the prefix's unused credit and all live bindings, so
        // it remains valid if the pending member withdrew in the meantime.
        if withdrawn() {
            return Ok(false);
        }
        let mut member = next.member(request_id, output_credit);
        member.prompt_trace = self.trace_phase_started(
            member.correlation,
            None,
            crate::image_generation::continuous_trace::ImageTracePhase::PromptExpansion,
        );
        cohort.requirements = Some(requirements);
        cohort.receipts.append(&mut next.receipts);
        cohort.preparations.push(Some(candidate));
        cohort.visuals.push(next.visual.take());
        cohort.members.push(member);
        cohort.outcomes.push(None);
        cohort.stage = CohortPhase::Visuals;
        tracing::debug!(target: "ferrum.image.capacity", job = next.job, %request_id, width = cohort.members.len(), "expansion member admitted before installation");
        Ok(true)
    }
}

fn shorter_prefill(
    candidate: Option<usize>,
    originals: impl Iterator<Item = Option<usize>>,
) -> bool {
    let Some(waves) = candidate.filter(|n| *n != 0) else {
        return false;
    };
    let mut seen = 0;
    for original in originals {
        if !original.is_some_and(|n| n > waves) {
            return false;
        }
        seen += 1;
    }
    seen > 1
}

#[test]
fn short_join_requires_a_strictly_shorter_prefill_than_each_original() {
    let shorter = |n, a: &[Option<usize>]| shorter_prefill(n, a.iter().copied());
    assert!(shorter(Some(2), &[Some(3), Some(5)]));
    assert!(shorter(Some(1), &[Some(2), Some(3), Some(4)]));
    assert!(!shorter(Some(2), &[Some(2), Some(5)]));
    assert!(!shorter(Some(2), &[Some(5), Some(1)]));
    assert!(!shorter(Some(2), &[Some(5), None]));
    assert!(!shorter(Some(1), &[Some(4)]));
    assert!(!shorter(Some(1), &[]));
    assert!(!shorter(None, &[Some(5), Some(5)]));
    assert!(!shorter(Some(0), &[Some(5), Some(5)]));
}
