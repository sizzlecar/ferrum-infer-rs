//! One original phase and at most one native owner. Visual outputs are bound
//! and closed one at a time; the survivor map never replaces sealed job IDs.
use super::super::vision::{
    RetainedCohortVisual, VisualInputBinding, PROGRAM_CAPACITY_AFTER_VISION,
};
use super::*;
mod late;

#[cfg(test)]
#[path = "state/vision_reuse_tests.rs"]
mod vision_reuse_tests;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum CohortPhase {
    Visuals,
    Install,
    Native,
    Done,
    Failed,
}

pub(super) struct Cohort<R: DeviceRuntime> {
    pub(super) late_preflight: Option<Arc<PreflightSlot<R>>>,
    pub pipeline: Arc<()>,
    pub assets: Arc<NativeTextExpansion>,
    pub members: Vec<Member>,
    pub receipts: Vec<ImageStageReceipt>,
    pub stage: CohortPhase,
    phase: Option<HostMemoryScope>,
    preparations: Vec<Option<PreparedTextExpansion>>,
    visuals: Vec<Option<PreparedVisual<R>>>,
    next_visual: usize,
    retained_visual: Option<RetainedCohortVisual<R>>,
    native: Option<ProductExpansionCohort<R>>,
    active_indices: Vec<usize>,
    outcomes: Vec<Option<ExpansionParticipantResult>>,
    unvalidated_outcomes: Vec<ExpansionParticipantResult>,
    retired_at: Option<Instant>,
    // At most one metadata task per group. It has no execution authority.
    early: Option<(Uuid, MetadataTask<R>)>,
    // Keep the original allocation owners independently of the core's move
    // into initialization. Its error may own native cleanup before admissions
    // retain these per-request inputs.
    inputs: Vec<Arc<ferrum_execution::CausalRequestInputs>>,
    requirements: Option<CohortRequirements>,
}
impl<R: DeviceRuntime> Cohort<R> {
    #[cfg(all(test, feature = "cuda"))]
    pub(super) fn visual_account(&self) -> HostMemoryAccount {
        self.phase.as_ref().unwrap().account()
    }

    /// Only the untouched suffix of the visual queue is independent. Earlier
    /// producers can own retained inputs for other members. The existing Host
    /// grant stays with this group until its normal retirement.
    pub(super) fn remove_unstarted_visual(&mut self, id: Uuid) -> Option<Member> {
        if self.stage != CohortPhase::Visuals || self.native.is_some() {
            return None;
        }
        let index = self.members.iter().position(|m| m.request_id == id)?;
        if index == 0 || index < self.next_visual {
            return None;
        }
        // A cancellation in the initial snapshot already dropped both inputs.
        // Only the untouched suffix is eligible, even with that marker.
        if !matches!(
            (
                self.visuals.get(index)?.as_ref(),
                self.preparations.get(index)?.as_ref(),
                self.outcomes.get(index)?.as_ref()
            ),
            (Some(_), Some(_), None) | (None, None, Some(ExpansionParticipantResult::Cancelled))
        ) {
            return None;
        }
        // No active index or preparation task exists until installation. All
        // parallel vectors shrink in place and next_visual still names the
        // same boundary between completed and untouched work.
        drop(self.visuals.remove(index));
        drop(self.preparations.remove(index));
        drop(self.outcomes.remove(index));
        if let Some(requirements) = self.requirements.as_mut() {
            if matches!(requirements.late, Some(LatePlan::BeforeInstall)) {
                requirements.late = None;
            }
        }
        if self.next_visual == self.visuals.len() {
            self.stage = CohortPhase::Install;
        }
        Some(self.members.remove(index))
    }

    #[cfg(test)]
    pub(super) fn preparing_member(&self) -> Option<Uuid> {
        self.early.as_ref().map(|(id, _)| *id)
    }

    pub fn new(mut prepared: PreparedCohort<R>) -> Self {
        // Visual producers that completed before selection have already
        // bound their exact causal inputs and transferred the original grant.
        let next_visual = prepared
            .visuals
            .iter()
            .position(Option::is_some)
            .unwrap_or(prepared.visuals.len());
        let stage = if prepared.visuals.iter().any(Option::is_some) {
            CohortPhase::Visuals
        } else {
            CohortPhase::Install
        };
        let count = prepared.members.len();
        Self {
            late_preflight: prepared.late_preflight,
            pipeline: prepared.pipeline,
            assets: prepared.assets,
            members: prepared.members,
            receipts: prepared.receipts,
            stage,
            phase: prepared.phase,
            preparations: prepared
                .prepared
                .take()
                .expect("validated original cohort plan")
                .into_requests()
                .into_iter()
                .map(Some)
                .collect(),
            visuals: prepared.visuals,
            next_visual,
            retained_visual: None,
            native: None,
            active_indices: vec![],
            outcomes: (0..count).map(|_| None).collect(),
            unvalidated_outcomes: vec![],
            retired_at: None,
            early: None,
            inputs: vec![],
            requirements: Some(prepared.requirements),
        }
    }
    fn reject_active(&mut self, diagnostic: &str) {
        self.late_preflight = None;
        // Prior cancellations and failed visual bindings have their own outcomes.
        for &index in &self.active_indices {
            self.outcomes[index] = Some(ExpansionParticipantResult::Failed(
                ferrum_types::FerrumError::request_validation(diagnostic),
            ));
        }
        self.stage = CohortPhase::Done;
        self.retired_at = Some(Instant::now());
    }
    pub fn failed_marker(pipeline: Arc<()>, assets: Arc<NativeTextExpansion>) -> Self {
        Self {
            late_preflight: None,
            pipeline,
            assets,
            members: vec![],
            receipts: vec![],
            stage: CohortPhase::Failed,
            phase: None,
            preparations: vec![],
            visuals: vec![],
            next_visual: 0,
            retained_visual: None,
            native: None,
            active_indices: vec![],
            outcomes: vec![],
            unvalidated_outcomes: vec![],
            retired_at: None,
            early: None,
            inputs: vec![],
            requirements: None,
        }
    }
}

/// Native recovery, prior bound inputs and all source assumptions move into
/// the actual returned error. Correct custody does not rely on an opaque
/// worker preparation surviving a Fatal response.
pub(super) struct CohortFailure<R: DeviceRuntime> {
    source: ImageBatchError,
    _cohort: Cohort<R>,
}
impl<R: DeviceRuntime> CohortFailure<R> {
    #[cfg(test)]
    pub(super) fn cleanup(&self) -> Option<ferrum_execution::ExecutorShutdownObserver> {
        self._cohort
            .native
            .as_ref()
            .map(ProductExpansionCohort::cleanup)
    }

    pub fn new(source: ImageBatchError, mut cohort: Cohort<R>) -> Self {
        cohort.late_preflight = None;
        Self {
            source,
            _cohort: cohort,
        }
    }
}
impl<R: DeviceRuntime> std::fmt::Display for CohortFailure<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "H3 initialization cohort: {}", self.source)
    }
}
impl<R: DeviceRuntime> std::fmt::Debug for CohortFailure<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(self, f)
    }
}
impl<R: DeviceRuntime> std::error::Error for CohortFailure<R> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match &self.source {
            ImageBatchError::Fatal(source) => Some(source.as_ref()),
            _ => None,
        }
    }
}

impl<R: DeviceRuntime> PH3ImagePipeline<R> {
    pub(super) fn cancel_pre_native_members(
        &mut self,
        cohort: &mut Cohort<R>,
        requests: &[ImageInitializationCohortRequest<'_>],
    ) {
        if cohort.late_preflight.is_some() && requests.iter().any(|r| r.cancelled) {
            cohort.late_preflight = None;
        }
        if !matches!(cohort.stage, CohortPhase::Visuals | CohortPhase::Install) {
            return;
        }
        for (index, input) in requests.iter().enumerate() {
            if input.cancelled {
                // Every previous producer already returned an actual Closed
                // acknowledgement. These immutable inputs can now be dropped.
                drop(cohort.preparations[index].take());
                drop(cohort.visuals[index].take());
                if cohort.outcomes[index].is_none() {
                    cohort.outcomes[index] = Some(ExpansionParticipantResult::Cancelled)
                }
            }
        }
    }

    pub(super) fn install_cohort(&mut self, cohort: &mut Cohort<R>) -> InitResult<()> {
        // This Output grant is only for sequential visuals, never causal
        // installation. Bound per-request Inputs already own their copies.
        drop(cohort.retained_visual.take());
        cohort.active_indices.clear();
        let mut surviving = Vec::new();
        for (index, prepared) in cohort.preparations.iter_mut().enumerate() {
            if let Some(prepared) = prepared.take() {
                if let Some(inputs) = prepared.retained_causal_inputs() {
                    cohort.inputs.push(inputs)
                }
                cohort.active_indices.push(index);
                surviving.push(prepared);
            } else if cohort.outcomes[index].is_none() {
                return Err(ImageBatchError::Rejected(
                    "cohort member lost both its preparation and terminal outcome".into(),
                ));
            }
        }
        if surviving.is_empty() {
            drop(cohort.phase.take());
            cohort.stage = CohortPhase::Done;
            cohort.retired_at = Some(Instant::now());
            return Ok(());
        }
        if let Some(requirements) = &cohort.requirements {
            if !self
                .execution
                .trim_producer_for_program(requirements.peak)
                .map_err(|failure| self.h3_step_error(failure))?
            {
                drop(surviving);
                cohort.inputs.clear();
                drop(cohort.phase.take());
                cohort.reject_active(PROGRAM_CAPACITY_AFTER_VISION);
                return Ok(());
            }
        }
        for request in &mut surviving {
            cohort
                .assets
                .configure_request_timing(
                    request,
                    self.execution.config.executor.device_timing_mode,
                )
                .map_err(|error| preparation_error(error.into()))?;
        }
        let mut prepared = cohort
            .assets
            .prepare_cohort(surviving)
            .map_err(|e| preparation_error(e.into()))?;
        if let Some(LatePlan::Reserved(mut sizing)) =
            cohort.requirements.as_mut().and_then(|r| r.late.take())
        {
            // The larger grant covers the surviving prefix on a sizing mismatch.
            if let Err(error) = sizing.try_reserve_prefix(&mut prepared) {
                tracing::debug!(target: "ferrum.image.capacity", %error, "late reservation no longer matches original members");
            }
        }
        let phase = cohort.phase.take().ok_or_else(|| {
            ImageBatchError::Rejected("cohort lost its original phase before installation".into())
        })?;
        let diagnostics = cohort
            .active_indices
            .iter()
            .map(|&index| self.member_diagnostic(&cohort.members[index]))
            .collect();
        match ProductExpansionCohort::initialize_in_pipeline(
            cohort.assets.clone(),
            self.expansion_composition(),
            prepared,
            phase,
            diagnostics,
            self.program_slot(&cohort.assets),
        ) {
            Ok(native) => {
                if cohort.late_preflight.is_some()
                    && native.late_member_window() == LateMemberWindow::Closed
                {
                    cohort.late_preflight = None;
                }
                cohort.native = Some(native);
                cohort.stage = CohortPhase::Native;
                Ok(())
            }
            Err(error) if error.cleanup().is_some() => Err(ImageBatchError::Fatal(Box::new(error))),
            Err(error) => {
                // No cleanup obligation is the constructor's explicit safe
                // rejection proof. Preserve earlier member outcomes.
                cohort.reject_active(&error.to_string());
                Ok(())
            }
        }
    }

    fn prepare_closed_member(
        &self,
        cohort: &mut Cohort<R>,
        requests: &[ImageInitializationCohortRequest<'_>],
        wake: &Waker,
    ) {
        use crate::image_generation::p_h3::PH3ImagePromptExpansionDownstreamPreparation::AfterMember;
        if cohort.assets.downstream_preparation != AfterMember
            || cohort.early.is_some()
            || cohort.active_indices.len() < 2
            // Exact reuse must resolve group membership and preflight all
            // synchronous recipes before any request can start execution.
            || self.execution.sources.assets.main_vision_reuse
                == crate::image_generation::p_h3::PH3ImageMainVisionReuse::ExactImageWithinCohort
            || !self.asynchronous_preparation()
        {
            return;
        }
        let Some(native) = cohort.native.as_ref() else {
            return;
        };
        // Native indices omit pre-admission cancellations. Resolve the original
        // request before borrowing its immutable references for the CPU task.
        let Some((index, text)) =
            cohort
                .active_indices
                .iter()
                .enumerate()
                .find_map(|(slot, &index)| {
                    if requests[index].cancelled {
                        return None;
                    }
                    Some((index, native.closed_prompt(slot)?))
                })
        else {
            return;
        };
        let Some(permit) =
            downstream::PreparationPermit::try_acquire(&self.downstream_preparation, Some(wake))
        else {
            return;
        };
        let member = &cohort.members[index];
        let effective = EffectiveRequest::from_expanded(requests[index].request, text.to_owned());
        match self.prepare_metadata_task(permit, effective, member.job) {
            Ok(task) => {
                tracing::debug!(target: "ferrum.h3.metadata_preparation", job = member.job,
                    request_id = %member.request_id, "member metadata launched before shared retirement");
                cohort.early = Some((member.request_id, task));
            }
            Err(error) => {
                tracing::debug!(target: "ferrum.h3.metadata_preparation", job = member.job, %error, "early metadata launch declined");
            }
        }
    }

    pub(super) fn advance_cohort(
        &mut self,
        cohort: &mut Cohort<R>,
        requests: &[ImageInitializationCohortRequest<'_>],
        wake: &Waker,
    ) -> InitResult<ImageInitializationCohortProgress> {
        self.cancel_pre_native_members(cohort, requests);
        match cohort.stage {
            CohortPhase::Visuals => {
                while cohort.next_visual < cohort.members.len() {
                    let index = cohort.next_visual;
                    cohort.next_visual += 1;
                    if cohort.preparations[index].is_none() {
                        continue;
                    }
                    let visual = cohort.visuals[index].as_ref().ok_or_else(|| {
                        ImageBatchError::Rejected(
                            "visual cohort member has no original producer".into(),
                        )
                    })?;
                    let phase = cohort.phase.take().ok_or_else(|| {
                        ImageBatchError::Rejected("visual cohort lost its original phase".into())
                    })?;
                    let reuse_enabled = cohort.assets.vision_reuse()
                        == crate::image_generation::p_h3::PH3ImagePromptExpansionVisionReuse::ExactImageWithinCohort;
                    let reuse = reuse_enabled
                        && cohort
                            .retained_visual
                            .as_ref()
                            .is_some_and(|saved| saved.matches(&cohort.assets, visual));
                    if !reuse {
                        // Keep the admitted maximum of one visual Output.
                        drop(cohort.retained_visual.take());
                    }
                    let result = self.bind_visual_input_with_reuse(
                        &cohort.assets,
                        cohort.preparations[index].as_mut().unwrap(),
                        visual,
                        phase,
                        cohort.members[index].job,
                        cohort.members[index].correlation,
                        cohort.retained_visual.as_ref(),
                    )?;
                    match result {
                        VisualInputBinding::Bound { phase, output } => {
                            cohort.phase = Some(phase);
                            if reuse_enabled && !reuse {
                                cohort.retained_visual = Some(RetainedCohortVisual::new(
                                    cohort.assets.clone(),
                                    cohort.visuals[index].take().unwrap(),
                                    output,
                                    cohort.members[index].job,
                                    cohort.members[index].correlation,
                                ));
                            }
                        }
                        VisualInputBinding::Rejected { phase, diagnostic } => {
                            cohort.late_preflight = None;
                            cohort.phase = Some(phase);
                            drop(cohort.preparations[index].take());
                            cohort.outcomes[index] = Some(ExpansionParticipantResult::Failed(
                                ferrum_types::FerrumError::request_validation(diagnostic),
                            ));
                        }
                    }
                    drop(cohort.visuals[index].take());
                    if cohort.next_visual == cohort.members.len() {
                        cohort.stage = CohortPhase::Install
                    }
                    // One member binds per worker boundary, even on a hit.
                    // A fresh cancellation snapshot precedes installation.
                    return Ok(pending(true));
                }
                cohort.stage = CohortPhase::Install;
                return Ok(pending(true));
            }
            CohortPhase::Install => {
                self.install_cohort(cohort)?;
                if cohort.stage != CohortPhase::Done {
                    return Ok(pending(true));
                }
            }
            CohortPhase::Native => {
                let cancelled = cohort
                    .active_indices
                    .iter()
                    .map(|&index| requests[index].cancelled)
                    .collect::<Vec<_>>();
                let native = cohort.native.as_mut().ok_or_else(|| {
                    ImageBatchError::Rejected("native cohort owner disappeared".into())
                })?;
                let outcomes = match native.advance(&cancelled, wake) {
                    Ok(ExpansionCohortProgress::Pending { made_progress }) => {
                        if made_progress {
                            self.prepare_closed_member(cohort, requests, wake);
                        }
                        return Ok(pending(made_progress));
                    }
                    Ok(ExpansionCohortProgress::Retired(outcomes)) => outcomes,
                    Err(error) => {
                        let cleanup = native.cleanup();
                        if cleanup.snapshot().phase() != ExecutorShutdownPhase::Retired {
                            return Err(ImageBatchError::Fatal(Box::new(
                                ExpansionCleanupFailure { error, cleanup },
                            )));
                        }
                        cohort
                            .active_indices
                            .iter()
                            .map(|_| {
                                ExpansionParticipantResult::Failed(
                                    ferrum_types::FerrumError::request_validation(
                                        error.to_string(),
                                    ),
                                )
                            })
                            .collect()
                    }
                };
                if outcomes.len() != cohort.active_indices.len() {
                    cohort.unvalidated_outcomes = outcomes;
                    return Err(ImageBatchError::Rejected(
                        "native cohort retired with a different survivor membership".into(),
                    ));
                }
                for (index, outcome) in cohort.active_indices.iter().copied().zip(outcomes) {
                    if cohort.outcomes[index].is_some() {
                        cohort.unvalidated_outcomes.push(outcome);
                        return Err(ImageBatchError::Rejected(
                            "native cohort overwrote an original terminal member".into(),
                        ));
                    }
                    cohort.outcomes[index] = Some(outcome);
                }
                cohort.retired_at = Some(Instant::now());
                drop(cohort.native.take());
                cohort.inputs.clear();
                cohort.stage = CohortPhase::Done;
            }
            CohortPhase::Done => (),
            CohortPhase::Failed => {
                return Err(ImageBatchError::Rejected(
                    "cohort retains an earlier fatal owner".into(),
                ))
            }
        }
        self.complete_cohort(cohort, requests)
    }

    fn complete_cohort(
        &mut self,
        cohort: &mut Cohort<R>,
        requests: &[ImageInitializationCohortRequest<'_>],
    ) -> InitResult<ImageInitializationCohortProgress> {
        if cohort.outcomes.len() != cohort.members.len()
            || cohort.outcomes.iter().any(Option::is_none)
        {
            return Err(ImageBatchError::Rejected(
                "retired cohort lacks an original member outcome".into(),
            ));
        }
        let outcomes = std::mem::take(&mut cohort.outcomes)
            .into_iter()
            .map(Option::unwrap)
            .collect::<Vec<_>>();
        let retired_at = cohort.retired_at.ok_or_else(|| {
            ImageBatchError::Rejected("cohort has no actual retirement boundary".into())
        })?;
        finish_retired_prompt_spans(
            &mut cohort.members,
            requests,
            &outcomes,
            retired_at,
            |start, outcome, at| self.trace_phase_finished_at(start, outcome, at),
        );
        // The native owner and all visual sessions are quiescent. Release the
        // final initialization-only aliases before preparing downstream work.
        cohort.inputs.clear();
        let main_vision = self.deferred_main_vision(&cohort.members, requests, &outcomes);
        let mut completed = Vec::with_capacity(outcomes.len());
        for ((member, input), outcome) in std::mem::take(&mut cohort.members)
            .into_iter()
            .zip(requests)
            .zip(outcomes)
        {
            // Never publish a speculative task until the final outcome and
            // original identity have both been checked. Drop joins on cancel.
            let early = if cohort
                .early
                .as_ref()
                .is_some_and(|(id, _)| *id == member.request_id)
            {
                cohort.early.take().map(|(_, task)| task)
            } else {
                None
            };
            let outcome = if input.cancelled {
                ImageInitializationCohortOutcome::Cancelled
            } else {
                match outcome {
                    ExpansionParticipantResult::Expanded(text) => {
                        let effective = EffectiveRequest::from_expanded(input.request, text);
                        // No recipe compilation or Output reservation on the
                        // retirement boundary, including when reuse is enabled.
                        ImageInitializationCohortOutcome::Pending(ImageRequestInitialization::new(
                            Initialization::<R> {
                                correlation: member.correlation,
                                prompt_trace: None,
                                pipeline: cohort.pipeline.clone(),
                                identity: member.identity,
                                job: member.job,
                                output_credit: member.output_credit,
                                receipts: std::mem::take(&mut cohort.receipts),
                                state: match early {
                                    Some(task) => InitializationState::PreparingDownstream {
                                        task,
                                        retry_after_retirement: Some(Box::new(effective)),
                                        main_vision: main_vision.clone(),
                                    },
                                    None => InitializationState::PrepareDownstream {
                                        effective,
                                        main_vision: main_vision.clone(),
                                    },
                                },
                            },
                        ))
                    }
                    ExpansionParticipantResult::Cancelled => {
                        ImageInitializationCohortOutcome::Cancelled
                    }
                    ExpansionParticipantResult::Failed(error) => {
                        ImageInitializationCohortOutcome::Rejected {
                            diagnostic: error.to_string(),
                        }
                    }
                }
            };
            completed.push(ImageInitializationCohortCompletion {
                request_id: member.request_id,
                outcome,
            });
        }
        Ok(ImageInitializationCohortProgress {
            made_progress: true,
            finished: true,
            completed,
        })
    }

    fn deferred_main_vision(
        &self,
        members: &[Member],
        requests: &[ImageInitializationCohortRequest<'_>],
        outcomes: &[ExpansionParticipantResult],
    ) -> Option<Arc<DeferredMainVisionReuse>> {
        use crate::image_generation::p_h3::PH3ImageMainVisionReuse;
        if self.execution.sources.assets.main_vision_reuse
            != PH3ImageMainVisionReuse::ExactImageWithinCohort
        {
            return None;
        }
        let mut jobs = members.iter().zip(requests).zip(outcomes).filter_map(
            |((member, input), outcome)| {
                (!input.cancelled
                    && matches!(outcome, ExpansionParticipantResult::Expanded(_))
                    && matches!(input.request, ImageRequestRef::Edit(edit) if edit.image_count() == 1))
                .then_some(member.job)
            },
        );
        // Require two eligible survivors. The cohort identity stays fixed
        // even if the lowest-numbered job cancels before producing anything.
        let first_job = jobs.next()?.min(jobs.min()?);
        Some(DeferredMainVisionReuse::new(
            &self.execution.host,
            self.execution.service_preparation_identity.clone(),
            first_job,
        ))
    }
}
fn pending(made_progress: bool) -> ImageInitializationCohortProgress {
    ImageInitializationCohortProgress {
        made_progress,
        finished: false,
        completed: vec![],
    }
}
