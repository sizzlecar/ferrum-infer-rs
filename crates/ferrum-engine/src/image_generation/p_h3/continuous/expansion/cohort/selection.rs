//! Optional pre-submit visual stage. The admitted singleton stays executable
//! until a larger plan has passed both device and atomic Host admission.
use super::super::vision::{VisualInputBinding, PROGRAM_CAPACITY_AFTER_VISION};
use super::*;
use crate::image_generation::service::ImagePreparationResources;

impl<R: DeviceRuntime> PreparedExpansion<R> {
    pub(super) fn can_stage_visual(&self) -> bool {
        self.assets.selects_after_vision()
            && self.staged.is_none()
            && self.visual.is_some()
            && self.correlation.is_some()
    }

    pub(super) fn member(&self, request_id: Uuid, output_credit: usize) -> Member {
        Member {
            request_id,
            correlation: self.correlation,
            identity: self.identity.clone(),
            job: self.job,
            output_credit,
            ingress_backing_bytes: self.ingress_backing_bytes,
            prompt_trace: None,
        }
    }
}

impl<R: DeviceRuntime> PH3ImagePipeline<R> {
    pub(super) fn seal_preflight(
        &mut self,
        head: &mut PreparedExpansion<R>,
    ) -> Option<Arc<PreflightSlot<R>>> {
        let slot = head.preflight.take()?;
        if self.expansion_preflight.ptr_eq(&Arc::downgrade(&slot)) {
            self.expansion_preflight = Default::default();
        }
        Some(slot)
    }

    pub(super) fn stage_visual_candidate(
        &mut self,
        opaque: &mut ImageBatchPreparation,
        resources: ImagePreparationResources,
    ) -> InitResult<bool> {
        let retained_input = opaque.retained_input_bytes();
        let Some(head) = cohort_preparation::<R>(opaque)? else {
            return Ok(false);
        };
        if !head.can_stage_visual() {
            return Ok(false);
        }
        let visual = head.visual.as_ref().expect("eligible visual producer");
        let correlation = head.correlation.expect("eligible request identity");
        let (prepared, requirements) = self.plan_cohort(
            CohortInputs::VisualHead(head),
            std::iter::once(Some(visual)),
        )?;
        let mut staged = PreparedCohort {
            late_preflight: None,
            pipeline: head.pipeline.clone(),
            assets: head.assets.clone(),
            members: vec![head.member(correlation.request_id, resources.output_credit_bytes)],
            prepared: Some(prepared),
            visuals: vec![None],
            requirements,
            phase: None,
            receipts: std::mem::take(&mut head.receipts),
        };
        if !self.admit_expansion_cohort(&mut staged, retained_input, None, &mut [])? {
            // No native work started. Preserve any retirement observations
            // and let ordinary admission wait for the original grant.
            head.receipts.append(&mut staged.receipts);
            return Ok(false);
        }
        let phase = staged.phase.take().expect("admitted visual candidate");
        match self.bind_visual_input(
            &head.assets,
            &mut staged.prepared.as_mut().unwrap().requests_mut()[0],
            visual,
            phase,
            head.job,
            head.correlation,
        )? {
            VisualInputBinding::Bound { phase, output } => {
                drop(output);
                let phase = if head.assets.selects_before_prefill()
                    && self.execution.resident_stages.auxiliary.ready().is_none()
                {
                    if !self
                        .execution
                        .trim_producer_for_program(staged.requirements.peak)
                        .map_err(|failure| self.h3_step_error(failure))?
                    {
                        return Err(ImageBatchError::Overloaded(
                            PROGRAM_CAPACITY_AFTER_VISION.into(),
                        ));
                    }
                    let composition = self.expansion_composition();
                    let trace = self
                        .execution
                        .continuous_trace
                        .as_ref()
                        .map(|trace| (trace.handle(), correlation.request_id));
                    let slot = self.program_slot(&head.assets).ok_or_else(|| {
                        ImageBatchError::Rejected(
                            "pre-publication requires adaptive residency".into(),
                        )
                    })?;
                    match head.assets.publish_before_prefill(
                        &composition,
                        staged.prepared.as_ref().expect("bound singleton plan"),
                        phase,
                        slot,
                        trace,
                    ) {
                        Ok(grant) => grant,
                        Err(error) if error.cleanup().is_some() => {
                            self.execution.stopped = true;
                            return Err(ImageBatchError::Fatal(Box::new(error)));
                        }
                        Err(error) => return Err(ImageBatchError::Rejected(error.to_string())),
                    }
                } else {
                    phase
                };
                staged.phase = Some(phase);
                head.staged = Some(Box::new(staged));
                Ok(true)
            }
            VisualInputBinding::Rejected { diagnostic, .. } => {
                Err(ImageBatchError::Rejected(diagnostic))
            }
        }
    }

    pub(super) fn finalize_visual_candidates(
        &mut self,
        first: &mut ImageInitializationCohortMember,
        additional: &mut [ImageInitializationCohortMember],
    ) -> InitResult<(ImageBatchPreparation, usize)> {
        let head = cohort_preparation::<R>(&mut first.preparation)?
            .ok_or_else(|| ImageBatchError::Rejected("missing visual candidate".into()))?;
        let preflight = self.seal_preflight(head);
        let mut staged = head
            .staged
            .take()
            .ok_or_else(|| ImageBatchError::Rejected("visual candidate was not admitted".into()))?;
        let original = &staged.members[0];
        if original.request_id != first.request_id
            || original.output_credit != first.resources.output_credit_bytes
            || !Arc::ptr_eq(
                &staged.pipeline,
                &self.execution.service_preparation_identity,
            )
        {
            return Err(ImageBatchError::Rejected(
                "visual candidate identity changed".into(),
            ));
        }
        let mut candidates = Vec::new();
        let mut ids = std::collections::BTreeSet::from([first.request_id]);
        for member in additional
            .iter_mut()
            .take(self.execution.config.maximum_batch_size.saturating_sub(1))
        {
            let Some(next) = cohort_preparation::<R>(&mut member.preparation)? else {
                break;
            };
            if !ids.insert(member.request_id)
                || next.staged.is_some()
                || next.visual.is_none()
                || !Arc::ptr_eq(&head.pipeline, &next.pipeline)
                || !Arc::ptr_eq(&head.assets, &next.assets)
                || next.correlation.map(|c| c.request_id) != Some(member.request_id)
            {
                break;
            }
            candidates.push((
                next,
                member.request_id,
                member.resources.output_credit_bytes,
            ));
        }
        while !candidates.is_empty() {
            match self.try_select_prefix(head, &mut staged, &mut candidates) {
                Ok(true) => break,
                Ok(false) => (),
                Err(error @ ImageBatchError::Fatal(_)) => return Err(error),
                Err(error) => {
                    tracing::debug!(target: "ferrum.image.capacity", %error, "uncommitted visual group declined");
                }
            }
            candidates.pop();
        }
        let count = candidates.len();
        drop(candidates);
        // Never speculate past an unaccepted FIFO candidate. Sizing may
        // shrink without changing the already admitted visual prefix.
        let width = staged.members.len();
        let maximum = head
            .assets
            .late_capacity(width)
            .min(self.execution.config.maximum_batch_size);
        if count == additional.len()
            && width > 1
            && width < self.execution.config.maximum_batch_size
            && head.assets.accepts_short_join()
        {
            // Keep the original grant. A real head must pass a fresh plan
            // after every bound input is known and before any token wave.
            staged.requirements.late = Some(LatePlan::BeforeInstall);
        } else if count == additional.len() && width < maximum {
            for capacity in (width + 1..=maximum).rev() {
                match self.reserve_late_members(head, &mut staged, capacity) {
                    Ok(reserved) => {
                        tracing::debug!(target: "ferrum.image.capacity", job = head.job, width, capacity, reserved, "late expansion reservation");
                        if reserved {
                            staged.late_preflight = preflight;
                            break;
                        }
                    }
                    Err(error @ ImageBatchError::Fatal(_)) => return Err(error),
                    Err(error) => {
                        tracing::debug!(target: "ferrum.image.capacity", %error, width, capacity, "late expansion reservation declined")
                    }
                }
            }
        }
        drop(std::mem::take(&mut first.preparation));
        for accepted in additional.iter_mut().take(count) {
            drop(std::mem::take(&mut accepted.preparation));
        }
        Ok((ImageBatchPreparation::new(*staged), count))
    }

    fn reserve_late_members(
        &mut self,
        head: &PreparedExpansion<R>,
        staged: &mut PreparedCohort<R>,
        capacity: usize,
    ) -> InitResult<bool> {
        let Some(weights) = self.execution.resident_stages.auxiliary.ready() else {
            return Ok(false);
        };
        let Some(limit) = self
            .execution
            .sources
            .assets
            .expansion
            .as_ref()
            .and_then(|config| config.options.engine.runtime.max_model_len)
        else {
            return Ok(false);
        };
        // The first visual is bound in staged. Its unbound metadata still
        // lives with head. Preserve every other real prompt and producer.
        let prefix = staged.prepared.as_mut().expect("admitted visual prefix");
        let width = prefix.len();
        let metadata = std::iter::once(&head.prepared)
            .chain(prefix.requests_mut().iter().skip(1))
            .chain(std::iter::repeat_n(&head.prepared, capacity - width))
            .map(|request| {
                request
                    .candidate_metadata()
                    .map_err(|e| preparation_error(e.into()))
            })
            .collect::<InitResult<Vec<_>>>()?;
        let mut sizing = head
            .assets
            .prepare_cohort(metadata)
            .map_err(|e| preparation_error(e.into()))?;
        sizing
            .reserve_late_members(width, limit)
            .map_err(|e| preparation_error(e.into()))?;
        let mut causal = head
            .assets
            .program_requirements(
                &self.expansion_composition(),
                ExpansionPlanRef::Cohort(&sizing),
                &self.execution.host,
                Some(weights),
            )
            .map_err(|e| preparation_error(e.into()))?;
        if causal.checked_attachment(weights) != Some(true) {
            return Ok(false);
        }
        let sizing_input = head
            .prepared
            .retained_visual_input_bytes(&self.execution.host)
            .map_err(|e| preparation_error(e.into()))?;
        for _ in width..capacity {
            causal.budget =
                super::super::requirements::late_reservation_budget(causal.budget, sizing_input)
                    .map_err(preparation_error)?;
        }
        let mut requirements =
            self.cohort_requirements(causal, prefix, staged.visuals.iter().map(Option::as_ref))?;
        let free = self.remaining_claims(sizing_input, &requirements, true)?;
        if !self
            .execution
            .program_reservation_fits(requirements.peak)
            .map_err(|failure| self.h3_step_error(failure))?
        {
            return Ok(false);
        }
        if !self.exchange_visual_scope(&mut staged.phase, &free) {
            return Ok(false);
        }
        requirements.late = Some(LatePlan::Reserved(Box::new(sizing)));
        staged.requirements = requirements;
        Ok(true)
    }

    fn try_select_prefix(
        &mut self,
        head: &PreparedExpansion<R>,
        staged: &mut PreparedCohort<R>,
        candidates: &mut [(&mut PreparedExpansion<R>, Uuid, usize)],
    ) -> InitResult<bool> {
        // Compare only the unbound contracts. The real first input remains
        // attached to the singleton for all fallible planning operations.
        let inputs = std::iter::once(&head.prepared)
            .chain(candidates.iter().map(|(next, _, _)| &next.prepared))
            .map(|input| {
                input
                    .candidate_metadata()
                    .map_err(|e| preparation_error(e.into()))
            })
            .collect::<InitResult<Vec<_>>>()?;
        // Only the remaining producers can overlap installed weights. The
        // head's bound input still precedes every one of their Host peaks.
        let visuals =
            std::iter::once(None).chain(candidates.iter().map(|(next, _, _)| next.visual.as_ref()));
        let (mut prepared, requirements) =
            self.plan_cohort(CohortInputs::Group(&head.assets, inputs), visuals)?;
        let retained = head
            .prepared
            .retained_visual_input_bytes(&self.execution.host)
            .map_err(|e| preparation_error(e.into()))?;
        if !self.admit_visual_extension(
            retained,
            &requirements,
            &mut staged.phase,
            &mut staged.receipts,
        )? {
            return Ok(false);
        }
        // Commit only now. No operation after this point can reject a member.
        let original = staged.prepared.take().expect("staged singleton");
        prepared.requests_mut()[0] = original.into_requests().pop().expect("bound head");
        staged.prepared = Some(prepared);
        staged.requirements = requirements;
        for (candidate, id, output) in candidates {
            staged.receipts.append(&mut candidate.receipts);
            staged.members.push(candidate.member(*id, *output));
            staged.visuals.push(candidate.visual.take());
        }
        Ok(true)
    }

    pub(super) fn admit_visual_extension(
        &mut self,
        retained: usize,
        requirements: &CohortRequirements,
        phase: &mut Option<HostMemoryScope>,
        receipts: &mut Vec<ImageStageReceipt>,
    ) -> InitResult<bool> {
        let resident = self.execution.resident_stages.auxiliary.ready();
        let compatible = resident
            .is_some_and(|weights| requirements.causal.checked_attachment(weights) == Some(true));
        let free = self.remaining_claims(retained, requirements, resident.is_some())?;
        if !self
            .execution
            .admit_program_extension(requirements.peak, compatible, receipts)
            .map_err(|failure| self.h3_step_error(failure))?
        {
            return Ok(false);
        }
        Ok(self.exchange_visual_scope(phase, &free))
    }

    fn remaining_claims(
        &self,
        retained: usize,
        requirements: &CohortRequirements,
        attached: bool,
    ) -> InitResult<[(HostMemoryClass, usize); 4]> {
        let mut free = requirements.claims(attached);
        // Exchange keeps live input in the old scope's charge. This hard
        // bound includes it once and cannot reject a feasible exchange.
        // Check it before the device admission can evict idle weights.
        self.execution
            .check_scope_capacity_with_retained_diagnostics(&free)
            .map_err(|e| preparation_error(e.into()))?;
        // Bound inputs are live, so the replacement needs only the
        // remaining bytes. Output and ingress stay in the original jobs.
        for (class, bytes) in &mut free {
            if *class == HostMemoryClass::InputPreprocess {
                *bytes = bytes.checked_sub(retained).ok_or_else(|| {
                    ImageBatchError::Rejected(
                        "visual candidate input exceeds the aggregate grant".into(),
                    )
                })?;
            }
        }
        Ok(free)
    }

    fn exchange_visual_scope(
        &self,
        slot: &mut Option<HostMemoryScope>,
        free: &[(HostMemoryClass, usize); 4],
    ) -> bool {
        let phase = slot.take().expect("visual group owns its original phase");
        *slot = Some(match self.execution.host.exchange_scope(phase, free) {
            Ok(replacement) => replacement,
            Err(failure) => {
                let (error, original) = failure.into_parts();
                *slot = Some(original);
                tracing::debug!(target: "ferrum.image.capacity", %error, "visual candidate scope unchanged");
                return false;
            }
        });
        true
    }
}
