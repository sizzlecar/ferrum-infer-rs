//! Handle dynamic capacity and backing maintenance for sequence extensions, steps and waves.

use super::*;

pub(super) enum VNextExecutionCapacityDecision<T> {
    Ready(T),
    Deferred(ExecutorExecutionCapacityDeferral),
    RequestStateDeferred(ExecutorRequestStateDeferral),
}

pub(super) enum VNextExecutionMaintenanceSource<'a> {
    Logical(&'a AdmissionDeferred),
    Backing(&'a DynamicBackingDeferred),
}

impl<R: DeviceRuntime> ProgramExecutor<R> {
    pub(super) fn current_execution_capacity_epochs(&self) -> Result<ExecutorAdmissionEpochs> {
        self.plan_resources
            .dynamic_pool_status()
            .map(|status| ExecutorAdmissionEpochs::from_capacity(status.epochs()))
            .map_err(|error| FerrumError::backend(error.to_string()))
    }

    pub(super) fn deferred(scope: &str, deferred: &AdmissionDeferred) -> FerrumError {
        FerrumError::resource_exhausted(format!(
            "vNext {scope} deferred with action {:?} until capacity epoch changes: {:?}",
            deferred.action(),
            deferred.blockers()
        ))
    }

    pub(super) fn execution_maintenance_decision<'a>(
        &self,
        stage: ExecutorExecutionCapacityStage,
        outcome: DynamicDeferredMaintenanceOutcome,
        source: VNextExecutionMaintenanceSource<'_>,
        participants: impl IntoIterator<Item = &'a VNextSequence<R>>,
        progress_receipts: &mut Vec<DynamicPoolGrowthBatchReceipt>,
        prefix_maintenance: &mut prefix_cache::PrefixPressureMaintenance,
    ) -> Result<Option<ExecutorExecutionCapacityDeferral>> {
        match outcome {
            DynamicDeferredMaintenanceOutcome::RetryAdmission { .. } => Ok(None),
            DynamicDeferredMaintenanceOutcome::Maintained(receipt) => {
                progress_receipts.push(receipt.clone());
                let Some(sink) = self.event_sink.read().clone() else {
                    return Ok(None);
                };
                if !sink.records_execution_resource_maintenance() {
                    return Ok(None);
                }
                let stage = match stage {
                    ExecutorExecutionCapacityStage::SequenceExtension => {
                        ExecutionResourceMaintenanceStage::SequenceExtension
                    }
                    ExecutorExecutionCapacityStage::StepAdmission => {
                        ExecutionResourceMaintenanceStage::StepAdmission
                    }
                    ExecutorExecutionCapacityStage::SubmissionWave => {
                        ExecutionResourceMaintenanceStage::SubmissionWave
                    }
                };
                let maintenance = BoundExecutionResourceMaintenance::bind(
                    stage,
                    participants
                        .into_iter()
                        .map(|sequence| sequence.active_binding.as_ref()),
                    receipt,
                )
                .map_err(|error| {
                    FerrumError::backend(format!(
                        "vNext execution resource maintenance binding: {error}"
                    ))
                })?;
                crate::event_sink::resolve_event_delivery(
                    sink.as_ref(),
                    sink.record_execution_resource_maintenance(maintenance),
                )
                .map_err(|error| {
                    FerrumError::backend(format!(
                        "vNext execution resource maintenance event: {error}"
                    ))
                })?;
                Ok(None)
            }
            DynamicDeferredMaintenanceOutcome::WaitForRelease {
                current_epochs,
                wait_condition,
                pressure,
                maintenance_boundary,
            } => {
                if prefix_maintenance.eviction_after_wait(self, &wait_condition) {
                    return Ok(None);
                }
                match source {
                    VNextExecutionMaintenanceSource::Logical(source) => {
                        ExecutorExecutionCapacityDeferral::from_admission_maintenance(
                            source,
                            ExecutorAdmissionEpochs::from_capacity(current_epochs),
                            wait_condition,
                            pressure,
                            maintenance_boundary,
                            stage,
                        )
                    }
                    VNextExecutionMaintenanceSource::Backing(source) => {
                        ExecutorExecutionCapacityDeferral::from_backing_maintenance(
                            source,
                            ExecutorAdmissionEpochs::from_capacity(current_epochs),
                            wait_condition,
                            pressure,
                            maintenance_boundary,
                            stage,
                        )
                    }
                }
                .map(Some)
            }
        }
    }

    fn bind_execution_maintenance_retry(
        &self,
        deferral: ExecutorExecutionCapacityDeferral,
        attempts: u32,
        receipts: &[DynamicPoolGrowthBatchReceipt],
        affected_request_ids: Vec<RequestId>,
    ) -> Result<ExecutorExecutionCapacityDeferral> {
        if receipts.is_empty() {
            return Ok(deferral);
        }
        let status = self
            .plan_resources
            .dynamic_pool_status()
            .map_err(|error| FerrumError::backend(error.to_string()))?;
        deferral.with_relevant_maintenance_retry(
            attempts,
            receipts,
            status.pools(),
            affected_request_ids,
        )
    }

    pub(super) fn execution_capacity_error(
        deferral: &ExecutorExecutionCapacityDeferral,
    ) -> FerrumError {
        FerrumError::resource_exhausted(format!(
            "vNext {:?} is waiting for an exact capacity source change: {:?}",
            deferral.stage(),
            deferral.wait_condition().observed()
        ))
    }

    pub(super) fn extend_sequence_with_capacity(
        &self,
        sequence: &VNextSequence<R>,
        target: ResourceWorkShape,
    ) -> Result<VNextExecutionCapacityDecision<()>> {
        let mut prefix_maintenance = self.prefix_pressure_maintenance();
        let mut backing_attempts = 0;
        let mut maintenance_receipts = Vec::new();
        let mut rechecks = 0;
        loop {
            if !sequence.active.load(Ordering::Acquire) {
                return Err(FerrumError::cancelled(
                    "vNext sequence was released while awaiting capacity",
                ));
            }
            let request = SequenceResourceExtensionRequest::new(
                target.clone(),
                AdmissionPressureAction::WaitForRelease,
            )
            .map_err(|error| FerrumError::backend(error.to_string()))?;
            let request = match self.policy.admission().sequence_backing_growth {
                SequenceBackingGrowthPolicy::Exact => request,
                SequenceBackingGrowthPolicy::PagedGroup(pages) => {
                    request.with_paged_growth_group(pages)
                }
                SequenceBackingGrowthPolicy::PagedGroupGrowOnly(pages) => {
                    request.with_paged_growth_group_grow_only(pages)
                }
            };
            match sequence
                .session
                .try_ensure_backing_covers(request)
                .map_err(|error| FerrumError::backend(error.to_string()))?
            {
                SequenceResourceExtensionDecision::Current(_)
                | SequenceResourceExtensionDecision::Extended(_) => {
                    return Ok(VNextExecutionCapacityDecision::Ready(()))
                }
                SequenceResourceExtensionDecision::RetryRequired(_) => {
                    if rechecks >= MAX_EXTENSION_RECHECKS {
                        return Err(FerrumError::resource_exhausted(
                            "vNext sequence extension is waiting for the prior frame to retire",
                        ));
                    }
                    rechecks += 1;
                    std::thread::yield_now();
                }
                SequenceResourceExtensionDecision::Deferred(deferred) => {
                    let retained_resident =
                        if deferred.action() == DeferredAction::AwaitBackingGrowth {
                            self.retain_resident_decode_for_growth()
                        } else {
                            self.release_resident_decode();
                            false
                        };
                    match self.recover_prefix_pressure(&mut prefix_maintenance, &deferred)? {
                        prefix_cache::PrefixPressureRecovery::Maintained(receipt) => {
                            if !receipt.growths().is_empty() {
                                let _ = self.execution_maintenance_decision(
                                    ExecutorExecutionCapacityStage::SequenceExtension,
                                    DynamicDeferredMaintenanceOutcome::Maintained(receipt),
                                    VNextExecutionMaintenanceSource::Logical(&deferred),
                                    std::iter::once(sequence),
                                    &mut maintenance_receipts,
                                    &mut prefix_maintenance,
                                )?;
                            }
                            continue;
                        }
                        prefix_cache::PrefixPressureRecovery::Evicted => continue,
                        prefix_cache::PrefixPressureRecovery::Unchanged => {}
                    }
                    self.metrics
                        .extension_deferrals
                        .fetch_add(1, Ordering::Relaxed);
                    if deferred.action() == DeferredAction::WaitForRelease {
                        return ExecutorExecutionCapacityDeferral::from_admission(
                            &deferred,
                            ExecutorExecutionCapacityStage::SequenceExtension,
                        )
                        .map(VNextExecutionCapacityDecision::Deferred);
                    }
                    if deferred.action() != DeferredAction::AwaitBackingGrowth {
                        return Err(Self::deferred("sequence extension", &deferred));
                    }
                    if !backing_maintenance::allows_backing_attempt(
                        &prefix_maintenance,
                        backing_attempts,
                        &maintenance_receipts,
                    ) {
                        if retained_resident {
                            self.release_resident_decode();
                            continue;
                        }
                        let deferral = ExecutorExecutionCapacityDeferral::from_pending_maintenance(
                            &deferred,
                            ExecutorExecutionCapacityStage::SequenceExtension,
                        )?;
                        return self
                            .bind_execution_maintenance_retry(
                                deferral,
                                backing_attempts,
                                &maintenance_receipts,
                                vec![sequence.request_id().clone()],
                            )
                            .map(VNextExecutionCapacityDecision::Deferred);
                    }
                    backing_attempts += 1;
                    let outcome = self
                        .plan_resources
                        .maintain_for_admission_deferred(&deferred)
                        .map_err(|error| FerrumError::backend(error.to_string()))?;
                    if let Some(deferred) = self.execution_maintenance_decision(
                        ExecutorExecutionCapacityStage::SequenceExtension,
                        outcome,
                        VNextExecutionMaintenanceSource::Logical(&deferred),
                        std::iter::once(sequence),
                        &mut maintenance_receipts,
                        &mut prefix_maintenance,
                    )? {
                        if retained_resident {
                            // Retry after releasing retained claims before
                            // exposing a pressure deferral to the scheduler.
                            self.release_resident_decode();
                            continue;
                        }
                        return Ok(VNextExecutionCapacityDecision::Deferred(deferred));
                    }
                }
                SequenceResourceExtensionDecision::BackingDeferred(deferred) => {
                    let retained_resident = self.retain_resident_decode_for_growth();
                    self.metrics
                        .backing_deferrals
                        .fetch_add(1, Ordering::Relaxed);
                    if !backing_maintenance::allows_backing_attempt(
                        &prefix_maintenance,
                        backing_attempts,
                        &maintenance_receipts,
                    ) {
                        if retained_resident {
                            self.release_resident_decode();
                            continue;
                        }
                        let deferral = ExecutorExecutionCapacityDeferral::from_backing(
                            deferred.evidence(),
                            ExecutorExecutionCapacityStage::SequenceExtension,
                        )?;
                        return self
                            .bind_execution_maintenance_retry(
                                deferral,
                                backing_attempts,
                                &maintenance_receipts,
                                vec![sequence.request_id().clone()],
                            )
                            .map(VNextExecutionCapacityDecision::Deferred);
                    }
                    backing_attempts += 1;
                    let outcome = deferred
                        .maintain()
                        .map_err(|error| FerrumError::backend(error.to_string()))?;
                    if let Some(deferred) = self.execution_maintenance_decision(
                        ExecutorExecutionCapacityStage::SequenceExtension,
                        outcome,
                        VNextExecutionMaintenanceSource::Backing(deferred.evidence()),
                        std::iter::once(sequence),
                        &mut maintenance_receipts,
                        &mut prefix_maintenance,
                    )? {
                        if retained_resident {
                            self.release_resident_decode();
                            continue;
                        }
                        return Ok(VNextExecutionCapacityDecision::Deferred(deferred));
                    }
                }
                SequenceResourceExtensionDecision::PermanentRejected(rejected) => {
                    return Err(FerrumError::request_validation(format!(
                        "vNext sequence extension exceeds the configured fit ceiling: {rejected:?}"
                    )))
                }
            }
        }
    }

    pub(super) fn extend_sequence(
        &self,
        sequence: &VNextSequence<R>,
        target: ResourceWorkShape,
    ) -> Result<()> {
        match self.extend_sequence_with_capacity(sequence, target)? {
            VNextExecutionCapacityDecision::Ready(()) => Ok(()),
            VNextExecutionCapacityDecision::Deferred(deferred) => {
                Err(Self::execution_capacity_error(&deferred))
            }
            VNextExecutionCapacityDecision::RequestStateDeferred(_) => Err(FerrumError::internal(
                "sequence extension unexpectedly produced a Request-state deferral",
            )),
        }
    }

    pub(super) fn step_request_for_spans(
        &self,
        batch: &ExecutionBatchParticipants<R>,
        spans: &[TokenSpanWork],
        kind: VNextExecutionWaveKind,
    ) -> Result<StepResourceAdmissionRequest> {
        let timing_enabled = self.host_dispatch_timing_enabled();
        let phase_timing = self.metrics.wave_timing_for(kind);
        let _timing = self
            .metrics
            .wave_timing
            .resource_step_request_prepare
            .start_if(timing_enabled);
        let _phase_timing = phase_timing
            .resource_step_request_prepare
            .start_if(timing_enabled);
        let work_shape = Arc::new(
            batch
                .bind_work_shape(spans.to_vec())
                .map_err(|error| FerrumError::backend(error.to_string()))?,
        );
        let token_work = work_shape
            .token_view()
            .map_err(|error| FerrumError::backend(error.to_string()))?;
        let reusable_bucket_id = self
            .resolved_plan
            .execution_plan()
            .payload()
            .memory()
            .reusable_execution()
            .and_then(|plan| {
                plan.buckets().iter().find(|resolved| {
                    let bucket = resolved.bucket();
                    bucket.class_id().as_str() == kind.reusable_execution_class()
                        && bucket.capacity().covers(
                            token_work.immediate_sequences(),
                            token_work.immediate_tokens(),
                            token_work.immediate_pages(),
                        )
                })
            })
            .map(|resolved| resolved.bucket().bucket_id().clone());
        let request = StepResourceAdmissionRequest::new(
            work_shape,
            AdmissionFitPolicy::ImmediateOnly,
            AdmissionPressureAction::WaitForRelease,
        )
        .map_err(|error| FerrumError::backend(error.to_string()))?;
        Ok(match reusable_bucket_id {
            Some(bucket_id) => request.with_reusable_execution_bucket(bucket_id),
            None => request,
        })
    }

    fn try_begin_step_for_spans(
        &self,
        batch: &ExecutionBatchParticipants<R>,
        spans: &[TokenSpanWork],
        kind: VNextExecutionWaveKind,
    ) -> Result<StepResourceAdmissionDecision<R>> {
        let timing_enabled = self.host_dispatch_timing_enabled();
        let phase_timing = self.metrics.wave_timing_for(kind);
        let request = self.step_request_for_spans(batch, spans, kind)?;
        {
            let _timing = self
                .metrics
                .wave_timing
                .resource_step_admission
                .start_if(timing_enabled);
            let _phase_timing = phase_timing
                .resource_step_admission
                .start_if(timing_enabled);
            let decision = if timing_enabled {
                batch.try_begin_step_profiled(request, &self.lane, |phase, duration| {
                    self.metrics
                        .wave_timing
                        .resource_step_admission_breakdown
                        .record(phase, duration);
                    phase_timing
                        .resource_step_admission_breakdown
                        .record(phase, duration);
                })
            } else {
                batch.try_begin_step(request, &self.lane)
            };
            decision.map_err(|error| FerrumError::backend(error.to_string()))
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(super) fn begin_step(
        &self,
        batch: &ExecutionBatchParticipants<R>,
        sequence: &Arc<VNextSequence<R>>,
        span: &TokenSpanWork,
    ) -> Result<Arc<StepResourceLease<R>>> {
        self.begin_step_for_spans(
            batch,
            std::slice::from_ref(sequence),
            std::slice::from_ref(span),
        )
    }

    pub(super) fn begin_step_for_spans(
        &self,
        batch: &ExecutionBatchParticipants<R>,
        sequences: &[Arc<VNextSequence<R>>],
        spans: &[TokenSpanWork],
    ) -> Result<Arc<StepResourceLease<R>>> {
        match self.begin_step_for_spans_with_capacity(
            batch,
            sequences,
            spans,
            VNextExecutionWaveKind::Decode,
        )? {
            VNextExecutionCapacityDecision::Ready(step) => Ok(step),
            VNextExecutionCapacityDecision::Deferred(deferred) => {
                Err(Self::execution_capacity_error(&deferred))
            }
            VNextExecutionCapacityDecision::RequestStateDeferred(_) => Err(FerrumError::internal(
                "step admission unexpectedly produced a Request-state deferral",
            )),
        }
    }

    pub(super) fn begin_step_for_spans_with_capacity(
        &self,
        batch: &ExecutionBatchParticipants<R>,
        sequences: &[Arc<VNextSequence<R>>],
        spans: &[TokenSpanWork],
        kind: VNextExecutionWaveKind,
    ) -> Result<VNextExecutionCapacityDecision<Arc<StepResourceLease<R>>>> {
        if sequences.is_empty()
            || sequences.len() != batch.sessions().len()
            || batch
                .sessions()
                .iter()
                .zip(sequences)
                .any(|(session, sequence)| !Arc::ptr_eq(session, &sequence.session))
        {
            return Err(FerrumError::internal(
                "vNext step maintenance participants differ from the canonical batch",
            ));
        }
        let mut prefix_maintenance = self.prefix_pressure_maintenance();
        let mut backing_attempts = 0;
        let mut maintenance_receipts = Vec::new();
        loop {
            match self.try_begin_step_for_spans(batch, spans, kind)? {
                StepResourceAdmissionDecision::Admitted(step) => {
                    return Ok(VNextExecutionCapacityDecision::Ready(step))
                }
                StepResourceAdmissionDecision::Deferred(deferred) => {
                    self.metrics.step_deferrals.fetch_add(1, Ordering::Relaxed);
                    if deferred.action() == DeferredAction::WaitForRelease {
                        return ExecutorExecutionCapacityDeferral::from_admission(
                            &deferred,
                            ExecutorExecutionCapacityStage::StepAdmission,
                        )
                        .map(VNextExecutionCapacityDecision::Deferred);
                    }
                    if deferred.action() != DeferredAction::AwaitBackingGrowth {
                        return Err(Self::deferred("step admission", &deferred));
                    }
                    if !backing_maintenance::allows_backing_attempt(
                        &prefix_maintenance,
                        backing_attempts,
                        &maintenance_receipts,
                    ) {
                        let deferral = ExecutorExecutionCapacityDeferral::from_pending_maintenance(
                            &deferred,
                            ExecutorExecutionCapacityStage::StepAdmission,
                        )?;
                        return self
                            .bind_execution_maintenance_retry(
                                deferral,
                                backing_attempts,
                                &maintenance_receipts,
                                sequences
                                    .iter()
                                    .map(|sequence| sequence.request_id().clone())
                                    .collect(),
                            )
                            .map(VNextExecutionCapacityDecision::Deferred);
                    }
                    backing_attempts += 1;
                    let outcome = self
                        .plan_resources
                        .maintain_for_admission_deferred(&deferred)
                        .map_err(|error| FerrumError::backend(error.to_string()))?;
                    if let Some(deferred) = self.execution_maintenance_decision(
                        ExecutorExecutionCapacityStage::StepAdmission,
                        outcome,
                        VNextExecutionMaintenanceSource::Logical(&deferred),
                        sequences.iter().map(Arc::as_ref),
                        &mut maintenance_receipts,
                        &mut prefix_maintenance,
                    )? {
                        return Ok(VNextExecutionCapacityDecision::Deferred(deferred));
                    }
                }
                StepResourceAdmissionDecision::BackingDeferred(deferred) => {
                    self.metrics
                        .backing_deferrals
                        .fetch_add(1, Ordering::Relaxed);
                    if !backing_maintenance::allows_backing_attempt(
                        &prefix_maintenance,
                        backing_attempts,
                        &maintenance_receipts,
                    ) {
                        let deferral = ExecutorExecutionCapacityDeferral::from_backing(
                            deferred.evidence(),
                            ExecutorExecutionCapacityStage::StepAdmission,
                        )?;
                        return self
                            .bind_execution_maintenance_retry(
                                deferral,
                                backing_attempts,
                                &maintenance_receipts,
                                sequences
                                    .iter()
                                    .map(|sequence| sequence.request_id().clone())
                                    .collect(),
                            )
                            .map(VNextExecutionCapacityDecision::Deferred);
                    }
                    backing_attempts += 1;
                    let outcome = deferred
                        .maintain()
                        .map_err(|error| FerrumError::backend(error.to_string()))?;
                    if let Some(deferred) = self.execution_maintenance_decision(
                        ExecutorExecutionCapacityStage::StepAdmission,
                        outcome,
                        VNextExecutionMaintenanceSource::Backing(deferred.evidence()),
                        sequences.iter().map(Arc::as_ref),
                        &mut maintenance_receipts,
                        &mut prefix_maintenance,
                    )? {
                        return Ok(VNextExecutionCapacityDecision::Deferred(deferred));
                    }
                }
                StepResourceAdmissionDecision::PermanentRejected(rejected) => {
                    return Err(FerrumError::backend(format!(
                        "vNext execution step exceeds its immutable plan: {rejected:?}"
                    )))
                }
            }
        }
    }

    fn try_prepare_wave_for_spans(
        &self,
        step: &Arc<StepResourceLease<R>>,
        spans: &[TokenSpanWork],
    ) -> Result<StepSubmissionWaveAdmissionDecision<R>> {
        let work_shape = step
            .shared_all_invocation_work_shape(spans)
            .map_err(|error| FerrumError::backend(error.to_string()))?;
        step.try_prepare_full_plan_submission_wave(
            work_shape,
            AdmissionFitPolicy::ImmediateOnly,
            AdmissionPressureAction::WaitForRelease,
        )
        .map_err(|error| FerrumError::backend(error.to_string()))
    }

    pub(super) fn validate_step_maintenance_participants(
        step: &StepResourceLease<R>,
        sequences: &[Arc<VNextSequence<R>>],
    ) -> Result<()> {
        if sequences.is_empty()
            || step.participant_count() as usize != sequences.len()
            || step
                .participants()
                .zip(sequences)
                .any(|(resources, sequence)| !Arc::ptr_eq(resources, sequence.session.resources()))
        {
            return Err(FerrumError::internal(
                "vNext submission-wave maintenance participants differ from the exact step",
            ));
        }
        Ok(())
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(super) fn prepare_wave(
        &self,
        step: &Arc<StepResourceLease<R>>,
        sequence: &Arc<VNextSequence<R>>,
        span: &TokenSpanWork,
    ) -> Result<PreparedStepSubmissionWave<R>> {
        self.prepare_wave_for_spans(
            step,
            std::slice::from_ref(sequence),
            std::slice::from_ref(span),
        )
    }

    pub(super) fn prepare_wave_for_spans(
        &self,
        step: &Arc<StepResourceLease<R>>,
        sequences: &[Arc<VNextSequence<R>>],
        spans: &[TokenSpanWork],
    ) -> Result<PreparedStepSubmissionWave<R>> {
        match self.prepare_wave_for_spans_with_capacity(
            step,
            sequences,
            spans,
            VNextExecutionWaveKind::Decode,
        )? {
            VNextExecutionCapacityDecision::Ready(wave) => Ok(wave),
            VNextExecutionCapacityDecision::Deferred(deferred) => {
                Err(Self::execution_capacity_error(&deferred))
            }
            VNextExecutionCapacityDecision::RequestStateDeferred(deferred) => {
                Err(FerrumError::resource_exhausted(format!(
                    "vNext synchronous submission wave is waiting for Request-state hazards: {:?}",
                    deferred.hazard().blockers()
                )))
            }
        }
    }

    pub(super) fn prepare_wave_for_spans_with_capacity(
        &self,
        step: &Arc<StepResourceLease<R>>,
        sequences: &[Arc<VNextSequence<R>>],
        spans: &[TokenSpanWork],
        kind: VNextExecutionWaveKind,
    ) -> Result<VNextExecutionCapacityDecision<PreparedStepSubmissionWave<R>>> {
        if sequences.len() != spans.len() {
            return Err(FerrumError::internal(
                "vNext submission-wave maintenance participants differ from the work spans",
            ));
        }
        Self::validate_step_maintenance_participants(step, sequences)?;
        let timing_enabled = self.host_dispatch_timing_enabled();
        let phase_timing = self.metrics.wave_timing_for(kind);
        let _timing = self
            .metrics
            .wave_timing
            .resource_submission_wave_prepare
            .start_if(timing_enabled);
        let _phase_timing = phase_timing
            .resource_submission_wave_prepare
            .start_if(timing_enabled);
        let mut prefix_maintenance = self.prefix_pressure_maintenance();
        let mut backing_attempts = 0;
        let mut maintenance_receipts = Vec::new();
        loop {
            match self.try_prepare_wave_for_spans(step, spans)? {
                StepSubmissionWaveAdmissionDecision::Prepared(wave) => {
                    self.metrics.prepared_wave_topology.record(&wave);
                    return Ok(VNextExecutionCapacityDecision::Ready(wave));
                }
                StepSubmissionWaveAdmissionDecision::Deferred(deferred) => {
                    self.metrics.wave_deferrals.fetch_add(1, Ordering::Relaxed);
                    if deferred.action() == DeferredAction::WaitForRelease {
                        return ExecutorExecutionCapacityDeferral::from_admission(
                            &deferred,
                            ExecutorExecutionCapacityStage::SubmissionWave,
                        )
                        .map(VNextExecutionCapacityDecision::Deferred);
                    }
                    if deferred.action() != DeferredAction::AwaitBackingGrowth {
                        return Err(Self::deferred("submission wave", &deferred));
                    }
                    if !backing_maintenance::allows_backing_attempt(
                        &prefix_maintenance,
                        backing_attempts,
                        &maintenance_receipts,
                    ) {
                        let deferral = ExecutorExecutionCapacityDeferral::from_pending_maintenance(
                            &deferred,
                            ExecutorExecutionCapacityStage::SubmissionWave,
                        )?;
                        return self
                            .bind_execution_maintenance_retry(
                                deferral,
                                backing_attempts,
                                &maintenance_receipts,
                                sequences
                                    .iter()
                                    .map(|sequence| sequence.request_id().clone())
                                    .collect(),
                            )
                            .map(VNextExecutionCapacityDecision::Deferred);
                    }
                    backing_attempts += 1;
                    let outcome = self
                        .plan_resources
                        .maintain_for_admission_deferred(&deferred)
                        .map_err(|error| FerrumError::backend(error.to_string()))?;
                    if let Some(deferred) = self.execution_maintenance_decision(
                        ExecutorExecutionCapacityStage::SubmissionWave,
                        outcome,
                        VNextExecutionMaintenanceSource::Logical(&deferred),
                        sequences.iter().map(Arc::as_ref),
                        &mut maintenance_receipts,
                        &mut prefix_maintenance,
                    )? {
                        return Ok(VNextExecutionCapacityDecision::Deferred(deferred));
                    }
                }
                StepSubmissionWaveAdmissionDecision::BackingDeferred(deferred) => {
                    self.metrics
                        .backing_deferrals
                        .fetch_add(1, Ordering::Relaxed);
                    if !backing_maintenance::allows_backing_attempt(
                        &prefix_maintenance,
                        backing_attempts,
                        &maintenance_receipts,
                    ) {
                        let deferral = ExecutorExecutionCapacityDeferral::from_backing(
                            deferred.evidence(),
                            ExecutorExecutionCapacityStage::SubmissionWave,
                        )?;
                        return self
                            .bind_execution_maintenance_retry(
                                deferral,
                                backing_attempts,
                                &maintenance_receipts,
                                sequences
                                    .iter()
                                    .map(|sequence| sequence.request_id().clone())
                                    .collect(),
                            )
                            .map(VNextExecutionCapacityDecision::Deferred);
                    }
                    backing_attempts += 1;
                    let outcome = deferred
                        .maintain()
                        .map_err(|error| FerrumError::backend(error.to_string()))?;
                    if let Some(deferred) = self.execution_maintenance_decision(
                        ExecutorExecutionCapacityStage::SubmissionWave,
                        outcome,
                        VNextExecutionMaintenanceSource::Backing(deferred.evidence()),
                        sequences.iter().map(Arc::as_ref),
                        &mut maintenance_receipts,
                        &mut prefix_maintenance,
                    )? {
                        return Ok(VNextExecutionCapacityDecision::Deferred(deferred));
                    }
                }
                StepSubmissionWaveAdmissionDecision::PermanentRejected(rejected) => {
                    return Err(FerrumError::backend(format!(
                        "vNext submission wave exceeds its immutable plan: {rejected:?}"
                    )))
                }
                StepSubmissionWaveAdmissionDecision::RequestStateDeferred(deferred) => {
                    let mut request_ids = Vec::new();
                    for sequence in sequences {
                        let request_authority = sequence.session.resources().request_authority();
                        if deferred
                            .blockers()
                            .iter()
                            .any(|blocker| blocker.request() == request_authority)
                            && !request_ids.contains(sequence.request_id())
                        {
                            request_ids.push(sequence.request_id().clone());
                        }
                    }
                    return ExecutorRequestStateDeferral::new(
                        ExecutorExecutionCapacityStage::SubmissionWave,
                        request_ids,
                        deferred,
                    )
                    .map(VNextExecutionCapacityDecision::RequestStateDeferred);
                }
                StepSubmissionWaveAdmissionDecision::RequestStateSplitRequired(split) => {
                    return Err(FerrumError::internal(format!(
                        "vNext product executor reached an unsplit sibling Request-state wave for request {:?}: {:?}",
                        split.request(),
                        split.resource_ids()
                    )))
                }
                StepSubmissionWaveAdmissionDecision::RequestStatePoisoned(poison) => {
                    return Err(FerrumError::backend(format!(
                        "vNext Request-state resource is poisoned: {poison:?}"
                    )))
                }
            }
        }
    }
}
