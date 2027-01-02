//! Choose eager or reusable submission and dispatch one prepared participant wave.

use super::*;

pub(super) const fn submission_execution_policy_for_timing(
    timing_mode: DeviceTimingMode,
) -> SubmissionExecutionPolicy {
    match timing_mode {
        DeviceTimingMode::Verification => SubmissionExecutionPolicy::determinism_eager(0),
        DeviceTimingMode::Off
        | DeviceTimingMode::Completion
        | DeviceTimingMode::Replay
        | DeviceTimingMode::Kernel => SubmissionExecutionPolicy::adaptive(),
    }
}

pub(super) const fn submission_execution_policy_for_wave(
    timing_mode: DeviceTimingMode,
    decode_only: bool,
    kind: VNextExecutionWaveKind,
) -> SubmissionExecutionPolicy {
    if decode_only
        && !matches!(kind, VNextExecutionWaveKind::Decode)
        && !matches!(timing_mode, DeviceTimingMode::Verification)
    {
        SubmissionExecutionPolicy::eager()
    } else {
        submission_execution_policy_for_timing(timing_mode)
    }
}

pub(super) const fn reusable_catalog_lookup_allowed(
    has_startup_plan: bool,
    direct_reusable_execution_allowed: bool,
    direct_reusable_execution_already_attempted: bool,
) -> bool {
    has_startup_plan
        && direct_reusable_execution_allowed
        && !direct_reusable_execution_already_attempted
}

pub(super) const fn reusable_program_identity_required(
    has_startup_plan: bool,
    catalog_installed: bool,
    direct_reusable_execution_allowed: bool,
    direct_reusable_execution_already_attempted: bool,
) -> bool {
    has_startup_plan
        && (!catalog_installed
            || reusable_catalog_lookup_allowed(
                true,
                direct_reusable_execution_allowed,
                direct_reusable_execution_already_attempted,
            ))
}

pub(super) enum DispatchOutcome<R: DeviceRuntime> {
    Submitted {
        completion: CompletionHandle<R>,
        observation: SubmissionObservation,
    },
    QuiescentFailure(FerrumError),
    SubmissionIndeterminate {
        message: String,
        recovery: IndeterminateSubmissionHandle<R>,
    },
    PostSubmitContract {
        message: String,
        completion: CompletionHandle<R>,
        observation: SubmissionObservation,
    },
}

impl<R: DeviceRuntime> ProgramExecutor<R> {
    /// Optional media rows may introduce transfers absent from a text capture.
    /// Keep ordinary text batches eligible for the configured replay policy.
    pub(super) fn wave_has_optional_conditioning(
        &self,
        participants: &[VNextExecutionParticipant<'_, R>],
    ) -> bool {
        self.io
            .causal_inputs
            .as_ref()
            .is_some_and(|inputs| inputs.schema.has_zero_default())
            && participants
                .iter()
                .any(|participant| participant.sequence.causal_inputs.is_some())
    }

    pub(super) fn dispatch_participant_wave(
        &self,
        participants: &[VNextExecutionParticipant<'_, R>],
        wave: PreparedStepSubmissionWave<R>,
        kind: VNextExecutionWaveKind,
        output_modes: &ProductReadbackModes,
        token_mask_plans: &[VNextProductTokenMaskSubmissionPlan],
        managed_wave: Option<&ManagedWaveIo>,
        mut cold_wave: Option<&mut reusable_cold_path::WaveObservation<'_>>,
        resident_bootstrap: Option<Arc<ResidentDecodeReservation<R>>>,
        resident_install: &mut Option<Arc<ResidentDecodeProgram<R>>>,
        facts_capture: ExecutionFactsCapture,
    ) -> DispatchOutcome<R> {
        if participants.is_empty()
            || participants.len() != token_mask_plans.len()
            || participants.len() != output_modes.len()
        {
            return DispatchOutcome::QuiescentFailure(FerrumError::internal(
                "vNext submission wave requires matching participants and token-mask decisions",
            ));
        }
        let active_bindings = || {
            participants
                .iter()
                .map(|participant| participant.sequence.active_binding.as_ref())
        };
        let timing_enabled = self.host_dispatch_timing_enabled();
        let phase_timing = self.metrics.wave_timing_for(kind);
        let uploads = match self.prepare_participant_uploads(
            participants,
            kind,
            output_modes,
            token_mask_plans,
            managed_wave,
        ) {
            Ok(uploads) => uploads,
            Err(error) => return DispatchOutcome::QuiescentFailure(error),
        };

        let mut wave = wave;
        let mut retries = 0;
        let mut reusable_direct_attempted = false;
        loop {
            let identity = match {
                let _timing = self
                    .metrics
                    .wave_timing
                    .wave_identity_bind
                    .start_if(timing_enabled);
                let _phase_timing = phase_timing.wave_identity_bind.start_if(timing_enabled);
                OperationDispatch::bind_compiled_submission_wave_identity_with_preparation(
                    &self.submission_wave_identity,
                    active_bindings(),
                    &wave,
                    &self.lane,
                    self.invocation_preparation_strategy,
                )
            } {
                Ok(identity) => identity,
                Err(error) => {
                    return DispatchOutcome::QuiescentFailure(FerrumError::backend(
                        error.to_string(),
                    ))
                }
            };
            let timing_sink = VNextWaveTimingSink {
                aggregate: &self.metrics.wave_timing,
                phase: phase_timing,
            };
            let device_timing_mode = self.device_timing_mode();
            let optional_conditioning = self.wave_has_optional_conditioning(participants);
            let replay_wave = !optional_conditioning
                && (!self.device_reusable_execution_decode_only
                    || matches!(kind, VNextExecutionWaveKind::Decode));
            let execution_policy =
                if optional_conditioning && device_timing_mode != DeviceTimingMode::Verification {
                    SubmissionExecutionPolicy::eager()
                } else {
                    submission_execution_policy_for_wave(
                        device_timing_mode,
                        self.device_reusable_execution_decode_only,
                        kind,
                    )
                };
            let mut reusable_catalog_miss = None;
            let catalog_snapshot = self.reusable_execution_catalog.read().clone();
            let catalog = catalog_snapshot.as_deref();
            let mut diagnostic_program_id = None;
            let reusable_program = if !replay_wave
                || !reusable_program_identity_required(
                    self.reusable_execution_startup_plan.is_some(),
                    catalog.is_some(),
                    device_timing_mode.direct_reusable_execution_allowed(),
                    reusable_direct_attempted,
                ) {
                None
            } else {
                let program_id = match OperationDispatch::reusable_execution_program_id_for_wave(
                    self.providers.providers(),
                    &self.resolved_plan,
                    &wave,
                    &self.lane,
                ) {
                    Ok(program_id) => program_id,
                    Err(error) => {
                        return DispatchOutcome::QuiescentFailure(FerrumError::backend(
                            error.to_string(),
                        ));
                    }
                };
                match program_id {
                    Some(program_id) => {
                        if cold_wave.is_some() {
                            diagnostic_program_id = Some(program_id.clone());
                        }
                        if catalog.is_none()
                            || participants.iter().all(|participant| {
                                participant.sequence.request_origin
                                    == ExecutorRequestOrigin::Startup
                            })
                        {
                            self.record_startup_reusable_program(participants, kind, &program_id);
                        }
                        match catalog {
                            Some(catalog)
                                if catalog.lane_epoch != self.lane.reusable_execution_epoch() =>
                            {
                                reusable_catalog_miss =
                                    Some(VNextReusableExecutionCatalogMissKey::from_program_id(
                                        &program_id,
                                        VNextReusableExecutionCatalogMissReason::EpochMismatch,
                                    ));
                                None
                            }
                            Some(catalog) if catalog.programs.is_empty() => {
                                reusable_catalog_miss =
                                    Some(VNextReusableExecutionCatalogMissKey::from_program_id(
                                        &program_id,
                                        VNextReusableExecutionCatalogMissReason::CatalogEmpty,
                                    ));
                                None
                            }
                            Some(catalog) => match catalog.programs.get(&program_id) {
                                Some(program) if program.has_resident_segments() => Some(program),
                                Some(_) => {
                                    reusable_catalog_miss = Some(
                                        VNextReusableExecutionCatalogMissKey::from_program_id(
                                            &program_id,
                                            VNextReusableExecutionCatalogMissReason::ProgramNonResident,
                                        ),
                                    );
                                    None
                                }
                                None => {
                                    reusable_catalog_miss = Some(
                                        VNextReusableExecutionCatalogMissKey::from_program_id(
                                            &program_id,
                                            VNextReusableExecutionCatalogMissReason::ProgramAbsent,
                                        ),
                                    );
                                    None
                                }
                            },
                            None => None,
                        }
                    }
                    None if catalog.is_some() => {
                        let token_work = match wave.claimed_backing().work_shape().token_view() {
                            Ok(work) => work,
                            Err(error) => {
                                return DispatchOutcome::QuiescentFailure(FerrumError::backend(
                                    error.to_string(),
                                ));
                            }
                        };
                        reusable_catalog_miss = Some(
                            VNextReusableExecutionCatalogMissKey::without_program_identity(
                                token_work,
                                VNextReusableExecutionCatalogMissReason::ProgramIdentityUnavailable,
                            ),
                        );
                        None
                    }
                    None => None,
                }
            };
            *resident_install = None;
            if let (Some(reservation), Some(program)) =
                (resident_bootstrap.as_ref(), reusable_program)
            {
                match OperationDispatch::try_compile_resident_decode(
                    Arc::clone(reservation),
                    &self.resolved_plan,
                    &wave,
                    &self.submission_wave_identity,
                    program,
                    &self.lane,
                ) {
                    Ok(compiled) => *resident_install = compiled,
                    Err(error) => {
                        return DispatchOutcome::QuiescentFailure(FerrumError::backend(
                            error.to_string(),
                        ))
                    }
                }
            }
            reusable_direct_attempted |= reusable_program.is_some();
            if reusable_program.is_none() && self.on_demand_reusable_execution_enabled() {
                self.reusable_execution_catalog_refresh_needed
                    .store(true, Ordering::Release);
            }
            let reusable_program_stats = reusable_program.map(|program| {
                (
                    program.segments().len() as u64,
                    program
                        .segments()
                        .iter()
                        .map(|segment| {
                            u64::from(segment.end_node_index() - segment.start_node_index())
                        })
                        .sum::<u64>(),
                    program.per_wave_binding_node_indices().len() as u64,
                )
            });
            let observation = timing_enabled.then(|| {
                reusable_cold_path::AttemptObservation::new(
                    &timing_sink,
                    diagnostic_program_id,
                    self.lane.reusable_execution_epoch(),
                    catalog.map(|catalog| catalog.lane_epoch),
                    reusable_catalog_miss.map(|miss| miss.reason),
                )
            });
            let mut provider_elapsed = None;
            let submission = {
                let timing = self
                    .metrics
                    .wave_timing
                    .provider_encode_submit
                    .start_if(timing_enabled);
                let phase_timer = phase_timing.provider_encode_submit.start_if(timing_enabled);
                let submission = if let Some(reusable_program) = reusable_program {
                    if let Some(timing_sink) = observation.as_ref() {
                        OperationDispatch::encode_and_submit_reusable_wave_with_inputs_and_preparation(
                            self.providers.providers(),
                            &self.resolved_plan,
                            &identity,
                            active_bindings(),
                            device_timing_mode,
                            facts_capture,
                            &uploads,
                            reusable_program,
                            execution_policy,
                            self.invocation_preparation_strategy,
                            timing_sink,
                            &self.metrics.invocation_preparation,
                            wave,
                            &self.lane,
                            &self.reaper,
                        )
                        .map(ProfiledSubmissionHandle::into_parts)
                    } else {
                        OperationDispatch::encode_and_submit_reusable_wave_with_inputs_and_preparation(
                            self.providers.providers(),
                            &self.resolved_plan,
                            &identity,
                            active_bindings(),
                            device_timing_mode,
                            facts_capture,
                            &uploads,
                            reusable_program,
                            execution_policy,
                            self.invocation_preparation_strategy,
                            &invocation_preparation::DisabledTiming,
                            &self.metrics.invocation_preparation,
                            wave,
                            &self.lane,
                            &self.reaper,
                        )
                        .map(ProfiledSubmissionHandle::into_parts)
                    }
                } else if let Some(timing_sink) = observation.as_ref() {
                    OperationDispatch::encode_and_submit_wave_with_inputs_and_preparation(
                        self.providers.providers(),
                        &self.resolved_plan,
                        &identity,
                        active_bindings(),
                        device_timing_mode,
                        facts_capture,
                        &uploads,
                        execution_policy,
                        self.invocation_preparation_strategy,
                        timing_sink,
                        &self.metrics.invocation_preparation,
                        wave,
                        &self.lane,
                        &self.reaper,
                    )
                    .map(ProfiledSubmissionHandle::into_parts)
                } else {
                    OperationDispatch::encode_and_submit_wave_with_inputs_and_preparation(
                        self.providers.providers(),
                        &self.resolved_plan,
                        &identity,
                        active_bindings(),
                        device_timing_mode,
                        facts_capture,
                        &uploads,
                        execution_policy,
                        self.invocation_preparation_strategy,
                        &invocation_preparation::DisabledTiming,
                        &self.metrics.invocation_preparation,
                        wave,
                        &self.lane,
                        &self.reaper,
                    )
                    .map(ProfiledSubmissionHandle::into_parts)
                };
                drop(phase_timer);
                if cold_wave.is_some() {
                    provider_elapsed = timing.and_then(|timer| timer.finish());
                }
                submission
            };
            if let (Some(cold_wave), Some(observation)) = (cold_wave.as_mut(), observation) {
                let outcome = match &submission {
                    Ok(_) => reusable_cold_path::Outcome::Submitted,
                    Err(SubmissionWaveDispatchError::DefinitelyNotSubmitted { .. }) => {
                        reusable_cold_path::Outcome::DefinitelyNotSubmitted
                    }
                    Err(SubmissionWaveDispatchError::Contract(_)) => {
                        reusable_cold_path::Outcome::ContractError
                    }
                    Err(SubmissionWaveDispatchError::Provider(_)) => {
                        reusable_cold_path::Outcome::ProviderError
                    }
                    Err(SubmissionWaveDispatchError::Initialization(_)) => {
                        reusable_cold_path::Outcome::InitializationError
                    }
                    Err(SubmissionWaveDispatchError::InputUpload(_)) => {
                        reusable_cold_path::Outcome::InputUploadError
                    }
                    Err(SubmissionWaveDispatchError::SubmissionIndeterminate { .. }) => {
                        reusable_cold_path::Outcome::SubmissionIndeterminate
                    }
                    Err(SubmissionWaveDispatchError::PostSubmitContract { .. }) => {
                        reusable_cold_path::Outcome::PostSubmitContract
                    }
                };
                cold_wave.record_attempt(
                    observation,
                    identity.preparation_snapshot(),
                    outcome,
                    provider_elapsed,
                );
            }
            match submission {
                Ok((completion, observation)) => {
                    let identity_materialization = identity.materialization_snapshot();
                    self.metrics.submitted_waves.fetch_add(1, Ordering::Relaxed);
                    self.metrics.identity_waves.fetch_add(1, Ordering::Relaxed);
                    self.metrics.identity_logical_nodes.fetch_add(
                        u64::from(identity_materialization.logical_nodes()),
                        Ordering::Relaxed,
                    );
                    self.metrics
                        .identity_nodes_materialized_before_submit
                        .fetch_add(
                            u64::from(identity_materialization.materialized_nodes()),
                            Ordering::Relaxed,
                        );
                    self.metrics
                        .identity_full_participant_materializations_before_submit
                        .fetch_add(
                            u64::from(identity_materialization.full_participant_projection()),
                            Ordering::Relaxed,
                        );
                    if let Some((segments, logical_nodes, binding_nodes)) = reusable_program_stats {
                        self.metrics
                            .direct_reusable_waves
                            .fetch_add(1, Ordering::Relaxed);
                        self.metrics
                            .direct_reusable_segments
                            .fetch_add(segments, Ordering::Relaxed);
                        self.metrics
                            .direct_reusable_logical_nodes
                            .fetch_add(logical_nodes, Ordering::Relaxed);
                        self.metrics
                            .direct_reusable_binding_nodes
                            .fetch_add(binding_nodes, Ordering::Relaxed);
                    } else if let Some(miss) = reusable_catalog_miss {
                        self.metrics.record_reusable_catalog_miss(miss);
                    }
                    return DispatchOutcome::Submitted {
                        completion,
                        observation,
                    };
                }
                Err(SubmissionWaveDispatchError::DefinitelyNotSubmitted { failures, retry })
                    if retries < MAX_DEFINITELY_NOT_SUBMITTED_RETRIES =>
                {
                    retries += 1;
                    if reusable_program_stats.is_some() {
                        self.metrics
                            .direct_reusable_fallbacks
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    self.metrics
                        .definitely_not_submitted_retries
                        .fetch_add(1, Ordering::Relaxed);
                    match retry.retry() {
                        Ok(retry_wave) => wave = retry_wave,
                        Err(error) => {
                            return DispatchOutcome::QuiescentFailure(FerrumError::backend(
                                format!(
                                    "vNext wave retry authority failed after {failures:?}: {error}"
                                ),
                            ))
                        }
                    }
                }
                Err(error @ SubmissionWaveDispatchError::DefinitelyNotSubmitted { .. })
                | Err(error @ SubmissionWaveDispatchError::Contract(_))
                | Err(error @ SubmissionWaveDispatchError::Provider(_))
                | Err(error @ SubmissionWaveDispatchError::Initialization(_))
                | Err(error @ SubmissionWaveDispatchError::InputUpload(_)) => {
                    return DispatchOutcome::QuiescentFailure(FerrumError::backend(
                        error.to_string(),
                    ))
                }
                Err(SubmissionWaveDispatchError::SubmissionIndeterminate { recovery }) => {
                    return DispatchOutcome::SubmissionIndeterminate {
                        message: "vNext wave submission is indeterminate".to_owned(),
                        recovery,
                    }
                }
                Err(SubmissionWaveDispatchError::PostSubmitContract {
                    error,
                    completion,
                    observation,
                }) => {
                    return DispatchOutcome::PostSubmitContract {
                        message: error.to_string(),
                        completion,
                        observation,
                    }
                }
            }
        }
    }
}
