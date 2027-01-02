//! Execute a token batch through preparation, submission, readback and retirement.

use super::*;

impl<R: DeviceRuntime> ProgramExecutor<R> {
    fn claim_prefill_resource_diagnostic_fault(
        &self,
        participants: &[VNextExecutionParticipant<'_, R>],
        kind: VNextExecutionWaveKind,
    ) -> bool {
        matches!(
            self.diagnostic_fault,
            Some(VNextDiagnosticFault::PrefillResourceAfterSubmitOnce)
        ) && kind == VNextExecutionWaveKind::Prefill
            && matches!(participants, [participant] if participant.sequence.request_origin == ExecutorRequestOrigin::Product)
            && self
                .diagnostic_fault_armed
                .compare_exchange(true, false, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
    }

    fn checkpoint_token_evidence_enabled(&self) -> bool {
        self.prefix_restore_enabled()
            || self
                .resolved_plan
                .execution_plan()
                .requires_selected_prefix_commit()
    }

    pub(super) fn retain_checkpoint_token_evidence(
        &self,
        span: TokenSpanWork,
        tokens: &[u32],
    ) -> Result<TokenSpanWork> {
        prefix_cache::retain_token_evidence(self.resolved_plan.execution_plan(), span, tokens)
    }

    pub(super) async fn execute_batch_step(
        &self,
        batch: &ExecutionBatchParticipants<R>,
        sequences: &[Arc<VNextSequence<R>>],
        token_batches: &[Vec<u32>],
        spans: &[TokenSpanWork],
        kind: VNextExecutionWaveKind,
        output_roles: &[VNextParticipantOutputRole],
        managed_wave: &mut Option<ManagedWaveIo>,
    ) -> std::result::Result<
        VNextExecutionCapacityDecision<RetiredWave<Vec<ExecutorSamplingOutput>, R>>,
        WaveFailure,
    > {
        if sequences.is_empty()
            || sequences.len() != token_batches.len()
            || sequences.len() != spans.len()
            || output_roles.len() != sequences.len()
            || output_roles
                .iter()
                .zip(spans)
                .zip(token_batches)
                .any(|((role, span), tokens)| !role.matches_frontier(kind, span, tokens.len()))
            || sequences.len() != batch.sessions().len()
            || batch
                .sessions()
                .iter()
                .zip(sequences)
                .any(|(session, sequence)| !Arc::ptr_eq(session, &sequence.session))
        {
            return Err(WaveFailure::not_submitted(FerrumError::internal(
                "vNext decode batch differs from its canonical participant set",
            )));
        }
        let retained_spans = if self.checkpoint_token_evidence_enabled() {
            Some(
                spans
                    .iter()
                    .zip(token_batches)
                    .map(|(span, tokens)| {
                        self.retain_checkpoint_token_evidence(span.clone(), tokens)
                    })
                    .collect::<Result<Vec<_>>>()
                    .map_err(WaveFailure::not_submitted)?,
            )
        } else {
            None
        };
        // Unsupported/default plans keep the original slice and do not copy
        // full token inputs or repeat their hash calculation.
        let spans = retained_spans.as_deref().unwrap_or(spans);
        let participants = sequences
            .iter()
            .zip(token_batches)
            .zip(spans)
            .enumerate()
            .map(
                |(participant_index, ((sequence, tokens), span))| VNextExecutionParticipant {
                    sequence,
                    tokens,
                    span,
                    output_role: &output_roles[participant_index],
                },
            )
            .collect::<Vec<_>>();
        let prepared = {
            let _timing = self.metrics.wave_timing.resource_prepare_attempt.start();
            let _phase_timing = self
                .metrics
                .wave_timing_for(kind)
                .resource_prepare_attempt
                .start();
            if let Some(prepared) = self
                .try_prepare_resident_decode(
                    batch,
                    spans,
                    kind,
                    !self.wave_has_optional_conditioning(&participants)
                        && output_roles.iter().all(|role| {
                            matches!(
                                role.logits_policy(),
                                Some(LogitsReturnPolicy::GreedyArgmax { .. })
                            )
                        }),
                )
                .map_err(WaveFailure::not_submitted)?
            {
                prepared
            } else {
                let step = match self
                    .begin_step_for_spans_with_capacity(batch, sequences, spans, kind)
                    .map_err(WaveFailure::not_submitted)?
                {
                    VNextExecutionCapacityDecision::Ready(step) => step,
                    VNextExecutionCapacityDecision::Deferred(deferred) => {
                        return Ok(VNextExecutionCapacityDecision::Deferred(deferred))
                    }
                    VNextExecutionCapacityDecision::RequestStateDeferred(deferred) => {
                        return Ok(VNextExecutionCapacityDecision::RequestStateDeferred(
                            deferred,
                        ))
                    }
                };
                let wave_decision = match self
                    .prepare_wave_for_spans_with_capacity(&step, sequences, spans, kind)
                {
                    Ok(decision) => decision,
                    Err(error) => {
                        let mut guard = PreparedWaveGuard::new(self, step.into(), &participants);
                        if let Err(cleanup_error) = guard.rollback_unsubmitted() {
                            return Err(guard
                                .fail(FerrumError::backend(format!("{error}; {cleanup_error}"))));
                        }
                        return Err(WaveFailure::not_submitted(error));
                    }
                };
                let wave = match wave_decision {
                    VNextExecutionCapacityDecision::Ready(wave) => wave,
                    VNextExecutionCapacityDecision::Deferred(deferred) => {
                        let mut guard = PreparedWaveGuard::new(self, step.into(), &participants);
                        guard
                            .rollback_unsubmitted()
                            .map_err(|error| guard.fail(error))?;
                        return Ok(VNextExecutionCapacityDecision::Deferred(deferred));
                    }
                    VNextExecutionCapacityDecision::RequestStateDeferred(deferred) => {
                        let mut guard = PreparedWaveGuard::new(self, step.into(), &participants);
                        guard
                            .rollback_unsubmitted()
                            .map_err(|error| guard.fail(error))?;
                        return Ok(VNextExecutionCapacityDecision::RequestStateDeferred(
                            deferred,
                        ));
                    }
                };
                PreparedVNextPrefill::ordinary(step, wave)
            }
        };
        self.execute_prepared_participants(&participants, prepared, kind, managed_wave)
            .await
            .map(VNextExecutionCapacityDecision::Ready)
    }

    async fn execute_prepared_participants(
        &self,
        participants: &[VNextExecutionParticipant<'_, R>],
        prepared: PreparedVNextPrefill<R>,
        kind: VNextExecutionWaveKind,
        managed_wave: &mut Option<ManagedWaveIo>,
    ) -> std::result::Result<RetiredWave<Vec<ExecutorSamplingOutput>, R>, WaveFailure> {
        let _execution_timing = self.metrics.wave_timing.submitted_wave_total.start();
        let phase_timing = self.metrics.wave_timing_for(kind);
        let _phase_execution_timing = phase_timing.submitted_wave_total.start();
        let PreparedVNextPrefill {
            retirement,
            dispatch,
        } = prepared;
        let mut guard = PreparedWaveGuard::new(self, retirement, participants);
        // Prepared wave owners must drop before the guard publishes recovery,
        // including a panic in an external observer's capture query.
        let mut wave = dispatch;
        // Snapshot once for this attempt, before dispatch. Late attachment does
        // not retarget a submitted observation or recreate missing work facts.
        let observation_sink = self.event_sink.read().clone();
        let facts_capture = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            observation_sink
                .as_ref()
                .map_or(ExecutionFactsCapture::Off, |sink| {
                    sink.execution_facts_capture()
                })
        }))
        .map_err(|_| {
            guard.fail(FerrumError::backend(
                "execution observer capture contract panicked",
            ))
        })?;
        let legacy_attribution = self.host_dispatch_timing_enabled();
        let mut resident_install = None;
        let capture_claim = match (kind, self.checkpoint_capture.as_ref()) {
            (VNextExecutionWaveKind::Prefill, Some(capture)) => {
                let first = participants.first();
                let is_final_prefill = first.is_some_and(|participant| {
                    participant.span.immediate_token_range().end
                        == participant.span.full_input_tokens()
                });
                capture
                    .claim_prefill_wave(
                        participants.len(),
                        first.map(|participant| participant.sequence.request_id()),
                        first.map(|participant| participant.tokens),
                        is_final_prefill,
                    )
                    .map_err(|error| guard.fail(error))?
            }
            (VNextExecutionWaveKind::Decode, Some(capture)) => capture
                .claim_decode_wave(
                    participants.len(),
                    participants
                        .first()
                        .map(|participant| participant.sequence.request_id()),
                    participants.first().map(|participant| participant.tokens),
                )
                .map_err(|error| guard.fail(error))?,
            (VNextExecutionWaveKind::Mixed, Some(_)) => {
                return Err(guard.fail(FerrumError::internal(
                    "mixed execution must fall back before diagnostic checkpoint capture",
                )));
            }
            (_, None) => None,
        };
        let teacher_forced_decision = match (capture_claim, self.checkpoint_capture.as_ref()) {
            (Some(claim), Some(capture)) => capture
                .teacher_forced_decision(claim)
                .map_err(|error| guard.fail(error))?,
            _ => None,
        };
        let roles = participants
            .iter()
            .map(|participant| participant.output_role);
        // Managed output buffers are reserved before a capacity retry can narrow
        // a final prompt chunk. Honor the already-bound full output in that case.
        let preserve_logits = self.checkpoint_capture.is_some()
            || self.retained_output_capture.is_some()
            || managed_wave
                .as_ref()
                .is_some_and(|wave| wave.output_mode == VNextProductOutputMode::FullLogits);
        let intermediate_readback =
            ProductReadbackModes::intermediate_prefill(kind, roles.clone(), preserve_logits);
        let completion_only = intermediate_readback.is_some();
        let output_modes = intermediate_readback.unwrap_or_else(|| {
            ProductReadbackModes::resolve(
                self.sampling_readback_mode,
                kind,
                self.io.output_layout.element_type(),
                self.io.output_elements,
                self.checkpoint_capture.is_some(),
                teacher_forced_decision.is_some(),
                roles,
            )
        });
        let readbacks = self
            .prepare_terminal_readbacks(participants, capture_claim, &output_modes)
            .map_err(|error| guard.fail(error))?;
        let managed_readbacks = self
            .managed_readbacks(&readbacks, managed_wave)
            .map_err(|error| guard.fail(error))?;
        // This optional observation never changes the product mode, terminal
        // packet, execution plan, or resident/replay eligibility.
        let mut row_capture = self.retained_output_capture.as_ref().and_then(|capture| {
            capture.try_claim(participants, &output_modes, &readbacks, &self.io)
        });
        let extra_request = if output_modes.uniform() == Some(VNextProductOutputMode::GreedyToken) {
            row_capture
                .as_mut()
                .and_then(|capture| capture.extra_request(self.resolved_plan.execution_plan()))
        } else {
            None
        };
        let extra_output = extra_request.as_ref().map(|_| Arc::new(Mutex::new(None)));
        let worker_extra_output = extra_output.clone();
        if let Some(request) = output_modes
            .uniform()
            .filter(|_| self.managed_io.is_none())
            .and_then(|mode| {
                readbacks.terminal_packet_request(
                    self.completion_readback_policy,
                    mode,
                    capture_claim.is_some(),
                )
            })
        {
            wave.set_terminal_readbacks(request.clone())
                .map_err(|error| guard.fail(FerrumError::backend(error.to_string())))?;
        }
        let mut cold_wave = self
            .metrics
            .reusable_cold_path
            .begin(self.host_dispatch_timing_enabled(), kind);
        let (mut token_mask_residency, dispatch) = loop {
            let timing = self.metrics.wave_timing.host_encode_submit.start();
            let phase_timer = phase_timing.host_encode_submit.start();
            // Product-fixed inputs live in the lane-stable Step arena. One Step
            // slot lease is exclusive through terminal completion, while a
            // released slot retains its physical backing for later waves. Bind
            // residency to that exact slot and participant range; Invocation
            // program-binding slots refer to different backing and are not used.
            let token_mask_slot_identity = self
                .io
                .token_mask_residency_eligible
                .then(|| wave.lane_stable_slot_identity())
                .flatten();
            let token_mask_residency = VNextProductTokenMaskResidencyTransaction::prepare(
                &self.product_token_mask_residency,
                token_mask_slot_identity,
                participants
                    .iter()
                    .zip(output_modes.iter())
                    .map(|(participant, output_mode)| {
                        VNextProductTokenMaskContent::from_policy(
                            participant.output_role.logits_policy(),
                            output_mode,
                            self.io.output_elements,
                        )
                    }),
            );
            if let Some(capture) = &mut row_capture {
                capture.observe_prepared_dispatch(&wave);
            }
            let dispatch = self.dispatch_prepared_wave(
                participants,
                wave,
                kind,
                &output_modes,
                token_mask_residency.plans(),
                managed_wave.as_ref(),
                cold_wave.as_mut(),
                &mut resident_install,
                facts_capture,
            );
            let dispatch = match dispatch {
                PreparedDispatchResult::Outcome(dispatch) => dispatch,
                PreparedDispatchResult::Unavailable => {
                    let mut token_mask_residency = token_mask_residency;
                    token_mask_residency.invalidate_before_slot_release();
                    self.release_resident_decode();
                    guard
                        .rollback_unsubmitted()
                        .map_err(|error| guard.fail(error))?;
                    let sequences = participants
                        .iter()
                        .map(|p| Arc::clone(p.sequence))
                        .collect::<Vec<_>>();
                    let spans = participants
                        .iter()
                        .map(|p| p.span.clone())
                        .collect::<Vec<_>>();
                    let batch = ExecutionBatchParticipants::new(
                        sequences.iter().map(|s| Arc::clone(&s.session)).collect(),
                    )
                    .map_err(|e| guard.fail(FerrumError::backend(e.to_string())))?;
                    let ordinary = self
                        .begin_step_for_spans(&batch, &sequences, &spans)
                        .map_err(|error| guard.fail(error))?;
                    guard.replace_retirement(PreparedRetirement::Ordinary(Arc::clone(&ordinary)));
                    let mut ordinary_wave =
                        match self.prepare_wave_for_spans(&ordinary, &sequences, &spans) {
                            Ok(wave) => wave,
                            Err(error) => return Err(guard.fail(error)),
                        };
                    if let Some(request) = output_modes
                        .uniform()
                        .filter(|_| self.managed_io.is_none())
                        .and_then(|mode| {
                            readbacks.terminal_packet_request(
                                self.completion_readback_policy,
                                mode,
                                capture_claim.is_some(),
                            )
                        })
                    {
                        ordinary_wave
                            .set_terminal_readbacks(request.clone())
                            .map_err(|e| guard.fail(FerrumError::backend(e.to_string())))?;
                    }
                    drop(ordinary);
                    wave = PreparedDispatch::Ordinary {
                        wave: ordinary_wave,
                        reservation: None,
                    };
                    continue;
                }
            };
            drop(phase_timer);
            if let Some(cold_wave) = cold_wave.take() {
                cold_wave.finish(
                    timing.finish(),
                    reusable_cold_path::Outcome::from_dispatch(&dispatch),
                );
            }
            break (token_mask_residency, dispatch);
        };
        let mut execution_event_error = None;
        let mut event_error_is_terminal_observation = false;
        let completion = match dispatch {
            DispatchOutcome::Submitted {
                completion,
                observation,
            } => {
                if let Some(capture) = &mut row_capture {
                    capture.observe_submission(completion.receipt(), &observation);
                }
                guard.observe_submission(&completion);
                guard.set_submission_observation(
                    observation_sink.clone(),
                    facts_capture,
                    observation,
                    legacy_attribution,
                );
                completion
            }
            DispatchOutcome::QuiescentFailure(error) => {
                token_mask_residency.invalidate_before_slot_release();
                return Err(guard.fail(error));
            }
            DispatchOutcome::SubmissionIndeterminate { message, recovery } => {
                guard.observe_indeterminate(&recovery);
                let route = guard.worker_route();
                let reaper = Arc::clone(&self.reaper);
                let recovered = self
                    .completion_worker
                    .execute(VNextCompletionTaskKind::IndeterminateRecovery, move || {
                        let recovered = recovery.recover_by_draining_lane();
                        drop(reaper);
                        route.wrap(recovered)
                    })
                    .await
                    .map_err(|error| {
                        guard.fail(FerrumError::backend(format!("{message}: {error}")))
                    })?
                    .into_inner(&mut guard);
                let message = match &recovered {
                    Ok(CompletionRecoveryOutcome::Drained(_)) => message,
                    Ok(CompletionRecoveryOutcome::Quarantined(_)) => {
                        format!("{message}; recovery retained quarantined work")
                    }
                    Err(error) => format!("{message}; recovery failed: {error}"),
                };
                guard.accept_recovery(recovered);
                token_mask_residency.invalidate_before_slot_release();
                self.metrics.record_failure(message.clone());
                return Err(guard.fail(FerrumError::backend(message)));
            }
            DispatchOutcome::PostSubmitContract {
                message,
                completion,
                observation,
            } => {
                if let Some(capture) = &mut row_capture {
                    capture.observe_submission(completion.receipt(), &observation);
                }
                guard.observe_submission(&completion);
                guard.set_submission_observation(
                    observation_sink.clone(),
                    facts_capture,
                    observation,
                    legacy_attribution,
                );
                let route = guard.worker_route();
                let reaper = Arc::clone(&self.reaper);
                let observed = self
                    .completion_worker
                    .execute(VNextCompletionTaskKind::PostSubmitDrain, move || {
                        let observed = completion.wait();
                        drop(reaper);
                        route.wrap(observed)
                    })
                    .await
                    .map_err(|error| {
                        guard.fail(FerrumError::backend(format!("{message}: {error}")))
                    })?
                    .into_inner(&mut guard);
                let message = match &observed {
                    Ok(CompletionObservation::Terminal(_)) => message,
                    Ok(other) => {
                        format!("{message}; post-submit drain remained nonterminal: {other:?}")
                    }
                    Err(error) => format!("{message}; drain failed: {error}"),
                };
                guard.accept_observation(observed);
                token_mask_residency.invalidate_before_slot_release();
                self.metrics.record_failure(message.clone());
                return Err(guard.fail(FerrumError::backend(message)));
            }
        };
        for participant in participants {
            if let Some(events) = &participant.sequence.events {
                if let Err(error) = events.lock().submitted(completion.receipt()) {
                    execution_event_error.get_or_insert_with(|| error.to_string());
                }
            }
        }
        if let Some(readbacks) = managed_readbacks {
            return self
                .finish_managed_participants(
                    guard,
                    completion,
                    participants,
                    kind,
                    output_modes,
                    token_mask_residency,
                    readbacks,
                    execution_event_error,
                    resident_install,
                )
                .await;
        }
        let diagnostic_failure_requested =
            self.claim_prefill_resource_diagnostic_fault(participants, kind);
        let mut diagnostic_failure_observed = false;
        if diagnostic_failure_requested {
            let observation = self
                .plan_runtime_resource_snapshot()
                .and_then(|snapshot| {
                    snapshot.ok_or_else(|| {
                        FerrumError::internal(
                            "vNext diagnostic resource failure lacks a plan runtime snapshot",
                        )
                    })
                })
                .and_then(|snapshot| {
                    participants[0]
                        .sequence
                        .events
                        .as_ref()
                        .ok_or_else(|| {
                            FerrumError::internal(
                                "vNext diagnostic resource failure lacks an execution journal",
                            )
                        })?
                        .lock()
                        .observe_resource_failure(
                            snapshot,
                            "diagnostic_resource_after_submit",
                            "typed diagnostic resource failure after prefill submission",
                        )
                        .map_err(|error| FerrumError::backend(error.to_string()))
                });
            match observation {
                Ok(_) => diagnostic_failure_observed = true,
                Err(error) => {
                    execution_event_error.get_or_insert_with(|| error.to_string());
                }
            }
        }

        // Take the optional hint before the completion handle moves to the
        // worker. The ticket owns no Step or Sequence resources.
        let segment_publication = completion.take_segment_binding_publication();
        let route = guard.worker_route();
        let reaper = Arc::clone(&self.reaper);
        let observation = {
            let _timing = self.metrics.wave_timing.completion_round_trip.start();
            let _phase_timing = phase_timing.completion_round_trip.start();
            self.completion_worker
                .execute(VNextCompletionTaskKind::WaveReadback, move || {
                    let observation = match (readbacks, extra_request) {
                        (VNextTerminalReadbacks::Batch(request), Some(extra)) => completion
                            .wait_with_readbacks_and_extra(request, extra)
                            .map(|observation| {
                                retained_output_capture::split_extra_observation(
                                    observation,
                                    worker_extra_output
                                        .as_ref()
                                        .expect("extra readback has a host receipt slot"),
                                )
                            }),
                        (VNextTerminalReadbacks::Batch(request), None) => {
                            completion.wait_with_readbacks(request)
                        }
                        (VNextTerminalReadbacks::Collection(request), _) => {
                            completion.wait_with_readback_collection(request)
                        }
                        (VNextTerminalReadbacks::Selection(request), _) => {
                            completion.wait_with_readback_selection(request)
                        }
                    };
                    drop(reaper);
                    route.wrap(observation)
                })
                .await
                .map_err(|error| {
                    guard.fail(FerrumError::backend(format!(
                        "vNext completion task failed: {error}"
                    )))
                })?
                .into_inner(&mut guard)
        };
        let _postprocess_timing = self.metrics.wave_timing.host_postprocess.start();
        let _phase_postprocess_timing = phase_timing.host_postprocess.start();
        let observation_error = match &observation {
            Ok(CompletionReadbackBatchObservation::Terminal(_)) => None,
            Ok(other) => Some(nonterminal_completion_message(other)),
            Err(error) => Some(error.to_string()),
        };
        guard.accept_readback_observation(observation);
        if let Some(error) = guard.observation_error() {
            if execution_event_error.is_none() {
                execution_event_error = Some(error.to_string());
                event_error_is_terminal_observation = true;
            }
        }
        if let Some(message) = observation_error {
            self.metrics.record_failure(message.clone());
            token_mask_residency.invalidate_before_slot_release();
            return Err(guard.fail(FerrumError::backend(message)));
        }
        self.refresh_on_demand_reusable_execution_catalog()
            .map_err(|error| guard.fail(error))?;
        let receipt = guard.readbacks();
        let extra_receipt = extra_output
            .as_ref()
            .and_then(|output| output.lock().take());
        if let Some(extra) = &extra_receipt {
            if !matches!(
                extra.disposition(),
                CompletionReadbackDisposition::Succeeded(_)
            ) {
                let message = format!("retained output readback failed: {:?}", extra.disposition());
                if let Some(capture) = &mut row_capture {
                    capture.fail("readback_failed", &message);
                }
                // An extra GPU read may have failed the original lane. Retain
                // its original terminal evidence and use the existing failure
                // boundary; primary bytes alone never authorize continuation.
                token_mask_residency.invalidate_before_slot_release();
                return Err(guard.fail(FerrumError::backend(message)));
            }
        }
        self.metrics.device_timing.record(receipt);
        self.metrics.device_timing_for(kind).record(receipt);
        if !diagnostic_failure_requested {
            for participant in participants {
                if let Some(events) = &participant.sequence.events {
                    if let Err(error) = events.lock().completed(receipt.completion()) {
                        execution_event_error.get_or_insert_with(|| error.to_string());
                    }
                }
            }
        }
        if !matches!(
            receipt.completion().disposition(),
            OperationCompletionDisposition::Succeeded
        ) {
            let message = format!(
                "vNext device wave failed: {:?}",
                receipt.completion().disposition()
            );
            token_mask_residency.invalidate_before_slot_release();
            return Err(guard.fail(FerrumError::backend(message)));
        }
        // A terminally successful command batch proves every encoded mask
        // upload reached this still-owned Step slot. Host output processing and
        // event attribution cannot mutate that input backing.
        token_mask_residency.publish();
        token_mask_residency.settle_success();
        if diagnostic_failure_requested {
            if diagnostic_failure_observed {
                if let Err(error) = participants[0]
                    .sequence
                    .events
                    .as_ref()
                    .expect("observed diagnostic failure has an execution journal")
                    .lock()
                    .settle_failed_submission(receipt.completion())
                {
                    execution_event_error.get_or_insert_with(|| error.to_string());
                }
            }
            let retired = guard.retire_normal(())?;
            if let Some(error) = execution_event_error {
                participants[0].sequence.abort();
                let message =
                    format!("vNext diagnostic resource failure attribution failed closed: {error}");
                self.metrics.record_failure(message.clone());
                let failure = retired.retirement.fail(FerrumError::backend(message));
                return Err(
                    guard.attach_observation_failure(failure, event_error_is_terminal_observation)
                );
            }
            if let Err(error) = participants[0].sequence.abort_after_observed_failure() {
                return Err(retired.retirement.fail(error));
            }
            let message = "typed diagnostic resource failure after prefill submission".to_string();
            self.metrics.record_failure(message.clone());
            return Err(retired
                .retirement
                .fail(FerrumError::resource_exhausted(message)));
        }
        // Only this successful, non-diagnostic terminal may qualify a hint.
        // Readback/output/event/retirement failures below still discard it.
        let ready_segment_publication =
            segment_publication.and_then(|ticket| ticket.bind_completion(receipt.completion()));
        let processed = (|| -> Result<(
            Vec<ExecutorSamplingOutput>,
            u64,
            u64,
            Vec<VNextCheckpointArtifactRecord>,
            Vec<VNextCheckpointProductOutputRecord>,
        )> {
            let mut logits = vec![None; participants.len()];
            let mut readback_bytes = 0_u64;
            let mut product_readback_bytes = 0_u64;
            let mut checkpoint_records = Vec::new();
            let mut product_output_records = Vec::new();
            for disposition in receipt.dispositions() {
                let CompletionReadbackDisposition::Succeeded(output) = disposition else {
                    return Err(FerrumError::backend(format!(
                        "vNext terminal readback failed: {disposition:?}"
                    )));
                };
                let request = output.request();
                let output_bytes = request.output_layout().byte_len()
                    .map_err(|error| FerrumError::backend(error.to_string()))?;
                readback_bytes = readback_bytes.saturating_add(output_bytes);
                let participant_index = usize::try_from(request.participant_index())
                    .map_err(|_| FerrumError::internal("vNext readback participant index exceeds usize"))?;
                let output_mode = output_modes.at(participant_index).ok_or_else(|| {
                    FerrumError::internal("vNext readback participant index exceeds submitted participants")
                })?;
                let is_product_output = match output_mode {
                    VNextProductOutputMode::FullLogits => {
                        request.node_id() == &self.io.output_node_id
                            && request.resource_id() == &self.io.output_resource_id
                            && request.logical_offset_bytes() == self.io.output_offset_bytes
                            && request.output_layout() == self.io.output_layout
                    }
                    VNextProductOutputMode::GreedyToken => {
                        request.node_id() == &self.io.greedy_token_output_node_id
                            && request.resource_id() == &self.io.greedy_token_output_resource_id
                            && request.logical_offset_bytes()
                                == self.io.greedy_token_output_offset_bytes
                            && request.output_layout() == self.io.greedy_token_output_layout
                    }
                };
                let checkpoint = capture_claim
                    .and_then(|_| self.checkpoint_capture.as_ref())
                    .and_then(|capture| capture.checkpoint_for_output(output));
                if !is_product_output && checkpoint.is_none() {
                    return Err(FerrumError::internal(format!(
                        "vNext terminal readback returned unowned node/resource {}/{}",
                        request.node_id(),
                        request.resource_id()
                    )));
                }
                if is_product_output {
                    product_readback_bytes = product_readback_bytes.saturating_add(output_bytes);
                    let participant_index =
                        usize::try_from(request.participant_index()).map_err(|_| {
                            FerrumError::internal(
                                "vNext product-output participant index exceeds usize",
                            )
                        })?;
                    let slot = logits.get_mut(participant_index).ok_or_else(|| {
                        FerrumError::internal(
                            "vNext product-output participant index exceeds submitted participants",
                        )
                    })?;
                    if slot.is_some() {
                        return Err(FerrumError::internal(
                            "vNext terminal readback returned duplicate participant output",
                        ));
                    }
                    *slot = Some(if (completion_only || output_modes.uniform().is_none())
                        && output_mode == VNextProductOutputMode::GreedyToken
                        && output.bytes() == u32::MAX.to_le_bytes()
                    {
                        // The no-finite-logit sentinel cannot fail a non-sampling
                        // intermediate chunk, or abort a different sampling row.
                        ExecutorSamplingOutput::NoSelectableFiniteLogit
                    } else {
                        self.decode_product_output(output.bytes(), output_mode)?
                    });
                    if let (Some(capture_claim), Some(capture)) =
                        (capture_claim, self.checkpoint_capture.as_ref())
                    {
                        if capture.captures_product_output() {
                            let participant =
                                participants.get(participant_index).ok_or_else(|| {
                                    FerrumError::internal(
                                        "vNext product-output checkpoint participant index exceeds submitted participants",
                                    )
                                })?;
                            product_output_records.push(capture.write_product_output(
                                capture_claim,
                                participant.sequence.request_id(),
                                participant.span,
                                output_mode.checkpoint_mode(),
                                output,
                            )?);
                        }
                    }
                }
                if let (Some(capture_claim), Some(capture), Some(checkpoint)) =
                    (capture_claim, self.checkpoint_capture.as_ref(), checkpoint)
                {
                    let participant_index =
                        usize::try_from(request.participant_index()).map_err(|_| {
                            FerrumError::internal(
                                "vNext checkpoint participant index exceeds usize",
                            )
                        })?;
                    let participant = participants.get(participant_index).ok_or_else(|| {
                        FerrumError::internal(
                            "vNext checkpoint participant index exceeds submitted participants",
                        )
                    })?;
                    checkpoint_records.push(capture.write_output(
                        capture_claim,
                        participant.sequence.request_id(),
                        participant.span,
                        checkpoint,
                        output,
                    )?);
                }
            }
            let logits = logits
                .into_iter()
                .enumerate()
                .map(|(participant_index, logits)| {
                    logits.ok_or_else(|| {
                        FerrumError::internal(format!(
                            "vNext terminal readback omitted participant {participant_index} product output"
                        ))
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            Ok((
                logits,
                readback_bytes,
                product_readback_bytes,
                checkpoint_records,
                product_output_records,
            ))
        })();
        let (
            mut logits,
            readback_bytes,
            product_readback_bytes,
            checkpoint_records,
            product_output_records,
        ) = match processed {
            Ok(processed) => processed,
            Err(error) => {
                return Err(guard.fail(error));
            }
        };
        if let Some(capture) = &mut row_capture {
            capture.finish(receipt, extra_receipt.as_ref(), &logits);
        }
        if let (Some(capture_claim), Some(capture)) =
            (capture_claim, self.checkpoint_capture.as_ref())
        {
            if let Err(error) = capture.finish_wave(
                capture_claim,
                participants.len(),
                receipt.completion().fingerprint(),
                receipt.fingerprint(),
                checkpoint_records,
                product_output_records,
            ) {
                return Err(guard.fail(error));
            }
        }
        if let Some(decision) = teacher_forced_decision {
            if let Err(error) = apply_teacher_forced_decision(&mut logits, decision) {
                return Err(guard.fail(error));
            }
        }
        self.metrics
            .readback_bytes
            .fetch_add(readback_bytes, Ordering::Relaxed);
        self.metrics
            .no_selectable_finite_logit_participants
            .fetch_add(
                logits
                    .iter()
                    .filter(|output| {
                        !completion_only
                            && matches!(output, ExecutorSamplingOutput::NoSelectableFiniteLogit)
                    })
                    .count() as u64,
                Ordering::Relaxed,
            );
        for plan in token_mask_residency.plans() {
            if plan.upload_required {
                self.metrics
                    .token_mask_upload_participants
                    .fetch_add(1, Ordering::Relaxed);
            } else {
                self.metrics
                    .token_mask_cache_hit_participants
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
        let (sparse_repetition_participants, sparse_repetition_token_ids) = participants
            .iter()
            .zip(output_modes.iter())
            .map(|(participant, output_mode)| {
                product_repetition_input(participant.output_role.logits_policy(), output_mode)
            })
            .filter(|input| input.is_active())
            .fold((0_u64, 0_u64), |(participants, token_ids), input| {
                (
                    participants.saturating_add(1),
                    token_ids.saturating_add(input.token_ids.len() as u64),
                )
            });
        if sparse_repetition_participants != 0 {
            self.metrics
                .sparse_repetition_waves
                .fetch_add(1, Ordering::Relaxed);
            self.metrics
                .sparse_repetition_participants
                .fetch_add(sparse_repetition_participants, Ordering::Relaxed);
            self.metrics
                .sparse_repetition_token_ids_uploaded
                .fetch_add(sparse_repetition_token_ids, Ordering::Relaxed);
        }
        let full_participants = output_modes.full_participants() as u64;
        let greedy_participants = participants.len() as u64 - full_participants;
        self.metrics
            .full_logits_readback_participants
            .fetch_add(full_participants, Ordering::Relaxed);
        self.metrics
            .greedy_token_readback_participants
            .fetch_add(greedy_participants, Ordering::Relaxed);
        self.metrics
            .product_readback_bytes
            .fetch_add(product_readback_bytes, Ordering::Relaxed);
        match output_modes.uniform() {
            Some(VNextProductOutputMode::FullLogits) => {
                self.metrics
                    .full_logits_readback_waves
                    .fetch_add(1, Ordering::Relaxed);
            }
            Some(VNextProductOutputMode::GreedyToken) => {
                self.metrics
                    .greedy_token_readback_waves
                    .fetch_add(1, Ordering::Relaxed);
            }
            None => {
                self.metrics
                    .hybrid_readback_waves
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
        if kind != VNextExecutionWaveKind::Prefill
            && participants
                .iter()
                .zip(output_modes.iter())
                .any(|(participant, mode)| {
                    mode == VNextProductOutputMode::FullLogits
                        && matches!(
                            participant.output_role.logits_policy(),
                            Some(LogitsReturnPolicy::GreedyArgmax { .. })
                        )
                })
        {
            self.metrics
                .greedy_policy_fallback_waves
                .fetch_add(1, Ordering::Relaxed);
        }
        let retired = guard.retire_normal(logits)?;
        self.metrics.completed_waves.fetch_add(1, Ordering::Relaxed);
        if let Some(error) = execution_event_error {
            let message = format!("vNext execution event emission failed: {error}");
            self.metrics.record_failure(message.clone());
            let failure = retired.retirement.fail(FerrumError::backend(message));
            return Err(
                guard.attach_observation_failure(failure, event_error_is_terminal_observation)
            );
        }
        if let Some(ready) = ready_segment_publication {
            // Publication checks exact retirement and current entry.
            // A stale or cancelled hint cannot fail a completed wave.
            let _ = ready.publish(retired.retirement.receipt());
        }
        if let Some(program) = resident_install {
            self.install_resident_decode(program);
        }
        Ok(retired)
    }
}
