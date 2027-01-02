//! Record request-scoped execution events from sequence opening through terminal completion.

use super::*;

enum JournaledSubmission {
    Captured {
        receipt: SubmittedOperationReceipt,
        selected: Vec<usize>,
    },
    Suppressed {
        slot_id: CompletionSlotId,
    },
}

const VNEXT_MONOTONIC_CLOCK_SOURCE: &str = "rust_std_instant";

pub(super) const fn journal_clock_anchor_required(timing_mode: DeviceTimingMode) -> bool {
    matches!(timing_mode, DeviceTimingMode::Kernel)
}

fn system_time_unix_nanos(time: SystemTime) -> std::result::Result<i64, ExecutionEventSinkError> {
    let duration = time.duration_since(UNIX_EPOCH).map_err(|error| {
        ExecutionEventSinkError::contract(format!("system clock predates Unix epoch: {error}"))
    })?;
    i64::try_from(duration.as_nanos())
        .map_err(|_| ExecutionEventSinkError::contract("system clock Unix nanos exceed i64"))
}

pub(super) fn bounded_wall_anchor(wall_before: i64, wall_after: i64) -> (i64, u64) {
    let lower = wall_before.min(wall_after);
    let upper = wall_before.max(wall_after);
    let span = upper.saturating_sub(lower);
    (
        lower.saturating_add(span / 2),
        u64::try_from(span).unwrap_or(u64::MAX),
    )
}

fn capture_monotonic_wall_anchor(
) -> std::result::Result<(Instant, i64, u64), ExecutionEventSinkError> {
    let wall_before = system_time_unix_nanos(SystemTime::now())?;
    let started = Instant::now();
    let wall_after = system_time_unix_nanos(SystemTime::now())?;
    let (wall_anchor_unix_nanos, max_error_nanos) = bounded_wall_anchor(wall_before, wall_after);
    Ok((started, wall_anchor_unix_nanos, max_error_nanos))
}

pub(super) struct VNextExecutionJournal {
    emitter: ExecutionEventEmitter<'static>,
    topology: TrustedExecutionTopology,
    active: Arc<TrustedActiveSequenceBinding>,
    capture_policy: ExecutionEventCapturePolicy,
    completed_frames: u64,
    started: Instant,
    last_timestamp_nanos: u64,
    root_span: SpanId,
    pending_submission: Option<JournaledSubmission>,
    first_failure: Option<IdentifiedFailure>,
}

impl VNextExecutionJournal {
    fn error(error: impl fmt::Display) -> ExecutionEventSinkError {
        ExecutionEventSinkError::contract(error.to_string())
    }

    fn open(
        sink: Arc<dyn ExecutionEventSink>,
        plan: &ExecutionPlan,
        active: Arc<TrustedActiveSequenceBinding>,
        request_origin: ExecutorRequestOrigin,
    ) -> std::result::Result<Self, ExecutionEventSinkError> {
        let clock_anchor = journal_clock_anchor_required(sink.device_timing_mode())
            .then(capture_monotonic_wall_anchor)
            .transpose()?;
        let started = clock_anchor
            .as_ref()
            .map_or_else(Instant::now, |(started, _, _)| *started);
        let topology = TrustedExecutionTopology::from_plan(plan).map_err(Self::error)?;
        let root_span =
            SpanId::new(format!("vnext/request/{}", active.fingerprint())).map_err(Self::error)?;
        let capture_policy = sink.capture_policy_for_request(request_origin);
        let mut journal = Self {
            emitter: ExecutionEventEmitter::from_shared_with_capture_policy(
                sink,
                active.run_id().clone(),
                active.request_id().clone(),
                capture_policy,
            ),
            topology,
            active,
            capture_policy,
            completed_frames: 0,
            started,
            last_timestamp_nanos: 0,
            root_span,
            pending_submission: None,
            first_failure: None,
        };
        let accepted_detail = clock_anchor.map_or(
            ExecutionEventDetail::None,
            |(_, wall_anchor_unix_nanos, max_error_nanos)| {
                ExecutionEventDetail::MonotonicClockAnchor {
                    clock_source: VNEXT_MONOTONIC_CLOCK_SOURCE.to_string(),
                    wall_anchor_unix_nanos,
                    max_error_nanos,
                }
            },
        );
        let accepted = journal.event(
            ExecutionPhase::Resolution,
            ExecutionEventKind::RequestAccepted,
            journal.base_parts(1, journal.root_span.clone(), None),
            accepted_detail,
        )?;
        let plan_span = SpanId::new(format!("{}/plan", journal.root_span)).map_err(Self::error)?;
        let planned_parts =
            journal.bind_plan(journal.base_parts(2, plan_span, Some(journal.root_span.clone())));
        let planned = journal.event(
            ExecutionPhase::Planning,
            ExecutionEventKind::PlanBuilt,
            planned_parts,
            ExecutionEventDetail::None,
        )?;
        let events = [accepted, planned];
        let contexts = [
            TrustedExecutionEventContext::pre_plan(
                journal.active.run_id(),
                journal.active.request_id(),
            ),
            TrustedExecutionEventContext::bound(
                journal.active.run_id(),
                journal.active.request_id(),
                &journal.topology,
            ),
        ];
        journal.emitter.emit_batch(events.into(), &contexts)?;
        Ok(journal)
    }

    fn next_timestamp(&mut self) -> MonotonicTimestamp {
        let elapsed = self.started.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        let next = elapsed.max(self.last_timestamp_nanos.saturating_add(1));
        self.last_timestamp_nanos = next;
        MonotonicTimestamp {
            nanos_since_run_start: next,
        }
    }

    fn base_parts(
        &self,
        sequence: u64,
        span_id: SpanId,
        parent_span_id: Option<SpanId>,
    ) -> ExecutionIdentityParts {
        ExecutionIdentityParts {
            version: EXECUTION_IDENTITY_VERSION,
            run_id: self.active.run_id().clone(),
            request_id: self.active.request_id().clone(),
            sequence,
            plan_id: None,
            plan_hash: None,
            frame_id: None,
            node_invocation_id: None,
            node_id: None,
            operation_id: None,
            provider_id: None,
            device_id: None,
            resource_pool_id: None,
            resource_pool_identity_fingerprint: None,
            provisioning_run_id: None,
            provisioning_request_id: None,
            transaction_id: None,
            active_sequence_slot: None,
            admission_generation: None,
            activation_epoch: None,
            runtime_implementation_fingerprint: None,
            active_sequence_fingerprint: None,
            completed_sequence_fingerprint: None,
            aborted_sequence_fingerprint: None,
            resource_id: None,
            resource_generation: None,
            resource_batch_fingerprint: None,
            span_id,
            parent_span_id,
            async_links: Vec::new(),
        }
    }

    pub(super) fn bind_plan(&self, mut parts: ExecutionIdentityParts) -> ExecutionIdentityParts {
        parts.plan_id = Some(self.topology.plan_id().clone());
        parts.plan_hash = Some(self.topology.plan_hash().clone());
        parts.device_id = Some(self.topology.device_id().clone());
        parts.runtime_implementation_fingerprint = Some(
            self.topology
                .device_runtime_implementation_fingerprint()
                .to_owned(),
        );
        parts
    }

    fn bind_active(&self, mut parts: ExecutionIdentityParts) -> ExecutionIdentityParts {
        let provisioning = self.active.static_provisioning_identity();
        parts.resource_pool_id = self.active.static_pool_id();
        parts.resource_pool_identity_fingerprint = self.active.static_pool_identity_fingerprint();
        parts.provisioning_run_id = provisioning.map(|identity| identity.run_id().clone());
        parts.provisioning_request_id = provisioning.map(|identity| identity.request_id().clone());
        parts.transaction_id = provisioning.map(|identity| identity.transaction_id().clone());
        parts.active_sequence_slot = Some(self.active.sequence_authority().sparse_id());
        parts.admission_generation = Some(self.active.sequence_authority().generation());
        parts.activation_epoch = Some(self.active.activation_epoch());
        parts.active_sequence_fingerprint = Some(self.active.fingerprint().to_owned());
        parts
    }

    fn event(
        &mut self,
        phase: ExecutionPhase,
        kind: ExecutionEventKind,
        parts: ExecutionIdentityParts,
        detail: ExecutionEventDetail,
    ) -> std::result::Result<ExecutionEvent, ExecutionEventSinkError> {
        let identity = ExecutionIdentityEnvelope::new(parts).map_err(Self::error)?;
        ExecutionEvent::new(self.next_timestamp(), phase, kind, identity, detail)
            .map_err(Self::error)
    }

    fn frame_event(
        &mut self,
        operation: &ExecutionIdentityEnvelope,
        kind: ExecutionEventKind,
    ) -> std::result::Result<ExecutionEvent, ExecutionEventSinkError> {
        let operation_parts = operation.parts();
        let frame_id = operation_parts
            .frame_id
            .ok_or_else(|| Self::error("operation identity lacks frame id"))?;
        let sequence = match kind {
            ExecutionEventKind::FrameStarted => operation_parts.sequence.checked_sub(2),
            ExecutionEventKind::FrameCompleted => operation_parts.sequence.checked_add(2),
            _ => None,
        }
        .ok_or_else(|| Self::error("frame event sequence overflow"))?;
        let frame_span =
            SpanId::new(format!("{}/frame/{frame_id}", self.root_span)).map_err(Self::error)?;
        let mut parts = self.bind_active(self.bind_plan(self.base_parts(
            sequence,
            frame_span,
            Some(self.root_span.clone()),
        )));
        parts.frame_id = Some(frame_id);
        self.event(
            ExecutionPhase::Execution,
            kind,
            parts,
            ExecutionEventDetail::None,
        )
    }

    fn node_event(
        &mut self,
        operation: &ExecutionIdentityEnvelope,
        kind: ExecutionEventKind,
    ) -> std::result::Result<ExecutionEvent, ExecutionEventSinkError> {
        let mut parts = operation.parts().clone();
        let node_span = parts
            .parent_span_id
            .clone()
            .ok_or_else(|| Self::error("operation identity lacks node span"))?;
        let frame_id = parts
            .frame_id
            .ok_or_else(|| Self::error("operation identity lacks frame id"))?;
        parts.sequence = match kind {
            ExecutionEventKind::NodeStarted => parts.sequence.checked_sub(1),
            ExecutionEventKind::NodeRetired => parts.sequence.checked_add(1),
            _ => None,
        }
        .ok_or_else(|| Self::error("node event sequence overflow"))?;
        parts.span_id = node_span;
        parts.parent_span_id =
            Some(SpanId::new(format!("{}/frame/{frame_id}", self.root_span)).map_err(Self::error)?);
        self.event(
            ExecutionPhase::Execution,
            kind,
            parts,
            ExecutionEventDetail::None,
        )
    }

    fn operation_event(
        &mut self,
        operation: &ExecutionIdentityEnvelope,
    ) -> std::result::Result<ExecutionEvent, ExecutionEventSinkError> {
        ExecutionEvent::new(
            self.next_timestamp(),
            ExecutionPhase::Execution,
            ExecutionEventKind::OperationSubmitted,
            operation.clone(),
            ExecutionEventDetail::None,
        )
        .map_err(Self::error)
    }

    pub(super) fn submitted(
        &mut self,
        submission: &SubmittedOperationReceipt,
    ) -> std::result::Result<(), ExecutionEventSinkError> {
        if self.pending_submission.is_some() {
            return Err(Self::error(
                "execution journal already has an in-flight physical submission",
            ));
        }
        if !self.capture_policy.captures_frame(self.completed_frames) {
            self.pending_submission = Some(JournaledSubmission::Suppressed {
                slot_id: submission.slot_id(),
            });
            return Ok(());
        }
        let selected = submission
            .participants()
            .iter()
            .enumerate()
            .filter_map(|(index, participant)| {
                let identity = participant.identity().parts();
                (&identity.run_id == self.active.run_id()
                    && &identity.request_id == self.active.request_id())
                .then_some(index)
            })
            .collect::<Vec<_>>();
        let Some(&first_index) = selected.first() else {
            return Err(Self::error(
                "physical submission has no participant for this request journal",
            ));
        };
        let first_identity = submission.participants()[first_index].identity();
        let frame_started = self.frame_event(first_identity, ExecutionEventKind::FrameStarted)?;
        let node_started = self.node_event(first_identity, ExecutionEventKind::NodeStarted)?;
        let operation_submitted = self.operation_event(first_identity)?;
        let events = [frame_started, node_started, operation_submitted];
        let contexts = [
            TrustedExecutionEventContext::active(
                self.active.run_id(),
                self.active.request_id(),
                &self.topology,
                &self.active,
            ),
            TrustedExecutionEventContext::active(
                self.active.run_id(),
                self.active.request_id(),
                &self.topology,
                &self.active,
            ),
            TrustedExecutionEventContext::operation_submitted(
                self.active.run_id(),
                self.active.request_id(),
                &self.topology,
                &self.active,
                submission,
            ),
        ];
        self.emitter.emit_batch(events.into(), &contexts)?;
        self.pending_submission = Some(JournaledSubmission::Captured {
            receipt: submission.clone(),
            selected,
        });
        Ok(())
    }

    pub(super) fn completed(
        &mut self,
        completion: &OperationCompletionReceipt,
    ) -> std::result::Result<(), ExecutionEventSinkError> {
        let pending = self
            .pending_submission
            .take()
            .ok_or_else(|| Self::error("completion has no journaled physical submission"))?;
        let JournaledSubmission::Captured {
            receipt: submission,
            selected,
        } = pending
        else {
            let JournaledSubmission::Suppressed { slot_id } = pending else {
                unreachable!();
            };
            if completion.submission().slot_id() != slot_id {
                return Err(Self::error(
                    "completion differs from the suppressed journal submission",
                ));
            }
            self.completed_frames = self.completed_frames.saturating_add(1);
            return Ok(());
        };
        if completion.submission().fingerprint() != submission.fingerprint() {
            return Err(Self::error(
                "completion differs from the journaled physical submission",
            ));
        }
        enum CompletionEventEvidence {
            Active,
            Submitted,
            Retired(usize),
        }
        let mut events = Vec::with_capacity(selected.len().saturating_mul(3));
        let mut evidence = Vec::with_capacity(selected.len().saturating_mul(3));
        for (position, participant_index) in selected.iter().copied().enumerate() {
            let participant = completion
                .participants()
                .get(participant_index)
                .ok_or_else(|| Self::error("completion participant index is missing"))?;
            let identity = participant.submission().identity();
            let retired = self.node_event(identity, ExecutionEventKind::NodeRetired)?;
            events.push(retired);
            evidence.push(CompletionEventEvidence::Retired(participant_index));
            if let Some(next_index) = selected.get(position + 1).copied() {
                let next_identity = submission.participants()[next_index].identity();
                let started = self.node_event(next_identity, ExecutionEventKind::NodeStarted)?;
                events.push(started);
                evidence.push(CompletionEventEvidence::Active);
                let submitted = self.operation_event(next_identity)?;
                events.push(submitted);
                evidence.push(CompletionEventEvidence::Submitted);
            }
        }
        let last_index = *selected
            .last()
            .ok_or_else(|| Self::error("completion participant set is empty"))?;
        let frame_completed = self.frame_event(
            submission.participants()[last_index].identity(),
            ExecutionEventKind::FrameCompleted,
        )?;
        events.push(frame_completed);
        evidence.push(CompletionEventEvidence::Active);
        let contexts = evidence
            .iter()
            .map(|evidence| match evidence {
                CompletionEventEvidence::Active => TrustedExecutionEventContext::active(
                    self.active.run_id(),
                    self.active.request_id(),
                    &self.topology,
                    &self.active,
                ),
                CompletionEventEvidence::Submitted => {
                    TrustedExecutionEventContext::operation_submitted(
                        self.active.run_id(),
                        self.active.request_id(),
                        &self.topology,
                        &self.active,
                        &submission,
                    )
                }
                CompletionEventEvidence::Retired(participant_index) => {
                    TrustedExecutionEventContext::node_retired(
                        self.active.run_id(),
                        self.active.request_id(),
                        &self.topology,
                        &self.active,
                        &completion.participants()[*participant_index],
                    )
                }
            })
            .collect::<Vec<_>>();
        self.emitter.emit_batch(events, &contexts)?;
        self.completed_frames = self.completed_frames.saturating_add(1);
        Ok(())
    }

    pub(super) fn observe_resource_failure(
        &mut self,
        snapshot: PlanRuntimeResourceSnapshot,
        code: &str,
        message: &str,
    ) -> std::result::Result<String, ExecutionEventSinkError> {
        if self.first_failure.is_some() {
            return Err(Self::error(
                "execution journal already observed its first failure",
            ));
        }
        let failed_operation = match self.pending_submission.as_ref() {
            Some(JournaledSubmission::Captured { receipt, selected }) => {
                let first = *selected
                    .first()
                    .ok_or_else(|| Self::error("captured submission has no request participant"))?;
                receipt
                    .participants()
                    .get(first)
                    .ok_or_else(|| Self::error("captured failure participant is missing"))?
                    .identity()
                    .clone()
            }
            Some(JournaledSubmission::Suppressed { .. }) => {
                return Err(Self::error(
                    "resource failure attribution requires a captured operation",
                ))
            }
            None => {
                return Err(Self::error(
                    "resource failure attribution requires one submitted operation",
                ))
            }
        };
        let envelope = FailureEnvelope::new(FailureDomain::Resource, code, message, false)
            .and_then(|failure| failure.with_resource_snapshot(snapshot))
            .map_err(Self::error)?;
        let failure =
            IdentifiedFailure::new(failed_operation.clone(), envelope).map_err(Self::error)?;
        let failure_fingerprint = failure.fingerprint();
        let sequence = self.emitter.cursor().last_sequence().saturating_add(1);
        let mut parts = failed_operation.parts().clone();
        parts.sequence = sequence;
        parts.parent_span_id = Some(failed_operation.parts().span_id.clone());
        parts.span_id =
            SpanId::new(format!("{}/failure/{sequence}", self.root_span)).map_err(Self::error)?;
        let event = self.event(
            ExecutionPhase::Execution,
            ExecutionEventKind::FailureObserved,
            parts,
            ExecutionEventDetail::Failure(failure.clone()),
        )?;
        self.emitter.emit(
            event,
            &TrustedExecutionEventContext::failure(
                self.active.run_id(),
                self.active.request_id(),
                Some(&self.topology),
                Some(&self.active),
                &failure,
            ),
        )?;
        self.first_failure = Some(failure);
        Ok(failure_fingerprint)
    }

    pub(super) fn settle_failed_submission(
        &mut self,
        completion: &OperationCompletionReceipt,
    ) -> std::result::Result<(), ExecutionEventSinkError> {
        if self.first_failure.is_none() {
            return Err(Self::error(
                "cannot settle a failed submission before observing its failure",
            ));
        }
        let pending = self
            .pending_submission
            .take()
            .ok_or_else(|| Self::error("failed submission is no longer journaled"))?;
        let JournaledSubmission::Captured { receipt, .. } = pending else {
            return Err(Self::error(
                "failed submission was suppressed from the execution journal",
            ));
        };
        if completion.submission().fingerprint() != receipt.fingerprint() {
            return Err(Self::error(
                "settled failure differs from the journaled physical submission",
            ));
        }
        Ok(())
    }

    pub(super) fn fail_sequence(
        &mut self,
        receipt: &SequenceSessionTerminalReceipt,
    ) -> std::result::Result<(), ExecutionEventSinkError> {
        if self.pending_submission.is_some() {
            return Err(Self::error(
                "sequence failure still has an in-flight journal submission",
            ));
        }
        let failure = self
            .first_failure
            .clone()
            .ok_or_else(|| Self::error("sequence failure lacks its first observed failure"))?;
        let aborted = TrustedAbortedSequenceBinding::from_session_receipt(receipt, &self.active)
            .map_err(Self::error)?;
        let sequence_number = self.emitter.cursor().last_sequence().saturating_add(1);
        let sequence_span =
            SpanId::new(format!("{}/sequence-aborted", self.root_span)).map_err(Self::error)?;
        let mut parts = self.bind_active(self.bind_plan(self.base_parts(
            sequence_number,
            sequence_span,
            Some(self.root_span.clone()),
        )));
        parts.aborted_sequence_fingerprint = Some(aborted.fingerprint().to_owned());
        let sequence_aborted = self.event(
            ExecutionPhase::Completion,
            ExecutionEventKind::SequenceAborted,
            parts,
            ExecutionEventDetail::None,
        )?;
        self.emitter.emit(
            sequence_aborted,
            &TrustedExecutionEventContext::aborted(
                self.active.run_id(),
                self.active.request_id(),
                &self.topology,
                &self.active,
                &aborted,
            ),
        )?;

        let request_sequence = self.emitter.cursor().last_sequence().saturating_add(1);
        let mut parts = self.bind_active(self.bind_plan(self.base_parts(
            request_sequence,
            self.root_span.clone(),
            None,
        )));
        parts.aborted_sequence_fingerprint = Some(aborted.fingerprint().to_owned());
        let request_failed = self.event(
            ExecutionPhase::Completion,
            ExecutionEventKind::RequestFailed,
            parts,
            ExecutionEventDetail::FailureTerminal {
                first_failure_fingerprint: failure.fingerprint(),
            },
        )?;
        self.emitter.emit(
            request_failed,
            &TrustedExecutionEventContext::failure_with_disposition(
                self.active.run_id(),
                self.active.request_id(),
                &self.topology,
                &self.active,
                None,
                Some(&aborted),
                &failure,
            ),
        )
    }

    pub(super) fn complete_sequence(
        &mut self,
        receipt: &SequenceSessionTerminalReceipt,
        input_tokens: u64,
        output_tokens: u64,
    ) -> std::result::Result<(), ExecutionEventSinkError> {
        if self.pending_submission.is_some() {
            return Err(Self::error(
                "sequence completed with an in-flight journal submission",
            ));
        }
        let completed =
            TrustedCompletedSequenceBinding::from_session_receipt(receipt, &self.active)
                .map_err(Self::error)?;
        let sequence_number = self.emitter.cursor().last_sequence().saturating_add(1);
        let sequence_span =
            SpanId::new(format!("{}/sequence-completed", self.root_span)).map_err(Self::error)?;
        let mut parts = self.bind_active(self.bind_plan(self.base_parts(
            sequence_number,
            sequence_span,
            Some(self.root_span.clone()),
        )));
        parts.completed_sequence_fingerprint = Some(completed.fingerprint().to_owned());
        let sequence_completed = self.event(
            ExecutionPhase::Completion,
            ExecutionEventKind::SequenceCompleted,
            parts,
            ExecutionEventDetail::None,
        )?;
        self.emitter.emit(
            sequence_completed,
            &TrustedExecutionEventContext::completed(
                self.active.run_id(),
                self.active.request_id(),
                &self.topology,
                &self.active,
                &completed,
            ),
        )?;
        let request_sequence = self.emitter.cursor().last_sequence().saturating_add(1);
        let mut parts = self.bind_active(self.bind_plan(self.base_parts(
            request_sequence,
            self.root_span.clone(),
            None,
        )));
        parts.completed_sequence_fingerprint = Some(completed.fingerprint().to_owned());
        let request_completed = self.event(
            ExecutionPhase::Completion,
            ExecutionEventKind::RequestCompleted,
            parts,
            ExecutionEventDetail::Counters {
                input: input_tokens,
                output: output_tokens,
            },
        )?;
        self.emitter.emit(
            request_completed,
            &TrustedExecutionEventContext::completed(
                self.active.run_id(),
                self.active.request_id(),
                &self.topology,
                &self.active,
                &completed,
            ),
        )
    }
}

impl<R: DeviceRuntime> ProgramExecutor<R> {
    pub(super) fn execution_journal(
        &self,
        active: &Arc<TrustedActiveSequenceBinding>,
        request_origin: ExecutorRequestOrigin,
    ) -> Result<Option<VNextExecutionJournal>> {
        let Some(sink) = self.event_sink.read().clone() else {
            return Ok(None);
        };
        if sink.enablement() == ferrum_runtime::ExecutionEventSinkEnablement::None {
            // Timing is configured independently when the sink is attached. A
            // metrics-only observer needs no transactional event cursor or payloads.
            return Ok(None);
        }
        // Preserve the same sink allocation and queue; the runtime only sees
        // the lower execution-event contract, without product prefix decisions.
        let runtime_sink: Arc<dyn ExecutionEventSink> = sink;
        VNextExecutionJournal::open(
            runtime_sink,
            self.resolved_plan.execution_plan(),
            Arc::clone(active),
            request_origin,
        )
        .map(Some)
        .map_err(|error| FerrumError::backend(format!("vNext execution journal: {error}")))
    }
}
