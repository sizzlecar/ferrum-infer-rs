//! Track prefill admission, active sequence ownership, cancellation and preemption.

use super::*;

enum VNextSequenceAdmissionDecision<R: DeviceRuntime> {
    Admitted(Arc<SequenceSession<R>>),
    Deferred(AdmissionDeferred),
    BackingDeferred(InitialSequenceBackingDeferral<R>),
    PermanentRejected(AdmissionRejected),
}

pub(super) enum PendingPrefillMaintenance<R: DeviceRuntime> {
    Logical(AdmissionDeferred),
    Backing(InitialSequenceBackingDeferral<R>),
}

impl<R: DeviceRuntime> PendingPrefillMaintenance<R> {
    fn projection(&self, request_id: &RequestId) -> Result<ExecutorPrefillMaintenanceDeferral> {
        match self {
            Self::Logical(deferred) => {
                ExecutorPrefillMaintenanceDeferral::from_admission(request_id, deferred)
            }
            Self::Backing(deferred) => {
                ExecutorPrefillMaintenanceDeferral::from_backing(request_id, deferred.evidence())
            }
        }
    }
}

pub(super) enum VNextPrefillSlotState<R: DeviceRuntime> {
    Probing,
    Deferred {
        maintenance: Option<PendingPrefillMaintenance<R>>,
        maintaining: bool,
    },
    Ready(Arc<VNextSequence<R>>),
    Executing(Arc<VNextSequence<R>>),
    Terminal,
}

pub(super) enum VNextPrefillProbeResolution<R: DeviceRuntime> {
    Deferred(AdmissionDeferred),
    MaintenanceDeferred {
        pending: PendingPrefillMaintenance<R>,
    },
    Ready(Arc<VNextSequence<R>>),
    PermanentRejected(AdmissionRejected),
}

impl<R: DeviceRuntime> VNextPrefillProbeResolution<R> {
    fn abort(self) {
        match self {
            Self::Deferred(_) => {}
            Self::MaintenanceDeferred { pending } => drop(pending),
            Self::Ready(sequence) => sequence.abort(),
            Self::PermanentRejected(_) => {}
        }
    }
}

impl<R: DeviceRuntime> VNextPrefillSlotState<R> {
    pub(super) fn abort(self) {
        match self {
            Self::Deferred { maintenance, .. } => drop(maintenance),
            Self::Ready(sequence) | Self::Executing(sequence) => sequence.abort(),
            Self::Probing | Self::Terminal => {}
        }
    }
}

pub(super) struct VNextPrefillSlot<R: DeviceRuntime> {
    pub(super) request_id: RequestId,
    pub(super) work_shape: ResourceWorkShape,
    pub(super) cancelled: AtomicBool,
    pub(super) state: Mutex<VNextPrefillSlotState<R>>,
    pub(super) admission: Mutex<Option<token_execution::AdmissionBinding>>,
}

impl<R: DeviceRuntime> VNextPrefillSlot<R> {
    pub(super) fn new(request_id: RequestId, work_shape: ResourceWorkShape) -> Arc<Self> {
        Arc::new(Self {
            request_id,
            work_shape,
            cancelled: AtomicBool::new(false),
            state: Mutex::new(VNextPrefillSlotState::Probing),
            admission: Mutex::new(None),
        })
    }
}

impl<R: DeviceRuntime> Drop for VNextPrefillSlot<R> {
    fn drop(&mut self) {
        let state = std::mem::replace(self.state.get_mut(), VNextPrefillSlotState::Terminal);
        state.abort();
    }
}

pub(super) struct VNextSequenceRegistry<R: DeviceRuntime> {
    pub(super) prefills: HashMap<RequestId, Arc<VNextPrefillSlot<R>>>,
    pub(super) active: HashMap<String, Arc<VNextSequence<R>>>,
    // Identity lookup only; the existing prefill/active entries own resources.
    pub(super) token_index: HashMap<ExecutorSequence, Weak<VNextSequence<R>>>,
    pub(super) recovery_wake: Option<Arc<completion_worker::VNextRecoveryWake>>,
}

impl<R: DeviceRuntime> Default for VNextSequenceRegistry<R> {
    fn default() -> Self {
        Self {
            prefills: HashMap::new(),
            active: HashMap::new(),
            token_index: HashMap::new(),
            recovery_wake: None,
        }
    }
}

impl<R: DeviceRuntime> VNextSequenceRegistry<R> {
    pub(super) fn total_len(&self) -> usize {
        self.prefills.len() + self.active.len()
    }

    pub(super) fn begin_prefill_probe(
        &mut self,
        request_id: &RequestId,
        work_shape: &ResourceWorkShape,
    ) -> Result<Arc<VNextPrefillSlot<R>>> {
        if self
            .active
            .values()
            .any(|sequence| sequence.request_id() == request_id)
        {
            return Err(FerrumError::already_exists(format!(
                "vNext request `{request_id}` is already active"
            )));
        }
        if let Some(slot) = self.prefills.get(request_id).cloned() {
            if slot.work_shape != *work_shape {
                return Err(FerrumError::request_validation(format!(
                    "vNext prefill retry for `{request_id}` differs from its deferred work shape"
                )));
            }
            if slot.cancelled.load(Ordering::Acquire) {
                return Err(FerrumError::cancelled(format!(
                    "vNext prefill probe for `{request_id}` was cancelled"
                )));
            }
            let mut state = slot.state.lock();
            let prior = std::mem::replace(&mut *state, VNextPrefillSlotState::Probing);
            match prior {
                VNextPrefillSlotState::Deferred {
                    maintenance: None,
                    maintaining: false,
                } => {
                    drop(state);
                    Ok(slot)
                }
                other => {
                    *state = other;
                    Err(FerrumError::already_exists(format!(
                        "vNext request `{request_id}` already retained prefill state"
                    )))
                }
            }
        } else {
            let slot = VNextPrefillSlot::new(request_id.clone(), work_shape.clone());
            self.prefills.insert(request_id.clone(), Arc::clone(&slot));
            Ok(slot)
        }
    }

    pub(super) fn begin_prefill_execution(
        &mut self,
        request_id: &RequestId,
    ) -> Result<(Arc<VNextPrefillSlot<R>>, Arc<VNextSequence<R>>)> {
        let slot = self.prefills.get(request_id).cloned().ok_or_else(|| {
            FerrumError::request_validation(format!(
                "vNext prefill for `{request_id}` has no retained admission authority"
            ))
        })?;
        if slot.cancelled.load(Ordering::Acquire) {
            return Err(FerrumError::cancelled(format!(
                "vNext prefill admission for `{request_id}` is no longer active"
            )));
        }
        let mut state = slot.state.lock();
        let prior = std::mem::replace(&mut *state, VNextPrefillSlotState::Terminal);
        let VNextPrefillSlotState::Ready(sequence) = prior else {
            *state = prior;
            return Err(FerrumError::request_validation(format!(
                "vNext prefill for `{request_id}` is not ready for execution"
            )));
        };
        *state = VNextPrefillSlotState::Executing(Arc::clone(&sequence));
        drop(state);
        Ok((slot, sequence))
    }

    pub(super) fn begin_prefill_batch_execution(
        &mut self,
        request_ids: &[RequestId],
    ) -> Result<Vec<(Arc<VNextPrefillSlot<R>>, Arc<VNextSequence<R>>)>> {
        let mut prepared = Vec::with_capacity(request_ids.len());
        for request_id in request_ids {
            if prepared.iter().any(
                |(slot, _): &(Arc<VNextPrefillSlot<R>>, Arc<VNextSequence<R>>)| {
                    slot.request_id == *request_id
                },
            ) {
                return Err(FerrumError::request_validation(
                    "vNext batch prefill inputs contain a duplicate request",
                ));
            }
            let slot = self.prefills.get(request_id).cloned().ok_or_else(|| {
                FerrumError::request_validation(format!(
                    "vNext prefill for `{request_id}` has no retained admission authority"
                ))
            })?;
            if slot.cancelled.load(Ordering::Acquire) {
                return Err(FerrumError::cancelled(format!(
                    "vNext prefill admission for `{request_id}` is no longer active"
                )));
            }
            let sequence = match &*slot.state.lock() {
                VNextPrefillSlotState::Ready(sequence) => Arc::clone(sequence),
                _ => {
                    return Err(FerrumError::request_validation(format!(
                        "vNext prefill for `{request_id}` is not ready for batch execution"
                    )))
                }
            };
            prepared.push((slot, sequence));
        }

        let mut states = prepared
            .iter()
            .map(|(slot, _)| slot.state.lock())
            .collect::<Vec<_>>();
        if states.iter().zip(&prepared).any(|(state, (_, sequence))| {
            !matches!(
                &**state,
                VNextPrefillSlotState::Ready(current) if Arc::ptr_eq(current, sequence)
            )
        }) {
            return Err(FerrumError::internal(
                "vNext prefill authorities changed during atomic batch acquisition",
            ));
        }
        for (state, (_, sequence)) in states.iter_mut().zip(&prepared) {
            **state = VNextPrefillSlotState::Executing(Arc::clone(sequence));
        }
        drop(states);
        Ok(prepared)
    }

    pub(super) fn activate(
        &mut self,
        slot: &Arc<VNextPrefillSlot<R>>,
        sequence: &Arc<VNextSequence<R>>,
    ) -> Result<()> {
        let request_id = &slot.request_id;
        if slot.cancelled.load(Ordering::Acquire)
            || !self
                .prefills
                .get(request_id)
                .is_some_and(|current| Arc::ptr_eq(current, slot))
        {
            return Err(FerrumError::cancelled(format!(
                "vNext prefill admission for `{request_id}` is no longer active"
            )));
        }
        if self.active.contains_key(&sequence.cache_id) {
            return Err(FerrumError::already_exists(format!(
                "vNext cache `{}` raced with another prefill",
                sequence.cache_id
            )));
        }
        let mut state = slot.state.lock();
        let executing = matches!(
            &*state,
            VNextPrefillSlotState::Executing(current) if Arc::ptr_eq(current, sequence)
        );
        if !executing {
            return Err(FerrumError::cancelled(format!(
                "vNext prefill execution for `{request_id}` lost its slot authority"
            )));
        }
        *state = VNextPrefillSlotState::Terminal;
        drop(state);
        self.prefills.remove(request_id);
        self.active
            .insert(sequence.cache_id.clone(), Arc::clone(sequence));
        Ok(())
    }

    pub(super) fn restore_prefill_ready(
        &mut self,
        slot: &Arc<VNextPrefillSlot<R>>,
        sequence: &Arc<VNextSequence<R>>,
    ) -> Result<()> {
        let request_id = &slot.request_id;
        if slot.cancelled.load(Ordering::Acquire)
            || !self
                .prefills
                .get(request_id)
                .is_some_and(|current| Arc::ptr_eq(current, slot))
        {
            return Err(FerrumError::cancelled(format!(
                "vNext prefill admission for `{request_id}` is no longer active"
            )));
        }
        let mut state = slot.state.lock();
        if !matches!(
            &*state,
            VNextPrefillSlotState::Executing(current) if Arc::ptr_eq(current, sequence)
        ) {
            return Err(FerrumError::internal(format!(
                "vNext prefill execution for `{request_id}` lost its slot authority"
            )));
        }
        *state = VNextPrefillSlotState::Ready(Arc::clone(sequence));
        Ok(())
    }

    pub(super) fn cancel_prefill(&mut self, request_id: &RequestId) -> bool {
        let Some(slot) = self.prefills.get(request_id).cloned() else {
            return false;
        };
        slot.cancelled.store(true, Ordering::Release);
        let mut state = slot.state.lock();
        if let VNextPrefillSlotState::Executing(sequence) = &*state {
            let sequence = Arc::clone(sequence);
            drop(state);
            sequence.abort();
            return true;
        }
        if let VNextPrefillSlotState::Ready(sequence) = &*state {
            let sequence = Arc::clone(sequence);
            drop(state);
            sequence.abort();
            self.remove_ended_exact(&sequence);
            return true;
        }
        let defer_cleanup = matches!(&*state, VNextPrefillSlotState::Probing)
            || matches!(
                &*state,
                VNextPrefillSlotState::Deferred {
                    maintaining: true,
                    ..
                }
            );
        if defer_cleanup {
            return true;
        }
        let prior = std::mem::replace(&mut *state, VNextPrefillSlotState::Terminal);
        drop(state);
        self.prefills.remove(request_id);
        prior.abort();
        true
    }

    pub(super) fn write_execution_capacity_release_sources(
        &self,
        preemption: &ExecutorExecutionCapacityPreemption,
        sources: &mut Vec<CapacityAvailabilitySource>,
    ) -> Result<bool> {
        sources.clear();
        let retained = self.prefills.get(preemption.request_id()).and_then(|slot| {
            let state = slot.state.lock();
            match &*state {
                VNextPrefillSlotState::Ready(sequence)
                    if sequence.cache_id == preemption.cache_id() =>
                {
                    Some(Arc::clone(sequence))
                }
                _ => None,
            }
        });
        let sequence = retained.or_else(|| {
            self.active
                .get(preemption.cache_id())
                .filter(|sequence| sequence.request_id() == preemption.request_id())
                .cloned()
        });
        let Some(sequence) = sequence else {
            return Ok(false);
        };
        if !sequence.active.load(Ordering::Acquire) {
            return Ok(false);
        }
        sequence
            .session
            .write_release_capacity_sources(sources)
            .map_err(|error| FerrumError::backend(error.to_string()))?;
        Ok(true)
    }

    pub(super) fn preempt_execution_capacity(
        &mut self,
        preemption: &ExecutorExecutionCapacityPreemption,
    ) -> Result<ExecutorExecutionCapacityPreemptionAuthority> {
        let request_id = preemption.request_id();
        if let Some(slot) = self.prefills.get(request_id).cloned() {
            let mut state = slot.state.lock();
            let sequence = match &*state {
                VNextPrefillSlotState::Ready(sequence) => Arc::clone(sequence),
                VNextPrefillSlotState::Executing(_) => {
                    return Err(FerrumError::internal(format!(
                        "vNext request `{request_id}` cannot preempt an executing prefill"
                    )));
                }
                _ => {
                    return Err(FerrumError::request_validation(format!(
                        "vNext request `{request_id}` has no releasable retained prefill authority"
                    )));
                }
            };
            if sequence.cache_id != preemption.cache_id() {
                return Err(FerrumError::request_validation(format!(
                    "vNext request `{request_id}` preemption cache mismatch: expected {}, found {}",
                    preemption.cache_id(),
                    sequence.cache_id
                )));
            }
            sequence.preempt_for_recompute()?;
            *state = VNextPrefillSlotState::Terminal;
            slot.cancelled.store(true, Ordering::Release);
            drop(state);
            self.prefills.remove(request_id);
            self.token_index.remove(&sequence.token_identity);
            return Ok(ExecutorExecutionCapacityPreemptionAuthority::RetainedPrefill);
        }

        let sequence = self
            .active
            .get(preemption.cache_id())
            .cloned()
            .ok_or_else(|| {
                let detail = self
                    .active
                    .values()
                    .find(|sequence| sequence.request_id() == request_id)
                    .map_or_else(
                        || "no active sequence".to_string(),
                        |sequence| format!("active cache is {}", sequence.cache_id),
                    );
                FerrumError::request_validation(format!(
                    "vNext request `{request_id}` preemption did not match an authority: {detail}"
                ))
            })?;
        if sequence.request_id() != request_id {
            return Err(FerrumError::request_validation(format!(
                "vNext cache `{}` belongs to request {}, not {request_id}",
                preemption.cache_id(),
                sequence.request_id()
            )));
        }
        sequence.preempt_for_recompute()?;
        self.active.remove(preemption.cache_id());
        self.token_index.remove(&sequence.token_identity);
        Ok(ExecutorExecutionCapacityPreemptionAuthority::ActiveSequence)
    }

    pub(super) fn finish_prefill_execution(
        &mut self,
        slot: &Arc<VNextPrefillSlot<R>>,
        sequence: &Arc<VNextSequence<R>>,
    ) {
        if !self
            .prefills
            .get(&slot.request_id)
            .is_some_and(|current| Arc::ptr_eq(current, slot))
        {
            return;
        }
        let state = slot.state.lock();
        if !matches!(
            &*state,
            VNextPrefillSlotState::Executing(current) if Arc::ptr_eq(current, sequence)
        ) {
            return;
        }
        drop(state);
        sequence.abort();
        self.remove_ended_exact(sequence);
    }
}

pub(super) struct VNextPrefillExecutionGuard<'a, R: DeviceRuntime> {
    registry: &'a Mutex<VNextSequenceRegistry<R>>,
    slot: Arc<VNextPrefillSlot<R>>,
    sequence: Arc<VNextSequence<R>>,
    armed: bool,
}

impl<'a, R: DeviceRuntime> VNextPrefillExecutionGuard<'a, R> {
    pub(super) fn new(
        registry: &'a Mutex<VNextSequenceRegistry<R>>,
        slot: Arc<VNextPrefillSlot<R>>,
        sequence: Arc<VNextSequence<R>>,
    ) -> Self {
        Self {
            registry,
            slot,
            sequence,
            armed: true,
        }
    }

    pub(super) fn disarm(&mut self) {
        self.armed = false;
    }

    pub(super) fn restore_ready(&mut self) -> Result<()> {
        self.registry
            .lock()
            .restore_prefill_ready(&self.slot, &self.sequence)?;
        self.disarm();
        Ok(())
    }
}

impl<R: DeviceRuntime> Drop for VNextPrefillExecutionGuard<'_, R> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        self.registry
            .lock()
            .finish_prefill_execution(&self.slot, &self.sequence);
        self.sequence.abort();
    }
}

impl<R: DeviceRuntime> ProgramExecutor<R> {
    pub(super) fn fail_prefill_probe(&self, slot: &Arc<VNextPrefillSlot<R>>) {
        let mut sequences = self.sequences.lock();
        if !sequences
            .prefills
            .get(&slot.request_id)
            .is_some_and(|current| Arc::ptr_eq(current, slot))
        {
            return;
        }
        let mut state = slot.state.lock();
        if matches!(&*state, VNextPrefillSlotState::Probing) {
            *state = VNextPrefillSlotState::Terminal;
            drop(state);
            sequences.prefills.remove(&slot.request_id);
        }
    }

    pub(super) fn publish_prefill_probe(
        &self,
        slot: &Arc<VNextPrefillSlot<R>>,
        resolution: VNextPrefillProbeResolution<R>,
    ) -> Result<ExecutorPrefillAdmissionDecision> {
        let projection = match &resolution {
            VNextPrefillProbeResolution::MaintenanceDeferred { pending, .. } => {
                pending.projection(&slot.request_id).map(Some)
            }
            _ => Ok(None),
        };
        let projection = match projection {
            Ok(projection) => projection,
            Err(error) => {
                resolution.abort();
                self.fail_prefill_probe(slot);
                return Err(error);
            }
        };
        let mut sequences = self.sequences.lock();
        let current = sequences
            .prefills
            .get(&slot.request_id)
            .is_some_and(|current| Arc::ptr_eq(current, slot));
        let mut state = slot.state.lock();
        if !current
            || slot.cancelled.load(Ordering::Acquire)
            || !matches!(&*state, VNextPrefillSlotState::Probing)
        {
            let prior = std::mem::replace(&mut *state, VNextPrefillSlotState::Terminal);
            drop(state);
            if current {
                sequences.prefills.remove(&slot.request_id);
            }
            drop(sequences);
            prior.abort();
            resolution.abort();
            return Err(FerrumError::cancelled(format!(
                "vNext prefill probe for `{}` lost its request authority",
                slot.request_id
            )));
        }

        let (decision, terminal) = match resolution {
            VNextPrefillProbeResolution::Deferred(deferred) => {
                *state = VNextPrefillSlotState::Deferred {
                    maintenance: None,
                    maintaining: false,
                };
                (ExecutorPrefillAdmissionDecision::Deferred(deferred), false)
            }
            VNextPrefillProbeResolution::MaintenanceDeferred { pending } => {
                *state = VNextPrefillSlotState::Deferred {
                    maintenance: Some(pending),
                    maintaining: false,
                };
                (
                    ExecutorPrefillAdmissionDecision::MaintenanceDeferred(
                        projection.expect("maintenance projection was constructed"),
                    ),
                    false,
                )
            }
            VNextPrefillProbeResolution::Ready(sequence) => {
                sequences
                    .token_index
                    .insert(sequence.token_identity.clone(), Arc::downgrade(&sequence));
                *state = VNextPrefillSlotState::Ready(sequence);
                (
                    ExecutorPrefillAdmissionDecision::Admitted(ExecutorPrefillAdmissionReceipt {
                        request_id: slot.request_id.clone(),
                    }),
                    false,
                )
            }
            VNextPrefillProbeResolution::PermanentRejected(rejected) => {
                *state = VNextPrefillSlotState::Terminal;
                (
                    ExecutorPrefillAdmissionDecision::PermanentRejected(rejected),
                    true,
                )
            }
        };
        drop(state);
        if terminal {
            sequences.prefills.remove(&slot.request_id);
        }
        Ok(decision)
    }

    pub(super) fn resolve_prefill_probe(
        &self,
        request_id: &RequestId,
        request_origin: ExecutorRequestOrigin,
        maximum_tokens: usize,
        tokens: Vec<u32>,
        product_prompt_tokens: usize,
        replayed_output_tokens: usize,
        work: ResourceWorkShape,
        causal_inputs: Option<Arc<CausalRequestInputs>>,
    ) -> Result<VNextPrefillProbeResolution<R>> {
        let product_prompt_tokens = u64::try_from(product_prompt_tokens).map_err(|_| {
            FerrumError::request_validation("product prompt token count exceeds u64")
        })?;
        let replayed_output_tokens = u64::try_from(replayed_output_tokens).map_err(|_| {
            FerrumError::request_validation("replayed output token count exceeds u64")
        })?;
        let identity = RequestIdentity::new(format!(
            "request.{}.{request_id}",
            request_origin.namespace()
        ))
        .map_err(|error| FerrumError::internal(error.to_string()))?;
        let session = match self.try_admit_sequence(identity.clone(), work)? {
            VNextSequenceAdmissionDecision::Admitted(session) => session,
            VNextSequenceAdmissionDecision::Deferred(deferred) => {
                if deferred.action() == DeferredAction::AwaitBackingGrowth {
                    return Ok(VNextPrefillProbeResolution::MaintenanceDeferred {
                        pending: PendingPrefillMaintenance::Logical(deferred),
                    });
                }
                return Ok(VNextPrefillProbeResolution::Deferred(deferred));
            }
            VNextSequenceAdmissionDecision::BackingDeferred(deferred) => {
                return Ok(VNextPrefillProbeResolution::MaintenanceDeferred {
                    pending: PendingPrefillMaintenance::Backing(deferred),
                });
            }
            VNextSequenceAdmissionDecision::PermanentRejected(rejected) => {
                return Ok(VNextPrefillProbeResolution::PermanentRejected(rejected));
            }
        };
        if self
            .resolved_plan
            .execution_plan()
            .requires_selected_prefix_commit()
        {
            let bind = || -> Result<()> {
                let inputs = match &causal_inputs {
                    Some(inputs) => inputs.sequence_conditioning(inputs.host())?,
                    None => SequenceConditioningInputs::new(Vec::new())
                        .map_err(|error| FerrumError::backend(error.to_string()))?,
                };
                session
                    .bind_conditioning_inputs(Arc::new(inputs))
                    .map_err(|error| FerrumError::backend(error.to_string()))
            };
            if let Err(error) = bind() {
                return Err(terminalize_unsubmitted_session(&session, error));
            }
        }
        let request = match VNextRequestRoot::bind_initial(request_id.clone(), &identity, &session)
        {
            Ok(request) => request,
            Err(error) => {
                return Err(terminalize_unsubmitted_session(&session, error));
            }
        };
        let active_binding = match TrustedActiveSequenceBinding::from_session(&session) {
            Ok(active_binding) => Arc::new(active_binding),
            Err(error) => {
                return Err(terminalize_unsubmitted_session(
                    &session,
                    FerrumError::backend(error.to_string()),
                ));
            }
        };
        let events = match self.execution_journal(&active_binding, request_origin) {
            Ok(events) => events,
            Err(error) => {
                return Err(terminalize_unsubmitted_session(&session, error));
            }
        };
        let token_identity = self
            .token_issuer
            .issue_sequence()
            .map_err(|error| terminalize_unsubmitted_session(&session, error))?;
        let token_recovery_key = self
            .token_issuer
            .recovery_key(&token_identity)
            .map_err(|error| terminalize_unsubmitted_session(&session, error))?;
        let sequence = Arc::new(VNextSequence {
            causal_inputs,
            token_identity,
            token_recovery_key,
            token_issuer: self.token_issuer.clone(),
            prefix_capture_interests: Mutex::new(Vec::new()),
            cache_id: format!(
                "vnext-cache-{request_id}-{}-{}",
                session.sequence_authority().sparse_id(),
                session.sequence_authority().generation()
            ),
            request,
            session,
            active_binding,
            request_origin,
            tokens: Mutex::new(tokens),
            maximum_tokens,
            active: AtomicBool::new(true),
            settlement: Mutex::new(SequenceSettlement::default()),
            recovery_wake: self.completion_worker.recovery_wake(),
            operation: AsyncMutex::new(()),
            events: events.map(Mutex::new),
            product_prompt_tokens,
            replayed_output_tokens,
            prefill_tokens_processed: AtomicUsize::new(0),
        });

        Ok(VNextPrefillProbeResolution::Ready(sequence))
    }

    fn try_admit_sequence(
        &self,
        request_id: RequestIdentity,
        work: ResourceWorkShape,
    ) -> Result<VNextSequenceAdmissionDecision<R>> {
        // A new participant will change the cohort. Release idle decode claims
        // before admitting its Request/Sequence resources or doing maintenance.
        self.release_resident_decode();
        let binding = self
            .plan_resources
            .trusted_runtime_binding()
            .map_err(|error| FerrumError::backend(error.to_string()))?;
        let request = RequestResourceAdmissionRequest::new(
            work.clone(),
            AdmissionFitPolicy::FullInputMustFit,
            AdmissionPressureAction::WaitForRelease,
        )
        .map_err(|error| FerrumError::backend(error.to_string()))?;
        let sequence = SequenceResourceAdmissionRequest::new(
            work,
            self.policy.admission().sequence_fit_policy,
            AdmissionPressureAction::WaitForRelease,
        )
        .map_err(|error| FerrumError::backend(error.to_string()))?;
        let mut prefix_maintenance = self.prefix_pressure_maintenance();
        let mut prefix_backing_attempts = 0;
        let sequence = loop {
            match binding
                .try_admit_initial_sequence(
                    request.clone(),
                    sequence.clone(),
                    self.run_id.clone(),
                    request_id.clone(),
                )
                .map_err(|error| FerrumError::backend(error.to_string()))?
            {
                InitialSequenceResourceAdmissionDecision::Admitted(sequence) => break sequence,
                InitialSequenceResourceAdmissionDecision::Deferred(deferred) => {
                    match self.recover_prefix_pressure(&mut prefix_maintenance, &deferred)? {
                        prefix_cache::PrefixPressureRecovery::Maintained(_)
                        | prefix_cache::PrefixPressureRecovery::Evicted => continue,
                        prefix_cache::PrefixPressureRecovery::Unchanged => {}
                    }
                    self.metrics
                        .sequence_deferrals
                        .fetch_add(1, Ordering::Relaxed);
                    return Ok(VNextSequenceAdmissionDecision::Deferred(deferred));
                }
                InitialSequenceResourceAdmissionDecision::BackingDeferred(deferred) => {
                    if prefix_maintenance.allows_backing_attempt(prefix_backing_attempts)
                        && self.prefix_checkpoint_may_block(deferred.evidence().wait_condition())
                    {
                        prefix_backing_attempts += 1;
                        match deferred
                            .maintain()
                            .map_err(|error| FerrumError::backend(error.to_string()))?
                        {
                            DynamicDeferredMaintenanceOutcome::Maintained(_)
                            | DynamicDeferredMaintenanceOutcome::RetryAdmission { .. } => continue,
                            DynamicDeferredMaintenanceOutcome::WaitForRelease {
                                wait_condition,
                                ..
                            } => {
                                if prefix_maintenance.eviction_after_wait(self, &wait_condition) {
                                    continue;
                                }
                            }
                        }
                    }
                    self.metrics
                        .backing_deferrals
                        .fetch_add(1, Ordering::Relaxed);
                    return Ok(VNextSequenceAdmissionDecision::BackingDeferred(deferred));
                }
                InitialSequenceResourceAdmissionDecision::PermanentRejected(rejected) => {
                    return Ok(VNextSequenceAdmissionDecision::PermanentRejected(rejected));
                }
            }
        };
        let session = sequence
            .open_session()
            .map_err(|error| FerrumError::backend(error.to_string()))?;
        Ok(VNextSequenceAdmissionDecision::Admitted(session))
    }
}
