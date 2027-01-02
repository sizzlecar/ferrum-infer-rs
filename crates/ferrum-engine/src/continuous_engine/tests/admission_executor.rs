use super::*;

pub(super) struct PlanRuntimeAdmissionTestExecutor {
    tokens: Arc<ControlledTokenState>,
    inner: MockModelExecutor,
    maintenance_gated: bool,
    pub(super) missing_resource_snapshot: bool,
    observation: Arc<PlanRuntimeAdmissionObservation>,
}

pub(super) struct PlanRuntimeAdmissionObservation {
    pub(super) tokens: ControlledTokenObservation,
    pub(super) event_sink: std::sync::Mutex<Option<Arc<dyn ProductExecutionEventSink>>>,
    pub(super) retained: std::sync::Mutex<HashSet<RequestId>>,
    pub(super) admission_accounting: std::sync::Mutex<Vec<(RequestId, usize, usize, usize)>>,
    pub(super) completions: std::sync::Mutex<Vec<ExecutorSequenceCompletion>>,
    pub(super) available_admissions: AtomicU64,
    pub(super) capacity_epoch: AtomicU64,
    pub(super) admission_probes: AtomicU64,
    pub(super) maintenance_calls: AtomicU64,
    pub(super) prefill_calls: AtomicU64,
    pub(super) batch_prefill_calls: AtomicU64,
    pub(super) defer_batch_prefill_once: AtomicBool,
    pub(super) fail_next_prefill_after_admission: AtomicBool,
}

impl std::ops::Deref for PlanRuntimeAdmissionTestExecutor {
    type Target = PlanRuntimeAdmissionObservation;
    fn deref(&self) -> &Self::Target {
        &self.observation
    }
}

impl ObservedTestExecutor for PlanRuntimeAdmissionTestExecutor {
    type Observation = PlanRuntimeAdmissionObservation;
    fn observer(&self) -> Arc<Self::Observation> {
        Arc::clone(&self.observation)
    }
    fn retire_fixture(&mut self) -> Result<()> {
        controlled_token_fixture::shutdown(self, &self.tokens)?;
        let pending = self
            .retained
            .lock()
            .unwrap()
            .iter()
            .cloned()
            .collect::<Vec<_>>();
        for request in pending {
            self.cancel_prefill_admission(&request);
        }
        drop(self.event_sink.lock().unwrap().take());
        Ok(())
    }
}

impl PlanRuntimeAdmissionTestExecutor {
    pub(super) fn new(vocab_size: usize) -> Self {
        let tokens = Arc::new(ControlledTokenState::default());
        Self {
            tokens: Arc::clone(&tokens),
            inner: MockModelExecutor::instant(vocab_size),
            maintenance_gated: false,
            missing_resource_snapshot: false,
            observation: Arc::new(PlanRuntimeAdmissionObservation {
                tokens: ControlledTokenObservation(Arc::downgrade(&tokens)),
                event_sink: std::sync::Mutex::new(None),
                retained: std::sync::Mutex::new(HashSet::new()),
                admission_accounting: std::sync::Mutex::new(Vec::new()),
                completions: std::sync::Mutex::new(Vec::new()),
                available_admissions: AtomicU64::new(0),
                capacity_epoch: AtomicU64::new(0),
                admission_probes: AtomicU64::new(0),
                maintenance_calls: AtomicU64::new(0),
                prefill_calls: AtomicU64::new(0),
                batch_prefill_calls: AtomicU64::new(0),
                defer_batch_prefill_once: AtomicBool::new(false),
                fail_next_prefill_after_admission: AtomicBool::new(false),
            }),
        }
    }

    pub(super) fn new_with_resource_prefill_failure(vocab_size: usize) -> Self {
        let executor = Self::new(vocab_size);
        executor
            .fail_next_prefill_after_admission
            .store(true, Ordering::Release);
        executor
    }

    pub(super) fn new_with_serial_backing_growth(vocab_size: usize) -> Self {
        Self {
            maintenance_gated: true,
            ..Self::new(vocab_size)
        }
    }

    pub(super) fn new_with_prefill_latency(vocab_size: usize, latency: Duration) -> Self {
        Self {
            inner: MockModelExecutor::new(vocab_size, latency, Duration::ZERO),
            ..Self::new(vocab_size)
        }
    }

    pub(super) fn new_with_batch_prefill_deferral(vocab_size: usize) -> Self {
        let executor = Self::new(vocab_size);
        executor
            .defer_batch_prefill_once
            .store(true, Ordering::Release);
        executor
    }

    pub(super) fn capacity_epochs(&self) -> ExecutorAdmissionEpochs {
        ExecutorAdmissionEpochs::new(
            std::num::NonZeroU64::new(41).unwrap(),
            0,
            self.capacity_epoch.load(Ordering::Acquire),
        )
    }

    pub(super) fn capacity_wait_condition(&self) -> ferrum_runtime::CapacityWaitCondition {
        ferrum_runtime::CapacityWaitCondition::from_observation(
            41,
            vec![ferrum_runtime::CapacityAvailabilityEpoch::new(
                ferrum_runtime::CapacityAvailabilitySource::Domain(
                    ferrum_runtime::CapacityDomainId::new(1).unwrap(),
                ),
                self.capacity_epoch.load(Ordering::Acquire) + 1,
            )
            .unwrap()],
        )
        .unwrap()
    }
}

#[async_trait::async_trait]
impl ModelExecutor for PlanRuntimeAdmissionTestExecutor {
    fn prefill_shape_policy(&self) -> ferrum_execution::model_executor::PrefillShapePolicy {
        ferrum_execution::model_executor::PrefillShapePolicy::Identity
    }
    fn begin_shutdown(
        self: Arc<Self>,
        permit: &ferrum_execution::executor_lifecycle::ExecutorShutdownPermit,
    ) -> ferrum_execution::executor_lifecycle::ExecutorShutdownObserver {
        begin_controlled_shutdown(self, permit)
    }

    async fn admit_tokens(&self, input: ExecutionAdmission<'_>) -> Result<TokenAdmissionOutcome> {
        controlled_token_fixture::admit(self, &self.tokens, input)
    }
    async fn execute_tokens(&self, work: &[ExecutionWork<'_>]) -> Result<ExecutionBatchOutcome> {
        controlled_token_fixture::execute(self, &self.tokens, work).await
    }
    async fn finish_tokens(
        &self,
        sequence: &ExecutorSequence,
        reason: ExecutionEndReason,
    ) -> Result<ExecutionCloseOutcome> {
        controlled_token_fixture::finish(self, &self.tokens, sequence, reason).await
    }
    fn cancel_tokens(&self, sequence: &ExecutorSequence) -> Result<ExecutionCloseOutcome> {
        controlled_token_fixture::cancel(self, &self.tokens, sequence)
    }
    fn write_token_capacity_release_sources(
        &self,
        sequence: &ExecutorSequence,
        sources: &mut Vec<ferrum_runtime::CapacityAvailabilitySource>,
    ) -> Result<bool> {
        controlled_token_fixture::release_sources(self, &self.tokens, sequence, sources)
    }
    fn attach_execution_event_sink(&self, sink: Arc<dyn ProductExecutionEventSink>) {
        *self.event_sink.lock().unwrap() = Some(sink);
    }

    fn info(&self) -> &ferrum_types::ModelInfo {
        self.inner.info()
    }

    fn execution_planning_model(&self) -> ExecutionPlanningModel {
        ExecutionPlanningModel::CompiledPlan
    }

    fn plan_runtime_resource_snapshot(&self) -> Result<Option<PlanRuntimeResourceSnapshot>> {
        if self.missing_resource_snapshot {
            return Ok(None);
        }
        PlanRuntimeResourceSnapshot::new(1_000, 900, 700, 700, 400, 300, 200, 0, 0).map(Some)
    }

    fn execution_capacity_epochs(&self) -> Result<Option<ExecutorAdmissionEpochs>> {
        Ok(Some(self.capacity_epochs()))
    }

    fn write_execution_capacity_snapshot(
        &self,
        availability: &mut Vec<ferrum_runtime::CapacityAvailabilityEpoch>,
    ) -> Result<Option<ExecutorAdmissionEpochs>> {
        availability.clear();
        availability.extend_from_slice(self.capacity_wait_condition().observed());
        Ok(Some(self.capacity_epochs()))
    }

    fn try_admit_prefill(
        &self,
        input: ExecutorPrefillAdmission<'_>,
    ) -> Result<ExecutorPrefillAdmissionDecision> {
        input.validate()?;
        self.admission_probes.fetch_add(1, Ordering::Relaxed);
        self.admission_accounting
            .lock()
            .expect("admission accounting mutex poisoned")
            .push((
                input.request_id.clone(),
                input.input_tokens.len(),
                input.product_prompt_tokens,
                input.replayed_output_tokens,
            ));
        let inserted = self
            .retained
            .lock()
            .expect("retained admission mutex poisoned")
            .insert(input.request_id.clone());
        if !inserted {
            return Err(FerrumError::already_exists("duplicate test admission"));
        }
        if self.maintenance_gated
            && self
                .available_admissions
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |available| {
                    (available > 0).then(|| available - 1)
                })
                .is_err()
        {
            return Ok(ExecutorPrefillAdmissionDecision::MaintenanceDeferred(
                ExecutorPrefillMaintenanceDeferral::new(
                    input.request_id.clone(),
                    self.capacity_epochs(),
                    self.capacity_wait_condition(),
                    ExecutorPrefillMaintenanceStage::PhysicalBacking,
                    vec![ExecutorPrefillMaintenanceBlocker::Capacity {
                        domain_id: Some(1),
                        kind: ferrum_runtime::CapacityShortfallKind::BackingGrowthRequired,
                        requested: 4096,
                        available: 0,
                        current_total: 0,
                        maximum_total: 8192,
                    }],
                )?,
            ));
        }
        Ok(ExecutorPrefillAdmissionDecision::Admitted(
            ExecutorPrefillAdmissionReceipt {
                request_id: input.request_id.clone(),
            },
        ))
    }

    fn cancel_prefill_admission(&self, request_id: &RequestId) -> bool {
        self.retained
            .lock()
            .expect("retained admission mutex poisoned")
            .remove(request_id)
    }

    fn maintain_prefill_backing(
        &self,
        request_id: &RequestId,
    ) -> Result<ExecutorPrefillMaintenanceOutcome> {
        if !self
            .retained
            .lock()
            .expect("retained admission mutex poisoned")
            .remove(request_id)
        {
            return Ok(ExecutorPrefillMaintenanceOutcome::NoLongerPending);
        }
        self.maintenance_calls.fetch_add(1, Ordering::Relaxed);
        if self
            .available_admissions
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            self.capacity_epoch.fetch_add(1, Ordering::AcqRel);
            Ok(ExecutorPrefillMaintenanceOutcome::Maintained {
                current: self.capacity_epochs(),
                pools_grown: 1,
                allocated_bytes: 4096,
                pools_reclaimed: 0,
                chunks_reclaimed: 0,
                reclaimed_bytes: 0,
                rebalance: None,
            })
        } else {
            Ok(ExecutorPrefillMaintenanceOutcome::RetryAdmission {
                current: self.capacity_epochs(),
            })
        }
    }

    fn capabilities(&self) -> ExecutorCapabilities {
        self.inner.capabilities()
    }

    fn status(&self) -> ExecutorStatus {
        self.inner.status()
    }
}
