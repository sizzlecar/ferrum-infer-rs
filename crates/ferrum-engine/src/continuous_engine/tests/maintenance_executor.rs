use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum TestMaintenanceBehavior {
    Advance,
    WaitForRelease,
    RetryAdmission,
    IncoherentRebalance,
    Fail,
}

pub(super) struct PlanRuntimeMaintenanceTestExecutor {
    tokens: Arc<ControlledTokenState>,
    inner: MockModelExecutor,
    maintenance_behavior: TestMaintenanceBehavior,
    observation: Arc<PlanRuntimeMaintenanceObservation>,
}

pub(super) struct PlanRuntimeMaintenanceObservation {
    pub(super) tokens: ControlledTokenObservation,
    pub(super) retained: std::sync::Mutex<HashSet<RequestId>>,
    pub(super) release_epoch: AtomicU64,
    pub(super) capacity_epoch: AtomicU64,
    pub(super) admission_probes: AtomicU64,
    pub(super) maintenance_calls: AtomicU64,
    pub(super) capacity_wait_registrations: AtomicU64,
    pub(super) prefill_calls: AtomicU64,
    pub(super) call_order: std::sync::Mutex<Vec<&'static str>>,
    capacity_signal: tokio::sync::watch::Sender<u64>,
}

impl std::ops::Deref for PlanRuntimeMaintenanceTestExecutor {
    type Target = PlanRuntimeMaintenanceObservation;
    fn deref(&self) -> &Self::Target {
        &self.observation
    }
}

impl ObservedTestExecutor for PlanRuntimeMaintenanceTestExecutor {
    type Observation = PlanRuntimeMaintenanceObservation;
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
        Ok(())
    }
}

impl PlanRuntimeMaintenanceTestExecutor {
    pub(super) fn new(vocab_size: usize) -> Self {
        Self::with_behavior(vocab_size, TestMaintenanceBehavior::Advance)
    }

    pub(super) fn with_behavior(
        vocab_size: usize,
        maintenance_behavior: TestMaintenanceBehavior,
    ) -> Self {
        let (capacity_signal, _) = tokio::sync::watch::channel(0);
        let tokens = Arc::new(ControlledTokenState::default());
        Self {
            tokens: Arc::clone(&tokens),
            inner: MockModelExecutor::instant(vocab_size),
            maintenance_behavior,
            observation: Arc::new(PlanRuntimeMaintenanceObservation {
                tokens: ControlledTokenObservation(Arc::downgrade(&tokens)),
                retained: std::sync::Mutex::new(HashSet::new()),
                release_epoch: AtomicU64::new(0),
                capacity_epoch: AtomicU64::new(0),
                admission_probes: AtomicU64::new(0),
                maintenance_calls: AtomicU64::new(0),
                capacity_wait_registrations: AtomicU64::new(0),
                prefill_calls: AtomicU64::new(0),
                call_order: std::sync::Mutex::new(Vec::new()),
                capacity_signal,
            }),
        }
    }

    pub(super) fn epochs(&self) -> ExecutorAdmissionEpochs {
        ExecutorAdmissionEpochs::new(
            std::num::NonZeroU64::new(43).unwrap(),
            self.release_epoch.load(Ordering::Acquire),
            self.capacity_epoch.load(Ordering::Acquire),
        )
    }

    pub(super) fn wait_condition(&self) -> ferrum_runtime::CapacityWaitCondition {
        ferrum_runtime::CapacityWaitCondition::from_observation(
            43,
            vec![ferrum_runtime::CapacityAvailabilityEpoch::new(
                ferrum_runtime::CapacityAvailabilitySource::Domain(
                    ferrum_runtime::CapacityDomainId::new(1).unwrap(),
                ),
                self.release_epoch
                    .load(Ordering::Acquire)
                    .checked_add(self.capacity_epoch.load(Ordering::Acquire))
                    .and_then(|epoch| epoch.checked_add(1))
                    .unwrap(),
            )
            .unwrap()],
        )
        .unwrap()
    }
}

#[async_trait::async_trait]
impl ModelExecutor for PlanRuntimeMaintenanceTestExecutor {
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
    fn info(&self) -> &ferrum_types::ModelInfo {
        self.inner.info()
    }

    fn execution_planning_model(&self) -> ExecutionPlanningModel {
        ExecutionPlanningModel::CompiledPlan
    }

    fn plan_runtime_resource_snapshot(&self) -> Result<Option<PlanRuntimeResourceSnapshot>> {
        PlanRuntimeResourceSnapshot::new(1_000, 900, 700, 700, 400, 300, 200, 0, 0).map(Some)
    }

    fn execution_capacity_epochs(&self) -> Result<Option<ExecutorAdmissionEpochs>> {
        Ok(Some(self.epochs()))
    }

    fn write_execution_capacity_snapshot(
        &self,
        availability: &mut Vec<ferrum_runtime::CapacityAvailabilityEpoch>,
    ) -> Result<Option<ExecutorAdmissionEpochs>> {
        availability.clear();
        availability.extend_from_slice(self.wait_condition().observed());
        Ok(Some(self.epochs()))
    }

    fn register_execution_capacity_waiter(
        &self,
        observed: &ferrum_runtime::CapacityWaitCondition,
    ) -> Result<Option<ExecutorCapacityWaitRegistration>> {
        if observed.coordinator_id().get() != 43 {
            return Err(FerrumError::internal(
                "test capacity waiter received a foreign coordinator",
            ));
        }
        let expected_source = ferrum_runtime::CapacityAvailabilitySource::Domain(
            ferrum_runtime::CapacityDomainId::new(1).unwrap(),
        );
        if observed
            .observed()
            .iter()
            .any(|entry| entry.source() != expected_source)
        {
            return Err(FerrumError::internal(
                "test capacity waiter received an unknown source",
            ));
        }
        let observed_generation = observed
            .observed()
            .iter()
            .map(|entry| entry.epoch())
            .min()
            .expect("capacity wait conditions are non-empty");
        let capacity_epoch = self.capacity_epoch.load(Ordering::Acquire);
        let mut signal = self.capacity_signal.subscribe();
        self.capacity_wait_registrations
            .fetch_add(1, Ordering::Relaxed);
        Ok(Some(ExecutorCapacityWaitRegistration::new(async move {
            loop {
                let release_epoch = *signal.borrow_and_update();
                let current_generation = release_epoch
                    .checked_add(capacity_epoch)
                    .and_then(|generation| generation.checked_add(1))
                    .ok_or_else(|| FerrumError::internal("test capacity generation overflowed"))?;
                if current_generation > observed_generation {
                    return Ok(ExecutorAdmissionEpochs::new(
                        std::num::NonZeroU64::new(43).unwrap(),
                        release_epoch,
                        capacity_epoch,
                    ));
                }
                signal.changed().await.map_err(|_| {
                    FerrumError::internal("test capacity signal closed while waiting")
                })?;
            }
        })))
    }

    fn try_admit_prefill(
        &self,
        input: ExecutorPrefillAdmission<'_>,
    ) -> Result<ExecutorPrefillAdmissionDecision> {
        self.admission_probes.fetch_add(1, Ordering::Relaxed);
        let inserted = self
            .retained
            .lock()
            .expect("retained admission mutex poisoned")
            .insert(input.request_id.clone());
        if !inserted {
            return Err(FerrumError::already_exists("duplicate test admission"));
        }
        if self.capacity_epoch.load(Ordering::Acquire) == 0
            && !(self.maintenance_behavior == TestMaintenanceBehavior::WaitForRelease
                && self.release_epoch.load(Ordering::Acquire) > 0)
            && !(self.maintenance_behavior == TestMaintenanceBehavior::RetryAdmission
                && self.maintenance_calls.load(Ordering::Acquire) > 0)
        {
            self.call_order
                .lock()
                .expect("call order mutex poisoned")
                .push("defer");
            return Ok(ExecutorPrefillAdmissionDecision::MaintenanceDeferred(
                ExecutorPrefillMaintenanceDeferral::new(
                    input.request_id.clone(),
                    self.epochs(),
                    self.wait_condition(),
                    ExecutorPrefillMaintenanceStage::LogicalCapacity,
                    vec![ExecutorPrefillMaintenanceBlocker::Capacity {
                        domain_id: Some(1),
                        kind: ferrum_runtime::CapacityShortfallKind::BackingGrowthRequired,
                        requested: 4096,
                        available: 0,
                        current_total: 0,
                        maximum_total: 4096,
                    }],
                )?,
            ));
        }
        self.call_order
            .lock()
            .expect("call order mutex poisoned")
            .push("admit");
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
        self.call_order
            .lock()
            .expect("call order mutex poisoned")
            .push("maintain");
        match self.maintenance_behavior {
            TestMaintenanceBehavior::Advance => {
                self.capacity_epoch.store(1, Ordering::Release);
                Ok(ExecutorPrefillMaintenanceOutcome::Maintained {
                    current: self.epochs(),
                    pools_grown: 1,
                    allocated_bytes: 4096,
                    pools_reclaimed: 0,
                    chunks_reclaimed: 0,
                    reclaimed_bytes: 0,
                    rebalance: None,
                })
            }
            TestMaintenanceBehavior::WaitForRelease => {
                Ok(ExecutorPrefillMaintenanceOutcome::WaitForRelease {
                    current: self.epochs(),
                    wait_condition: self.wait_condition(),
                    pressure: ferrum_runtime::DeviceCapacityPressure::new(
                        ferrum_runtime::DeviceCapacityPressureScope::PlanBudget,
                        "device.test-capacity-pressure".to_owned(),
                        4096,
                        4096,
                        4096,
                        4096,
                        4096,
                    )
                    .unwrap()
                    .into(),
                })
            }
            TestMaintenanceBehavior::RetryAdmission => {
                Ok(ExecutorPrefillMaintenanceOutcome::RetryAdmission {
                    current: self.epochs(),
                })
            }
            TestMaintenanceBehavior::IncoherentRebalance => {
                self.capacity_epoch.store(1, Ordering::Release);
                Ok(ExecutorPrefillMaintenanceOutcome::Maintained {
                    current: self.epochs(),
                    pools_grown: 1,
                    allocated_bytes: 4096,
                    pools_reclaimed: 1,
                    chunks_reclaimed: 1,
                    reclaimed_bytes: 4096,
                    rebalance: None,
                })
            }
            TestMaintenanceBehavior::Fail => {
                Err(FerrumError::backend("synthetic backing allocation failure"))
            }
        }
    }

    fn capabilities(&self) -> ExecutorCapabilities {
        self.inner.capabilities()
    }

    fn status(&self) -> ExecutorStatus {
        self.inner.status()
    }
}

impl PlanRuntimeMaintenanceObservation {
    pub(super) fn publish_release(&self) {
        let release_epoch = self.release_epoch.fetch_add(1, Ordering::AcqRel) + 1;
        self.capacity_signal.send_replace(release_epoch);
    }
}
