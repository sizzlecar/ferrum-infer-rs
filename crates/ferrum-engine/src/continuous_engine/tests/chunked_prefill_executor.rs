use super::*;

pub(super) struct PlanRuntimeChunkedPrefillTestExecutor {
    tokens: Arc<ControlledTokenState>,
    inner: MockModelExecutor,
    pub(super) prefix_restore: Option<Arc<prefix_restore_tests::RestoreState>>,
    pub(super) prefix_retry: Option<Arc<prefix_restore_deferred_tests::RestoreState>>,
    pub(super) rendezvous: Option<Arc<prefix_rendezvous_tests::CaptureState>>,
    pub(super) prompt_tail_reserve: Option<usize>,
    pub(super) releases_sequence_capacity: bool,
    observation: Arc<PlanRuntimeChunkedPrefillObservation>,
}

pub(super) struct PlanRuntimeChunkedPrefillObservation {
    pub(super) tokens: ControlledTokenObservation,
    pub(super) retained: std::sync::Mutex<HashSet<RequestId>>,
    pub(super) attempted_chunks: std::sync::Mutex<Vec<PrefillChunk>>,
    pub(super) completed_chunks: AtomicU64,
    pub(super) defer_next_prefill: AtomicBool,
    pub(super) narrow_next_prefill: AtomicBool,
    pub(super) release_epoch: Arc<AtomicU64>,
    pub(super) capacity_wait_registrations: AtomicU64,
    capacity_signal: tokio::sync::watch::Sender<u64>,
    pub(super) tail_batch_prefill_calls: AtomicU64,
    pub(super) shape_policy_reads: AtomicU64,
}

impl std::ops::Deref for PlanRuntimeChunkedPrefillTestExecutor {
    type Target = PlanRuntimeChunkedPrefillObservation;
    fn deref(&self) -> &Self::Target {
        &self.observation
    }
}

impl ObservedTestExecutor for PlanRuntimeChunkedPrefillTestExecutor {
    type Observation = PlanRuntimeChunkedPrefillObservation;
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

impl PlanRuntimeChunkedPrefillTestExecutor {
    const COORDINATOR_ID: u64 = 61;

    pub(super) fn new(defer_first_prefill: bool) -> Self {
        let (capacity_signal, _) = tokio::sync::watch::channel(0);
        let tokens = Arc::new(ControlledTokenState::default());
        Self {
            tokens: Arc::clone(&tokens),
            inner: MockModelExecutor::instant(128),
            prefix_restore: None,
            prefix_retry: None,
            rendezvous: None,
            prompt_tail_reserve: None,
            releases_sequence_capacity: false,
            observation: Arc::new(PlanRuntimeChunkedPrefillObservation {
                tokens: ControlledTokenObservation(Arc::downgrade(&tokens)),
                retained: std::sync::Mutex::new(HashSet::new()),
                attempted_chunks: std::sync::Mutex::new(Vec::new()),
                completed_chunks: AtomicU64::new(0),
                defer_next_prefill: AtomicBool::new(defer_first_prefill),
                narrow_next_prefill: AtomicBool::new(false),
                release_epoch: Arc::new(AtomicU64::new(0)),
                capacity_wait_registrations: AtomicU64::new(0),
                capacity_signal,
                tail_batch_prefill_calls: AtomicU64::new(0),
                shape_policy_reads: AtomicU64::new(0),
            }),
        }
    }

    pub(super) fn new_with_partial_first_prefill() -> Self {
        let executor = Self::new(false);
        executor.narrow_next_prefill.store(true, Ordering::Release);
        executor
    }

    pub(super) fn epochs(&self) -> ExecutorAdmissionEpochs {
        ExecutorAdmissionEpochs::new(
            std::num::NonZeroU64::new(Self::COORDINATOR_ID).unwrap(),
            self.release_epoch.load(Ordering::Acquire),
            0,
        )
    }

    fn availability(&self) -> ferrum_runtime::CapacityAvailabilityEpoch {
        ferrum_runtime::CapacityAvailabilityEpoch::new(
            ferrum_runtime::CapacityAvailabilitySource::ActiveSequenceSlots,
            self.release_epoch.load(Ordering::Acquire) + 1,
        )
        .unwrap()
    }

    pub(super) fn wait_condition(&self) -> ferrum_runtime::CapacityWaitCondition {
        ferrum_runtime::CapacityWaitCondition::from_observation(
            Self::COORDINATOR_ID,
            vec![self.availability()],
        )
        .unwrap()
    }
}

#[async_trait::async_trait]
impl ModelExecutor for PlanRuntimeChunkedPrefillTestExecutor {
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
    fn prefill_shape_policy(&self) -> ferrum_execution::model_executor::PrefillShapePolicy {
        use ferrum_execution::model_executor::PrefillShapePolicy;
        self.shape_policy_reads.fetch_add(1, Ordering::Relaxed);
        let Some(reserve) = self.prompt_tail_reserve else {
            return PrefillShapePolicy::Identity;
        };
        PrefillShapePolicy::PromptTail(
            ferrum_runtime::CheckpointBoundaryConstraint::new(
                ferrum_runtime::CheckpointTokenSpanConstraint::any_positive(),
                ferrum_runtime::CheckpointTokenSpanConstraint::new(
                    std::num::NonZeroU64::new(reserve as u64).unwrap(),
                    std::num::NonZeroU64::MIN,
                )
                .unwrap(),
            )
            .unwrap(),
        )
    }

    fn info(&self) -> &ferrum_types::ModelInfo {
        self.inner.info()
    }

    fn execution_planning_model(&self) -> ExecutionPlanningModel {
        ExecutionPlanningModel::CompiledPlan
    }

    fn supports_plan_runtime_prefix_restore(&self) -> bool {
        self.prefix_restore.is_some() || self.prefix_retry.is_some() || self.rendezvous.is_some()
    }

    fn plan_prefix_capture_boundary(
        &self,
        input: ferrum_execution::model_executor::PrefixCaptureBoundary<'_>,
    ) -> Option<ferrum_execution::model_executor::PrefixCapturePlan> {
        self.rendezvous.as_ref()?.boundary(input)
    }

    fn retain_prefix_capture_interest(
        &self,
        input: ferrum_execution::model_executor::PrefixCaptureRequest<'_>,
    ) -> Result<Option<Arc<dyn ferrum_execution::model_executor::PrefixCaptureLease>>> {
        assert!(self
            .retained
            .lock()
            .unwrap()
            .contains(input.source_request_id));
        Ok(self.rendezvous.as_ref().and_then(|state| {
            state.arm(
                input,
                Arc::clone(&self.release_epoch),
                self.capacity_signal.clone(),
            )
        }))
    }

    async fn try_restore_plan_runtime_prefix(
        &self,
        input: ferrum_execution::model_executor::PlanRuntimePrefixRestoreInput<'_>,
    ) -> Result<ferrum_execution::model_executor::PlanRuntimePrefixRestoreOutcome> {
        assert!(self.retained.lock().unwrap().contains(input.request_id));
        if let Some(state) = &self.prefix_retry {
            return state.restore(
                input,
                self.tokens.clone(),
                self.epochs(),
                self.wait_condition(),
            );
        }
        if let Some(state) = &self.rendezvous {
            return state.restore(input, self.tokens.clone());
        }
        self.prefix_restore
            .as_ref()
            .unwrap()
            .restore(input, self.tokens.clone())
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
        availability.push(self.availability());
        Ok(Some(self.epochs()))
    }

    fn write_execution_capacity_release_sources(
        &self,
        preemption: &ExecutorExecutionCapacityPreemption,
        sources: &mut Vec<ferrum_runtime::CapacityAvailabilitySource>,
    ) -> Result<bool> {
        sources.clear();
        if self.releases_sequence_capacity
            || self
                .prefix_retry
                .as_ref()
                .is_some_and(|state| state.release_capable(preemption.request_id()))
        {
            sources.push(ferrum_runtime::CapacityAvailabilitySource::ActiveSequenceSlots);
            return Ok(true);
        }
        Ok(false)
    }

    fn register_execution_capacity_waiter(
        &self,
        observed: &ferrum_runtime::CapacityWaitCondition,
    ) -> Result<Option<ExecutorCapacityWaitRegistration>> {
        if observed.coordinator_id().get() != Self::COORDINATOR_ID {
            return Err(FerrumError::internal(
                "chunked prefill test received a foreign coordinator",
            ));
        }
        let observed_epoch = observed
            .observed()
            .first()
            .ok_or_else(|| FerrumError::internal("chunked prefill wait has no source"))?
            .epoch();
        let mut signal = self.capacity_signal.subscribe();
        self.capacity_wait_registrations
            .fetch_add(1, Ordering::Relaxed);
        Ok(Some(ExecutorCapacityWaitRegistration::new(async move {
            loop {
                let release_epoch = *signal.borrow_and_update();
                if release_epoch + 1 > observed_epoch {
                    return Ok(ExecutorAdmissionEpochs::new(
                        std::num::NonZeroU64::new(Self::COORDINATOR_ID).unwrap(),
                        release_epoch,
                        0,
                    ));
                }
                signal.changed().await.map_err(|_| {
                    FerrumError::internal("chunked prefill capacity signal closed while waiting")
                })?;
            }
        })))
    }

    fn try_admit_prefill(
        &self,
        input: ExecutorPrefillAdmission<'_>,
    ) -> Result<ExecutorPrefillAdmissionDecision> {
        let inserted = self
            .retained
            .lock()
            .expect("chunked prefill retained mutex poisoned")
            .insert(input.request_id.clone());
        if !inserted {
            return Err(FerrumError::already_exists(
                "duplicate chunked prefill test admission",
            ));
        }
        if let Some(state) = &self.rendezvous {
            if state.defer_admission_once() {
                return Ok(ExecutorPrefillAdmissionDecision::MaintenanceDeferred(
                    ExecutorPrefillMaintenanceDeferral::new(
                        input.request_id.clone(),
                        self.epochs(),
                        self.wait_condition(),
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
            state.admitted(input.request_id);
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
            .expect("chunked prefill retained mutex poisoned")
            .remove(request_id)
    }

    fn maintain_prefill_backing(
        &self,
        request_id: &RequestId,
    ) -> Result<ExecutorPrefillMaintenanceOutcome> {
        let state = self
            .rendezvous
            .as_ref()
            .ok_or_else(|| FerrumError::unsupported("no fixture maintenance"))?;
        assert!(self.retained.lock().unwrap().remove(request_id));
        state.maintained(request_id);
        if state.wait_for_release.load(Ordering::Acquire) && state.has_ready_capture() {
            return Ok(ExecutorPrefillMaintenanceOutcome::WaitForRelease {
                current: self.epochs(),
                wait_condition: self.wait_condition(),
                pressure: ferrum_runtime::DeviceCapacityPressure::new(
                    ferrum_runtime::DeviceCapacityPressureScope::PlanBudget,
                    "device.prefix-fixture".to_owned(),
                    4096,
                    4096,
                    4096,
                    4096,
                    4096,
                )
                .unwrap()
                .into(),
            });
        }
        self.publish_release();
        Ok(ExecutorPrefillMaintenanceOutcome::RetryAdmission {
            current: self.epochs(),
        })
    }

    fn capabilities(&self) -> ExecutorCapabilities {
        self.inner.capabilities()
    }

    fn status(&self) -> ExecutorStatus {
        self.inner.status()
    }
}

impl PlanRuntimeChunkedPrefillObservation {
    pub(super) fn publish_release(&self) {
        let epoch = self.release_epoch.fetch_add(1, Ordering::AcqRel) + 1;
        self.capacity_signal.send_replace(epoch);
    }
}
