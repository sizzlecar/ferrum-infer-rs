use super::*;

#[derive(Clone, Copy)]
pub(super) enum PlanRuntimeBatchDecodeBehavior {
    Exact,
    DeferUntilPeerCacheRelease,
    DeferThenPreemptionFails,
}

pub(super) struct PlanRuntimeBatchDecodeTestExecutor {
    tokens: Arc<ControlledTokenState>,
    inner: MockModelExecutor,
    pub(super) behavior: PlanRuntimeBatchDecodeBehavior,
    capacity_stage: ExecutorExecutionCapacityStage,
    capacity_stage_after_first_call: Option<ExecutorExecutionCapacityStage>,
    observation: Arc<PlanRuntimeBatchDecodeObservation>,
}

pub(super) struct PlanRuntimeBatchDecodeObservation {
    pub(super) tokens: ControlledTokenObservation,
    pub(super) decode_calls: AtomicU64,
    pub(super) batch_decode_calls: AtomicU64,
    pub(super) released_cache_count: AtomicU64,
    pub(super) mixed_behavior: std::sync::Mutex<Option<mixed_batch_tests::MixedBehavior>>,
    pub(super) mixed_calls: AtomicU64,
}

impl std::ops::Deref for PlanRuntimeBatchDecodeTestExecutor {
    type Target = PlanRuntimeBatchDecodeObservation;
    fn deref(&self) -> &Self::Target {
        &self.observation
    }
}

impl ObservedTestExecutor for PlanRuntimeBatchDecodeTestExecutor {
    type Observation = PlanRuntimeBatchDecodeObservation;
    fn observer(&self) -> Arc<Self::Observation> {
        Arc::clone(&self.observation)
    }
    fn retire_fixture(&mut self) -> Result<()> {
        controlled_token_fixture::shutdown(self, &self.tokens)?;
        Ok(())
    }
}

impl PlanRuntimeBatchDecodeTestExecutor {
    pub(super) fn with_capacity_stage_transition(
        behavior: PlanRuntimeBatchDecodeBehavior,
        capacity_stage: ExecutorExecutionCapacityStage,
        capacity_stage_after_first_call: Option<ExecutorExecutionCapacityStage>,
    ) -> Self {
        let tokens = Arc::new(ControlledTokenState::default());
        Self {
            tokens: Arc::clone(&tokens),
            inner: MockModelExecutor::instant(64),
            behavior,
            capacity_stage,
            capacity_stage_after_first_call,
            observation: Arc::new(PlanRuntimeBatchDecodeObservation {
                tokens: ControlledTokenObservation(Arc::downgrade(&tokens)),
                decode_calls: AtomicU64::new(0),
                batch_decode_calls: AtomicU64::new(0),
                released_cache_count: AtomicU64::new(0),
                mixed_behavior: std::sync::Mutex::new(None),
                mixed_calls: AtomicU64::new(0),
            }),
        }
    }

    pub(super) fn capacity_stage_for_call(
        &self,
        call_index: u64,
    ) -> ExecutorExecutionCapacityStage {
        if call_index > 0 {
            self.capacity_stage_after_first_call
                .unwrap_or(self.capacity_stage)
        } else {
            self.capacity_stage
        }
    }
}

#[async_trait::async_trait]
impl ModelExecutor for PlanRuntimeBatchDecodeTestExecutor {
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
        if matches!(
            *self.mixed_behavior.lock().unwrap(),
            Some(mixed_batch_tests::MixedBehavior::ExecutorError)
        ) && work
            .iter()
            .any(|input| matches!(input.work(), TokenWork::Prefill(_)))
            && work
                .iter()
                .any(|input| matches!(input.work(), TokenWork::Decode { .. }))
        {
            self.mixed_calls.fetch_add(1, Ordering::Relaxed);
            return Err(FerrumError::backend(
                "injected executor error without a participant ledger",
            ));
        }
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
        if matches!(
            self.behavior,
            PlanRuntimeBatchDecodeBehavior::DeferThenPreemptionFails
        ) {
            return Err(FerrumError::internal(
                "synthetic request-scoped close failure",
            ));
        }
        controlled_token_fixture::cancel(self, &self.tokens, sequence)
    }
    fn write_token_capacity_release_sources(
        &self,
        sequence: &ExecutorSequence,
        sources: &mut Vec<ferrum_runtime::CapacityAvailabilitySource>,
    ) -> Result<bool> {
        controlled_token_fixture::release_sources(self, &self.tokens, sequence, sources)
    }

    fn try_admit_prefill(
        &self,
        input: ExecutorPrefillAdmission<'_>,
    ) -> Result<ExecutorPrefillAdmissionDecision> {
        input.validate()?;
        Ok(ExecutorPrefillAdmissionDecision::Admitted(
            ExecutorPrefillAdmissionReceipt {
                request_id: input.request_id.clone(),
            },
        ))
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
        Ok(Some(ExecutorAdmissionEpochs::new(
            std::num::NonZeroU64::new(47).unwrap(),
            self.released_cache_count.load(Ordering::Acquire),
            0,
        )))
    }

    fn write_execution_capacity_snapshot(
        &self,
        availability: &mut Vec<ferrum_runtime::CapacityAvailabilityEpoch>,
    ) -> Result<Option<ExecutorAdmissionEpochs>> {
        availability.clear();
        availability.push(
            ferrum_runtime::CapacityAvailabilityEpoch::new(
                ferrum_runtime::CapacityAvailabilitySource::ActiveSequenceSlots,
                self.released_cache_count.load(Ordering::Acquire) + 1,
            )
            .map_err(|error| FerrumError::internal(error.to_string()))?,
        );
        self.execution_capacity_epochs()
    }

    fn write_execution_capacity_release_sources(
        &self,
        _preemption: &ExecutorExecutionCapacityPreemption,
        sources: &mut Vec<ferrum_runtime::CapacityAvailabilitySource>,
    ) -> Result<bool> {
        sources.clear();
        sources.push(ferrum_runtime::CapacityAvailabilitySource::ActiveSequenceSlots);
        Ok(true)
    }

    fn capabilities(&self) -> ExecutorCapabilities {
        self.inner.capabilities()
    }

    fn status(&self) -> ExecutorStatus {
        self.inner.status()
    }
}

impl PlanRuntimeBatchDecodeObservation {
    pub(super) fn token_frontier_for_request(
        &self,
        request: &RequestId,
    ) -> Option<ExecutionFrontier> {
        self.tokens.frontier_for_request(request)
    }
}
