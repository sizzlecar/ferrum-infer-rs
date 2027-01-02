//! Shared production executor for immutable model programs.
//!
//! Model families provide semantics and weights; backend compositions provide
//! typed operation providers and a device runtime. This executor owns the
//! remaining product lifecycle: compile once, initialize once, dynamically
//! admit exact live work, submit immutable-plan waves, and retire resources
//! only after a terminal fence.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::model_executor::{
    AttentionType, ExecutionPlanningModel, ExecutorAdmissionEpochs, ExecutorCapabilities,
    ExecutorCapacityWaitRegistration, ExecutorExecutionCapacityDeferral,
    ExecutorExecutionCapacityPreemption, ExecutorExecutionCapacityPreemptionAuthority,
    ExecutorExecutionCapacityPreemptionReceipt, ExecutorExecutionCapacityStage,
    ExecutorExecutionDeferral, ExecutorMemoryUsage, ExecutorPrefillAdmission,
    ExecutorPrefillAdmissionDecision, ExecutorPrefillAdmissionReceipt,
    ExecutorPrefillMaintenanceDeferral, ExecutorPrefillMaintenanceOutcome, ExecutorRequestOrigin,
    ExecutorRequestStateDeferral, ExecutorSamplingOutput, ExecutorSequenceCompletion,
    ExecutorState, ExecutorStatus, LogitsReturnPolicy, MemoryRequirements,
    PlanRuntimePrefixRestoreDeferral, PlanRuntimePrefixRestoreInput,
    PlanRuntimePrefixRestoreOutcome, PlanRuntimePrefixRestoreOutput, PlanRuntimeResourceSnapshot,
    PrefillChunk, PrefixCaptureBoundary, PrefixCaptureLease, PrefixCapturePlan,
    PrefixCaptureRequest, TypedSequenceStateMemory,
};
use crate::prepared_model::PreparedExecutionInput;
use crate::token_execution::{
    ExecutedTokenWork, ExecutionAdmission, ExecutionBatchOutcome, ExecutionFrontier,
    ExecutionInterruptionCause, ExecutionRecoveryKey, ExecutionWork, ExecutorSequence,
    ExecutorSequenceIssuer, TokenAdmissionOutcome, TokenWork,
};
use crate::{ModelExecutor, ProductExecutionEventSink};
use ferrum_runtime::*;
use ferrum_types::{
    AttentionExecutionPolicy, EngineConfig, ExecutorAdmissionLimits, FerrumError,
    InvocationPreparationStrategy, ModelInfo, ObservabilityProfileDetail, ProfileEntrypoint,
    RequestId, Result, ReusableExecutionCaptureConfig, ReusableExecutionPreparationMode,
    SamplingReadbackMode, SchedulingPolicy, SequenceFitPolicy, TokenId, VNextDiagnosticFault,
    MAXIMUM_REUSABLE_EXECUTION_STARTUP_CAPTURE_WIDTH,
};
use parking_lot::{Mutex, RwLock};
use serde::Serialize;
use tokio::sync::Mutex as AsyncMutex;

mod capacity;
mod dispatch;
mod journal;
mod language_io;
mod metrics;
mod policy;
mod product_output;
mod sequence_registry;
mod startup;
mod token_mask;
mod wave;

#[cfg(any(test, feature = "test-support"))]
use self::startup::{reusable_executable_inventory_matches, VNextStartupSequenceGuard};
use self::{
    capacity::{VNextExecutionCapacityDecision, VNextExecutionMaintenanceSource},
    dispatch::DispatchOutcome,
    journal::VNextExecutionJournal,
    language_io::{is_language_token_embedding_operation, VNextIoBinding, VNextLanguageIoIds},
    metrics::{
        VNextExecutorMetrics, VNextReusableExecutionCatalogMissKey,
        VNextReusableExecutionCatalogMissReason, VNextWaveTimingSink,
    },
    policy::VNextReusableExecutionCaptureResolution,
    product_output::{
        apply_teacher_forced_decision, decode_selected_token, nonterminal_completion_message,
        padded_repetition_token_id_bytes, product_output_mode_for_roles, product_repetition_input,
        VNextParticipantOutputRole, VNextProductOutputMode, VNextTerminalReadbacks,
    },
    sequence_registry::{
        PendingPrefillMaintenance, VNextPrefillExecutionGuard, VNextPrefillSlot,
        VNextPrefillSlotState, VNextSequenceRegistry,
    },
    startup::{
        VNextReusableExecutionDescriptor, VNextReusableExecutionStartupPlan,
        VNextReusableExecutionStartupReport, VNextStartupPreparationState,
    },
    token_mask::{
        VNextProductTokenMaskContent, VNextProductTokenMaskResidency,
        VNextProductTokenMaskResidencyTransaction, VNextProductTokenMaskSubmissionPlan,
    },
};
#[cfg(test)]
use self::{
    dispatch::{
        reusable_catalog_lookup_allowed, reusable_program_identity_required,
        submission_execution_policy_for_timing, submission_execution_policy_for_wave,
    },
    journal::{bounded_wall_anchor, journal_clock_anchor_required},
    language_io::is_language_masked_argmax_operation,
    metrics::{
        VNextDeviceTimingMetrics, VNextPhysicalSpanTimingMetrics, VNextPreparedWaveTopologyMetrics,
        VNextReusableExecutionCatalogMissLedger, VNextReusableExecutionMetrics,
        VNextWaveTimingMetrics, MAX_REUSABLE_EXECUTION_CATALOG_MISS_KEYS,
    },
    policy::{
        budget_reusable_decode_seed_prefill, resolve_reusable_capture_admission,
        resolve_reusable_execution_policy, resolve_runtime_attention_authority,
        resolved_sequence_fit_policy,
    },
    startup::{
        reusable_execution_program_catalog_is_usable, reusable_execution_requires_eager_fallback,
        reusable_startup_case_budget_violation,
    },
    token_mask::{
        normalized_product_token_mask, VNextProductTokenMaskSlotIdentity,
        VNextProductTokenMaskSlotTarget,
    },
};
pub use policy::ProgramExecutorConfig;

mod checkpoint;
mod completion_worker;
mod pool_preparation;
mod retained_output_capture;
mod timing;

use self::{
    checkpoint::{
        VNextCheckpointArtifactRecord, VNextCheckpointCapture, VNextCheckpointClaim,
        VNextCheckpointProductOutputMode, VNextCheckpointProductOutputRecord,
        VNextCheckpointSelection, VNextTeacherForcedDecision,
    },
    completion_worker::{VNextCompletionTaskKind, VNextCompletionWorker},
    timing::{
        log_static_initialization_receipt, AtomicDurationMetrics, DevicePreparationTimingMetrics,
        StartupPhaseTimer,
    },
};

mod backing_maintenance;
mod causal_inputs;
mod composition;
pub use causal_inputs::{
    CausalInputSchema, CausalInputSegment, CausalRequestInputs, CausalTokenInput,
    CausalTokenInputSpec, CausalTokenInputStorage,
};
mod determinism;
mod input_uploads;
mod token_history_inputs;
use token_history_inputs::BoundTokenHistoryInput;
pub use token_history_inputs::{TokenHistoryInput, TokenHistoryRows};
mod managed_io;
use managed_io::{ManagedCausalIo, ManagedWaveIo};
pub use managed_io::{
    ManagedCausalIoProfile, ManagedCausalIoRequirements, ManagedCausalIoWork, ManagedCausalReadback,
};
mod invocation_preparation;
mod resident_decode;
use composition::StaticInstallation;
pub use composition::{
    CausalAcceptedOutput, CausalCommittedWave, CausalComputedWave, CausalProgramSession,
    CausalTailTwoOutput, CausalVerifiedDraftOutput, CausalWaveFailure, CompiledCausalProgram,
    CompiledProgram, ProgramCompilationError, ProgramPreflight, ProgramSharedWeightsReceipt,
    RuntimeComposition, SharedProgramWeights, SharedProgramWeightsCloseOutcome,
};
use resident_decode::{
    PreparedDispatch, PreparedDispatchResult, PreparedRetirement, ResidentCache, ResidentMetrics,
};
mod prefix_cache;
mod program_binding_upload;
mod request;
mod reusable_catalog;
mod reusable_cold_path;
mod sampling_readback;
mod sequence_settlement;
mod shutdown;
mod terminal_facts;
use sequence_settlement::{PreparedWaveGuard, RetiredWave, SequenceSettlement, WaveFailure};
use terminal_facts::PendingSubmissionObservation;
mod state_memory;
#[cfg(any(test, feature = "test-support"))]
pub mod test_support;
mod token_execution;
pub use determinism::{
    DeterminismExecutionMode, DeterminismExecutionSpec, DeterminismInitialState,
    DeterminismParticipantSpec, DeterminismPhase, DeterminismWorkspacePoison,
    MAX_DETERMINISM_PARTICIPANTS,
};
use request::{terminalize_unsubmitted_session, VNextRequestRoot};
use retained_output_capture::RetainedOutputCapture;
use sampling_readback::ProductReadbackModes;

const POLICY_ID: &str = "policy.ferrum.product.vnext.default";
const POLICY_VERSION: ContractVersion = ContractVersion::new(3, 0);
const UNIFORM_QUERY_REUSABLE_CLASS: &str = "execution.uniform-query-token";
const PACKED_TOKEN_REUSABLE_CLASS: &str = "execution.single-sequence-packed-token";
const DEFAULT_STATIC_STAGING_BYTES: u64 = 64 * 1024 * 1024;
const DEFAULT_STATIC_COMMANDS_PER_BATCH: usize = 64;
const DEFAULT_CANCELLATION_CHECK_INTERVAL_STEPS: u32 = 1;
const MAX_DEFINITELY_NOT_SUBMITTED_RETRIES: u32 = 1;
const MAX_BACKING_MAINTENANCE_ATTEMPTS: u32 = 2;
const MAX_EXTENSION_RECHECKS: u32 = 2;
const MAX_PROFILED_REUSABLE_EXECUTABLES: usize = 256;
const MAX_PRODUCT_TOKEN_MASK_SLOT_CACHE_ENTRIES: usize = 1_024;
const REUSABLE_EXECUTION_WARMUP_PASSES: u32 = 1;
const REUSABLE_EXECUTION_CAPTURE_PASSES: u32 = 1;
const REUSABLE_EXECUTION_REPLAY_VALIDATION_PASSES: u32 = 1;
type VNextDriver<R> = RuntimeResourceDriver<R>;

struct VNextReusableExecutionCatalog {
    lane_epoch: u64,
    programs: BTreeMap<DeviceReusableExecutionProgramId, DeviceReusableExecutionProgram>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VNextExecutionWaveKind {
    Prefill,
    Decode,
    Mixed,
}

impl VNextExecutionWaveKind {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Decode => "decode",
            Self::Mixed => "mixed",
        }
    }

    const fn reusable_execution_class(self) -> &'static str {
        match self {
            Self::Prefill | Self::Mixed => PACKED_TOKEN_REUSABLE_CLASS,
            Self::Decode => UNIFORM_QUERY_REUSABLE_CLASS,
        }
    }
}

fn reported_allocated_bytes(budget_claimed_bytes: Option<u64>, static_bytes: u64) -> u64 {
    budget_claimed_bytes.unwrap_or(static_bytes)
}

struct VNextSequence<R: DeviceRuntime> {
    causal_inputs: Option<Arc<CausalRequestInputs>>,
    token_identity: ExecutorSequence,
    token_recovery_key: ExecutionRecoveryKey,
    token_issuer: ExecutorSequenceIssuer,
    prefix_capture_interests:
        Mutex<Vec<std::sync::Weak<prefix_cache::rendezvous::NativePrefixCapture<R>>>>,
    cache_id: String,
    request: Arc<VNextRequestRoot<R>>,
    session: Arc<SequenceSession<R>>,
    active_binding: Arc<TrustedActiveSequenceBinding>,
    request_origin: ExecutorRequestOrigin,
    tokens: Mutex<Vec<u32>>,
    maximum_tokens: usize,
    active: AtomicBool,
    settlement: Mutex<SequenceSettlement<R>>,
    recovery_wake: Arc<completion_worker::VNextRecoveryWake>,
    operation: AsyncMutex<()>,
    events: Option<Mutex<VNextExecutionJournal>>,
    product_prompt_tokens: u64,
    replayed_output_tokens: u64,
    prefill_tokens_processed: AtomicUsize,
}

struct PreparedVNextPrefill<R: DeviceRuntime> {
    retirement: PreparedRetirement<R>,
    dispatch: PreparedDispatch<R>,
}

struct VNextExecutionParticipant<'a, R: DeviceRuntime> {
    sequence: &'a Arc<VNextSequence<R>>,
    tokens: &'a [u32],
    span: &'a TokenSpanWork,
    output_role: &'a VNextParticipantOutputRole,
}

fn validate_sequence_completion_accounting(
    request_id: &RequestId,
    product_prompt_tokens: u64,
    replayed_output_tokens: u64,
    completion: &ExecutorSequenceCompletion,
) -> Result<()> {
    if completion.request_id() != request_id {
        return Err(FerrumError::request_validation(format!(
            "vNext completion request `{}` differs from cache owner `{request_id}`",
            completion.request_id()
        )));
    }
    if completion.input_tokens() != product_prompt_tokens {
        return Err(FerrumError::request_validation(format!(
            "vNext completion input count {} differs from admitted product prompt count {product_prompt_tokens}",
            completion.input_tokens()
        )));
    }
    if completion.output_tokens() < replayed_output_tokens {
        return Err(FerrumError::request_validation(format!(
            "vNext completion output count {} precedes recompute baseline {replayed_output_tokens}",
            completion.output_tokens()
        )));
    }
    Ok(())
}

/// Own cancellation while the registry retains this closing incarnation.
/// Other already-admitted callers can still hold Arcs, so the sequence's final
/// Drop cannot be relied upon to cancel an abandoned completion future.
struct PendingSequenceCompletion<'a, R: DeviceRuntime> {
    sequence: &'a VNextSequence<R>,
    operation: Option<tokio::sync::MutexGuard<'a, ()>>,
    completed: bool,
}

impl<R: DeviceRuntime> Drop for PendingSequenceCompletion<'_, R> {
    fn drop(&mut self) {
        if !self.completed {
            // Cancel before the operation guard is released. An already-owned
            // decode caller must see an inactive sequence when it next enters.
            self.sequence.abort();
        }
    }
}

impl<R: DeviceRuntime> VNextSequence<R> {
    fn request_id(&self) -> &RequestId {
        self.request.product_request_id()
    }

    fn preempt_for_recompute(&self) -> Result<()> {
        if !self.active.load(Ordering::Acquire) {
            return Err(FerrumError::already_exists(format!(
                "vNext request `{}` is already terminal",
                self.request_id()
            )));
        }
        let receipt = self
            .session
            .try_abort_if_quiescent()
            .map_err(|error| FerrumError::backend(error.to_string()))?;
        self.active.store(false, Ordering::Release);
        self.record_token_terminal(receipt);
        Ok(())
    }

    fn complete(&self, completion: &ExecutorSequenceCompletion) -> Result<()> {
        if let Err(error) = validate_sequence_completion_accounting(
            self.request_id(),
            self.product_prompt_tokens,
            self.replayed_output_tokens,
            completion,
        ) {
            self.abort();
            return Err(error);
        }
        self.complete_with_counts(completion.input_tokens(), completion.output_tokens())
    }

    fn complete_startup(&self) -> Result<()> {
        self.complete_with_counts(self.product_prompt_tokens, self.replayed_output_tokens)
    }

    fn complete_with_counts(&self, input_tokens: u64, output_tokens: u64) -> Result<()> {
        if self.settlement.lock().terminal.is_some() {
            return Err(FerrumError::already_exists(format!(
                "vNext request `{}` is already terminal",
                self.request_id()
            )));
        }
        self.begin_closing();
        let receipt = self
            .session
            .try_complete()
            .map_err(|error| FerrumError::backend(format!("vNext sequence completion: {error}")))?;
        self.record_token_terminal(receipt.clone());
        if let Some(events) = &self.events {
            events
                .lock()
                .complete_sequence(&receipt, input_tokens, output_tokens)
                .map_err(|error| {
                    FerrumError::backend(format!("vNext execution journal completion: {error}"))
                })?;
        }
        Ok(())
    }

    fn abort(&self) {
        self.begin_closing();
        self.settlement.lock().cancel_requested = true;
        // Only the real lower terminal receipt permits registry removal.
        // A held frame/transfer remains owned for the independent worker.
        let _ = self.try_end_cancelled();
        self.recovery_wake.request();
    }

    fn abort_after_observed_failure(&self) -> Result<()> {
        if !self.active.swap(false, Ordering::AcqRel) {
            return Err(FerrumError::already_exists(format!(
                "vNext request `{}` is already terminal",
                self.request_id()
            )));
        }
        self.session.request_cancel().map_err(|error| {
            FerrumError::backend(format!("vNext failure cancellation: {error}"))
        })?;
        let receipt = self
            .session
            .try_abort()
            .map_err(|error| FerrumError::backend(format!("vNext failure abort: {error}")))?;
        self.record_token_terminal(receipt.clone());
        self.events
            .as_ref()
            .ok_or_else(|| {
                FerrumError::internal(
                    "vNext diagnostic failure requires an execution event journal",
                )
            })?
            .lock()
            .fail_sequence(&receipt)
            .map_err(|error| {
                FerrumError::backend(format!("vNext execution journal failure: {error}"))
            })
    }
}

impl<R: DeviceRuntime> Drop for VNextSequence<R> {
    fn drop(&mut self) {
        self.active.store(false, Ordering::Release);
        let _ = self.session.request_cancel();
        let _ = self.session.try_abort();
    }
}

/// Backend-neutral executor over one concrete device runtime and operation
/// registry. CUDA and Metal factories differ only in composition creation.
pub struct ProgramExecutor<R: DeviceRuntime> {
    vision_encoder: Option<Arc<dyn crate::causal_vision::CausalVisionEncoder>>,
    token_issuer: ExecutorSequenceIssuer,
    info: ModelInfo,
    resolved_plan: ResolvedModelPlan,
    capability_catalog: CapabilityCatalog,
    runtime: Arc<R>,
    providers: BoundOperationProviderSet<R>,
    policy: ResolvedRuntimePolicy,
    invocation_preparation_strategy: InvocationPreparationStrategy,
    completion_readback_policy: ferrum_types::CompletionReadbackPolicy,
    resident_decode: Mutex<Option<ResidentCache<R>>>,
    resident_metrics: ResidentMetrics,
    sampling_readback_mode: SamplingReadbackMode,
    managed_io: Option<ManagedCausalIo>,
    plan_resources: Arc<PlanRuntimeResources<R>>,
    lane: Arc<ExecutionLane<R>>,
    submission_wave_identity: CompiledSubmissionWaveIdentity,
    completion_worker: VNextCompletionWorker,
    reaper: Arc<CompletionReaper<R>>,
    io: VNextIoBinding,
    maximum_model_tokens: usize,
    startup_memory_plan: Option<ferrum_types::StartupMemoryPlan>,
    pool_preparation: ferrum_types::RuntimePoolPreparation,
    run_id: RunId,
    family_fingerprint: String,
    program_fingerprint: String,
    static_provider_attribution: Option<StaticProviderAttributionWitness>,
    shared_weights_receipt: Option<ProgramSharedWeightsReceipt>,
    checkpoint_capture: Option<VNextCheckpointCapture>,
    retained_output_capture: Option<Arc<RetainedOutputCapture>>,
    static_bytes: u64,
    sequence_state_memory: TypedSequenceStateMemory,
    device_reusable_execution_enabled: bool,
    device_reusable_execution_decode_only: bool,
    reusable_execution_supported: bool,
    reusable_execution_startup_plan: Option<VNextReusableExecutionStartupPlan>,
    reusable_execution_catalog: RwLock<Option<Arc<VNextReusableExecutionCatalog>>>,
    reusable_execution_catalog_refresh_needed: AtomicBool,
    startup_reusable_programs: Mutex<
        BTreeMap<VNextReusableExecutionDescriptor, BTreeSet<DeviceReusableExecutionProgramId>>,
    >,
    startup_preparation: Mutex<VNextStartupPreparationState>,
    sequences: Arc<Mutex<VNextSequenceRegistry<R>>>,
    prefix_cache: Mutex<prefix_cache::PrefixIndex<SequenceCheckpoint<R>>>,
    prefix_capture_identity: Arc<()>,
    product_token_mask_residency: Mutex<VNextProductTokenMaskResidency>,
    event_sink: RwLock<Option<Arc<dyn ProductExecutionEventSink>>>,
    device_timing_mode: AtomicU8,
    diagnostic_fault: Option<VNextDiagnosticFault>,
    diagnostic_fault_armed: AtomicBool,
    metrics: VNextExecutorMetrics,
}

impl<R: DeviceRuntime> fmt::Debug for ProgramExecutor<R> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ProgramExecutor")
            .field("model_id", &self.info.model_id)
            .field(
                "plan_id",
                self.resolved_plan.execution_plan().payload().plan_id(),
            )
            .field("device", &self.runtime.descriptor().id)
            .field("maximum_model_tokens", &self.maximum_model_tokens)
            .field("retained_sequences", &self.sequences.lock().total_len())
            .finish_non_exhaustive()
    }
}

impl<R: DeviceRuntime> ProgramExecutor<R> {
    pub fn device_descriptor(&self) -> &ferrum_runtime::DeviceDescriptor {
        self.runtime.descriptor()
    }

    pub fn with_vision_encoder(
        mut self,
        encoder: Arc<dyn crate::causal_vision::CausalVisionEncoder>,
    ) -> Self {
        self.vision_encoder = Some(encoder);
        self
    }

    pub fn from_runtime_composition<F>(
        prepared: PreparedExecutionInput<'_>,
        info: ModelInfo,
        engine_config: &EngineConfig,
        runtime: Arc<R>,
        registry: OperationRuntimeRegistry<R>,
        weight_materializers: WeightMaterializerRegistry,
        weight_materializer_selection: WeightMaterializerSelection,
        catalog: CapabilityCatalog,
        resolve_plan: F,
    ) -> crate::ExecutorBuildResult<Self>
    where
        F: FnOnce(
            &ResolvedRuntimePolicy,
            &CapabilityCatalog,
            &ProgramPlanCompilation,
        ) -> Result<ResolvedModelPlan>,
    {
        prepared.validate_info(&info)?;
        let config =
            ProgramExecutorConfig::from_engine_config(engine_config, &info, runtime.as_ref())?;
        Self::from_runtime_composition_with_config(
            prepared,
            info,
            engine_config,
            config,
            runtime,
            registry,
            weight_materializers,
            weight_materializer_selection,
            catalog,
            resolve_plan,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_runtime_composition_with_config<F>(
        prepared: PreparedExecutionInput<'_>,
        info: ModelInfo,
        engine_config: &EngineConfig,
        config: ProgramExecutorConfig,
        runtime: Arc<R>,
        registry: OperationRuntimeRegistry<R>,
        weight_materializers: WeightMaterializerRegistry,
        weight_materializer_selection: WeightMaterializerSelection,
        catalog: CapabilityCatalog,
        resolve_plan: F,
    ) -> crate::ExecutorBuildResult<Self>
    where
        F: FnOnce(
            &ResolvedRuntimePolicy,
            &CapabilityCatalog,
            &ProgramPlanCompilation,
        ) -> Result<ResolvedModelPlan>,
    {
        let composition = RuntimeComposition::new(runtime, registry, weight_materializers, catalog);
        composition
            .compile_model(
                prepared,
                info,
                engine_config,
                config,
                weight_materializer_selection,
            )?
            .initialize(resolve_plan)
    }

    fn from_compiled_model<F>(
        compiled: CompiledProgram<'_, R>,
        static_installation: StaticInstallation<'_, R>,
        static_host: Option<&HostMemoryAccount>,
        managed_io: Option<ManagedCausalIo>,
        phase_native_started: Option<&std::cell::Cell<bool>>,
        resolve_plan: F,
    ) -> crate::ExecutorBuildResult<(Self, Option<SharedProgramWeights<R>>)>
    where
        F: FnOnce(
            &ResolvedRuntimePolicy,
            &CapabilityCatalog,
            &ProgramPlanCompilation,
        ) -> Result<ResolvedModelPlan>,
    {
        let CompiledProgram {
            composition,
            prepared,
            info,
            config,
            compilation,
            language_io,
            checkpoint_selection,
            repetition_capacity,
            executor_startup,
        } = compiled;
        let runtime = Arc::clone(&composition.runtime);
        let registry = &composition.registry;
        let catalog = composition.catalog.clone();
        let family = prepared.family();
        let resolve_bind_phase = StartupPhaseTimer::start("plan_resolve_and_bind");
        let resolved_plan = resolve_plan(&config.runtime_policy, &catalog, &compilation)?;
        if resolved_plan.execution_plan() != compilation.executable().execution_plan() {
            return Err(FerrumError::internal(
                "product composition returned a different execution plan than the compiler",
            )
            .into());
        }
        prepared.validate_resolved_plan(&resolved_plan)?;
        // Reject an incompatible/closing installation before creating a lane,
        // worker or native buffer. bind_plan repeats the check under its gate.
        composition::static_installation::validate_static_installation(
            composition,
            prepared,
            &resolved_plan,
            &static_installation,
        )?;
        let sequence_state_memory = state_memory::logical_sequence_state_memory(
            &family.numerical_profile().states,
            &family.numerical_profile().kv_storage,
        )?;
        let providers = registry
            .bind_plan(&resolved_plan)
            .map_err(|error| FerrumError::model(format!("vNext provider binding: {error}")))?;
        resolve_bind_phase.finish();
        let io = Self::resolve_io(
            &resolved_plan,
            &language_io,
            info.vocab_size,
            usize::try_from(repetition_capacity)
                .map_err(|_| FerrumError::config("vNext repetition capacity exceeds usize"))?,
        )?;
        if let Some(managed) = &managed_io {
            managed.validate_config(
                runtime.as_ref(),
                &io,
                &config,
                checkpoint_selection.is_some(),
            )?;
        }
        if io
            .causal_inputs
            .as_ref()
            .is_some_and(|inputs| !inputs.schema.has_zero_default())
            && config.device_reusable_execution_enabled
            && !config.supports_causal_input_replay()
        {
            return Err(FerrumError::unsupported(
                "extra causal inputs require either eager or on-demand decode-only execution",
            )
            .into());
        }
        let family_fingerprint = family
            .fingerprint()
            .map_err(|error| FerrumError::model(error.to_string()))?;
        let program_fingerprint = family
            .program()
            .fingerprint()
            .map_err(|error| FerrumError::model(error.to_string()))?;
        let static_bytes = resolved_plan
            .execution_plan()
            .payload()
            .memory()
            .static_bytes();
        let run_id = RunId::new(format!("run.vnext.{}", uuid::Uuid::new_v4()))
            .map_err(|error| FerrumError::internal(error.to_string()))?;
        // Finish all fallible cold assembly before acquiring plan-static
        // ownership. The lane has no flights and this worker has no accepted
        // jobs; ordinary early Drop can join it without abandoning plan data.
        let lane = ExecutionLane::create(Arc::clone(&runtime)).map_err(|error| {
            FerrumError::device(format!("vNext execution lane creation failed: {error:?}"))
        })?;
        let submission_wave_identity =
            OperationDispatch::compile_submission_wave_identity(&resolved_plan, &lane).map_err(
                |error| {
                    FerrumError::model(format!(
                        "vNext submission-wave identity compilation failed: {error}"
                    ))
                },
            )?;
        let completion_worker = VNextCompletionWorker::new().map_err(|error| {
            FerrumError::device(format!("vNext completion worker creation failed: {error}"))
        })?;
        let reaper = CompletionReaper::new();
        let sequences = Arc::new(Mutex::new(VNextSequenceRegistry {
            recovery_wake: Some(completion_worker.recovery_wake()),
            ..VNextSequenceRegistry::default()
        }));
        sequence_settlement::install_recovery(&completion_worker, &sequences, &reaper).map_err(
            |error| FerrumError::device(format!("vNext recovery initialization failed: {error}")),
        )?;
        let reusable_execution_supported = runtime
            .descriptor()
            .capabilities
            .iter()
            .any(|capability| capability.as_str() == DEVICE_REUSABLE_EXECUTION_CAPABILITY_ID);
        let reusable_execution_startup_plan =
            if config.device_reusable_execution_enabled && reusable_execution_supported {
                let reusable_memory = resolved_plan
                    .execution_plan()
                    .payload()
                    .memory()
                    .reusable_execution()
                    .ok_or_else(|| {
                        FerrumError::internal(
                            "vNext reusable execution is enabled without a resolved memory plan",
                        )
                    })?;
                let program_policy = reusable_memory.program_policy().ok_or_else(|| {
                    FerrumError::internal(
                        "vNext reusable execution is enabled without a resolved program policy",
                    )
                })?;
                let capture_resolution = config
                    .reusable_execution_capture_resolution
                    .clone()
                    .ok_or_else(|| {
                        FerrumError::internal(
                        "vNext reusable execution is enabled without capture resolution evidence",
                    )
                    })?;
                Some(VNextReusableExecutionStartupPlan::resolve(
                    program_policy,
                    capture_resolution,
                    config.maximum_model_tokens,
                    &config.reusable_execution_prefill_chunks,
                    reusable_memory
                        .capped_device_executables_per_lane()
                        .unwrap_or_else(|| reusable_memory.maximum_device_executables()),
                )?)
            } else {
                None
            };
        let checkpoint_capture = checkpoint_selection
            .map(|selection| {
                selection.bind(
                    resolved_plan.execution_plan(),
                    info.model_id.to_string(),
                    family_fingerprint.clone(),
                    program_fingerprint.clone(),
                    &run_id,
                    info.vocab_size,
                )
            })
            .transpose()?;

        let metrics = VNextExecutorMetrics::default();
        let retained_output_capture = config
            .diagnostic_output_capture
            .map(|config| RetainedOutputCapture::new(config).map(Arc::new))
            .transpose()?;

        let composition::static_installation::InitializedProgramResources {
            plan_resources,
            static_provider_attribution,
            shared_weights_receipt,
            published_weights,
        } = composition::static_installation::initialize_program_resources(
            composition,
            prepared,
            &resolved_plan,
            static_installation,
            static_host,
            config.static_initialization,
            &run_id,
            phase_native_started,
        )?;
        executor_startup.finish();
        metrics
            .program_binding_upload
            .reset_baseline(runtime.program_binding_upload_snapshot());
        Ok((
            Self {
                info,
                token_issuer: ExecutorSequenceIssuer::new(),
                resolved_plan,
                capability_catalog: catalog,
                runtime,
                providers,
                policy: config.runtime_policy,
                invocation_preparation_strategy: config.invocation_preparation_strategy,
                resident_decode: Mutex::new(None),
                resident_metrics: ResidentMetrics::default(),
                completion_readback_policy: config.completion_readback_policy,
                sampling_readback_mode: config.sampling_readback_mode,
                managed_io,
                vision_encoder: None,
                plan_resources,
                lane,
                submission_wave_identity,
                completion_worker,
                reaper,
                io,
                maximum_model_tokens: config.maximum_model_tokens,
                startup_memory_plan: config.startup_memory_plan,
                pool_preparation: config.pool_preparation,
                run_id,
                family_fingerprint,
                program_fingerprint,
                static_provider_attribution,
                shared_weights_receipt,
                checkpoint_capture,
                retained_output_capture,
                static_bytes,
                sequence_state_memory,
                device_reusable_execution_enabled: config.device_reusable_execution_enabled,
                device_reusable_execution_decode_only: config.device_reusable_execution_decode_only,
                reusable_execution_supported,
                reusable_execution_startup_plan,
                reusable_execution_catalog: RwLock::new(None),
                reusable_execution_catalog_refresh_needed: AtomicBool::new(false),
                startup_reusable_programs: Mutex::new(BTreeMap::new()),
                startup_preparation: Mutex::new(VNextStartupPreparationState::Pending),
                sequences,
                prefix_cache: Mutex::new(prefix_cache::PrefixIndex::default()),
                prefix_capture_identity: Arc::new(()),
                product_token_mask_residency: Mutex::new(VNextProductTokenMaskResidency::default()),
                event_sink: RwLock::new(None),
                device_timing_mode: AtomicU8::new(DeviceTimingMode::Off as u8),
                diagnostic_fault: config.diagnostic_fault,
                diagnostic_fault_armed: AtomicBool::new(config.diagnostic_fault.is_some()),
                metrics,
            },
            published_weights,
        ))
    }

    pub fn shared_weights_receipt(&self) -> Option<&ProgramSharedWeightsReceipt> {
        self.shared_weights_receipt.as_ref()
    }

    pub fn resolved_plan(&self) -> &ResolvedModelPlan {
        &self.resolved_plan
    }

    pub fn capability_catalog(&self) -> &CapabilityCatalog {
        &self.capability_catalog
    }
}

#[async_trait::async_trait]
impl<R: DeviceRuntime> ModelExecutor for ProgramExecutor<R> {
    fn begin_shutdown(
        self: Arc<Self>,
        permit: &crate::executor_lifecycle::ExecutorShutdownPermit,
    ) -> crate::executor_lifecycle::ExecutorShutdownObserver {
        shutdown::begin(self, permit)
    }

    fn prefill_shape_policy(&self) -> crate::model_executor::PrefillShapePolicy {
        self.compiled_prefill_shape_policy()
    }

    fn plan_prefix_capture_boundary(
        &self,
        input: PrefixCaptureBoundary<'_>,
    ) -> Option<PrefixCapturePlan> {
        self.rendezvous_boundary(input)
    }

    fn retain_prefix_capture_interest(
        &self,
        input: PrefixCaptureRequest<'_>,
    ) -> Result<Option<Arc<dyn PrefixCaptureLease>>> {
        self.arm_prefix_capture(input)
    }

    fn supports_plan_runtime_prefix_restore(&self) -> bool {
        self.prefix_restore_enabled()
    }

    async fn try_restore_plan_runtime_prefix(
        &self,
        input: PlanRuntimePrefixRestoreInput<'_>,
    ) -> Result<PlanRuntimePrefixRestoreOutcome> {
        self.restore_prefix(input).await
    }

    fn info(&self) -> &ModelInfo {
        &self.info
    }

    async fn prepare_startup(&self) -> Result<()> {
        {
            let mut state = self.startup_preparation.lock();
            match &*state {
                VNextStartupPreparationState::Pending => {
                    *state = VNextStartupPreparationState::Preparing;
                }
                VNextStartupPreparationState::Ready { .. } => return Ok(()),
                VNextStartupPreparationState::Preparing => {
                    return Err(FerrumError::internal(
                        "vNext startup preparation is already running",
                    ));
                }
                VNextStartupPreparationState::Failed { message } => {
                    return Err(FerrumError::device(format!(
                        "vNext startup preparation previously failed: {message}"
                    )));
                }
            }
        }

        // Preparation runs while the original executor owns all resources.
        // Failure follows its existing startup/retirement lifecycle.
        let preparation: Result<_> = async {
            pool_preparation::prepare(
                &self.plan_resources,
                self.resolved_plan.execution_plan().payload().memory(),
                self.pool_preparation,
                self.runtime.prefers_prepared_contiguous_scratch(),
                self.maximum_model_tokens,
                self.policy.maximum_scheduled_tokens().map_err(|error| {
                    FerrumError::config(format!("runtime pool preparation token bound: {error}"))
                })?,
            )?;
            let report = self.prepare_reusable_execution_startup().await?;
            self.reset_request_metrics_after_startup()?;
            Ok(report)
        }
        .await;
        match preparation {
            Ok(report) => {
                if let Some(capture) = &self.checkpoint_capture {
                    capture.arm();
                }
                *self.startup_preparation.lock() = VNextStartupPreparationState::Ready { report };
                Ok(())
            }
            Err(error) => {
                *self.startup_preparation.lock() = VNextStartupPreparationState::Failed {
                    message: error.to_string(),
                };
                Err(error)
            }
        }
    }

    fn execution_planning_model(&self) -> ExecutionPlanningModel {
        ExecutionPlanningModel::CompiledPlan
    }

    fn admission_limits(&self) -> Result<Option<ExecutorAdmissionLimits>> {
        ExecutorAdmissionLimits::new(
            self.policy.memory().maximum_active_sequences,
            self.policy.admission().maximum_scheduled_tokens,
        )
        .map(Some)
        .map_err(|reason| {
            FerrumError::internal(format!(
                "resolved vNext admission limits violated their typed contract: {reason}"
            ))
        })
    }

    fn resolved_model_plan(&self) -> Option<&ResolvedModelPlan> {
        Some(&self.resolved_plan)
    }

    fn plan_runtime_resource_snapshot(&self) -> Result<Option<PlanRuntimeResourceSnapshot>> {
        let status = self
            .plan_resources
            .dynamic_pool_status()
            .map_err(|error| FerrumError::internal(error.to_string()))?;
        let mut resident_bytes = 0_u64;
        let mut free_bytes = 0_u64;
        let mut pending_growth_bytes = 0_u64;
        let mut quarantined_bytes = 0_u64;
        for pool in status.pools() {
            resident_bytes = resident_bytes
                .checked_add(pool.resident_bytes())
                .ok_or_else(|| FerrumError::internal("dynamic resident bytes overflow u64"))?;
            free_bytes = free_bytes
                .checked_add(pool.free_bytes())
                .ok_or_else(|| FerrumError::internal("dynamic free bytes overflow u64"))?;
            pending_growth_bytes = pending_growth_bytes
                .checked_add(pool.pending_growth_bytes())
                .ok_or_else(|| FerrumError::internal("pending growth bytes overflow u64"))?;
            quarantined_bytes = quarantined_bytes
                .checked_add(pool.quarantined_bytes())
                .ok_or_else(|| FerrumError::internal("quarantined bytes overflow u64"))?;
        }
        PlanRuntimeResourceSnapshot::new(
            status.device_capacity_bytes(),
            status.effective_device_usable_ceiling_bytes(),
            status.process_claimed_bytes(),
            status.budget_claimed_bytes(),
            self.static_bytes,
            resident_bytes,
            free_bytes,
            pending_growth_bytes,
            quarantined_bytes,
        )
        .map(Some)
    }

    fn kv_capacity(&self) -> Option<usize> {
        Some(self.maximum_model_tokens)
    }

    fn startup_memory_plan(&self) -> Option<&ferrum_types::StartupMemoryPlan> {
        self.startup_memory_plan.as_ref()
    }

    fn attach_execution_event_sink(&self, sink: Arc<dyn ProductExecutionEventSink>) {
        self.device_timing_mode
            .store(sink.device_timing_mode() as u8, Ordering::Release);
        *self.event_sink.write() = Some(sink);
    }

    fn execution_capacity_epochs(&self) -> Result<Option<ExecutorAdmissionEpochs>> {
        self.plan_resources
            .dynamic_pool_status()
            .map(|status| Some(ExecutorAdmissionEpochs::from_capacity(status.epochs())))
            .map_err(|error| FerrumError::backend(error.to_string()))
    }

    fn write_execution_capacity_snapshot(
        &self,
        availability: &mut Vec<ferrum_runtime::CapacityAvailabilityEpoch>,
    ) -> Result<Option<ExecutorAdmissionEpochs>> {
        self.plan_resources
            .write_dynamic_capacity_availability(availability)
            .map(|epochs| Some(ExecutorAdmissionEpochs::from_capacity(epochs)))
            .map_err(|error| FerrumError::backend(error.to_string()))
    }

    fn register_execution_capacity_waiter(
        &self,
        observed: &CapacityWaitCondition,
    ) -> Result<Option<ExecutorCapacityWaitRegistration>> {
        let registration = self
            .plan_resources
            .register_capacity_waiter(observed)
            .map_err(|error| FerrumError::backend(error.to_string()))?;
        Ok(Some(ExecutorCapacityWaitRegistration::new(async move {
            registration
                .wait_for_change()
                .await
                .map(ExecutorAdmissionEpochs::from_capacity)
                .map_err(|error| FerrumError::backend(error.to_string()))
        })))
    }

    fn try_admit_prefill(
        &self,
        input: ExecutorPrefillAdmission<'_>,
    ) -> Result<ExecutorPrefillAdmissionDecision> {
        self.admit_bound_prefill(input, false)
    }

    async fn admit_tokens(
        &self,
        input: crate::token_execution::ExecutionAdmission<'_>,
    ) -> Result<crate::token_execution::TokenAdmissionOutcome> {
        self.admit_native_tokens(input)
    }

    async fn admit_tokens_with_inputs(
        &self,
        input: crate::token_execution::ExecutionAdmission<'_>,
        inputs: Arc<CausalRequestInputs>,
    ) -> Result<crate::token_execution::TokenAdmissionOutcome> {
        self.admit_native_tokens_with_inputs(input, Some(inputs))
    }

    async fn execute_tokens(
        &self,
        work: &[crate::token_execution::ExecutionWork<'_>],
    ) -> Result<crate::token_execution::ExecutionBatchOutcome> {
        self.execute_native_tokens(work).await
    }

    async fn finish_tokens(
        &self,
        sequence: &ExecutorSequence,
        reason: crate::token_execution::ExecutionEndReason,
    ) -> Result<crate::token_execution::ExecutionCloseOutcome> {
        self.finish_native_tokens(sequence, reason).await
    }

    fn cancel_tokens(
        &self,
        sequence: &ExecutorSequence,
    ) -> Result<crate::token_execution::ExecutionCloseOutcome> {
        self.cancel_native_tokens(sequence)
    }

    fn write_token_capacity_release_sources(
        &self,
        sequence: &ExecutorSequence,
        sources: &mut Vec<CapacityAvailabilitySource>,
    ) -> Result<bool> {
        self.write_native_token_release_sources(sequence, sources)
    }

    fn cancel_prefill_admission(&self, request_id: &RequestId) -> bool {
        self.sequences.lock().cancel_prefill(request_id)
    }

    fn write_execution_capacity_release_sources(
        &self,
        preemption: &ExecutorExecutionCapacityPreemption,
        sources: &mut Vec<CapacityAvailabilitySource>,
    ) -> Result<bool> {
        self.sequences
            .lock()
            .write_execution_capacity_release_sources(preemption, sources)
    }

    async fn preempt_execution_capacity(
        &self,
        preemption: ExecutorExecutionCapacityPreemption,
    ) -> Result<ExecutorExecutionCapacityPreemptionReceipt> {
        let authority = self
            .sequences
            .lock()
            .preempt_execution_capacity(&preemption)?;
        Ok(ExecutorExecutionCapacityPreemptionReceipt::new(
            preemption.request_id().clone(),
            preemption.cache_id().to_string(),
            authority,
        ))
    }

    fn maintain_prefill_backing(
        &self,
        request_id: &RequestId,
    ) -> Result<ExecutorPrefillMaintenanceOutcome> {
        let (slot, pending) = {
            let sequences = self.sequences.lock();
            let Some(slot) = sequences.prefills.get(request_id).cloned() else {
                return Ok(ExecutorPrefillMaintenanceOutcome::NoLongerPending);
            };
            let mut state = slot.state.lock();
            let pending = match &mut *state {
                VNextPrefillSlotState::Deferred {
                    maintenance,
                    maintaining,
                    ..
                } if !*maintaining => {
                    let Some(pending) = maintenance.take() else {
                        return Ok(ExecutorPrefillMaintenanceOutcome::NoLongerPending);
                    };
                    *maintaining = true;
                    pending
                }
                _ => return Ok(ExecutorPrefillMaintenanceOutcome::NoLongerPending),
            };
            drop(state);
            (slot, pending)
        };

        let outcome = match &pending {
            PendingPrefillMaintenance::Logical(deferred) => self
                .plan_resources
                .maintain_for_admission_deferred(deferred),
            PendingPrefillMaintenance::Backing(deferred) => deferred.maintain(),
        };
        drop(pending);

        let mut sequences = self.sequences.lock();
        let current = sequences
            .prefills
            .get(request_id)
            .is_some_and(|current| Arc::ptr_eq(current, &slot));
        if !current {
            return Ok(ExecutorPrefillMaintenanceOutcome::NoLongerPending);
        }
        let mut state = slot.state.lock();
        let cancelled = slot.cancelled.load(Ordering::Acquire);
        let owns_maintenance = matches!(
            &*state,
            VNextPrefillSlotState::Deferred {
                maintenance: None,
                maintaining: true,
                ..
            }
        );
        if cancelled || outcome.is_err() || !owns_maintenance {
            let prior = std::mem::replace(&mut *state, VNextPrefillSlotState::Terminal);
            drop(state);
            sequences.prefills.remove(request_id);
            drop(sequences);
            prior.abort();
            if cancelled {
                return Ok(ExecutorPrefillMaintenanceOutcome::NoLongerPending);
            }
            return match outcome {
                Err(error) => Err(FerrumError::backend(error.to_string())),
                Ok(_) => Err(FerrumError::internal(format!(
                    "vNext prefill maintenance for `{request_id}` lost its slot state"
                ))),
            };
        }
        let VNextPrefillSlotState::Deferred { maintaining, .. } = &mut *state else {
            unreachable!("maintenance ownership was checked")
        };
        *maintaining = false;
        drop(state);
        drop(sequences);
        let outcome = outcome.expect("maintenance error was handled above");
        match outcome {
            DynamicDeferredMaintenanceOutcome::RetryAdmission { current_epochs } => {
                Ok(ExecutorPrefillMaintenanceOutcome::RetryAdmission {
                    current: ExecutorAdmissionEpochs::from_capacity(current_epochs),
                })
            }
            DynamicDeferredMaintenanceOutcome::WaitForRelease {
                current_epochs,
                wait_condition,
                pressure,
                maintenance_boundary: _,
            } => {
                if self.evict_prefix_for_wait(&wait_condition) {
                    return Ok(ExecutorPrefillMaintenanceOutcome::RetryAdmission {
                        current: self.current_execution_capacity_epochs()?,
                    });
                }
                Ok(ExecutorPrefillMaintenanceOutcome::WaitForRelease {
                    current: ExecutorAdmissionEpochs::from_capacity(current_epochs),
                    wait_condition,
                    pressure,
                })
            }
            DynamicDeferredMaintenanceOutcome::Maintained(receipt) => {
                let allocated_bytes = receipt
                    .growths()
                    .iter()
                    .try_fold(0_u64, |total, growth| {
                        total.checked_add(growth.chunk_bytes())
                    })
                    .ok_or_else(|| {
                        FerrumError::internal("vNext prefill maintenance byte count overflow")
                    })?;
                let rebalance = receipt.rebalance().cloned();
                let (pools_reclaimed, chunks_reclaimed, reclaimed_bytes) =
                    rebalance.as_ref().map_or((0, 0, 0), |rebalance| {
                        (
                            rebalance.pools().len(),
                            rebalance.reclaimed_chunks(),
                            rebalance.reclaimed_bytes(),
                        )
                    });
                Ok(ExecutorPrefillMaintenanceOutcome::Maintained {
                    current: self.current_execution_capacity_epochs()?,
                    pools_grown: receipt.growths().len(),
                    allocated_bytes,
                    pools_reclaimed,
                    chunks_reclaimed,
                    reclaimed_bytes,
                    rebalance,
                })
            }
        }
    }

    fn vision_encoder(&self) -> Option<&dyn crate::causal_vision::CausalVisionEncoder> {
        self.vision_encoder.as_deref()
    }
    fn capabilities(&self) -> ExecutorCapabilities {
        ExecutorCapabilities {
            max_batch_size: self.policy.memory().maximum_active_sequences as usize,
            max_sequence_length: self.maximum_model_tokens,
            attention_mechanisms: vec![AttentionType::GroupedQuery, AttentionType::Paged],
            supports_dynamic_batching: true,
            supports_continuous_batching: true,
            supports_speculative_decoding: false,
            supports_tensor_parallelism: false,
            supports_pipeline_parallelism: false,
            supported_dtypes: vec![self.info.dtype],
            supported_devices: vec![self.info.device.clone()],
            memory_requirements: MemoryRequirements {
                parameter_memory: self.static_bytes,
                activation_memory_per_token: self.info.hidden_size * self.info.dtype.size_bytes(),
                kv_cache_memory_per_token: 0,
                typed_sequence_state: Some(self.sequence_state_memory),
                overhead_memory: self.policy.memory().reserve_bytes,
            },
        }
    }

    fn status(&self) -> ExecutorStatus {
        let prefill_operations = self.metrics.prefill_operations.load(Ordering::Relaxed);
        let decode_operations = self.metrics.decode_operations.load(Ordering::Relaxed);
        let pool_status = self.plan_resources.dynamic_pool_status().ok();
        let allocated_bytes = reported_allocated_bytes(
            pool_status
                .as_ref()
                .map(|status| status.budget_claimed_bytes()),
            self.static_bytes,
        );
        let used_dynamic = pool_status
            .as_ref()
            .map(|status| {
                status.pools().iter().fold(0_u64, |total, pool| {
                    total.saturating_add(pool.resident_bytes().saturating_sub(pool.free_bytes()))
                })
            })
            .unwrap_or(0);
        let used_bytes = self.static_bytes.saturating_add(used_dynamic);
        let capacity = self.policy.memory().capacity_bytes;
        let startup = self.startup_preparation.lock();
        let startup_ready = startup.is_ready();
        let startup_failed = matches!(&*startup, VNextStartupPreparationState::Failed { .. });
        drop(startup);
        ExecutorStatus {
            state: if startup_failed {
                ExecutorState::Error
            } else if !startup_ready {
                ExecutorState::Initializing
            } else if self.sequences.lock().total_len() == 0 {
                ExecutorState::Ready
            } else {
                ExecutorState::Busy
            },
            is_ready: startup_ready && !self.plan_resources.is_closing(),
            current_batch_size: self.sequences.lock().active.len(),
            prefill_operations,
            decode_operations,
            avg_prefill_time_ms: VNextExecutorMetrics::average_ms(
                self.metrics.total_prefill_us.load(Ordering::Relaxed),
                prefill_operations,
            ),
            avg_decode_time_ms: VNextExecutorMetrics::average_ms(
                self.metrics.total_decode_us.load(Ordering::Relaxed),
                decode_operations,
            ),
            memory_usage: ExecutorMemoryUsage {
                allocated_bytes: usize::try_from(allocated_bytes).unwrap_or(usize::MAX),
                used_bytes: usize::try_from(used_bytes).unwrap_or(usize::MAX),
                peak_bytes: usize::try_from(allocated_bytes).unwrap_or(usize::MAX),
                utilization_percent: if capacity == 0 {
                    0.0
                } else {
                    used_bytes as f32 / capacity as f32 * 100.0
                },
            },
            last_operation: Some(Instant::now()),
        }
    }

    fn cache_metrics_snapshot(&self) -> Option<serde_json::Value> {
        Some(self.metrics_snapshot())
    }

    fn execution_attribution_snapshot(&self) -> Option<serde_json::Value> {
        if let Some(receipt @ ProgramSharedWeightsReceipt::Attached { .. }) =
            &self.shared_weights_receipt
        {
            return serde_json::to_value(receipt).ok();
        }
        self.static_provider_attribution
            .as_ref()
            .and_then(|witness| serde_json::to_value(witness).ok())
    }
}

#[cfg(test)]
mod bounded_decode_replay_policy_tests;
#[cfg(test)]
mod tests;
