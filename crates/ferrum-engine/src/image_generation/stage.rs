use super::*;
use ferrum_execution::component::ColdPoolInitializationPolicy;
use std::{fmt, time::Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageStage {
    TextEncoder,
    TextConnector,
    TextRefiner,
    VisionEncoder,
    VaeEncoder,
    Noise,
    Denoiser,
    Decoder,
}
impl ImageStage {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::TextEncoder => "text",
            Self::TextConnector => "connector",
            Self::TextRefiner => "refine",
            Self::VisionEncoder => "vision",
            Self::VaeEncoder => "encode",
            Self::Noise => "noise",
            Self::Denoiser => "denoise",
            Self::Decoder => "decode",
        }
    }
}

/// A bounded semantic plan slot within a component stage. This distinguishes
/// cooperating plans without deriving topology from a model or profile name.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageStagePlanRole {
    #[default]
    WholeStage,
    PrefixPrefill,
    PrefixDecode,
    /// A complete Stored installation, started and retired without execution.
    /// Its original compiled geometry is never rebound to request inputs.
    WeightInstallation,
}

#[derive(Debug, Clone, Serialize)]
pub struct ImageStagePlanReceipt {
    pub stage: ImageStage,
    pub role: ImageStagePlanRole,
    /// Actual fixed batch geometry compiled for each execution of this stage.
    pub batch_size: usize,
    pub family: ModelFamilyId,
    pub profile: NumericalProfileId,
    pub family_fingerprint: String,
    pub plan_hash: String,
    /// Compiled storage requirements, not an observation of peak device usage.
    pub static_bytes: u64,
    pub minimum_step_bytes: u64,
    /// Host wall time for family identity and plan compilation; not GPU time.
    pub compile_wall_duration_us: u64,
    /// Reused immutable compilation. Session reuse is reported separately.
    pub plan_cache_hit: bool,
    /// Compilation metadata retention, separate from device/session residency.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub plan_cache: Option<ImagePlanCacheReceipt>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ImageStageExecutionReceipt {
    pub plan: ImageStagePlanReceipt,
    pub initialization: ComponentInitializationReceipt,
    /// The initialization receipt belongs to the retained session's original
    /// initialization. When true, no initialization occurred for this batch.
    pub session_reused: bool,
    /// This acquisition read an existing immutable installation, either through
    /// the same session or a newly bound compatible plan. No weight upload ran.
    pub weights_reused: bool,
    pub completed_executions: usize,
    /// Host wall time around component initialization, including no-static setup.
    pub initialization_wall_duration_us: u64,
    /// Host wall time per execution attempt, including admission, upload,
    /// submission, completion wait and readback. A failed final attempt is
    /// retained here; this is not a CUDA event or kernel-only measurement.
    pub execution_wall_durations_us: Vec<u64>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub device_profiles: Vec<ferrum_execution::tensor::TensorExecutionProfile>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ImageStageReceipt {
    pub execution: ImageStageExecutionReceipt,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub close: Option<PlanRuntimeCloseReceipt>,
    pub retirement: ImageStageRetirement,
    pub close_wall_duration_us: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ImageStageRetirement {
    Closed,
    /// The last physical snapshot owner retired after all resident sessions.
    SharedWeightsClosed {
        receipt: SharedComponentWeightsCloseReceipt,
    },
    Resident {
        idle_release: DynamicPoolRebalanceReceipt,
    },
    ResidentBackingRetained {
        retention: IdleDynamicRetentionReceipt,
    },
}

/// Recovery owns the actual active session rather than a formatted diagnostic.
/// The caller can inspect its reaper, retire the execution error, then close.
pub struct ActiveImageStage<R: DeviceRuntime> {
    pub receipt: ImageStageExecutionReceipt,
    // A session owns the executor and its recovery state. Keep that owner at a
    // stable heap address while stages move between execution, residency and
    // failure custody; copying its full inline storage through those paths can
    // exhaust ordinary worker/test stacks even for tiny model inputs.
    pub session: Box<TensorComponentSession<R>>,
    pub(super) declaration: ImageStageDeclaration,
}

#[must_use = "pipeline failure may own pending execution or plan cleanup"]
pub enum ImageGenerationFailure<R: DeviceRuntime> {
    Preflight(anyhow::Error),
    /// An auxiliary initializer retains its own original causal cleanup chain.
    /// Its error may carry Send-only execution observations and native custody.
    InitializationPhase {
        source: Box<dyn std::error::Error + Send + 'static>,
    },
    /// A stage already completed real executions before this failure. Keep
    /// the original typed cleanup owner, but do not classify a later clean
    /// allocation refusal as permission to restart the whole stage.
    StageExecutionProgress {
        stage: ImageStage,
        completed_executions: usize,
        source: Box<ImageGenerationFailure<R>>,
    },
    Unavailable,
    /// A composed pipeline can have several initialized peers when one
    /// operation fails. Keep their actual sessions, exact snapshot pins and
    /// original Host guards available for explicit retirement/recovery.
    /// These are existing owners, not replacement capacity reservations.
    Pipeline {
        source: Box<ImageGenerationFailure<R>>,
        stages: Vec<ActiveImageStage<R>>,
        weights: Vec<ImageWeightOwnerPin<R>>,
        host_scopes: Vec<HostMemoryScope>,
        host_backing: Vec<HostBackingPreparation>,
    },
    /// Retains every owner from a two-plan prefix handoff on failure. The inner
    /// failure owns the failed operation; these are the still-live peers.
    Prefix {
        source: Box<ImageGenerationFailure<R>>,
        request: Option<ferrum_execution::TensorRequestSession<R>>,
        stages: Vec<ActiveImageStage<R>>,
        weights: Option<SharedComponentWeights<R>>,
    },
    RequestExecution {
        source: TensorExecutionError<R>,
    },
    RequestClose {
        source: ferrum_execution::TensorRequestCloseFailure<R>,
    },
    Initialization {
        plan: ImageStagePlanReceipt,
        source: ComponentInitializationError<R>,
    },
    /// Allocation failed before uploads/submission; compensation and rollback
    /// completed, and no failure-owned device resources remain.
    AllocationRejected {
        stage: ImageStage,
        failure: FailureEnvelope,
    },
    /// No stage allocation or submission started. All earlier stages retired
    /// normally, so this capacity observation does not poison the pipeline.
    CapacityRejected {
        stage: ImageStage,
        additional_bytes: u64,
        available_bytes: u64,
    },
    /// Pool admission failed before upload/submission and the committed
    /// allocation journal was explicitly released. Preserve its exact native
    /// pressure evidence after finite idle-owner reclamation is exhausted.
    InitializationCapacityRejected {
        plan: ImageStagePlanReceipt,
        pressure: DeviceCapacityPressure,
    },
    InitializationRollback {
        plan: ImageStagePlanReceipt,
        source: ResourceRollbackTransitionError<RuntimeResourceDriver<R>>,
    },
    /// A fresh, unsubmitted initialization hit typed capacity pressure. Its
    /// committed buffers could not all be released; keep the actual journal.
    InitializationRelease {
        plan: ImageStagePlanReceipt,
        source: ResourceReleaseTransitionError<RuntimeResourceDriver<R>>,
    },
    Execution {
        source: TensorExecutionError<R>,
        active: ActiveImageStage<R>,
    },
    Processing {
        source: anyhow::Error,
        active: Option<ActiveImageStage<R>>,
    },
    CloseReferenced {
        receipt: ImageStageExecutionReceipt,
        outcome: PlanRuntimeCloseOutcome<R>,
    },
    Close {
        receipt: ImageStageExecutionReceipt,
        source: PlanRuntimeCloseFailure<R>,
    },
    SharedWeightsReferenced {
        stage: ImageStage,
        outcome: SharedComponentWeightsCloseOutcome<R>,
    },
    SharedWeightsClose {
        stage: ImageStage,
        source: SharedComponentWeightsCloseFailure<R>,
    },
    /// A close seals the program against new bindings. Preserve the original
    /// physical owner for the caller to retry after executor retirement.
    ProgramWeightsReferenced {
        weights: ferrum_execution::driver::SharedProgramWeights<R>,
    },
    ProducerWeightsReferenced {
        weights: SharedComponentWeights<R>,
    },
    ProducerWeightsClose {
        source: SharedComponentWeightsCloseFailure<R>,
    },
    ProgramWeightsClose {
        source: SharedComponentWeightsCloseFailure<R>,
    },
}

#[must_use = "keep recovery owners until quiescence and explicit retirement"]
pub struct ImageGenerationError<R: DeviceRuntime> {
    pub failure: ImageGenerationFailure<R>,
    pub completed_stages: Vec<ImageStageReceipt>,
    pub completed_steps: Vec<ImageDenoiseStepReceipt>,
}

impl<R: DeviceRuntime> fmt::Display for ImageGenerationFailure<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ImageGenerationFailure::Preflight(e) => write!(f, "image preflight: {e:#}"),
            ImageGenerationFailure::InitializationPhase { source } => {
                write!(f, "image initialization: {source}")
            }
            ImageGenerationFailure::StageExecutionProgress {
                stage,
                completed_executions,
                source,
            } => write!(
                f,
                "image {stage:?} failed after {completed_executions} completed executions: {source}"
            ),
            ImageGenerationFailure::CapacityRejected {
                stage,
                additional_bytes,
                available_bytes,
            } => {
                write!(f, "image {stage:?} needs {additional_bytes} additional device bytes after idle reclamation; {available_bytes} available")
            }
            ImageGenerationFailure::AllocationRejected { stage, failure } => {
                write!(
                    f,
                    "image {stage:?} allocation unavailable after idle reclamation: {}",
                    failure.message()
                )
            }
            ImageGenerationFailure::InitializationCapacityRejected { plan, pressure } => {
                write!(
                    f,
                    "image {:?} pool admission rejected after acknowledged cleanup: {pressure}",
                    plan.stage
                )
            }
            ImageGenerationFailure::InitializationRollback { plan, source } => {
                write!(
                    f,
                    "image {:?} initialization rollback: {:?}",
                    plan.stage,
                    source.failure()
                )
            }
            ImageGenerationFailure::InitializationRelease { plan, source } => write!(
                f,
                "image {:?} unsubmitted initialization release: {:?}",
                plan.stage,
                source.failure()
            ),
            ImageGenerationFailure::Unavailable => f.write_str(
                "image pipeline stopped; recover any retained failure owners before replacing it",
            ),
            ImageGenerationFailure::Pipeline { source, .. } => {
                write!(f, "image pipeline: {source}")
            }
            ImageGenerationFailure::Prefix { source, .. } => {
                write!(f, "image prefix: {source}")
            }
            ImageGenerationFailure::RequestExecution { source } => {
                write!(f, "image prefix request execution: {source}")
            }
            ImageGenerationFailure::RequestClose { source } => {
                write!(f, "image prefix request retirement: {source}")
            }
            ImageGenerationFailure::Initialization { plan, source } => {
                write!(f, "image {:?} initialization: {source}", plan.stage)
            }
            ImageGenerationFailure::Execution { source, active } => write!(
                f,
                "image {:?} execution: {source}",
                active.receipt.plan.stage
            ),
            ImageGenerationFailure::Processing { source, .. } => {
                write!(f, "image processing: {source}")
            }
            ImageGenerationFailure::CloseReferenced { receipt, .. } => write!(
                f,
                "image {:?} close still has live owners",
                receipt.plan.stage
            ),
            ImageGenerationFailure::Close { receipt, source } => write!(
                f,
                "image {:?} close: {:?}",
                receipt.plan.stage,
                source.failure()
            ),
            ImageGenerationFailure::SharedWeightsReferenced { stage, .. } => {
                write!(f, "image {stage:?} weight snapshot still has live owners")
            }
            ImageGenerationFailure::ProgramWeightsReferenced { .. } => {
                write!(f, "auxiliary program still has live owners")
            }
            ImageGenerationFailure::ProducerWeightsReferenced { .. } => {
                write!(f, "auxiliary producer still has live owners")
            }
            ImageGenerationFailure::ProducerWeightsClose { source } => {
                write!(f, "auxiliary producer retirement: {:?}", source.failure())
            }
            ImageGenerationFailure::ProgramWeightsClose { source } => {
                write!(f, "auxiliary program retirement: {:?}", source.failure())
            }
            ImageGenerationFailure::SharedWeightsClose { stage, source } => {
                write!(
                    f,
                    "image {stage:?} weight retirement: {:?}",
                    source.failure()
                )
            }
        }
    }
}
impl<R: DeviceRuntime> fmt::Display for ImageGenerationError<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.failure, f)
    }
}
impl<R: DeviceRuntime> fmt::Debug for ImageGenerationError<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}
impl<R: DeviceRuntime> std::error::Error for ImageGenerationError<R> {}

pub struct PreparedStage<R: DeviceRuntime> {
    pub(super) component: Arc<CompiledTensorComponent<R>>,
    pub(super) plan: ImageStagePlanReceipt,
    // Prefix handoff is admitted as one group: the decode request is created
    // while prefill Step/output storage and the original full weights live.
    prefix_admission: Option<(u64, u64)>,
    declaration: ImageStageDeclaration,
}

impl<R: DeviceRuntime> Clone for PreparedStage<R> {
    fn clone(&self) -> Self {
        Self {
            component: Arc::clone(&self.component),
            plan: self.plan.clone(),
            prefix_admission: self.prefix_admission,
            declaration: self.declaration,
        }
    }
}

impl<R: DeviceRuntime> ImageGenerationFailure<R> {
    pub(super) fn with_stage_execution_progress(
        self,
        stage: ImageStage,
        completed_executions: usize,
    ) -> Self {
        if completed_executions == 0 {
            self
        } else {
            Self::StageExecutionProgress {
                stage,
                completed_executions,
                source: Box::new(self),
            }
        }
    }

    pub(super) fn recover_allocation(self) -> Result<(ImageStage, FailureEnvelope), Self> {
        let Self::Initialization {
            plan,
            source:
                ComponentInitializationError::Commit(ResourceCommitTransitionError::Recoverable(source)),
        } = self
        else {
            return Err(self);
        };
        let failure = source.failure().failure();
        if failure.code() != "device_allocation" || !failure.retryable() {
            return Err(Self::Initialization {
                plan,
                source: ComponentInitializationError::Commit(
                    ResourceCommitTransitionError::Recoverable(source),
                ),
            });
        }
        let failure = failure.clone();
        let transaction = source.recover().map_err(|source| Self::Initialization {
            plan: plan.clone(),
            source: ComponentInitializationError::Commit(
                ResourceCommitTransitionError::Recoverable(source),
            ),
        })?;
        let rolled_back =
            transaction
                .rollback()
                .map_err(|source| Self::InitializationRollback {
                    plan: plan.clone(),
                    source,
                })?;
        drop(rolled_back);
        Ok((plan.stage, failure))
    }
}

enum StageWeightInitialization<'a, R: DeviceRuntime> {
    Cold(ComponentWeightSource<'a>),
    Share(ComponentWeightSource<'a>),
    Attach(&'a SharedComponentWeights<R>),
}
impl<R: DeviceRuntime> PreparedStage<R> {
    pub(super) fn validate_declaration(&self) -> anyhow::Result<()> {
        ensure!(
            self.plan.stage == self.declaration.stage
                && self.plan.role == self.declaration.role
                && self.plan.batch_size == self.declaration.batch_size,
            "prepared image receipt differs from its sealed stage declaration"
        );
        Ok(())
    }
    pub fn declaration(&self) -> &ImageStageDeclaration {
        &self.declaration
    }
    pub fn plan(&self) -> &ImageStagePlanReceipt {
        &self.plan
    }
    pub fn family(&self) -> &PreparedModelFamily {
        self.component.family()
    }
    pub fn executable(&self) -> &ExecutablePlan {
        self.component.executable()
    }
    pub(super) fn bind_prefix_admission(&mut self, decode: &Self) -> anyhow::Result<()> {
        let prefill = self
            .component
            .executable()
            .execution_plan()
            .payload()
            .memory();
        let memory = decode
            .component
            .executable()
            .execution_plan()
            .payload()
            .memory();
        ensure!(
            prefill.static_bytes() >= memory.static_bytes(),
            "prefix decode must use a readonly subset of the prefill installation"
        );
        self.prefix_admission = Some((
            memory
                .minimum_request_bytes()
                .checked_add(memory.minimum_sequence_bytes())
                .context("prefix request capacity overflows")?,
            memory.minimum_runnable_request_bytes(),
        ));
        Ok(())
    }

    pub(super) fn admission_dynamic_bytes(&self, own_dynamic: u64) -> anyhow::Result<u64> {
        match self.prefix_admission {
            Some((request, decode)) => Ok(own_dynamic
                .checked_add(request)
                .context("prefix handoff capacity overflows")?
                .max(decode)),
            None => Ok(own_dynamic),
        }
    }

    pub(super) fn compile(
        stage: ImageStage,
        batch_size: usize,
        family: PreparedModelFamily,
        options: &ProgramPlanCompileOptions,
        pipeline: &QwenImage21Pipeline<R>,
    ) -> anyhow::Result<Self> {
        Self::compile_with_role(
            stage,
            ImageStagePlanRole::WholeStage,
            batch_size,
            family,
            options,
            pipeline,
        )
    }

    pub(super) fn compile_with_role(
        stage: ImageStage,
        role: ImageStagePlanRole,
        batch_size: usize,
        family: PreparedModelFamily,
        options: &ProgramPlanCompileOptions,
        pipeline: &QwenImage21Pipeline<R>,
    ) -> anyhow::Result<Self> {
        Self::compile_declared(
            ImageStageDeclaration {
                stage,
                role,
                batch_size,
                weight_owner: pipeline.execution.sources.weight_owner(stage),
                attachment: ImageStageAttachment::MayInitializeStored,
            },
            family,
            options,
            &pipeline.execution,
        )
    }

    /// Acquire the original installation plan within this pipeline's fixed
    /// source/registry/native-policy domain. No request geometry is substituted.
    pub(super) fn cached_weight_installation<S: ImagePipelineSourceAdapter>(
        stage: ImageStage,
        pipeline: &ImagePipelineExecution<R, S>,
    ) -> anyhow::Result<Option<Self>> {
        let started = Instant::now();
        let packing = pipeline
            .config
            .weight_arena_target_bytes
            .map_or(WeightArenaPacking::ByElementType, |target_bytes| {
                WeightArenaPacking::Bounded { target_bytes }
            });
        let Some((component, mut plan, declaration)) =
            pipeline.plan_cache.get_weight_installation(
                pipeline.config.plan_cache,
                stage,
                pipeline.sources.weight_owner(stage),
                &pipeline.service_preparation_identity,
                packing,
            )?
        else {
            return Ok(None);
        };
        plan.compile_wall_duration_us = elapsed_us(started);
        plan.plan_cache_hit = true;
        let prepared = Self {
            component,
            plan,
            prefix_admission: None,
            declaration,
        };
        prepared.validate_declaration()?;
        Ok(Some(prepared))
    }

    pub(super) fn compile_declared<S: ImagePipelineSourceAdapter>(
        declaration: ImageStageDeclaration,
        family: PreparedModelFamily,
        options: &ProgramPlanCompileOptions,
        pipeline: &ImagePipelineExecution<R, S>,
    ) -> anyhow::Result<Self> {
        declaration.validate()?;
        ensure!(
            declaration.role != ImageStagePlanRole::WeightInstallation
                || declaration.attachment == ImageStageAttachment::InitializeShared,
            "weight installation plans must explicitly initialize their shared owner"
        );
        ensure!(
            pipeline.sources.supports_stage(declaration.stage),
            "stage is not declared by the fixed source adapter"
        );
        ensure!(
            declaration.attachment == ImageStageAttachment::MayInitializeStored
                || matches!(family.weights(), ModelWeights::Stored(_)),
            "shared image attachments require a Stored family"
        );
        ensure!(
            declaration.weight_owner == pipeline.sources.weight_owner(declaration.stage),
            "stage weight owner differs from the fixed source adapter"
        );
        let ImageStageDeclaration {
            stage,
            role,
            batch_size,
            ..
        } = declaration;
        let started = Instant::now();
        ensure!(batch_size > 0, "stage batch size must be positive");
        let family_fingerprint = family.fingerprint()?;
        // Apply one physical layout policy to every role before cache lookup.
        // None preserves the caller's complete original options unchanged.
        let packed_options = pipeline
            .config
            .weight_arena_target_bytes
            .map(|target_bytes| {
                options.clone().with_weight_arena_packing(
                    ferrum_runtime::WeightArenaPacking::Bounded { target_bytes },
                )
            });
        let options = packed_options.as_ref().unwrap_or(options);
        if pipeline.config.plan_cache != ImagePlanCachePolicy::Disabled {
            if let Some((component, mut plan)) = pipeline.plan_cache.get(
                pipeline.config.plan_cache,
                stage,
                role,
                batch_size,
                &family_fingerprint,
                options,
            )? {
                plan.compile_wall_duration_us = elapsed_us(started);
                plan.plan_cache_hit = true;
                return Ok(Self {
                    component,
                    plan,
                    prefix_admission: None,
                    declaration,
                });
            }
        }
        let family_id = family.family_id().clone();
        let profile = family.numerical_profile().id.clone();
        let component = CompiledTensorComponent::compile(
            family,
            &pipeline.registry,
            &pipeline.catalog,
            &pipeline.policy,
            &pipeline.materializers,
            options,
        )
        .map_err(|source| super::capacity::classify_plan_error(source.into()))
        .with_context(|| {
            format!("image {stage:?} {role:?} plan compilation (batch {batch_size})")
        })?;
        let plan_hash = component
            .executable()
            .execution_plan()
            .plan_hash()
            .to_string();
        let memory = component.executable().execution_plan().payload().memory();
        let static_bytes = memory.static_bytes();
        let minimum_step_bytes = memory.minimum_step_bytes();
        let mut prepared = Self {
            component: Arc::new(component),
            prefix_admission: None,
            declaration,
            plan: ImageStagePlanReceipt {
                stage,
                role,
                batch_size,
                family: family_id,
                profile,
                family_fingerprint,
                plan_hash,
                static_bytes,
                minimum_step_bytes,
                compile_wall_duration_us: elapsed_us(started),
                plan_cache_hit: false,
                plan_cache: None,
            },
        };
        if pipeline.config.plan_cache != ImagePlanCachePolicy::Disabled {
            prepared.plan.plan_cache = Some(pipeline.plan_cache.insert(
                pipeline.config.plan_cache,
                prepared.component.clone(),
                prepared.plan.clone(),
                options.clone(),
                declaration,
                Arc::clone(&pipeline.service_preparation_identity),
            )?);
        }
        prepared.plan.compile_wall_duration_us = elapsed_us(started);
        Ok(prepared)
    }

    pub(super) fn start<S: ImagePipelineSourceAdapter>(
        self,
        pipeline: &ImagePipelineExecution<R, S>,
        job: u64,
        source: ComponentWeightSource<'_>,
    ) -> Result<ActiveImageStage<R>, ImageGenerationFailure<R>> {
        self.start_with_mode(pipeline, job, StageWeightInitialization::Cold(source))
            .map(|(active, _)| active)
    }

    pub(super) fn start_shared<S: ImagePipelineSourceAdapter>(
        self,
        pipeline: &ImagePipelineExecution<R, S>,
        job: u64,
        source: ComponentWeightSource<'_>,
    ) -> Result<(ActiveImageStage<R>, SharedComponentWeights<R>), ImageGenerationFailure<R>> {
        self.start_with_mode(pipeline, job, StageWeightInitialization::Share(source))
            .map(|(active, weights)| {
                (
                    active,
                    weights.expect("shared initialization returns its snapshot"),
                )
            })
    }

    pub(super) fn start_attached<S: ImagePipelineSourceAdapter>(
        self,
        pipeline: &ImagePipelineExecution<R, S>,
        job: u64,
        weights: &SharedComponentWeights<R>,
    ) -> Result<ActiveImageStage<R>, ImageGenerationFailure<R>> {
        self.start_with_mode(pipeline, job, StageWeightInitialization::Attach(weights))
            .map(|(active, _)| active)
    }

    fn start_with_mode<S: ImagePipelineSourceAdapter>(
        self,
        pipeline: &ImagePipelineExecution<R, S>,
        job: u64,
        mode: StageWeightInitialization<'_, R>,
    ) -> Result<(ActiveImageStage<R>, Option<SharedComponentWeights<R>>), ImageGenerationFailure<R>>
    {
        let Self {
            component,
            plan,
            declaration,
            ..
        } = self;
        let name = plan.stage.name();
        let config = (|| -> anyhow::Result<_> {
            Ok(ComponentInitializationConfig {
                request_id: id(format!("request.image.{job}.{name}.init"))?,
                run_id: id(format!("run.image.{job}.{name}.init"))?,
                transaction_id: id(format!("transaction.image.{job}.{name}.init"))?,
                static_policy: pipeline.config.static_initialization,
                executor: pipeline.config.executor.clone(),
            })
        })()
        .map_err(ImageGenerationFailure::Preflight)?;
        let started = Instant::now();
        let weights_reused = matches!(&mode, StageWeightInitialization::Attach(_));
        let initialized = match mode {
            StageWeightInitialization::Cold(source) => component
                .initialize(
                    pipeline.runtime.clone(),
                    pipeline.execution_host().clone(),
                    source,
                    config,
                )
                .map(|session| (session, None)),
            StageWeightInitialization::Share(source) => component
                .initialize_shared_weights_with_pool_policy(
                    pipeline.runtime.clone(),
                    pipeline.execution_host().clone(),
                    source,
                    config,
                    // Installation cannot execute. Keep its admission proof,
                    // but let each attached consumer acquire its own pools.
                    if declaration.role == ImageStagePlanRole::WeightInstallation {
                        ColdPoolInitializationPolicy::OnExecutionAdmission
                    } else {
                        ColdPoolInitializationPolicy::default()
                    },
                )
                .map(|(session, weights)| (session, Some(weights))),
            StageWeightInitialization::Attach(weights) => component
                .initialize_with_shared_weights(
                    pipeline.runtime.clone(),
                    pipeline.execution_host().clone(),
                    weights,
                    config,
                )
                .map(|session| (session, None)),
        };
        match initialized {
            Ok((session, weights)) => Ok((
                ActiveImageStage {
                    receipt: ImageStageExecutionReceipt {
                        plan,
                        initialization: session.initialization_receipt().clone(),
                        session_reused: false,
                        weights_reused,
                        completed_executions: 0,
                        initialization_wall_duration_us: elapsed_us(started),
                        execution_wall_durations_us: Vec::new(),
                        device_profiles: Vec::new(),
                    },
                    session: Box::new(session),
                    declaration,
                },
                weights,
            )),
            Err(source) => Err(ImageGenerationFailure::Initialization { plan, source }),
        }
    }
}

impl<R: DeviceRuntime> ActiveImageStage<R> {
    #[cfg(test)]
    pub(super) fn execute(
        self,
        job: u64,
        inputs: Vec<ManagedHostTensor>,
    ) -> Result<(Self, Vec<TensorExecutionOutput>), ImageGenerationFailure<R>> {
        self.execute_with(job, inputs, |session, run, request, inputs| {
            session.execute(run, request, inputs)
        })
    }

    pub(super) fn execute_on_actor(
        self,
        actor: &mut TensorSerialActor<R>,
        job: u64,
        inputs: Vec<ManagedHostTensor>,
    ) -> Result<(Self, Vec<TensorExecutionOutput>), ImageGenerationFailure<R>> {
        self.execute_with(job, inputs, |session, run, request, inputs| {
            session.execute_on_actor(actor, run, request, inputs)
        })
    }

    fn execute_with(
        mut self,
        job: u64,
        inputs: Vec<ManagedHostTensor>,
        execute: impl FnOnce(
            &mut TensorComponentSession<R>,
            RunId,
            RequestIdentity,
            Vec<ManagedHostTensor>,
        ) -> Result<Vec<TensorExecutionOutput>, TensorExecutionError<R>>,
    ) -> Result<(Self, Vec<TensorExecutionOutput>), ImageGenerationFailure<R>> {
        if self.declaration.role == ImageStagePlanRole::WeightInstallation {
            return Err(self.processing(anyhow::anyhow!(
                "weight installation plans cannot execute request tensors"
            )));
        }
        let stage = self.receipt.plan.stage.name();
        let ordinal = self.receipt.completed_executions;
        let ids = (|| -> anyhow::Result<(RunId, RequestIdentity)> {
            Ok((
                id(format!("run.image.{job}.{stage}.{ordinal}"))?,
                id(format!("request.image.{job}.{stage}.{ordinal}"))?,
            ))
        })();
        let (run, request) = match ids {
            Ok(ids) => ids,
            Err(source) => return Err(self.processing(source)),
        };
        let started = Instant::now();
        let result = execute(&mut self.session, run, request, inputs);
        self.receipt
            .execution_wall_durations_us
            .push(elapsed_us(started));
        match result {
            Ok(outputs) => {
                if let Some(profile) = self.session.take_execution_profile() {
                    self.receipt.device_profiles.push(profile);
                }
                self.receipt.completed_executions += 1;
                Ok((self, outputs))
            }
            Err(source) => Err(ImageGenerationFailure::Execution {
                source,
                active: self,
            }),
        }
    }
    pub(super) fn processing(self, source: anyhow::Error) -> ImageGenerationFailure<R> {
        ImageGenerationFailure::Processing {
            source,
            active: Some(self),
        }
    }
    pub(super) fn close(self) -> Result<ImageStageReceipt, ImageGenerationFailure<R>> {
        let Self {
            receipt, session, ..
        } = self;
        let started = Instant::now();
        match session.close() {
            Ok(PlanRuntimeCloseOutcome::Closed(close)) => Ok(ImageStageReceipt {
                execution: receipt,
                close: Some(close),
                retirement: ImageStageRetirement::Closed,
                close_wall_duration_us: elapsed_us(started),
            }),
            Ok(outcome @ PlanRuntimeCloseOutcome::Referenced { .. }) => {
                Err(ImageGenerationFailure::CloseReferenced { receipt, outcome })
            }
            Err(source) => Err(ImageGenerationFailure::Close { receipt, source }),
        }
    }
}

fn elapsed_us(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX)
}
