//! Resolve executor configuration and reusable execution policy before compilation.

use super::*;

pub(super) const fn resolved_sequence_fit_policy(policy: SequenceFitPolicy) -> AdmissionFitPolicy {
    match policy {
        SequenceFitPolicy::FullInputMustFit => AdmissionFitPolicy::FullInputMustFit,
        SequenceFitPolicy::ImmediateOnly => AdmissionFitPolicy::ImmediateOnly,
    }
}

fn resolved_sequence_backing_growth(
    policy: ferrum_types::SequenceBackingGrowth,
) -> SequenceBackingGrowthPolicy {
    match policy {
        ferrum_types::SequenceBackingGrowth::Exact => SequenceBackingGrowthPolicy::Exact,
        ferrum_types::SequenceBackingGrowth::PagedGroup4 => {
            SequenceBackingGrowthPolicy::PagedGroup(
                std::num::NonZeroU32::new(4).expect("four pages is a positive reservation group"),
            )
        }
        ferrum_types::SequenceBackingGrowth::PagedGroup4GrowOnly => {
            SequenceBackingGrowthPolicy::PagedGroupGrowOnly(
                std::num::NonZeroU32::new(4).expect("four pages is a positive reservation group"),
            )
        }
    }
}

pub(super) fn resolve_runtime_attention_authority(
    requested: AttentionExecutionPolicy,
    native_adaptive_supported: bool,
    installed: AttentionExecutionPolicy,
) -> Result<AttentionExecutionPolicy> {
    let requested = requested
        .resolve(native_adaptive_supported)
        .map_err(|reason| {
            FerrumError::config(format!(
                "invalid vNext attention execution policy: {reason}"
            ))
        })?;
    if !installed.is_resolved() {
        return Err(FerrumError::config(
            "vNext runtime exposed unresolved auto attention policy",
        ));
    }
    if requested != installed {
        return Err(FerrumError::config(format!(
            "vNext attention policy authority mismatch: product configuration resolves to {}, but the runtime composition installed {}",
            requested.as_runtime_value(),
            installed.as_runtime_value(),
        )));
    }
    Ok(installed)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum VNextReusableExecutionDecodeWidthSource {
    Automatic,
    Explicit,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(super) struct VNextReusableExecutionCaptureResolution {
    source: VNextReusableExecutionDecodeWidthSource,
    pub(super) admission_maximum_decode_width: usize,
    requested_decode_widths: Vec<usize>,
    pub(super) effective_decode_widths: Vec<usize>,
    pub(super) reduction_reason: Option<String>,
}

#[derive(Debug, Clone)]
pub(super) struct VNextReusableExecutionPolicyResolution {
    pub(super) policy: ReusableExecutionPolicy,
    pub(super) capture: Option<VNextReusableExecutionCaptureResolution>,
}

fn reusable_execution_anchor_decode_widths(maximum_width: usize) -> Vec<usize> {
    let mut widths = Vec::new();
    let mut width = 1_usize;
    while width < maximum_width {
        widths.push(width);
        width = width
            .checked_mul(2)
            .unwrap_or(maximum_width)
            .min(maximum_width);
    }
    if widths.last().copied() != Some(maximum_width) {
        widths.push(maximum_width);
    }
    widths
}

fn reusable_execution_maximum_decode_sequence_tokens(decode_width_count: usize) -> Result<usize> {
    let passes_per_width = usize::try_from(
        REUSABLE_EXECUTION_WARMUP_PASSES
            .checked_add(REUSABLE_EXECUTION_CAPTURE_PASSES)
            .and_then(|passes| passes.checked_add(REUSABLE_EXECUTION_REPLAY_VALIDATION_PASSES))
            .ok_or_else(|| FerrumError::config("vNext reusable startup pass count overflowed"))?,
    )
    .map_err(|_| FerrumError::config("vNext reusable startup pass count exceeds usize"))?;
    decode_width_count
        .checked_mul(passes_per_width)
        .and_then(|decode_tokens| decode_tokens.checked_add(1))
        .ok_or_else(|| FerrumError::config("vNext reusable startup token ceiling overflowed"))
}

pub(super) fn resolve_reusable_capture_admission(
    requested: ReusableExecutionPreparationMode,
    resolved: ReusableExecutionPreparationMode,
) -> ReusableExecutionOnDemandAdmission {
    if requested == ReusableExecutionPreparationMode::Auto
        && resolved == ReusableExecutionPreparationMode::StartupAndOnDemand
    {
        ReusableExecutionOnDemandAdmission::AmortizedHostCostV1
    } else {
        ReusableExecutionOnDemandAdmission::AfterWarmup
    }
}

pub(super) fn resolve_reusable_execution_policy(
    maximum_active_sequences: u32,
    maximum_scheduled_tokens: u64,
    maximum_model_tokens: usize,
    prefill_chunks: &[PrefillChunk],
    capture_config: &ReusableExecutionCaptureConfig,
    on_demand_admission: ReusableExecutionOnDemandAdmission,
    prepare_device_programs: bool,
) -> Result<VNextReusableExecutionPolicyResolution> {
    if let Some(maximum) = capture_config.maximum_executables_per_lane {
        if maximum == 0
            || !prepare_device_programs
            || capture_config.preparation != ReusableExecutionPreparationMode::OnDemand
        {
            return Err(FerrumError::config(
                "a per-lane executable cap requires enabled pure on-demand reusable execution",
            ));
        }
    }
    let maximum_active_sequences = usize::try_from(maximum_active_sequences)
        .map_err(|_| FerrumError::config("vNext active sequence limit exceeds usize"))?;
    let maximum_scheduled_tokens = usize::try_from(maximum_scheduled_tokens)
        .map_err(|_| FerrumError::config("vNext scheduled token limit exceeds usize"))?;
    let maximum_width = maximum_active_sequences.min(maximum_scheduled_tokens);
    if maximum_width == 0 {
        return Err(FerrumError::config(
            "vNext reusable execution requires a non-zero decode width",
        ));
    }

    let uniform_class = ReusableExecutionClassId::new(UNIFORM_QUERY_REUSABLE_CLASS)
        .map_err(|error| FerrumError::config(error.to_string()))?;
    let packed_class = ReusableExecutionClassId::new(PACKED_TOKEN_REUSABLE_CLASS)
        .map_err(|error| FerrumError::config(error.to_string()))?;
    let mut buckets = Vec::new();
    for width in reusable_execution_anchor_decode_widths(maximum_width) {
        let width_u32 = u32::try_from(width)
            .map_err(|_| FerrumError::config("vNext decode width exceeds u32"))?;
        let width_u64 = u64::try_from(width)
            .map_err(|_| FerrumError::config("vNext decode width exceeds u64"))?;
        buckets.push(
            ReusableExecutionBucketSpec::new(
                uniform_class.clone(),
                ReusableExecutionCapacity::new(width_u32, width_u64, 1)
                    .map_err(|error| FerrumError::config(error.to_string()))?,
            )
            .map_err(|error| FerrumError::config(error.to_string()))?,
        );
    }

    let mut prefill_token_counts = prefill_chunks
        .iter()
        .map(|chunk| chunk.tokens_to_process())
        .map(|token_count| {
            token_count
                .min(maximum_scheduled_tokens)
                .min(maximum_model_tokens)
        })
        .filter(|token_count| *token_count > 0)
        .collect::<Vec<_>>();
    prefill_token_counts.sort_unstable();
    prefill_token_counts.dedup();
    for token_count in prefill_token_counts {
        buckets.push(
            ReusableExecutionBucketSpec::new(
                packed_class.clone(),
                ReusableExecutionCapacity::new(
                    1,
                    u64::try_from(token_count).map_err(|_| {
                        FerrumError::config("vNext prefill token capacity exceeds u64")
                    })?,
                    1,
                )
                .map_err(|error| FerrumError::config(error.to_string()))?,
            )
            .map_err(|error| FerrumError::config(error.to_string()))?,
        );
    }
    let mut policy = ReusableExecutionPolicy::new(1, buckets)
        .map_err(|error| FerrumError::config(error.to_string()))?;
    if !prepare_device_programs {
        return Ok(VNextReusableExecutionPolicyResolution {
            policy,
            capture: None,
        });
    }

    if capture_config.maximum_automatic_exact_decode_width == 0
        || capture_config.maximum_automatic_exact_decode_width
            > MAXIMUM_REUSABLE_EXECUTION_STARTUP_CAPTURE_WIDTH
    {
        return Err(FerrumError::config(format!(
            "runtime.reusable_execution_max_automatic_exact_decode_width must be within 1..={MAXIMUM_REUSABLE_EXECUTION_STARTUP_CAPTURE_WIDTH}"
        )));
    }
    let mut resolution_reasons = Vec::new();
    let (source, mut requested_decode_widths) = match &capture_config.exact_decode_widths {
        Some(widths) => {
            if widths.is_empty() {
                return Err(FerrumError::config(
                    "runtime.reusable_execution_exact_decode_widths must not be empty",
                ));
            }
            (
                VNextReusableExecutionDecodeWidthSource::Explicit,
                widths.clone(),
            )
        }
        None => {
            let automatic_maximum_width = maximum_width
                .min(capture_config.maximum_automatic_exact_decode_width)
                .min(MAXIMUM_REUSABLE_EXECUTION_STARTUP_CAPTURE_WIDTH);
            if automatic_maximum_width < maximum_width {
                resolution_reasons.push(format!(
                    "automatic startup capture is bounded at width {automatic_maximum_width}; admitted widths {}..={maximum_width} use eager fallback",
                    automatic_maximum_width + 1
                ));
            }
            (
                VNextReusableExecutionDecodeWidthSource::Automatic,
                (1..=automatic_maximum_width).collect(),
            )
        }
    };
    requested_decode_widths.sort_unstable();
    requested_decode_widths.dedup();
    if requested_decode_widths.iter().any(|width| {
        *width == 0
            || *width > maximum_width
            || *width > MAXIMUM_REUSABLE_EXECUTION_STARTUP_CAPTURE_WIDTH
    }) {
        return Err(FerrumError::config(format!(
            "vNext reusable exact decode widths must be within 1..={} and may not exceed the independent startup capture hard bound {MAXIMUM_REUSABLE_EXECUTION_STARTUP_CAPTURE_WIDTH}",
            maximum_width.min(MAXIMUM_REUSABLE_EXECUTION_STARTUP_CAPTURE_WIDTH)
        )));
    }

    let on_demand = capture_config.preparation == ReusableExecutionPreparationMode::OnDemand;
    let requested_sequence_tokens = if on_demand {
        0
    } else {
        reusable_execution_maximum_decode_sequence_tokens(requested_decode_widths.len())?
    };
    let (effective_decode_widths, budget_reduction_reason) = if requested_sequence_tokens
        <= maximum_model_tokens
    {
        (requested_decode_widths.clone(), None)
    } else if source == VNextReusableExecutionDecodeWidthSource::Automatic {
        let requested_maximum_width = requested_decode_widths.last().copied().ok_or_else(|| {
            FerrumError::config("vNext automatic reusable decode matrix is empty")
        })?;
        let anchors = reusable_execution_anchor_decode_widths(requested_maximum_width);
        let anchor_sequence_tokens =
            reusable_execution_maximum_decode_sequence_tokens(anchors.len())?;
        if anchor_sequence_tokens > maximum_model_tokens {
            return Err(FerrumError::config(format!(
                    "vNext model length {maximum_model_tokens} cannot cover reusable execution startup ceiling {anchor_sequence_tokens}"
                )));
        }
        (
                anchors,
                Some(format!(
                    "automatic exact matrix needs {requested_sequence_tokens} synthetic sequence tokens, exceeding model length {maximum_model_tokens}; reduced to canonical power-of-two anchors"
                )),
            )
    } else {
        return Err(FerrumError::config(format!(
                "explicit reusable exact decode matrix needs {requested_sequence_tokens} synthetic sequence tokens, exceeding model length {maximum_model_tokens}"
            )));
    };
    if let Some(reason) = budget_reduction_reason {
        resolution_reasons.push(reason);
    }
    let reduction_reason = (!resolution_reasons.is_empty()).then(|| resolution_reasons.join("; "));

    let mut program_specs = effective_decode_widths
        .iter()
        .copied()
        .map(|width| {
            let shape = ReusableExecutionProgramShape::uniform_decode(
                u32::try_from(width)
                    .map_err(|_| FerrumError::config("vNext decode width exceeds u32"))?,
                1,
            )
            .map_err(|error| FerrumError::config(error.to_string()))?;
            ReusableExecutionProgramSpec::new(uniform_class.clone(), shape)
                .map_err(|error| FerrumError::config(error.to_string()))
        })
        .collect::<Result<Vec<_>>>()?;
    for chunk in prefill_chunks.iter().copied() {
        if chunk.tokens_processed() > 0 {
            let shape = ReusableExecutionProgramShape::prefill(
                0,
                u64::try_from(chunk.tokens_processed())
                    .map_err(|_| FerrumError::config("vNext prefill prefix exceeds u64"))?,
                u64::try_from(chunk.total_prompt_tokens())
                    .map_err(|_| FerrumError::config("vNext prefill prompt exceeds u64"))?,
            )
            .map_err(|error| FerrumError::config(error.to_string()))?;
            program_specs.push(
                ReusableExecutionProgramSpec::new(packed_class.clone(), shape)
                    .map_err(|error| FerrumError::config(error.to_string()))?,
            );
        }
        let shape = ReusableExecutionProgramShape::prefill(
            u64::try_from(chunk.tokens_processed())
                .map_err(|_| FerrumError::config("vNext prefill frontier exceeds u64"))?,
            u64::try_from(chunk.tokens_to_process())
                .map_err(|_| FerrumError::config("vNext prefill chunk exceeds u64"))?,
            u64::try_from(chunk.total_prompt_tokens())
                .map_err(|_| FerrumError::config("vNext prefill prompt exceeds u64"))?,
        )
        .map_err(|error| FerrumError::config(error.to_string()))?;
        program_specs.push(
            ReusableExecutionProgramSpec::new(packed_class.clone(), shape)
                .map_err(|error| FerrumError::config(error.to_string()))?,
        );
    }
    let program_policy = match capture_config.preparation {
        ReusableExecutionPreparationMode::OnDemand => {
            ReusableExecutionProgramPolicy::exact_on_demand(program_specs)
        }
        ReusableExecutionPreparationMode::StartupAndOnDemand => {
            ReusableExecutionProgramPolicy::exact_startup_and_on_demand(
                REUSABLE_EXECUTION_WARMUP_PASSES,
                REUSABLE_EXECUTION_CAPTURE_PASSES,
                REUSABLE_EXECUTION_REPLAY_VALIDATION_PASSES,
                program_specs,
            )
        }
        ReusableExecutionPreparationMode::Auto | ReusableExecutionPreparationMode::Startup => {
            ReusableExecutionProgramPolicy::exact_startup_sealed(
                REUSABLE_EXECUTION_WARMUP_PASSES,
                REUSABLE_EXECUTION_CAPTURE_PASSES,
                REUSABLE_EXECUTION_REPLAY_VALIDATION_PASSES,
                program_specs,
            )
        }
    }
    .and_then(|policy| policy.with_on_demand_admission(on_demand_admission))
    .map_err(|error| FerrumError::config(error.to_string()))?;
    policy = policy
        .with_program_policy(program_policy)
        .map_err(|error| FerrumError::config(error.to_string()))?;
    if let Some(maximum) = capture_config.maximum_executables_per_lane {
        policy = policy
            .with_maximum_executables_per_lane(maximum)
            .map_err(|error| FerrumError::config(error.to_string()))?;
    }
    Ok(VNextReusableExecutionPolicyResolution {
        policy,
        capture: Some(VNextReusableExecutionCaptureResolution {
            source,
            admission_maximum_decode_width: maximum_width,
            requested_decode_widths,
            effective_decode_widths,
            reduction_reason,
        }),
    })
}

/// Typed lifetime policy for values observed after a terminal device fence.
/// Product plans do not pay for all-node diagnostic retention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum VNextPlanObservationPolicy {
    Product,
    /// Derives a diagnostic observation plan from the same family, catalog,
    /// policy, providers, and dispatch contracts. Its memory layout and plan
    /// hash intentionally differ from the product plan because outputs remain
    /// live until terminal readback.
    DeterminismTerminalWitnesses,
}

impl VNextPlanObservationPolicy {
    pub(super) fn apply(
        self,
        family: &PreparedModelFamily,
        options: &mut ProgramPlanCompileOptions,
    ) -> Result<()> {
        match self {
            Self::Product => Ok(()),
            Self::DeterminismTerminalWitnesses => options
                .retain_all_outputs_for_determinism(family)
                .map_err(|error| {
                    FerrumError::model(format!(
                        "vNext determinism terminal-witness retention: {error}"
                    ))
                }),
        }
    }

    pub(super) fn validate_compilation(
        self,
        family: &PreparedModelFamily,
        compilation: &ProgramPlanCompilation,
    ) -> Result<()> {
        if self == Self::Product {
            return Ok(());
        }
        let expected = CompletionRetentionSpec::for_determinism_outputs(family)
            .map_err(|error| FerrumError::model(error.to_string()))?;
        let retained = compilation
            .executable()
            .execution_plan()
            .payload()
            .retained_completion_values()
            .iter()
            .map(|value| value.value_id().clone())
            .collect::<BTreeSet<_>>();
        if compilation.completion_retention() != &expected || retained != *expected.values() {
            return Err(FerrumError::internal(
                "vNext determinism compilation did not retain every operation output exactly once",
            ));
        }
        Ok(())
    }
}

pub(super) fn budget_reusable_decode_seed_prefill(
    chunks: &mut Vec<PrefillChunk>,
    prepare_device_programs: bool,
) -> Result<()> {
    if prepare_device_programs {
        chunks.push(PrefillChunk::new(0, 1, 1)?);
    }
    Ok(())
}

/// Typed executor policy resolved before plan compilation. None of these
/// values are inferred from a model name, GPU name, or hidden environment
/// combination.
#[derive(Debug, Clone)]
pub struct ProgramExecutorConfig {
    pub maximum_model_tokens: usize,
    pub weight_arena_packing: ferrum_runtime::WeightArenaPacking,
    pub startup_memory_plan: Option<ferrum_types::StartupMemoryPlan>,
    pub pool_preparation: ferrum_types::RuntimePoolPreparation,
    pub static_initialization: StaticInitializationPolicy,
    pub runtime_policy: ResolvedRuntimePolicy,
    pub invocation_preparation_strategy: InvocationPreparationStrategy,
    pub completion_readback_policy: ferrum_types::CompletionReadbackPolicy,
    pub sampling_readback_mode: SamplingReadbackMode,
    pub device_reusable_execution_enabled: bool,
    pub device_reusable_execution_decode_only: bool,
    pub reusable_execution_prefill_chunks: Vec<PrefillChunk>,
    pub(super) reusable_execution_capture_resolution:
        Option<VNextReusableExecutionCaptureResolution>,
    pub diagnostic_fault: Option<VNextDiagnosticFault>,
    pub diagnostic_output_capture: Option<ferrum_types::RetainedOutputCaptureConfig>,
    pub(super) plan_observation: VNextPlanObservationPolicy,
}

impl ProgramExecutorConfig {
    /// Extra causal inputs remain current-wave managed uploads. Only decode
    /// segments may be captured, after real input-bearing work has arrived.
    pub(super) fn supports_causal_input_replay(&self) -> bool {
        self.device_reusable_execution_decode_only
            && self
                .runtime_policy
                .reusable_execution_policy()
                .and_then(|policy| policy.program_policy())
                .is_some_and(|policy| {
                    policy.preparation() == ReusableExecutionProgramPreparation::OnDemand
                })
    }

    pub fn from_engine_config<R: DeviceRuntime>(
        engine: &EngineConfig,
        info: &ModelInfo,
        runtime: &R,
    ) -> Result<Self> {
        Self::from_engine_config_with_prefill_chunks(
            engine,
            info,
            runtime,
            &[],
            VNextPlanObservationPolicy::Product,
        )
    }

    pub fn for_determinism_collection<R: DeviceRuntime>(
        engine: &EngineConfig,
        info: &ModelInfo,
        runtime: &R,
    ) -> Result<Self> {
        // This diagnostic requests a fixed eager/replay matrix immediately
        // after preparation. Its automatic mode must prepare that matrix even
        // when product requests would normally populate the cache on demand.
        let mut engine = engine.clone();
        match engine.backend.reusable_execution_capture.preparation {
            ReusableExecutionPreparationMode::Auto => {
                engine.backend.reusable_execution_capture.preparation =
                    ReusableExecutionPreparationMode::Startup;
            }
            ReusableExecutionPreparationMode::Startup => {}
            ReusableExecutionPreparationMode::OnDemand
            | ReusableExecutionPreparationMode::StartupAndOnDemand => {
                return Err(FerrumError::config(
                    "fixed determinism collection requires startup-sealed reusable execution preparation",
                ))
            }
        }
        let required_chunks = [
            PrefillChunk::new(0, 1, 1)?,
            PrefillChunk::new(0, 4, 4)?,
            PrefillChunk::new(4, 4, 8)?,
        ];
        let config = Self::from_engine_config_with_prefill_chunks(
            &engine,
            info,
            runtime,
            &required_chunks,
            VNextPlanObservationPolicy::DeterminismTerminalWitnesses,
        )?;
        if config.runtime_policy.memory().maximum_active_sequences
            < u32::try_from(MAX_DETERMINISM_PARTICIPANTS)
                .map_err(|_| FerrumError::config("determinism width exceeds u32"))?
            || config.runtime_policy.admission().maximum_scheduled_tokens
                < u64::try_from(MAX_DETERMINISM_PARTICIPANTS)
                    .map_err(|_| FerrumError::config("determinism width exceeds u64"))?
        {
            return Err(FerrumError::config(format!(
                "vNext determinism collection requires at least {MAX_DETERMINISM_PARTICIPANTS} active sequences and scheduled tokens"
            )));
        }
        Ok(config)
    }

    fn from_engine_config_with_prefill_chunks<R: DeviceRuntime>(
        engine: &EngineConfig,
        info: &ModelInfo,
        runtime: &R,
        additional_prefill_chunks: &[PrefillChunk],
        plan_observation: VNextPlanObservationPolicy,
    ) -> Result<Self> {
        let descriptor = runtime.descriptor();
        descriptor
            .validate()
            .map_err(|error| FerrumError::config(format!("invalid vNext runtime: {error}")))?;

        let maximum_model_tokens = engine
            .runtime
            .max_model_len
            .unwrap_or(info.max_sequence_length)
            .min(info.max_sequence_length);
        if maximum_model_tokens == 0 {
            return Err(FerrumError::config(
                "vNext maximum model length must be greater than zero",
            ));
        }

        let memory_budget = engine
            .memory
            .resolve_capacity_budget(descriptor.total_memory_bytes)
            .map_err(FerrumError::config)?;

        let maximum_active_sequences = u32::try_from(engine.scheduler.max_running_requests)
            .map_err(|_| {
                FerrumError::config("scheduler.max_running_requests exceeds the vNext limit")
            })?;
        let maximum_queue_depth =
            u32::try_from(engine.scheduler.max_waiting_requests).map_err(|_| {
                FerrumError::config("scheduler.max_waiting_requests exceeds the vNext limit")
            })?;
        let maximum_scheduled_tokens = u64::try_from(engine.batching.max_num_batched_tokens)
            .map_err(|_| {
                FerrumError::config("batching.max_num_batched_tokens exceeds the vNext limit")
            })?;
        let scheduling = match engine.scheduler.policy {
            SchedulingPolicy::ContinuousBatch => SchedulingDiscipline::FirstReady,
        };
        let dynamic_storage_profile_order = descriptor
            .dynamic_storage_profiles
            .iter()
            .copied()
            .collect::<Vec<_>>();

        let device_reusable_execution_supported = descriptor
            .capabilities
            .iter()
            .any(|capability| capability.as_str() == DEVICE_REUSABLE_EXECUTION_CAPABILITY_ID);
        let prepare_device_programs =
            engine.backend.enable_reusable_execution && device_reusable_execution_supported;
        let mut capture_config = engine.backend.reusable_execution_capture.clone();
        let requested_preparation = capture_config.preparation;
        if engine.backend.enable_reusable_execution {
            capture_config.preparation = capture_config
                .preparation
                .resolve(descriptor.capabilities.iter().any(|capability| {
                    capability.as_str() == DEVICE_ON_DEMAND_REUSABLE_EXECUTION_CAPABILITY_ID
                }))
                .map_err(FerrumError::config)?;
        }
        let decode_only =
            capture_config.scope == ferrum_types::ReusableExecutionCaptureScope::DecodeOnly;
        if prepare_device_programs
            && decode_only
            && capture_config.preparation != ReusableExecutionPreparationMode::OnDemand
        {
            return Err(FerrumError::config(
                "decode-only reusable execution requires on-demand preparation",
            ));
        }
        let mut reusable_execution_prefill_chunks = [
            engine.scheduler.prefill_step_chunk,
            engine.scheduler.active_decode_prefill_chunk,
        ]
        .into_iter()
        .flatten()
        .filter_map(|token_count| {
            let token_count = token_count
                .min(engine.batching.max_num_batched_tokens)
                .min(maximum_model_tokens);
            (token_count > 0).then_some(token_count)
        })
        .map(|token_count| PrefillChunk::new(0, token_count, token_count))
        .collect::<Result<Vec<_>>>()?;
        reusable_execution_prefill_chunks.extend_from_slice(additional_prefill_chunks);
        if decode_only {
            reusable_execution_prefill_chunks.clear();
        }
        // Decode startup admission executes this exact prefill before the
        // synthetic sequence can participate in capture. Budget it in the
        // immutable program policy instead of observing an unplanned case.
        budget_reusable_decode_seed_prefill(
            &mut reusable_execution_prefill_chunks,
            prepare_device_programs && !decode_only,
        )?;
        if reusable_execution_prefill_chunks.iter().any(|chunk| {
            !chunk.is_final()
                || chunk.total_prompt_tokens() > maximum_model_tokens
                || chunk.tokens_to_process() > engine.batching.max_num_batched_tokens
        }) {
            return Err(FerrumError::config(
                "vNext reusable prefill capture requires a final chunk within model and scheduled-token limits",
            ));
        }
        reusable_execution_prefill_chunks.sort_unstable_by(|left, right| {
            right
                .tokens_to_process()
                .cmp(&left.tokens_to_process())
                .then_with(|| left.tokens_processed().cmp(&right.tokens_processed()))
                .then_with(|| left.total_prompt_tokens().cmp(&right.total_prompt_tokens()))
        });
        reusable_execution_prefill_chunks.dedup();
        // Workspace buckets remain backend-independent capacity policy. The
        // exact device-program matrix is attached only when this runtime will
        // prepare it, and becomes part of the resolved policy fingerprint.
        let reusable_execution_resolution = resolve_reusable_execution_policy(
            maximum_active_sequences,
            maximum_scheduled_tokens,
            maximum_model_tokens,
            &reusable_execution_prefill_chunks,
            &capture_config,
            resolve_reusable_capture_admission(requested_preparation, capture_config.preparation),
            prepare_device_programs,
        )?;
        let reusable_execution_policy = Some(reusable_execution_resolution.policy);
        let reusable_execution_capture_resolution = reusable_execution_resolution.capture;
        let execution_determinism = if prepare_device_programs {
            ExecutionDeterminismRequirement::BitwiseSameRuntimeWithReplay
        } else {
            ExecutionDeterminismRequirement::BitwiseSameRuntime
        };
        let attention_execution = resolve_runtime_attention_authority(
            engine.runtime.attention_execution_policy,
            descriptor.capabilities.iter().any(|capability| {
                capability.as_str() == DEVICE_NATIVE_ADAPTIVE_ATTENTION_CAPABILITY_ID
            }),
            runtime.attention_execution_policy(),
        )?;

        let runtime_policy = ResolvedRuntimePolicy::new(
            POLICY_ID,
            POLICY_VERSION,
            scheduling,
            RuntimeMemoryPolicy {
                checkpoint_capacity: engine
                    .runtime
                    .prefix_state_cache_enabled
                    .then(|| {
                        CheckpointCapacityPolicy::new(
                            memory_budget.capacity_bytes - memory_budget.reserve_bytes,
                        )
                    })
                    .transpose()
                    .map_err(|error| FerrumError::config(error.to_string()))?,
                capacity_bytes: memory_budget.capacity_bytes,
                reserve_bytes: memory_budget.reserve_bytes,
                maximum_active_sequences,
                dynamic_storage_profile_order,
            },
            AdmissionPolicy {
                maximum_queue_depth,
                maximum_scheduled_tokens,
                sequence_fit_policy: resolved_sequence_fit_policy(
                    engine.scheduler.sequence_fit_policy,
                ),
                sequence_backing_growth: resolved_sequence_backing_growth(
                    engine.runtime.sequence_backing_growth,
                ),
                allow_defer: true,
                cancellation_check_interval_steps: DEFAULT_CANCELLATION_CHECK_INTERVAL_STEPS,
            },
            attention_execution,
            execution_determinism,
            reusable_execution_policy,
        )
        .map_err(|error| FerrumError::config(format!("invalid vNext policy: {error}")))?;
        let static_initialization = StaticInitializationPolicy::new(
            DEFAULT_STATIC_STAGING_BYTES,
            DEFAULT_STATIC_COMMANDS_PER_BATCH,
        )
        .map_err(|error| FerrumError::config(error.to_string()))?;
        let diagnostic_fault = engine.runtime.vnext_diagnostic_fault;
        if diagnostic_fault.is_some()
            && (engine.runtime.profile_detail != ObservabilityProfileDetail::Latency
                || engine.runtime.profile_jsonl.is_none()
                || !matches!(
                    engine.runtime.profile_entrypoint,
                    Some(ProfileEntrypoint::Run | ProfileEntrypoint::Serve)
                ))
        {
            return Err(FerrumError::config(
                "vNext diagnostic faults require a product run/serve latency profile and --profile-jsonl",
            ));
        }

        Ok(Self {
            maximum_model_tokens,
            weight_arena_packing: engine.memory.weight_arena_target_bytes.map_or(
                ferrum_runtime::WeightArenaPacking::ByElementType,
                |target_bytes| ferrum_runtime::WeightArenaPacking::Bounded { target_bytes },
            ),
            startup_memory_plan: engine.runtime.startup_memory_plan.clone(),
            pool_preparation: engine.runtime.pool_preparation,
            static_initialization,
            runtime_policy,
            invocation_preparation_strategy: engine.runtime.invocation_preparation_strategy,
            completion_readback_policy: engine.runtime.completion_readback_policy,
            sampling_readback_mode: engine.runtime.sampling_readback_mode,
            device_reusable_execution_enabled: engine.backend.enable_reusable_execution,
            device_reusable_execution_decode_only: capture_config.scope
                == ferrum_types::ReusableExecutionCaptureScope::DecodeOnly,
            reusable_execution_prefill_chunks,
            reusable_execution_capture_resolution,
            diagnostic_fault,
            diagnostic_output_capture: engine.runtime.diagnostic_output_capture.clone(),
            plan_observation,
        })
    }
}
