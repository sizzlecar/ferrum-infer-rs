//! Startup auto-configuration and selector decision trace types.
//!
//! This is the typed control-plane surface for gradually replacing M3 shell
//! env bundles with validated model/hardware/workload driven selections.

#[cfg(test)]
use crate::RuntimeConfigEntry;
use crate::{
    AttentionExecutionPolicy, ExecutionPlanningModel, RuntimeConfigEffect, RuntimeConfigSnapshot,
    RuntimeConfigSource,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

mod attention;
mod capacity_defaults;
mod decode_policy;
mod execution_defaults;
mod execution_policy;
mod inputs;
mod overrides;
mod report;
mod scheduling;
mod validation;

#[cfg(test)]
use overrides::auto_config_source_from_runtime;

pub use inputs::{
    CompiledKernelFeatures, CompiledNativeOperatorArtifact, HardwareCapabilities,
    ModelCapabilities, MoeCapabilities, SelectedKvCacheLayout, WorkloadPriority, WorkloadProfile,
    M3_QWEN3_30B_A3B_INT4_PRESET, QWEN25_72B_GPTQ_INT4_2X4090_LAYER_SPLIT_PRESET,
};

const DEFAULT_KV_BLOCK_SIZE_TOKENS: usize = 16;
const GIB: u64 = 1024 * 1024 * 1024;
const FA2_NATIVE_MANIFEST_KEY: &str = "FERRUM_FA2_NATIVE_MANIFEST";
const FA2_NATIVE_ARTIFACT_KEY: &str = "FERRUM_FA2_NATIVE_ARTIFACT";
const FA2_NATIVE_SOURCE_SHA256_KEY: &str = "FERRUM_FA2_NATIVE_SOURCE_SHA256";
const FA2_NATIVE_INPUTS_SHA256_KEY: &str = "FERRUM_FA2_NATIVE_INPUTS_SHA256";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedFerrumConfig {
    pub schema_version: u32,
    pub preset: Option<String>,
    // Retain the historical observation field for stored configs/reports.
    #[serde(default, rename = "execution_resource_authority")]
    pub execution_planning_model: ExecutionPlanningModel,
    #[serde(default)]
    pub selected_kv_cache_layout: SelectedKvCacheLayout,
    #[serde(default)]
    pub requested_attention_policy: Option<AttentionExecutionPolicy>,
    #[serde(default)]
    pub compiled_attention_policy: Option<AttentionExecutionPolicy>,
    pub runtime_config: RuntimeConfigSnapshot,
    pub model_capabilities: ModelCapabilities,
    pub hardware_capabilities: HardwareCapabilities,
    pub workload_profile: WorkloadProfile,
    pub decisions: Vec<AutoConfigDecision>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub startup_memory_plan: Option<crate::StartupMemoryPlan>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutoConfigDecision {
    pub schema_version: u32,
    pub selection: String,
    pub selected: String,
    pub source: AutoConfigSource,
    pub source_key: Option<String>,
    pub candidates: Vec<String>,
    pub rejected: Vec<RejectedCandidate>,
    pub affects: Vec<RuntimeConfigEffect>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RejectedCandidate {
    pub value: String,
    pub reason: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutoConfigSource {
    Default,
    Cli,
    ConfigFile,
    Env,
    ScriptCase,
    ModelMetadata,
    HardwareCapability,
    MemoryProfile,
    WorkloadPreset,
    CompiledFeature,
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum AutoConfigError {
    #[error("{key}: invalid override: {reason}")]
    InvalidOverride { key: String, reason: String },
    #[error("{selection}: unsupported combination: {reason}")]
    UnsupportedCombination { selection: String, reason: String },
}

#[derive(Clone)]
pub struct FerrumConfigBuilder {
    runtime_config: RuntimeConfigSnapshot,
    model: ModelCapabilities,
    hardware: HardwareCapabilities,
    workload: WorkloadProfile,
    execution_planning_model: ExecutionPlanningModel,
    selected_kv_cache_layout: SelectedKvCacheLayout,
}

impl FerrumConfigBuilder {
    pub fn new(runtime_config: RuntimeConfigSnapshot) -> Self {
        Self {
            runtime_config,
            model: ModelCapabilities::unknown(),
            hardware: HardwareCapabilities::unknown(),
            workload: WorkloadProfile::default(),
            execution_planning_model: ExecutionPlanningModel::ExecutorManaged,
            selected_kv_cache_layout: SelectedKvCacheLayout::Unknown,
        }
    }

    pub fn m3_qwen3_30b_a3b_int4(runtime_config: RuntimeConfigSnapshot) -> Self {
        Self::new(runtime_config)
            .with_model_capabilities(ModelCapabilities::qwen3_30b_a3b_gptq_int4())
            .with_hardware_capabilities(HardwareCapabilities::rtx4090_cuda(
                CompiledKernelFeatures::m3_fast_path_without_fa2(),
            ))
            .with_workload_profile(WorkloadProfile::m3_qwen3_30b_a3b_int4())
    }

    pub fn with_model_capabilities(mut self, model: ModelCapabilities) -> Self {
        self.model = model;
        self
    }

    pub fn with_hardware_capabilities(mut self, hardware: HardwareCapabilities) -> Self {
        self.hardware = hardware;
        self
    }

    pub fn with_workload_profile(mut self, workload: WorkloadProfile) -> Self {
        self.workload = workload;
        self
    }

    pub fn with_execution_planning_model(mut self, authority: ExecutionPlanningModel) -> Self {
        self.execution_planning_model = authority;
        self
    }

    /// The caller must use the same cold selector as its actual model allocator.
    /// Compiled-runtime layouts are admitted by their plan and remain Unknown here.
    pub fn with_selected_kv_cache_layout(mut self, layout: SelectedKvCacheLayout) -> Self {
        self.selected_kv_cache_layout = layout;
        self
    }

    pub fn resolve(self) -> Result<ResolvedFerrumConfig, AutoConfigError> {
        if let Err((key, reason)) = self.runtime_config.validate_retired_options() {
            return self.invalid(key, reason);
        }
        if self.selected_kv_cache_layout.block_size_tokens() == Some(0) {
            return self.invalid(
                "selected_kv_cache_layout",
                "paged block size must be positive",
            );
        }
        if self.execution_planning_model == ExecutionPlanningModel::CompiledPlan
            && self.selected_kv_cache_layout != SelectedKvCacheLayout::Unknown
        {
            return self.invalid(
                "selected_kv_cache_layout",
                "compiled runtime capacity belongs to its actual plan",
            );
        }
        let mut decisions = Vec::new();
        let cuda_backend = self.is_cuda_backend();
        let plan_runtime = self.execution_planning_model == ExecutionPlanningModel::CompiledPlan;
        if plan_runtime {
            for key in [
                "FERRUM_USE_VLLM_PAGED_ATTN",
                "FERRUM_VLLM_PAGED_ATTN_V1_SHORT",
            ] {
                if self.entry(key).is_some() {
                    return Err(AutoConfigError::InvalidOverride {
                        key: key.to_owned(),
                        reason: format!(
                            "legacy attention control does not apply to CompiledPlan; use FERRUM_ATTENTION_POLICY=auto|portable|native-adaptive"
                        ),
                    });
                }
            }
        }
        let plan_attention = plan_runtime
            .then(|| self.resolve_plan_attention_policy())
            .transpose()?;
        // Any CUDA GPTQ/INT4 MoE model gets the vLLM-Marlin fast MoE path when
        // the kernel is compiled — not only the m3 bench preset. `ferrum run`
        // resolves with the serving-default workload (not the m3 preset), so
        // without this it silently fell back to the slow host-route MoE
        // (~9.7 vs ~59 tok/s on a 4090 for Qwen3-30B-A3B). Capability-gated,
        // never model-name-gated.
        let cuda_gptq_moe = cuda_backend
            && self.model.moe.is_some()
            && self.model.quantization.as_deref().is_some_and(|q| {
                let q = q.to_ascii_lowercase();
                q.contains("gptq") || q.contains("int4")
            });
        let cuda_qwen_moe = cuda_backend
            && self.model.moe.is_some()
            && qwen_moe_architecture_uses_vllm_paged_attn(&self.model.architecture);
        let use_vllm_paged_attn = self.bool_value(
            "FERRUM_USE_VLLM_PAGED_ATTN",
            (self.workload.is_m3_preset() || cuda_qwen_moe)
                && cuda_backend
                && self.hardware.compiled_features.vllm_paged_attn,
            AutoConfigSource::WorkloadPreset,
        )?;
        let fa_layout =
            self.bool_value("FERRUM_FA_LAYOUT_VARLEN", false, AutoConfigSource::Default)?;
        let fa2_source = self.bool_value("FERRUM_FA2_SOURCE", false, AutoConfigSource::Default)?;
        let shim_present = self.raw("FERRUM_FA2_DIRECT_FFI_SHIM").is_some();
        let fa2_direct_ffi = self.bool_value(
            "FERRUM_FA2_DIRECT_FFI",
            shim_present,
            if shim_present {
                AutoConfigSource::Env
            } else {
                AutoConfigSource::Default
            },
        )?;
        let fa2_native_manifest = self.optional_string_value(FA2_NATIVE_MANIFEST_KEY)?;
        let fa2_native_artifact = self.optional_string_value(FA2_NATIVE_ARTIFACT_KEY)?;
        let fa2_native_source_sha256 = self.optional_string_value(FA2_NATIVE_SOURCE_SHA256_KEY)?;
        let fa2_native_inputs_sha256 = self.optional_string_value(FA2_NATIVE_INPUTS_SHA256_KEY)?;
        let vllm_v1_short = self.bool_value(
            "FERRUM_VLLM_PAGED_ATTN_V1_SHORT",
            use_vllm_paged_attn.value && self.model.head_dim.unwrap_or(128) <= 128,
            AutoConfigSource::Default,
        )?;
        let vllm_moe = self.bool_value(
            "FERRUM_VLLM_MOE",
            (cuda_gptq_moe || (self.workload.is_m3_preset() && cuda_backend))
                && self.hardware.compiled_features.vllm_moe_marlin,
            AutoConfigSource::WorkloadPreset,
        )?;
        let pair_ids = self.bool_value(
            "FERRUM_VLLM_MOE_PAIR_IDS",
            vllm_moe.value,
            AutoConfigSource::WorkloadPreset,
        )?;
        let batched_graph =
            self.bool_value("FERRUM_BATCHED_GRAPH", false, AutoConfigSource::Default)?;
        let reusable_execution = self.bool_value(
            "FERRUM_REUSABLE_EXECUTION",
            cuda_backend
                && self.hardware.graph_support
                && self.hardware.compiled_features.cuda_graph,
            AutoConfigSource::HardwareCapability,
        )?;
        let unified_graph =
            self.bool_value("FERRUM_UNIFIED_GRAPH", false, AutoConfigSource::Default)?;
        let unified_graph_layers_only = self.bool_value(
            "FERRUM_UNIFIED_GRAPH_LAYERS_ONLY",
            false,
            AutoConfigSource::Default,
        )?;
        let unified_graph_lm_head_eager = self.bool_value(
            "FERRUM_UNIFIED_GRAPH_LM_HEAD_EAGER",
            false,
            AutoConfigSource::Default,
        )?;
        let greedy = self.bool_value(
            "FERRUM_GREEDY_ARGMAX",
            (cuda_backend || self.hardware.backend.eq_ignore_ascii_case("metal"))
                && self.hardware.compiled_features.greedy_argmax,
            AutoConfigSource::HardwareCapability,
        )?;
        let prefix_cache = self.bool_value(
            "FERRUM_PREFIX_CACHE",
            false,
            if self.workload.is_m3_preset() {
                AutoConfigSource::WorkloadPreset
            } else {
                AutoConfigSource::Default
            },
        )?;
        let default_max_sequences = self.default_max_sequences();
        let mut max_sequences = self.usize_value(
            "FERRUM_PAGED_MAX_SEQS",
            default_max_sequences.value,
            default_max_sequences.source,
        )?;
        if plan_runtime
            && !matches!(
                max_sequences.source,
                AutoConfigSource::Cli
                    | AutoConfigSource::Env
                    | AutoConfigSource::ConfigFile
                    | AutoConfigSource::ScriptCase
            )
        {
            if let Some(batch) = self.optional_usize_value("FERRUM_MAX_BATCHED_TOKENS")? {
                // A configured batch bounds automatic decode width. Explicit
                // concurrency still reaches validation unchanged.
                max_sequences.value = max_sequences.value.min(batch.value.max(1));
            }
        }
        let default_kv_blocks = self.default_kv_blocks(&max_sequences);
        let kv_blocks = self.usize_value(
            "FERRUM_KV_MAX_BLOCKS",
            default_kv_blocks.value,
            default_kv_blocks.source,
        )?;
        let default_max_batched_tokens =
            self.default_max_batched_tokens(&max_sequences, &kv_blocks);
        let max_batched_tokens = self.usize_value(
            "FERRUM_MAX_BATCHED_TOKENS",
            default_max_batched_tokens.value,
            default_max_batched_tokens.source,
        )?;
        let max_model_len = self
            .optional_usize_value("FERRUM_MAX_MODEL_LEN")?
            .or_else(|| {
                plan_runtime
                    .then_some(self.model.max_context_len)
                    .flatten()
                    .map(|value| ResolvedValue {
                        value,
                        source: AutoConfigSource::ModelMetadata,
                        source_key: None,
                    })
            });
        let default_prefill_first_until_active =
            self.default_prefill_first_until_active(&max_sequences);
        let default_active_decode_prefill_chunk =
            self.default_active_decode_prefill_chunk(&max_sequences);
        if !plan_runtime {
            self.validate_attention(
                use_vllm_paged_attn.value,
                fa_layout.value,
                fa2_source.value,
                fa2_direct_ffi.value,
                shim_present,
                vllm_v1_short.value,
            )?;
            self.validate_fa2_native_artifact(
                fa2_native_manifest.as_ref(),
                fa2_native_artifact.as_ref(),
                fa2_native_source_sha256.as_ref(),
                fa2_native_inputs_sha256.as_ref(),
                fa2_source.value,
                fa2_direct_ffi.value,
            )?;
        }
        self.validate_moe(vllm_moe.value, pair_ids.value)?;
        self.validate_batched_graph(batched_graph.value)?;
        self.validate_unified_graph(
            unified_graph.value,
            unified_graph_layers_only.value,
            unified_graph_lm_head_eager.value,
        )?;
        self.validate_memory(
            kv_blocks.value,
            max_sequences.value,
            max_batched_tokens.value,
            max_model_len.as_ref().map(|value| value.value),
        )?;
        self.validate_dtypes()?;
        self.validate_layer_split_pipeline_mode()?;
        self.validate_sampling(greedy.value)?;

        if let Some((_, compiled_attention)) = plan_attention.as_ref() {
            decisions.push(self.plan_attention_execution_decision(compiled_attention));
            decisions.push(self.plan_attention_phase_decision(
                "attention_prefill_mixed_backend",
                compiled_attention,
            ));
            decisions.push(
                self.plan_attention_phase_decision("attention_decode_backend", compiled_attention),
            );
        } else {
            decisions.push(self.attention_prefill_decision(
                use_vllm_paged_attn.clone(),
                fa_layout,
                fa2_source,
                fa2_direct_ffi,
            ));
            decisions.push(self.fa2_native_artifact_decision(
                fa2_native_manifest.as_ref(),
                fa2_native_artifact.as_ref(),
            ));
            decisions.push(self.fa2_native_runtime_selection_decision(
                fa2_native_manifest.as_ref(),
                fa2_native_artifact.as_ref(),
            ));
            decisions.push(
                self.attention_decode_decision(use_vllm_paged_attn.clone(), vllm_v1_short.clone()),
            );
        }
        // Materialize the auto-resolved fast-path MoE knobs into the effective
        // config BEFORE moe_decision consumes them, so they reach the model
        // (which reads FERRUM_*, not the decisions). Only auto-derived values —
        // user/env entries are already present. Without this, `ferrum run`'s
        // non-preset path resolved FERRUM_VLLM_MOE as a decision only and the
        // model never saw it (~9.7 vs ~59 tok/s on a 4090 for Qwen3-30B-A3B).
        let execution = self.resolve_execution_defaults(
            reusable_execution.value,
            plan_attention.as_ref().map(|(_, compiled)| compiled.value),
        )?;
        let mut runtime_config = execution.runtime_config.clone();
        // Native resource selection is one typed decision. A diagnostic-only
        // decision must never leave the engine running a different default.
        if plan_runtime {
            for (key, resolved) in [
                ("FERRUM_PAGED_MAX_SEQS", Some(&max_sequences)),
                ("FERRUM_MAX_BATCHED_TOKENS", Some(&max_batched_tokens)),
                ("FERRUM_MAX_MODEL_LEN", max_model_len.as_ref()),
            ] {
                if let Some(resolved) = resolved {
                    let value = resolved.value.to_string();
                    if self
                        .entry(key)
                        .is_none_or(|entry| entry.effective_value != value)
                    {
                        runtime_config.upsert(
                            key,
                            value,
                            if let Some(entry) = self.entry(key) {
                                entry.source
                            } else if resolved.source == AutoConfigSource::HardwareCapability {
                                RuntimeConfigSource::MemoryProfile
                            } else {
                                RuntimeConfigSource::Default
                            },
                        );
                    }
                }
            }
        }
        let legacy_attention_values = [
            ("FERRUM_USE_VLLM_PAGED_ATTN", &use_vllm_paged_attn),
            ("FERRUM_VLLM_PAGED_ATTN_V1_SHORT", &vllm_v1_short),
        ];
        for (key, resolved) in legacy_attention_values
            .into_iter()
            .filter(|_| !plan_runtime)
            .chain([
                ("FERRUM_VLLM_MOE", &vllm_moe),
                ("FERRUM_VLLM_MOE_PAIR_IDS", &pair_ids),
                ("FERRUM_BATCHED_GRAPH", &batched_graph),
                ("FERRUM_REUSABLE_EXECUTION", &reusable_execution),
                ("FERRUM_UNIFIED_GRAPH", &unified_graph),
                (
                    "FERRUM_UNIFIED_GRAPH_LAYERS_ONLY",
                    &unified_graph_layers_only,
                ),
                (
                    "FERRUM_UNIFIED_GRAPH_LM_HEAD_EAGER",
                    &unified_graph_lm_head_eager,
                ),
                ("FERRUM_GREEDY_ARGMAX", &greedy),
            ])
        {
            if self.entry(key).is_none() {
                runtime_config.upsert(
                    key,
                    if resolved.value { "1" } else { "0" },
                    RuntimeConfigSource::MemoryProfile,
                );
            }
        }
        if self.entry("FERRUM_ATTENTION_POLICY").is_none() {
            if let Some((_, compiled_attention)) = plan_attention.as_ref() {
                runtime_config.upsert(
                    "FERRUM_ATTENTION_POLICY",
                    compiled_attention.value.as_runtime_value(),
                    RuntimeConfigSource::Default,
                );
            }
        }
        if let Some(until) = default_prefill_first_until_active.as_ref() {
            if self
                .entry("FERRUM_SCHED_PREFILL_FIRST_UNTIL_ACTIVE")
                .is_none()
                && self.entry("FERRUM_SCHED_PROMPT_TOKEN_ESTIMATE").is_none()
            {
                runtime_config.upsert(
                    "FERRUM_SCHED_PREFILL_FIRST_UNTIL_ACTIVE",
                    until.value.to_string(),
                    RuntimeConfigSource::Default,
                );
            }
        }
        if let Some(chunk) = default_active_decode_prefill_chunk.as_ref() {
            if self.entry("FERRUM_ACTIVE_DECODE_PREFILL_CHUNK").is_none() {
                runtime_config.upsert(
                    "FERRUM_ACTIVE_DECODE_PREFILL_CHUNK",
                    chunk.value.to_string(),
                    RuntimeConfigSource::Default,
                );
            }
        }
        decisions.push(self.moe_decision(vllm_moe));
        decisions.push(self.reusable_execution_decision(reusable_execution));
        decisions.push(self.decode_graph_decision(
            batched_graph,
            unified_graph,
            unified_graph_layers_only,
            unified_graph_lm_head_eager,
        ));
        decisions.push(self.scalar_decision(
            "kv_block_count",
            kv_blocks,
            RuntimeConfigEffect::Memory,
        ));
        decisions.push(self.scalar_decision(
            "max_sequences",
            max_sequences,
            RuntimeConfigEffect::Memory,
        ));
        decisions.push(self.scalar_decision(
            "max_batched_tokens",
            max_batched_tokens,
            RuntimeConfigEffect::Performance,
        ));
        if let Some(max_model_len) = max_model_len {
            decisions.push(self.scalar_decision(
                "max_model_len",
                max_model_len,
                RuntimeConfigEffect::Memory,
            ));
        }
        decisions.push(self.prefix_cache_decision(prefix_cache));
        decisions.push(self.scheduler_decision(
            default_prefill_first_until_active,
            default_active_decode_prefill_chunk,
        )?);
        // Validate and describe the same resolved values that reach the engine.
        // In particular, dependent defaults must not re-read absent raw entries.
        let mut execution_decisions = vec![
            execution.prefill_decode_execution_decision()?,
            execution.invocation_preparation_strategy_decision()?,
            execution.sampling_readback_mode_decision()?,
            execution.program_binding_upload_strategy_decision()?,
            execution.completion_readback_policy_decision()?,
            execution.segment_binding_owner_view_mode_decision()?,
            execution.causal_decode_attention_grouping_decision(
                plan_attention.as_ref().map(|(_, compiled)| compiled.value),
            )?,
            execution.causal_decode_preparation_mode_decision(
                plan_attention.as_ref().map(|(_, compiled)| compiled.value),
            )?,
            execution.causal_decode_kv_reuse_decision()?,
            execution.sequence_backing_growth_decision()?,
            execution.runtime_pool_preparation_decision()?,
            execution.q4_mmvq_weight_decode_decision()?,
            execution.q5_mmvq_weight_decode_decision()?,
            execution.q8_projection_weight_preparation_decision()?,
        ];
        for decision in &mut execution_decisions {
            if decision
                .source_key
                .as_deref()
                .is_some_and(|key| self.entry(key).is_none())
            {
                decision.source_key = None;
            }
        }
        decisions.extend(execution_decisions);
        decisions.push(self.sampling_decision(greedy));

        Ok(ResolvedFerrumConfig {
            schema_version: 1,
            preset: self.workload.preset.clone(),
            execution_planning_model: self.execution_planning_model,
            selected_kv_cache_layout: self.selected_kv_cache_layout,
            requested_attention_policy: plan_attention
                .as_ref()
                .map(|(requested, _)| requested.value),
            compiled_attention_policy: plan_attention.as_ref().map(|(_, compiled)| compiled.value),
            runtime_config,
            model_capabilities: self.model.clone(),
            hardware_capabilities: self.hardware.clone(),
            workload_profile: self.workload.clone(),
            decisions,
            startup_memory_plan: None,
        })
    }

    fn scalar_decision(
        &self,
        selection: &str,
        value: ResolvedValue<usize>,
        effect: RuntimeConfigEffect,
    ) -> AutoConfigDecision {
        self.decision(
            selection,
            &value.value.to_string(),
            value.source,
            value.source_key,
            [value.value.to_string()],
            Vec::new(),
            vec![effect],
        )
    }

    fn decision<I, C>(
        &self,
        selection: &str,
        selected: &str,
        source: AutoConfigSource,
        source_key: Option<String>,
        candidates: I,
        rejected: Vec<RejectedCandidate>,
        affects: Vec<RuntimeConfigEffect>,
    ) -> AutoConfigDecision
    where
        I: IntoIterator<Item = C>,
        C: Into<String>,
    {
        AutoConfigDecision {
            schema_version: 1,
            selection: selection.to_string(),
            selected: selected.to_string(),
            source,
            source_key,
            candidates: candidates.into_iter().map(Into::into).collect(),
            rejected,
            affects,
        }
    }

    fn rejected_except<I>(&self, selected: &str, candidates: I) -> Vec<RejectedCandidate>
    where
        I: IntoIterator<Item = (&'static str, &'static str)>,
    {
        candidates
            .into_iter()
            .filter(|(value, _)| *value != selected)
            .map(|(value, reason)| RejectedCandidate {
                value: value.to_string(),
                reason: reason.to_string(),
            })
            .collect()
    }

    fn invalid<T>(&self, key: &str, reason: &str) -> Result<T, AutoConfigError> {
        Err(AutoConfigError::InvalidOverride {
            key: key.to_string(),
            reason: reason.to_string(),
        })
    }

    fn unsupported<T>(&self, selection: &str, reason: &str) -> Result<T, AutoConfigError> {
        Err(AutoConfigError::UnsupportedCombination {
            selection: selection.to_string(),
            reason: reason.to_string(),
        })
    }

    fn unsupported_if(
        &self,
        condition: bool,
        selection: &str,
        reason: &str,
    ) -> Result<(), AutoConfigError> {
        if condition {
            self.unsupported(selection, reason)
        } else {
            Ok(())
        }
    }
}

fn qwen_moe_architecture_uses_vllm_paged_attn(architecture: &str) -> bool {
    architecture.eq_ignore_ascii_case("qwen3_moe")
        || architecture.eq_ignore_ascii_case("qwen3_5_moe")
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ResolvedValue<T> {
    value: T,
    source: AutoConfigSource,
    source_key: Option<String>,
}

#[cfg(test)]
mod tests;
