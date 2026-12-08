//! CLI configuration management
//!
//! Handles loading and parsing of configuration files for the CLI tool.

use ferrum_types::{
    AttentionExecutionPolicy, Result, RuntimeConfigEntry, RuntimeConfigSource, SequenceFitPolicy,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use tokio::fs;

#[cfg(test)]
mod journal_tests;

/// CLI configuration
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct CliConfig {
    /// Requested numerical execution policy; explicit CLI selection takes precedence.
    #[serde(default)]
    pub numerical_execution: ferrum_types::NumericalExecutionPolicy,

    /// Shared run/serve scheduler policy; explicit CLI selection takes precedence.
    pub scheduler: SchedulerCliConfig,

    /// Output sessions and byte budgets shared by run and serve. Retained
    /// interactive assistant history keeps its original output session: a
    /// small max_sessions can reject another turn until history is cleared.
    pub output: ferrum_types::OutputConfig,

    /// Bound the tokenizer decode cache for both run and serve; either zero disables it.
    pub tokenizer_decode_cache: ferrum_types::TokenizerDecodeCacheConfig,

    /// Per-writer observability limits used by run, serve, and their artifacts.
    pub profile_journal: ferrum_types::ObservabilityJournalConfig,

    /// Server configuration
    pub server: ServerCliConfig,

    /// Model configuration
    pub models: ModelCliConfig,

    /// Benchmark configuration
    pub benchmark: BenchmarkConfig,

    /// Client configuration
    pub client: ClientConfig,

    /// Development configuration
    pub dev: DevConfig,

    /// Runtime overrides loaded from the CLI config file.
    #[serde(default)]
    pub runtime: RuntimeCliConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub struct SchedulerCliConfig {
    /// Optional latency targets for adaptive scheduling, in milliseconds.
    pub slo: Option<ferrum_types::SchedulerSloConfig>,
}

/// Server CLI configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerCliConfig {
    /// Optional bearer API key. Exported configurations redact this value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<ferrum_server::ApiKey>,
    /// Object storage for image and video HTTP outputs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub s3: Option<ferrum_server::storage::S3StorageConfig>,
    /// Default host
    pub host: String,

    /// Default port
    pub port: u16,

    /// Configuration file path
    pub config_path: String,

    /// Log level
    pub log_level: String,

    /// Enable hot reload
    pub hot_reload: bool,
}

const fn enabled_by_default() -> bool {
    true
}

#[derive(Default, Deserialize)]
struct CompatibilityConfigFile {
    #[serde(default)]
    server: CompatibilityServerConfig,
}

#[derive(Deserialize)]
struct CompatibilityServerConfig {
    #[serde(default = "enabled_by_default")]
    interleaved_system_coalescing: bool,
}

impl Default for CompatibilityServerConfig {
    fn default() -> Self {
        Self {
            interleaved_system_coalescing: true,
        }
    }
}

/// Model CLI configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelCliConfig {
    /// Default model directory
    pub model_dir: String,

    /// Model cache directory
    pub cache_dir: String,

    /// Default model
    pub default_model: Option<String>,

    /// Model aliases
    pub aliases: HashMap<String, String>,

    /// Download settings
    pub download: DownloadConfig,
}

/// Download configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadConfig {
    /// HuggingFace cache directory
    pub hf_cache_dir: String,

    /// Download timeout in seconds
    pub timeout_seconds: u64,

    /// Max concurrent downloads
    pub max_concurrent: usize,

    /// Retry attempts
    pub retry_attempts: u32,
}

/// Benchmark configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkConfig {
    /// Default number of requests
    pub num_requests: usize,

    /// Default concurrency level
    pub concurrency: usize,

    /// Default prompt length
    pub prompt_length: usize,

    /// Default max tokens
    pub max_tokens: usize,

    /// Warmup requests
    pub warmup_requests: usize,

    /// Output directory for reports
    pub output_dir: String,
}

/// Client configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClientConfig {
    /// Default API base URL
    pub base_url: String,

    /// Default API key
    pub api_key: Option<String>,

    /// Request timeout
    pub timeout_seconds: u64,

    /// Retry configuration
    pub retry: RetryConfig,
}

/// Retry configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetryConfig {
    /// Maximum retry attempts
    pub max_attempts: u32,

    /// Initial delay in milliseconds
    pub initial_delay_ms: u64,

    /// Maximum delay in milliseconds
    pub max_delay_ms: u64,

    /// Backoff multiplier
    pub backoff_multiplier: f64,
}

/// Development configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DevConfig {
    /// Enable debug mode
    pub debug: bool,

    /// Profile memory usage
    pub profile_memory: bool,

    /// Enable GPU profiling
    pub profile_gpu: bool,

    /// Mock backends for testing
    pub mock_backends: bool,

    /// Test data directory
    pub test_data_dir: String,
}

/// Runtime knobs that can be sourced from the CLI config file.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct RuntimeCliConfig {
    /// Named startup/runtime preset. Presets provide product-owned default
    /// bundles and can still be overridden by explicit runtime keys below,
    /// environment variables, or CLI flags.
    #[serde(default)]
    pub preset: Option<String>,

    /// KV cache dtype override, equivalent to `--kv-dtype` or
    /// `FERRUM_KV_DTYPE`.
    #[serde(default)]
    pub kv_dtype: Option<String>,

    /// KV block budget, equivalent to `FERRUM_KV_MAX_BLOCKS`.
    #[serde(default)]
    pub kv_max_blocks: Option<usize>,

    /// Per-sequence KV token capacity, equivalent to `FERRUM_KV_CAPACITY`.
    #[serde(default)]
    pub kv_capacity: Option<usize>,

    /// Maximum paged-KV sequence count, equivalent to
    /// `FERRUM_PAGED_MAX_SEQS`.
    #[serde(default)]
    pub paged_max_seqs: Option<usize>,

    /// Attention provider-family policy for the plan runtime. Physical
    /// V1/V2/varlen selection remains adaptive inside the compiled provider.
    #[serde(default)]
    pub attention_policy: Option<AttentionExecutionPolicy>,

    /// Scheduler/model max batched-token budget, equivalent to
    /// `FERRUM_MAX_BATCHED_TOKENS`.
    #[serde(default)]
    pub max_batched_tokens: Option<usize>,

    /// Native plan-runtime prefill/decode policy (`FERRUM_PREFILL_DECODE_EXECUTION`).
    /// Legacy executors retain their existing execution policy.
    #[serde(default)]
    pub prefill_decode_execution: Option<ferrum_types::PrefillDecodeExecution>,

    /// Host invocation preparation policy for native plan runtimes.
    #[serde(default)]
    pub invocation_preparation_strategy: Option<ferrum_types::InvocationPreparationStrategy>,
    /// Product sampling readback granularity for native plan runtimes.
    #[serde(default)]
    pub sampling_readback_mode: Option<ferrum_types::SamplingReadbackMode>,
    /// CUDA upload policy; uniform prefixes pad to the current batch maximum per node.
    #[serde(default)]
    pub program_binding_upload_strategy: Option<ferrum_types::ProgramBindingUploadStrategy>,

    /// Optional batched terminal U32 token transfers; synchronous by default.
    #[serde(default)]
    pub completion_readback_policy: Option<ferrum_types::CompletionReadbackPolicy>,

    /// Fresh decode-segment owner representation. Indexed requires a CUDA plan runtime.
    #[serde(default)]
    pub segment_binding_owner_view_mode: Option<ferrum_types::SegmentBindingOwnerViewMode>,

    /// Preparation of eligible native CUDA batched causal decode rows.
    #[serde(default)]
    pub causal_decode_preparation_mode: Option<ferrum_types::CausalDecodePreparationMode>,

    /// Group selected native causal decode paths (default: contiguous).
    #[serde(default)]
    pub causal_decode_attention_grouping: Option<ferrum_types::CausalDecodeAttentionGrouping>,
    /// Reuse K/V loads for eligible native causal decode query heads (default: none).
    #[serde(default)]
    pub causal_decode_kv_reuse: Option<ferrum_types::CausalDecodeKvReuse>,
    /// Opportunistic Sequence page reservation (default: exact).
    #[serde(default)]
    pub sequence_backing_growth: Option<ferrum_types::SequenceBackingGrowth>,
    /// Physical pool preparation before readiness, without raising admission limits.
    #[serde(default)]
    pub runtime_pool_preparation: Option<ferrum_types::RuntimePoolPreparation>,
    /// Weight decode implementation for eligible Q4_K MarkerV2 MMVQ M8 leaves.
    #[serde(default)]
    pub q4_mmvq_weight_decode: Option<ferrum_types::Q4MmvqWeightDecode>,
    /// Weight decode implementation for eligible Q5_K MarkerV2 MMVQ M8 leaves.
    #[serde(default)]
    pub q5_mmvq_weight_decode: Option<ferrum_types::Q5MmvqWeightDecode>,

    /// Preparation of eligible small Q8 projection weights (default: compressed).
    #[serde(default)]
    pub q8_projection_weight_preparation: Option<ferrum_types::Q8ProjectionWeightPreparation>,

    /// Prefer prefilling until this many requests are active, equivalent to
    /// `FERRUM_SCHED_PREFILL_FIRST_UNTIL_ACTIVE`.
    #[serde(default)]
    pub scheduler_prefill_first_until_active: Option<usize>,
    /// Bound one optional wait for an in-flight exact prefix. Disabled when absent.
    #[serde(default)]
    pub prefix_rendezvous_max_wait_ms: Option<std::num::NonZeroU64>,

    /// Cap prefill chunks while decode requests are active, equivalent to
    /// `FERRUM_ACTIVE_DECODE_PREFILL_CHUNK`.
    #[serde(default)]
    pub scheduler_active_decode_prefill_chunk: Option<usize>,

    /// Total prefill tokens per scheduler iteration with active decode,
    /// equivalent to `FERRUM_ACTIVE_DECODE_PREFILL_TOKEN_BUDGET`. Zero disables it.
    #[serde(default)]
    pub scheduler_active_decode_prefill_token_budget: Option<usize>,

    /// Prefix-state cache override, equivalent to `FERRUM_PREFIX_CACHE`.
    /// When absent, serve requests native caching and run leaves it disabled.
    #[serde(default)]
    pub prefix_cache: Option<bool>,

    /// Layer-split decode pipeline mode, equivalent to
    /// `FERRUM_LAYER_SPLIT_PIPELINE_MODE`.
    #[serde(default)]
    pub layer_split_pipeline_mode: Option<String>,

    /// Legacy Llama/Gemma batched decode CUDA graph policy override,
    /// equivalent to `FERRUM_BATCHED_GRAPH`.
    #[serde(default)]
    pub batched_graph: Option<bool>,

    /// vNext reusable device-program policy override, equivalent to
    /// `FERRUM_REUSABLE_EXECUTION`.
    #[serde(default)]
    pub reusable_execution: Option<bool>,

    /// vNext preparation: auto, startup, startup_and_on_demand, or on_demand.
    #[serde(default)]
    pub reusable_execution_preparation: Option<ferrum_types::ReusableExecutionPreparationMode>,

    /// Exact vNext startup decode widths; also sizes the bounded executable
    /// inventory for on-demand mode. Omitted means automatic resolution.
    #[serde(default)]
    pub reusable_execution_exact_decode_widths: Option<Vec<usize>>,

    /// Configurable automatic ceiling, bounded by the independent hard startup
    /// capture limit. It does not cap runtime concurrency.
    #[serde(default)]
    pub reusable_execution_max_automatic_exact_decode_width: Option<usize>,

    /// Unified Llama/Gemma decode CUDA graph policy override,
    /// equivalent to `FERRUM_UNIFIED_GRAPH`.
    #[serde(default)]
    pub unified_graph: Option<bool>,

    /// Diagnostic unified graph scope that captures only transformer layers,
    /// equivalent to `FERRUM_UNIFIED_GRAPH_LAYERS_ONLY`.
    #[serde(default)]
    pub unified_graph_layers_only: Option<bool>,

    /// Diagnostic unified graph scope that leaves lm_head eager, equivalent to
    /// `FERRUM_UNIFIED_GRAPH_LM_HEAD_EAGER`.
    #[serde(default)]
    pub unified_graph_lm_head_eager: Option<bool>,

    /// Emit instance Engine iteration and first-text events to a configured
    /// typed journal, equivalent to `FERRUM_BATCH_DECODE_PROF`.
    #[serde(default)]
    pub batch_decode_prof: Option<bool>,

    /// vLLM paged attention policy, equivalent to
    /// `FERRUM_USE_VLLM_PAGED_ATTN`.
    #[serde(default)]
    pub use_vllm_paged_attn: Option<bool>,

    /// Short-context vLLM paged-attention v1 policy, equivalent to
    /// `FERRUM_VLLM_PAGED_ATTN_V1_SHORT`.
    #[serde(default)]
    pub vllm_paged_attn_v1_short: Option<bool>,

    /// vLLM-Marlin MoE dispatch policy, equivalent to `FERRUM_VLLM_MOE`.
    #[serde(default)]
    pub vllm_moe: Option<bool>,

    /// vLLM-MoE pair-id route layout policy, equivalent to
    /// `FERRUM_VLLM_MOE_PAIR_IDS`.
    #[serde(default)]
    pub vllm_moe_pair_ids: Option<bool>,

    /// GPU greedy argmax readback policy, equivalent to
    /// `FERRUM_GREEDY_ARGMAX`.
    #[serde(default)]
    pub greedy_argmax: Option<bool>,

    /// FA-compatible varlen K/V layout policy, equivalent to
    /// `FERRUM_FA_LAYOUT_VARLEN`.
    #[serde(default)]
    pub fa_layout_varlen: Option<bool>,

    /// Source-linked FA2 policy, equivalent to `FERRUM_FA2_SOURCE`.
    #[serde(default)]
    pub fa2_source: Option<bool>,

    /// Runtime-loaded FA2 direct FFI policy, equivalent to
    /// `FERRUM_FA2_DIRECT_FFI`.
    #[serde(default)]
    pub fa2_direct_ffi: Option<bool>,

    /// Runtime-loaded FA2 direct FFI shim path, equivalent to
    /// `FERRUM_FA2_DIRECT_FFI_SHIM`.
    #[serde(default)]
    pub fa2_direct_ffi_shim: Option<String>,

    /// Ferrum native FA2 operator manifest path, equivalent to
    /// `FERRUM_FA2_NATIVE_MANIFEST`.
    #[serde(default)]
    pub fa2_native_manifest: Option<String>,

    /// Ferrum native FA2 operator artifact path, equivalent to
    /// `FERRUM_FA2_NATIVE_ARTIFACT`.
    #[serde(default)]
    pub fa2_native_artifact: Option<String>,

    /// Ferrum native FA2 source package sha256 pin, equivalent to
    /// `FERRUM_FA2_NATIVE_SOURCE_SHA256`.
    #[serde(default)]
    pub fa2_native_source_sha256: Option<String>,

    /// Ferrum native FA2 input tree sha256 pin, equivalent to
    /// `FERRUM_FA2_NATIVE_INPUTS_SHA256`.
    #[serde(default)]
    pub fa2_native_inputs_sha256: Option<String>,

    /// Requested max model length, equivalent to `FERRUM_MAX_MODEL_LEN`.
    #[serde(default)]
    pub max_model_len: Option<usize>,

    /// Sequence fit gate used before prefill admission.
    #[serde(default)]
    pub sequence_fit_policy: Option<SequenceFitPolicy>,
}

impl RuntimeCliConfig {
    pub fn runtime_config_entries(&self) -> Vec<RuntimeConfigEntry> {
        let mut entries = Vec::new();
        if let Some(wait) = self.prefix_rendezvous_max_wait_ms {
            push_string_entry(
                &mut entries,
                "FERRUM_PREFIX_RENDEZVOUS_MAX_WAIT_MS",
                Some(&wait.to_string()),
            );
        }
        push_string_entry(&mut entries, "FERRUM_KV_DTYPE", self.kv_dtype.as_deref());
        push_usize_entry(&mut entries, "FERRUM_KV_MAX_BLOCKS", self.kv_max_blocks);
        push_usize_entry(&mut entries, "FERRUM_KV_CAPACITY", self.kv_capacity);
        push_usize_entry(&mut entries, "FERRUM_PAGED_MAX_SEQS", self.paged_max_seqs);
        push_string_entry(
            &mut entries,
            "FERRUM_ATTENTION_POLICY",
            self.attention_policy
                .map(AttentionExecutionPolicy::as_runtime_value),
        );
        push_string_entry(
            &mut entries,
            "FERRUM_INVOCATION_PREPARATION_STRATEGY",
            self.invocation_preparation_strategy
                .map(ferrum_types::InvocationPreparationStrategy::as_runtime_value),
        );
        push_string_entry(
            &mut entries,
            "FERRUM_SAMPLING_READBACK_MODE",
            self.sampling_readback_mode
                .map(ferrum_types::SamplingReadbackMode::as_runtime_value),
        );
        push_string_entry(
            &mut entries,
            "FERRUM_PROGRAM_BINDING_UPLOAD_STRATEGY",
            self.program_binding_upload_strategy
                .map(ferrum_types::ProgramBindingUploadStrategy::as_runtime_value),
        );
        push_string_entry(
            &mut entries,
            ferrum_types::COMPLETION_READBACK_POLICY_CONFIG_KEY,
            self.completion_readback_policy
                .map(ferrum_types::CompletionReadbackPolicy::as_runtime_value),
        );
        push_string_entry(
            &mut entries,
            ferrum_types::SEGMENT_BINDING_OWNER_VIEW_MODE_CONFIG_KEY,
            self.segment_binding_owner_view_mode
                .map(ferrum_types::SegmentBindingOwnerViewMode::as_runtime_value),
        );
        push_string_entry(
            &mut entries,
            ferrum_types::CAUSAL_DECODE_PREPARATION_MODE_CONFIG_KEY,
            self.causal_decode_preparation_mode
                .map(ferrum_types::CausalDecodePreparationMode::as_runtime_value),
        );
        push_string_entry(
            &mut entries,
            ferrum_types::CAUSAL_DECODE_ATTENTION_GROUPING_CONFIG_KEY,
            self.causal_decode_attention_grouping
                .map(ferrum_types::CausalDecodeAttentionGrouping::as_runtime_value),
        );
        push_string_entry(
            &mut entries,
            ferrum_types::CAUSAL_DECODE_KV_REUSE_CONFIG_KEY,
            self.causal_decode_kv_reuse
                .map(ferrum_types::CausalDecodeKvReuse::as_runtime_value),
        );
        push_string_entry(
            &mut entries,
            ferrum_types::SEQUENCE_BACKING_GROWTH_CONFIG_KEY,
            self.sequence_backing_growth
                .map(ferrum_types::SequenceBackingGrowth::as_runtime_value),
        );
        push_string_entry(
            &mut entries,
            ferrum_types::RUNTIME_POOL_PREPARATION_CONFIG_KEY,
            self.runtime_pool_preparation
                .map(ferrum_types::RuntimePoolPreparation::as_runtime_value),
        );
        push_string_entry(
            &mut entries,
            ferrum_types::Q4_MMVQ_WEIGHT_DECODE_CONFIG_KEY,
            self.q4_mmvq_weight_decode
                .map(ferrum_types::Q4MmvqWeightDecode::as_runtime_value),
        );
        push_string_entry(
            &mut entries,
            ferrum_types::Q5_MMVQ_WEIGHT_DECODE_CONFIG_KEY,
            self.q5_mmvq_weight_decode
                .map(ferrum_types::Q5MmvqWeightDecode::as_runtime_value),
        );
        push_string_entry(
            &mut entries,
            ferrum_types::Q8_PROJECTION_WEIGHT_PREPARATION_CONFIG_KEY,
            self.q8_projection_weight_preparation
                .map(ferrum_types::Q8ProjectionWeightPreparation::as_runtime_value),
        );
        push_usize_entry(
            &mut entries,
            "FERRUM_MAX_BATCHED_TOKENS",
            self.max_batched_tokens,
        );
        push_string_entry(
            &mut entries,
            "FERRUM_PREFILL_DECODE_EXECUTION",
            self.prefill_decode_execution
                .map(ferrum_types::PrefillDecodeExecution::as_runtime_value),
        );
        push_usize_entry(
            &mut entries,
            "FERRUM_SCHED_PREFILL_FIRST_UNTIL_ACTIVE",
            self.scheduler_prefill_first_until_active,
        );
        push_usize_entry(
            &mut entries,
            "FERRUM_ACTIVE_DECODE_PREFILL_CHUNK",
            self.scheduler_active_decode_prefill_chunk,
        );
        push_usize_entry(
            &mut entries,
            "FERRUM_ACTIVE_DECODE_PREFILL_TOKEN_BUDGET",
            self.scheduler_active_decode_prefill_token_budget,
        );
        push_bool_entry(&mut entries, "FERRUM_PREFIX_CACHE", self.prefix_cache);
        push_string_entry(
            &mut entries,
            "FERRUM_LAYER_SPLIT_PIPELINE_MODE",
            self.layer_split_pipeline_mode.as_deref(),
        );
        push_bool_entry(&mut entries, "FERRUM_BATCHED_GRAPH", self.batched_graph);
        push_bool_entry(
            &mut entries,
            "FERRUM_REUSABLE_EXECUTION",
            self.reusable_execution,
        );
        push_usize_list_entry(
            &mut entries,
            "FERRUM_REUSABLE_EXECUTION_EXACT_DECODE_WIDTHS",
            self.reusable_execution_exact_decode_widths.as_deref(),
        );
        push_string_entry(
            &mut entries,
            "FERRUM_REUSABLE_EXECUTION_PREPARATION",
            self.reusable_execution_preparation
                .map(|mode| mode.as_runtime_value()),
        );
        push_usize_entry(
            &mut entries,
            "FERRUM_REUSABLE_EXECUTION_MAX_AUTOMATIC_EXACT_DECODE_WIDTH",
            self.reusable_execution_max_automatic_exact_decode_width,
        );
        push_bool_entry(&mut entries, "FERRUM_UNIFIED_GRAPH", self.unified_graph);
        push_bool_entry(
            &mut entries,
            "FERRUM_UNIFIED_GRAPH_LAYERS_ONLY",
            self.unified_graph_layers_only,
        );
        push_bool_entry(
            &mut entries,
            "FERRUM_UNIFIED_GRAPH_LM_HEAD_EAGER",
            self.unified_graph_lm_head_eager,
        );
        push_true_entry(
            &mut entries,
            "FERRUM_BATCH_DECODE_PROF",
            self.batch_decode_prof,
        );
        push_bool_entry(
            &mut entries,
            "FERRUM_USE_VLLM_PAGED_ATTN",
            self.use_vllm_paged_attn,
        );
        push_bool_entry(
            &mut entries,
            "FERRUM_VLLM_PAGED_ATTN_V1_SHORT",
            self.vllm_paged_attn_v1_short,
        );
        push_bool_entry(&mut entries, "FERRUM_VLLM_MOE", self.vllm_moe);
        push_bool_entry(
            &mut entries,
            "FERRUM_VLLM_MOE_PAIR_IDS",
            self.vllm_moe_pair_ids,
        );
        push_bool_entry(&mut entries, "FERRUM_GREEDY_ARGMAX", self.greedy_argmax);
        push_bool_entry(
            &mut entries,
            "FERRUM_FA_LAYOUT_VARLEN",
            self.fa_layout_varlen,
        );
        push_bool_entry(&mut entries, "FERRUM_FA2_SOURCE", self.fa2_source);
        push_bool_entry(&mut entries, "FERRUM_FA2_DIRECT_FFI", self.fa2_direct_ffi);
        push_string_entry(
            &mut entries,
            "FERRUM_FA2_DIRECT_FFI_SHIM",
            self.fa2_direct_ffi_shim.as_deref(),
        );
        push_string_entry(
            &mut entries,
            "FERRUM_FA2_NATIVE_MANIFEST",
            self.fa2_native_manifest.as_deref(),
        );
        push_string_entry(
            &mut entries,
            "FERRUM_FA2_NATIVE_ARTIFACT",
            self.fa2_native_artifact.as_deref(),
        );
        push_string_entry(
            &mut entries,
            "FERRUM_FA2_NATIVE_SOURCE_SHA256",
            self.fa2_native_source_sha256.as_deref(),
        );
        push_string_entry(
            &mut entries,
            "FERRUM_FA2_NATIVE_INPUTS_SHA256",
            self.fa2_native_inputs_sha256.as_deref(),
        );
        push_usize_entry(&mut entries, "FERRUM_MAX_MODEL_LEN", self.max_model_len);
        push_string_entry(
            &mut entries,
            "FERRUM_SEQUENCE_FIT_POLICY",
            self.sequence_fit_policy
                .map(SequenceFitPolicy::as_runtime_value),
        );
        entries
    }
}

fn push_string_entry(entries: &mut Vec<RuntimeConfigEntry>, key: &str, value: Option<&str>) {
    if let Some(value) = value.filter(|value| !value.trim().is_empty()) {
        entries.push(RuntimeConfigEntry::new(
            key,
            value.to_string(),
            RuntimeConfigSource::ConfigFile,
        ));
    }
}

fn push_usize_entry(entries: &mut Vec<RuntimeConfigEntry>, key: &str, value: Option<usize>) {
    if let Some(value) = value {
        entries.push(RuntimeConfigEntry::new(
            key,
            value.to_string(),
            RuntimeConfigSource::ConfigFile,
        ));
    }
}

fn push_usize_list_entry(
    entries: &mut Vec<RuntimeConfigEntry>,
    key: &str,
    value: Option<&[usize]>,
) {
    if let Some(value) = value {
        entries.push(RuntimeConfigEntry::new(
            key,
            value
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(","),
            RuntimeConfigSource::ConfigFile,
        ));
    }
}

fn push_bool_entry(entries: &mut Vec<RuntimeConfigEntry>, key: &str, value: Option<bool>) {
    if let Some(value) = value {
        entries.push(RuntimeConfigEntry::new(
            key,
            if value { "1" } else { "0" },
            RuntimeConfigSource::ConfigFile,
        ));
    }
}

fn push_true_entry(entries: &mut Vec<RuntimeConfigEntry>, key: &str, value: Option<bool>) {
    if value == Some(true) {
        entries.push(RuntimeConfigEntry::new(
            key,
            "1".to_string(),
            RuntimeConfigSource::ConfigFile,
        ));
    }
}

impl CliConfig {
    pub fn apply_profile_journal_config(
        &self,
        engine: &mut ferrum_types::EngineConfig,
    ) -> Result<()> {
        self.profile_journal.validate()?;
        engine.runtime.profile_journal = self.profile_journal;
        Ok(())
    }

    pub fn apply_output_and_tokenizer_config(
        &self,
        engine: &mut ferrum_types::EngineConfig,
    ) -> Result<()> {
        self.output.validate()?;
        self.tokenizer_decode_cache.validate()?;
        engine.output = self.output.clone();
        engine.model.tokenizer.decode_cache = self.tokenizer_decode_cache.clone();
        Ok(())
    }

    pub fn resolve_scheduler_slo(
        &self,
        cli: Option<ferrum_types::SchedulerSloConfig>,
    ) -> Result<Option<ferrum_types::SchedulerSloConfig>> {
        let slo = cli.or(self.scheduler.slo);
        if let Some(slo) = slo {
            slo.validate().map_err(ferrum_types::FerrumError::config)?;
        }
        Ok(slo)
    }

    pub fn resolve_numerical_execution(
        &self,
        cli: Option<&ferrum_types::NumericalExecutionPolicy>,
    ) -> ferrum_types::NumericalExecutionPolicy {
        cli.unwrap_or(&self.numerical_execution).clone()
    }
    /// Load configuration from file, falling back to typed defaults when the
    /// optional file does not exist. Loading config must not mutate the
    /// caller's current directory.
    pub async fn load<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();

        if !path.exists() {
            return Ok(Self::default());
        }

        let content = fs::read_to_string(path).await.map_err(|e| {
            ferrum_types::FerrumError::io_str(format!("Failed to read config file: {}", e))
        })?;

        let config: Self = toml::from_str(&content).map_err(|e| {
            ferrum_types::FerrumError::configuration(format!("Failed to parse config: {}", e))
        })?;
        config.output.validate()?;
        config.tokenizer_decode_cache.validate()?;
        config.profile_journal.validate()?;
        Ok(config)
    }

    /// Save configuration to file
    pub async fn save<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let content = toml::to_string_pretty(self).map_err(|e| {
            ferrum_types::FerrumError::configuration(format!("Failed to serialize config: {}", e))
        })?;

        fs::write(path, content).await.map_err(|e| {
            ferrum_types::FerrumError::io_str(format!("Failed to write config file: {}", e))
        })
    }

    /// Validate configuration
    pub fn validate(&self) -> Result<()> {
        self.resolve_scheduler_slo(None)?;
        self.profile_journal.validate()?;
        self.output.validate()?;
        self.tokenizer_decode_cache.validate()?;
        // Validate server config
        if self.server.port == 0 {
            return Err(ferrum_types::FerrumError::configuration(
                "Server port cannot be 0".to_string(),
            ));
        }

        // Validate model config
        if !Path::new(&self.models.model_dir).exists() {
            return Err(ferrum_types::FerrumError::configuration(format!(
                "Model directory does not exist: {}",
                self.models.model_dir
            )));
        }

        // Validate benchmark config
        if self.benchmark.num_requests == 0 {
            return Err(ferrum_types::FerrumError::configuration(
                "Number of requests cannot be 0".to_string(),
            ));
        }

        if self.benchmark.concurrency == 0 {
            return Err(ferrum_types::FerrumError::configuration(
                "Concurrency cannot be 0".to_string(),
            ));
        }

        Ok(())
    }
}

/// Read serve-only compatibility controls without extending the public
/// `CliConfig` structs used by library callers.
pub async fn load_interleaved_system_coalescing<P: AsRef<Path>>(path: P) -> Result<bool> {
    let path = path.as_ref();
    if !path.exists() {
        return Ok(true);
    }
    let content = fs::read_to_string(path).await.map_err(|error| {
        ferrum_types::FerrumError::io_str(format!("Failed to read config file: {error}"))
    })?;
    parse_interleaved_system_coalescing(&content)
}

fn parse_interleaved_system_coalescing(content: &str) -> Result<bool> {
    toml::from_str::<CompatibilityConfigFile>(content)
        .map(|config| config.server.interleaved_system_coalescing)
        .map_err(|error| {
            ferrum_types::FerrumError::configuration(format!(
                "Failed to parse serve compatibility config: {error}"
            ))
        })
}

impl Default for ServerCliConfig {
    fn default() -> Self {
        Self {
            api_key: None,
            s3: None,
            host: "127.0.0.1".to_string(),
            port: 8000,
            config_path: "server.toml".to_string(),
            log_level: "info".to_string(),
            hot_reload: false,
        }
    }
}

impl Default for ModelCliConfig {
    fn default() -> Self {
        Self {
            model_dir: "./models".to_string(),
            cache_dir: "./cache".to_string(),
            default_model: None,
            aliases: HashMap::new(),
            download: DownloadConfig::default(),
        }
    }
}

impl Default for DownloadConfig {
    fn default() -> Self {
        Self {
            hf_cache_dir: std::env::var("HF_HOME")
                .ok()
                .or_else(|| {
                    dirs::home_dir()
                        .map(|h| h.join(".cache/huggingface").to_string_lossy().to_string())
                })
                .unwrap_or_else(|| "./hf_cache".to_string()),
            timeout_seconds: 300,
            max_concurrent: 4,
            retry_attempts: 3,
        }
    }
}

impl Default for BenchmarkConfig {
    fn default() -> Self {
        Self {
            num_requests: 100,
            concurrency: 10,
            prompt_length: 512,
            max_tokens: 256,
            warmup_requests: 10,
            output_dir: "./benchmark_results".to_string(),
        }
    }
}

impl Default for ClientConfig {
    fn default() -> Self {
        Self {
            base_url: "http://127.0.0.1:8000".to_string(),
            api_key: None,
            timeout_seconds: 30,
            retry: RetryConfig::default(),
        }
    }
}

impl Default for RetryConfig {
    fn default() -> Self {
        Self {
            max_attempts: 3,
            initial_delay_ms: 100,
            max_delay_ms: 5000,
            backoff_multiplier: 2.0,
        }
    }
}

impl Default for DevConfig {
    fn default() -> Self {
        Self {
            debug: false,
            profile_memory: false,
            profile_gpu: false,
            mock_backends: false,
            test_data_dir: "./test_data".to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::{CommandFactory, Parser, Subcommand};

    #[tokio::test]
    async fn partial_server_config_inherits_defaults_and_redacts_credentials() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("ferrum.toml");
        let defaults = ServerCliConfig::default();
        for document in ["[server]\n", "[server]\napi_key = \"configured-key\"\n"] {
            fs::write(&path, document).await.unwrap();
            let config = CliConfig::load(&path).await.unwrap();
            assert_eq!(config.server.host, defaults.host);
            assert_eq!(config.server.port, defaults.port);
            assert_eq!(config.server.config_path, defaults.config_path);
            assert_eq!(config.server.log_level, defaults.log_level);
            assert_eq!(config.server.hot_reload, defaults.hot_reload);
            let expected_key = document
                .contains("api_key")
                .then(|| ferrum_server::ApiKey::new("configured-key").unwrap());
            assert_eq!(config.server.api_key, expected_key);
            assert!(!format!("{config:?}").contains("configured-key"));
            config.save(&path).await.unwrap();
            assert!(!fs::read_to_string(&path)
                .await
                .unwrap()
                .contains("configured-key"));
        }
    }

    #[tokio::test]
    async fn partial_server_config_preserves_overrides_and_rejects_invalid_types() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("ferrum.toml");
        fs::write(
            &path,
            "[server]\nhost = \"0.0.0.0\"\nport = 8090\ninterleaved_system_coalescing = false\n",
        )
        .await
        .unwrap();
        let config = CliConfig::load(&path).await.unwrap();
        assert_eq!(config.server.host, "0.0.0.0");
        assert_eq!(config.server.port, 8090);
        assert_eq!(
            config.server.log_level,
            ServerCliConfig::default().log_level
        );
        assert!(!load_interleaved_system_coalescing(&path).await.unwrap());

        fs::write(&path, "[server]\nport = \"invalid\"\n")
            .await
            .unwrap();
        assert!(CliConfig::load(&path).await.is_err());
    }

    #[tokio::test]
    async fn output_and_tokenizer_cache_config_reaches_shared_engine_settings() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("ferrum.toml");
        fs::write(&path, "[output]\nsemantic_bytes_total = 4096\nsemantic_bytes_per_session = 1024\n[tokenizer_decode_cache]\nmax_entries = 7\nmax_bytes = 8192\n").await.unwrap();
        let config = CliConfig::load(&path).await.unwrap();
        let mut engine = ferrum_types::EngineConfig::default();
        config
            .apply_output_and_tokenizer_config(&mut engine)
            .unwrap();
        assert_eq!(engine.output, config.output);
        assert_eq!(
            engine.model.tokenizer.decode_cache,
            config.tokenizer_decode_cache
        );
        assert_eq!(engine.model.tokenizer.decode_cache.max_entries, 7);
        assert_eq!(engine.model.tokenizer.decode_cache.max_bytes, 8192);
        config.save(&path).await.unwrap();
        let saved = CliConfig::load(&path).await.unwrap();
        assert_eq!(saved.output, config.output);
        assert_eq!(saved.tokenizer_decode_cache, config.tokenizer_decode_cache);
        fs::write(
            &path,
            "[tokenizer_decode_cache]\nmax_entries = 0\nmax_bytes = 8192\n",
        )
        .await
        .unwrap();
        let disabled = CliConfig::load(&path).await.unwrap();
        disabled
            .apply_output_and_tokenizer_config(&mut engine)
            .unwrap();
        assert_eq!(engine.model.tokenizer.decode_cache.max_entries, 0);
        fs::write(
            &path,
            "[output]\nsemantic_bytes_total = 10\nsemantic_bytes_per_session = 11\n",
        )
        .await
        .unwrap();
        assert!(CliConfig::load(&path).await.is_err());
    }

    #[tokio::test]
    async fn output_config_load_preserves_explicit_limits_and_defaults() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("ferrum.toml");
        let missing = CliConfig::load(&path).await.unwrap();
        assert_eq!(missing.output, ferrum_types::OutputConfig::default());
        fs::write(
            &path,
            "[output]\nmax_sessions = 3\nengine_queue_items = 2\nqueued_bytes_total = 4096\nencoded_bytes_total = 8192\nmax_event_bytes = 2048\n",
        )
        .await
        .unwrap();
        let configured = CliConfig::load(&path).await.unwrap();
        assert_eq!(configured.output.max_sessions, 3);
        assert_eq!(configured.output.engine_queue_items, 2);
        assert_eq!(configured.output.queued_bytes_total, 4096);
        assert_eq!(configured.output.encoded_bytes_total, 8192);
        assert_eq!(configured.output.max_event_bytes, 2048);
        configured.save(&path).await.unwrap();
        assert_eq!(
            CliConfig::load(&path).await.unwrap().output,
            configured.output
        );

        fs::write(&path, "[output]\nmax_sessions = 0\n")
            .await
            .unwrap();
        assert!(CliConfig::load(&path)
            .await
            .unwrap_err()
            .to_string()
            .contains("output.max_sessions"));
        assert!(toml::from_str::<CliConfig>("[output]\nunlimited = true\n").is_err());
    }

    #[test]
    fn scheduler_config_rejects_removed_and_unknown_fields_but_keeps_slo() {
        for (key, value) in [
            ("policy", "\"Priority\""),
            ("scheduler_type", "\"fifo\""),
            ("enable_load_balancing", "false"),
            ("fair_share_weights", "{}"),
            ("enable_sla_enforcement", "false"),
            ("unknown_scheduler_option", "false"),
        ] {
            let error = toml::from_str::<CliConfig>(&format!("[scheduler]\n{key} = {value}\n"))
                .expect_err("unsupported scheduler declarations must not be ignored");
            assert!(error.to_string().contains("unknown field"), "{error}");
            assert!(error.to_string().contains(key), "{error}");
        }
        let config: CliConfig = toml::from_str(
            "[scheduler.slo]\nttft_ms = 200\ntpot_ms = 15\nitl_ms = 50\n[runtime]\nprefix_cache = false\n",
        )
        .unwrap();
        assert_eq!(
            config.resolve_scheduler_slo(None).unwrap().unwrap().tpot_ms,
            15.0
        );
        assert_eq!(config.runtime.prefix_cache, Some(false));
        let restored: CliConfig = toml::from_str(&toml::to_string(&config).unwrap()).unwrap();
        assert_eq!(restored.scheduler.slo, config.scheduler.slo);
        assert_eq!(restored.runtime.prefix_cache, config.runtime.prefix_cache);
    }

    #[test]
    fn runtime_config_rejects_retired_whole_prompt_cache_and_speculation() {
        for (key, value) in [
            ("whole_prompt_prefix_cache", "false"),
            ("prefix_cache_enabled", "false"),
            ("spec_draft", "\"\""),
            ("spec_draft", "\"/models/draft\""),
            ("spec_n", "0"),
            ("spec_n", "4"),
        ] {
            let error = toml::from_str::<CliConfig>(&format!("[runtime]\n{key} = {value}\n"))
                .expect_err("removed execution options must not become ordinary decoding");
            assert!(error.to_string().contains("unknown field"), "{error}");
            assert!(error.to_string().contains(key), "{error}");
        }
    }

    #[test]
    fn runtime_config_rejects_retired_recurrent_state_slots() {
        for value in [0, 16] {
            let error = toml::from_str::<CliConfig>(&format!(
                "[runtime]\nrecurrent_state_max_slots = {value}\n"
            ))
            .unwrap_err();
            assert!(error.to_string().contains("unknown field"), "{error}");
            assert!(
                error.to_string().contains("recurrent_state_max_slots"),
                "{error}"
            );
        }
        let config: CliConfig = toml::from_str(
            "[runtime]\nkv_max_blocks = 123\nkv_capacity = 4096\npaged_max_seqs = 8\n",
        )
        .unwrap();
        assert_eq!(config.runtime.kv_max_blocks, Some(123));
        assert_eq!(config.runtime.kv_capacity, Some(4096));
        assert_eq!(config.runtime.paged_max_seqs, Some(8));
    }

    #[test]
    fn runtime_config_rejects_retired_global_profiler_fields() {
        for key in [
            "decode_op_profile",
            "prefill_op_profile",
            "marlin_profile",
            "marlin_trace_shapes",
            "marlin_trace_shapes_max",
            "batch_prefill_prof",
            "next_batch_prof",
            "rbd_prof",
            "unified_post_prof",
            "scheduler_none_prof",
        ] {
            for value in if key.ends_with("_max") {
                ["0", "17"]
            } else {
                ["false", "true"]
            } {
                let error = toml::from_str::<CliConfig>(&format!("[runtime]\n{key} = {value}\n"))
                    .unwrap_err();
                assert!(error.to_string().contains("unknown field"), "{error}");
                assert!(error.to_string().contains(key), "{error}");
            }
        }
        for enabled in [false, true] {
            let error = toml::from_str::<CliConfig>(&format!(
                "[scheduler]\nscheduler_none_prof = {enabled}\n"
            ))
            .unwrap_err();
            assert!(error.to_string().contains("unknown field"), "{error}");
            assert!(error.to_string().contains("scheduler_none_prof"), "{error}");
        }
    }

    #[test]
    fn runtime_config_rejects_retired_moe_and_unknown_fields() {
        for (key, value) in [
            ("moe_graph", "true"),
            ("moe_graph", "false"),
            ("moe_batch_threshold", "4"),
            ("moe_batch_threshold", "0"),
            ("unknown_runtime_option", "true"),
        ] {
            let error = toml::from_str::<CliConfig>(&format!("[runtime]\n{key} = {value}\n"))
                .expect_err("unknown runtime options must not silently select another executor");
            assert!(error.to_string().contains("unknown field"), "{error}");
            assert!(error.to_string().contains(key), "{error}");
        }

        // Shared dispatch and ordinary execution controls remain supported.
        let config: CliConfig = toml::from_str(
            "[runtime]\nvllm_moe = true\nvllm_moe_pair_ids = false\nkv_capacity = 2048\n",
        )
        .unwrap();
        assert_eq!(config.runtime.vllm_moe, Some(true));
        assert_eq!(config.runtime.vllm_moe_pair_ids, Some(false));
        assert_eq!(config.runtime.kv_capacity, Some(2048));
        let restored: CliConfig = toml::from_str(&toml::to_string(&config).unwrap()).unwrap();
        assert_eq!(
            restored.runtime.runtime_config_entries(),
            config.runtime.runtime_config_entries()
        );
        assert!(CliConfig::default()
            .runtime
            .runtime_config_entries()
            .is_empty());
    }

    #[derive(Parser)]
    struct NumericalCli {
        #[command(subcommand)]
        command: NumericalCommand,
    }

    #[derive(Subcommand)]
    enum NumericalCommand {
        Run(crate::commands::run::RunCommand),
        Serve(crate::commands::serve::ServeCommand),
        Bench(crate::commands::bench::BenchCommand),
    }

    impl NumericalCommand {
        fn policy(&self) -> Option<&ferrum_types::NumericalExecutionPolicy> {
            match self {
                Self::Run(command) => command.numerical_profile.as_ref(),
                Self::Serve(command) => command.numerical_profile.as_ref(),
                Self::Bench(command) => command.numerical_profile.as_ref(),
            }
        }
    }

    #[test]
    fn scheduler_slo_is_shared_by_run_serve_and_cli_overrides_config() {
        let config: CliConfig =
            toml::from_str("[scheduler.slo]\nttft_ms = 200\ntpot_ms = 15\nitl_ms = 50\n").unwrap();
        let configured = "ttft:200,tpot:15,itl:50".parse().unwrap();
        assert_eq!(
            config.resolve_scheduler_slo(None).unwrap(),
            Some(configured)
        );
        assert_eq!(
            CliConfig::default().resolve_scheduler_slo(None).unwrap(),
            None
        );
        for entrypoint in ["run", "serve"] {
            let selected = "ttft:300,tpot:20,itl:60";
            let cli = NumericalCli::try_parse_from([
                "ferrum",
                entrypoint,
                "fixture",
                "--scheduler-slo",
                selected,
            ])
            .unwrap();
            let targets = match cli.command {
                NumericalCommand::Run(command) => command.scheduler_slo,
                NumericalCommand::Serve(command) => command.scheduler_slo,
                NumericalCommand::Bench(_) => unreachable!(),
            };
            assert_eq!(
                config.resolve_scheduler_slo(targets).unwrap(),
                Some(selected.parse().unwrap())
            );
            assert!(NumericalCli::try_parse_from([
                "ferrum",
                entrypoint,
                "fixture",
                "--scheduler-slo",
                "ttft:0,tpot:15,itl:50",
            ])
            .is_err());
        }
        for invalid in ["0", "-1", "nan", "inf"] {
            assert!(toml::from_str::<CliConfig>(&format!(
                "[scheduler.slo]\nttft_ms = 200\ntpot_ms = 15\nitl_ms = {invalid}\n"
            ))
            .is_err());
        }
    }

    #[test]
    fn numerical_cli_selection_overrides_config_in_every_model_entrypoint() {
        let configured = "qwen3_5.f32-master".parse().unwrap();
        let config = CliConfig {
            numerical_execution: configured,
            ..CliConfig::default()
        };
        for entrypoint in ["run", "serve", "bench"] {
            let inherited =
                NumericalCli::try_parse_from(["ferrum", entrypoint, "fixture"]).unwrap();
            assert_eq!(
                config.resolve_numerical_execution(inherited.command.policy()),
                config.numerical_execution,
            );
            for selected in ["auto", "qwen3_5.f16"] {
                let cli = NumericalCli::try_parse_from([
                    "ferrum",
                    entrypoint,
                    "fixture",
                    "--numerical-profile",
                    selected,
                ])
                .unwrap();
                assert_eq!(
                    config.resolve_numerical_execution(cli.command.policy()),
                    selected.parse().unwrap(),
                );
            }
            assert!(NumericalCli::try_parse_from([
                "ferrum",
                entrypoint,
                "fixture",
                "--numerical-profile",
                "invalid profile",
            ])
            .is_err());
        }
    }

    #[test]
    fn numerical_profile_long_help_explains_reproducibility_in_every_model_entrypoint() {
        let mut cli = NumericalCli::command();
        for entrypoint in ["run", "serve", "bench"] {
            let command = cli.find_subcommand_mut(entrypoint).unwrap();
            let help = command
                .render_long_help()
                .to_string()
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            for explanation in [
                "Temperature 0 selects greedily",
                "does not guarantee",
                "batch sizes",
                "devices",
                "qwen3_5.f32-master",
                "qwen3_5.f32-master.gguf-q6-head.q6-f16-mmq-v1",
                "mixed-precision reference",
                "global determinism",
                "unsupported selections fail",
            ] {
                assert!(
                    help.contains(explanation),
                    "{entrypoint}: missing {explanation}"
                );
            }
        }
    }

    #[test]
    fn partial_runtime_config_preserves_defaults_and_preparation_is_typed() {
        let config: CliConfig =
            toml::from_str("[runtime]\nreusable_execution_preparation = 'on_demand'\n").unwrap();
        assert_eq!(config.server.port, CliConfig::default().server.port);
        let snapshot = ferrum_types::RuntimeConfigSnapshot::from_entries(
            config.runtime.runtime_config_entries(),
        );
        let mut engine = ferrum_types::EngineConfig::default();
        engine.apply_runtime_config_snapshot(&snapshot).unwrap();
        assert_eq!(
            engine.backend.reusable_execution_capture.preparation,
            ferrum_types::ReusableExecutionPreparationMode::OnDemand
        );
        assert!(toml::from_str::<CliConfig>(
            "[runtime]\nreusable_execution_preparation = 'unknown'\n"
        )
        .is_err());
    }

    #[test]
    fn numerical_config_roundtrip_and_legacy_defaults_preserve_policy() {
        let mut config = CliConfig::default();
        let mut legacy = serde_json::to_value(&config).unwrap();
        legacy
            .as_object_mut()
            .unwrap()
            .remove("numerical_execution");
        assert_eq!(
            serde_json::from_value::<CliConfig>(legacy)
                .unwrap()
                .numerical_execution,
            ferrum_types::NumericalExecutionPolicy::Auto,
        );
        for policy in ["auto", "qwen3_5.f32-master"] {
            config.numerical_execution = policy.parse().unwrap();
            let text = toml::to_string(&config).unwrap();
            assert_eq!(
                toml::from_str::<CliConfig>(&text)
                    .unwrap()
                    .numerical_execution,
                config.numerical_execution,
            );
        }
    }

    #[test]
    fn numerical_request_cannot_be_silently_ignored_by_unregistered_sources() {
        assert!(crate::source_resolver::define_registered_product_model(
            None,
            &mut ferrum_types::EngineConfig::default(),
            None,
        )
        .unwrap()
        .is_none());
        assert!(crate::source_resolver::define_registered_product_model(
            None,
            &mut ferrum_types::EngineConfig {
                numerical_execution: "qwen3_5.f16".parse().unwrap(),
                ..Default::default()
            },
            None,
        )
        .is_err());
    }
    use ferrum_types::RuntimeConfigEffect;

    #[tokio::test]
    async fn missing_optional_config_uses_defaults_without_creating_a_file() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "ferrum-missing-config-{}-{nonce}.toml",
            std::process::id()
        ));

        assert!(!path.exists());
        let config = CliConfig::load(&path).await.unwrap();

        assert!(
            !path.exists(),
            "loading an optional config must be read-only"
        );
        assert_eq!(config.server.port, 8000);
        assert!(config.models.default_model.is_none());
    }

    #[test]
    fn segment_binding_owner_view_config_file_parses_explicit_mode() {
        for value in ["legacy", "indexed"] {
            let config: CliConfig = toml::from_str(&format!(
                "[runtime]\nsegment_binding_owner_view_mode = \"{value}\"\n"
            ))
            .unwrap();
            let entries = config.runtime.runtime_config_entries();
            let entry = entries
                .iter()
                .find(|entry| entry.key == ferrum_types::SEGMENT_BINDING_OWNER_VIEW_MODE_CONFIG_KEY)
                .unwrap();
            assert_eq!(entry.effective_value, value);
            assert_eq!(entry.source, RuntimeConfigSource::ConfigFile);
        }
        assert!(toml::from_str::<CliConfig>(
            "[runtime]\nsegment_binding_owner_view_mode = \"automatic\"\n"
        )
        .is_err());
    }

    #[test]
    fn causal_decode_preparation_config_file_parses_explicit_mode() {
        for value in ["per-participant", "packed"] {
            let config: CliConfig = toml::from_str(&format!(
                "[runtime]\ncausal_decode_preparation_mode = \"{value}\"\n"
            ))
            .unwrap();
            let entries = config.runtime.runtime_config_entries();
            let entry = entries
                .iter()
                .find(|entry| entry.key == ferrum_types::CAUSAL_DECODE_PREPARATION_MODE_CONFIG_KEY)
                .unwrap();
            assert_eq!(entry.effective_value, value);
            assert_eq!(entry.source, RuntimeConfigSource::ConfigFile);
        }
        assert!(toml::from_str::<CliConfig>(
            "[runtime]\ncausal_decode_preparation_mode = \"automatic\"\n"
        )
        .is_err());
    }

    #[test]
    fn causal_decode_attention_grouping_config_file_parses_explicit_mode() {
        for value in [
            "contiguous",
            "indexed",
            "fixed-capacity",
            "fixed-execution-capacity",
        ] {
            let config: CliConfig = toml::from_str(&format!(
                "[runtime]\ncausal_decode_attention_grouping = \"{value}\"\n"
            ))
            .unwrap();
            let entries = config.runtime.runtime_config_entries();
            let entry = entries
                .iter()
                .find(|entry| {
                    entry.key == ferrum_types::CAUSAL_DECODE_ATTENTION_GROUPING_CONFIG_KEY
                })
                .unwrap();
            assert_eq!(entry.effective_value, value);
            assert_eq!(entry.source, RuntimeConfigSource::ConfigFile);
        }
        assert!(toml::from_str::<CliConfig>(
            "[runtime]\ncausal_decode_attention_grouping = \"automatic\"\n"
        )
        .is_err());
    }

    #[test]
    fn sampling_readback_config_file_preserves_absence_and_validates_values() {
        let absent: CliConfig = toml::from_str("[runtime]\n").unwrap();
        assert_eq!(absent.runtime.sampling_readback_mode, None);
        for value in ["uniform", "participant"] {
            let config: CliConfig = toml::from_str(&format!(
                "[runtime]\nsampling_readback_mode = \"{value}\"\n"
            ))
            .unwrap();
            let entries = config.runtime.runtime_config_entries();
            let entry = entries
                .iter()
                .find(|e| e.key == "FERRUM_SAMPLING_READBACK_MODE")
                .unwrap();
            assert_eq!(entry.effective_value, value);
            assert_eq!(entry.source, RuntimeConfigSource::ConfigFile);
        }
        assert!(
            toml::from_str::<CliConfig>("[runtime]\nsampling_readback_mode = \"automatic\"\n")
                .is_err()
        );
    }

    #[test]
    fn invocation_preparation_config_file_parses_explicit_strategy() {
        for value in ["full", "identity-projection", "decode-segment"] {
            let config: CliConfig = toml::from_str(&format!(
                "[runtime]\ninvocation_preparation_strategy = \"{value}\"\n"
            ))
            .unwrap();
            let entries = config.runtime.runtime_config_entries();
            let entry = entries
                .iter()
                .find(|entry| entry.key == "FERRUM_INVOCATION_PREPARATION_STRATEGY")
                .unwrap();
            assert_eq!(entry.effective_value, value);
            assert_eq!(entry.source, RuntimeConfigSource::ConfigFile);
        }
        assert!(toml::from_str::<CliConfig>(
            "[runtime]\ninvocation_preparation_strategy = \"automatic\"\n"
        )
        .is_err());
    }

    #[test]
    fn completion_readback_policy_config_file_parses_explicit_policy() {
        for policy in ["synchronous", "batched-u32"] {
            let config: CliConfig = toml::from_str(&format!(
                "[runtime]\ncompletion_readback_policy = \"{policy}\"\n",
            ))
            .unwrap();
            let entries = config.runtime.runtime_config_entries();
            let entry = entries
                .iter()
                .find(|entry| entry.key == ferrum_types::COMPLETION_READBACK_POLICY_CONFIG_KEY)
                .unwrap();
            assert_eq!(entry.effective_value, policy);
            assert_eq!(entry.source, RuntimeConfigSource::ConfigFile);
        }
        assert!(toml::from_str::<CliConfig>(
            "[runtime]\ncompletion_readback_policy = \"automatic\"\n",
        )
        .is_err());
    }

    #[test]
    fn program_binding_upload_config_file_parses_explicit_strategy() {
        for strategy in ["uniform-live-prefix", "compact-scatter"] {
            let config: CliConfig = toml::from_str(&format!(
                "[runtime]\nprogram_binding_upload_strategy = \"{strategy}\"\n",
            ))
            .unwrap();
            let entries = config.runtime.runtime_config_entries();
            let entry = entries
                .iter()
                .find(|entry| entry.key == "FERRUM_PROGRAM_BINDING_UPLOAD_STRATEGY")
                .unwrap();
            assert_eq!(entry.effective_value, strategy);
            assert_eq!(entry.source, RuntimeConfigSource::ConfigFile);
        }
        assert!(toml::from_str::<CliConfig>(
            "[runtime]\nprogram_binding_upload_strategy = \"automatic\"\n"
        )
        .is_err());
    }

    #[test]
    fn runtime_cli_config_emits_config_file_source_entries() {
        let runtime = RuntimeCliConfig {
            preset: Some("m3_qwen3_30b_a3b_int4".to_string()),
            kv_dtype: Some("int8".to_string()),
            kv_max_blocks: Some(4096),
            kv_capacity: Some(2048),
            paged_max_seqs: Some(64),
            attention_policy: Some(AttentionExecutionPolicy::NativeAdaptive),
            max_batched_tokens: Some(2048),
            prefill_decode_execution: Some(ferrum_types::PrefillDecodeExecution::Mixed),
            scheduler_prefill_first_until_active: Some(16),
            prefix_rendezvous_max_wait_ms: std::num::NonZeroU64::new(321),
            scheduler_active_decode_prefill_chunk: Some(24),
            scheduler_active_decode_prefill_token_budget: Some(96),
            prefix_cache: Some(false),
            layer_split_pipeline_mode: Some("batch".to_string()),
            batched_graph: Some(true),
            reusable_execution: Some(false),
            reusable_execution_preparation: Some(
                ferrum_types::ReusableExecutionPreparationMode::OnDemand,
            ),
            reusable_execution_exact_decode_widths: Some(vec![1, 2, 4, 8, 16, 24, 32]),
            reusable_execution_max_automatic_exact_decode_width: Some(32),
            unified_graph: Some(true),
            unified_graph_layers_only: Some(true),
            unified_graph_lm_head_eager: Some(true),
            batch_decode_prof: Some(true),
            use_vllm_paged_attn: Some(true),
            vllm_paged_attn_v1_short: Some(false),
            vllm_moe: Some(true),
            vllm_moe_pair_ids: Some(true),
            greedy_argmax: Some(true),
            fa_layout_varlen: Some(true),
            fa2_source: Some(true),
            fa2_direct_ffi: Some(false),
            fa2_direct_ffi_shim: Some("/tmp/libferrum_fa2_shim.so".to_string()),
            fa2_native_manifest: Some("/tmp/native/fa2/native_operator_manifest.json".to_string()),
            fa2_native_artifact: Some("/tmp/native/fa2/libferrum_native_fa2.a".to_string()),
            fa2_native_source_sha256: Some(
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".to_string(),
            ),
            fa2_native_inputs_sha256: Some(
                "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".to_string(),
            ),
            max_model_len: Some(4096),
            sequence_fit_policy: Some(SequenceFitPolicy::FullInputMustFit),
            ..Default::default()
        };
        let entries = runtime.runtime_config_entries();
        let mut engine = ferrum_types::EngineConfig::default();
        engine
            .apply_runtime_config_snapshot(&ferrum_types::RuntimeConfigSnapshot::from_entries(
                entries.clone(),
            ))
            .unwrap();
        assert_eq!(
            engine
                .scheduler
                .prefix_rendezvous_max_wait_ms
                .map(std::num::NonZeroU64::get),
            Some(321)
        );
        assert_eq!(
            entries
                .iter()
                .map(|entry| &entry.key)
                .collect::<std::collections::BTreeSet<_>>()
                .len(),
            entries.len()
        );
        let entry = |key: &str| {
            entries
                .iter()
                .find(|entry| entry.key == key)
                .unwrap_or_else(|| panic!("missing {key}"))
        };
        assert_eq!(entry("FERRUM_KV_DTYPE").effective_value, "int8");
        assert_eq!(
            entry("FERRUM_KV_DTYPE").source,
            RuntimeConfigSource::ConfigFile
        );
        assert!(entry("FERRUM_KV_DTYPE")
            .affects
            .contains(&RuntimeConfigEffect::Correctness));
        assert_eq!(entry("FERRUM_KV_MAX_BLOCKS").effective_value, "4096");
        assert_eq!(entry("FERRUM_KV_CAPACITY").effective_value, "2048");
        assert_eq!(entry("FERRUM_PAGED_MAX_SEQS").effective_value, "64");
        assert_eq!(
            entry("FERRUM_ATTENTION_POLICY").effective_value,
            "native-adaptive"
        );
        assert!(entry("FERRUM_ATTENTION_POLICY")
            .affects
            .contains(&RuntimeConfigEffect::Correctness));
        assert!(entry("FERRUM_ATTENTION_POLICY")
            .affects
            .contains(&RuntimeConfigEffect::Performance));
        assert_eq!(entry("FERRUM_MAX_BATCHED_TOKENS").effective_value, "2048");
        assert_eq!(
            entry("FERRUM_PREFILL_DECODE_EXECUTION").effective_value,
            "mixed"
        );
        assert_eq!(
            entry("FERRUM_SCHED_PREFILL_FIRST_UNTIL_ACTIVE").effective_value,
            "16"
        );
        assert_eq!(
            entry("FERRUM_ACTIVE_DECODE_PREFILL_CHUNK").effective_value,
            "24"
        );
        assert_eq!(
            entry("FERRUM_ACTIVE_DECODE_PREFILL_TOKEN_BUDGET").effective_value,
            "96"
        );
        assert!(entry("FERRUM_ACTIVE_DECODE_PREFILL_TOKEN_BUDGET")
            .affects
            .contains(&RuntimeConfigEffect::Performance));
        assert_eq!(
            entry("FERRUM_LAYER_SPLIT_PIPELINE_MODE").effective_value,
            "batch"
        );
        assert_eq!(entry("FERRUM_PREFIX_CACHE").effective_value, "0");
        assert_eq!(entry("FERRUM_BATCHED_GRAPH").effective_value, "1");
        assert_eq!(entry("FERRUM_REUSABLE_EXECUTION").effective_value, "0");
        assert_eq!(
            entry("FERRUM_REUSABLE_EXECUTION_PREPARATION").effective_value,
            "on_demand"
        );
        assert_eq!(
            entry("FERRUM_REUSABLE_EXECUTION_EXACT_DECODE_WIDTHS").effective_value,
            "1,2,4,8,16,24,32"
        );
        assert_eq!(
            entry("FERRUM_REUSABLE_EXECUTION_MAX_AUTOMATIC_EXACT_DECODE_WIDTH").effective_value,
            "32"
        );
        assert_eq!(entry("FERRUM_UNIFIED_GRAPH").effective_value, "1");
        assert_eq!(
            entry("FERRUM_UNIFIED_GRAPH_LAYERS_ONLY").effective_value,
            "1"
        );
        assert_eq!(
            entry("FERRUM_UNIFIED_GRAPH_LM_HEAD_EAGER").effective_value,
            "1"
        );
        assert_eq!(entry("FERRUM_BATCH_DECODE_PROF").effective_value, "1");
        assert!(entry("FERRUM_BATCH_DECODE_PROF")
            .affects
            .contains(&RuntimeConfigEffect::Diagnostics));
        assert_eq!(entry("FERRUM_USE_VLLM_PAGED_ATTN").effective_value, "1");
        assert_eq!(
            entry("FERRUM_VLLM_PAGED_ATTN_V1_SHORT").effective_value,
            "0"
        );
        assert_eq!(entry("FERRUM_VLLM_MOE").effective_value, "1");
        assert_eq!(entry("FERRUM_VLLM_MOE_PAIR_IDS").effective_value, "1");
        assert_eq!(entry("FERRUM_GREEDY_ARGMAX").effective_value, "1");
        assert_eq!(entry("FERRUM_FA_LAYOUT_VARLEN").effective_value, "1");
        assert_eq!(entry("FERRUM_FA2_SOURCE").effective_value, "1");
        assert_eq!(entry("FERRUM_FA2_DIRECT_FFI").effective_value, "0");
        assert_eq!(
            entry("FERRUM_FA2_DIRECT_FFI_SHIM").effective_value,
            "/tmp/libferrum_fa2_shim.so"
        );
        assert_eq!(
            entry("FERRUM_FA2_NATIVE_MANIFEST").effective_value,
            "/tmp/native/fa2/native_operator_manifest.json"
        );
        assert_eq!(
            entry("FERRUM_FA2_NATIVE_ARTIFACT").effective_value,
            "/tmp/native/fa2/libferrum_native_fa2.a"
        );
        assert_eq!(
            entry("FERRUM_FA2_NATIVE_SOURCE_SHA256").effective_value,
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        );
        assert_eq!(
            entry("FERRUM_FA2_NATIVE_INPUTS_SHA256").effective_value,
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
        );
        assert_eq!(entry("FERRUM_MAX_MODEL_LEN").effective_value, "4096");
        assert_eq!(
            entry("FERRUM_SEQUENCE_FIT_POLICY").effective_value,
            "full-input-must-fit"
        );
    }

    #[test]
    fn runtime_cli_config_diagnostic_presence_flags_are_opt_in() {
        let entries = RuntimeCliConfig {
            batch_decode_prof: Some(false),
            ..Default::default()
        }
        .runtime_config_entries();

        assert!(
            entries.is_empty(),
            "false diagnostic presence flags must not materialize as FERRUM_*_PROF=0"
        );
    }

    #[test]
    fn runtime_cli_config_batch_decode_profile_remains_instance_configuration() {
        for enabled in [false, true] {
            let config: CliConfig =
                toml::from_str(&format!("[runtime]\nbatch_decode_prof = {enabled}\n")).unwrap();
            let snapshot = ferrum_types::RuntimeConfigSnapshot::from_entries(
                config.runtime.runtime_config_entries(),
            );
            snapshot.validate_retired_options().unwrap();
            let mut engine = ferrum_types::EngineConfig::default();
            engine.apply_runtime_config_snapshot(&snapshot).unwrap();
            assert_eq!(engine.runtime.batch_decode_prof, enabled);
            assert_eq!(
                engine.runtime.profile_detail,
                ferrum_types::ObservabilityProfileDetail::Off
            );
            assert!(!engine.runtime.profile_detail.captures_execution_facts());
            assert!(!engine.runtime.profile_detail.captures_engine_token_timing());
        }
    }

    #[test]
    fn runtime_cli_config_defaults_when_missing_from_toml() {
        let config: CliConfig = toml::from_str(
            r#"
            [server]
            host = "127.0.0.1"
            port = 8000
            config_path = "server.toml"
            log_level = "info"
            hot_reload = false

            [models]
            model_dir = "./models"
            cache_dir = "./cache"

            [models.aliases]

            [models.download]
            hf_cache_dir = "./hf_cache"
            timeout_seconds = 300
            max_concurrent = 4
            retry_attempts = 3

            [benchmark]
            num_requests = 100
            concurrency = 10
            prompt_length = 512
            max_tokens = 256
            warmup_requests = 10
            output_dir = "./benchmark_results"

            [client]
            base_url = "http://127.0.0.1:8000"
            timeout_seconds = 30

            [client.retry]
            max_attempts = 3
            initial_delay_ms = 100
            max_delay_ms = 5000
            backoff_multiplier = 2.0

            [dev]
            debug = false
            profile_memory = false
            profile_gpu = false
            mock_backends = false
            test_data_dir = "./test_data"
            "#,
        )
        .unwrap();
        assert!(config.runtime.preset.is_none());
        assert!(config.runtime.kv_dtype.is_none());
        assert!(config.runtime.runtime_config_entries().is_empty());
    }

    #[test]
    fn serve_compatibility_defaults_interleaved_system_coalescing_and_accepts_disable() {
        let omitted = parse_interleaved_system_coalescing(
            r#"
            [server]
            host = "127.0.0.1"
            port = 8000
            config_path = "server.toml"
            log_level = "info"
            hot_reload = false
            "#,
        )
        .unwrap();
        assert!(omitted);

        let disabled = parse_interleaved_system_coalescing(
            r#"
            [server]
            host = "127.0.0.1"
            port = 8000
            config_path = "server.toml"
            log_level = "info"
            hot_reload = false
            interleaved_system_coalescing = false
            "#,
        )
        .unwrap();
        assert!(!disabled);
    }
    #[test]
    fn q4_mmvq_weight_decode_config_file_parses_explicit_mode() {
        for value in ["baseline", "shared-m8"] {
            let config: CliConfig =
                toml::from_str(&format!("[runtime]\nq4_mmvq_weight_decode = \"{value}\"\n"))
                    .unwrap();
            let entries = config.runtime.runtime_config_entries();
            let entry = entries
                .iter()
                .find(|entry| entry.key == ferrum_types::Q4_MMVQ_WEIGHT_DECODE_CONFIG_KEY)
                .unwrap();
            assert_eq!(entry.effective_value, value);
            assert_eq!(entry.source, RuntimeConfigSource::ConfigFile);
        }
        assert!(
            toml::from_str::<CliConfig>("[runtime]\nq4_mmvq_weight_decode = \"automatic\"\n")
                .is_err()
        );
    }
    #[test]
    fn q5_mmvq_weight_decode_config_file_parses_explicit_mode() {
        for value in ["baseline", "shared-m8"] {
            let config: CliConfig =
                toml::from_str(&format!("[runtime]\nq5_mmvq_weight_decode = \"{value}\"\n"))
                    .unwrap();
            let entries = config.runtime.runtime_config_entries();
            let entry = entries
                .iter()
                .find(|entry| entry.key == ferrum_types::Q5_MMVQ_WEIGHT_DECODE_CONFIG_KEY)
                .unwrap();
            assert_eq!(entry.effective_value, value);
            assert_eq!(entry.source, RuntimeConfigSource::ConfigFile);
        }
        assert!(
            toml::from_str::<CliConfig>("[runtime]\nq5_mmvq_weight_decode = \"automatic\"\n")
                .is_err()
        );
    }
    #[test]
    fn q8_projection_weight_preparation_config_file_parses_explicit_mode() {
        for value in ["auto", "compressed", "predecoded-f32"] {
            let config: CliConfig = toml::from_str(&format!(
                "[runtime]\nq8_projection_weight_preparation = \"{value}\"\n"
            ))
            .unwrap();
            let entries = config.runtime.runtime_config_entries();
            let entry = entries
                .iter()
                .find(|entry| {
                    entry.key == ferrum_types::Q8_PROJECTION_WEIGHT_PREPARATION_CONFIG_KEY
                })
                .unwrap();
            assert_eq!(entry.effective_value, value);
            assert_eq!(entry.source, RuntimeConfigSource::ConfigFile);
        }
        assert!(toml::from_str::<CliConfig>(
            "[runtime]\nq8_projection_weight_preparation = \"automatic\"\n"
        )
        .is_err());
    }

    #[test]
    fn causal_decode_kv_reuse_config_file_parses_explicit_mode() {
        for value in [
            "none",
            "paired-query-heads",
            "paired-query-heads-unified-v2",
        ] {
            let config: CliConfig = toml::from_str(&format!(
                "[runtime]\ncausal_decode_kv_reuse = \"{value}\"\n"
            ))
            .unwrap();
            let entries = config.runtime.runtime_config_entries();
            let entry = entries
                .iter()
                .find(|entry| entry.key == ferrum_types::CAUSAL_DECODE_KV_REUSE_CONFIG_KEY)
                .unwrap();
            assert_eq!(entry.effective_value, value);
            assert_eq!(entry.source, RuntimeConfigSource::ConfigFile);
        }
        assert!(
            toml::from_str::<CliConfig>("[runtime]\ncausal_decode_kv_reuse = \"automatic\"\n")
                .is_err()
        );
    }

    #[test]
    fn runtime_pool_preparation_config_file_has_typed_values() {
        for mode in [
            ferrum_types::RuntimePoolPreparation::OnDemand,
            ferrum_types::RuntimePoolPreparation::WithinBudget,
        ] {
            let value = mode.as_runtime_value();
            let parsed: CliConfig = toml::from_str(&format!(
                "[runtime]\nruntime_pool_preparation = \"{value}\"\n"
            ))
            .unwrap();
            assert_eq!(parsed.runtime.runtime_pool_preparation, Some(mode));
            let entries = parsed.runtime.runtime_config_entries();
            let entry = entries
                .iter()
                .find(|entry| entry.key == ferrum_types::RUNTIME_POOL_PREPARATION_CONFIG_KEY)
                .unwrap();
            assert_eq!(entry.effective_value, value);
            assert_eq!(entry.source, ferrum_types::RuntimeConfigSource::ConfigFile);
        }
        assert!(toml::from_str::<CliConfig>(
            "[runtime]\nruntime_pool_preparation = \"automatic\"\n"
        )
        .is_err());
    }

    #[test]
    fn sequence_backing_growth_config_file_has_typed_values() {
        for mode in [
            ferrum_types::SequenceBackingGrowth::Exact,
            ferrum_types::SequenceBackingGrowth::PagedGroup4,
            ferrum_types::SequenceBackingGrowth::PagedGroup4GrowOnly,
        ] {
            let value = mode.as_runtime_value();
            let parsed: CliConfig = toml::from_str(&format!(
                "[runtime]\nsequence_backing_growth = \"{value}\"\n"
            ))
            .unwrap();
            assert_eq!(parsed.runtime.sequence_backing_growth, Some(mode));
            let entries = parsed.runtime.runtime_config_entries();
            let entry = entries
                .iter()
                .find(|e| e.key == ferrum_types::SEQUENCE_BACKING_GROWTH_CONFIG_KEY)
                .unwrap();
            assert_eq!(entry.effective_value, value);
            assert_eq!(entry.source, ferrum_types::RuntimeConfigSource::ConfigFile);
        }
        assert!(toml::from_str::<CliConfig>(
            "[runtime]\nsequence_backing_growth = \"automatic\"\n"
        )
        .is_err());
    }
}
