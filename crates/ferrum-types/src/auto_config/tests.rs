use super::*;
use super::{
    capacity_defaults::{kv_cache_bytes_per_token_for_model, vram_default_max_sequences},
    inputs::parse_compute_capability,
};
use std::collections::BTreeMap;

mod capacity;
mod causal_decode;
mod execution_policy;
mod fa2;
mod graphs;
mod overrides;
mod planning;
mod pools;
mod presets;
mod report;
mod scheduling;
mod weights;

fn snapshot(vars: &[(&str, &str)]) -> RuntimeConfigSnapshot {
    RuntimeConfigSnapshot::from_env_vars(vars.iter().copied())
}

fn snapshot_with_sources(vars: &[(&str, &str, RuntimeConfigSource)]) -> RuntimeConfigSnapshot {
    let mut entries: Vec<_> = vars
        .iter()
        .map(|(key, effective_value, source)| RuntimeConfigEntry {
            key: (*key).to_string(),
            effective_value: (*effective_value).to_string(),
            source: *source,
            affects: vec![RuntimeConfigEffect::Performance],
        })
        .collect();
    entries.sort_by(|a, b| a.key.cmp(&b.key));
    RuntimeConfigSnapshot { entries }
}

fn m3(vars: &[(&str, &str)], features: CompiledKernelFeatures) -> FerrumConfigBuilder {
    FerrumConfigBuilder::new(snapshot(vars))
        .with_model_capabilities(ModelCapabilities::qwen3_30b_a3b_gptq_int4())
        .with_hardware_capabilities(HardwareCapabilities::rtx4090_cuda(features))
        .with_workload_profile(WorkloadProfile::m3_qwen3_30b_a3b_int4())
        .with_selected_kv_cache_layout(SelectedKvCacheLayout::Paged {
            block_size_tokens: 16,
        })
}

fn m3_with_hardware(vars: &[(&str, &str)], hardware: HardwareCapabilities) -> FerrumConfigBuilder {
    FerrumConfigBuilder::new(snapshot(vars))
        .with_model_capabilities(ModelCapabilities::qwen3_30b_a3b_gptq_int4())
        .with_hardware_capabilities(hardware)
        .with_workload_profile(WorkloadProfile::m3_qwen3_30b_a3b_int4())
        .with_selected_kv_cache_layout(SelectedKvCacheLayout::Paged {
            block_size_tokens: 16,
        })
}

fn qwen35_moe_gptq_int4_model() -> ModelCapabilities {
    let mut model = ModelCapabilities::qwen3_30b_a3b_gptq_int4();
    model.architecture = "qwen3_5_moe".to_string();
    model.head_dim = Some(256);
    model.num_hidden_layers = Some(40);
    model.kv_heads = Some(8);
    model.estimated_weight_bytes = Some(24_419_939_760);
    model.recurrent_state_bytes_per_sequence = Some(32_931_840);
    model
}

fn synthetic_tight_recurrent_state_model() -> ModelCapabilities {
    ModelCapabilities {
        architecture: "synthetic_recurrent_state".to_string(),
        quantization: None,
        moe: None,
        max_context_len: Some(262_144),
        num_hidden_layers: Some(40),
        head_dim: Some(256),
        kv_heads: Some(8),
        estimated_weight_bytes: Some(24_419_939_760),
        recurrent_state_bytes_per_sequence: Some(65_863_680),
        supported_dtypes: vec!["fp16".to_string()],
    }
}

fn qwen25_layer_split_runtime_entries(source: RuntimeConfigSource) -> RuntimeConfigSnapshot {
    snapshot_with_sources(&[
        ("FERRUM_REQUESTED_GPU_DEVICES", "0,1", source),
        ("FERRUM_SELECTED_GPU_DEVICES", "0,1", source),
        ("FERRUM_CUDA_DEVICE_COUNT", "2", source),
        (
            "FERRUM_SELECTED_DISTRIBUTED_STRATEGY",
            "layer_split",
            source,
        ),
        (
            "FERRUM_SELECTED_LAYER_SPLIT_PLAN",
            "stage0:cuda:0:layers=0-39;stage1:cuda:1:layers=40-79",
            source,
        ),
        ("FERRUM_LAYER_SPLIT_PIPELINE_MODE", "batch", source),
        ("FERRUM_MAX_MODEL_LEN", "4096", source),
        ("FERRUM_KV_MAX_BLOCKS", "1024", source),
        ("FERRUM_KV_CAPACITY", "1024", source),
        ("FERRUM_PAGED_MAX_SEQS", "16", source),
        ("FERRUM_MAX_BATCHED_TOKENS", "1536", source),
        ("FERRUM_SCHED_PREFILL_FIRST_UNTIL_ACTIVE", "16", source),
    ])
}

fn gemma3_gptq_model() -> ModelCapabilities {
    ModelCapabilities {
        architecture: "gemma3".to_string(),
        quantization: Some("gptq_int4".to_string()),
        moe: None,
        max_context_len: Some(131_072),
        num_hidden_layers: Some(62),
        head_dim: Some(256),
        kv_heads: Some(16),
        estimated_weight_bytes: Some(15 * GIB),
        recurrent_state_bytes_per_sequence: None,
        supported_dtypes: vec!["fp16".to_string()],
    }
}

fn expect_invalid_key(vars: &[(&str, &str)], key: &str) {
    expect_invalid_key_with_features(
        vars,
        key,
        CompiledKernelFeatures::m3_fast_path_without_fa2(),
    );
}

fn expect_invalid_key_with_features(
    vars: &[(&str, &str)],
    key: &str,
    features: CompiledKernelFeatures,
) {
    expect_invalid_key_with_hardware(vars, key, HardwareCapabilities::rtx4090_cuda(features));
}

fn expect_invalid_key_with_hardware(
    vars: &[(&str, &str)],
    key: &str,
    hardware: HardwareCapabilities,
) {
    let err = m3_with_hardware(vars, hardware)
        .resolve()
        .expect_err("override should fail");
    match err {
        AutoConfigError::InvalidOverride { key: actual, .. } => assert_eq!(actual, key),
        other => panic!("expected invalid override for {key}, got {other:?}"),
    }
}

fn cpu_hardware_with_features(features: CompiledKernelFeatures) -> HardwareCapabilities {
    HardwareCapabilities {
        backend: "cpu".to_string(),
        supported_dtypes: vec!["fp32".to_string()],
        supported_kv_dtypes: vec!["fp16".to_string()],
        compiled_features: features,
        ..HardwareCapabilities::unknown()
    }
}

fn scheduler_resolution(
    backend: &str,
    authority: ExecutionPlanningModel,
    sequences: usize,
    runtime_config: RuntimeConfigSnapshot,
) -> ResolvedFerrumConfig {
    let mut hardware = HardwareCapabilities::unknown();
    hardware.backend = backend.to_owned();
    let mut workload = WorkloadProfile::serving_default();
    workload.target_concurrency = sequences;
    FerrumConfigBuilder::new(runtime_config)
        .with_hardware_capabilities(hardware)
        .with_workload_profile(workload)
        .with_execution_planning_model(authority)
        .resolve()
        .unwrap()
}
