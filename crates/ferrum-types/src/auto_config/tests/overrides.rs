use super::*;

#[test]
fn retired_native_overrides_are_rejected_for_every_executor() {
    for key in [
        "FERRUM_MARLIN_TILE",
        "FERRUM_VLLM_MOE_THREAD_K",
        "FERRUM_VLLM_MOE_THREAD_N",
        "FERRUM_VLLM_MOE_BLOCKS_PER_SM",
    ] {
        for value in ["", "0", "-1", "128"] {
            for authority in [
                ExecutionPlanningModel::ExecutorManaged,
                ExecutionPlanningModel::CompiledPlan,
            ] {
                let error = FerrumConfigBuilder::new(snapshot(&[(key, value)]))
                    .with_execution_planning_model(authority)
                    .resolve()
                    .expect_err("native overrides must not affect executor selection");
                assert!(matches!(error,
                    AutoConfigError::InvalidOverride { key: actual, reason }
                    if actual == key && reason.contains("retired")
                ));
            }
        }
    }
}

#[test]
fn retired_execution_controls_are_rejected_for_every_executor() {
    for key in [
        "FERRUM_WHOLE_PROMPT_PREFIX_CACHE",
        "FERRUM_SPEC_DRAFT",
        "FERRUM_SPEC_N",
    ] {
        for value in ["", "false", "0", "1"] {
            for authority in [
                ExecutionPlanningModel::ExecutorManaged,
                ExecutionPlanningModel::CompiledPlan,
            ] {
                let error = FerrumConfigBuilder::new(snapshot(&[(key, value)]))
                    .with_execution_planning_model(authority)
                    .resolve()
                    .expect_err("retired controls must not select ordinary decoding");
                assert!(matches!(error,
                    AutoConfigError::InvalidOverride { key: actual, reason }
                    if actual == key && reason.contains("retired")
                ));
            }
        }
    }
}

#[test]
fn retired_legacy_moe_controls_are_rejected_for_every_executor() {
    for key in [
        "FERRUM_MOE_GRAPH",
        "FERRUM_MOE_DEVICE_ROUTE",
        "FERRUM_MOE_HOST_TOPK",
        "FERRUM_MOE_FUSED_GATE_UP_SILU",
        "FERRUM_MOE_DIRECT_DISPATCH",
        "FERRUM_MOE_BATCHED",
        "FERRUM_MOE_BATCHED_DECODE",
        "FERRUM_MOE_BATCH_THRESHOLD",
        "FERRUM_MOE_BUCKETED",
        "FERRUM_MOE_PREFILL_THRESHOLD",
        "FERRUM_QWEN_UNIFIED_PREFILL",
        "FERRUM_QWEN_UNIFIED_TRACE",
        "FERRUM_UNIFIED_GREEDY_ARGMAX",
        "FERRUM_UNIFIED_LAYER_PROF",
        "FERRUM_UNIFIED_LAYER_PROF_EVERY",
        "FERRUM_UNIFIED_LAYER_PROF_MAX_M",
        "FERRUM_UNIFIED_LAYER_PROF_MIN_SEQS",
        "FERRUM_VLLM_DECODE_VARLEN",
        "FERRUM_VLLM_VARLEN_TILED_Q4",
    ] {
        for value in ["0", "1"] {
            for authority in [
                ExecutionPlanningModel::ExecutorManaged,
                ExecutionPlanningModel::CompiledPlan,
            ] {
                let error = FerrumConfigBuilder::new(snapshot(&[(key, value)]))
                    .with_execution_planning_model(authority)
                    .resolve()
                    .expect_err("removed legacy controls cannot silently apply to typed MoE");
                assert!(matches!(error,
                    AutoConfigError::InvalidOverride { key: actual, reason }
                    if actual == key && reason.contains("retired")
                ));
            }
        }
    }
}

#[test]
fn invalid_layer_split_pipeline_mode_is_rejected() {
    expect_invalid_key_with_hardware(
        &[("FERRUM_LAYER_SPLIT_PIPELINE_MODE", "serial")],
        "FERRUM_LAYER_SPLIT_PIPELINE_MODE",
        HardwareCapabilities::rtx4090_cuda(CompiledKernelFeatures::m3_fast_path_without_fa2()),
    );
}

#[test]
fn hardware_incompatible_attention_and_sampling_overrides_are_rejected() {
    let cpu = cpu_hardware_with_features(CompiledKernelFeatures::m3_fast_path_with_source_fa2());
    expect_invalid_key_with_hardware(
        &[("FERRUM_USE_VLLM_PAGED_ATTN", "1")],
        "FERRUM_USE_VLLM_PAGED_ATTN",
        cpu.clone(),
    );
    expect_invalid_key_with_hardware(&[("FERRUM_VLLM_MOE", "1")], "FERRUM_VLLM_MOE", cpu.clone());
    expect_invalid_key_with_hardware(
        &[("FERRUM_GREEDY_ARGMAX", "1")],
        "FERRUM_GREEDY_ARGMAX",
        cpu.clone(),
    );
    expect_invalid_key_with_hardware(&[("FERRUM_FA2_SOURCE", "1")], "FERRUM_FA2_SOURCE", cpu);

    let mut old_cuda =
        HardwareCapabilities::rtx4090_cuda(CompiledKernelFeatures::m3_fast_path_with_source_fa2());
    old_cuda.compute_capability = Some("7.5".to_string());
    expect_invalid_key_with_hardware(&[("FERRUM_FA2_SOURCE", "1")], "FERRUM_FA2_SOURCE", old_cuda);
}

#[test]
fn validates_invalid_override_matrix() {
    expect_invalid_key(
        &[("FERRUM_USE_VLLM_PAGED_ATTN", "maybe")],
        "FERRUM_USE_VLLM_PAGED_ATTN",
    );
    expect_invalid_key(&[("FERRUM_PREFIX_CACHE", "maybe")], "FERRUM_PREFIX_CACHE");
    expect_invalid_key(
        &[
            ("FERRUM_FA_LAYOUT_VARLEN", "1"),
            ("FERRUM_USE_VLLM_PAGED_ATTN", "0"),
        ],
        "FERRUM_FA_LAYOUT_VARLEN",
    );
    expect_invalid_key(&[("FERRUM_FA2_DIRECT_FFI", "1")], "FERRUM_FA2_DIRECT_FFI");
    expect_invalid_key_with_features(
        &[("FERRUM_VLLM_MOE", "1")],
        "FERRUM_VLLM_MOE",
        CompiledKernelFeatures::default(),
    );
    expect_invalid_key(
        &[("FERRUM_MOE_DEVICE_ROUTE", "1"), ("FERRUM_VLLM_MOE", "0")],
        "FERRUM_MOE_DEVICE_ROUTE",
    );
    expect_invalid_key(
        &[("FERRUM_VLLM_MOE_PAIR_IDS", "1"), ("FERRUM_VLLM_MOE", "0")],
        "FERRUM_VLLM_MOE_PAIR_IDS",
    );
    expect_invalid_key(
        &[("FERRUM_MOE_GRAPH", "1"), ("FERRUM_VLLM_MOE", "0")],
        "FERRUM_MOE_GRAPH",
    );
    expect_invalid_key(&[("FERRUM_KV_MAX_BLOCKS", "0")], "FERRUM_KV_MAX_BLOCKS");
    expect_invalid_key(&[("FERRUM_PAGED_MAX_SEQS", "0")], "FERRUM_PAGED_MAX_SEQS");
    expect_invalid_key(
        &[
            ("FERRUM_PAGED_MAX_SEQS", "32"),
            ("FERRUM_MAX_BATCHED_TOKENS", "16"),
        ],
        "FERRUM_MAX_BATCHED_TOKENS",
    );
    expect_invalid_key(
        &[
            ("FERRUM_KV_MAX_BLOCKS", "16"),
            ("FERRUM_MAX_BATCHED_TOKENS", "512"),
        ],
        "FERRUM_MAX_BATCHED_TOKENS",
    );
    expect_invalid_key(&[("FERRUM_MAX_MODEL_LEN", "0")], "FERRUM_MAX_MODEL_LEN");
    expect_invalid_key(&[("FERRUM_MAX_MODEL_LEN", "50000")], "FERRUM_MAX_MODEL_LEN");
    expect_invalid_key(
        &[
            ("FERRUM_KV_MAX_BLOCKS", "16"),
            ("FERRUM_MAX_MODEL_LEN", "1024"),
        ],
        "FERRUM_KV_MAX_BLOCKS",
    );
    expect_invalid_key(&[("FERRUM_DTYPE", "bf16")], "FERRUM_DTYPE");
    expect_invalid_key(&[("FERRUM_KV_DTYPE", "fp8")], "FERRUM_KV_DTYPE");
    expect_invalid_key(
        &[
            ("FERRUM_VLLM_PAGED_ATTN_V1_SHORT", "1"),
            ("FERRUM_USE_VLLM_PAGED_ATTN", "0"),
        ],
        "FERRUM_VLLM_PAGED_ATTN_V1_SHORT",
    );
}
