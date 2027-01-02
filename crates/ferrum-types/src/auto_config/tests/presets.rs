use super::*;

#[test]
fn m3_preset_selects_current_safe_fast_path_without_fa2() {
    let resolved = m3(&[], CompiledKernelFeatures::m3_fast_path_without_fa2())
        .resolve()
        .unwrap();
    let decisions: BTreeMap<_, _> = resolved
        .decisions
        .iter()
        .map(|decision| (decision.selection.as_str(), decision.selected.as_str()))
        .collect();
    assert_eq!(
        decisions["attention_prefill_mixed_backend"],
        "vllm_paged_varlen"
    );
    assert_eq!(
        decisions["attention_decode_backend"],
        "vllm_paged_attn_v1_short"
    );
    assert_eq!(decisions["moe_dispatch_preference"], "vllm_marlin_enabled");
    assert!(!decisions.contains_key("moe_graph_policy"));
    assert!(resolved.runtime_config.entries.iter().all(|entry| {
        entry.key != "FERRUM_MOE_DEVICE_ROUTE" && entry.key != "FERRUM_MOE_HOST_TOPK"
    }));
    assert!(resolved
        .runtime_config
        .entries
        .iter()
        .any(|entry| { entry.key == "FERRUM_VLLM_MOE_PAIR_IDS" && entry.effective_value == "1" }));
    assert_eq!(decisions["decode_graph_policy"], "graph_disabled");
    assert_eq!(decisions["prefix_cache_policy"], "prefix_cache_disabled");
    assert_eq!(decisions["sampling_readback_path"], "gpu_greedy_argmax");
    assert_eq!(
        resolved.preset.as_deref(),
        Some(M3_QWEN3_30B_A3B_INT4_PRESET)
    );
}

#[test]
fn cuda_gptq_moe_enables_vllm_marlin_without_m3_preset() {
    // `ferrum run` resolves with the serving-default workload, NOT the m3
    // bench preset, so the old `is_m3_preset()`-gated FERRUM_VLLM_MOE never
    // fired and the 30B fell back to the slow host-route MoE (~9.7 vs ~59
    // tok/s on a 4090). A CUDA GPTQ MoE must get the vLLM-Marlin fast path
    // on capability alone.
    let hardware =
        HardwareCapabilities::rtx4090_cuda(CompiledKernelFeatures::m3_fast_path_without_fa2());
    let workload = WorkloadProfile::serving_default_for_hardware(&hardware);
    let resolved = FerrumConfigBuilder::new(snapshot(&[]))
        .with_model_capabilities(ModelCapabilities::qwen3_30b_a3b_gptq_int4())
        .with_hardware_capabilities(hardware)
        .with_workload_profile(workload)
        .resolve()
        .unwrap();
    let decisions: BTreeMap<_, _> = resolved
        .decisions
        .iter()
        .map(|decision| (decision.selection.as_str(), decision.selected.as_str()))
        .collect();
    assert_ne!(
        resolved.preset.as_deref(),
        Some(M3_QWEN3_30B_A3B_INT4_PRESET),
        "serving-default workload must not be the m3 preset"
    );
    assert_eq!(
        decisions["moe_dispatch_preference"], "vllm_marlin_enabled",
        "CUDA GPTQ MoE should get the fast vLLM-Marlin path without the m3 preset"
    );
    // The decision is not enough — the model reads FERRUM_VLLM_MOE from the
    // effective config, not the decisions. The resolved knob must be a
    // runtime_config entry so `ferrum run`'s materialize/apply propagates it.
    let entry = resolved
        .runtime_config
        .entries
        .iter()
        .find(|e| e.key == "FERRUM_VLLM_MOE");
    assert_eq!(
        entry.map(|e| e.effective_value.as_str()),
        Some("1"),
        "resolved FERRUM_VLLM_MOE must be materialized into the effective config"
    );
}

#[test]
fn cuda_qwen3_moe_enables_vllm_paged_attn_without_m3_preset() {
    // `ferrum run` and ordinary `serve` use the serving-default workload,
    // not the m3 preset. Qwen3-MoE on CUDA with the VPA kernel compiled
    // must still select and materialize the paged-attention runtime knob,
    // otherwise the effective config/decision trace says "legacy" while
    // the model runtime can take the VPA path through its own defaults.
    let hardware =
        HardwareCapabilities::rtx4090_cuda(CompiledKernelFeatures::m3_fast_path_without_fa2());
    let workload = WorkloadProfile::serving_default_for_hardware(&hardware);
    let resolved = FerrumConfigBuilder::new(snapshot(&[]))
        .with_model_capabilities(ModelCapabilities::qwen3_30b_a3b_gptq_int4())
        .with_hardware_capabilities(hardware)
        .with_workload_profile(workload)
        .resolve()
        .unwrap();
    let decisions: BTreeMap<_, _> = resolved
        .decisions
        .iter()
        .map(|decision| (decision.selection.as_str(), decision.selected.as_str()))
        .collect();
    assert_eq!(
        decisions["attention_decode_backend"], "vllm_paged_attn_v1_short",
        "CUDA Qwen3-MoE should get VPA decode without the m3 preset"
    );
    let entry = |key: &str| {
        resolved
            .runtime_config
            .entries
            .iter()
            .find(|entry| entry.key == key)
            .unwrap_or_else(|| panic!("missing runtime config entry {key}"))
    };
    assert_eq!(entry("FERRUM_USE_VLLM_PAGED_ATTN").effective_value, "1");
    assert_eq!(
        entry("FERRUM_VLLM_PAGED_ATTN_V1_SHORT").effective_value,
        "1"
    );
}

#[test]
fn cuda_qwen35_moe_enables_vllm_paged_attn_v2_without_m3_preset() {
    // Qwen3.5-MoE shares the Qwen MoE CUDA fast-path requirements, but its
    // full-attention head_dim is 256. The H256 path uses the v2 paged
    // attention launcher, so the default decision trace must not report
    // the H128-oriented v1-short path.
    let mut hardware =
        HardwareCapabilities::rtx4090_cuda(CompiledKernelFeatures::m3_fast_path_without_fa2());
    hardware.vram_bytes = Some(48 * GIB);
    let workload = WorkloadProfile::serving_default_for_hardware(&hardware);
    let model = qwen35_moe_gptq_int4_model();
    let resolved = FerrumConfigBuilder::new(snapshot(&[]))
        .with_model_capabilities(model)
        .with_hardware_capabilities(hardware)
        .with_workload_profile(workload)
        .resolve()
        .unwrap();
    let decisions: BTreeMap<_, _> = resolved
        .decisions
        .iter()
        .map(|decision| (decision.selection.as_str(), decision.selected.as_str()))
        .collect();
    assert_eq!(
        decisions["attention_prefill_mixed_backend"],
        "vllm_paged_varlen"
    );
    assert_eq!(decisions["attention_decode_backend"], "vllm_paged_attn_v2");
    let entry = |key: &str| {
        resolved
            .runtime_config
            .entries
            .iter()
            .find(|entry| entry.key == key)
            .unwrap_or_else(|| panic!("missing runtime config entry {key}"))
    };
    assert_eq!(entry("FERRUM_USE_VLLM_PAGED_ATTN").effective_value, "1");
    assert_eq!(
        entry("FERRUM_VLLM_PAGED_ATTN_V1_SHORT").effective_value,
        "0"
    );
}

#[test]
fn cuda_qwen3_moe_vllm_paged_attn_env_opt_out_is_materialized() {
    let hardware =
        HardwareCapabilities::rtx4090_cuda(CompiledKernelFeatures::m3_fast_path_without_fa2());
    let workload = WorkloadProfile::serving_default_for_hardware(&hardware);
    let resolved = FerrumConfigBuilder::new(snapshot(&[("FERRUM_USE_VLLM_PAGED_ATTN", "0")]))
        .with_model_capabilities(ModelCapabilities::qwen3_30b_a3b_gptq_int4())
        .with_hardware_capabilities(hardware)
        .with_workload_profile(workload)
        .resolve()
        .unwrap();
    let decisions: BTreeMap<_, _> = resolved
        .decisions
        .iter()
        .map(|decision| (decision.selection.as_str(), decision.selected.as_str()))
        .collect();
    assert_eq!(decisions["attention_decode_backend"], "legacy_paged_decode");
    let entry = resolved
        .runtime_config
        .entries
        .iter()
        .find(|entry| entry.key == "FERRUM_USE_VLLM_PAGED_ATTN")
        .expect("env opt-out should stay in effective config");
    assert_eq!(entry.effective_value, "0");
    assert_eq!(entry.source, RuntimeConfigSource::Env);
}

#[test]
fn qwen25_72b_layer_split_preset_selects_batch_tuned_defaults() {
    let resolved = FerrumConfigBuilder::new(qwen25_layer_split_runtime_entries(
        RuntimeConfigSource::Default,
    ))
    .with_model_capabilities(ModelCapabilities::qwen25_72b_gptq_int4())
    .with_hardware_capabilities(HardwareCapabilities::rtx4090_cuda(
        CompiledKernelFeatures::m3_fast_path_without_fa2(),
    ))
    .with_workload_profile(WorkloadProfile::qwen25_72b_gptq_int4_2x4090_layer_split())
    .resolve()
    .unwrap();
    let decision = |selection: &str| {
        resolved
            .decisions
            .iter()
            .find(|decision| decision.selection == selection)
            .unwrap_or_else(|| panic!("missing decision {selection}"))
    };

    assert_eq!(
        resolved.preset.as_deref(),
        Some(QWEN25_72B_GPTQ_INT4_2X4090_LAYER_SPLIT_PRESET)
    );
    assert_eq!(decision("kv_block_count").selected, "1024");
    assert_eq!(decision("max_sequences").selected, "16");
    assert_eq!(decision("max_batched_tokens").selected, "1536");
    assert_eq!(decision("max_model_len").selected, "4096");
    assert_eq!(
        decision("scheduler_admission_policy").selected,
        "prefill_first_until_active:16+prefill_token_budget:elastic"
    );
    assert_eq!(
        decision("scheduler_admission_policy").source,
        AutoConfigSource::Default
    );

    let doc = resolved.effective_config_document();
    assert_eq!(doc["selected_pipeline_mode"], "batch");
    assert_eq!(doc["selected_microbatch_size"], 16);
    assert_eq!(doc["selected_kv_capacity"], 1024);
}

#[test]
fn hardware_capabilities_keep_m3_preset_on_compatible_backend_paths() {
    let resolved = m3_with_hardware(
        &[],
        cpu_hardware_with_features(CompiledKernelFeatures::m3_fast_path_with_source_fa2()),
    )
    .resolve()
    .unwrap();
    let decisions: BTreeMap<_, _> = resolved
        .decisions
        .iter()
        .map(|decision| (decision.selection.as_str(), decision.selected.as_str()))
        .collect();

    assert_eq!(
        decisions["attention_prefill_mixed_backend"],
        "legacy_paged_varlen"
    );
    assert_eq!(decisions["attention_decode_backend"], "legacy_paged_decode");
    assert_eq!(decisions["moe_dispatch_preference"], "vllm_marlin_disabled");
    assert!(!decisions.contains_key("moe_graph_policy"));
    assert_eq!(decisions["sampling_readback_path"], "logits_readback");
}
