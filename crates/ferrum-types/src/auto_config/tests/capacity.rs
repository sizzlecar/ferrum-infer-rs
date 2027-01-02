use super::*;

#[test]
fn hardware_capacity_sizes_default_sequence_budget_without_overriding_user_values() {
    let mut small_gpu =
        HardwareCapabilities::rtx4090_cuda(CompiledKernelFeatures::m3_fast_path_without_fa2());
    small_gpu.sm_count = Some(16);
    small_gpu.vram_bytes = Some(24 * 1024 * 1024 * 1024);

    let resolved = m3_with_hardware(&[], small_gpu.clone()).resolve().unwrap();
    let decision = |selection: &str| {
        resolved
            .decisions
            .iter()
            .find(|decision| decision.selection == selection)
            .unwrap()
    };
    let max_sequences = decision("max_sequences");
    assert_eq!(max_sequences.selected, "4");
    assert_eq!(max_sequences.source, AutoConfigSource::HardwareCapability);
    let max_batched_tokens = decision("max_batched_tokens");
    assert_eq!(max_batched_tokens.selected, "256");
    assert_eq!(
        max_batched_tokens.source,
        AutoConfigSource::HardwareCapability
    );

    let resolved = m3_with_hardware(&[("FERRUM_PAGED_MAX_SEQS", "16")], small_gpu)
        .resolve()
        .unwrap();
    let max_sequences = resolved
        .decisions
        .iter()
        .find(|decision| decision.selection == "max_sequences")
        .unwrap();
    assert_eq!(max_sequences.selected, "16");
    assert_eq!(max_sequences.source, AutoConfigSource::Env);
    assert_eq!(
        max_sequences.source_key.as_deref(),
        Some("FERRUM_PAGED_MAX_SEQS")
    );
}

#[test]
fn vram_capacity_caps_m3_default_sequence_budget() {
    let mut low_vram_gpu =
        HardwareCapabilities::rtx4090_cuda(CompiledKernelFeatures::m3_fast_path_without_fa2());
    low_vram_gpu.sm_count = Some(128);
    low_vram_gpu.vram_bytes = Some(7 * 1024 * 1024 * 1024);

    let resolved = m3_with_hardware(&[], low_vram_gpu).resolve().unwrap();
    let max_sequences = resolved
        .decisions
        .iter()
        .find(|decision| decision.selection == "max_sequences")
        .unwrap();
    assert_eq!(max_sequences.selected, "4");
    assert_eq!(max_sequences.source, AutoConfigSource::HardwareCapability);
}

#[test]
fn memory_budget_keeps_rtx4090_m3_kv_blocks_but_caps_constrained_vram() {
    let resolved = m3(&[], CompiledKernelFeatures::m3_fast_path_without_fa2())
        .resolve()
        .unwrap();
    let decision = |selection: &str| {
        resolved
            .decisions
            .iter()
            .find(|decision| decision.selection == selection)
            .unwrap()
    };
    assert_eq!(decision("kv_block_count").selected, "2048");
    assert_eq!(
        decision("kv_block_count").source,
        AutoConfigSource::WorkloadPreset
    );

    let mut constrained =
        HardwareCapabilities::rtx4090_cuda(CompiledKernelFeatures::m3_fast_path_without_fa2());
    constrained.vram_bytes = Some(20 * 1024 * 1024 * 1024);
    let resolved = m3_with_hardware(&[], constrained).resolve().unwrap();
    let decision = |selection: &str| {
        resolved
            .decisions
            .iter()
            .find(|decision| decision.selection == selection)
            .unwrap()
    };
    assert_eq!(decision("kv_block_count").selected, "2");
    assert_eq!(
        decision("kv_block_count").source,
        AutoConfigSource::HardwareCapability
    );
    assert_eq!(decision("max_batched_tokens").selected, "32");
    assert_eq!(
        decision("max_batched_tokens").source,
        AutoConfigSource::HardwareCapability
    );
}

#[test]
fn compute_capability_parser_accepts_major_minor_and_major_only() {
    assert_eq!(parse_compute_capability("8.9"), Some((8, 9)));
    assert_eq!(parse_compute_capability("9"), Some((9, 0)));
    assert_eq!(parse_compute_capability("N/A"), None);
}

#[test]
fn vram_capacity_tiers_are_monotonic() {
    assert_eq!(vram_default_max_sequences(24 * 1024 * 1024 * 1024), 32);
    assert_eq!(vram_default_max_sequences(16 * 1024 * 1024 * 1024), 16);
    assert_eq!(vram_default_max_sequences(8 * 1024 * 1024 * 1024), 8);
    assert_eq!(vram_default_max_sequences(6 * 1024 * 1024 * 1024), 4);
}

#[test]
fn accelerator_serving_default_uses_hardware_concurrency_budget() {
    let hardware =
        HardwareCapabilities::rtx4090_cuda(CompiledKernelFeatures::m3_fast_path_without_fa2());
    let workload = WorkloadProfile::serving_default_for_hardware(&hardware);
    assert_eq!(workload.target_concurrency, 32);

    let resolved = FerrumConfigBuilder::new(snapshot(&[]))
        .with_model_capabilities(ModelCapabilities::unknown())
        .with_hardware_capabilities(hardware)
        .with_workload_profile(workload)
        .resolve()
        .unwrap();
    let max_sequences = resolved
        .decisions
        .iter()
        .find(|decision| decision.selection == "max_sequences")
        .unwrap();
    assert_eq!(max_sequences.selected, "32");
    let scheduler = resolved
        .decisions
        .iter()
        .find(|decision| decision.selection == "scheduler_admission_policy")
        .unwrap();
    assert_eq!(
        scheduler.selected,
        "prefill_first_until_active:32+prefill_token_budget:elastic"
    );
    assert_eq!(scheduler.source, AutoConfigSource::Default);
    let scheduler_entry = resolved
        .runtime_config
        .entries
        .iter()
        .find(|entry| entry.key == "FERRUM_SCHED_PREFILL_FIRST_UNTIL_ACTIVE")
        .unwrap_or_else(|| panic!("missing FERRUM_SCHED_PREFILL_FIRST_UNTIL_ACTIVE entry"));
    assert_eq!(scheduler_entry.effective_value, "32");
    assert_eq!(scheduler_entry.source, RuntimeConfigSource::Default);
    assert!(resolved
        .runtime_config
        .entries
        .iter()
        .all(|entry| entry.key != "FERRUM_SCHED_PREFILL_STEP_CHUNK"));
}

#[test]
fn accelerator_serving_default_enables_greedy_argmax_when_compiled() {
    let hardware =
        HardwareCapabilities::rtx4090_cuda(CompiledKernelFeatures::m3_fast_path_without_fa2());
    let workload = WorkloadProfile::serving_default_for_hardware(&hardware);
    let resolved = FerrumConfigBuilder::new(snapshot(&[]))
        .with_model_capabilities(ModelCapabilities::unknown())
        .with_hardware_capabilities(hardware)
        .with_workload_profile(workload)
        .resolve()
        .unwrap();
    let sampling = resolved
        .decisions
        .iter()
        .find(|decision| decision.selection == "sampling_readback_path")
        .unwrap();
    assert_eq!(sampling.selected, "gpu_greedy_argmax");
    assert_eq!(sampling.source, AutoConfigSource::HardwareCapability);
    let greedy_entry = resolved
        .runtime_config
        .entries
        .iter()
        .find(|entry| entry.key == "FERRUM_GREEDY_ARGMAX")
        .unwrap_or_else(|| panic!("missing FERRUM_GREEDY_ARGMAX entry"));
    assert_eq!(greedy_entry.effective_value, "1");
}

#[test]
fn explicit_greedy_argmax_disable_keeps_logits_readback() {
    let hardware =
        HardwareCapabilities::rtx4090_cuda(CompiledKernelFeatures::m3_fast_path_without_fa2());
    let workload = WorkloadProfile::serving_default_for_hardware(&hardware);
    let resolved = FerrumConfigBuilder::new(snapshot_with_sources(&[(
        "FERRUM_GREEDY_ARGMAX",
        "0",
        RuntimeConfigSource::Cli,
    )]))
    .with_model_capabilities(ModelCapabilities::unknown())
    .with_hardware_capabilities(hardware)
    .with_workload_profile(workload)
    .resolve()
    .unwrap();
    let sampling = resolved
        .decisions
        .iter()
        .find(|decision| decision.selection == "sampling_readback_path")
        .unwrap();
    assert_eq!(sampling.selected, "logits_readback");
    assert_eq!(sampling.source, AutoConfigSource::Cli);
    let greedy_entry = resolved
        .runtime_config
        .entries
        .iter()
        .find(|entry| entry.key == "FERRUM_GREEDY_ARGMAX")
        .unwrap_or_else(|| panic!("missing FERRUM_GREEDY_ARGMAX entry"));
    assert_eq!(greedy_entry.effective_value, "0");
}

#[test]
fn cpu_serving_default_keeps_single_sequence_budget() {
    let hardware = HardwareCapabilities {
        backend: "cpu".to_string(),
        supported_dtypes: vec!["fp32".to_string()],
        ..HardwareCapabilities::unknown()
    };
    let workload = WorkloadProfile::serving_default_for_hardware(&hardware);
    assert_eq!(workload.target_concurrency, 1);
    let resolved = FerrumConfigBuilder::new(snapshot(&[]))
        .with_model_capabilities(ModelCapabilities::unknown())
        .with_hardware_capabilities(hardware)
        .with_workload_profile(workload)
        .resolve()
        .unwrap();
    let scheduler = resolved
        .decisions
        .iter()
        .find(|decision| decision.selection == "scheduler_admission_policy")
        .unwrap();
    assert_eq!(scheduler.selected, "prompt_token_estimate");
    assert!(resolved
        .runtime_config
        .entries
        .iter()
        .all(|entry| entry.key != "FERRUM_SCHED_PREFILL_FIRST_UNTIL_ACTIVE"));
    assert!(resolved
        .runtime_config
        .entries
        .iter()
        .all(|entry| entry.key != "FERRUM_SCHED_PREFILL_STEP_CHUNK"));
}

#[test]
fn requested_max_model_len_is_optional_and_reflected_when_valid() {
    let default_resolved = m3(&[], CompiledKernelFeatures::m3_fast_path_without_fa2())
        .resolve()
        .unwrap();
    assert!(!default_resolved
        .decisions
        .iter()
        .any(|decision| decision.selection == "max_model_len"));

    let resolved = m3(
        &[
            ("FERRUM_KV_MAX_BLOCKS", "64"),
            ("FERRUM_MAX_MODEL_LEN", "1024"),
        ],
        CompiledKernelFeatures::m3_fast_path_without_fa2(),
    )
    .resolve()
    .unwrap();
    let max_model_len = resolved
        .decisions
        .iter()
        .find(|decision| decision.selection == "max_model_len")
        .unwrap();
    assert_eq!(max_model_len.selected, "1024");
    assert_eq!(
        max_model_len.source_key.as_deref(),
        Some("FERRUM_MAX_MODEL_LEN")
    );
}
