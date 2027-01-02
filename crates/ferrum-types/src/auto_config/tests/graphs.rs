use super::*;

#[test]
fn batched_graph_override_materializes_decode_graph_policy() {
    let hardware =
        HardwareCapabilities::rtx4090_cuda(CompiledKernelFeatures::m3_fast_path_without_fa2());
    let workload = WorkloadProfile::serving_default_for_hardware(&hardware);
    let resolved = FerrumConfigBuilder::new(snapshot_with_sources(&[(
        "FERRUM_BATCHED_GRAPH",
        "1",
        RuntimeConfigSource::Cli,
    )]))
    .with_model_capabilities(ModelCapabilities::unknown())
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
        decisions["decode_graph_policy"],
        "legacy_batched_decode_graph"
    );
    let entry = resolved
        .runtime_config
        .entries
        .iter()
        .find(|entry| entry.key == "FERRUM_BATCHED_GRAPH")
        .expect("batched graph entry");
    assert_eq!(entry.effective_value, "1");
    assert_eq!(
        resolved.effective_config_document()["selected_graph_mode"],
        "legacy_batched_decode_graph"
    );
}

#[test]
fn reusable_execution_defaults_on_without_enabling_legacy_graphs() {
    let hardware =
        HardwareCapabilities::rtx4090_cuda(CompiledKernelFeatures::m3_fast_path_without_fa2());
    let workload = WorkloadProfile::serving_default_for_hardware(&hardware);
    let resolved = FerrumConfigBuilder::new(RuntimeConfigSnapshot::default())
        .with_model_capabilities(ModelCapabilities::unknown())
        .with_hardware_capabilities(hardware)
        .with_workload_profile(workload)
        .resolve()
        .unwrap();
    let entry = |key: &str| {
        resolved
            .runtime_config
            .entries
            .iter()
            .find(|entry| entry.key == key)
            .unwrap_or_else(|| panic!("missing {key} entry"))
    };
    let decisions: BTreeMap<_, _> = resolved
        .decisions
        .iter()
        .map(|decision| (decision.selection.as_str(), decision.selected.as_str()))
        .collect();

    assert_eq!(entry("FERRUM_BATCHED_GRAPH").effective_value, "0");
    assert_eq!(entry("FERRUM_REUSABLE_EXECUTION").effective_value, "1");
    assert_eq!(decisions["decode_graph_policy"], "graph_disabled");
    assert_eq!(
        decisions["reusable_execution_policy"],
        "enabled_when_runtime_capable"
    );
}

#[test]
fn reusable_execution_explicit_disable_is_preserved() {
    let hardware =
        HardwareCapabilities::rtx4090_cuda(CompiledKernelFeatures::m3_fast_path_without_fa2());
    let workload = WorkloadProfile::serving_default_for_hardware(&hardware);
    let resolved = FerrumConfigBuilder::new(snapshot_with_sources(&[(
        "FERRUM_REUSABLE_EXECUTION",
        "0",
        RuntimeConfigSource::Cli,
    )]))
    .with_model_capabilities(ModelCapabilities::unknown())
    .with_hardware_capabilities(hardware)
    .with_workload_profile(workload)
    .resolve()
    .unwrap();
    let entry = resolved
        .runtime_config
        .entries
        .iter()
        .find(|entry| entry.key == "FERRUM_REUSABLE_EXECUTION")
        .expect("reusable execution entry");
    let decision = resolved
        .decisions
        .iter()
        .find(|decision| decision.selection == "reusable_execution_policy")
        .expect("reusable execution decision");

    assert_eq!(entry.effective_value, "0");
    assert_eq!(entry.source, RuntimeConfigSource::Cli);
    assert_eq!(decision.selected, "disabled");
}

#[test]
fn unified_graph_override_materializes_decode_graph_policy() {
    let hardware =
        HardwareCapabilities::rtx4090_cuda(CompiledKernelFeatures::m3_fast_path_without_fa2());
    let workload = WorkloadProfile::serving_default_for_hardware(&hardware);
    let resolved = FerrumConfigBuilder::new(snapshot_with_sources(&[(
        "FERRUM_UNIFIED_GRAPH",
        "1",
        RuntimeConfigSource::Cli,
    )]))
    .with_model_capabilities(ModelCapabilities::unknown())
    .with_hardware_capabilities(hardware)
    .with_workload_profile(workload)
    .resolve()
    .unwrap();
    let decisions: BTreeMap<_, _> = resolved
        .decisions
        .iter()
        .map(|decision| (decision.selection.as_str(), decision.selected.as_str()))
        .collect();
    assert_eq!(decisions["decode_graph_policy"], "unified_decode_graph");
    let entry = resolved
        .runtime_config
        .entries
        .iter()
        .find(|entry| entry.key == "FERRUM_UNIFIED_GRAPH")
        .expect("unified graph entry");
    assert_eq!(entry.effective_value, "1");
    assert_eq!(
        resolved.effective_config_document()["selected_graph_mode"],
        "unified_decode_graph"
    );
}

#[test]
fn unified_graph_layers_only_override_materializes_decode_graph_policy() {
    let hardware =
        HardwareCapabilities::rtx4090_cuda(CompiledKernelFeatures::m3_fast_path_without_fa2());
    let workload = WorkloadProfile::serving_default_for_hardware(&hardware);
    let resolved = FerrumConfigBuilder::new(snapshot_with_sources(&[
        ("FERRUM_UNIFIED_GRAPH", "1", RuntimeConfigSource::Cli),
        (
            "FERRUM_UNIFIED_GRAPH_LAYERS_ONLY",
            "1",
            RuntimeConfigSource::Cli,
        ),
    ]))
    .with_model_capabilities(gemma3_gptq_model())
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
        decisions["decode_graph_policy"],
        "unified_decode_graph_layers_only"
    );
    let entry = resolved
        .runtime_config
        .entries
        .iter()
        .find(|entry| entry.key == "FERRUM_UNIFIED_GRAPH_LAYERS_ONLY")
        .expect("unified graph layers-only entry");
    assert_eq!(entry.effective_value, "1");
    assert_eq!(
        resolved.effective_config_document()["selected_graph_mode"],
        "unified_decode_graph_layers_only"
    );
}

#[test]
fn unified_graph_lm_head_eager_override_materializes_decode_graph_policy() {
    let hardware =
        HardwareCapabilities::rtx4090_cuda(CompiledKernelFeatures::m3_fast_path_without_fa2());
    let workload = WorkloadProfile::serving_default_for_hardware(&hardware);
    let resolved = FerrumConfigBuilder::new(snapshot_with_sources(&[
        ("FERRUM_UNIFIED_GRAPH", "1", RuntimeConfigSource::Cli),
        (
            "FERRUM_UNIFIED_GRAPH_LM_HEAD_EAGER",
            "1",
            RuntimeConfigSource::Cli,
        ),
    ]))
    .with_model_capabilities(gemma3_gptq_model())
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
        decisions["decode_graph_policy"],
        "unified_decode_graph_lm_head_eager"
    );
    let entry = resolved
        .runtime_config
        .entries
        .iter()
        .find(|entry| entry.key == "FERRUM_UNIFIED_GRAPH_LM_HEAD_EAGER")
        .expect("unified graph lm-head-eager entry");
    assert_eq!(entry.effective_value, "1");
    assert_eq!(
        resolved.effective_config_document()["selected_graph_mode"],
        "unified_decode_graph_lm_head_eager"
    );
}

#[test]
fn unified_graph_layers_only_requires_unified_graph() {
    let hardware =
        HardwareCapabilities::rtx4090_cuda(CompiledKernelFeatures::m3_fast_path_without_fa2());
    let workload = WorkloadProfile::serving_default_for_hardware(&hardware);
    let err = FerrumConfigBuilder::new(snapshot(&[("FERRUM_UNIFIED_GRAPH_LAYERS_ONLY", "1")]))
        .with_model_capabilities(ModelCapabilities::unknown())
        .with_hardware_capabilities(hardware)
        .with_workload_profile(workload)
        .resolve()
        .expect_err("layers-only graph scope should require unified graph");
    assert!(matches!(
        err,
        AutoConfigError::InvalidOverride { key, .. }
            if key == "FERRUM_UNIFIED_GRAPH_LAYERS_ONLY"
    ));
}

#[test]
fn unified_graph_lm_head_eager_requires_unified_graph() {
    let hardware =
        HardwareCapabilities::rtx4090_cuda(CompiledKernelFeatures::m3_fast_path_without_fa2());
    let workload = WorkloadProfile::serving_default_for_hardware(&hardware);
    let err = FerrumConfigBuilder::new(snapshot(&[("FERRUM_UNIFIED_GRAPH_LM_HEAD_EAGER", "1")]))
        .with_model_capabilities(ModelCapabilities::unknown())
        .with_hardware_capabilities(hardware)
        .with_workload_profile(workload)
        .resolve()
        .expect_err("lm-head-eager graph scope should require unified graph");
    assert!(matches!(
        err,
        AutoConfigError::InvalidOverride { key, .. }
            if key == "FERRUM_UNIFIED_GRAPH_LM_HEAD_EAGER"
    ));
}

#[test]
fn unified_graph_lm_head_eager_conflicts_with_layers_only() {
    let hardware =
        HardwareCapabilities::rtx4090_cuda(CompiledKernelFeatures::m3_fast_path_without_fa2());
    let workload = WorkloadProfile::serving_default_for_hardware(&hardware);
    let err = FerrumConfigBuilder::new(snapshot(&[
        ("FERRUM_UNIFIED_GRAPH", "1"),
        ("FERRUM_UNIFIED_GRAPH_LAYERS_ONLY", "1"),
        ("FERRUM_UNIFIED_GRAPH_LM_HEAD_EAGER", "1"),
    ]))
    .with_model_capabilities(ModelCapabilities::unknown())
    .with_hardware_capabilities(hardware)
    .with_workload_profile(workload)
    .resolve()
    .expect_err("lm-head-eager graph scope should conflict with layers-only graph scope");
    assert!(matches!(
        err,
        AutoConfigError::InvalidOverride { key, .. }
            if key == "FERRUM_UNIFIED_GRAPH_LM_HEAD_EAGER"
    ));
}

#[test]
fn batched_graph_requires_cuda_graph_support() {
    let mut features = CompiledKernelFeatures::m3_fast_path_without_fa2();
    features.cuda_graph = false;
    let hardware = HardwareCapabilities::rtx4090_cuda(features);
    let workload = WorkloadProfile::serving_default_for_hardware(&hardware);
    let err = FerrumConfigBuilder::new(snapshot(&[("FERRUM_BATCHED_GRAPH", "1")]))
        .with_model_capabilities(ModelCapabilities::unknown())
        .with_hardware_capabilities(hardware)
        .with_workload_profile(workload)
        .resolve()
        .expect_err("batched graph should require compiled graph support");
    assert!(matches!(
        err,
        AutoConfigError::InvalidOverride { key, .. } if key == "FERRUM_BATCHED_GRAPH"
    ));
}

#[test]
fn unified_graph_requires_cuda_graph_support() {
    let mut features = CompiledKernelFeatures::m3_fast_path_without_fa2();
    features.cuda_graph = false;
    let hardware = HardwareCapabilities::rtx4090_cuda(features);
    let workload = WorkloadProfile::serving_default_for_hardware(&hardware);
    let err = FerrumConfigBuilder::new(snapshot(&[("FERRUM_UNIFIED_GRAPH", "1")]))
        .with_model_capabilities(ModelCapabilities::unknown())
        .with_hardware_capabilities(hardware)
        .with_workload_profile(workload)
        .resolve()
        .expect_err("unified graph should require compiled graph support");
    assert!(matches!(
        err,
        AutoConfigError::InvalidOverride { key, .. } if key == "FERRUM_UNIFIED_GRAPH"
    ));
}

#[test]
fn unified_graph_rejects_gemma3_sandwich_models() {
    let hardware =
        HardwareCapabilities::rtx4090_cuda(CompiledKernelFeatures::m3_fast_path_without_fa2());
    let workload = WorkloadProfile::serving_default_for_hardware(&hardware);
    let err = FerrumConfigBuilder::new(snapshot(&[("FERRUM_UNIFIED_GRAPH", "1")]))
        .with_model_capabilities(gemma3_gptq_model())
        .with_hardware_capabilities(hardware)
        .with_workload_profile(workload)
        .resolve()
        .expect_err("Gemma3 unified graph should stay disabled until graph instantiate fits");
    assert!(matches!(
        err,
        AutoConfigError::InvalidOverride { key, .. } if key == "FERRUM_UNIFIED_GRAPH"
    ));
}

#[test]
fn batched_graph_rejects_non_cuda_backend() {
    let hardware = cpu_hardware_with_features(CompiledKernelFeatures::m3_fast_path_without_fa2());
    let workload = WorkloadProfile::serving_default_for_hardware(&hardware);
    let err = FerrumConfigBuilder::new(snapshot(&[("FERRUM_BATCHED_GRAPH", "1")]))
        .with_model_capabilities(ModelCapabilities::unknown())
        .with_hardware_capabilities(hardware)
        .with_workload_profile(workload)
        .resolve()
        .expect_err("batched graph should require CUDA");
    assert!(matches!(
        err,
        AutoConfigError::InvalidOverride { key, .. } if key == "FERRUM_BATCHED_GRAPH"
    ));
}
