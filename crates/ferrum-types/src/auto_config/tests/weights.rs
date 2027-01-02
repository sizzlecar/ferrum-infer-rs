use super::*;

#[test]
fn q4_mmvq_weight_decode_resolves_sources_and_rejects_unsupported_execution() {
    let key = crate::Q4_MMVQ_WEIGHT_DECODE_CONFIG_KEY;
    for backend in ["cpu", "metal", "cuda"] {
        for authority in [
            ExecutionPlanningModel::ExecutorManaged,
            ExecutionPlanningModel::CompiledPlan,
        ] {
            for compiled in [false, true] {
                for mode in ["baseline", "shared-m8", "shared-m4-m8"] {
                    let mut hardware = HardwareCapabilities::unknown();
                    hardware.backend = backend.into();
                    hardware.compiled_features.cuda = backend == "cuda";
                    hardware.compiled_features.cuda_q4_shared_weight_decode = compiled;
                    let builder = FerrumConfigBuilder::new(RuntimeConfigSnapshot::from_entries([
                        RuntimeConfigEntry::new(key, mode, RuntimeConfigSource::Cli),
                    ]))
                    .with_hardware_capabilities(hardware)
                    .with_execution_planning_model(authority);
                    let result = builder.resolve();
                    let supported = mode == "baseline"
                        || (backend == "cuda"
                            && authority == ExecutionPlanningModel::CompiledPlan
                            && compiled);
                    if supported {
                        let resolved = result.unwrap();
                        let mut engine = crate::EngineConfig::default();
                        engine
                            .apply_runtime_config_snapshot(&resolved.runtime_config)
                            .unwrap();
                        assert_eq!(
                            engine.runtime.q4_mmvq_weight_decode.as_runtime_value(),
                            mode
                        );
                        let decision = resolved
                            .decisions
                            .iter()
                            .find(|d| d.selection == "q4_mmvq_weight_decode")
                            .unwrap();
                        assert_eq!(decision.source, AutoConfigSource::Cli);
                    } else {
                        assert!(
                            matches!(result, Err(AutoConfigError::InvalidOverride { key: actual, .. }) if actual == key)
                        );
                    }
                }
            }
        }
    }
    for source in [
        RuntimeConfigSource::Default,
        RuntimeConfigSource::ConfigFile,
        RuntimeConfigSource::Cli,
    ] {
        let mut hardware = HardwareCapabilities::unknown();
        hardware.backend = "cuda".into();
        hardware.compiled_features.cuda = true;
        hardware.compiled_features.cuda_q4_shared_weight_decode = true;
        let resolved = FerrumConfigBuilder::new(RuntimeConfigSnapshot::from_entries([
            RuntimeConfigEntry::new(key, "shared-m8", source),
        ]))
        .with_hardware_capabilities(hardware)
        .with_execution_planning_model(ExecutionPlanningModel::CompiledPlan)
        .resolve()
        .unwrap();
        let entry = resolved
            .runtime_config
            .entries
            .iter()
            .find(|e| e.key == key)
            .unwrap();
        assert_eq!(entry.source, source);
    }
}
#[test]
fn q5_mmvq_weight_decode_resolves_sources_and_rejects_unsupported_execution() {
    let key = crate::Q5_MMVQ_WEIGHT_DECODE_CONFIG_KEY;
    for backend in ["cpu", "metal", "cuda"] {
        for authority in [
            ExecutionPlanningModel::ExecutorManaged,
            ExecutionPlanningModel::CompiledPlan,
        ] {
            for compiled in [false, true] {
                for mode in ["baseline", "shared-m8", "shared-m4-m8"] {
                    let mut hardware = HardwareCapabilities::unknown();
                    hardware.backend = backend.into();
                    hardware.compiled_features.cuda = backend == "cuda";
                    hardware.compiled_features.cuda_q5_shared_weight_decode = compiled;
                    let builder = FerrumConfigBuilder::new(RuntimeConfigSnapshot::from_entries([
                        RuntimeConfigEntry::new(key, mode, RuntimeConfigSource::Cli),
                    ]))
                    .with_hardware_capabilities(hardware)
                    .with_execution_planning_model(authority);
                    let result = builder.resolve();
                    let supported = mode == "baseline"
                        || (backend == "cuda"
                            && authority == ExecutionPlanningModel::CompiledPlan
                            && compiled);
                    if supported {
                        let resolved = result.unwrap();
                        let mut engine = crate::EngineConfig::default();
                        engine
                            .apply_runtime_config_snapshot(&resolved.runtime_config)
                            .unwrap();
                        assert_eq!(
                            engine.runtime.q5_mmvq_weight_decode.as_runtime_value(),
                            mode
                        );
                        let decision = resolved
                            .decisions
                            .iter()
                            .find(|d| d.selection == "q5_mmvq_weight_decode")
                            .unwrap();
                        assert_eq!(decision.source, AutoConfigSource::Cli);
                    } else {
                        assert!(
                            matches!(result, Err(AutoConfigError::InvalidOverride { key: actual, .. }) if actual == key)
                        );
                    }
                }
            }
        }
    }
    for source in [
        RuntimeConfigSource::Default,
        RuntimeConfigSource::ConfigFile,
        RuntimeConfigSource::Cli,
    ] {
        let mut hardware = HardwareCapabilities::unknown();
        hardware.backend = "cuda".into();
        hardware.compiled_features.cuda = true;
        hardware.compiled_features.cuda_q5_shared_weight_decode = true;
        let resolved = FerrumConfigBuilder::new(RuntimeConfigSnapshot::from_entries([
            RuntimeConfigEntry::new(key, "shared-m8", source),
        ]))
        .with_hardware_capabilities(hardware)
        .with_execution_planning_model(ExecutionPlanningModel::CompiledPlan)
        .resolve()
        .unwrap();
        let entry = resolved
            .runtime_config
            .entries
            .iter()
            .find(|e| e.key == key)
            .unwrap();
        assert_eq!(entry.source, source);
    }
}

#[test]
fn q8_projection_weight_preparation_requires_cuda_plan_runtime() {
    let key = crate::Q8_PROJECTION_WEIGHT_PREPARATION_CONFIG_KEY;
    for backend in ["cpu", "cuda"] {
        for authority in [
            ExecutionPlanningModel::ExecutorManaged,
            ExecutionPlanningModel::CompiledPlan,
        ] {
            for compiled in [false, true] {
                for mode in ["auto", "compressed", "predecoded-f32"] {
                    let mut hardware = HardwareCapabilities::unknown();
                    hardware.backend = backend.into();
                    hardware.compiled_features.cuda = compiled;
                    let result = FerrumConfigBuilder::new(RuntimeConfigSnapshot::from_entries([
                        RuntimeConfigEntry::new(key, mode, RuntimeConfigSource::Cli),
                    ]))
                    .with_hardware_capabilities(hardware)
                    .with_execution_planning_model(authority)
                    .resolve();
                    let supported = mode != "predecoded-f32"
                        || (backend == "cuda"
                            && compiled
                            && authority == ExecutionPlanningModel::CompiledPlan);
                    if supported {
                        let resolved = result.unwrap();
                        let mut engine = crate::EngineConfig::default();
                        engine
                            .apply_runtime_config_snapshot(&resolved.runtime_config)
                            .unwrap();
                        assert_eq!(
                            engine
                                .runtime
                                .q8_projection_weight_preparation
                                .as_runtime_value(),
                            mode
                        );
                    } else {
                        assert!(
                            matches!(result, Err(AutoConfigError::InvalidOverride { key: actual, .. }) if actual == key)
                        );
                    }
                }
            }
        }
    }
    assert!(
        FerrumConfigBuilder::new(RuntimeConfigSnapshot::from_entries([
            RuntimeConfigEntry::new(key, "predecoded-f32", RuntimeConfigSource::Env),
        ]))
        .resolve()
        .is_err()
    );
}

#[test]
fn q4_mmvq_weight_decode_keeps_legacy_default_and_rejects_environment() {
    let key = crate::Q4_MMVQ_WEIGHT_DECODE_CONFIG_KEY;
    let mut old = serde_json::to_value(CompiledKernelFeatures::default()).unwrap();
    old.as_object_mut()
        .unwrap()
        .remove("cuda_q4_shared_weight_decode");
    let decoded: CompiledKernelFeatures = serde_json::from_value(old).unwrap();
    assert!(!decoded.cuda_q4_shared_weight_decode);
    let resolved = FerrumConfigBuilder::new(RuntimeConfigSnapshot::default())
        .resolve()
        .unwrap();
    assert_eq!(
        resolved
            .runtime_config
            .entries
            .iter()
            .find(|e| e.key == key)
            .unwrap()
            .effective_value,
        "baseline"
    );
    for value in ["auto", "baseline", "shared-m8", "shared-m4-m8", "invalid"] {
        let result = FerrumConfigBuilder::new(RuntimeConfigSnapshot::from_entries([
            RuntimeConfigEntry::new(key, value, RuntimeConfigSource::Env),
        ]))
        .resolve();
        assert!(
            matches!(result, Err(AutoConfigError::InvalidOverride { key: actual, .. }) if actual == key)
        );
        let mut engine = crate::EngineConfig::default();
        assert!(engine
            .apply_runtime_config_snapshot(&RuntimeConfigSnapshot::from_entries([
                RuntimeConfigEntry::new(key, value, RuntimeConfigSource::Env),
            ]))
            .is_err());
        assert_eq!(
            engine.runtime.q4_mmvq_weight_decode,
            crate::Q4MmvqWeightDecode::Baseline
        );
    }
}
#[test]
fn q5_mmvq_weight_decode_keeps_legacy_default_and_rejects_environment() {
    let key = crate::Q5_MMVQ_WEIGHT_DECODE_CONFIG_KEY;
    let mut old = serde_json::to_value(CompiledKernelFeatures::default()).unwrap();
    old.as_object_mut()
        .unwrap()
        .remove("cuda_q5_shared_weight_decode");
    let decoded: CompiledKernelFeatures = serde_json::from_value(old).unwrap();
    assert!(!decoded.cuda_q5_shared_weight_decode);
    let resolved = FerrumConfigBuilder::new(RuntimeConfigSnapshot::default())
        .resolve()
        .unwrap();
    assert_eq!(
        resolved
            .runtime_config
            .entries
            .iter()
            .find(|e| e.key == key)
            .unwrap()
            .effective_value,
        "baseline"
    );
    for value in ["auto", "baseline", "shared-m8", "shared-m4-m8", "invalid"] {
        let result = FerrumConfigBuilder::new(RuntimeConfigSnapshot::from_entries([
            RuntimeConfigEntry::new(key, value, RuntimeConfigSource::Env),
        ]))
        .resolve();
        assert!(
            matches!(result, Err(AutoConfigError::InvalidOverride { key: actual, .. }) if actual == key)
        );
        let mut engine = crate::EngineConfig::default();
        assert!(engine
            .apply_runtime_config_snapshot(&RuntimeConfigSnapshot::from_entries([
                RuntimeConfigEntry::new(key, value, RuntimeConfigSource::Env),
            ]))
            .is_err());
        assert_eq!(
            engine.runtime.q5_mmvq_weight_decode,
            crate::Q5MmvqWeightDecode::Baseline
        );
    }
}
