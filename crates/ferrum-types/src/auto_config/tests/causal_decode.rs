use super::*;

#[test]
fn causal_decode_attention_grouping_resolves_defaults_and_explicit_sources() {
    let key = crate::CAUSAL_DECODE_ATTENTION_GROUPING_CONFIG_KEY;
    for (grouping, source) in [
        (None, RuntimeConfigSource::Default),
        (Some("contiguous"), RuntimeConfigSource::Cli),
        (Some("indexed"), RuntimeConfigSource::ConfigFile),
        (Some("indexed"), RuntimeConfigSource::Cli),
        (Some("fixed-capacity"), RuntimeConfigSource::ConfigFile),
        (Some("fixed-capacity"), RuntimeConfigSource::Cli),
        (
            Some("fixed-execution-capacity"),
            RuntimeConfigSource::ConfigFile,
        ),
        (Some("fixed-execution-capacity"), RuntimeConfigSource::Cli),
    ] {
        for (preparation, upload, owner) in [
            ("full", "sparse", "legacy"),
            ("decode-segment", "compact-scatter", "indexed"),
        ] {
            let mut entries = vec![
                RuntimeConfigEntry::new(
                    crate::CAUSAL_DECODE_PREPARATION_MODE_CONFIG_KEY,
                    "packed",
                    RuntimeConfigSource::ConfigFile,
                ),
                RuntimeConfigEntry::new(
                    "FERRUM_INVOCATION_PREPARATION_STRATEGY",
                    preparation,
                    RuntimeConfigSource::Cli,
                ),
                RuntimeConfigEntry::new(
                    "FERRUM_PROGRAM_BINDING_UPLOAD_STRATEGY",
                    upload,
                    RuntimeConfigSource::Cli,
                ),
                RuntimeConfigEntry::new(
                    crate::SEGMENT_BINDING_OWNER_VIEW_MODE_CONFIG_KEY,
                    owner,
                    RuntimeConfigSource::Cli,
                ),
            ];
            if let Some(grouping) = grouping {
                entries.push(RuntimeConfigEntry::new(key, grouping, source));
            }
            let mut hardware = HardwareCapabilities::unknown();
            hardware.backend = "cuda".to_owned();
            hardware.compiled_features.cuda = true;
            hardware.compiled_features.vllm_paged_attn = true;
            hardware.compiled_features.cuda_indexed_causal_attention = true;
            let resolved = FerrumConfigBuilder::new(RuntimeConfigSnapshot::from_entries(entries))
                .with_hardware_capabilities(hardware)
                .with_execution_planning_model(ExecutionPlanningModel::CompiledPlan)
                .resolve()
                .unwrap();
            let expected = grouping.unwrap_or("fixed-execution-capacity");
            let entry = resolved
                .runtime_config
                .entries
                .iter()
                .find(|e| e.key == key)
                .unwrap();
            assert_eq!(entry.effective_value, expected);
            assert_eq!(entry.source, source);
            let decision = resolved
                .decisions
                .iter()
                .find(|d| d.selection == "causal_decode_attention_grouping")
                .unwrap();
            assert_eq!(decision.selected, expected);
            assert_eq!(decision.source, auto_config_source_from_runtime(source));
            assert_eq!(decision.source_key.as_deref(), grouping.map(|_| key));
            let mut engine = crate::EngineConfig::default();
            engine
                .apply_runtime_config_snapshot(&resolved.runtime_config)
                .unwrap();
            assert_eq!(
                engine
                    .runtime
                    .causal_decode_attention_grouping
                    .as_runtime_value(),
                expected
            );
            assert_eq!(
                engine.runtime.causal_decode_preparation_mode,
                crate::CausalDecodePreparationMode::Packed
            );
            assert_eq!(
                engine
                    .runtime
                    .invocation_preparation_strategy
                    .as_runtime_value(),
                preparation
            );
            assert_eq!(
                engine
                    .runtime
                    .program_binding_upload_strategy
                    .as_runtime_value(),
                upload
            );
            assert_eq!(
                engine
                    .runtime
                    .segment_binding_owner_view_mode
                    .as_runtime_value(),
                owner
            );
        }
    }
    // The default does not impose CUDA or Packed prerequisites on existing configurations.
    let resolved = FerrumConfigBuilder::new(RuntimeConfigSnapshot::default())
        .resolve()
        .unwrap();
    let mut engine = crate::EngineConfig::default();
    engine
        .apply_runtime_config_snapshot(&resolved.runtime_config)
        .unwrap();
    assert_eq!(
        engine.runtime.causal_decode_attention_grouping,
        crate::CausalDecodeAttentionGrouping::Contiguous
    );
    assert_eq!(
        engine.runtime.causal_decode_preparation_mode,
        crate::CausalDecodePreparationMode::PerParticipant
    );
}

#[test]
fn causal_decode_attention_grouping_rejects_env_and_unsupported_execution() {
    let key = crate::CAUSAL_DECODE_ATTENTION_GROUPING_CONFIG_KEY;
    for grouping in ["indexed", "fixed-capacity", "fixed-execution-capacity"] {
        for (backend, authority, compiled, policy, kv, preparation, source) in [
            (
                "cuda",
                ExecutionPlanningModel::CompiledPlan,
                true,
                "auto",
                "fp16",
                Some("packed"),
                RuntimeConfigSource::Env,
            ),
            (
                "cpu",
                ExecutionPlanningModel::CompiledPlan,
                true,
                "auto",
                "fp16",
                Some("packed"),
                RuntimeConfigSource::Cli,
            ),
            (
                "metal",
                ExecutionPlanningModel::CompiledPlan,
                true,
                "auto",
                "fp16",
                Some("packed"),
                RuntimeConfigSource::Cli,
            ),
            (
                "cuda",
                ExecutionPlanningModel::ExecutorManaged,
                true,
                "auto",
                "fp16",
                Some("packed"),
                RuntimeConfigSource::Cli,
            ),
            (
                "cuda",
                ExecutionPlanningModel::CompiledPlan,
                false,
                "auto",
                "fp16",
                Some("packed"),
                RuntimeConfigSource::Cli,
            ),
            (
                "cuda",
                ExecutionPlanningModel::CompiledPlan,
                true,
                "portable",
                "fp16",
                Some("packed"),
                RuntimeConfigSource::Cli,
            ),
            (
                "cuda",
                ExecutionPlanningModel::CompiledPlan,
                true,
                "auto",
                "int8",
                Some("packed"),
                RuntimeConfigSource::Cli,
            ),
            (
                "cuda",
                ExecutionPlanningModel::CompiledPlan,
                true,
                "auto",
                "fp16",
                Some("per-participant"),
                RuntimeConfigSource::Cli,
            ),
        ] {
            let mut entries = vec![
                RuntimeConfigEntry::new(key, grouping, source),
                RuntimeConfigEntry::new(
                    "FERRUM_ATTENTION_POLICY",
                    policy,
                    RuntimeConfigSource::Cli,
                ),
                RuntimeConfigEntry::new("FERRUM_KV_DTYPE", kv, RuntimeConfigSource::Cli),
            ];
            if let Some(preparation) = preparation {
                entries.push(RuntimeConfigEntry::new(
                    crate::CAUSAL_DECODE_PREPARATION_MODE_CONFIG_KEY,
                    preparation,
                    RuntimeConfigSource::Cli,
                ));
            }
            let mut hardware = HardwareCapabilities::unknown();
            hardware.backend = backend.to_owned();
            hardware.compiled_features.cuda = backend == "cuda";
            hardware.compiled_features.vllm_paged_attn = compiled;
            hardware.compiled_features.cuda_indexed_causal_attention = true;
            hardware.supported_kv_dtypes = vec!["fp16".to_owned(), "int8".to_owned()];
            let error = FerrumConfigBuilder::new(RuntimeConfigSnapshot::from_entries(entries))
                .with_hardware_capabilities(hardware)
                .with_execution_planning_model(authority)
                .resolve()
                .unwrap_err();
            assert!(
                matches!(&error, AutoConfigError::InvalidOverride { key: actual, .. } if actual == key),
                "{error:?}"
            );
        }
    }
}

#[test]
fn causal_decode_kv_reuse_requires_compiled_fixed_native_execution() {
    let key = crate::CAUSAL_DECODE_KV_REUSE_CONFIG_KEY;
    for (mode, compiled, grouping, supported) in [
        ("none", false, "contiguous", true),
        (
            "paired-query-heads",
            false,
            "fixed-execution-capacity",
            false,
        ),
        ("paired-query-heads", true, "indexed", false),
        ("paired-query-heads", true, "fixed-execution-capacity", true),
        (
            "paired-query-heads-unified-v2",
            false,
            "fixed-execution-capacity",
            false,
        ),
        ("paired-query-heads-unified-v2", true, "indexed", false),
        (
            "paired-query-heads-unified-v2",
            true,
            "fixed-execution-capacity",
            true,
        ),
    ] {
        let entries = snapshot_with_sources(&[
            (key, mode, RuntimeConfigSource::Cli),
            (
                crate::CAUSAL_DECODE_ATTENTION_GROUPING_CONFIG_KEY,
                grouping,
                RuntimeConfigSource::Cli,
            ),
            (
                crate::CAUSAL_DECODE_PREPARATION_MODE_CONFIG_KEY,
                "packed",
                RuntimeConfigSource::Cli,
            ),
        ]);
        let mut hardware = HardwareCapabilities::unknown();
        hardware.backend = "cuda".to_owned();
        hardware.compiled_features.cuda = true;
        hardware.compiled_features.vllm_paged_attn = true;
        hardware.compiled_features.cuda_indexed_causal_attention = true;
        hardware.compiled_features.cuda_causal_gqa2 = compiled;
        let result = FerrumConfigBuilder::new(entries)
            .with_hardware_capabilities(hardware)
            .with_execution_planning_model(ExecutionPlanningModel::CompiledPlan)
            .resolve();
        assert_eq!(result.is_ok(), supported, "{mode}/{grouping}: {result:?}");
        if let Ok(resolved) = result {
            let mut engine = crate::EngineConfig::default();
            engine
                .apply_runtime_config_snapshot(&resolved.runtime_config)
                .unwrap();
            assert_eq!(
                engine.runtime.causal_decode_kv_reuse.as_runtime_value(),
                mode
            );
        }
    }
    let mut old = serde_json::to_value(CompiledKernelFeatures::default()).unwrap();
    old.as_object_mut().unwrap().remove("cuda_causal_gqa2");
    assert!(
        !serde_json::from_value::<CompiledKernelFeatures>(old)
            .unwrap()
            .cuda_causal_gqa2
    );
}

#[test]
fn causal_decode_attention_grouping_requires_its_additive_compiled_capability() {
    let key = crate::CAUSAL_DECODE_ATTENTION_GROUPING_CONFIG_KEY;
    let old_features = CompiledKernelFeatures::m3_fast_path_without_fa2();
    assert!(old_features.vllm_paged_attn);
    assert!(!old_features.cuda_indexed_causal_attention);
    let mut old_serialized = serde_json::to_value(&old_features).unwrap();
    old_serialized
        .as_object_mut()
        .unwrap()
        .remove("cuda_indexed_causal_attention");
    let decoded: CompiledKernelFeatures = serde_json::from_value(old_serialized).unwrap();
    assert!(!decoded.cuda_indexed_causal_attention);

    for compiled in [false, true] {
        for grouping in [
            "contiguous",
            "indexed",
            "fixed-capacity",
            "fixed-execution-capacity",
        ] {
            let entries = snapshot_with_sources(&[
                (key, grouping, RuntimeConfigSource::Cli),
                (
                    crate::CAUSAL_DECODE_PREPARATION_MODE_CONFIG_KEY,
                    "packed",
                    RuntimeConfigSource::Cli,
                ),
            ]);
            let mut hardware = HardwareCapabilities::unknown();
            hardware.backend = "cuda".to_owned();
            hardware.compiled_features.cuda = true;
            hardware.compiled_features.vllm_paged_attn = true;
            hardware.compiled_features.cuda_indexed_causal_attention = compiled;
            let result = FerrumConfigBuilder::new(entries)
                .with_hardware_capabilities(hardware)
                .with_execution_planning_model(ExecutionPlanningModel::CompiledPlan)
                .resolve();
            if grouping != "contiguous" && !compiled {
                assert!(
                    matches!(result, Err(AutoConfigError::InvalidOverride { key: actual, .. }) if actual == key)
                );
            } else {
                let resolved = result.unwrap();
                assert_eq!(
                    resolved
                        .decisions
                        .iter()
                        .find(|d| d.selection == "causal_decode_attention_grouping")
                        .unwrap()
                        .selected,
                    grouping
                );
            }
        }
    }
}

#[test]
fn causal_decode_preparation_reports_sources_and_preserves_independent_policies() {
    let key = crate::CAUSAL_DECODE_PREPARATION_MODE_CONFIG_KEY;
    for (mode, source) in [
        (None, RuntimeConfigSource::Default),
        (Some("packed"), RuntimeConfigSource::ConfigFile),
        (Some("per-participant"), RuntimeConfigSource::Cli),
        (Some("packed"), RuntimeConfigSource::Cli),
    ] {
        for preparation in ["full", "decode-segment"] {
            for upload in ["sparse", "compact-scatter"] {
                let mut entries = vec![
                    RuntimeConfigEntry::new(
                        "FERRUM_INVOCATION_PREPARATION_STRATEGY",
                        preparation,
                        RuntimeConfigSource::Cli,
                    ),
                    RuntimeConfigEntry::new(
                        "FERRUM_PROGRAM_BINDING_UPLOAD_STRATEGY",
                        upload,
                        RuntimeConfigSource::Cli,
                    ),
                ];
                if let Some(mode) = mode {
                    entries.push(RuntimeConfigEntry::new(key, mode, source));
                }
                let mut hardware = HardwareCapabilities::unknown();
                hardware.backend = "cuda".to_owned();
                hardware.compiled_features.cuda = true;
                hardware.compiled_features.vllm_paged_attn = true;
                let resolved =
                    FerrumConfigBuilder::new(RuntimeConfigSnapshot::from_entries(entries))
                        .with_hardware_capabilities(hardware)
                        .with_execution_planning_model(ExecutionPlanningModel::CompiledPlan)
                        .resolve()
                        .unwrap();
                let expected = mode.unwrap_or("packed");
                let entry = resolved
                    .runtime_config
                    .entries
                    .iter()
                    .find(|entry| entry.key == key)
                    .unwrap();
                assert_eq!(entry.effective_value, expected);
                assert_eq!(entry.source, source);
                let decision = resolved
                    .decisions
                    .iter()
                    .find(|decision| decision.selection == "causal_decode_preparation_mode")
                    .unwrap();
                assert_eq!(decision.selected, expected);
                assert_eq!(decision.source, auto_config_source_from_runtime(source));
                assert_eq!(decision.source_key.as_deref(), mode.map(|_| key));
                let mut engine = crate::EngineConfig::default();
                engine
                    .apply_runtime_config_snapshot(&resolved.runtime_config)
                    .unwrap();
                assert_eq!(
                    engine
                        .runtime
                        .causal_decode_preparation_mode
                        .as_runtime_value(),
                    expected
                );
                assert_eq!(
                    engine
                        .runtime
                        .program_binding_upload_strategy
                        .as_runtime_value(),
                    upload
                );
                assert_eq!(
                    engine
                        .runtime
                        .invocation_preparation_strategy
                        .as_runtime_value(),
                    preparation
                );
                assert_eq!(
                    resolved.compiled_attention_policy,
                    Some(AttentionExecutionPolicy::NativeAdaptive)
                );
            }
        }
    }
}

#[test]
fn causal_decode_preparation_rejects_env_and_unavailable_native_execution() {
    let key = crate::CAUSAL_DECODE_PREPARATION_MODE_CONFIG_KEY;
    for (backend, authority, compiled, policy, kv, source) in [
        (
            "cuda",
            ExecutionPlanningModel::CompiledPlan,
            true,
            "auto",
            "fp16",
            RuntimeConfigSource::Env,
        ),
        (
            "cpu",
            ExecutionPlanningModel::CompiledPlan,
            true,
            "auto",
            "fp16",
            RuntimeConfigSource::Cli,
        ),
        (
            "metal",
            ExecutionPlanningModel::CompiledPlan,
            true,
            "auto",
            "fp16",
            RuntimeConfigSource::Cli,
        ),
        (
            "cuda",
            ExecutionPlanningModel::ExecutorManaged,
            true,
            "auto",
            "fp16",
            RuntimeConfigSource::Cli,
        ),
        (
            "cuda",
            ExecutionPlanningModel::CompiledPlan,
            false,
            "auto",
            "fp16",
            RuntimeConfigSource::Cli,
        ),
        (
            "cuda",
            ExecutionPlanningModel::CompiledPlan,
            true,
            "portable",
            "fp16",
            RuntimeConfigSource::Cli,
        ),
        (
            "cuda",
            ExecutionPlanningModel::CompiledPlan,
            true,
            "auto",
            "int8",
            RuntimeConfigSource::Cli,
        ),
    ] {
        let entries = snapshot_with_sources(&[
            (key, "packed", source),
            ("FERRUM_ATTENTION_POLICY", policy, RuntimeConfigSource::Cli),
            ("FERRUM_KV_DTYPE", kv, RuntimeConfigSource::Cli),
        ]);
        let mut hardware = HardwareCapabilities::unknown();
        hardware.backend = backend.to_owned();
        hardware.compiled_features.cuda = backend == "cuda";
        hardware.compiled_features.vllm_paged_attn = compiled;
        // INT8 is a valid storage choice for this fixture; the packed
        // preparation mode must reject its resolved portable attention.
        hardware.supported_kv_dtypes = vec!["fp16".to_owned(), "int8".to_owned()];
        let error = FerrumConfigBuilder::new(entries)
            .with_hardware_capabilities(hardware)
            .with_execution_planning_model(authority)
            .resolve()
            .unwrap_err();
        assert!(
            matches!(&error, AutoConfigError::InvalidOverride { key: actual, .. } if actual == key),
            "backend={backend}, authority={authority:?}, compiled={compiled}, policy={policy}, kv={kv}, source={source:?}: {error:?}"
        );
    }
}
