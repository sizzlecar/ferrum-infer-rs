use super::*;

#[test]
fn prefill_decode_execution_records_split_default_and_explicit_sources() {
    let key = "FERRUM_PREFILL_DECODE_EXECUTION";
    for (value, runtime_source, source) in [
        (
            None,
            RuntimeConfigSource::Default,
            AutoConfigSource::Default,
        ),
        (
            Some("mixed"),
            RuntimeConfigSource::ConfigFile,
            AutoConfigSource::ConfigFile,
        ),
        (
            Some("mixed"),
            RuntimeConfigSource::Env,
            AutoConfigSource::Env,
        ),
        (
            Some("split"),
            RuntimeConfigSource::Cli,
            AutoConfigSource::Cli,
        ),
    ] {
        let snapshot = value
            .map(|value| snapshot_with_sources(&[(key, value, runtime_source)]))
            .unwrap_or_default();
        let resolved =
            scheduler_resolution("metal", ExecutionPlanningModel::CompiledPlan, 4, snapshot);
        let expected = value.unwrap_or("split");
        let entry = resolved
            .runtime_config
            .entries
            .iter()
            .find(|entry| entry.key == key)
            .unwrap();
        assert_eq!(entry.effective_value, expected);
        assert_eq!(entry.source, runtime_source);
        let decision = resolved
            .decisions
            .iter()
            .find(|decision| decision.selection == "prefill_decode_execution")
            .unwrap();
        assert_eq!(decision.selected, expected);
        assert_eq!(decision.source, source);
        assert_eq!(decision.source_key.as_deref(), value.map(|_| key));
        let mut engine = crate::EngineConfig::default();
        engine
            .apply_runtime_config_snapshot(&resolved.runtime_config)
            .unwrap();
        assert_eq!(
            engine.batching.prefill_decode_execution.as_runtime_value(),
            expected
        );
    }
    let error = FerrumConfigBuilder::new(snapshot(&[(key, "automatic")]))
        .resolve()
        .unwrap_err();
    assert!(matches!(error, AutoConfigError::InvalidOverride { key: actual, .. } if actual == key));
}

#[test]
fn sampling_readback_records_default_sources_and_keeps_sampling_path_independent() {
    let key = "FERRUM_SAMPLING_READBACK_MODE";
    let baseline = scheduler_resolution(
        "cpu",
        ExecutionPlanningModel::CompiledPlan,
        4,
        RuntimeConfigSnapshot::default(),
    );
    let baseline_path = baseline
        .decisions
        .iter()
        .find(|d| d.selection == "sampling_readback_path")
        .unwrap();
    for (value, runtime_source, source) in [
        (
            None,
            RuntimeConfigSource::Default,
            AutoConfigSource::Default,
        ),
        (
            Some("participant"),
            RuntimeConfigSource::ConfigFile,
            AutoConfigSource::ConfigFile,
        ),
        (
            Some("participant"),
            RuntimeConfigSource::Env,
            AutoConfigSource::Env,
        ),
        (
            Some("uniform"),
            RuntimeConfigSource::Cli,
            AutoConfigSource::Cli,
        ),
    ] {
        let snapshot = value
            .map(|v| snapshot_with_sources(&[(key, v, runtime_source)]))
            .unwrap_or_default();
        let resolved =
            scheduler_resolution("cpu", ExecutionPlanningModel::CompiledPlan, 4, snapshot);
        let expected = value.unwrap_or("uniform");
        let entry = resolved
            .runtime_config
            .entries
            .iter()
            .find(|e| e.key == key)
            .unwrap();
        assert_eq!(entry.effective_value, expected);
        assert_eq!(entry.source, runtime_source);
        let decision = resolved
            .decisions
            .iter()
            .find(|d| d.selection == "sampling_readback_mode")
            .unwrap();
        assert_eq!(decision.selected, expected);
        assert_eq!(decision.source, source);
        assert_eq!(decision.source_key.as_deref(), value.map(|_| key));
        let path = resolved
            .decisions
            .iter()
            .find(|d| d.selection == "sampling_readback_path")
            .unwrap();
        assert_eq!(path.selected, baseline_path.selected);
        let mut engine = crate::EngineConfig::default();
        engine
            .apply_runtime_config_snapshot(&resolved.runtime_config)
            .unwrap();
        assert_eq!(
            engine.runtime.sampling_readback_mode.as_runtime_value(),
            expected
        );
    }
    for (value, authority) in [
        ("automatic", ExecutionPlanningModel::CompiledPlan),
        ("participant", ExecutionPlanningModel::ExecutorManaged),
    ] {
        let error = FerrumConfigBuilder::new(snapshot(&[(key, value)]))
            .with_execution_planning_model(authority)
            .resolve()
            .unwrap_err();
        assert!(
            matches!(error, AutoConfigError::InvalidOverride { key: actual, .. } if actual == key)
        );
    }
}

#[test]
fn invocation_preparation_records_full_default_and_explicit_sources() {
    let key = "FERRUM_INVOCATION_PREPARATION_STRATEGY";
    for (value, runtime_source, source) in [
        (
            Some("decode-segment"),
            RuntimeConfigSource::Cli,
            AutoConfigSource::Cli,
        ),
        (
            Some("decode-segment"),
            RuntimeConfigSource::ConfigFile,
            AutoConfigSource::ConfigFile,
        ),
        (
            None,
            RuntimeConfigSource::Default,
            AutoConfigSource::Default,
        ),
        (
            Some("identity-projection"),
            RuntimeConfigSource::ConfigFile,
            AutoConfigSource::ConfigFile,
        ),
        (
            Some("identity-projection"),
            RuntimeConfigSource::Env,
            AutoConfigSource::Env,
        ),
        (
            Some("full"),
            RuntimeConfigSource::Cli,
            AutoConfigSource::Cli,
        ),
    ] {
        let snapshot = value
            .map(|value| snapshot_with_sources(&[(key, value, runtime_source)]))
            .unwrap_or_default();
        let resolved =
            scheduler_resolution("metal", ExecutionPlanningModel::CompiledPlan, 4, snapshot);
        let expected = value.unwrap_or("full");
        let entry = resolved
            .runtime_config
            .entries
            .iter()
            .find(|entry| entry.key == key)
            .unwrap();
        assert_eq!(entry.effective_value, expected);
        assert_eq!(entry.source, runtime_source);
        let decision = resolved
            .decisions
            .iter()
            .find(|decision| decision.selection == "invocation_preparation_strategy")
            .unwrap();
        assert_eq!(decision.selected, expected);
        assert_eq!(decision.source, source);
        assert_eq!(decision.source_key.as_deref(), value.map(|_| key));
        let mut engine = crate::EngineConfig::default();
        engine
            .apply_runtime_config_snapshot(&resolved.runtime_config)
            .unwrap();
        assert_eq!(
            engine
                .runtime
                .invocation_preparation_strategy
                .as_runtime_value(),
            expected
        );
    }
    let error = FerrumConfigBuilder::new(snapshot(&[(key, "automatic")]))
        .resolve()
        .unwrap_err();
    assert!(matches!(error, AutoConfigError::InvalidOverride { key: actual, .. } if actual == key));
}

#[test]
fn segment_owner_mode_reports_default_and_explicit_sources() {
    let key = crate::SEGMENT_BINDING_OWNER_VIEW_MODE_CONFIG_KEY;
    for (mode, runtime_source, source) in [
        (
            None,
            RuntimeConfigSource::Default,
            AutoConfigSource::Default,
        ),
        (
            Some("indexed"),
            RuntimeConfigSource::ConfigFile,
            AutoConfigSource::ConfigFile,
        ),
        (
            Some("legacy"),
            RuntimeConfigSource::Cli,
            AutoConfigSource::Cli,
        ),
        (
            Some("indexed"),
            RuntimeConfigSource::Cli,
            AutoConfigSource::Cli,
        ),
    ] {
        for upload in ["sparse", "compact-scatter"] {
            let mut entries = vec![
                RuntimeConfigEntry::new(
                    "FERRUM_INVOCATION_PREPARATION_STRATEGY",
                    "decode-segment",
                    RuntimeConfigSource::Cli,
                ),
                RuntimeConfigEntry::new(
                    "FERRUM_PROGRAM_BINDING_UPLOAD_STRATEGY",
                    upload,
                    RuntimeConfigSource::Cli,
                ),
            ];
            if let Some(mode) = mode {
                entries.push(RuntimeConfigEntry::new(key, mode, runtime_source));
            }
            let resolved = scheduler_resolution(
                "cuda",
                ExecutionPlanningModel::CompiledPlan,
                4,
                RuntimeConfigSnapshot::from_entries(entries),
            );
            let expected = mode.unwrap_or("legacy");
            let entry = resolved
                .runtime_config
                .entries
                .iter()
                .find(|entry| entry.key == key)
                .unwrap();
            assert_eq!(entry.effective_value, expected);
            assert_eq!(entry.source, runtime_source);
            assert_eq!(entry.affects, vec![RuntimeConfigEffect::Performance]);
            let decision = resolved
                .decisions
                .iter()
                .find(|decision| decision.selection == "segment_binding_owner_view_mode")
                .unwrap();
            assert_eq!(decision.selected, expected);
            assert_eq!(decision.source, source);
            assert_eq!(decision.source_key.as_deref(), mode.map(|_| key));
            let mut engine = crate::EngineConfig::default();
            engine
                .apply_runtime_config_snapshot(&resolved.runtime_config)
                .unwrap();
            assert_eq!(
                engine
                    .runtime
                    .segment_binding_owner_view_mode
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
        }
    }
}

#[test]
fn compiled_segments_require_cuda_plan_and_checked_compact_transport() {
    let key = "FERRUM_INVOCATION_PREPARATION_STRATEGY";
    for strategy in [
        crate::InvocationPreparationStrategy::DecodeSegmentProgram,
        crate::InvocationPreparationStrategy::ResidentDecodeProgram,
    ] {
        for (backend, authority, owner, upload, supported) in [
            (
                "cuda",
                ExecutionPlanningModel::CompiledPlan,
                "indexed",
                "compact-scatter",
                true,
            ),
            (
                "metal",
                ExecutionPlanningModel::CompiledPlan,
                "indexed",
                "compact-scatter",
                false,
            ),
            (
                "cuda",
                ExecutionPlanningModel::ExecutorManaged,
                "indexed",
                "compact-scatter",
                false,
            ),
            (
                "cuda",
                ExecutionPlanningModel::CompiledPlan,
                "legacy",
                "compact-scatter",
                false,
            ),
            (
                "cuda",
                ExecutionPlanningModel::CompiledPlan,
                "indexed",
                "sparse",
                false,
            ),
        ] {
            let entries = snapshot_with_sources(&[
                (key, strategy.as_runtime_value(), RuntimeConfigSource::Cli),
                (
                    crate::SEGMENT_BINDING_OWNER_VIEW_MODE_CONFIG_KEY,
                    owner,
                    RuntimeConfigSource::Cli,
                ),
                (
                    "FERRUM_PROGRAM_BINDING_UPLOAD_STRATEGY",
                    upload,
                    RuntimeConfigSource::Cli,
                ),
            ]);
            let mut hardware = HardwareCapabilities::unknown();
            hardware.backend = backend.to_owned();
            hardware.compiled_features.cuda = backend == "cuda";
            let result = FerrumConfigBuilder::new(entries)
                .with_hardware_capabilities(hardware)
                .with_execution_planning_model(authority)
                .resolve();
            if supported {
                let resolved = result.unwrap();
                let mut engine = crate::EngineConfig::default();
                engine
                    .apply_runtime_config_snapshot(&resolved.runtime_config)
                    .unwrap();
                assert_eq!(engine.runtime.invocation_preparation_strategy, strategy);
            } else {
                assert!(
                    matches!(result, Err(AutoConfigError::InvalidOverride { key: actual, .. }) if actual == key)
                );
            }
        }
    }
}

#[test]
fn segment_owner_mode_rejects_environment_and_unsupported_execution() {
    let key = crate::SEGMENT_BINDING_OWNER_VIEW_MODE_CONFIG_KEY;
    for (backend, authority, preparation, source) in [
        (
            "cuda",
            ExecutionPlanningModel::CompiledPlan,
            "decode-segment",
            RuntimeConfigSource::Env,
        ),
        (
            "cpu",
            ExecutionPlanningModel::CompiledPlan,
            "decode-segment",
            RuntimeConfigSource::Cli,
        ),
        (
            "metal",
            ExecutionPlanningModel::CompiledPlan,
            "decode-segment",
            RuntimeConfigSource::Cli,
        ),
        (
            "cuda",
            ExecutionPlanningModel::ExecutorManaged,
            "decode-segment",
            RuntimeConfigSource::Cli,
        ),
        (
            "cuda",
            ExecutionPlanningModel::CompiledPlan,
            "full",
            RuntimeConfigSource::Cli,
        ),
        (
            "cuda",
            ExecutionPlanningModel::CompiledPlan,
            "identity-projection",
            RuntimeConfigSource::Cli,
        ),
    ] {
        let snapshot = snapshot_with_sources(&[
            (key, "indexed", source),
            (
                "FERRUM_INVOCATION_PREPARATION_STRATEGY",
                preparation,
                RuntimeConfigSource::Cli,
            ),
        ]);
        let mut hardware = HardwareCapabilities::unknown();
        hardware.backend = backend.to_owned();
        let error = FerrumConfigBuilder::new(snapshot)
            .with_hardware_capabilities(hardware)
            .with_execution_planning_model(authority)
            .resolve()
            .unwrap_err();
        assert!(
            matches!(error, AutoConfigError::InvalidOverride { key: actual, .. } if actual == key)
        );
    }
    for backend in ["cpu", "metal", "cuda"] {
        scheduler_resolution(
            backend,
            ExecutionPlanningModel::ExecutorManaged,
            4,
            RuntimeConfigSnapshot::default(),
        );
    }
}

#[test]
fn completion_readback_policy_resolves_explicit_config_and_preserves_default() {
    let key = crate::COMPLETION_READBACK_POLICY_CONFIG_KEY;
    for backend in ["cpu", "metal", "cuda"] {
        for (value, source) in [
            (None, RuntimeConfigSource::Default),
            (Some("batched-u32"), RuntimeConfigSource::ConfigFile),
            (Some("synchronous"), RuntimeConfigSource::Cli),
        ] {
            let snapshot = value
                .map(|value| snapshot_with_sources(&[(key, value, source)]))
                .unwrap_or_default();
            let resolved =
                scheduler_resolution(backend, ExecutionPlanningModel::CompiledPlan, 4, snapshot);
            let expected = value.unwrap_or("synchronous");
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
                .find(|decision| decision.selection == "completion_readback_policy")
                .unwrap();
            assert_eq!(decision.selected, expected);
            let mut engine = crate::EngineConfig::default();
            engine
                .apply_runtime_config_snapshot(&resolved.runtime_config)
                .unwrap();
            assert_eq!(
                engine.runtime.completion_readback_policy.as_runtime_value(),
                expected
            );
        }
    }
    for (value, source) in [
        ("batched-u32", RuntimeConfigSource::Env),
        ("automatic", RuntimeConfigSource::Cli),
    ] {
        let error = FerrumConfigBuilder::new(snapshot_with_sources(&[(key, value, source)]))
            .resolve()
            .unwrap_err();
        assert!(
            matches!(error, AutoConfigError::InvalidOverride { key: actual, .. } if actual == key)
        );
    }
}

#[test]
fn program_binding_upload_records_sparse_default_and_explicit_sources() {
    let key = "FERRUM_PROGRAM_BINDING_UPLOAD_STRATEGY";
    for (value, runtime_source, source) in [
        (
            None,
            RuntimeConfigSource::Default,
            AutoConfigSource::Default,
        ),
        (
            Some("uniform-live-prefix"),
            RuntimeConfigSource::ConfigFile,
            AutoConfigSource::ConfigFile,
        ),
        (
            Some("uniform-live-prefix"),
            RuntimeConfigSource::Env,
            AutoConfigSource::Env,
        ),
        (
            Some("compact-scatter"),
            RuntimeConfigSource::Cli,
            AutoConfigSource::Cli,
        ),
        (
            Some("sparse"),
            RuntimeConfigSource::Cli,
            AutoConfigSource::Cli,
        ),
    ] {
        let snapshot = value
            .map(|value| snapshot_with_sources(&[(key, value, runtime_source)]))
            .unwrap_or_default();
        let resolved =
            scheduler_resolution("cuda", ExecutionPlanningModel::CompiledPlan, 4, snapshot);
        let expected = value.unwrap_or("sparse");
        let entry = resolved
            .runtime_config
            .entries
            .iter()
            .find(|entry| entry.key == key)
            .unwrap();
        assert_eq!(entry.effective_value, expected);
        assert_eq!(entry.source, runtime_source);
        let decision = resolved
            .decisions
            .iter()
            .find(|decision| decision.selection == "program_binding_upload_strategy")
            .unwrap();
        assert_eq!(decision.selected, expected);
        assert!(decision.candidates.contains(&decision.selected));
        assert_eq!(decision.source, source);
        assert_eq!(decision.source_key.as_deref(), value.map(|_| key));
        let mut engine = crate::EngineConfig::default();
        engine
            .apply_runtime_config_snapshot(&resolved.runtime_config)
            .unwrap();
        assert_eq!(
            engine
                .runtime
                .program_binding_upload_strategy
                .as_runtime_value(),
            expected
        );
    }
    let error = FerrumConfigBuilder::new(snapshot(&[(key, "automatic")]))
        .resolve()
        .unwrap_err();
    assert!(matches!(error, AutoConfigError::InvalidOverride { key: actual, .. } if actual == key));
    for (backend, authority) in [
        ("cpu", ExecutionPlanningModel::CompiledPlan),
        ("metal", ExecutionPlanningModel::CompiledPlan),
        ("cuda", ExecutionPlanningModel::ExecutorManaged),
    ] {
        let mut hardware = HardwareCapabilities::unknown();
        hardware.backend = backend.to_owned();
        for strategy in ["uniform-live-prefix", "compact-scatter"] {
            let error = FerrumConfigBuilder::new(snapshot(&[(key, strategy)]))
                .with_hardware_capabilities(hardware.clone())
                .with_execution_planning_model(authority)
                .resolve()
                .unwrap_err();
            assert!(
                matches!(error, AutoConfigError::InvalidOverride { key: actual, .. } if actual == key)
            );
        }
        scheduler_resolution(backend, authority, 4, snapshot(&[(key, "sparse")]));
    }
}
