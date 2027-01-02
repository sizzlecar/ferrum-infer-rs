use super::*;

#[test]
fn runtime_pool_preparation_requires_compiled_plan_and_keeps_provenance() {
    let key = crate::RUNTIME_POOL_PREPARATION_CONFIG_KEY;
    for authority in [
        ExecutionPlanningModel::CompiledPlan,
        ExecutionPlanningModel::ExecutorManaged,
    ] {
        for mode in [
            crate::RuntimePoolPreparation::Auto,
            crate::RuntimePoolPreparation::OnDemand,
            crate::RuntimePoolPreparation::WithinBudget,
        ] {
            let builder = FerrumConfigBuilder::new(snapshot_with_sources(&[(
                key,
                mode.as_runtime_value(),
                RuntimeConfigSource::Cli,
            )]))
            .with_execution_planning_model(authority);
            let result = builder.resolve();
            let supported = mode != crate::RuntimePoolPreparation::WithinBudget
                || authority == ExecutionPlanningModel::CompiledPlan;
            assert_eq!(result.is_ok(), supported, "{result:?}");
            if let Ok(resolved) = result {
                let entry = resolved
                    .runtime_config
                    .entries
                    .iter()
                    .find(|entry| entry.key == key)
                    .unwrap();
                assert_eq!(entry.effective_value, mode.as_runtime_value());
                assert_eq!(entry.source, RuntimeConfigSource::Cli);
                let mut engine = crate::EngineConfig::default();
                engine
                    .apply_runtime_config_snapshot(&resolved.runtime_config)
                    .unwrap();
                assert_eq!(engine.runtime.pool_preparation, mode);
            }
        }
    }
}

#[test]
fn sequence_backing_growth_requires_explicit_cuda_resident_execution() {
    let key = crate::SEQUENCE_BACKING_GROWTH_CONFIG_KEY;
    use ExecutionPlanningModel::{CompiledPlan, ExecutorManaged};
    for (backend, authority, preparation, mode, supported) in [
        ("cpu", CompiledPlan, "full", "exact", true),
        (
            "cuda",
            CompiledPlan,
            "resident-decode-program",
            "paged-group4",
            true,
        ),
        ("cuda", CompiledPlan, "full", "paged-group4", false),
        (
            "cuda",
            CompiledPlan,
            "resident-decode-program",
            "paged-group4-grow-only",
            true,
        ),
        (
            "cuda",
            CompiledPlan,
            "full",
            "paged-group4-grow-only",
            false,
        ),
        (
            "cpu",
            CompiledPlan,
            "resident-decode-program",
            "paged-group4-grow-only",
            false,
        ),
        (
            "metal",
            CompiledPlan,
            "resident-decode-program",
            "paged-group4-grow-only",
            false,
        ),
        (
            "cuda",
            ExecutorManaged,
            "resident-decode-program",
            "paged-group4-grow-only",
            false,
        ),
    ] {
        let mut values = vec![
            (key, mode, RuntimeConfigSource::Cli),
            (
                "FERRUM_INVOCATION_PREPARATION_STRATEGY",
                preparation,
                RuntimeConfigSource::Cli,
            ),
        ];
        if backend == "cuda" {
            values.extend([
                (
                    crate::SEGMENT_BINDING_OWNER_VIEW_MODE_CONFIG_KEY,
                    "indexed",
                    RuntimeConfigSource::Cli,
                ),
                (
                    "FERRUM_PROGRAM_BINDING_UPLOAD_STRATEGY",
                    "compact-scatter",
                    RuntimeConfigSource::Cli,
                ),
            ]);
        }
        let entries = snapshot_with_sources(&values);
        let mut hardware = HardwareCapabilities::unknown();
        hardware.backend = backend.to_owned();
        hardware.compiled_features.cuda = backend == "cuda";
        let builder = FerrumConfigBuilder::new(entries)
            .with_hardware_capabilities(hardware)
            .with_execution_planning_model(authority);
        assert_eq!(
            builder.sequence_backing_growth_decision().is_ok(),
            supported
        );
        let result = builder.resolve();
        assert_eq!(result.is_ok(), supported, "{result:?}");
        if let Ok(resolved) = result {
            let entry = resolved
                .runtime_config
                .entries
                .iter()
                .find(|e| e.key == key)
                .unwrap();
            assert_eq!(entry.effective_value, mode);
            assert_eq!(entry.source, RuntimeConfigSource::Cli);
            let decision = resolved
                .decisions
                .iter()
                .find(|d| d.selection == "sequence_backing_growth")
                .unwrap();
            assert!(decision.affects.contains(&RuntimeConfigEffect::Memory));
            assert!(decision
                .candidates
                .iter()
                .any(|candidate| candidate == mode));
        }
    }
}
