use super::*;

#[test]
fn scheduler_active_chunk_combines_with_accelerator_prefill_first_default() {
    let resolved = m3(
        &[("FERRUM_ACTIVE_DECODE_PREFILL_CHUNK", "64")],
        CompiledKernelFeatures::m3_fast_path_without_fa2(),
    )
    .resolve()
    .unwrap();
    let scheduler = resolved
        .decisions
        .iter()
        .find(|decision| decision.selection == "scheduler_admission_policy")
        .unwrap();
    assert_eq!(
        scheduler.selected,
        "prefill_first_until_active:32+active_decode_prefill_chunk:64+prefill_token_budget:elastic"
    );
    assert_eq!(
        scheduler.source_key.as_deref(),
        Some("FERRUM_ACTIVE_DECODE_PREFILL_CHUNK")
    );
    let prefill_entry = resolved
        .runtime_config
        .entries
        .iter()
        .find(|entry| entry.key == "FERRUM_SCHED_PREFILL_FIRST_UNTIL_ACTIVE")
        .expect("accelerator default prefill-first should still be materialized");
    assert_eq!(prefill_entry.effective_value, "32");
    assert_eq!(prefill_entry.source, RuntimeConfigSource::Default);
    assert!(resolved
        .runtime_config
        .entries
        .iter()
        .all(|entry| entry.key != "FERRUM_SCHED_PREFILL_STEP_CHUNK"));
}

#[test]
fn scheduler_prefill_step_chunk_override_is_reflected_in_decision_trace() {
    let resolved = m3(
        &[("FERRUM_SCHED_PREFILL_STEP_CHUNK", "128")],
        CompiledKernelFeatures::m3_fast_path_without_fa2(),
    )
    .resolve()
    .unwrap();
    let scheduler = resolved
        .decisions
        .iter()
        .find(|decision| decision.selection == "scheduler_admission_policy")
        .unwrap();
    assert_eq!(
        scheduler.selected,
        "prefill_first_until_active:32+prefill_step_chunk:128"
    );
    assert_eq!(scheduler.source, AutoConfigSource::Env);
    assert_eq!(
        scheduler.source_key.as_deref(),
        Some("FERRUM_SCHED_PREFILL_STEP_CHUNK")
    );
    let step_entry = resolved
        .runtime_config
        .entries
        .iter()
        .find(|entry| entry.key == "FERRUM_SCHED_PREFILL_STEP_CHUNK")
        .expect("explicit prefill-step chunk should be preserved");
    assert_eq!(step_entry.effective_value, "128");
    assert_eq!(step_entry.source, RuntimeConfigSource::Env);
}

#[test]
fn active_decode_prefill_token_budget_preserves_override_sources_and_disable() {
    let key = "FERRUM_ACTIVE_DECODE_PREFILL_TOKEN_BUDGET";
    for backend in ["metal", "cuda"] {
        for (value, runtime_source, source) in [
            (
                "96",
                RuntimeConfigSource::ConfigFile,
                AutoConfigSource::ConfigFile,
            ),
            ("192", RuntimeConfigSource::Env, AutoConfigSource::Env),
            ("0", RuntimeConfigSource::Cli, AutoConfigSource::Cli),
        ] {
            let resolved = scheduler_resolution(
                backend,
                ExecutionPlanningModel::CompiledPlan,
                4,
                snapshot_with_sources(&[(key, value, runtime_source)]),
            );
            let mut engine = crate::EngineConfig::default();
            engine
                .apply_runtime_config_snapshot(&resolved.runtime_config)
                .unwrap();
            let expected = value.parse::<usize>().unwrap();
            assert_eq!(
                engine.scheduler.active_decode_prefill_token_budget,
                (expected > 0).then_some(expected)
            );
            let entry = resolved
                .runtime_config
                .entries
                .iter()
                .find(|entry| entry.key == key)
                .unwrap();
            assert_eq!(entry.effective_value, value);
            assert_eq!(entry.source, runtime_source);
            let policy = resolved
                .decisions
                .iter()
                .find(|decision| decision.selection == "scheduler_admission_policy")
                .unwrap();
            let suffix = if expected == 0 { "disabled" } else { value };
            assert!(policy
                .selected
                .split('+')
                .any(|part| part == format!("active_decode_prefill_token_budget:{suffix}")));
            assert_eq!(policy.source, source);
            assert_eq!(policy.source_key.as_deref(), Some(key));
        }
    }
}

#[test]
fn active_decode_prefill_token_budget_has_no_implicit_default() {
    for backend in ["cpu", "metal", "cuda"] {
        let resolved = scheduler_resolution(
            backend,
            ExecutionPlanningModel::CompiledPlan,
            4,
            snapshot(&[]),
        );
        let mut engine = crate::EngineConfig::default();
        engine
            .apply_runtime_config_snapshot(&resolved.runtime_config)
            .unwrap();
        assert!(engine
            .scheduler
            .active_decode_prefill_token_budget
            .is_none());
        assert!(resolved
            .runtime_config
            .entries
            .iter()
            .all(|entry| entry.key != "FERRUM_ACTIVE_DECODE_PREFILL_TOKEN_BUDGET"));
        let policy = resolved
            .decisions
            .iter()
            .find(|decision| decision.selection == "scheduler_admission_policy")
            .unwrap();
        assert!(!policy
            .selected
            .contains("active_decode_prefill_token_budget"));
    }
}

#[test]
fn active_decode_prefill_token_budget_rejects_invalid_overrides() {
    let key = "FERRUM_ACTIVE_DECODE_PREFILL_TOKEN_BUDGET";
    for value in ["many", "-1", "1.5"] {
        let error = FerrumConfigBuilder::new(snapshot(&[(key, value)]))
            .resolve()
            .unwrap_err();
        assert!(
            matches!(error, AutoConfigError::InvalidOverride { key: actual, .. } if actual == key)
        );
    }
}

#[test]
fn metal_plan_active_prefill_default_reaches_engine_and_decision_trace() {
    let resolved = scheduler_resolution(
        "metal",
        ExecutionPlanningModel::CompiledPlan,
        4,
        snapshot(&[]),
    );
    let mut engine = crate::EngineConfig::default();
    engine
        .apply_runtime_config_snapshot(&resolved.runtime_config)
        .unwrap();
    assert_eq!(engine.scheduler.active_decode_prefill_chunk, Some(128));
    assert_eq!(engine.scheduler.prefill_step_chunk, None);
    let entry = resolved
        .runtime_config
        .entries
        .iter()
        .find(|entry| entry.key == "FERRUM_ACTIVE_DECODE_PREFILL_CHUNK")
        .unwrap();
    assert_eq!(entry.source, RuntimeConfigSource::Default);
    assert_eq!(
        entry.effective_value.parse::<usize>().unwrap(),
        engine.scheduler.active_decode_prefill_chunk.unwrap()
    );
    let policy = resolved
        .decisions
        .iter()
        .find(|decision| decision.selection == "scheduler_admission_policy")
        .unwrap();
    assert_eq!(
        policy.selected,
        "prefill_first_until_active:4+active_decode_prefill_chunk:128+prefill_token_budget:elastic"
    );
    assert_eq!(policy.source, AutoConfigSource::Default);
    assert_eq!(policy.source_key, None);
}

#[test]
fn active_prefill_default_does_not_change_other_execution_paths() {
    for (backend, authority, sequences) in [
        ("metal", ExecutionPlanningModel::CompiledPlan, 1),
        ("metal", ExecutionPlanningModel::ExecutorManaged, 4),
        ("cpu", ExecutionPlanningModel::CompiledPlan, 4),
        ("cuda", ExecutionPlanningModel::CompiledPlan, 4),
    ] {
        let resolved = scheduler_resolution(backend, authority, sequences, snapshot(&[]));
        let mut engine = crate::EngineConfig::default();
        engine
            .apply_runtime_config_snapshot(&resolved.runtime_config)
            .unwrap();
        assert_eq!(engine.scheduler.active_decode_prefill_chunk, None);
        assert!(resolved
            .runtime_config
            .entries
            .iter()
            .all(|entry| entry.key != "FERRUM_ACTIVE_DECODE_PREFILL_CHUNK"));
        assert!(resolved
            .decisions
            .iter()
            .find(|decision| decision.selection == "scheduler_admission_policy")
            .unwrap()
            .selected
            .split('+')
            .all(|part| !part.starts_with("active_decode_prefill_chunk:")));
    }
}

#[test]
fn cuda_plan_active_prefill_default_and_overrides_reach_engine_and_trace() {
    let key = "FERRUM_ACTIVE_DECODE_PREFILL_CHUNK";
    let resolve = |authority, sequences, compiled_cuda, entry: Option<RuntimeConfigEntry>| {
        let mut hardware = HardwareCapabilities::unknown();
        hardware.backend = "cuda".into();
        hardware.compiled_features.cuda = compiled_cuda;
        let mut workload = WorkloadProfile::serving_default();
        workload.target_concurrency = sequences;
        FerrumConfigBuilder::new(RuntimeConfigSnapshot::from_entries(entry))
            .with_hardware_capabilities(hardware)
            .with_workload_profile(workload)
            .with_execution_planning_model(authority)
            .resolve()
            .unwrap()
    };
    for (authority, sequences, compiled_cuda, expected) in [
        (ExecutionPlanningModel::CompiledPlan, 4, true, Some(256)),
        (ExecutionPlanningModel::CompiledPlan, 1, true, None),
        (ExecutionPlanningModel::ExecutorManaged, 4, true, None),
        (ExecutionPlanningModel::CompiledPlan, 4, false, None),
    ] {
        let resolved = resolve(authority, sequences, compiled_cuda, None);
        let mut engine = crate::EngineConfig::default();
        engine
            .apply_runtime_config_snapshot(&resolved.runtime_config)
            .unwrap();
        assert_eq!(engine.scheduler.active_decode_prefill_chunk, expected);
        assert_eq!(engine.scheduler.active_decode_prefill_token_budget, None);
        assert_eq!(engine.scheduler.prefill_step_chunk, None);
        let entry = resolved
            .runtime_config
            .entries
            .iter()
            .find(|entry| entry.key == key);
        let policy = resolved
            .decisions
            .iter()
            .find(|decision| decision.selection == "scheduler_admission_policy")
            .unwrap();
        if let Some(expected) = expected {
            let entry = entry.unwrap();
            assert_eq!(entry.effective_value, expected.to_string());
            assert_eq!(entry.source, RuntimeConfigSource::Default);
            assert!(policy
                .selected
                .split('+')
                .any(|part| part == format!("active_decode_prefill_chunk:{expected}")));
            assert_eq!(policy.source, AutoConfigSource::Default);
            assert_eq!(policy.source_key, None);
        } else {
            assert!(entry.is_none());
            assert!(!policy.selected.contains("active_decode_prefill_chunk:"));
        }
    }
    for (value, source) in [
        ("24", RuntimeConfigSource::ConfigFile),
        ("96", RuntimeConfigSource::Cli),
        ("512", RuntimeConfigSource::Env),
        ("32", RuntimeConfigSource::Default),
    ] {
        let resolved = resolve(
            ExecutionPlanningModel::CompiledPlan,
            4,
            true,
            Some(RuntimeConfigEntry::new(key, value, source)),
        );
        let mut engine = crate::EngineConfig::default();
        engine
            .apply_runtime_config_snapshot(&resolved.runtime_config)
            .unwrap();
        assert_eq!(
            engine.scheduler.active_decode_prefill_chunk,
            Some(value.parse().unwrap())
        );
        let entry = resolved
            .runtime_config
            .entries
            .iter()
            .find(|entry| entry.key == key)
            .unwrap();
        assert_eq!(entry.effective_value, value);
        assert_eq!(entry.source, source);
        let policy = resolved
            .decisions
            .iter()
            .find(|decision| decision.selection == "scheduler_admission_policy")
            .unwrap();
        assert_eq!(policy.source, auto_config_source_from_runtime(source));
        assert_eq!(policy.source_key.as_deref(), Some(key));
        assert!(policy
            .selected
            .split('+')
            .any(|part| part == format!("active_decode_prefill_chunk:{value}")));
    }
}

#[test]
fn explicit_active_prefill_limits_keep_their_value_and_source() {
    for (value, runtime_source, source) in [
        (
            "24",
            RuntimeConfigSource::ConfigFile,
            AutoConfigSource::ConfigFile,
        ),
        ("96", RuntimeConfigSource::Cli, AutoConfigSource::Cli),
        ("256", RuntimeConfigSource::Env, AutoConfigSource::Env),
    ] {
        let resolved = scheduler_resolution(
            "metal",
            ExecutionPlanningModel::CompiledPlan,
            4,
            snapshot_with_sources(&[("FERRUM_ACTIVE_DECODE_PREFILL_CHUNK", value, runtime_source)]),
        );
        let mut engine = crate::EngineConfig::default();
        engine
            .apply_runtime_config_snapshot(&resolved.runtime_config)
            .unwrap();
        assert_eq!(
            engine.scheduler.active_decode_prefill_chunk,
            Some(value.parse().unwrap())
        );
        let entry = resolved
            .runtime_config
            .entries
            .iter()
            .find(|entry| entry.key == "FERRUM_ACTIVE_DECODE_PREFILL_CHUNK")
            .unwrap();
        assert_eq!(entry.effective_value, value);
        assert_eq!(entry.source, runtime_source);
        let policy = resolved
            .decisions
            .iter()
            .find(|decision| decision.selection == "scheduler_admission_policy")
            .unwrap();
        assert!(policy
            .selected
            .split('+')
            .any(|part| part == format!("active_decode_prefill_chunk:{value}")));
        assert_eq!(policy.source, source);
        assert_eq!(
            policy.source_key.as_deref(),
            Some("FERRUM_ACTIVE_DECODE_PREFILL_CHUNK")
        );
    }
}

#[test]
fn default_active_prefill_limit_preserves_explicit_scheduler_decision_source() {
    for (key, value) in [
        ("FERRUM_SCHED_PREFILL_FIRST_UNTIL_ACTIVE", "3"),
        ("FERRUM_SCHED_PREFILL_STEP_CHUNK", "24"),
    ] {
        let resolved = scheduler_resolution(
            "metal",
            ExecutionPlanningModel::CompiledPlan,
            4,
            snapshot_with_sources(&[(key, value, RuntimeConfigSource::Cli)]),
        );
        let policy = resolved
            .decisions
            .iter()
            .find(|decision| decision.selection == "scheduler_admission_policy")
            .unwrap();
        assert_eq!(policy.source, AutoConfigSource::Cli);
        assert_eq!(policy.source_key.as_deref(), Some(key));
        let mut engine = crate::EngineConfig::default();
        engine
            .apply_runtime_config_snapshot(&resolved.runtime_config)
            .unwrap();
        assert_eq!(engine.scheduler.active_decode_prefill_chunk, Some(128));
    }
}

#[test]
fn cuda_gemma3_gptq_uses_generic_scheduler_default() {
    let hardware =
        HardwareCapabilities::rtx4090_cuda(CompiledKernelFeatures::m3_fast_path_without_fa2());
    let workload = WorkloadProfile::serving_default_for_hardware(&hardware);
    let resolved = FerrumConfigBuilder::new(snapshot(&[]))
        .with_model_capabilities(gemma3_gptq_model())
        .with_hardware_capabilities(hardware)
        .with_workload_profile(workload)
        .resolve()
        .unwrap();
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
    assert!(resolved
        .runtime_config
        .entries
        .iter()
        .all(|entry| entry.key != "FERRUM_ACTIVE_DECODE_PREFILL_CHUNK"));
    let entry = resolved
        .runtime_config
        .entries
        .iter()
        .find(|entry| entry.key == "FERRUM_SCHED_PREFILL_FIRST_UNTIL_ACTIVE")
        .expect("generic scheduler default should be materialized");
    assert_eq!(entry.effective_value, "32");
    assert_eq!(entry.source, RuntimeConfigSource::Default);
}

#[test]
fn explicit_scheduler_prompt_estimate_is_reflected_for_gemma3() {
    let hardware =
        HardwareCapabilities::rtx4090_cuda(CompiledKernelFeatures::m3_fast_path_without_fa2());
    let workload = WorkloadProfile::serving_default_for_hardware(&hardware);
    let resolved =
        FerrumConfigBuilder::new(snapshot(&[("FERRUM_SCHED_PROMPT_TOKEN_ESTIMATE", "1")]))
            .with_model_capabilities(gemma3_gptq_model())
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
    assert_eq!(
        scheduler.source_key.as_deref(),
        Some("FERRUM_SCHED_PROMPT_TOKEN_ESTIMATE")
    );
    assert!(resolved
        .runtime_config
        .entries
        .iter()
        .all(|entry| entry.key != "FERRUM_ACTIVE_DECODE_PREFILL_CHUNK"));
}

#[test]
fn scheduler_prefill_first_is_default_accelerator_policy() {
    let resolved = m3(&[], CompiledKernelFeatures::m3_fast_path_without_fa2())
        .resolve()
        .unwrap();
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
    assert_eq!(scheduler.source_key, None);
    let entry = resolved
        .runtime_config
        .entries
        .iter()
        .find(|entry| entry.key == "FERRUM_SCHED_PREFILL_FIRST_UNTIL_ACTIVE")
        .expect("generic scheduler default should be materialized");
    assert_eq!(entry.effective_value, "32");
    assert_eq!(entry.source, RuntimeConfigSource::Default);
    assert!(resolved
        .runtime_config
        .entries
        .iter()
        .all(|entry| entry.key != "FERRUM_SCHED_PREFILL_STEP_CHUNK"));
}

#[test]
fn scheduler_prompt_token_estimate_can_be_disabled_in_decision_trace() {
    let resolved = m3(
        &[("FERRUM_SCHED_PROMPT_TOKEN_ESTIMATE", "0")],
        CompiledKernelFeatures::m3_fast_path_without_fa2(),
    )
    .resolve()
    .unwrap();
    let scheduler = resolved
        .decisions
        .iter()
        .find(|decision| decision.selection == "scheduler_admission_policy")
        .unwrap();
    assert_eq!(scheduler.selected, "continuous_default");
    assert_eq!(scheduler.source, AutoConfigSource::Env);
    assert_eq!(
        scheduler.source_key.as_deref(),
        Some("FERRUM_SCHED_PROMPT_TOKEN_ESTIMATE")
    );
}

#[test]
fn prefix_cache_override_is_reflected_in_decision_trace() {
    let resolved = m3(
        &[("FERRUM_PREFIX_CACHE", "1")],
        CompiledKernelFeatures::m3_fast_path_without_fa2(),
    )
    .resolve()
    .unwrap();
    let prefix_cache = resolved
        .decisions
        .iter()
        .find(|decision| decision.selection == "prefix_cache_policy")
        .unwrap();
    assert_eq!(prefix_cache.selected, "prefix_cache_enabled");
    assert_eq!(
        prefix_cache.source_key.as_deref(),
        Some("FERRUM_PREFIX_CACHE")
    );
}
