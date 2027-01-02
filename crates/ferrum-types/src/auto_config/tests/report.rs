use super::*;

#[test]
fn effective_config_document_records_cuda_gpu_device_selection() {
    let resolved = FerrumConfigBuilder::new(snapshot_with_sources(&[
        (
            "FERRUM_REQUESTED_GPU_DEVICES",
            "0,1",
            RuntimeConfigSource::Cli,
        ),
        (
            "FERRUM_SELECTED_GPU_DEVICES",
            "0,1",
            RuntimeConfigSource::Cli,
        ),
        ("FERRUM_CUDA_DEVICE_COUNT", "2", RuntimeConfigSource::Cli),
        (
            "FERRUM_SELECTED_DISTRIBUTED_STRATEGY",
            "layer_split",
            RuntimeConfigSource::Cli,
        ),
        (
            "FERRUM_SELECTED_LAYER_SPLIT_PLAN",
            "stage0:cuda:0:layers=0-39;stage1:cuda:1:layers=40-79",
            RuntimeConfigSource::Cli,
        ),
        (
            "FERRUM_SELECTED_LAYER_SPLIT_STAGES",
            r#"[{"stage":0,"device":0,"layer_start":0,"layer_end":39},{"stage":1,"device":1,"layer_start":40,"layer_end":79}]"#,
            RuntimeConfigSource::Cli,
        ),
        ("FERRUM_KV_CAPACITY", "512", RuntimeConfigSource::Cli),
    ]))
    .with_hardware_capabilities(HardwareCapabilities::rtx4090_cuda(
        CompiledKernelFeatures::m3_fast_path_without_fa2(),
    ))
    .resolve()
    .unwrap();

    let doc = resolved.effective_config_document();
    assert_eq!(doc["backend"], "cuda");
    assert_eq!(doc["requested_gpu_devices"], serde_json::json!([0, 1]));
    assert_eq!(doc["selected_gpu_devices"], serde_json::json!([0, 1]));
    assert_eq!(doc["cuda_device_count"], 2);
    assert_eq!(doc["selected_distributed_strategy"], "layer_split");
    assert_eq!(
        doc["selected_layer_split_plan"],
        "stage0:cuda:0:layers=0-39;stage1:cuda:1:layers=40-79"
    );
    assert_eq!(
        doc["selected_layer_split_stages"],
        serde_json::json!([
            {"stage": 0, "device": 0, "layer_start": 0, "layer_end": 39},
            {"stage": 1, "device": 1, "layer_start": 40, "layer_end": 79}
        ])
    );
    assert_eq!(doc["selected_weight_placement"], "layer_split");
    assert_eq!(doc["selected_pipeline_mode"], "overlapped");
    assert_eq!(doc["selected_stage_bridge"], "host");
    assert_eq!(
        doc["selected_microbatch_size"],
        serde_json::json!(doc["selected_max_sequences"].as_u64().unwrap().div_ceil(2))
    );
    assert_eq!(
        doc["selected_admission_limit"],
        doc["selected_max_sequences"]
    );
    assert_eq!(doc["selected_kv_capacity"], 512);
}

#[test]
fn effective_config_document_honors_explicit_layer_split_batch_mode() {
    let resolved = FerrumConfigBuilder::new(snapshot_with_sources(&[
        (
            "FERRUM_REQUESTED_GPU_DEVICES",
            "0,1",
            RuntimeConfigSource::Cli,
        ),
        (
            "FERRUM_SELECTED_GPU_DEVICES",
            "0,1",
            RuntimeConfigSource::Cli,
        ),
        (
            "FERRUM_SELECTED_DISTRIBUTED_STRATEGY",
            "layer_split",
            RuntimeConfigSource::Cli,
        ),
        (
            "FERRUM_SELECTED_LAYER_SPLIT_PLAN",
            "stage0:cuda:0:layers=0-39;stage1:cuda:1:layers=40-79",
            RuntimeConfigSource::Cli,
        ),
        (
            "FERRUM_LAYER_SPLIT_PIPELINE_MODE",
            "batch",
            RuntimeConfigSource::Cli,
        ),
        ("FERRUM_PAGED_MAX_SEQS", "16", RuntimeConfigSource::Cli),
    ]))
    .with_hardware_capabilities(HardwareCapabilities::rtx4090_cuda(
        CompiledKernelFeatures::m3_fast_path_without_fa2(),
    ))
    .resolve()
    .unwrap();

    let doc = resolved.effective_config_document();
    assert_eq!(doc["selected_pipeline_mode"], "batch");
    assert_eq!(doc["selected_microbatch_size"], 16);
}

#[test]
fn non_env_runtime_sources_are_preserved_in_decision_trace() {
    let runtime_config = snapshot_with_sources(&[
        (
            "FERRUM_FA_LAYOUT_VARLEN",
            "1",
            RuntimeConfigSource::ConfigFile,
        ),
        ("FERRUM_PAGED_MAX_SEQS", "48", RuntimeConfigSource::Cli),
        (
            "FERRUM_SCHED_PREFILL_FIRST_UNTIL_ACTIVE",
            "32",
            RuntimeConfigSource::ScriptCase,
        ),
    ]);
    let resolved = FerrumConfigBuilder::new(runtime_config)
        .with_model_capabilities(ModelCapabilities::qwen3_30b_a3b_gptq_int4())
        .with_hardware_capabilities(HardwareCapabilities::rtx4090_cuda(
            CompiledKernelFeatures::m3_fast_path_without_fa2(),
        ))
        .with_workload_profile(WorkloadProfile::m3_qwen3_30b_a3b_int4())
        .resolve()
        .unwrap();

    let decision = |selection: &str| {
        resolved
            .decisions
            .iter()
            .find(|decision| decision.selection == selection)
            .unwrap()
    };
    let attention = decision("attention_prefill_mixed_backend");
    assert_eq!(attention.selected, "fa_layout_varlen");
    assert_eq!(attention.source, AutoConfigSource::ConfigFile);
    assert_eq!(
        attention.source_key.as_deref(),
        Some("FERRUM_FA_LAYOUT_VARLEN")
    );

    let max_sequences = decision("max_sequences");
    assert_eq!(max_sequences.selected, "48");
    assert_eq!(max_sequences.source, AutoConfigSource::Cli);
    assert_eq!(
        max_sequences.source_key.as_deref(),
        Some("FERRUM_PAGED_MAX_SEQS")
    );

    let scheduler = decision("scheduler_admission_policy");
    assert_eq!(
        scheduler.selected,
        "prefill_first_until_active:32+prefill_token_budget:elastic"
    );
    assert_eq!(scheduler.source, AutoConfigSource::ScriptCase);
    assert_eq!(
        scheduler.source_key.as_deref(),
        Some("FERRUM_SCHED_PREFILL_FIRST_UNTIL_ACTIVE")
    );
}

#[test]
fn execution_planning_model_preserves_resolved_config_wire_and_runtime_hash() {
    for (planning_model, wire_label) in [
        (ExecutionPlanningModel::ExecutorManaged, "legacy_engine"),
        (ExecutionPlanningModel::CompiledPlan, "plan_runtime"),
    ] {
        let resolved = FerrumConfigBuilder::new(RuntimeConfigSnapshot::default())
            .with_execution_planning_model(planning_model)
            .resolve()
            .unwrap();
        let historical_wire = serde_json::to_value(&resolved).unwrap();
        assert_eq!(historical_wire["execution_resource_authority"], wire_label);
        assert!(historical_wire.get("execution_planning_model").is_none());
        let reread: ResolvedFerrumConfig = serde_json::from_value(historical_wire.clone()).unwrap();
        assert_eq!(reread.execution_planning_model, planning_model);
        assert_eq!(reread.runtime_config, resolved.runtime_config);
        assert_eq!(reread.runtime_env_hash(), resolved.runtime_env_hash());
        assert_eq!(serde_json::to_value(&reread).unwrap(), historical_wire);
        let effective = reread.effective_config_document();
        assert_eq!(effective["schema_version"], 1);
        assert_eq!(effective["execution_resource_authority"], wire_label);
        assert_eq!(effective["admission"]["resource_authority"], wire_label);
        assert_eq!(
            effective["attention_execution"]["resource_authority"],
            wire_label
        );
        assert!(effective.get("execution_planning_model").is_none());
    }
}

#[test]
fn renders_effective_config_and_decision_trace_artifacts() {
    let resolved = m3(&[], CompiledKernelFeatures::m3_fast_path_without_fa2())
        .resolve()
        .unwrap();
    let effective = resolved.effective_config_document();
    assert_eq!(effective["schema_version"], 1);
    assert!(effective["env_hash"]
        .as_str()
        .unwrap()
        .starts_with("sha256:"));
    assert!(effective["entries"].is_array());
    assert_eq!(effective["model_capabilities"]["architecture"], "qwen3_moe");
    assert_eq!(effective["hardware_capabilities"]["backend"], "cuda");
    assert_eq!(
        effective["workload_profile"]["preset"],
        M3_QWEN3_30B_A3B_INT4_PRESET
    );
    assert_eq!(
        effective["decisions"].as_array().unwrap().len(),
        resolved.decisions.len()
    );
    let trace = resolved.decision_trace_jsonl().unwrap();
    assert_eq!(trace.lines().count(), resolved.decisions.len());
    assert!(trace.contains("\"attention_prefill_mixed_backend\""));
}

#[test]
fn auto_config_artifacts_match_locked_schema_shape() {
    let resolved = FerrumConfigBuilder::m3_qwen3_30b_a3b_int4(snapshot_with_sources(&[
        (
            "FERRUM_FA_LAYOUT_VARLEN",
            "1",
            RuntimeConfigSource::ScriptCase,
        ),
        ("FERRUM_PAGED_MAX_SEQS", "32", RuntimeConfigSource::Cli),
    ]))
    .resolve()
    .unwrap();

    let effective = resolved.effective_config_document();
    assert_eq!(effective["schema_version"], 1);
    assert!(effective["env_hash"]
        .as_str()
        .unwrap()
        .starts_with("sha256:"));

    let entries = effective["entries"].as_array().unwrap();
    let keys: Vec<_> = entries
        .iter()
        .map(|entry| entry["key"].as_str().unwrap())
        .collect();
    let mut sorted_keys = keys.clone();
    sorted_keys.sort_unstable();
    assert_eq!(keys, sorted_keys);
    for entry in entries {
        assert!(entry["key"].as_str().unwrap().starts_with("FERRUM_"));
        assert!(entry["effective_value"].is_string());
        assert!(matches!(
            entry["source"].as_str().unwrap(),
            "default" | "config_file" | "cli" | "env" | "script_case" | "memory_profile"
        ));
        assert!(!entry["affects"].as_array().unwrap().is_empty());
    }
    assert_eq!(
        effective["model_capabilities"]["quantization"].as_str(),
        Some("gptq_int4")
    );
    assert_eq!(
        effective["model_capabilities"]["moe"]["experts_per_token"].as_u64(),
        Some(8)
    );
    assert_eq!(
        effective["hardware_capabilities"]["compute_capability"].as_str(),
        Some("8.9")
    );
    assert_eq!(
        effective["hardware_capabilities"]["compiled_features"]["vllm_moe_marlin"].as_bool(),
        Some(true)
    );
    assert_eq!(
        effective["workload_profile"]["target_concurrency"].as_u64(),
        Some(32)
    );
    assert_eq!(
        effective["workload_profile"]["priority"].as_str(),
        Some("throughput")
    );
    let admission = &effective["admission"];
    for field in [
        "effective_max_concurrent",
        "queue_depth",
        "active_prefill",
        "active_decode",
        "current_batch_size",
        "rejected_requests_total",
        "failed_requests_total",
        "completed_requests_total",
    ] {
        assert!(admission[field].is_number(), "admission.{field} missing");
    }

    let trace = resolved.decision_trace_jsonl().unwrap();
    let trace_decisions: Vec<AutoConfigDecision> = trace
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(trace_decisions, resolved.decisions);
    assert_eq!(
        serde_json::from_value::<Vec<AutoConfigDecision>>(effective["decisions"].clone()).unwrap(),
        trace_decisions
    );

    for decision in &trace_decisions {
        assert_eq!(decision.schema_version, 1);
        assert!(!decision.selection.trim().is_empty());
        assert!(!decision.selected.trim().is_empty());
        assert!(!decision.candidates.is_empty());
        assert!(!decision.affects.is_empty());
        if let Some(source_key) = &decision.source_key {
            assert!(source_key.starts_with("FERRUM_"));
        }
        for rejected in &decision.rejected {
            assert!(!rejected.value.trim().is_empty());
            assert!(!rejected.reason.trim().is_empty());
        }
    }
}
