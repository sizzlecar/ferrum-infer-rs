use super::*;

#[test]
fn recurrent_state_estimate_does_not_create_a_slot_pool_or_admission_cap() {
    for model in [
        synthetic_tight_recurrent_state_model(),
        qwen35_moe_gptq_int4_model(),
    ] {
        for authority in [
            ExecutionPlanningModel::ExecutorManaged,
            ExecutionPlanningModel::CompiledPlan,
        ] {
            let hardware = HardwareCapabilities::rtx4090_cuda(
                CompiledKernelFeatures::m3_fast_path_without_fa2(),
            );
            let workload = WorkloadProfile::serving_default_for_hardware(&hardware);
            let expected_estimate = model.recurrent_state_bytes_per_sequence;
            let resolved = FerrumConfigBuilder::new(snapshot(&[("FERRUM_PAGED_MAX_SEQS", "32")]))
                .with_model_capabilities(model.clone())
                .with_hardware_capabilities(hardware)
                .with_workload_profile(workload)
                .with_execution_planning_model(authority)
                .resolve()
                .unwrap();
            assert!(resolved
                .decisions
                .iter()
                .all(|decision| decision.selection != "recurrent_state_max_slots"));
            assert!(resolved
                .runtime_config
                .entries
                .iter()
                .all(|entry| entry.key != "FERRUM_RECURRENT_STATE_MAX_SLOTS"));
            let doc = resolved.effective_config_document();
            assert_eq!(doc["selected_max_sequences"], 32);
            assert_eq!(doc["selected_admission_limit"], 32);
            assert_eq!(doc["admission"]["effective_max_concurrent"], 32);
            assert!(doc.get("selected_recurrent_state_max_slots").is_none());
            for key in [
                "recurrent_state_max_slots",
                "legacy_recurrent_state_max_slots_estimate",
                "legacy_recurrent_state_limit_applies",
            ] {
                assert!(doc["admission"].get(key).is_none(), "{key}");
            }
            let memory = &doc["admission"]["memory_estimate"];
            assert_eq!(
                memory["recurrent_state_bytes_per_sequence"],
                serde_json::json!(expected_estimate)
            );
            assert_eq!(memory["is_resident_usage"], false);
            for key in [
                "recurrent_state_budget_bytes",
                "recurrent_state_budget_raw_slots",
                "recurrent_state_budget_max_slots",
                "recurrent_state_capacity_bytes",
            ] {
                assert!(memory.get(key).is_none(), "{key}");
            }
        }
    }
}

#[test]
fn auto_config_rejects_retired_recurrent_state_slots_for_each_authority() {
    for authority in [
        ExecutionPlanningModel::ExecutorManaged,
        ExecutionPlanningModel::CompiledPlan,
    ] {
        for value in ["", "0", "16", "32"] {
            let hardware = HardwareCapabilities::rtx4090_cuda(
                CompiledKernelFeatures::m3_fast_path_without_fa2(),
            );
            let workload = WorkloadProfile::serving_default_for_hardware(&hardware);
            let error = FerrumConfigBuilder::new(snapshot(&[
                ("FERRUM_PAGED_MAX_SEQS", "32"),
                ("FERRUM_RECURRENT_STATE_MAX_SLOTS", value),
            ]))
            .with_model_capabilities(synthetic_tight_recurrent_state_model())
            .with_hardware_capabilities(hardware)
            .with_workload_profile(workload)
            .with_execution_planning_model(authority)
            .resolve()
            .unwrap_err();
            assert!(matches!(error,
                AutoConfigError::InvalidOverride { key, reason }
                if key == "FERRUM_RECURRENT_STATE_MAX_SLOTS" && reason.contains("retired")
            ));
        }
    }
}

#[test]
fn plan_runtime_uses_dynamic_admission_and_typed_attention_authority() {
    let hardware =
        HardwareCapabilities::rtx4090_cuda(CompiledKernelFeatures::m3_fast_path_without_fa2());
    let workload = WorkloadProfile::serving_default_for_hardware(&hardware);
    let resolved = FerrumConfigBuilder::new(snapshot(&[("FERRUM_PAGED_MAX_SEQS", "32")]))
        .with_model_capabilities(synthetic_tight_recurrent_state_model())
        .with_hardware_capabilities(hardware)
        .with_workload_profile(workload)
        .with_execution_planning_model(ExecutionPlanningModel::CompiledPlan)
        .resolve()
        .unwrap();

    assert_eq!(
        resolved.execution_planning_model,
        ExecutionPlanningModel::CompiledPlan
    );
    assert_eq!(
        resolved.requested_attention_policy,
        Some(AttentionExecutionPolicy::Auto)
    );
    assert_eq!(
        resolved.compiled_attention_policy,
        Some(AttentionExecutionPolicy::NativeAdaptive)
    );
    assert!(resolved
        .decisions
        .iter()
        .all(|decision| decision.selection != "recurrent_state_max_slots"));
    assert!(resolved
        .runtime_config
        .entries
        .iter()
        .all(|entry| !matches!(
            entry.key.as_str(),
            "FERRUM_RECURRENT_STATE_MAX_SLOTS"
                | "FERRUM_USE_VLLM_PAGED_ATTN"
                | "FERRUM_VLLM_PAGED_ATTN_V1_SHORT"
        )));

    let document = resolved.effective_config_document();
    assert_eq!(document["selected_max_sequences"], serde_json::json!(32));
    assert_eq!(document["selected_admission_limit"], serde_json::json!(32));
    assert_eq!(
        document["selected_attention_policy"],
        serde_json::json!("native-adaptive")
    );
    assert_eq!(
        document["attention_execution"]["requested_policy"],
        serde_json::json!("auto")
    );
    assert_eq!(
        document["attention_execution"]["compiled_policy"],
        serde_json::json!("native-adaptive")
    );
    assert_eq!(
        document["attention_execution"]["legacy_attention_keys_apply"],
        serde_json::json!(false)
    );
    assert_eq!(
        document["admission"]["resource_authority"],
        serde_json::json!("plan_runtime")
    );
    assert_eq!(
        document["admission"]["effective_max_concurrent"],
        serde_json::json!(32)
    );
    assert!(document["admission"]
        .get("legacy_recurrent_state_limit_applies")
        .is_none());
}

#[test]
fn plan_runtime_preflight_labels_legacy_estimates_without_breaking_capacity_consumers() {
    let hardware =
        HardwareCapabilities::rtx4090_cuda(CompiledKernelFeatures::m3_fast_path_without_fa2());
    let model = synthetic_tight_recurrent_state_model();
    for authority in [
        ExecutionPlanningModel::CompiledPlan,
        ExecutionPlanningModel::ExecutorManaged,
    ] {
        let document = FerrumConfigBuilder::new(snapshot(&[
            ("FERRUM_KV_DTYPE", "int8"),
            ("FERRUM_KV_CAPACITY", "512"),
        ]))
        .with_model_capabilities(model.clone())
        .with_hardware_capabilities(hardware.clone())
        .with_execution_planning_model(authority)
        .resolve()
        .unwrap()
        .effective_config_document();
        assert_eq!(document["selected_kv_capacity"], 512);
        assert_eq!(
            document["selected_kv_capacity_source"],
            "configured_token_limit"
        );
        let admission = &document["admission"];
        for field in [
            "kv_block_count",
            "kv_block_size_tokens",
            "kv_capacity_tokens",
        ] {
            assert!(
                admission[field].as_u64().is_some(),
                "missing compatibility field {field}"
            );
        }
        assert_eq!(
            admission["kv_capacity_source"],
            "legacy_block_preflight_estimate"
        );
        assert_eq!(admission["kv_capacity_is_resident_usage"], false);
        assert_eq!(
            admission["kv_capacity_applies_to_selected_state_layout"],
            false
        );
        let estimate = &admission["memory_estimate"];
        assert_eq!(
            estimate["kv_bytes_per_token"],
            kv_cache_bytes_per_token_for_model(&model).unwrap()
        );
        assert_eq!(estimate["source"], "legacy_f16_geometry_estimate");
        assert_eq!(estimate["applies_to_selected_state_layout"], false);
        assert_eq!(estimate["is_resident_usage"], false);
        if authority == ExecutionPlanningModel::CompiledPlan {
            assert_eq!(
                estimate["selected_state_evidence_source"],
                "executor.kv_storage.logical_sequence_state"
            );
        }
    }
}

#[test]
fn plan_runtime_int8_implicit_and_explicit_auto_resolve_to_compatible_attention() {
    let hardware =
        HardwareCapabilities::rtx4090_cuda(CompiledKernelFeatures::m3_fast_path_without_fa2());
    let resolve = |dtype, attention: Option<&str>| {
        let mut entries = vec![("FERRUM_KV_DTYPE", dtype)];
        if let Some(attention) = attention {
            entries.push(("FERRUM_ATTENTION_POLICY", attention));
        }
        FerrumConfigBuilder::new(snapshot(&entries))
            .with_hardware_capabilities(hardware.clone())
            .with_execution_planning_model(ExecutionPlanningModel::CompiledPlan)
            .resolve()
    };
    for requested in [None, Some("auto"), Some("portable")] {
        let resolved = resolve("int8", requested).unwrap();
        assert_eq!(
            resolved.compiled_attention_policy,
            Some(AttentionExecutionPolicy::Portable)
        );
        let mut engine = crate::EngineConfig::default();
        engine
            .apply_runtime_config_snapshot(&resolved.runtime_config)
            .unwrap();
        assert_eq!(
            engine
                .runtime
                .attention_execution_policy
                .resolve(false)
                .unwrap(),
            AttentionExecutionPolicy::Portable
        );
        assert_eq!(
            resolved.requested_attention_policy,
            Some(if requested == Some("portable") {
                AttentionExecutionPolicy::Portable
            } else {
                AttentionExecutionPolicy::Auto
            })
        );
    }
    assert!(
        matches!(resolve("int8", Some("native-adaptive")), Err(AutoConfigError::UnsupportedCombination {
        selection, reason,
    }) if selection == "attention_execution_policy" && reason.contains("INT8 KV"))
    );
    assert_eq!(
        resolve("fp16", None).unwrap().compiled_attention_policy,
        Some(AttentionExecutionPolicy::NativeAdaptive)
    );
}

#[test]
fn selected_kv_layout_applies_block_limits_only_to_actual_paged_geometry() {
    let mut model = ModelCapabilities::unknown();
    model.max_context_len = Some(32);
    let resolve = |layout, batch, window| {
        FerrumConfigBuilder::new(snapshot(&[
            ("FERRUM_KV_MAX_BLOCKS", "1"),
            ("FERRUM_PAGED_MAX_SEQS", "1"),
            ("FERRUM_MAX_BATCHED_TOKENS", batch),
            ("FERRUM_MAX_MODEL_LEN", window),
        ]))
        .with_model_capabilities(model.clone())
        .with_selected_kv_cache_layout(layout)
        .resolve()
    };
    for layout in [
        SelectedKvCacheLayout::Contiguous,
        SelectedKvCacheLayout::Unknown,
    ] {
        let resolved = resolve(layout, "32", "32").unwrap();
        assert_eq!(resolved.selected_usize("max_model_len"), Some(32));
        assert_eq!(resolved.selected_usize("max_batched_tokens"), Some(32));
        assert_eq!(resolved.selected_kv_cache_layout, layout);
        assert_eq!(
            resolved.admission_summary_document()["kv_capacity_applies_to_selected_state_layout"],
            false
        );
    }
    let paged = SelectedKvCacheLayout::Paged {
        block_size_tokens: 16,
    };
    assert!(
        matches!(resolve(paged, "32", "16"), Err(AutoConfigError::InvalidOverride { key, .. }) if key == "FERRUM_MAX_BATCHED_TOKENS")
    );
    assert!(
        matches!(resolve(paged, "16", "32"), Err(AutoConfigError::InvalidOverride { key, .. }) if key == "FERRUM_KV_MAX_BLOCKS")
    );
    let actual = resolve(paged, "16", "16").unwrap();
    assert_eq!(
        actual.admission_summary_document()["kv_capacity_tokens"],
        16
    );
    assert_eq!(
        actual.admission_summary_document()["kv_capacity_applies_to_selected_state_layout"],
        true
    );
    // The selected allocator's geometry is the authority, not a hardcoded 16.
    let wider = resolve(
        SelectedKvCacheLayout::Paged {
            block_size_tokens: 32,
        },
        "32",
        "32",
    )
    .unwrap();
    assert_eq!(wider.admission_summary_document()["kv_capacity_tokens"], 32);
    assert!(resolve(
        SelectedKvCacheLayout::Paged {
            block_size_tokens: 0
        },
        "1",
        "1"
    )
    .is_err());
}

#[test]
fn selected_kv_layout_metadata_uses_same_selection_instead_of_backend_label() {
    let mut hardware = HardwareCapabilities::unknown();
    hardware.backend = "metal".into();
    for (layout, label) in [
        (SelectedKvCacheLayout::Unknown, "unknown"),
        (SelectedKvCacheLayout::Contiguous, "contiguous"),
        (
            SelectedKvCacheLayout::Paged {
                block_size_tokens: 16,
            },
            "paged",
        ),
    ] {
        let resolved = FerrumConfigBuilder::new(snapshot(&[]))
            .with_hardware_capabilities(hardware.clone())
            .with_selected_kv_cache_layout(layout)
            .resolve()
            .unwrap();
        let document = resolved.effective_config_document();
        assert_eq!(document["selected_kv_layout"], label);
        assert_eq!(
            document["admission"]["selected_kv_cache_layout"],
            serde_json::to_value(layout).unwrap()
        );
    }
}

#[test]
fn selected_kv_layout_default_workload_target_does_not_cap_contiguous_work() {
    for (layout, expected) in [
        (SelectedKvCacheLayout::Contiguous, 64),
        (SelectedKvCacheLayout::Unknown, 64),
        (
            SelectedKvCacheLayout::Paged {
                block_size_tokens: 16,
            },
            16,
        ),
    ] {
        let resolved = FerrumConfigBuilder::new(snapshot(&[
            ("FERRUM_KV_MAX_BLOCKS", "1"),
            ("FERRUM_PAGED_MAX_SEQS", "1"),
        ]))
        .with_selected_kv_cache_layout(layout)
        .resolve()
        .unwrap();
        assert_eq!(
            resolved.selected_usize("max_batched_tokens"),
            Some(expected)
        );
    }
}

#[test]
fn plan_runtime_context_and_batch_limits_do_not_inherit_legacy_kv_block_estimates() {
    let hardware =
        HardwareCapabilities::rtx4090_cuda(CompiledKernelFeatures::m3_fast_path_without_fa2());
    let mut model = ModelCapabilities::unknown();
    model.max_context_len = Some(131_072);
    // A tiny legacy block count is not vNext capacity authority. This is
    // preflight acceptance only: native admission still charges both INT8
    // payload and scales, physical alignment and operation workspace.
    for max_batched in ["16", "32"] {
        let entries = snapshot(&[
            ("FERRUM_KV_DTYPE", "int8"),
            ("FERRUM_KV_MAX_BLOCKS", "1"),
            ("FERRUM_PAGED_MAX_SEQS", "1"),
            ("FERRUM_MAX_BATCHED_TOKENS", max_batched),
            ("FERRUM_MAX_MODEL_LEN", "65536"),
        ]);
        let builder = FerrumConfigBuilder::new(entries.clone())
            .with_hardware_capabilities(hardware.clone())
            .with_model_capabilities(model.clone())
            .with_selected_kv_cache_layout(SelectedKvCacheLayout::Paged {
                block_size_tokens: 16,
            });
        assert!(
            builder.resolve().is_err(),
            "selected paged capacity must remain enforced"
        );
        let resolved = FerrumConfigBuilder::new(entries)
            .with_hardware_capabilities(hardware.clone())
            .with_model_capabilities(model.clone())
            .with_execution_planning_model(ExecutionPlanningModel::CompiledPlan)
            .resolve()
            .unwrap();
        let mut engine = crate::EngineConfig::default();
        engine
            .apply_runtime_config_snapshot(&resolved.runtime_config)
            .unwrap();
        assert_eq!(engine.runtime.max_model_len, Some(65_536));
        assert_eq!(
            engine.batching.max_num_batched_tokens,
            max_batched.parse::<usize>().unwrap()
        );
    }
    let invalid = FerrumConfigBuilder::new(snapshot(&[("FERRUM_MAX_MODEL_LEN", "131073")]))
        .with_hardware_capabilities(hardware)
        .with_model_capabilities(model)
        .with_execution_planning_model(ExecutionPlanningModel::CompiledPlan)
        .resolve()
        .unwrap_err();
    assert!(
        matches!(invalid, AutoConfigError::InvalidOverride { key, .. } if key == "FERRUM_MAX_MODEL_LEN")
    );
}

#[test]
fn plan_runtime_rejects_legacy_attention_overrides() {
    let hardware =
        HardwareCapabilities::rtx4090_cuda(CompiledKernelFeatures::m3_fast_path_without_fa2());
    let workload = WorkloadProfile::serving_default_for_hardware(&hardware);
    for key in [
        "FERRUM_USE_VLLM_PAGED_ATTN",
        "FERRUM_VLLM_PAGED_ATTN_V1_SHORT",
    ] {
        let error = FerrumConfigBuilder::new(snapshot(&[(key, "0")]))
            .with_model_capabilities(synthetic_tight_recurrent_state_model())
            .with_hardware_capabilities(hardware.clone())
            .with_workload_profile(workload.clone())
            .with_execution_planning_model(ExecutionPlanningModel::CompiledPlan)
            .resolve()
            .unwrap_err();
        assert!(matches!(
            error,
            AutoConfigError::InvalidOverride {
                key: rejected_key,
                reason,
            } if rejected_key == key && reason.contains("FERRUM_ATTENTION_POLICY")
        ));
    }
}

#[test]
fn metal_plan_runtime_preflight_matches_portable_runtime_capability() {
    let mut hardware = HardwareCapabilities::unknown();
    hardware.backend = "metal".to_owned();
    let workload = WorkloadProfile::serving_default_for_hardware(&hardware);
    let resolved = FerrumConfigBuilder::new(snapshot(&[]))
        .with_model_capabilities(synthetic_tight_recurrent_state_model())
        .with_hardware_capabilities(hardware)
        .with_workload_profile(workload)
        .with_execution_planning_model(ExecutionPlanningModel::CompiledPlan)
        .resolve()
        .unwrap();

    assert_eq!(
        resolved.compiled_attention_policy,
        Some(AttentionExecutionPolicy::Portable)
    );
    assert_eq!(
        resolved
            .decisions
            .iter()
            .find(|decision| decision.selection == "attention_decode_backend")
            .map(|decision| decision.selected.as_str()),
        Some("portable")
    );
}

#[test]
fn removed_qwen35_slot_alias_does_not_create_a_recurrent_slot_cap() {
    let hardware =
        HardwareCapabilities::rtx4090_cuda(CompiledKernelFeatures::m3_fast_path_without_fa2());
    let workload = WorkloadProfile::serving_default_for_hardware(&hardware);
    let resolved = FerrumConfigBuilder::new(snapshot(&[
        ("FERRUM_PAGED_MAX_SEQS", "32"),
        ("FERRUM_QWEN35_LINEAR_STATE_MAX_SLOTS", "7"),
    ]))
    .with_model_capabilities(synthetic_tight_recurrent_state_model())
    .with_hardware_capabilities(hardware)
    .with_workload_profile(workload)
    .resolve()
    .unwrap();
    assert_eq!(
        resolved.effective_config_document()["selected_admission_limit"],
        32
    );
    assert!(resolved
        .decisions
        .iter()
        .all(|decision| decision.selection != "recurrent_state_max_slots"));
    assert!(resolved
        .runtime_config
        .entries
        .iter()
        .all(|entry| entry.key != "FERRUM_RECURRENT_STATE_MAX_SLOTS"));
}
