//! Checks for quantized sources, recipes and materialization.

use ferrum_kernels::marlin_fp8_materializer::{
    block_fp8_to_marlin_fp8_weight_materializer, MARLIN_FP8_GROUP128_QUANTIZATION_FORMAT_ID,
};
use ferrum_runtime::{
    causal_paged_attention_contract, dense_swiglu_contract, last_token_dense_linear_contract,
    DeviceClass, DeviceDescriptor, DeviceId, DynamicStorageAllocator, DynamicStorageProfile,
    DynamicStorageView, WeightMaterializationFidelity,
};

use super::*;

#[test]
fn accepts_fixed_qwen38_compressed_tensors_contract_fixture() {
    let text = preflight_semantic_config(QWEN38_AWQ_INT4_CONFIG).unwrap();
    assert_eq!(text.top_level_model_type.as_deref(), Some("qwen3_5"));
    assert_eq!(text.text_model_type, "qwen3_5_text");
    assert_eq!(text.hidden_size, 5120);
    assert_eq!(text.num_hidden_layers, 64);
    assert_eq!(text.linear_attention_layers(), 48);
    assert_eq!(text.full_attention_layers(), 16);
    assert_eq!(text.linear_attention.num_key_heads, 16);
    assert_eq!(text.linear_attention.num_value_heads, 48);
    assert_eq!(text.linear_attention.key_head_dim, 128);
    assert_eq!(text.linear_attention.value_head_dim, 128);
    assert_eq!(text.head_dim, 256);
    assert_eq!(text.num_attention_heads, 24);
    assert_eq!(text.num_key_value_heads, 4);
    assert!(text.attn_output_gate);
    assert!(!text.tie_word_embeddings);
    assert_eq!(text.dense_intermediate_size, Some(17408));
    assert_eq!(text.rope_parameters.rope_theta, 10_000_000.0);
    assert_eq!(text.rope_parameters.partial_rotary_factor, 0.25);
    assert!(text.rope_parameters.mrope_interleaved);
    assert_eq!(text.rope_parameters.mrope_section, Some(vec![11, 11, 10]));

    let quantization = text.quantization.as_ref().unwrap();
    let recipe = quantization
        .as_compressed_tensors()
        .expect("typed compressed-tensors recipe");
    assert_eq!(quantization.quant_method(), "compressed-tensors");
    assert_eq!(recipe.format, "pack-quantized");
    assert_eq!(recipe.bits, 4);
    assert_eq!(recipe.group_size, 32);
    assert!(!recipe.sym);
    assert!(!recipe.desc_act);
    assert_eq!(recipe.weight_type, "int");
    assert_eq!(recipe.strategy, "group");
    assert_eq!(recipe.dynamic, Some(false));
    assert_eq!(recipe.targets, ["Linear"]);
    assert!(!recipe.input_activations);
    assert!(!recipe.output_activations);
}

#[test]
fn accepts_fixed_qwen38_fp8_metadata_before_source_layout_selection() {
    let text = preflight_semantic_config(QWEN38_FP8_CONFIG).unwrap();
    let quantization = text.quantization.as_ref().unwrap();
    let recipe = quantization.as_fp8().expect("typed block-FP8 recipe");

    assert_eq!(quantization.quant_method(), "fp8");
    assert_eq!(recipe.weight_block_size.as_array(), [128, 128]);
    assert_eq!(recipe.modules_to_not_convert.len(), 10);
}

#[test]
fn compiles_block_fp8_source_grid_into_independent_composite_leaves() {
    let config = test_block_fp8_config();
    let prepared = TypedFamilyRegistration::new(Qwen35FamilyProvider::new().unwrap())
        .prepare_fixture(&serde_json::to_value(config).unwrap())
        .unwrap();
    let schema = prepared.stored_weight_schema().unwrap();

    assert_eq!(
        schema.format_id.as_str(),
        "weight-format.safetensors.fp8-e4m3-block-grid-inverse-scale"
    );
    assert_eq!(
        schema.quantization_formats(),
        BTreeSet::from([QuantizationFormatId::new(BLOCK_FP8_E4M3_SOURCE_FORMAT_ID).unwrap()])
    );

    let gate_up = schema
        .tensor(&packed_gate_up_weight_id(0).unwrap())
        .expect("packed gate/up logical weight");
    let PhysicalWeightLayout::Composite { parts } = &gate_up.physical_layout else {
        panic!("block-FP8 gate/up must preserve two independent source leaves")
    };
    assert_eq!(parts.len(), 2);
    for part in parts {
        let PhysicalWeightLayout::QuantizedBlockGrid { block_axes, .. } = part.layout.as_ref()
        else {
            panic!("each gate/up partition must retain its block grid")
        };
        assert_eq!(*block_axes, [1, 2]);
    }

    let packed_attention = schema
        .tensor(&packed_linear_attention_weight_id(0, PACKED_LINEAR_ATTN_QKVZBA_ROLE).unwrap())
        .expect("packed linear-attention logical weight");
    let PhysicalWeightLayout::Composite { parts } = &packed_attention.physical_layout else {
        panic!("block-FP8 qkv/z with dense b/a must preserve four source leaves")
    };
    assert_eq!(parts.len(), 4);
    for part in &parts[..2] {
        let PhysicalWeightLayout::QuantizedBlockGrid { block_axes, .. } = part.layout.as_ref()
        else {
            panic!("qkv and z projections must retain independent block grids")
        };
        assert_eq!(*block_axes, [0, 1]);
    }
    assert!(matches!(
        parts[2].layout.as_ref(),
        PhysicalWeightLayout::Dense { .. }
    ));
    assert!(matches!(
        parts[3].layout.as_ref(),
        PhysicalWeightLayout::Dense { .. }
    ));
}

#[test]
fn materializes_real_qwen35_dense_block_fp8_family_into_marlin_fp8_schema() {
    let prepared = TypedFamilyRegistration::new(Qwen35FamilyProvider::new().unwrap())
        .prepare_fixture(&serde_json::to_value(test_official_marlin_block_fp8_config()).unwrap())
        .unwrap();
    let source_schema = prepared.stored_weight_schema().unwrap();
    let denominator = QuantizedProviderAttributionDenominator::from_prepared_family(&prepared)
        .unwrap()
        .expect("official block-FP8 family has a quantized attribution denominator");
    assert_eq!(denominator.quant_tensor_count(), 400);
    assert_eq!(denominator.operation_count(), 3);
    assert_eq!(denominator.item_count(), 403);
    assert_eq!(
        denominator.sha256(),
        "5e366997e15e1a94d90b1ae07281269e8a46f75904306564d56354c8ebea2e4e"
    );
    let materializer = block_fp8_to_marlin_fp8_weight_materializer().unwrap();
    assert_eq!(
        materializer.descriptor().fidelity(),
        WeightMaterializationFidelity::Exact
    );
    let device = DeviceDescriptor {
        id: DeviceId::new("device.test.qwen35-block-fp8-marlin").unwrap(),
        class: DeviceClass::Accelerator,
        ordinal: 0,
        total_memory_bytes: 1 << 30,
        runtime_implementation_fingerprint: "0".repeat(64),
        capabilities: BTreeSet::new(),
        dynamic_storage_profiles: BTreeSet::from([DynamicStorageProfile::new(
            DynamicStorageAllocator::LinearArena,
            DynamicStorageView::Contiguous,
        )
        .unwrap()]),
    };
    device.validate().unwrap();
    let execution_schema = materializer.execution_schema(&prepared, &device).unwrap();
    execution_schema.validate(prepared.family_id()).unwrap();

    let mut source_pairs = Vec::new();
    for tensor in &source_schema.tensors {
        collect_block_fp8_source_pairs(&tensor.physical_layout, &mut source_pairs);
    }
    let source_pairs = source_pairs.into_iter().collect::<BTreeSet<_>>();
    assert_eq!(
        source_pairs.len(),
        400,
        "official dense family FP8 leaf count"
    );

    let mut execution_leaves = Vec::new();
    let mut residual_block_grid_count = 0;
    for tensor in &execution_schema.tensors {
        collect_marlin_fp8_execution_leaves(
            &tensor.physical_layout,
            &mut execution_leaves,
            &mut residual_block_grid_count,
        );
    }
    assert_eq!(residual_block_grid_count, 0);
    assert_eq!(execution_leaves.len(), 400);
    assert_eq!(
        execution_leaves
            .iter()
            .filter(|(_, _, group_axis)| *group_axis == 2)
            .count(),
        128,
        "64 gate/up composites each retain two rank-three leaves"
    );
    assert_eq!(
        source_pairs
            .iter()
            .filter(|(values, _)| values.as_str().contains(".linear_attn_"))
            .count(),
        144,
        "48 GDA layers each expose qkv, z, and output FP8 leaves"
    );
    assert_eq!(
        source_pairs
            .iter()
            .filter(|(values, _)| values.as_str().contains(".self_attn_"))
            .count(),
        64,
        "16 causal-attention layers each expose q, k, v, and o FP8 leaves"
    );
    assert_eq!(
        source_pairs
            .iter()
            .filter(|(values, _)| values.as_str().contains(".mlp_"))
            .count(),
        192,
        "64 SwiGLU layers each expose gate, up, and down FP8 leaves"
    );

    for (packed_id, scales_id, _) in &execution_leaves {
        let packed = execution_schema
            .components
            .iter()
            .find(|component| component.id == *packed_id)
            .expect("Marlin packed component exists");
        let WeightEncoding::Quantized(quantization) = &packed.encoding else {
            panic!("Marlin packed component must remain explicitly quantized")
        };
        assert_eq!(
            quantization.format_id.as_str(),
            MARLIN_FP8_GROUP128_QUANTIZATION_FORMAT_ID
        );
        assert_eq!(quantization.grouping, QuantizationGrouping::fixed(128));
        let scales = execution_schema
            .components
            .iter()
            .find(|component| component.id == *scales_id)
            .expect("Marlin scales component exists");
        assert_eq!(
            scales.encoding,
            WeightEncoding::Dense {
                element_type: ElementType::F16
            }
        );
        let input_features = *packed
            .dimensions
            .last()
            .expect("Marlin packed component has an input axis");
        assert!(input_features.is_multiple_of(128));
        assert_eq!(
            scales.dimensions.last().copied(),
            Some(input_features / 128),
            "group-128 scale grid must cover the full input axis"
        );
    }

    for layer_index in 0..64 {
        let weight_id = packed_gate_up_weight_id(layer_index).unwrap();
        let tensor = execution_schema
            .tensor(&weight_id)
            .expect("packed gate/up execution tensor");
        let PhysicalWeightLayout::Composite { parts } = &tensor.physical_layout else {
            panic!("gate/up execution weight must stay composite")
        };
        assert_eq!(parts.len(), 2);
        assert!(parts.iter().all(|part| matches!(
            part.layout.as_ref(),
            PhysicalWeightLayout::Quantized { group_axis: 2, .. }
        )));
    }

    for layer_index in (0..64).filter(|layer_index| layer_index % 4 != 3) {
        let weight_id =
            packed_linear_attention_weight_id(layer_index, PACKED_LINEAR_ATTN_QKVZBA_ROLE).unwrap();
        let source = source_schema
            .tensor(&weight_id)
            .expect("source GDA packed projection");
        let execution = execution_schema
            .tensor(&weight_id)
            .expect("execution GDA packed projection");
        let PhysicalWeightLayout::Composite {
            parts: source_parts,
        } = &source.physical_layout
        else {
            panic!("source GDA projection must be composite")
        };
        let PhysicalWeightLayout::Composite {
            parts: execution_parts,
        } = &execution.physical_layout
        else {
            panic!("execution GDA projection must stay composite")
        };
        assert_eq!(source_parts.len(), 4);
        assert_eq!(execution_parts.len(), 4);
        for (source_part, execution_part) in source_parts.iter().zip(execution_parts) {
            assert_eq!(execution_part.logical_offsets, source_part.logical_offsets);
            assert_eq!(execution_part.extents, source_part.extents);
        }
        for index in 0..2 {
            assert!(matches!(
                execution_parts[index].layout.as_ref(),
                PhysicalWeightLayout::Quantized { group_axis: 1, .. }
            ));
        }
        for index in 2..4 {
            assert_eq!(execution_parts[index].layout, source_parts[index].layout);
            assert!(matches!(
                execution_parts[index].layout.as_ref(),
                PhysicalWeightLayout::Dense { .. }
            ));
        }
    }

    let component_sources = materializer
        .component_sources(&prepared, &execution_schema)
        .unwrap();
    let execution_component_ids = execution_schema
        .components
        .iter()
        .map(|component| component.id.clone())
        .collect::<BTreeSet<_>>();
    assert_eq!(
        component_sources.keys().cloned().collect::<BTreeSet<_>>(),
        execution_component_ids,
        "every execution component must have exactly one provenance-map entry"
    );
    assert!(source_pairs.iter().all(|(values, inverse_scales)| {
        !execution_component_ids.contains(values)
            && !execution_component_ids.contains(inverse_scales)
    }));
    let mapped_source_pairs = execution_leaves
        .iter()
        .map(|(packed_id, scales_id, _)| {
            let packed_sources = component_sources
                .get(packed_id)
                .expect("packed component has declared provenance");
            let scales_sources = component_sources
                .get(scales_id)
                .expect("scales component has declared provenance");
            assert_eq!(packed_sources, scales_sources);
            let [values, inverse_scales] = packed_sources.as_slice() else {
                panic!("block-FP8 derived components must consume one ordered source pair")
            };
            (values.clone(), inverse_scales.clone())
        })
        .collect::<BTreeSet<_>>();
    assert_eq!(mapped_source_pairs, source_pairs);
}

#[test]
fn qwen36_27b_reuses_the_qwen35_block_fp8_execution_contract() {
    let mut qwen38_config = test_official_marlin_block_fp8_config();
    qwen38_config.hf_config["transformers_version"] = Value::String("5.8.0.dev0".to_owned());
    let mut qwen36_config = qwen38_config.clone();
    qwen36_config.hf_config["transformers_version"] = Value::String("4.57.1".to_owned());
    assert_ne!(qwen38_config.hf_config, qwen36_config.hf_config);

    let qwen38_text = Qwen35TextConfig::from_hf_config_value(&qwen38_config.hf_config).unwrap();
    let qwen36_text = Qwen35TextConfig::from_hf_config_value(&qwen36_config.hf_config).unwrap();
    assert_eq!(qwen38_text, qwen36_text);

    let qwen38 = TypedFamilyRegistration::new(Qwen35FamilyProvider::new().unwrap())
        .prepare_fixture(&serde_json::to_value(qwen38_config).unwrap())
        .unwrap();
    let qwen36 = TypedFamilyRegistration::new(Qwen35FamilyProvider::new().unwrap())
        .prepare_fixture(&serde_json::to_value(qwen36_config).unwrap())
        .unwrap();
    assert_eq!(
        qwen38
            .stored_weight_schema()
            .unwrap()
            .fingerprint()
            .unwrap(),
        qwen36
            .stored_weight_schema()
            .unwrap()
            .fingerprint()
            .unwrap()
    );
    assert_eq!(
        qwen38.program().fingerprint().unwrap(),
        qwen36.program().fingerprint().unwrap()
    );

    let qwen38_denominator = QuantizedProviderAttributionDenominator::from_prepared_family(&qwen38)
        .unwrap()
        .unwrap();
    let qwen36_denominator = QuantizedProviderAttributionDenominator::from_prepared_family(&qwen36)
        .unwrap()
        .unwrap();
    assert_eq!(qwen38_denominator, qwen36_denominator);
    assert_eq!(qwen36_denominator.quant_tensor_count(), 400);
    assert_eq!(qwen36_denominator.operation_count(), 3);
    assert_eq!(qwen36_denominator.item_count(), 403);
    assert_eq!(
        qwen36_denominator.sha256(),
        "5e366997e15e1a94d90b1ae07281269e8a46f75904306564d56354c8ebea2e4e"
    );

    let device = DeviceDescriptor {
        id: DeviceId::new("device.test.qwen36-block-fp8-marlin").unwrap(),
        class: DeviceClass::Accelerator,
        ordinal: 0,
        total_memory_bytes: 1 << 30,
        runtime_implementation_fingerprint: "0".repeat(64),
        capabilities: BTreeSet::new(),
        dynamic_storage_profiles: BTreeSet::from([DynamicStorageProfile::new(
            DynamicStorageAllocator::LinearArena,
            DynamicStorageView::Contiguous,
        )
        .unwrap()]),
    };
    device.validate().unwrap();
    let materializer = block_fp8_to_marlin_fp8_weight_materializer().unwrap();
    let qwen38_execution = materializer.execution_schema(&qwen38, &device).unwrap();
    let qwen36_execution = materializer.execution_schema(&qwen36, &device).unwrap();
    assert_eq!(
        qwen38_execution.fingerprint().unwrap(),
        qwen36_execution.fingerprint().unwrap()
    );
}

#[test]
fn qwen38_block_fp8_program_matches_standard_operation_contracts() {
    let prepared = TypedFamilyRegistration::new(Qwen35FamilyProvider::new().unwrap())
        .prepare_fixture(&serde_json::to_value(test_block_fp8_config()).unwrap())
        .unwrap();
    let program = prepared.program();
    let contracts = [
        (
            GATED_DELTA_RECURRENT_ATTENTION_OPERATION_ID,
            ContractVersion::new(6, 0),
            ContractVersion::new(6, 0),
            gated_delta_recurrent_attention_contract().unwrap(),
            3,
        ),
        (
            CAUSAL_PAGED_ATTENTION_OPERATION_ID,
            ContractVersion::new(2, 0),
            ContractVersion::new(2, 0),
            causal_paged_attention_contract().unwrap(),
            1,
        ),
        (
            DENSE_SWIGLU_OPERATION_ID,
            ContractVersion::new(1, 0),
            ContractVersion::new(1, 0),
            dense_swiglu_contract().unwrap(),
            4,
        ),
        (
            LAST_TOKEN_DENSE_LINEAR_OPERATION_ID,
            ContractVersion::new(1, 0),
            ContractVersion::new(1, 1),
            last_token_dense_linear_contract().unwrap(),
            1,
        ),
    ];
    for (
        operation_id,
        required_version,
        standard_contract_version,
        contract,
        expected_node_count,
    ) in contracts
    {
        let matching_nodes = program
            .blocks()
            .iter()
            .flat_map(|block| &block.nodes)
            .filter(|node| node.operation_id.as_str() == operation_id)
            .collect::<Vec<_>>();
        assert_eq!(matching_nodes.len(), expected_node_count);
        assert!(
            matching_nodes
                .iter()
                .all(|node| node.required_version == required_version),
            "prepared Qwen3.8 block-FP8 program has a mixed or stale {operation_id} version"
        );

        let descriptor = contract.descriptor();
        assert_eq!(descriptor.id.as_str(), operation_id);
        assert_eq!(descriptor.version, standard_contract_version);
        assert_eq!(
            descriptor.provider.minimum_version,
            standard_contract_version
        );
    }
}

#[test]
fn rejects_block_fp8_inverse_scale_grid_drift_before_runtime() {
    let mut config = test_block_fp8_config();
    let weight = config
        .weights
        .iter_mut()
        .find(|weight| weight.role == "linear_attn_qkv")
        .expect("test contains a block-FP8 qkv weight");
    let FamilyWeightSourceEncoding::BlockFp8 { scale_inv, .. } = &mut weight.source_encoding else {
        panic!("linear-attention qkv must use block-FP8 in the test contract")
    };
    let [n, k] = weight.dimensions.as_slice() else {
        panic!("linear-attention qkv must be a matrix")
    };
    assert_eq!(scale_inv.dimensions, [n.div_ceil(128), k.div_ceil(128)]);
    scale_inv.dimensions[1] += 1;

    let error = TypedFamilyRegistration::new(Qwen35FamilyProvider::new().unwrap())
        .prepare_fixture(&serde_json::to_value(config).unwrap())
        .expect_err("mismatched block-FP8 scale grid must fail before runtime");
    let VNextError::InvalidModelConfig {
        family_id,
        field,
        reason,
    } = error
    else {
        panic!("expected typed invalid-model-config rejection, got {error}")
    };
    assert_eq!(family_id, FAMILY_ID);
    assert_eq!(field, "weights.source_encoding.scale_inv.dimensions");
    assert!(reason.contains("inverse-scale shape"), "{reason}");
}

#[test]
fn rejects_missing_block_fp8_sidecar_for_non_excluded_projection_before_allocation() {
    let mut config = test_block_fp8_config();
    let weight = config
        .weights
        .iter_mut()
        .find(|weight| weight.role == "linear_attn_qkv")
        .expect("test contains a block-FP8 qkv projection");
    weight.source_encoding = FamilyWeightSourceEncoding::Dense {
        element_type: ElementType::Bf16,
    };

    let error = TypedFamilyRegistration::new(Qwen35FamilyProvider::new().unwrap())
        .prepare_fixture(&serde_json::to_value(config).unwrap())
        .expect_err("a non-excluded projection without its FP8 sidecar must fail closed");
    let VNextError::InvalidModelConfig { field, reason, .. } = error else {
        panic!("expected typed invalid-model-config rejection, got {error}")
    };
    assert_eq!(field, "weights.source_encoding");
    assert!(reason.contains("execution-eligible projection"), "{reason}");
    assert!(reason.contains("weight_scale_inv"), "{reason}");
}

#[test]
fn rejects_extra_block_fp8_pair_for_typed_dense_exclusion_before_allocation() {
    let mut config = test_block_fp8_config();
    let weight = config
        .weights
        .iter_mut()
        .find(|weight| weight.role == "linear_attn_b")
        .expect("test contains a dense-excluded recurrent b projection");
    let values_name = weight.external_name.clone();
    let dimensions = weight.dimensions.clone();
    let [n, k] = dimensions.as_slice() else {
        panic!("test recurrent b projection is a matrix")
    };
    weight.source_encoding = FamilyWeightSourceEncoding::BlockFp8 {
        values: FamilyBlockFp8Tensor {
            external_name: values_name.clone(),
            dimensions: dimensions.clone(),
            dtype: FamilyBlockFp8Dtype::F8E4m3,
        },
        scale_inv: FamilyBlockFp8Tensor {
            external_name: format!(
                "{}.weight_scale_inv",
                values_name.strip_suffix(".weight").unwrap()
            ),
            dimensions: vec![n.div_ceil(128), k.div_ceil(128)],
            dtype: FamilyBlockFp8Dtype::Bf16,
        },
    };

    let error = TypedFamilyRegistration::new(Qwen35FamilyProvider::new().unwrap())
        .prepare_fixture(&serde_json::to_value(config).unwrap())
        .expect_err("a typed dense exclusion must reject an extra FP8 source pair");
    let VNextError::InvalidModelConfig { field, reason, .. } = error else {
        panic!("expected typed invalid-model-config rejection, got {error}")
    };
    assert_eq!(field, "weights.source_encoding");
    assert!(reason.contains("typed dense exclusion"), "{reason}");
    assert!(reason.contains("in_proj_b"), "{reason}");
}

#[test]
fn rejects_block_fp8_recipe_without_any_execution_pair_before_allocation() {
    let mut config = test_block_fp8_config();
    for weight in &mut config.weights {
        if matches!(
            weight.source_encoding,
            FamilyWeightSourceEncoding::BlockFp8 { .. }
        ) {
            weight.source_encoding = FamilyWeightSourceEncoding::Dense {
                element_type: ElementType::Bf16,
            };
        }
    }
    synchronize_test_block_fp8_exclusions(&mut config);

    let error = TypedFamilyRegistration::new(Qwen35FamilyProvider::new().unwrap())
        .prepare_fixture(&serde_json::to_value(config).unwrap())
        .expect_err("a block-FP8 recipe without an execution pair must fail closed");
    let VNextError::InvalidModelConfig { field, reason, .. } = error else {
        panic!("expected typed invalid-model-config rejection, got {error}")
    };
    assert_eq!(field, "weights.source_encoding");
    assert!(reason.contains("no execution-eligible"), "{reason}");
}

#[test]
fn rejects_block_fp8_value_or_inverse_scale_dtype_drift_before_allocation() {
    for drift in ["values", "scale_inv"] {
        let mut config = test_block_fp8_config();
        let weight = config
            .weights
            .iter_mut()
            .find(|weight| weight.role == "linear_attn_qkv")
            .expect("test contains a block-FP8 qkv projection");
        let FamilyWeightSourceEncoding::BlockFp8 { values, scale_inv } =
            &mut weight.source_encoding
        else {
            panic!("test qkv projection is block-FP8")
        };
        match drift {
            "values" => values.dtype = FamilyBlockFp8Dtype::Bf16,
            "scale_inv" => scale_inv.dtype = FamilyBlockFp8Dtype::F8E4m3,
            _ => unreachable!(),
        }

        let error = TypedFamilyRegistration::new(Qwen35FamilyProvider::new().unwrap())
            .prepare_fixture(&serde_json::to_value(config).unwrap())
            .expect_err("FP8 value/scale dtype drift must fail closed");
        let VNextError::InvalidModelConfig { field, reason, .. } = error else {
            panic!("expected typed invalid-model-config rejection, got {error}")
        };
        assert_eq!(field, "weights.source_encoding", "{drift}: {reason}");
        assert!(reason.contains("identity or dtype"), "{drift}: {reason}");
    }
}

#[test]
fn rejects_block_fp8_metadata_recipe_drift_with_typed_error_before_runtime() {
    let fixture: Value = serde_json::from_slice(QWEN38_FP8_BAD_RECIPE).unwrap();
    assert_eq!(
        fixture["base_fixture"],
        Value::String("qwen38_fp8_config.contract.json".to_owned())
    );
    assert_eq!(
        fixture["case"],
        Value::String("qwen38-fp8-wrong-format".to_owned())
    );
    let pointer = fixture["pointer"]
        .as_str()
        .expect("bad-recipe JSON pointer");
    let replacement = fixture["replacement"].clone();
    let expected_error = fixture["expected_error"]
        .as_str()
        .expect("bad-recipe expected error");

    let mut config = test_block_fp8_config();
    config.hf_config = serde_json::from_slice(QWEN38_FP8_CONFIG).unwrap();
    *config
        .hf_config
        .pointer_mut(pointer)
        .expect("bad-recipe pointer exists in the fixed base fixture") = replacement;

    let error = TypedFamilyRegistration::new(Qwen35FamilyProvider::new().unwrap())
        .prepare_fixture(&serde_json::to_value(config).unwrap())
        .expect_err("mismatched block-FP8 metadata must fail before runtime");
    let VNextError::InvalidModelConfig {
        family_id,
        field,
        reason,
    } = error
    else {
        panic!("expected typed invalid-model-config rejection, got {error}")
    };
    assert_eq!(family_id, FAMILY_ID);
    assert_eq!(field, "hf_config");
    assert!(reason.contains(expected_error), "{reason}");
}

#[test]
fn rejects_three_out_of_contract_qwen38_quantization_fixtures_before_runtime() {
    let fixture: Value = serde_json::from_slice(QWEN38_AWQ_INT4_CONFIG).unwrap();
    let cases = [
        (
            "wrong-bits",
            "/quantization_config/config_groups/group_0/weights/num_bits",
            Value::from(8),
        ),
        (
            "wrong-group-size",
            "/quantization_config/config_groups/group_0/weights/group_size",
            Value::from(64),
        ),
        (
            "activation-quantization",
            "/quantization_config/config_groups/group_0/input_activations",
            serde_json::json!({"num_bits": 8, "type": "int"}),
        ),
    ];
    for (label, pointer, replacement) in cases {
        let mut candidate = fixture.clone();
        *candidate.pointer_mut(pointer).unwrap() = replacement;
        let bytes = serde_json::to_vec(&candidate).unwrap();
        let error = preflight_semantic_config(&bytes)
            .expect_err("out-of-contract quantization must fail before runtime allocation");
        assert!(
            error.contains("typed compressed-tensors Marlin requires"),
            "{label}: {error}"
        );
    }
}
