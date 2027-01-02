//! MoE schemas, physical components and logical weight references.

use ferrum_runtime::routed_shared_swiglu_moe_contract;

use super::*;

#[test]
fn builds_aggregate_gptq_moe_expert_stacks_in_numeric_order() {
    let config = test_moe_gptq_config();
    let prepared = TypedFamilyRegistration::new(Qwen35FamilyProvider::new().unwrap())
        .prepare_fixture(&serde_json::to_value(&config).unwrap())
        .unwrap();
    let schema = prepared.stored_weight_schema().unwrap();
    assert_eq!(
        schema.format_id.as_str(),
        "weight-format.safetensors.gptq-marlin-int4"
    );
    assert_eq!(
        schema.quantization_formats(),
        BTreeSet::from([QuantizationFormatId::new(GPTQ_MARLIN_INT4_FORMAT_ID).unwrap()])
    );
    assert_eq!(schema.version, ContractVersion::new(3, 2));
    assert_eq!(
        schema.layout_id.as_str(),
        "weight-layout.qwen3_5.hybrid_moe.gptq_marlin_expert_major.packed_gdn_qkvzba"
    );
    let routed = schema
        .tensor(&moe_weight_id(0, MOE_ROUTED_GATE_UP_ROLE).unwrap())
        .unwrap();
    let PhysicalWeightLayout::Quantized {
        packed_values,
        packed_dimensions,
        scales,
        group_axis,
        ..
    } = &routed.physical_layout
    else {
        panic!("routed gate/up must be one aggregate quantized stack")
    };
    assert_eq!(routed.dimensions, [12, 2, 16, 16]);
    assert_eq!(packed_dimensions, &[12, 2, 16, 8]);
    assert_eq!(*group_axis, 3);
    let packed = schema
        .components
        .iter()
        .find(|component| component.id == packed_values.component_id)
        .unwrap();
    let scale = schema
        .components
        .iter()
        .find(|component| component.id == scales.component_id)
        .unwrap();
    assert_eq!(packed.dimensions, [12, 2, 16, 8]);
    assert_eq!(scale.dimensions, [12, 2, 16, 1]);
    assert_eq!(packed.external_names.len(), 12 * 2 * 3);
    assert_eq!(scale.external_names.len(), 12 * 2);
    for expert in 0..12 {
        let gate = format!("model.language_model.layers.0.mlp.experts.{expert}.gate_proj.qweight");
        let up = format!("model.language_model.layers.0.mlp.experts.{expert}.up_proj.qweight");
        let packed_offset = expert * 6;
        assert_eq!(
            packed.external_names[packed_offset..packed_offset + 6],
            [
                gate.clone(),
                format!("model.language_model.layers.0.mlp.experts.{expert}.gate_proj.qzeros"),
                format!("model.language_model.layers.0.mlp.experts.{expert}.gate_proj.g_idx"),
                up.clone(),
                format!("model.language_model.layers.0.mlp.experts.{expert}.up_proj.qzeros"),
                format!("model.language_model.layers.0.mlp.experts.{expert}.up_proj.g_idx"),
            ]
        );
        assert_eq!(
            scale.external_names[expert * 2..expert * 2 + 2],
            [
                gate.replace(".qweight", ".scales"),
                up.replace(".qweight", ".scales"),
            ]
        );
    }
    let down = schema
        .tensor(&moe_weight_id(0, MOE_ROUTED_DOWN_ROLE).unwrap())
        .unwrap();
    assert_eq!(schema.physical_component_refs(&routed.id).unwrap().len(), 2);
    assert_eq!(schema.physical_component_refs(&down.id).unwrap().len(), 2);
    let shared_gate_up = schema
        .tensor(&moe_weight_id(0, MOE_SHARED_GATE_UP_ROLE).unwrap())
        .unwrap();
    assert!(matches!(
        &shared_gate_up.physical_layout,
        PhysicalWeightLayout::Dense { component_id }
            if component_id == &moe_component_id(0, MOE_SHARED_GATE_UP_ROLE).unwrap()
    ));
    let shared_component = schema
        .components
        .iter()
        .find(|component| component.id == moe_component_id(0, MOE_SHARED_GATE_UP_ROLE).unwrap())
        .unwrap();
    assert_eq!(shared_component.dimensions, shared_gate_up.dimensions);
    assert_eq!(shared_component.external_names.len(), 2);
}

#[test]
fn builds_aggregate_block_fp8_moe_expert_stacks_in_numeric_order() {
    let mut config = test_moe_block_fp8_config();
    config.weights.reverse();
    let prepared = TypedFamilyRegistration::new(Qwen35FamilyProvider::new().unwrap())
        .prepare_fixture(&serde_json::to_value(&config).unwrap())
        .unwrap();
    let schema = prepared.stored_weight_schema().unwrap();
    assert_eq!(
        schema.format_id.as_str(),
        "weight-format.safetensors.fp8-e4m3-block-grid-inverse-scale"
    );
    assert_eq!(
        schema.layout_id.as_str(),
        "weight-layout.qwen3_5.hybrid_moe.fp8_block_grid.expert_major.packed_gdn_qkvzba"
    );
    assert_eq!(schema.version, ContractVersion::new(1, 0));

    let routed = schema
        .tensor(&moe_weight_id(0, MOE_ROUTED_GATE_UP_ROLE).unwrap())
        .unwrap();
    let PhysicalWeightLayout::QuantizedBlockGrid {
        packed_values,
        packed_dimensions,
        scales,
        block_axes,
    } = &routed.physical_layout
    else {
        panic!("routed gate/up must be one aggregate block-FP8 grid")
    };
    assert_eq!(routed.dimensions, [12, 2, 16, 16]);
    assert_eq!(packed_dimensions, &[12, 2, 16, 16]);
    assert_eq!(*block_axes, [2, 3]);
    let packed = schema
        .components
        .iter()
        .find(|component| component.id == packed_values.component_id)
        .unwrap();
    let scale = schema
        .components
        .iter()
        .find(|component| component.id == scales.component_id)
        .unwrap();
    assert_eq!(packed.dimensions, [12, 2, 16, 16]);
    assert_eq!(scale.dimensions, [12, 2, 1, 1]);
    assert_eq!(packed.external_names.len(), 12 * 2);
    assert_eq!(scale.external_names.len(), 12 * 2);
    for expert in 0..12 {
        let gate = format!("model.language_model.layers.0.mlp.experts.{expert}.gate_proj.weight");
        let up = format!("model.language_model.layers.0.mlp.experts.{expert}.up_proj.weight");
        assert_eq!(
            packed.external_names[expert * 2..expert * 2 + 2],
            [gate.clone(), up.clone()]
        );
        assert_eq!(
            scale.external_names[expert * 2..expert * 2 + 2],
            [
                gate.replace(".weight", ".weight_scale_inv"),
                up.replace(".weight", ".weight_scale_inv"),
            ]
        );
    }

    let down = schema
        .tensor(&moe_weight_id(0, MOE_ROUTED_DOWN_ROLE).unwrap())
        .unwrap();
    let PhysicalWeightLayout::QuantizedBlockGrid {
        packed_values,
        packed_dimensions,
        scales,
        block_axes,
    } = &down.physical_layout
    else {
        panic!("routed down must be one aggregate block-FP8 grid")
    };
    assert_eq!(down.dimensions, [12, 16, 16]);
    assert_eq!(packed_dimensions, &[12, 16, 16]);
    assert_eq!(*block_axes, [1, 2]);
    let packed = schema
        .components
        .iter()
        .find(|component| component.id == packed_values.component_id)
        .unwrap();
    let scale = schema
        .components
        .iter()
        .find(|component| component.id == scales.component_id)
        .unwrap();
    assert_eq!(packed.dimensions, [12, 16, 16]);
    assert_eq!(scale.dimensions, [12, 1, 1]);
    for expert in 0..12 {
        let down = format!("model.language_model.layers.0.mlp.experts.{expert}.down_proj.weight");
        assert_eq!(packed.external_names[expert], down);
        assert_eq!(
            scale.external_names[expert],
            down.replace(".weight", ".weight_scale_inv")
        );
    }

    let shared_gate_up = schema
        .tensor(&moe_weight_id(0, MOE_SHARED_GATE_UP_ROLE).unwrap())
        .unwrap();
    assert!(matches!(
        &shared_gate_up.physical_layout,
        PhysicalWeightLayout::Composite { parts }
            if parts.len() == 2
                && parts.iter().all(|part| matches!(
                    part.layout.as_ref(),
                    PhysicalWeightLayout::QuantizedBlockGrid { .. }
                ))
    ));
    assert_eq!(schema.physical_component_refs(&routed.id).unwrap().len(), 2);
    assert_eq!(schema.physical_component_refs(&down.id).unwrap().len(), 2);
}

#[test]
fn rejects_block_fp8_moe_sidecar_or_grid_drift_before_allocation() {
    for drift in ["sidecar", "grid"] {
        let mut config = test_moe_block_fp8_config();
        let weight = config
            .weights
            .iter_mut()
            .find(|weight| {
                weight.layer_index == Some(0)
                    && weight.expert_index == Some(0)
                    && weight.role == "moe_per_expert_gate_proj"
            })
            .unwrap();
        let FamilyWeightSourceEncoding::BlockFp8 { scale_inv, .. } = &mut weight.source_encoding
        else {
            panic!("test expert projection is block-FP8")
        };
        match drift {
            "sidecar" => {
                scale_inv.external_name = scale_inv
                    .external_name
                    .replace("gate_proj.weight_scale_inv", "up_proj.weight_scale_inv")
            }
            "grid" => scale_inv.dimensions = vec![2, 1],
            _ => unreachable!(),
        }

        let error = TypedFamilyRegistration::new(Qwen35FamilyProvider::new().unwrap())
            .prepare_fixture(&serde_json::to_value(config).unwrap())
            .expect_err("block-FP8 MoE source drift must fail before allocation");
        let VNextError::InvalidModelConfig { field, reason, .. } = error else {
            panic!("expected typed invalid-model-config rejection, got {error}")
        };
        assert!(field.starts_with("weights"), "{drift}: {field}: {reason}");
        assert!(
            reason.contains(if drift == "sidecar" {
                "identity or dtype"
            } else {
                "block grid"
            }),
            "{drift}: {reason}"
        );
    }
}

#[test]
fn rejects_gptq_moe_expert_identity_drift() {
    let mut config = test_moe_gptq_config();
    let mut swapped = 0;
    for weight in config.weights.iter_mut().filter(|weight| {
        weight.layer_index == Some(0) && weight.role == "moe_per_expert_gate_proj_qweight"
    }) {
        match weight.expert_index {
            Some(0) => {
                weight.expert_index = Some(1);
                swapped += 1;
            }
            Some(1) => {
                weight.expert_index = Some(0);
                swapped += 1;
            }
            _ => {}
        }
    }
    assert_eq!(swapped, 2);

    let error = TypedFamilyRegistration::new(Qwen35FamilyProvider::new().unwrap())
        .prepare_fixture(&serde_json::to_value(config).unwrap())
        .expect_err("expert index must remain bound to its checkpoint tensor name");
    assert!(error.to_string().contains("manifest"), "{error}");
}

#[test]
fn rejects_mixed_gptq_moe_routed_representations() {
    let mut config = test_moe_gptq_config();
    config.weights.push(FamilyWeight {
        layer_index: Some(0),
        expert_index: None,
        role: "moe_stacked_gate_proj".to_owned(),
        external_name: "model.language_model.layers.0.mlp.gate_exps.weight".to_owned(),
        dimensions: vec![12, 16, 16],
        source_encoding: FamilyWeightSourceEncoding::Dense {
            element_type: ElementType::F16,
        },
    });

    let error = TypedFamilyRegistration::new(Qwen35FamilyProvider::new().unwrap())
        .prepare_fixture(&serde_json::to_value(config).unwrap())
        .expect_err("GPTQ MoE must reject multiple routed weight representations");
    assert!(
        error.to_string().contains("mixes canonical per-expert"),
        "{error}"
    );
}

#[test]
fn prepares_sparse_moe_program_with_routed_shared_contract() {
    let config = test_moe_gguf_config();
    let descriptor = production_descriptor(&config).unwrap();
    assert_eq!(descriptor.architecture(), "qwen3_5_moe");
    let prepared = TypedFamilyRegistration::new(Qwen35FamilyProvider::new().unwrap())
        .prepare_fixture(&serde_json::to_value(&config).unwrap())
        .unwrap();
    assert_eq!(
        crate::vnext::moe_capabilities_from_program(&prepared).unwrap(),
        Some(ferrum_types::MoeCapabilities {
            num_experts: 4,
            experts_per_token: 2,
            moe_intermediate_size: Some(8),
        })
    );
    assert_eq!(prepared.family_id().as_str(), FAMILY_ID);
    assert_eq!(
        prepared.external_metadata_id().as_str(),
        MOE_EXTERNAL_METADATA_ID
    );
    let nodes = &prepared.program().blocks()[0].nodes;
    let moe_nodes = nodes
        .iter()
        .filter(|node| node.operation_id.as_str() == ROUTED_SHARED_SWIGLU_MOE_OPERATION_ID)
        .collect::<Vec<_>>();
    assert_eq!(moe_nodes.len(), 4);
    assert!(!nodes
        .iter()
        .any(|node| node.operation_id.as_str() == DENSE_SWIGLU_OPERATION_ID));
    assert_eq!(
        nodes
            .iter()
            .filter(|node| { node.operation_id.as_str() == RESIDUAL_ADD_F32_F16_OPERATION_ID })
            .count(),
        4
    );

    let contract = routed_shared_swiglu_moe_contract().unwrap();
    let first = moe_nodes[0];
    assert_eq!(first.required_version, ContractVersion::new(1, 0));
    assert_eq!(first.inputs.len(), contract.descriptor().inputs.len());
    assert_eq!(
        first
            .inputs
            .iter()
            .skip(1)
            .map(|value| value.as_str())
            .collect::<Vec<_>>(),
        [
            "value.weight.layer.0.moe_router",
            "value.weight.layer.0.moe_routed_gate_up",
            "value.weight.layer.0.moe_routed_down",
            "value.weight.layer.0.moe_shared_gate",
            "value.weight.layer.0.moe_shared_gate_up",
            "value.weight.layer.0.moe_shared_down",
        ]
    );
    for (attribute_id, expected) in [
        ("hidden_size", SemanticValue::Unsigned(16)),
        ("expert_count", SemanticValue::Unsigned(4)),
        ("experts_per_token", SemanticValue::Unsigned(2)),
        ("routed_intermediate_size", SemanticValue::Unsigned(8)),
        ("shared_intermediate_size", SemanticValue::Unsigned(12)),
        ("normalize_topk", SemanticValue::Bool(true)),
    ] {
        assert_eq!(
            first
                .attributes
                .get(&AttributeId::new(attribute_id).unwrap()),
            Some(&expected)
        );
    }

    let logical_shapes = [
        (MOE_ROUTER_ROLE, vec![4, 16]),
        (MOE_ROUTED_GATE_UP_ROLE, vec![4, 2, 8, 16]),
        (MOE_ROUTED_DOWN_ROLE, vec![4, 16, 8]),
        (MOE_SHARED_GATE_ROLE, vec![1, 16]),
        (MOE_SHARED_GATE_UP_ROLE, vec![2, 12, 16]),
        (MOE_SHARED_DOWN_ROLE, vec![16, 12]),
    ];
    for (role, dimensions) in logical_shapes {
        let weight_id = moe_weight_id(0, role).unwrap();
        let program_weight = prepared
            .program()
            .weights()
            .iter()
            .find(|weight| weight.weight_id == weight_id)
            .unwrap();
        assert_eq!(program_weight.tensor.dimensions, dimensions);
        let schema_weight = prepared
            .stored_weight_schema()
            .unwrap()
            .tensor(&weight_id)
            .unwrap();
        assert_eq!(schema_weight.dimensions, dimensions);
    }
    let routed_gate_up = prepared
        .stored_weight_schema()
        .unwrap()
        .tensor(&moe_weight_id(0, MOE_ROUTED_GATE_UP_ROLE).unwrap())
        .unwrap();
    assert!(matches!(
        routed_gate_up.physical_layout,
        PhysicalWeightLayout::Composite { ref parts } if parts.len() == 2
    ));
    assert_eq!(
        prepared.stored_weight_schema().unwrap().layout_id.as_str(),
        "weight-layout.qwen3_5.hybrid_moe.gguf.native.packed_gdn_qkvzba"
    );
    assert_eq!(
        prepared.stored_weight_schema().unwrap().version,
        ContractVersion::new(2, 2)
    );
}
