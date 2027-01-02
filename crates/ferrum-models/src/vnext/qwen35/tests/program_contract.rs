//! Semantic program and numerical profile contracts.

use ferrum_runtime::PhysicalStorageLayout;

use super::*;

#[test]
fn hybrid_family_accepts_selected_standalone_template_for_dense_and_moe_packages() {
    for mut config in [test_config(), test_moe_gptq_config()] {
        let template = b"{{ messages[0].content }}\nassistant:";
        config.metadata = parse_hf_model_semantic_metadata(
            &config.hf_config,
            br#"{"chat_template":null,"eos_token_id":2}"#,
            Some(template),
            None,
        )
        .unwrap();
        let raw = serde_json::to_value(&config).unwrap();
        let prepared = TypedFamilyRegistration::new(Qwen35FamilyProvider::new().unwrap())
            .prepare_fixture(&raw)
            .unwrap();
        assert_eq!(
            prepared.metadata().causal_language().unwrap().template,
            config.metadata.template
        );
        config.metadata.template.source_file = "unregistered.jinja".into();
        assert!(
            TypedFamilyRegistration::new(Qwen35FamilyProvider::new().unwrap())
                .prepare_fixture(&serde_json::to_value(&config).unwrap())
                .is_err()
        );
    }
}

#[test]
fn prepares_dense_hybrid_program_and_rejects_shape_drift() {
    let config = test_config();
    let descriptor = production_descriptor(&config).unwrap();
    assert_eq!(descriptor.architecture(), "qwen3_5");
    assert_eq!(descriptor.hidden_size(), 16);
    assert_eq!(descriptor.layer_count(), 4);
    assert_eq!(descriptor.attention_head_count(), 2);
    assert_eq!(descriptor.kv_head_count(), 1);
    assert_eq!(descriptor.attention_head_dimension(), 4);
    assert_eq!(descriptor.vocabulary_size(), 32);
    assert_eq!(descriptor.maximum_sequence_tokens(), 128);
    assert_eq!(descriptor.execution_dtype(), DataType::FP16);
    assert_eq!(
        descriptor.parameter_count(),
        config
            .weights
            .iter()
            .map(|weight| weight.dimensions.iter().product::<u64>())
            .sum::<u64>()
    );
    let raw = serde_json::to_value(&config).unwrap();
    let prepared = TypedFamilyRegistration::new(Qwen35FamilyProvider::new().unwrap())
        .prepare_fixture(&raw)
        .unwrap();
    assert_eq!(
        crate::vnext::moe_capabilities_from_program(&prepared).unwrap(),
        None
    );

    assert_eq!(prepared.family_id().as_str(), FAMILY_ID);
    assert_eq!(prepared.program().blocks()[0].nodes.len(), 20);
    assert!(prepared.program().blocks()[0].nodes.iter().all(|node| {
        if node.operation_id.as_str() == LAST_TOKEN_MASKED_ARGMAX_OPERATION_ID {
            matches!(&node.work, ProgramNodeWorkSpec::Fixed)
        } else {
            matches!(
                &node.work,
                ProgramNodeWorkSpec::Tokens { value_id, axis: 0 }
                    if node.inputs.iter().chain(&node.outputs).any(|value| value == value_id)
            )
        }
    }));
    let operation_ids = prepared.program().blocks()[0]
        .nodes
        .iter()
        .map(|node| node.operation_id.as_str())
        .collect::<Vec<_>>();
    assert_eq!(
        operation_ids
            .iter()
            .filter(|operation| **operation == RMS_NORM_OPERATION_ID)
            .count(),
        5
    );
    assert_eq!(
        operation_ids
            .iter()
            .filter(|operation| **operation == DENSE_SWIGLU_OPERATION_ID)
            .count(),
        4
    );
    assert_eq!(
        operation_ids
            .iter()
            .filter(|operation| **operation == RESIDUAL_ADD_OPERATION_ID)
            .count(),
        4
    );
    assert_eq!(
        operation_ids
            .iter()
            .filter(|operation| **operation == LAST_TOKEN_DENSE_LINEAR_OPERATION_ID)
            .count(),
        1
    );
    assert_eq!(
        operation_ids
            .iter()
            .filter(|operation| **operation == LAST_TOKEN_MASKED_ARGMAX_OPERATION_ID)
            .count(),
        1
    );
    let greedy = prepared.program().blocks()[0]
        .nodes
        .iter()
        .find(|node| node.operation_id.as_str() == LAST_TOKEN_MASKED_ARGMAX_OPERATION_ID)
        .unwrap();
    assert_eq!(greedy.required_version, ContractVersion::new(3, 0));
    assert_eq!(
        greedy
            .inputs
            .iter()
            .map(ProgramValueId::as_str)
            .collect::<Vec<_>>(),
        [
            "value.output.logits",
            "value.input.greedy_token_mask",
            "value.input.greedy_repetition_token_ids",
            "value.input.greedy_repetition_offsets",
            "value.input.greedy_repetition_penalty",
        ]
    );
    assert_eq!(greedy.outputs[0].as_str(), "value.output.greedy_token");
    let checkpoint_inputs = prepared.program().checkpoint_inputs().unwrap();
    assert_eq!(
        checkpoint_inputs.token_input().as_str(),
        "value.input.token_ids"
    );
    assert!(checkpoint_inputs.conditioning_inputs().is_empty());
    assert_eq!(
        checkpoint_inputs.output_only_inputs(),
        &greedy.inputs[1..].iter().cloned().collect()
    );
    for input in checkpoint_inputs.output_only_inputs() {
        assert!(prepared
            .program()
            .blocks()
            .iter()
            .flat_map(|block| &block.nodes)
            .filter(|node| node.inputs.contains(input))
            .all(|node| node.id == greedy.id));
    }
    // Verify state semantics against their actual consuming operation;
    // selected backend/storage support is established by plan validation.
    for state in prepared.program().states() {
        use ferrum_runtime::{
            CheckpointInputDependency, StateCheckpointCapability, StateCheckpointContents,
        };
        let owners = prepared.program().blocks()[0]
            .nodes
            .iter()
            .filter(|node| node.inputs.contains(&state.value_id))
            .collect::<Vec<_>>();
        let [owner] = owners.as_slice() else {
            panic!("each attention state must have one semantic owner")
        };
        let expected = match owner.operation_id.as_str() {
            CAUSAL_PAGED_ATTENTION_OPERATION_ID => StateCheckpointContents::PrefixPositions,
            GATED_DELTA_RECURRENT_ATTENTION_OPERATION_ID => StateCheckpointContents::BoundaryValue,
            other => panic!("unexpected persistent state owner {other}"),
        };
        let StateCheckpointCapability::CompletedBoundary(contract) = state.checkpoint else {
            panic!("attention continuation state must be explicitly declared")
        };
        assert_eq!(contract.contents(), expected);
        assert_eq!(
            contract.input_dependency(),
            CheckpointInputDependency::ExactTokenPrefix
        );
    }
    assert_eq!(
        prepared
            .program()
            .inputs()
            .iter()
            .map(ProgramValueId::as_str)
            .collect::<Vec<_>>(),
        [
            "value.input.token_ids",
            "value.input.greedy_token_mask",
            "value.input.greedy_repetition_token_ids",
            "value.input.greedy_repetition_offsets",
            "value.input.greedy_repetition_penalty",
        ]
    );
    assert_eq!(
        prepared
            .program()
            .outputs()
            .iter()
            .map(ProgramValueId::as_str)
            .collect::<Vec<_>>(),
        ["value.output.logits", "value.output.greedy_token"]
    );
    assert!(prepared.program().blocks()[0]
        .nodes
        .iter()
        .filter(|node| node.operation_id.as_str() == DENSE_SWIGLU_OPERATION_ID)
        .all(|node| node.inputs.len() == 3));
    let linear_attention = prepared.program().blocks()[0]
        .nodes
        .iter()
        .find(|node| node.operation_id.as_str() == GATED_DELTA_RECURRENT_ATTENTION_OPERATION_ID)
        .unwrap();
    let linear_inputs = linear_attention
        .inputs
        .iter()
        .map(|value| value.as_str())
        .collect::<Vec<_>>();
    assert_eq!(
        linear_attention.required_version,
        ContractVersion::new(6, 0)
    );
    assert_eq!(
        linear_attention
            .attributes
            .get(&AttributeId::new("decay_parameterization").unwrap()),
        Some(&SemanticValue::Text(
            GatedDeltaDecayParameterization::LogRate.as_str().to_owned()
        ))
    );
    assert_eq!(
        linear_attention
            .attributes
            .get(&AttributeId::new("value_head_mapping").unwrap()),
        Some(&SemanticValue::Text(
            GatedDeltaValueHeadMapping::GroupedByKeyHead
                .as_str()
                .to_owned()
        ))
    );
    for (ordinal, role) in [
        "input_layernorm",
        PACKED_LINEAR_ATTN_QKVZBA_ROLE,
        "linear_attn_conv",
        "linear_attn_a_log",
        "linear_attn_dt_bias",
        "linear_attn_norm",
        "linear_attn_out",
    ]
    .into_iter()
    .enumerate()
    {
        assert!(linear_inputs[ordinal + 1].ends_with(role));
    }
    assert_eq!(linear_inputs.len(), 10);
    let full_attention = prepared.program().blocks()[0]
        .nodes
        .iter()
        .find(|node| node.operation_id.as_str() == CAUSAL_PAGED_ATTENTION_OPERATION_ID)
        .unwrap();
    let full_inputs = full_attention
        .inputs
        .iter()
        .map(|value| value.as_str())
        .collect::<Vec<_>>();
    assert_eq!(full_attention.required_version, ContractVersion::new(2, 0));
    assert_eq!(
        full_attention
            .attributes
            .get(&AttributeId::new("maximum_context_tokens").unwrap()),
        Some(&SemanticValue::Unsigned(config.max_position_embeddings))
    );
    for (ordinal, role) in [
        "input_layernorm",
        "self_attn_q",
        "self_attn_k",
        "self_attn_v",
        "self_attn_o",
        "self_attn_q_norm",
        "self_attn_k_norm",
    ]
    .into_iter()
    .enumerate()
    {
        assert!(full_inputs[ordinal + 1].ends_with(role));
    }
    assert_eq!(full_inputs.len(), 9);
    assert_eq!(
        full_attention
            .attributes
            .get(&AttributeId::new("rope_theta").unwrap()),
        Some(&SemanticValue::Rational(
            canonical_positive_f64(10_000.0).unwrap()
        ))
    );
    assert!(!operation_ids.contains(&"operation.logits_projection"));
    assert_eq!(prepared.program().states().len(), 7);
    let first_conv_state = prepared
        .program()
        .states()
        .iter()
        .find(|state| state.id.as_str() == "state.layer.0.conv")
        .unwrap();
    let first_delta_state = prepared
        .program()
        .states()
        .iter()
        .find(|state| state.id.as_str() == "state.layer.0.delta")
        .unwrap();
    assert_eq!(first_conv_state.tensor.element_type, ElementType::F16);
    assert_eq!(first_delta_state.tensor.element_type, ElementType::F32);
    assert_eq!(
        prepared
            .program()
            .states()
            .iter()
            .filter(|state| {
                state.lifetime == StateLifetime::Sequence
                    && state.capacity_demand == StateCapacityDemand::FixedPerScope
                    && state.initialization == StateInitialization::Zero
            })
            .count(),
        6
    );
    assert_eq!(
        prepared
            .program()
            .states()
            .iter()
            .filter(|state| {
                state.lifetime == StateLifetime::Sequence
                    && matches!(
                        state.capacity_demand,
                        StateCapacityDemand::TokenScaled { .. }
                    )
                    && state.initialization == StateInitialization::None
            })
            .count(),
        1
    );
    assert!(prepared.program().states().iter().all(|state| {
        state.lifetime == StateLifetime::Sequence
            && match state.capacity_demand {
                StateCapacityDemand::FixedPerScope => {
                    state.initialization == StateInitialization::Zero
                }
                StateCapacityDemand::TokenScaled { .. } => {
                    state.initialization == StateInitialization::None
                }
            }
    }));
    assert_eq!(
        prepared.program().weights().len(),
        config
            .weights
            .iter()
            .filter(|weight| {
                !matches!(
                    weight.role.as_str(),
                    "mlp_up" | "linear_attn_z" | "linear_attn_b" | "linear_attn_a"
                )
            })
            .count()
    );
    assert_eq!(
        prepared.stored_weight_schema().unwrap().version,
        ContractVersion::new(1, 4)
    );
    assert_eq!(
        prepared.stored_weight_schema().unwrap().layout_id.as_str(),
        "weight-layout.qwen3_5.dense_hybrid.packed_gate_up.packed_gdn_qkvzba"
    );
    for component in prepared
        .stored_weight_schema()
        .unwrap()
        .components
        .iter()
        .filter(|component| component.external_names.len() == 1)
    {
        let weight = config
            .weights
            .iter()
            .find(|weight| weight.external_name == component.external_names[0])
            .unwrap();
        let expected_type = materialized_element_type(&weight.role);
        assert_eq!(component.physical_element_type(), expected_type);
        if matches!(
            weight.role.as_str(),
            "final_norm"
                | "input_layernorm"
                | "post_attention_layernorm"
                | "self_attn_q_norm"
                | "self_attn_k_norm"
        ) {
            assert_eq!(
                component.encoding,
                WeightEncoding::DenseAffine {
                    element_type: expected_type,
                    scale: CanonicalRational::new(1, 1).unwrap(),
                    bias: CanonicalRational::new(1, 1).unwrap(),
                }
            );
        } else {
            assert_eq!(
                component.encoding,
                WeightEncoding::Dense {
                    element_type: expected_type,
                }
            );
        }
    }
    let packed_mlp = prepared
        .stored_weight_schema()
        .unwrap()
        .components
        .iter()
        .filter(|component| component.dimensions == [2, 32, 16])
        .collect::<Vec<_>>();
    assert_eq!(packed_mlp.len(), 4);
    assert!(packed_mlp.iter().all(|component| {
        component.external_names[0].contains("gate_proj")
            && component.external_names[1].contains("up_proj")
            && component.encoding
                == WeightEncoding::Dense {
                    element_type: ElementType::F16,
                }
    }));
    let packed_gdn = prepared
        .stored_weight_schema()
        .unwrap()
        .components
        .iter()
        .filter(|component| {
            component.external_names.len() == 4
                && component.external_names[0].contains("linear_attn.in_proj_qkv")
        })
        .collect::<Vec<_>>();
    assert_eq!(packed_gdn.len(), 3);
    assert!(packed_gdn.iter().all(|component| {
        component.external_names[0].contains("in_proj_qkv")
            && component.external_names[1].contains("in_proj_z")
            && component.external_names[2].contains("in_proj_b")
            && component.external_names[3].contains("in_proj_a")
            && component.dimensions == [36, 16]
            && component.encoding
                == WeightEncoding::Dense {
                    element_type: ElementType::F16,
                }
    }));
    assert_eq!(
        prepared
            .metadata()
            .causal_language()
            .unwrap()
            .special_tokens
            .eos_token_ids,
        BTreeSet::from([2])
    );
    assert_eq!(prepared.fingerprint().unwrap().len(), 64);

    let mut malformed = config;
    malformed
        .weights
        .iter_mut()
        .find(|weight| weight.role == "embed_tokens")
        .unwrap()
        .dimensions
        .swap(0, 1);
    let error = TypedFamilyRegistration::new(Qwen35FamilyProvider::new().unwrap())
        .prepare_fixture(&serde_json::to_value(malformed).unwrap())
        .expect_err("same-element axis drift must fail before backend allocation");
    assert!(error.to_string().contains("dimensions"), "{error}");
}

#[test]
fn rejects_temporal_state_dtype_not_implemented_by_vnext_providers() {
    let mut config = test_config();
    config.hf_config["text_config"]["mamba_ssm_dtype"] = serde_json::json!("float16");
    let raw = serde_json::to_value(config).unwrap();

    let error = TypedFamilyRegistration::new(Qwen35FamilyProvider::new().unwrap())
        .prepare_fixture(&raw)
        .expect_err("F16 temporal state must fail before provider selection");

    assert!(error.to_string().contains("mamba_ssm_dtype"), "{error}");
    assert!(error.to_string().contains("float32"), "{error}");
}

#[test]
fn linear_attention_semantic_inputs_match_the_standard_contract() {
    let config = test_config();
    let prepared = TypedFamilyRegistration::new(Qwen35FamilyProvider::new().unwrap())
        .prepare_fixture(&serde_json::to_value(&config).unwrap())
        .unwrap();
    let program = prepared.program();
    let node = program.blocks()[0]
        .nodes
        .iter()
        .find(|node| node.id.as_str() == "node.layer.0.attention")
        .unwrap();
    let contract = gated_delta_recurrent_attention_contract().unwrap();
    let descriptor = contract.descriptor();
    let text = Qwen35TextConfig::from_hf_config_value(&config.hf_config).unwrap();
    let conv_channels = (text.linear_qk_total_dim() * 2 + text.linear_value_total_dim()) as u64;
    let conv_component = prepared
        .stored_weight_schema()
        .unwrap()
        .components
        .iter()
        .find(|component| component.external_names[0].contains("layers.0.linear_attn.conv1d"))
        .unwrap();
    assert_eq!(conv_component.dimensions, [conv_channels, 1, 4]);
    let conv_tensor = prepared
        .stored_weight_schema()
        .unwrap()
        .tensors
        .iter()
        .find(|tensor| match &tensor.physical_layout {
            PhysicalWeightLayout::Stored { component } => {
                component.component_id == conv_component.id
            }
            _ => false,
        })
        .unwrap();
    assert_eq!(conv_tensor.dimensions, [conv_channels, 4]);
    assert!(matches!(
        &conv_tensor.physical_layout,
        PhysicalWeightLayout::Stored {
            component: PhysicalWeightComponentBinding {
                storage: PhysicalStorageLayout::Strided {
                    strides_in_elements,
                    padding: PhysicalWeightPadding::Exact,
                },
                ..
            }
        } if strides_in_elements == &[4, 1]
    ));
    let known_tensors = program
        .weights()
        .iter()
        .map(|weight| (&weight.value_id, &weight.tensor))
        .chain(
            program
                .states()
                .iter()
                .map(|state| (&state.value_id, &state.tensor)),
        )
        .collect::<BTreeMap<_, _>>();
    let hidden = tensor_spec(vec![config.max_position_embeddings, 16], ElementType::F16);

    for (ordinal, (value_id, expected)) in node.inputs.iter().zip(&descriptor.inputs).enumerate() {
        let actual = if ordinal == 0 {
            &hidden
        } else {
            known_tensors.get(value_id).copied().unwrap()
        };
        assert_eq!(
            actual.dimensions.len(),
            expected.dimensions().len(),
            "input[{ordinal}] `{value_id}` rank mismatch: actual={:?}, expected={:?}",
            actual.dimensions,
            expected.dimensions()
        );
        assert!(
            expected.element_types().contains(&actual.element_type),
            "input[{ordinal}] `{value_id}` dtype mismatch: actual={:?}, expected={:?}",
            actual.element_type,
            expected.element_types()
        );
    }
}

#[test]
fn parses_rms_norm_epsilon_without_floating_point_rounding() {
    let expected = CanonicalRational::new(1, 1_000_000).unwrap();
    assert_eq!(
        parse_positive_decimal_rational("0.000001").unwrap(),
        expected
    );
    assert_eq!(parse_positive_decimal_rational("1e-6").unwrap(), expected);
    assert!(parse_positive_decimal_rational("0").is_err());
    assert!(parse_positive_decimal_rational("1.1").is_err());
}

#[test]
fn packs_gate_up_sources_in_schema_order() {
    let directory = tempfile::tempdir().unwrap();
    let tensors = [
        ("gate.weight", [1.0_f32, 2.0, 3.0, 4.0]),
        ("up.weight", [5.0_f32, 6.0, 7.0, 8.0]),
    ];
    let views = tensors
        .iter()
        .map(|(name, values)| {
            let bytes = values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>()
                .into_boxed_slice();
            let bytes: &'static [u8] = Box::leak(bytes);
            (
                (*name).to_owned(),
                TensorView::new(Dtype::F32, vec![2, 2], bytes).unwrap(),
            )
        })
        .collect::<Vec<_>>();
    serialize_to_file(
        views,
        &None::<std::collections::HashMap<String, String>>,
        &directory.path().join("model.safetensors"),
    )
    .unwrap();
    let source = SafetensorsArchive::open(directory.path()).unwrap();
    let component = WeightComponentSpec {
        id: WeightId::new("component.layer.0.mlp_gate_up").unwrap(),
        role: WeightComponentRole::Values,
        external_names: vec!["gate.weight".to_owned(), "up.weight".to_owned()],
        dimensions: vec![2, 2, 2],
        encoding: WeightEncoding::Dense {
            element_type: ElementType::F16,
        },
        required: true,
    };
    let payload = source.component(&component).unwrap();
    let actual = payload
        .bytes()
        .chunks_exact(2)
        .map(|bytes| f16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])).to_f32())
        .collect::<Vec<_>>();
    assert_eq!(
        actual,
        (1..=8).map(|value| value as f32).collect::<Vec<_>>()
    );
    assert_eq!(
        payload.source_files(),
        ["model.safetensors", "model.safetensors"]
    );
}

#[test]
fn concatenates_unequal_projection_rows_in_schema_order() {
    let directory = tempfile::tempdir().unwrap();
    let tensors = [
        ("qkv.weight", vec![1.0_f32, 2.0, 3.0, 4.0], vec![2, 2]),
        ("z.weight", vec![5.0_f32, 6.0], vec![1, 2]),
        ("b.weight", vec![7.0_f32, 8.0, 9.0, 10.0], vec![2, 2]),
        ("a.weight", vec![11.0_f32, 12.0], vec![1, 2]),
    ];
    let views = tensors
        .iter()
        .map(|(name, values, dimensions)| {
            let bytes = values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>()
                .into_boxed_slice();
            let bytes: &'static [u8] = Box::leak(bytes);
            (
                (*name).to_owned(),
                TensorView::new(Dtype::F32, dimensions.clone(), bytes).unwrap(),
            )
        })
        .collect::<Vec<_>>();
    serialize_to_file(
        views,
        &None::<std::collections::HashMap<String, String>>,
        &directory.path().join("model.safetensors"),
    )
    .unwrap();
    let source = SafetensorsArchive::open(directory.path()).unwrap();
    let component = WeightComponentSpec {
        id: WeightId::new("component.layer.0.linear_attn_qkvzba").unwrap(),
        role: WeightComponentRole::Values,
        external_names: vec![
            "qkv.weight".to_owned(),
            "z.weight".to_owned(),
            "b.weight".to_owned(),
            "a.weight".to_owned(),
        ],
        dimensions: vec![6, 2],
        encoding: WeightEncoding::Dense {
            element_type: ElementType::F16,
        },
        required: true,
    };
    let payload = source.component(&component).unwrap();
    let actual = payload
        .bytes()
        .chunks_exact(2)
        .map(|bytes| f16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])).to_f32())
        .collect::<Vec<_>>();
    assert_eq!(
        actual,
        (1..=12).map(|value| value as f32).collect::<Vec<_>>()
    );
    let hidden = [2.0_f32, -1.0];
    let fused_projection = actual
        .chunks_exact(2)
        .map(|row| row[0] * hidden[0] + row[1] * hidden[1])
        .collect::<Vec<_>>();
    let separate_projection = tensors
        .iter()
        .flat_map(|(_, values, _)| {
            values
                .chunks_exact(2)
                .map(|row| row[0] * hidden[0] + row[1] * hidden[1])
        })
        .collect::<Vec<_>>();
    assert_eq!(fused_projection, separate_projection);
    assert_eq!(payload.dimensions(), [6, 2]);
    assert_eq!(
        payload.external_names(),
        [
            "qkv.weight".to_owned(),
            "z.weight".to_owned(),
            "b.weight".to_owned(),
            "a.weight".to_owned(),
        ]
    );
}
