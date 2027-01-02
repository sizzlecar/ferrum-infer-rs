//! GGUF weight layout and source handling.

use super::*;

#[test]
#[ignore = "requires local Qwen3.5 semantic metadata and Qwen3.5-4B-Q4_K_M GGUF"]
fn prepares_real_qwen35_gguf_without_repacking_quantized_components() {
    let semantic_root =
        std::env::var("FERRUM_TEST_QWEN35_SEMANTIC_DIR").expect("FERRUM_TEST_QWEN35_SEMANTIC_DIR");
    let gguf_path = std::env::var("FERRUM_TEST_GGUF_PATH").expect("FERRUM_TEST_GGUF_PATH");
    let semantic = OriginalModelSource {
        kind: ModelSourceKind::LocalDirectory,
        location: semantic_root.clone(),
        requested_revision: None,
    };
    let weights = OriginalModelSource {
        kind: ModelSourceKind::LocalFile,
        location: gguf_path.clone(),
        requested_revision: None,
    };
    let sources = Arc::new(
        ProductionModelSourceBundle::open(
            &semantic_root,
            &semantic_root,
            ProductionWeightArtifact::gguf_file(&gguf_path),
            OriginalModelSources {
                semantic: semantic.clone(),
                tokenizer: semantic,
                weights,
            },
        )
        .unwrap(),
    );
    let defined = define_from_sources(sources).unwrap();
    let policy = ferrum_runtime::NumericalExecutionPolicy::Auto;
    let startup = defined
        .model_capabilities(&policy, KvStorageFormat::F16)
        .unwrap();
    let prepared = defined
        .prepare(&F32_MASTER_NUMERICAL_PROFILE_ID.parse().unwrap())
        .unwrap();
    let f16 = defined
        .prepare(&F16_NUMERICAL_PROFILE_ID.parse().unwrap())
        .unwrap();
    assert!(Arc::ptr_eq(prepared.weight_source(), f16.weight_source()));
    assert!(Arc::ptr_eq(prepared.sources(), f16.sources()));
    assert_eq!(
        prepared.family().stored_weight_schema().unwrap(),
        f16.family().stored_weight_schema().unwrap()
    );
    assert_eq!(
        prepared.family().config_fingerprint(),
        f16.family().config_fingerprint()
    );
    assert_ne!(
        prepared.family().program().fingerprint().unwrap(),
        f16.family().program().fingerprint().unwrap()
    );
    assert_eq!(prepared.descriptor().execution_dtype(), DataType::FP32);
    assert_eq!(f16.descriptor().execution_dtype(), DataType::FP16);
    assert_eq!(startup, prepared.model_capabilities().unwrap());
    let schema = prepared.family().stored_weight_schema().unwrap();
    assert_eq!(schema.format_id.as_str(), "weight-format.gguf.native-block");
    assert!(schema
        .quantization_formats()
        .iter()
        .any(|format| format.as_str() == "quantization.gguf.q5-k"));
    assert!(schema
        .quantization_formats()
        .iter()
        .any(|format| format.as_str() == "quantization.gguf.q8-0"));
    let gate_up = schema
        .tensor(&packed_gate_up_weight_id(0).unwrap())
        .unwrap();
    assert_eq!(gate_up.dimensions, [2, 9216, 2560]);
    let gate = schema
        .components
        .iter()
        .find(|component| component.external_names == ["blk.0.ffn_gate.weight"])
        .unwrap();
    let up = schema
        .components
        .iter()
        .find(|component| component.external_names == ["blk.0.ffn_up.weight"])
        .unwrap();
    let PhysicalWeightLayout::Composite { parts } = &gate_up.physical_layout else {
        panic!("GGUF gate/up must preserve two native physical tensors");
    };
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].logical_offsets, [0, 0, 0]);
    assert_eq!(parts[1].logical_offsets, [1, 0, 0]);
    assert_eq!(parts[0].extents, [1, 9216, 2560]);
    assert_eq!(parts[1].extents, [1, 9216, 2560]);
    for (part, source) in parts.iter().zip([gate, up]) {
        assert!(matches!(
            part.layout.as_ref(),
            PhysicalWeightLayout::BlockQuantized {
                blocks,
                block_axis: 2,
                block_padding: PhysicalWeightPadding::Exact,
            } if blocks.component_id == source.id
        ));
    }
    assert!(schema
        .components
        .iter()
        .all(|component| component.external_names.len() == 1));
    for component in &schema.components {
        let first = prepared.weights().component(component).unwrap();
        if matches!(component.encoding, WeightEncoding::BlockQuantized(_)) {
            let second = prepared.weights().component(component).unwrap();
            assert_eq!(first.bytes().as_ptr(), second.bytes().as_ptr());
        }
    }
    let linear_attention = prepared.family().program().blocks()[0]
        .nodes
        .iter()
        .find(|node| {
            node.operation_id.as_str() == GATED_DELTA_RECURRENT_ATTENTION_F32_MASTER_OPERATION_ID
        })
        .unwrap();
    assert_eq!(
        linear_attention.required_version,
        ContractVersion::new(1, 0)
    );
    assert_eq!(
        linear_attention
            .attributes
            .get(&AttributeId::new("decay_parameterization").unwrap()),
        Some(&SemanticValue::Text(
            GatedDeltaDecayParameterization::NegativeRate
                .as_str()
                .to_owned()
        ))
    );
    assert_eq!(
        linear_attention
            .attributes
            .get(&AttributeId::new("value_head_mapping").unwrap()),
        Some(&SemanticValue::Text(
            GatedDeltaValueHeadMapping::InterleavedByKeyHead
                .as_str()
                .to_owned()
        ))
    );
}

#[test]
#[ignore = "requires local Qwen3.5-35B-A3B semantic metadata and Q4_K_S GGUF"]
fn prepares_real_qwen35_moe_gguf_with_typed_logical_stacks() {
    let semantic_root = std::env::var("FERRUM_TEST_QWEN35_MOE_SEMANTIC_DIR")
        .expect("FERRUM_TEST_QWEN35_MOE_SEMANTIC_DIR");
    let gguf_path = std::env::var("FERRUM_TEST_QWEN35_MOE_GGUF_PATH")
        .expect("FERRUM_TEST_QWEN35_MOE_GGUF_PATH");
    let semantic = OriginalModelSource {
        kind: ModelSourceKind::LocalDirectory,
        location: semantic_root.clone(),
        requested_revision: None,
    };
    let weights = OriginalModelSource {
        kind: ModelSourceKind::LocalFile,
        location: gguf_path.clone(),
        requested_revision: None,
    };
    let sources = Arc::new(
        ProductionModelSourceBundle::open(
            &semantic_root,
            &semantic_root,
            ProductionWeightArtifact::gguf_file(&gguf_path),
            OriginalModelSources {
                semantic: semantic.clone(),
                tokenizer: semantic,
                weights,
            },
        )
        .unwrap(),
    );
    let prepared = prepare_from_sources(sources).unwrap();
    let schema = prepared.family().stored_weight_schema().unwrap();
    assert_eq!(
        prepared.family().program().blocks()[0]
            .nodes
            .iter()
            .filter(|node| { node.operation_id.as_str() == ROUTED_SHARED_SWIGLU_MOE_OPERATION_ID })
            .count(),
        40
    );
    assert_eq!(
        schema
            .tensor(&moe_weight_id(0, MOE_ROUTED_GATE_UP_ROLE).unwrap())
            .unwrap()
            .dimensions,
        [256, 2, 512, 2048]
    );
    assert_eq!(
        schema
            .tensor(&moe_weight_id(0, MOE_ROUTED_DOWN_ROLE).unwrap())
            .unwrap()
            .dimensions,
        [256, 2048, 512]
    );
    let routed_gate_up = schema
        .tensor(&moe_weight_id(0, MOE_ROUTED_GATE_UP_ROLE).unwrap())
        .unwrap();
    assert!(matches!(
        routed_gate_up.physical_layout,
        PhysicalWeightLayout::Composite { ref parts }
            if parts.len() == 2
                && parts[0].extents == [256, 1, 512, 2048]
                && parts[1].extents == [256, 1, 512, 2048]
    ));
    let routed_gate = schema
        .components
        .iter()
        .find(|component| component.external_names == ["blk.0.ffn_gate_exps.weight"])
        .unwrap();
    let first = prepared.weights().component(routed_gate).unwrap();
    let second = prepared.weights().component(routed_gate).unwrap();
    assert_eq!(first.bytes().as_ptr(), second.bytes().as_ptr());
}
