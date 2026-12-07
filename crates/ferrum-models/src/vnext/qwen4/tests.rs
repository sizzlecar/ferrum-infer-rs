use super::*;
use ferrum_runtime::{
    ElementType, HyperConnectionOp, LAST_TOKEN_DENSE_LINEAR_BF16_OPERATION_ID,
    TOKEN_EMBEDDING_BF16_OPERATION_ID,
};
use serde_json::{json, Value};

fn hf_config() -> Value {
    serde_json::from_str(r#"{
        "architectures":["Qwen4MoeForConditionalGeneration"], "model_type":"qwen4_moe",
        "text_config":{
            "model_type":"qwen4_moe_text","vocab_size":32,"eos_token_id":[31,30],"hidden_size":8,"hc_count":2,"hc_lowrank":3,"rms_norm_eps":1e-6,"rope_parameters":{"rope_type":"default","rope_theta":10000.0,"partial_rotary_factor":0.5},
            "num_hidden_layers":2, "layer_types":["linear_attention","full_attention"],
            "head_dim":4,"num_attention_heads":4,"num_key_value_heads":2,
            "indexer_n_heads":2,"indexer_kv_heads":1,"indexer_head_dim":2,"indexer_compress_ratio":2,"indexer_budget":4,
            "num_experts":8,"num_experts_per_tok":2,"moe_intermediate_size":4,"shared_expert_intermediate_size":6,
            "linear_key_head_dim":4,"linear_value_head_dim":4,"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_conv_kernel_dim":4,
            "ngram_size":3,"heads_per_ngram":2,"ple_embed_dim":8,"split_ngram_parts":2,"make_ngram_vocab_size_divisible_by":16,"ple_conv_kernel_size":4,"ple_layer_ids":[2],
            "max_position_embeddings":64,"tie_word_embeddings":false,"output_gate_type":"sigmoid","hidden_act":"silu","attention_bias":false
        }
    }"#).unwrap()
}
fn prepare(c: &Value) -> ferrum_types::Result<Qwen4DecoderConfig> {
    Qwen4DecoderConfig::from_hf_config(&serde_json::to_vec(c).unwrap())
}

#[test]
fn checkpoint_layer_numbers_and_decoder_boundaries() {
    let geometry = prepare(&hf_config()).unwrap();
    assert_eq!(
        geometry.layers(),
        [Qwen4Attention::GatedDeltaNet, Qwen4Attention::Indexed]
    );
    assert!(!geometry.has_ple(0));
    assert!(geometry.has_ple(1));
    assert_eq!(geometry.text.eos_token_id, 31);
    let input = geometry.bf16_edge(Qwen4DecoderEdge::Input, 3).unwrap();
    assert_eq!(
        input
            .program
            .input_tensor_specs()
            .values()
            .next()
            .unwrap()
            .dimensions,
        [3]
    );
    let ops = input.program.blocks()[0]
        .nodes
        .iter()
        .map(|n| n.operation_id.as_str())
        .collect::<Vec<_>>();
    assert_eq!(
        ops,
        [
            TOKEN_EMBEDDING_BF16_OPERATION_ID,
            HyperConnectionOp::Expand.operation_id(),
            HyperConnectionOp::Mix.operation_id()
        ]
    );
    let mixer = &input.program.blocks()[0].nodes[2];
    let find_weight = |i: usize| {
        input
            .program
            .weights()
            .iter()
            .find(|r| r.value_id == mixer.inputs[i])
            .unwrap()
            .tensor
            .dimensions
            .clone()
    };
    assert_eq!(find_weight(1), [16]);
    assert_eq!(find_weight(2), [3, 16]);
    assert_eq!(find_weight(3), [16, 3]);
    assert_eq!(find_weight(4), [2, 16]);
    assert_eq!(mixer.outputs.len(), 2);

    let exit = geometry.bf16_edge(Qwen4DecoderEdge::Output, 3).unwrap();
    let spec = exit.program.input_tensor_specs().values().next().unwrap();
    assert_eq!(
        (spec.dimensions.as_slice(), spec.element_type),
        ([3, 16].as_slice(), ElementType::Bf16)
    );
    assert_eq!(
        exit.program.blocks()[0].nodes[0].operation_id.as_str(),
        HyperConnectionOp::FinalMix.operation_id()
    );
    assert_eq!(
        exit.program.blocks()[0].nodes[1].operation_id.as_str(),
        LAST_TOKEN_DENSE_LINEAR_BF16_OPERATION_ID
    );
    assert!(exit
        .weights
        .components
        .iter()
        .all(|c| !c.external_names[0].contains("block_inject_weight")));
}

#[test]
fn rejects_contradictory_source_geometry_before_binding_weights() {
    for (field, value) in [
        ("layer_types", json!(["full_attention"])),
        ("ple_layer_ids", json!([0])),
        ("num_experts_per_tok", json!(9)),
        ("hc_count", json!(u64::MAX)),
        ("indexer_kv_heads", json!(2)),
        ("eos_token_id", json!([])),
    ] {
        let mut config = hf_config();
        config["text_config"][field] = value;
        assert!(prepare(&config).is_err(), "{field}");
    }
}

#[test]
fn decoder_wires_ple_and_request_state_before_sparse_attention() {
    use ferrum_runtime::*;
    let config = prepare(&hf_config()).unwrap();
    let decoder = config
        .decoder_within_indexer_budget(4, Qwen4MoeWeights::Bf16)
        .unwrap();
    decoder.numerical_profiles().unwrap();
    let nodes = &decoder.program.blocks()[0].nodes;
    let get = |id: &str| {
        nodes
            .iter()
            .find(|n| n.operation_id.as_str() == id)
            .unwrap()
    };
    let gdn = get(GATED_DELTA_SIGMOID_BLOCK_BF16_OPERATION_ID);
    assert_eq!(gdn.inputs.len(), 9);
    let packed = decoder
        .weights
        .components
        .iter()
        .find(|c| c.external_names.len() == 4)
        .unwrap();
    assert!(packed
        .external_names
        .iter()
        .zip(["qkv", "z", "b", "a"])
        .all(|(n, part)| n.ends_with(&format!("in_proj_{part}.weight"))));
    let ple = get(PLE_INJECT_BF16_OPERATION_ID);
    assert!(decoder
        .program
        .checkpoint_inputs()
        .unwrap()
        .conditioning_inputs()
        .contains(&ple.inputs[1]));
    assert_eq!(
        decoder
            .program
            .states()
            .iter()
            .find(|s| s.value_id == ple.inputs[8])
            .unwrap()
            .tensor
            .dimensions,
        [16, 9]
    );
    let qsa = get(QSA_WITHIN_BUDGET_BF16_OPERATION_ID);
    let mix = nodes
        .iter()
        .find(|n| n.outputs.contains(&qsa.inputs[0]))
        .unwrap();
    assert_eq!(mix.inputs[0], ple.outputs[0]);
    let kv = decoder
        .program
        .states()
        .iter()
        .find(|s| s.value_id == qsa.inputs[7])
        .unwrap();
    assert_eq!(kv.tensor.dimensions, [2, 2, 4]);
    assert_eq!(kv.tensor.element_type, ElementType::Bf16);
    assert_eq!(
        nodes.last().unwrap().operation_id.as_str(),
        LAST_TOKEN_MASKED_ARGMAX_BF16_OPERATION_ID
    );
    assert!(config
        .decoder_within_indexer_budget(5, Qwen4MoeWeights::Bf16)
        .is_err());
}

#[test]
fn production_registration_binds_checkpoint_and_token_history_before_execution() {
    use crate::vnext::resolve_registered_model_from_dir;
    use safetensors::tensor::{serialize_to_file, Dtype, TensorView};
    use std::{collections::BTreeMap, fs};
    let dir = tempfile::tempdir().unwrap();
    let config = hf_config();
    fs::write(
        dir.path().join("config.json"),
        serde_json::to_vec(&config).unwrap(),
    )
    .unwrap();
    fs::write(dir.path().join("tiktoken.model"), b"AA== 0\n").unwrap();
    fs::write(dir.path().join("tokenizer_config.json"),
        br#"{"tokenizer_class":"Qwen4Tokenizer","eos_token":"end","pad_token":"pad","added_tokens_decoder":{"30":{"content":"end"},"31":{"content":"pad"}}}"#).unwrap();
    fs::write(
        dir.path().join("generation_config.json"),
        br#"{"bos_token_id":31,"eos_token_id":[30,31]}"#,
    )
    .unwrap();
    let geometry = prepare(&config).unwrap();
    let plan = geometry
        .decoder_within_indexer_budget(4, Qwen4MoeWeights::Bf16)
        .unwrap();
    let mut weights: BTreeMap<_, _> = geometry
        .decoder(11, Qwen4MoeWeights::Bf16)
        .unwrap()
        .source_shapes
        .into_iter()
        .map(|(name, (dtype, dims))| {
            let dims = dims.into_iter().map(|d| d as usize).collect::<Vec<_>>();
            let bytes = vec![0u8; dims.iter().product::<usize>() * dtype.size()];
            (name, (dtype, dims, bytes))
        })
        .collect();
    let prefix = "model.language_model.layers.1.ple.ple_embedding";
    for (name, values) in [
        ("layer_multipliers", &[3i64, 5, 7][..]),
        ("ngram_heads_vocab_sizes", &[3, 3, 3, 3]),
        ("ngram_heads_offsets", &[0, 3, 6, 9]),
    ] {
        weights.insert(
            format!("{prefix}.{name}"),
            (
                Dtype::I64,
                vec![values.len()],
                values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            ),
        );
    }
    for i in 0..2 {
        weights.insert(
            format!("{prefix}.ngram_embedding.shard_{i}.weight"),
            (Dtype::BF16, vec![8, 2], vec![0; 32]),
        );
    }
    let views = weights.iter().map(|(name, (dtype, shape, bytes))| {
        (
            name.as_str(),
            TensorView::new(*dtype, shape.clone(), bytes).unwrap(),
        )
    });
    serialize_to_file(views, &None, &dir.path().join("model.safetensors")).unwrap();
    let registered = resolve_registered_model_from_dir(dir.path())
        .unwrap()
        .into_required()
        .unwrap();
    let defined = registered.define(dir.path()).unwrap();
    assert_eq!(defined.descriptor().maximum_sequence_tokens(), 4);
    let profile = Qwen4MoeWeights::Bf16
        .numerical_profile_id()
        .parse()
        .unwrap();
    let prepared = defined.prepare(&profile).unwrap();
    let input = prepared.execution_input().unwrap();
    let explicit = Qwen4MoeWeights::Bf16.bf16_gdn_profile_id().parse().unwrap();
    let alternate = defined.prepare(&explicit).unwrap();
    let alternate = alternate.execution_input().unwrap();
    let ops = |program: &ferrum_runtime::ModelProgram| {
        program
            .blocks()
            .iter()
            .flat_map(|block| &block.nodes)
            .map(|node| node.operation_id.to_string())
            .collect::<Vec<_>>()
    };
    let mut expected = ops(input.family().program());
    let gdn = expected
        .iter_mut()
        .find(|op| op.as_str() == ferrum_runtime::GATED_DELTA_SIGMOID_BLOCK_BF16_OPERATION_ID)
        .unwrap();
    *gdn = ferrum_runtime::GATED_DELTA_SIGMOID_BLOCK_BF16_PREFILL_OPERATION_ID.into();
    assert_eq!(ops(alternate.family().program()), expected);
    use ferrum_runtime::{QSA_INDEXED_BF16_OPERATION_ID, QSA_INDEX_SELECT_BF16_OPERATION_ID};
    let longer = registered
        .define_with_context(dir.path(), Some(11))
        .unwrap();
    assert_eq!(longer.descriptor().maximum_sequence_tokens(), 11);
    let longer = longer.prepare(&profile).unwrap();
    let long_input = longer.execution_input().unwrap();
    let graph = long_input.family().program();
    let nodes = &graph.blocks()[0].nodes;
    let select = nodes
        .iter()
        .find(|n| n.operation_id.as_str() == QSA_INDEX_SELECT_BF16_OPERATION_ID)
        .unwrap();
    let attn = nodes
        .iter()
        .find(|n| n.operation_id.as_str() == QSA_INDEXED_BF16_OPERATION_ID)
        .unwrap();
    assert_eq!(attn.inputs[8], select.outputs[0]);
    assert_eq!(select.inputs[0], attn.inputs[0]);
    let index_cache = graph
        .states()
        .iter()
        .find(|s| s.value_id == select.inputs[4])
        .unwrap();
    assert_eq!(index_cache.tensor.dimensions, [2 + 6, 2]);
    assert!(!input
        .family()
        .program()
        .states()
        .iter()
        .any(|s| s.id == index_cache.id));
    assert!(registered
        .define_with_context(dir.path(), Some(65))
        .is_err());

    let device_bytes: u64 = input
        .family()
        .stored_weight_schema()
        .unwrap()
        .components
        .iter()
        .map(|component| component.physical_bytes().unwrap())
        .sum();
    assert_eq!(
        prepared
            .model_capabilities()
            .unwrap()
            .estimated_weight_bytes,
        Some(device_bytes)
    );
    assert_eq!(input.token_history_inputs().len(), 1);
    assert_eq!(
        input.family().program().blocks()[0].nodes.len(),
        plan.program.blocks()[0].nodes.len()
    );
    let metadata = input.family().metadata().causal_language().unwrap();
    assert_eq!(metadata.template.source_file, "tokenizer_config.json");
    assert_eq!(
        metadata.special_tokens.eos_token_ids,
        std::collections::BTreeSet::from([30, 31])
    );
}

#[test]
#[ignore = "requires a local Qwen4 BF16 or NVFP4 checkpoint"]
fn decoder_graph_matches_local_checkpoint_headers() {
    use ferrum_quantization::SafetensorsArchive;
    let sources = [
        ("FERRUM_TEST_QWEN4_BF16_DIR", Qwen4MoeWeights::Bf16),
        (
            "FERRUM_TEST_QWEN4_NVFP4_DIR",
            Qwen4MoeWeights::ModelOptNvfp4,
        ),
    ];
    let available = sources
        .into_iter()
        .filter_map(|(name, format)| {
            std::env::var_os(name).map(|dir| (std::path::PathBuf::from(dir), format))
        })
        .collect::<Vec<_>>();
    assert!(
        !available.is_empty(),
        "supply a local BF16 or ModelOpt NVFP4 checkpoint directory"
    );
    for (root, format) in available {
        let config =
            Qwen4DecoderConfig::from_hf_config(&std::fs::read(root.join("config.json")).unwrap())
                .unwrap();
        let archive = SafetensorsArchive::open(root).unwrap();
        let budget = config.indexer_budget();
        for limit in [budget, budget.saturating_mul(3)] {
            let decoder = config
                .decoder(limit.min(config.maximum_sequence_tokens()), format)
                .unwrap();
            decoder.validate_archive(&archive).unwrap();
            decoder.numerical_profiles().unwrap();
        }
    }
}

#[test]
#[ignore = "requires a local Qwen4 ModelOpt NVFP4 checkpoint and its tokenizer"]
fn modelopt_decoder_bindings_match_checkpoint_headers() {
    use crate::vnext::resolve_registered_model_from_dir;
    let root = std::path::PathBuf::from(
        std::env::var_os("FERRUM_TEST_QWEN4_NVFP4_DIR").expect("FERRUM_TEST_QWEN4_NVFP4_DIR"),
    );
    let registered = resolve_registered_model_from_dir(&root)
        .unwrap()
        .into_required()
        .unwrap();
    let defined = registered.define(&root).unwrap();
    let profile = Qwen4MoeWeights::ModelOptNvfp4
        .numerical_profile_id()
        .parse()
        .unwrap();
    let prepared = defined.prepare(&profile).unwrap();
    let execution = prepared.execution_input().unwrap();
    let config =
        Qwen4DecoderConfig::from_hf_config(&std::fs::read(root.join("config.json")).unwrap())
            .unwrap();
    assert_eq!(
        execution.facts().maximum_sequence_tokens() as u64,
        config
            .indexer_budget()
            .min(config.maximum_sequence_tokens())
    );
    assert_eq!(execution.facts().layer_count(), config.layers().len());
    assert_eq!(
        execution.token_history_inputs().len(),
        (0..config.layers().len())
            .filter(|&layer| config.has_ple(layer))
            .count()
    );
    let context = usize::try_from(
        config
            .indexer_budget()
            .saturating_mul(3)
            .min(config.maximum_sequence_tokens()),
    )
    .unwrap();
    let longer = registered
        .define_from_sources_with_context(prepared.sources().clone(), Some(context))
        .unwrap()
        .prepare(&profile)
        .unwrap();
    let longer = longer.execution_input().unwrap();
    assert_eq!(longer.facts().maximum_sequence_tokens(), context);
    let device_bytes = prepared
        .model_capabilities()
        .unwrap()
        .estimated_weight_bytes
        .unwrap();
    eprintln!("source prepare: {profile}, {} decoder layers, {} graph nodes, {} weight components, {} host inputs, context {}, device weight estimate {device_bytes} bytes",
        execution.facts().layer_count(), execution.family().program().blocks().iter().map(|block| block.nodes.len()).sum::<usize>(),
        execution.family().stored_weight_schema().unwrap().components.len(), execution.token_history_inputs().len(), execution.facts().maximum_sequence_tokens());
}

#[test]
fn vision_qsa_profiles_cover_both_dense_and_indexed_kv_consumers() {
    let config =
        Qwen4DecoderConfig::from_hf_config(&serde_json::to_vec(&hf_config()).unwrap()).unwrap();
    for tokens in [config.indexer_budget(), config.indexer_budget() + 1] {
        let graph = config
            .decoder_with_vision(tokens, Qwen4MoeWeights::Bf16)
            .unwrap();
        let profiles = graph.numerical_profiles().unwrap();
        assert_eq!(profiles.auto_preference().len(), 1);
        let normal = profiles.resolve(&profiles.auto_preference()[0]).unwrap();
        normal.validate_program(&graph.program).unwrap();
        assert_eq!(
            normal.id.as_str(),
            Qwen4MoeWeights::Bf16.numerical_profile_id()
        );
        let explicit = profiles
            .resolve(
                &ferrum_runtime::NumericalProfileId::new(
                    Qwen4MoeWeights::Bf16.bf16_gdn_profile_id(),
                )
                .unwrap(),
            )
            .unwrap();
        let mut alternate = prepare(&hf_config()).unwrap();
        alternate.bf16_gdn_prefill = true;
        let alternate = alternate
            .decoder_with_vision(tokens, Qwen4MoeWeights::Bf16)
            .unwrap();
        explicit.validate_program(&alternate.program).unwrap();
        assert!(explicit.validate_program(&graph.program).is_err());
        assert!(normal.validate_program(&alternate.program).is_err());
    }
}
