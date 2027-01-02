//! Typed model configurations and helpers for inspecting quantized weights.

use super::*;

fn test_weight_dimensions(
    text: &Qwen35TextConfig,
    vocab_size: u64,
    weight: &FamilyWeight,
) -> Vec<u64> {
    let hidden = text.hidden_size as u64;
    let qk = text.linear_qk_total_dim() as u64;
    let value = text.linear_value_total_dim() as u64;
    let qkv = qk * 2 + value;
    let full_query = text.full_attention_query_total_dim() as u64;
    let full_query_projection = text.full_attention_q_proj_total_dim() as u64;
    let full_kv = text.full_attention_kv_total_dim() as u64;
    match weight.role.as_str() {
        "embed_tokens" | "lm_head" => vec![vocab_size, hidden],
        "final_norm" | "input_layernorm" | "post_attention_layernorm" => vec![hidden],
        "mlp_gate" | "mlp_up" => vec![
            text.dense_intermediate_size
                .expect("dense Qwen3.5 test config has intermediate_size") as u64,
            hidden,
        ],
        "mlp_down" => vec![
            hidden,
            text.dense_intermediate_size
                .expect("dense Qwen3.5 test config has intermediate_size") as u64,
        ],
        "linear_attn_qkv" => vec![qkv, hidden],
        "linear_attn_z" => vec![value, hidden],
        "linear_attn_a" | "linear_attn_b" => {
            vec![text.linear_attention.num_value_heads as u64, hidden]
        }
        "linear_attn_conv" => {
            vec![qkv, 1, text.linear_attention.conv_kernel_dim as u64]
        }
        "linear_attn_a_log" | "linear_attn_dt_bias" => {
            vec![text.linear_attention.num_value_heads as u64]
        }
        "linear_attn_norm" => vec![text.linear_attention.value_head_dim as u64],
        "linear_attn_out" => vec![hidden, value],
        "self_attn_q" => vec![full_query_projection, hidden],
        "self_attn_k" | "self_attn_v" => vec![full_kv, hidden],
        "self_attn_o" => vec![hidden, full_query],
        "self_attn_q_norm" | "self_attn_k_norm" => vec![text.head_dim as u64],
        MOE_ROUTER_ROLE => vec![text.moe.as_ref().unwrap().num_experts as u64, hidden],
        "moe_stacked_gate_proj" | "moe_stacked_up_proj" => vec![
            text.moe.as_ref().unwrap().num_experts as u64,
            text.moe.as_ref().unwrap().moe_intermediate_size as u64,
            hidden,
        ],
        "moe_stacked_down_proj" => vec![
            text.moe.as_ref().unwrap().num_experts as u64,
            hidden,
            text.moe.as_ref().unwrap().moe_intermediate_size as u64,
        ],
        "moe_per_expert_gate_proj_qweight" | "moe_per_expert_up_proj_qweight" => vec![
            text.moe.as_ref().unwrap().moe_intermediate_size as u64,
            hidden,
        ],
        "moe_per_expert_down_proj_qweight" => vec![
            hidden,
            text.moe.as_ref().unwrap().moe_intermediate_size as u64,
        ],
        "moe_shared_expert_gate" => vec![1, hidden],
        "moe_shared_expert_gate_proj" | "moe_shared_expert_up_proj" => vec![
            text.moe.as_ref().unwrap().shared_expert_intermediate_size as u64,
            hidden,
        ],
        "moe_shared_expert_down_proj" => vec![
            hidden,
            text.moe.as_ref().unwrap().shared_expert_intermediate_size as u64,
        ],
        role => panic!("test has no dimensions for Qwen3.5 role {role:?}"),
    }
}

pub(super) fn test_config() -> Qwen35FamilyConfig {
    let hf_config = serde_json::json!({
        "model_type": "qwen3_5",
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 16,
            "num_hidden_layers": 4,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention"
            ],
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 4,
            "linear_value_head_dim": 4,
            "linear_conv_kernel_dim": 4,
            "mamba_ssm_dtype": "float32",
            "head_dim": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "intermediate_size": 32,
            "tie_word_embeddings": true,
            "vocab_size": 32,
            "max_position_embeddings": 128
        }
    });
    let text = Qwen35TextConfig::from_hf_config_value(&hf_config).unwrap();
    let manifest = text.weight_manifest("model").unwrap();
    let mut weights = Vec::new();
    for spec in manifest.global_tensors.iter().filter(|spec| spec.required) {
        let mut weight = FamilyWeight {
            layer_index: None,
            expert_index: None,
            role: spec.role.clone(),
            external_name: spec.name.clone(),
            dimensions: vec![1],
            source_encoding: FamilyWeightSourceEncoding::Dense {
                element_type: ElementType::F32,
            },
        };
        weight.dimensions = test_weight_dimensions(&text, 32, &weight);
        weights.push(weight);
    }
    for layer in &manifest.layers {
        for spec in layer.tensors.iter().filter(|spec| spec.required) {
            let mut weight = FamilyWeight {
                layer_index: Some(layer.layer_index as u32),
                expert_index: None,
                role: spec.role.clone(),
                external_name: spec.name.clone(),
                dimensions: vec![1],
                source_encoding: FamilyWeightSourceEncoding::Dense {
                    element_type: ElementType::F32,
                },
            };
            weight.dimensions = test_weight_dimensions(&text, 32, &weight);
            weights.push(weight);
        }
    }
    weights.sort_by(|left, right| {
        (left.layer_index, left.role.as_str()).cmp(&(right.layer_index, right.role.as_str()))
    });
    let tokenizer_config = br#"{
            "chat_template": "{{ messages }}",
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 0
        }"#;
    Qwen35FamilyConfig {
        metadata: parse_hf_model_semantic_metadata(&hf_config, tokenizer_config, None, None)
            .unwrap(),
        hf_config,
        vocab_size: 32,
        max_position_embeddings: 128,
        rms_norm_epsilon: CanonicalRational::new(1, 1_000_000).unwrap(),
        weight_format: FamilyWeightFormat::SafetensorsDense,
        dense_precision: Qwen35DensePrecision::F16,
        recurrent_weight_abi: RecurrentWeightAbi::LogRateGrouped,
        gguf_hadamard: None,
        weights,
    }
}

pub(super) fn test_block_fp8_config() -> Qwen35FamilyConfig {
    let mut config = test_config();
    config.hf_config["quantization_config"] = serde_json::json!({
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "modules_to_not_convert": [
            "model.embed_tokens",
            "lm_head",
            "model.layers.0.input_layernorm"
        ],
        "quant_method": "fp8",
        "weight_block_size": [128, 128]
    });
    for weight in &mut config.weights {
        if !matches!(
            weight.role.as_str(),
            "linear_attn_qkv"
                | "linear_attn_z"
                | "linear_attn_out"
                | "self_attn_q"
                | "self_attn_k"
                | "self_attn_v"
                | "self_attn_o"
                | "mlp_gate"
                | "mlp_up"
                | "mlp_down"
        ) {
            continue;
        }
        let scale_name = format!(
            "{}.weight_scale_inv",
            weight
                .external_name
                .strip_suffix(".weight")
                .expect("test linear source ends with .weight")
        );
        let [n, k] = weight.dimensions.as_slice() else {
            panic!("test block-FP8 source must be a matrix")
        };
        weight.source_encoding = FamilyWeightSourceEncoding::BlockFp8 {
            values: FamilyBlockFp8Tensor {
                external_name: weight.external_name.clone(),
                dimensions: weight.dimensions.clone(),
                dtype: FamilyBlockFp8Dtype::F8E4m3,
            },
            scale_inv: FamilyBlockFp8Tensor {
                external_name: scale_name,
                dimensions: vec![n.div_ceil(128), k.div_ceil(128)],
                dtype: FamilyBlockFp8Dtype::Bf16,
            },
        };
    }
    synchronize_test_block_fp8_exclusions(&mut config);
    config.weight_format = FamilyWeightFormat::SafetensorsBlockFp8;
    config
}

pub(super) fn test_official_marlin_block_fp8_config() -> Qwen35FamilyConfig {
    let hf_config: Value = serde_json::from_slice(QWEN38_FP8_CONFIG).unwrap();
    let text = Qwen35TextConfig::from_hf_config_value(&hf_config).unwrap();
    let vocab_size = hf_config["text_config"]["vocab_size"].as_u64().unwrap();
    let max_position_embeddings = hf_config["text_config"]["max_position_embeddings"]
        .as_u64()
        .unwrap();
    let manifest = text.weight_manifest("model.language_model").unwrap();
    let mut weights = Vec::new();
    for (layer_index, spec) in manifest
        .global_tensors
        .iter()
        .map(|spec| (None, spec))
        .chain(manifest.layers.iter().flat_map(|layer| {
            layer
                .tensors
                .iter()
                .map(move |spec| (Some(layer.layer_index as u32), spec))
        }))
        .filter(|(_, spec)| spec.required)
    {
        let mut weight = FamilyWeight {
            layer_index,
            expert_index: None,
            role: spec.role.clone(),
            external_name: spec.name.clone(),
            dimensions: vec![1],
            source_encoding: FamilyWeightSourceEncoding::Dense {
                element_type: ElementType::F16,
            },
        };
        weight.dimensions = test_weight_dimensions(&text, vocab_size, &weight);
        if matches!(
            weight.role.as_str(),
            "linear_attn_qkv"
                | "linear_attn_z"
                | "linear_attn_out"
                | "self_attn_q"
                | "self_attn_k"
                | "self_attn_v"
                | "self_attn_o"
                | "mlp_gate"
                | "mlp_up"
                | "mlp_down"
        ) {
            let [n, k] = weight.dimensions.as_slice() else {
                panic!("official block-FP8 projection must be a matrix")
            };
            let scale_name = format!(
                "{}.weight_scale_inv",
                weight.external_name.strip_suffix(".weight").unwrap()
            );
            weight.source_encoding = FamilyWeightSourceEncoding::BlockFp8 {
                values: FamilyBlockFp8Tensor {
                    external_name: weight.external_name.clone(),
                    dimensions: weight.dimensions.clone(),
                    dtype: FamilyBlockFp8Dtype::F8E4m3,
                },
                scale_inv: FamilyBlockFp8Tensor {
                    external_name: scale_name,
                    dimensions: vec![n.div_ceil(128), k.div_ceil(128)],
                    dtype: FamilyBlockFp8Dtype::Bf16,
                },
            };
        }
        weights.push(weight);
    }
    weights.sort_by(|left, right| {
        (left.layer_index, left.role.as_str()).cmp(&(right.layer_index, right.role.as_str()))
    });
    let tokenizer_config = br#"{
            "chat_template": "{{ messages }}",
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 0
        }"#;
    let mut config = Qwen35FamilyConfig {
        metadata: parse_hf_model_semantic_metadata(&hf_config, tokenizer_config, None, None)
            .unwrap(),
        hf_config,
        vocab_size,
        max_position_embeddings,
        rms_norm_epsilon: CanonicalRational::new(1, 1_000_000).unwrap(),
        weight_format: FamilyWeightFormat::SafetensorsBlockFp8,
        dense_precision: Qwen35DensePrecision::F16,
        recurrent_weight_abi: RecurrentWeightAbi::LogRateGrouped,
        gguf_hadamard: None,
        weights,
    };
    synchronize_test_block_fp8_exclusions(&mut config);
    config
}

pub(super) fn synchronize_test_block_fp8_exclusions(config: &mut Qwen35FamilyConfig) {
    let dense_projection_modules = config
        .weights
        .iter()
        .filter(|weight| {
            BLOCK_FP8_ELIGIBLE_PROJECTION_ROLES.contains(&weight.role.as_str())
                && matches!(
                    weight.source_encoding,
                    FamilyWeightSourceEncoding::Dense { .. }
                )
        })
        .map(|weight| {
            weight
                .external_name
                .strip_suffix(".weight")
                .expect("test projection source ends with .weight")
                .to_owned()
        })
        .collect::<Vec<_>>();
    let modules = config.hf_config["quantization_config"]["modules_to_not_convert"]
        .as_array_mut()
        .expect("test block-FP8 recipe has typed exclusions");
    for module in dense_projection_modules {
        if !modules.iter().any(|value| value.as_str() == Some(&module)) {
            modules.push(Value::String(module));
        }
    }
}

pub(super) fn collect_block_fp8_source_pairs(
    layout: &PhysicalWeightLayout,
    pairs: &mut Vec<(WeightId, WeightId)>,
) {
    match layout {
        PhysicalWeightLayout::QuantizedBlockGrid {
            packed_values,
            scales,
            ..
        } => pairs.push((
            packed_values.component_id.clone(),
            scales.component_id.clone(),
        )),
        PhysicalWeightLayout::Composite { parts } => {
            for part in parts {
                collect_block_fp8_source_pairs(&part.layout, pairs);
            }
        }
        PhysicalWeightLayout::Hadamard { values, .. }
        | PhysicalWeightLayout::AxisReshapePermutation { values, .. }
        | PhysicalWeightLayout::Indexed { values, .. } => {
            collect_block_fp8_source_pairs(values, pairs);
        }
        PhysicalWeightLayout::ExpertStack { experts, .. } => {
            for expert in experts {
                collect_block_fp8_source_pairs(expert, pairs);
            }
        }
        // Raw component operands are not complete block-FP8 projections.
        PhysicalWeightLayout::PhysicalComponent(_)
        | PhysicalWeightLayout::Dense { .. }
        | PhysicalWeightLayout::Stored { .. }
        | PhysicalWeightLayout::Quantized { .. }
        | PhysicalWeightLayout::QuantizedTensor { .. }
        | PhysicalWeightLayout::RnF16DenseAndFragmentV1 { .. }
        | PhysicalWeightLayout::BlockQuantized { .. } => {}
    }
}

pub(super) fn collect_marlin_fp8_execution_leaves(
    layout: &PhysicalWeightLayout,
    leaves: &mut Vec<(WeightId, WeightId, u32)>,
    block_grid_count: &mut usize,
) {
    match layout {
        PhysicalWeightLayout::Quantized {
            packed_values,
            scales,
            group_axis,
            ..
        } => leaves.push((
            packed_values.component_id.clone(),
            scales.component_id.clone(),
            *group_axis,
        )),
        PhysicalWeightLayout::QuantizedBlockGrid { .. } => *block_grid_count += 1,
        PhysicalWeightLayout::Composite { parts } => {
            for part in parts {
                collect_marlin_fp8_execution_leaves(&part.layout, leaves, block_grid_count);
            }
        }
        PhysicalWeightLayout::Hadamard { values, .. }
        | PhysicalWeightLayout::AxisReshapePermutation { values, .. }
        | PhysicalWeightLayout::Indexed { values, .. } => {
            collect_marlin_fp8_execution_leaves(values, leaves, block_grid_count);
        }
        PhysicalWeightLayout::ExpertStack { experts, .. } => {
            for expert in experts {
                collect_marlin_fp8_execution_leaves(expert, leaves, block_grid_count);
            }
        }
        // Raw component operands are not Marlin numerical matrix leaves.
        PhysicalWeightLayout::PhysicalComponent(_)
        | PhysicalWeightLayout::Dense { .. }
        | PhysicalWeightLayout::Stored { .. }
        | PhysicalWeightLayout::QuantizedTensor { .. }
        | PhysicalWeightLayout::RnF16DenseAndFragmentV1 { .. }
        | PhysicalWeightLayout::BlockQuantized { .. } => {}
    }
}

pub(in crate::vnext::qwen35) fn test_dense_gguf_config() -> Qwen35FamilyConfig {
    let mut config = test_config();
    for weight in &mut config.weights {
        weight.external_name = ferrum_to_gguf_with_arch("qwen35", &weight.external_name).unwrap();
        weight.source_encoding = FamilyWeightSourceEncoding::Dense {
            element_type: ElementType::F16,
        };
    }
    config.weight_format = FamilyWeightFormat::GgufNative;
    config.recurrent_weight_abi = RecurrentWeightAbi::NegativeRateInterleaved;
    config
}

pub(super) fn test_moe_gguf_config() -> Qwen35FamilyConfig {
    let hf_config = serde_json::json!({
        "model_type": "qwen3_5_moe",
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": 16,
            "num_hidden_layers": 4,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention"
            ],
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 4,
            "linear_value_head_dim": 4,
            "linear_conv_kernel_dim": 4,
            "mamba_ssm_dtype": "float32",
            "head_dim": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 8,
            "shared_expert_intermediate_size": 12,
            "norm_topk_prob": true,
            "tie_word_embeddings": true,
            "vocab_size": 32,
            "max_position_embeddings": 128
        }
    });
    let text = Qwen35TextConfig::from_hf_config_value(&hf_config).unwrap();
    let manifest = text.weight_manifest("model.language_model").unwrap();
    let include = |spec: &&Qwen35WeightSpec| {
        spec.required
            || matches!(
                spec.role.as_str(),
                "moe_stacked_gate_proj" | "moe_stacked_up_proj" | "moe_stacked_down_proj"
            )
    };
    let mut weights = Vec::new();
    for spec in manifest.global_tensors.iter().filter(include) {
        let external_name = ferrum_to_gguf_with_arch("qwen35moe", &spec.name).unwrap();
        let mut weight = FamilyWeight {
            layer_index: None,
            expert_index: None,
            role: spec.role.clone(),
            external_name,
            dimensions: vec![1],
            source_encoding: FamilyWeightSourceEncoding::Dense {
                element_type: ElementType::F16,
            },
        };
        weight.dimensions = test_weight_dimensions(&text, 32, &weight);
        weights.push(weight);
    }
    for layer in &manifest.layers {
        for spec in layer.tensors.iter().filter(include) {
            let external_name = ferrum_to_gguf_with_arch("qwen35moe", &spec.name).unwrap();
            let mut weight = FamilyWeight {
                layer_index: Some(layer.layer_index as u32),
                expert_index: None,
                role: spec.role.clone(),
                external_name,
                dimensions: vec![1],
                source_encoding: FamilyWeightSourceEncoding::Dense {
                    element_type: ElementType::F16,
                },
            };
            weight.dimensions = test_weight_dimensions(&text, 32, &weight);
            weights.push(weight);
        }
    }
    weights.sort_by(|left, right| {
        (left.layer_index, left.role.as_str()).cmp(&(right.layer_index, right.role.as_str()))
    });
    let tokenizer_config = br#"{
            "chat_template": "{{ messages }}",
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 0
        }"#;
    Qwen35FamilyConfig {
        metadata: parse_hf_model_semantic_metadata(&hf_config, tokenizer_config, None, None)
            .unwrap(),
        hf_config,
        vocab_size: 32,
        max_position_embeddings: 128,
        rms_norm_epsilon: CanonicalRational::new(1, 1_000_000).unwrap(),
        weight_format: FamilyWeightFormat::GgufNative,
        dense_precision: Qwen35DensePrecision::F16,
        recurrent_weight_abi: RecurrentWeightAbi::NegativeRateInterleaved,
        gguf_hadamard: None,
        weights,
    }
}

pub(super) fn test_moe_gptq_config() -> Qwen35FamilyConfig {
    let mut config = test_moe_gguf_config();
    let text_config = config
        .hf_config
        .get_mut("text_config")
        .and_then(Value::as_object_mut)
        .unwrap();
    text_config.insert("num_experts".to_owned(), Value::from(12));
    text_config.insert("moe_intermediate_size".to_owned(), Value::from(16));
    text_config.insert(
        "shared_expert_intermediate_size".to_owned(),
        Value::from(16),
    );
    text_config.insert(
        "quantization_config".to_owned(),
        serde_json::json!({
            "quant_method": "gptq",
            "bits": 4,
            "group_size": 16,
            "desc_act": false,
            "sym": true
        }),
    );
    let text = Qwen35TextConfig::from_hf_config_value(&config.hf_config).unwrap();
    let manifest = text.weight_manifest("model.language_model").unwrap();
    let mut weights = Vec::new();
    for (layer_index, spec) in manifest
        .global_tensors
        .iter()
        .map(|spec| (None, spec))
        .chain(manifest.layers.iter().flat_map(|layer| {
            layer
                .tensors
                .iter()
                .map(move |spec| (Some(layer.layer_index as u32), spec))
        }))
        .filter(|(_, spec)| spec.required)
    {
        let mut weight = FamilyWeight {
            layer_index,
            expert_index: None,
            role: spec.role.clone(),
            external_name: spec.name.clone(),
            dimensions: vec![1],
            source_encoding: FamilyWeightSourceEncoding::Dense {
                element_type: ElementType::F16,
            },
        };
        weight.dimensions = test_weight_dimensions(&text, 32, &weight);
        weights.push(weight);
    }
    for layer in &manifest.layers {
        for spec in layer.tensors.iter().filter(|spec| {
            matches!(
                spec.role.as_str(),
                "moe_per_expert_gate_proj_qweight"
                    | "moe_per_expert_up_proj_qweight"
                    | "moe_per_expert_down_proj_qweight"
            )
        }) {
            for expert in 0..text.moe.as_ref().unwrap().num_experts {
                let external_name = spec.name.replace('*', &expert.to_string());
                let mut weight = FamilyWeight {
                    layer_index: Some(layer.layer_index as u32),
                    expert_index: Some(expert as u32),
                    role: spec.role.clone(),
                    external_name: external_name.clone(),
                    dimensions: vec![1],
                    source_encoding: FamilyWeightSourceEncoding::Dense {
                        element_type: ElementType::F16,
                    },
                };
                weight.dimensions = test_weight_dimensions(&text, 32, &weight);
                let [n, k] = weight.dimensions.as_slice() else {
                    panic!("test GPTQ expert source must be a matrix")
                };
                let stem = external_name.strip_suffix(".qweight").unwrap();
                weight.source_encoding = FamilyWeightSourceEncoding::Gptq {
                    qweight: FamilyGptqTensor {
                        external_name: external_name.clone(),
                        dimensions: vec![k / 8, *n],
                        element_type: ElementType::I32,
                    },
                    scales: FamilyGptqTensor {
                        external_name: format!("{stem}.scales"),
                        dimensions: vec![k / 16, *n],
                        element_type: ElementType::F16,
                    },
                    qzeros: FamilyGptqTensor {
                        external_name: format!("{stem}.qzeros"),
                        dimensions: vec![k / 16, n / 8],
                        element_type: ElementType::I32,
                    },
                    g_idx: Some(FamilyGptqTensor {
                        external_name: format!("{stem}.g_idx"),
                        dimensions: vec![*k],
                        element_type: ElementType::I32,
                    }),
                };
                weights.push(weight);
            }
        }
    }
    weights.sort_by(|left, right| {
        (left.layer_index, left.role.as_str(), left.expert_index).cmp(&(
            right.layer_index,
            right.role.as_str(),
            right.expert_index,
        ))
    });
    config.metadata = parse_hf_model_semantic_metadata(
        &config.hf_config,
        br#"{
                "chat_template": "{{ messages }}",
                "bos_token_id": 1,
                "eos_token_id": 2,
                "pad_token_id": 0
            }"#,
        None,
        None,
    )
    .unwrap();
    config.weight_format = FamilyWeightFormat::SafetensorsGptqMarlin;
    config.recurrent_weight_abi = RecurrentWeightAbi::LogRateGrouped;
    config.weights = weights;
    config
}

pub(super) fn test_moe_block_fp8_config() -> Qwen35FamilyConfig {
    let mut config = test_moe_gptq_config();
    config.hf_config["text_config"]["quantization_config"] = serde_json::json!({
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "modules_to_not_convert": ["model.language_model.embed_tokens"],
        "quant_method": "fp8",
        "weight_block_size": [128, 128]
    });
    for weight in &mut config.weights {
        weight.role = match weight.role.as_str() {
            "moe_per_expert_gate_proj_qweight" => "moe_per_expert_gate_proj".to_owned(),
            "moe_per_expert_up_proj_qweight" => "moe_per_expert_up_proj".to_owned(),
            "moe_per_expert_down_proj_qweight" => "moe_per_expert_down_proj".to_owned(),
            _ => weight.role.clone(),
        };
        if weight.external_name.ends_with(".qweight") {
            weight.external_name = format!(
                "{}.weight",
                weight.external_name.strip_suffix(".qweight").unwrap()
            );
        }
        if !BLOCK_FP8_ELIGIBLE_PROJECTION_ROLES.contains(&weight.role.as_str()) {
            continue;
        }
        let [n, k] = weight.dimensions.as_slice() else {
            panic!("test block-FP8 MoE projection must be a matrix")
        };
        let scale_name = format!(
            "{}.weight_scale_inv",
            weight.external_name.strip_suffix(".weight").unwrap()
        );
        weight.source_encoding = FamilyWeightSourceEncoding::BlockFp8 {
            values: FamilyBlockFp8Tensor {
                external_name: weight.external_name.clone(),
                dimensions: weight.dimensions.clone(),
                dtype: FamilyBlockFp8Dtype::F8E4m3,
            },
            scale_inv: FamilyBlockFp8Tensor {
                external_name: scale_name,
                dimensions: vec![n.div_ceil(128), k.div_ceil(128)],
                dtype: FamilyBlockFp8Dtype::Bf16,
            },
        };
    }
    config.weights.sort_by(|left, right| {
        (left.layer_index, left.role.as_str(), left.expert_index).cmp(&(
            right.layer_index,
            right.role.as_str(),
            right.expert_index,
        ))
    });
    config.weight_format = FamilyWeightFormat::SafetensorsBlockFp8;
    config
}
