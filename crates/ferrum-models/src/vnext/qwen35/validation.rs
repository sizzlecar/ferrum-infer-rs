//! Consistency checks for typed configurations, weight dimensions and source manifests.

use super::*;

impl Qwen35FamilyProvider {
    pub(super) fn validate_typed_config(
        &self,
        config: &Qwen35FamilyConfig,
    ) -> Result<(), VNextError> {
        let text = Self::text_config(config)?;
        if config.dense_precision == Qwen35DensePrecision::Bf16
            && (config.weight_format != FamilyWeightFormat::SafetensorsDense
                || text.is_moe()
                || config.recurrent_weight_abi != RecurrentWeightAbi::LogRateGrouped)
        {
            return Err(invalid_config(
                "dense_precision",
                "BF16 physical weights require dense non-MoE safetensors with the source recurrent ABI",
            ));
        }
        hadamard::validate(config, &text)?;
        let expected_epsilon = hf_rms_norm_epsilon(&config.hf_config)
            .map_err(|reason| invalid_config("hf_config.text_config.rms_norm_eps", reason))?;
        if config.rms_norm_epsilon != expected_epsilon {
            return Err(invalid_config(
                "rms_norm_epsilon",
                "typed epsilon differs from Hugging Face metadata",
            ));
        }
        match (config.weight_format, text.quantization.as_ref()) {
            (FamilyWeightFormat::SafetensorsDense, None)
            | (FamilyWeightFormat::GgufNative, None) => {}
            (FamilyWeightFormat::SafetensorsGptqMarlin, Some(quantization)) => {
                validate_gptq_marlin_config(quantization)?;
            }
            (FamilyWeightFormat::SafetensorsCompressedTensorsMarlin, Some(quantization)) => {
                validate_compressed_tensors_marlin_config(quantization)?;
            }
            (FamilyWeightFormat::SafetensorsBlockFp8, Some(quantization)) => {
                validate_block_fp8_config(quantization)?;
            }
            (FamilyWeightFormat::SafetensorsDense, Some(_)) => {
                return Err(invalid_config(
                    "hf_config.quantization_config",
                    "raw safetensors quantization requires the typed GPTQ source adapter",
                ));
            }
            (FamilyWeightFormat::SafetensorsGptqMarlin, None) => {
                return Err(invalid_config(
                    "hf_config.quantization_config",
                    "the GPTQ Marlin source requires explicit Hugging Face quantization metadata",
                ));
            }
            (FamilyWeightFormat::SafetensorsCompressedTensorsMarlin, None) => {
                return Err(invalid_config(
                    "hf_config.quantization_config",
                    "the compressed-tensors Marlin source requires explicit Hugging Face quantization metadata",
                ));
            }
            (FamilyWeightFormat::SafetensorsBlockFp8, None) => {
                return Err(invalid_config(
                    "hf_config.quantization_config",
                    "the block-FP8 source requires explicit Hugging Face quantization metadata",
                ));
            }
            (FamilyWeightFormat::GgufNative, Some(_)) => {
                return Err(invalid_config(
                    "hf_config.quantization_config",
                    "GGUF physical quantization must not be duplicated in Hugging Face metadata",
                ));
            }
        }
        if text.mamba_ssm_dtype != DataType::FP32 {
            return Err(invalid_config(
                "hf_config.text_config.mamba_ssm_dtype",
                "the current Qwen3.5 vNext providers require float32 temporal state",
            ));
        }
        if config.vocab_size == 0 || config.max_position_embeddings == 0 {
            return Err(invalid_config(
                "hf_config.text_config",
                "vocab_size and max_position_embeddings must be positive",
            ));
        }
        if config.metadata.template.template.is_empty()
            || !is_hf_template_source(&config.metadata.template.source_file)
            || config.metadata.special_tokens.eos_token_ids.is_empty()
            || config.weights.is_empty()
        {
            return Err(invalid_config(
                "family_package",
                "template, EOS tokens, and resolved weights must be explicit",
            ));
        }

        let mut external_names = BTreeSet::new();
        let mut logical_keys = BTreeSet::new();
        for weight in &config.weights {
            if weight.role.is_empty()
                || weight.external_name.is_empty()
                || weight.dimensions.is_empty()
                || weight.dimensions.contains(&0)
                || !logical_keys.insert((
                    weight.layer_index,
                    weight.expert_index,
                    weight.role.clone(),
                ))
            {
                return Err(invalid_config(
                    "weights",
                    "resolved tensor names, roles, and non-zero shapes must be unique",
                ));
            }
            match &weight.source_encoding {
                FamilyWeightSourceEncoding::Dense { element_type }
                    if matches!(
                        element_type,
                        ElementType::F16 | ElementType::Bf16 | ElementType::F32
                    ) =>
                {
                    if !external_names.insert(weight.external_name.clone()) {
                        return Err(invalid_config(
                            "weights",
                            format!(
                                "checkpoint tensor {:?} is referenced more than once",
                                weight.external_name
                            ),
                        ));
                    }
                }
                FamilyWeightSourceEncoding::BlockQuantized(spec) => {
                    spec.validate()?;
                    let block_width = u64::from(spec.logical_values_per_block);
                    if weight
                        .dimensions
                        .last()
                        .is_none_or(|extent| !extent.is_multiple_of(block_width))
                    {
                        return Err(invalid_config(
                            "weights.source_encoding",
                            format!(
                                "role {:?} innermost dimension is not divisible by block width {block_width}",
                                weight.role
                            ),
                        ));
                    }
                    if !external_names.insert(weight.external_name.clone()) {
                        return Err(invalid_config(
                            "weights",
                            format!(
                                "checkpoint tensor {:?} is referenced more than once",
                                weight.external_name
                            ),
                        ));
                    }
                }
                FamilyWeightSourceEncoding::Dense { element_type } => {
                    return Err(invalid_config(
                        "weights.source_encoding",
                        format!(
                            "role {:?} has non-floating dense source type {element_type:?}",
                            weight.role
                        ),
                    ));
                }
                FamilyWeightSourceEncoding::Gptq {
                    qweight,
                    scales,
                    qzeros,
                    g_idx,
                } => {
                    validate_gptq_weight_source(
                        weight,
                        qweight,
                        scales,
                        qzeros,
                        g_idx.as_ref(),
                        text.quantization.as_ref().ok_or_else(|| {
                            invalid_config(
                                "hf_config.quantization_config",
                                "GPTQ weight has no typed quantization metadata",
                            )
                        })?,
                    )?;
                    for source in [qweight, scales, qzeros].into_iter().chain(g_idx.iter()) {
                        if !external_names.insert(source.external_name.clone()) {
                            return Err(invalid_config(
                                "weights",
                                format!(
                                    "GPTQ sidecar {:?} is referenced more than once",
                                    source.external_name
                                ),
                            ));
                        }
                    }
                }
                FamilyWeightSourceEncoding::CompressedTensors {
                    weight_packed,
                    weight_scale,
                    weight_zero_point,
                    weight_shape,
                } => {
                    validate_compressed_tensors_weight_source(
                        weight,
                        weight_packed,
                        weight_scale,
                        weight_zero_point,
                        weight_shape,
                        text.quantization.as_ref().ok_or_else(|| {
                            invalid_config(
                                "hf_config.quantization_config",
                                "compressed-tensors weight has no typed quantization metadata",
                            )
                        })?,
                    )?;
                    for source in [weight_packed, weight_scale, weight_zero_point, weight_shape] {
                        if !external_names.insert(source.external_name.clone()) {
                            return Err(invalid_config(
                                "weights",
                                format!(
                                    "compressed-tensors sidecar {:?} is referenced more than once",
                                    source.external_name
                                ),
                            ));
                        }
                    }
                }
                FamilyWeightSourceEncoding::BlockFp8 { values, scale_inv } => {
                    validate_block_fp8_weight_source(
                        weight,
                        values,
                        scale_inv,
                        text.quantization.as_ref().ok_or_else(|| {
                            invalid_config(
                                "hf_config.quantization_config",
                                "block-FP8 weight has no typed quantization metadata",
                            )
                        })?,
                    )?;
                    for source in [values, scale_inv] {
                        if !external_names.insert(source.external_name.clone()) {
                            return Err(invalid_config(
                                "weights",
                                format!(
                                    "block-FP8 source {:?} is referenced more than once",
                                    source.external_name
                                ),
                            ));
                        }
                    }
                }
            }
            let expected_dimensions = expected_weight_dimensions(&text, config.vocab_size, weight)?;
            if !expected_dimensions.contains(&weight.dimensions) {
                return Err(invalid_config(
                    "weights.dimensions",
                    format!(
                        "role {:?} has dimensions {:?}, expected one of {expected_dimensions:?}",
                        weight.role, weight.dimensions,
                    ),
                ));
            }
        }

        match config.weight_format {
            FamilyWeightFormat::SafetensorsDense => {
                if config.weights.iter().any(|weight| {
                    !matches!(
                        weight.source_encoding,
                        FamilyWeightSourceEncoding::Dense { .. }
                    )
                }) {
                    return Err(invalid_config(
                        "weights.source_encoding",
                        "safetensors dense packages cannot contain block-quantized components",
                    ));
                }
                validate_safetensors_manifest(&text, config, "dense")?;
            }
            FamilyWeightFormat::SafetensorsGptqMarlin => {
                if config.weights.iter().any(|weight| {
                    matches!(
                        weight.source_encoding,
                        FamilyWeightSourceEncoding::BlockQuantized(_)
                            | FamilyWeightSourceEncoding::CompressedTensors { .. }
                            | FamilyWeightSourceEncoding::BlockFp8 { .. }
                    )
                }) {
                    return Err(invalid_config(
                        "weights.source_encoding",
                        "safetensors GPTQ packages cannot contain GGUF block components",
                    ));
                }
                validate_safetensors_manifest(&text, config, "GPTQ")?;
                validate_canonical_gptq_moe_representation(&text, config)?;
            }
            FamilyWeightFormat::SafetensorsCompressedTensorsMarlin => {
                if config.weights.iter().any(|weight| {
                    matches!(
                        weight.source_encoding,
                        FamilyWeightSourceEncoding::BlockQuantized(_)
                            | FamilyWeightSourceEncoding::Gptq { .. }
                            | FamilyWeightSourceEncoding::BlockFp8 { .. }
                    )
                }) {
                    return Err(invalid_config(
                        "weights.source_encoding",
                        "compressed-tensors packages cannot contain GPTQ or GGUF components",
                    ));
                }
                validate_safetensors_manifest(&text, config, "compressed-tensors")?;
            }
            FamilyWeightFormat::SafetensorsBlockFp8 => {
                if config.weights.iter().any(|weight| {
                    matches!(
                        weight.source_encoding,
                        FamilyWeightSourceEncoding::BlockQuantized(_)
                            | FamilyWeightSourceEncoding::Gptq { .. }
                            | FamilyWeightSourceEncoding::CompressedTensors { .. }
                    )
                }) {
                    return Err(invalid_config(
                        "weights.source_encoding",
                        "block-FP8 packages cannot contain GPTQ, compressed-tensors, or GGUF components",
                    ));
                }
                validate_block_fp8_source_completeness(
                    config,
                    validate_block_fp8_config(text.quantization.as_ref().ok_or_else(|| {
                        invalid_config(
                            "hf_config.quantization_config",
                            "the block-FP8 source requires explicit Hugging Face quantization metadata",
                        )
                    })?)?,
                )?;
                validate_safetensors_manifest(&text, config, "block-FP8")?;
            }
            FamilyWeightFormat::GgufNative => validate_gguf_manifest(&text, config)?,
        }
        Ok(())
    }
}

fn resolved_weight_keys<'a>(
    resolved: &'a [Qwen35ResolvedWeightSpec],
    layer_index: Option<u32>,
    tied_embeddings: bool,
) -> impl Iterator<Item = (Option<u32>, Option<u32>, String, String)> + 'a {
    resolved
        .iter()
        .filter(move |weight| weight.present && !(tied_embeddings && weight.role == "lm_head"))
        .map(move |weight| {
            (
                layer_index,
                weight.expert_index,
                weight.role.clone(),
                weight.name.clone(),
            )
        })
}

fn resolved_weight_keys_from_config(
    config: &Qwen35FamilyConfig,
) -> BTreeSet<(Option<u32>, Option<u32>, String, String)> {
    config
        .weights
        .iter()
        .map(|weight| {
            (
                weight.layer_index,
                weight.expert_index,
                weight.role.clone(),
                weight.external_name.clone(),
            )
        })
        .collect()
}

fn family_source_external_names(config: &Qwen35FamilyConfig) -> Vec<String> {
    config
        .weights
        .iter()
        .flat_map(|weight| match &weight.source_encoding {
            FamilyWeightSourceEncoding::Gptq {
                qweight,
                scales,
                qzeros,
                g_idx,
            } => [qweight, scales, qzeros]
                .into_iter()
                .chain(g_idx.iter())
                .map(|source| source.external_name.clone())
                .collect::<Vec<_>>(),
            FamilyWeightSourceEncoding::CompressedTensors {
                weight_packed,
                weight_scale,
                weight_zero_point,
                weight_shape,
            } => [weight_packed, weight_scale, weight_zero_point, weight_shape]
                .into_iter()
                .map(|source| source.external_name.clone())
                .collect(),
            FamilyWeightSourceEncoding::BlockFp8 { values, scale_inv } => {
                vec![
                    values.external_name.clone(),
                    scale_inv.external_name.clone(),
                ]
            }
            FamilyWeightSourceEncoding::Dense { .. }
            | FamilyWeightSourceEncoding::BlockQuantized(_) => {
                vec![weight.external_name.clone()]
            }
        })
        .collect()
}

fn validate_safetensors_manifest(
    text: &Qwen35TextConfig,
    config: &Qwen35FamilyConfig,
    label: &str,
) -> Result<(), VNextError> {
    let inventory = Qwen35WeightInventory::from_names(family_source_external_names(config));
    let resolved = inventory
        .detect_prefix_and_resolve(text)
        .map_err(|reason| invalid_config("weights", reason))?;
    let expected = resolved_weight_keys(&resolved.global_tensors, None, text.tie_word_embeddings)
        .chain(resolved.layers.iter().flat_map(|layer| {
            resolved_weight_keys(
                &layer.tensors,
                Some(layer.layer_index as u32),
                text.tie_word_embeddings,
            )
        }))
        .collect::<BTreeSet<_>>();
    let actual = resolved_weight_keys_from_config(config);
    if actual != expected {
        return Err(invalid_config(
            "weights",
            format!("resolved tensors do not exactly match the supported {label} Qwen3.5 manifest"),
        ));
    }
    Ok(())
}

fn validate_canonical_gptq_moe_representation(
    text: &Qwen35TextConfig,
    config: &Qwen35FamilyConfig,
) -> Result<(), VNextError> {
    let Some(moe) = text.moe.as_ref() else {
        return Ok(());
    };
    const CANONICAL_ROUTED_ROLES: [&str; 3] = [
        "moe_per_expert_gate_proj_qweight",
        "moe_per_expert_up_proj_qweight",
        "moe_per_expert_down_proj_qweight",
    ];
    const ALTERNATE_ROUTED_ROLES: [&str; 8] = [
        "moe_stacked_gate_proj",
        "moe_stacked_up_proj",
        "moe_stacked_down_proj",
        "moe_fused_gate_up_proj",
        "moe_fused_down_proj",
        "moe_per_expert_gate_proj",
        "moe_per_expert_up_proj",
        "moe_per_expert_down_proj",
    ];

    for layer_index in 0..text.num_hidden_layers {
        let layer_index = layer_index as u32;
        if let Some(weight) = config.weights.iter().find(|weight| {
            weight.layer_index == Some(layer_index)
                && ALTERNATE_ROUTED_ROLES.contains(&weight.role.as_str())
        }) {
            return Err(invalid_config(
                "weights",
                format!(
                    "Qwen3.5 GPTQ MoE layer {layer_index} mixes canonical per-expert qweight sources with alternate routed role {:?}",
                    weight.role
                ),
            ));
        }
        for role in CANONICAL_ROUTED_ROLES {
            let weights = required_expert_weights(config, layer_index, role, moe.num_experts)?;
            if weights.iter().any(|weight| {
                !matches!(
                    weight.source_encoding,
                    FamilyWeightSourceEncoding::Gptq { .. }
                )
            }) {
                return Err(invalid_config(
                    "weights.source_encoding",
                    format!(
                        "Qwen3.5 GPTQ MoE layer {layer_index} role {role:?} must use typed GPTQ sources for every expert"
                    ),
                ));
            }
        }
    }
    Ok(())
}

fn validate_gguf_manifest(
    text: &Qwen35TextConfig,
    config: &Qwen35FamilyConfig,
) -> Result<(), VNextError> {
    let architecture = gguf_architecture(text);
    let manifest = text
        .weight_manifest("model.language_model")
        .map_err(|reason| invalid_config("weights", reason))?;
    let mut allowed = BTreeSet::new();
    let mut required = BTreeSet::new();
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
        .filter(|(_, spec)| !(text.tie_word_embeddings && spec.role == "lm_head"))
    {
        let Some(external_name) = ferrum_to_gguf_with_arch(architecture, &spec.name) else {
            if spec.required {
                return Err(invalid_config(
                    "weights",
                    format!(
                        "GGUF has no typed name mapping for required role {:?} source {:?}",
                        spec.role, spec.name
                    ),
                ));
            }
            continue;
        };
        let key = (layer_index, None, spec.role.clone(), external_name);
        if spec.required {
            required.insert(key.clone());
        }
        allowed.insert(key);
    }
    let actual = resolved_weight_keys_from_config(config);
    if !required.is_subset(&actual) || !actual.is_subset(&allowed) {
        return Err(invalid_config(
            "weights",
            "resolved GGUF tensors do not exactly match the supported Qwen3.5 manifest",
        ));
    }
    if text.is_moe() {
        for layer_index in 0..text.num_hidden_layers {
            for role in [
                MOE_ROUTER_ROLE,
                "moe_stacked_gate_proj",
                "moe_stacked_up_proj",
                "moe_stacked_down_proj",
                "moe_shared_expert_gate",
                "moe_shared_expert_gate_proj",
                "moe_shared_expert_up_proj",
                "moe_shared_expert_down_proj",
            ] {
                required_weight(config, Some(layer_index as u32), role).map_err(|_| {
                    invalid_config(
                        "weights",
                        format!(
                            "Qwen3.5 MoE GGUF layer {layer_index} lacks canonical source role {role:?}"
                        ),
                    )
                })?;
            }
        }
    }
    Ok(())
}

fn expected_weight_dimensions(
    text: &Qwen35TextConfig,
    vocab_size: u64,
    weight: &FamilyWeight,
) -> Result<Vec<Vec<u64>>, VNextError> {
    let hidden = text.hidden_size as u64;
    let intermediate = text.dense_intermediate_size.unwrap_or_default() as u64;
    let key_total = text.linear_qk_total_dim() as u64;
    let value_total = text.linear_value_total_dim() as u64;
    let value_heads = text.linear_attention.num_value_heads as u64;
    let conv_channels = key_total
        .checked_mul(2)
        .and_then(|value| value.checked_add(value_total))
        .ok_or_else(|| invalid_config("weights.dimensions", "linear dimensions overflow"))?;
    let full_query = text.full_attention_q_proj_total_dim() as u64;
    let full_query_without_gate = text.full_attention_query_total_dim() as u64;
    let full_kv = text.full_attention_kv_total_dim() as u64;
    let moe = text.moe.as_ref();
    let experts = moe.map_or(0, |config| config.num_experts as u64);
    let routed = moe.map_or(0, |config| config.moe_intermediate_size as u64);
    let shared = moe.map_or(0, |config| config.shared_expert_intermediate_size as u64);
    let expected = match weight.role.as_str() {
        "embed_tokens" | "lm_head" => vec![vec![vocab_size, hidden]],
        "final_norm" | "input_layernorm" | "post_attention_layernorm" => {
            vec![vec![hidden]]
        }
        "linear_attn_qkv" => vec![vec![conv_channels, hidden]],
        "linear_attn_z" => vec![vec![value_total, hidden]],
        "linear_attn_a" | "linear_attn_b" => vec![vec![value_heads, hidden]],
        "linear_attn_conv" => {
            let kernel = text.linear_attention.conv_kernel_dim as u64;
            vec![vec![conv_channels, kernel], vec![conv_channels, 1, kernel]]
        }
        "linear_attn_a_log" | "linear_attn_dt_bias" => vec![vec![value_heads]],
        "linear_attn_norm" => vec![vec![text.linear_attention.value_head_dim as u64]],
        "linear_attn_out" => vec![vec![hidden, value_total]],
        "self_attn_q" => vec![vec![full_query, hidden]],
        "self_attn_k" | "self_attn_v" => vec![vec![full_kv, hidden]],
        "self_attn_o" => vec![vec![hidden, full_query_without_gate]],
        "self_attn_q_norm" | "self_attn_k_norm" => vec![vec![text.head_dim as u64]],
        "mlp_gate" | "mlp_up" => vec![vec![intermediate, hidden]],
        "mlp_down" => vec![vec![hidden, intermediate]],
        MOE_ROUTER_ROLE => vec![vec![experts, hidden]],
        "moe_stacked_gate_proj" | "moe_stacked_up_proj" => {
            vec![vec![experts, routed, hidden]]
        }
        "moe_stacked_down_proj" => vec![vec![experts, hidden, routed]],
        "moe_per_expert_gate_proj"
        | "moe_per_expert_up_proj"
        | "moe_per_expert_gate_proj_qweight"
        | "moe_per_expert_up_proj_qweight" => vec![vec![routed, hidden]],
        "moe_per_expert_down_proj" | "moe_per_expert_down_proj_qweight" => {
            vec![vec![hidden, routed]]
        }
        // HF stores the scalar shared-expert gate as `nn.Linear(H, 1)` while
        // GGUF may squeeze the leading singleton axis. The logical schema is
        // always `[1, H]`; `dense_or_reshaped_layout` handles the GGUF form.
        "moe_shared_expert_gate" => vec![vec![1, hidden], vec![hidden]],
        "moe_shared_expert_gate_proj" | "moe_shared_expert_up_proj" => {
            vec![vec![shared, hidden]]
        }
        "moe_shared_expert_down_proj" => vec![vec![hidden, shared]],
        role => {
            return Err(invalid_config(
                "weights.role",
                format!("unsupported dense Qwen3.5 weight role {role:?}"),
            ));
        }
    };
    Ok(expected)
}
