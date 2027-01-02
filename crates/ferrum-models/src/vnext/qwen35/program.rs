//! Semantic program construction for recurrent and full-attention layers.

use super::*;

impl Qwen35FamilyProvider {
    pub(super) fn build_semantic_program(
        &self,
        config: &Qwen35FamilyConfig,
        profile: &NumericalExecutionProfile,
    ) -> Result<ModelProgram, VNextError> {
        if config.gguf_hadamard.is_some()
            && profile
                .kv_storage
                .iter()
                .any(|state| state.format() != KvStorageFormat::F16)
        {
            return Err(invalid_config("numerical_profile.kv_storage", "Hadamard weight execution currently requires F16 KV; INT8 KV must be qualified as a separate combination"));
        }
        let text = Self::text_config(config)?;
        if matches!(
            profile.id.as_str(),
            F32_MASTER_GGUF_Q8_HEAD_V1_NUMERICAL_PROFILE_ID
                | F32_MASTER_Q6_HEAD_Q6_F16_MMQ_V1_NUMERICAL_PROFILE_ID
                | F32_MASTER_Q6_HEAD_Q6_F16_PREFILL_V1_NUMERICAL_PROFILE_ID
        ) && (!numerical::q6_head_eligible(config, &text)
            || profile
                .kv_storage
                .iter()
                .any(|s| s.format() != KvStorageFormat::F16)
            || numerical::profiles(&self.family_id, config)?.resolve(&profile.id)? != profile)
        {
            return Err(invalid_config(
                "numerical_profile",
                "Q6 head/body arithmetic requires its exact explicit native-Q6/F16-KV profile",
            ));
        }
        if let Some(kind) = numerical::q8act_profile_kind(profile.id.as_str()) {
            if !numerical::q8act_ffn_eligible_for(config, &text, kind)
                || profile
                    .kv_storage
                    .iter()
                    .any(|state| state.format() != KvStorageFormat::F16)
                || numerical::profiles(&self.family_id, config)?.resolve(&profile.id)? != profile
            {
                return Err(invalid_config(
                    "numerical_profile",
                    "Q8act FFN requires its exact declared dense native GGUF/F16-KV profile",
                ));
            }
        }
        if profile.id.as_str()
            == F32_MASTER_FFN_ATTENTION_Q4K_Q5K_IQ4XS_Q8ACT_G32_NUMERICAL_PROFILE_ID
            && (!numerical::q8act_attention_eligible(config, &text)
                || profile
                    .kv_storage
                    .iter()
                    .any(|state| state.format() != KvStorageFormat::F16)
                || numerical::profiles(&self.family_id, config)?.resolve(&profile.id)? != profile)
        {
            return Err(invalid_config(
                "numerical_profile",
                "Q8act attention requires its exact declared dense native GGUF/F16-KV profile",
            ));
        }
        if matches!(profile.id.as_str(), F32_MASTER_FFN_ATTENTION_Q4K_Q5K_IQ4XS_UPSTREAM_MARKER_V2_NUMERICAL_PROFILE_ID | F32_MASTER_FFN_ATTENTION_Q4K_Q5K_IQ4XS_UPSTREAM_MARKER_V2_PREFILL_NUMERICAL_PROFILE_ID | F32_MASTER_FFN_ATTENTION_Q4K_Q5K_IQ4XS_G32_MMQ_PREFILL_MARKER_V1_NUMERICAL_PROFILE_ID)
            && (!numerical::upstream_marker_v2_eligible(config, &text)
                || profile
                    .kv_storage
                    .iter()
                    .any(|state| state.format() != KvStorageFormat::F16)
                || numerical::profiles(&self.family_id, config)?.resolve(&profile.id)? != profile)
        {
            return Err(invalid_config(
                "numerical_profile",
                "upstream MarkerV2 requires its exact explicit dense native GGUF/F16-KV profile",
            ));
        }
        if matches!(profile.id.as_str(), F32_MASTER_FFN_ATTENTION_Q3K_Q4K_Q5K_IQ3S_IQ4NL_IQ4XS_UPSTREAM_MARKER_V2_PREFILL_NUMERICAL_PROFILE_ID | F32_MASTER_FFN_ATTENTION_Q3K_Q4K_Q5K_IQ3S_IQ4NL_IQ4XS_UPSTREAM_MARKER_V2_EXTRA_PREFILL_NUMERICAL_PROFILE_ID | F32_MASTER_FFN_ATTENTION_Q3K_Q4K_Q5K_IQ3S_IQ4NL_IQ4XS_UPSTREAM_MARKER_V2_EXTRA_ALL_ROWS_NUMERICAL_PROFILE_ID)
            && (!numerical::upstream_extra_marker_v2_eligible(config, &text)
                || profile.kv_storage.iter().any(|state| state.format() != KvStorageFormat::F16)
                || numerical::profiles(&self.family_id, config)?.resolve(&profile.id)? != profile)
        {
            return Err(invalid_config("numerical_profile", "upstream extra MarkerV2 requires its exact explicit dense native GGUF/F16-KV profile"));
        }
        if profile.id.as_str() == F32_MASTER_GGUF_F16_RN_FRAGMENT_M1_TO8_NUMERICAL_PROFILE_ID {
            if !numerical::gguf_rn_f16_fragment_eligible(config, &text)
                || profile
                    .kv_storage
                    .iter()
                    .any(|state| state.format() != KvStorageFormat::F16)
            {
                return Err(invalid_config("numerical_profile", "RN-F16 fragment FFN requires native non-Hadamard dense GGUF, same-format Q4K/Q5K/Q6K gate/up, eligible down, negative-rate recurrent ABI and F16 KV"));
            }
            let catalog = numerical::profiles(&self.family_id, config)?;
            if catalog.resolve(&profile.id)? != profile {
                return Err(invalid_config(
                    "numerical_profile",
                    "RN-F16 fragment profile differs from the declared family contract",
                ));
            }
        }
        let bf16_profile = matches!(
            profile.id.as_str(),
            BF16_NUMERICAL_PROFILE_ID | BF16_VISUAL_PROMPT_NUMERICAL_PROFILE_ID
        );
        if (bf16_profile || config.dense_precision == Qwen35DensePrecision::Bf16)
            && (config.dense_precision != Qwen35DensePrecision::Bf16
                || !bf16_profile
                || numerical::profiles(&self.family_id, config)?.resolve(&profile.id)? != profile)
        {
            return Err(invalid_config(
                "numerical_profile",
                "BF16 requires its exact profile and a BF16 physical family definition",
            ));
        }
        let operations = Qwen35OperationProfile::for_profile(profile)?;
        let visual_prompt = matches!(
            profile.id.as_str(),
            F16_VISUAL_PROMPT_NUMERICAL_PROFILE_ID | BF16_VISUAL_PROMPT_NUMERICAL_PROFILE_ID
        );
        if visual_prompt
            && numerical::profiles(&self.family_id, config)?.resolve(&profile.id)? != profile
        {
            return Err(invalid_config(
                "numerical_profile",
                "visual prompting requires its exact declared dense precision profile",
            ));
        }
        let mut weight_refs = Vec::with_capacity(config.weights.len());
        for weight in &config.weights {
            if is_moe_source_role(&weight.role) {
                continue;
            }
            if matches!(
                weight.role.as_str(),
                "mlp_up" | "linear_attn_z" | "linear_attn_b" | "linear_attn_a"
            ) {
                continue;
            }
            if weight.role == "mlp_gate" {
                let layer_index = weight.layer_index.ok_or_else(|| {
                    invalid_config("weights.mlp_gate", "dense gate weight has no layer")
                })?;
                let up = required_weight(config, Some(layer_index), "mlp_up")?;
                weight_refs.push(WeightReference {
                    weight_id: packed_gate_up_weight_id(layer_index)?,
                    value_id: packed_gate_up_value_id(layer_index)?,
                    tensor: tensor_spec(
                        packed_gate_up_dimensions(weight, up)?,
                        config
                            .dense_precision
                            .materialized_element_type(PACKED_GATE_UP_ROLE),
                    ),
                });
            } else if weight.role == "linear_attn_qkv" {
                let layer_index = weight.layer_index.ok_or_else(|| {
                    invalid_config(
                        "weights.linear_attn",
                        "linear-attention projection has no layer",
                    )
                })?;
                let z = required_weight(config, Some(layer_index), "linear_attn_z")?;
                let b = required_weight(config, Some(layer_index), "linear_attn_b")?;
                let a = required_weight(config, Some(layer_index), "linear_attn_a")?;
                weight_refs.push(WeightReference {
                    weight_id: packed_linear_attention_weight_id(
                        layer_index,
                        PACKED_LINEAR_ATTN_QKVZBA_ROLE,
                    )?,
                    value_id: packed_linear_attention_value_id(
                        layer_index,
                        PACKED_LINEAR_ATTN_QKVZBA_ROLE,
                    )?,
                    tensor: tensor_spec(
                        packed_linear_attention_dimensions([weight, z, b, a])?,
                        config.dense_precision.element_type(),
                    ),
                });
            } else {
                weight_refs.push(WeightReference {
                    weight_id: weight_id(weight)?,
                    value_id: weight_value_id(weight)?,
                    tensor: tensor_spec(
                        logical_weight_dimensions(weight)?,
                        config
                            .dense_precision
                            .materialized_element_type(&weight.role),
                    ),
                });
            }
        }
        if text.moe.is_some() {
            for layer_index in 0..text.num_hidden_layers {
                weight_refs.extend(moe_weight_references(&text, layer_index as u32)?);
            }
        }

        let mut nodes = Vec::with_capacity(text.num_hidden_layers * 4 + 3);
        let embedding = required_weight(config, None, "embed_tokens")?;
        let mut hidden = value_id("value.hidden.embedding")?;
        nodes.push(ProgramNode {
            id: node_id("node.embedding")?,
            operation_id: operation_id(operations.token_embedding.id)?,
            required_version: operations.token_embedding.version,
            work: ProgramNodeWorkSpec::tokens(value_id("value.input.token_ids")?, 0),
            inputs: vec![
                value_id("value.input.token_ids")?,
                weight_value_id(embedding)?,
            ],
            outputs: vec![hidden.clone()],
            attributes: BTreeMap::from([
                attribute("hidden_size", text.hidden_size as u64)?,
                attribute("vocab_size", config.vocab_size)?,
            ]),
        });

        if visual_prompt {
            let selected = value_id("value.hidden.visual")?;
            nodes.push(ProgramNode {
                id: node_id("node.visual_embedding_select")?,
                operation_id: operation_id(if bf16_profile {
                    ferrum_runtime::ROW_SELECT_BF16_OPERATION_ID
                } else {
                    ferrum_runtime::ROW_SELECT_F16_OPERATION_ID
                })?,
                required_version: ContractVersion::new(1, 0),
                work: ProgramNodeWorkSpec::tokens(hidden.clone(), 0),
                inputs: vec![
                    hidden,
                    value_id("value.input.visual_rows")?,
                    value_id("value.input.visual_replace_mask")?,
                ],
                outputs: vec![selected.clone()],
                attributes: BTreeMap::from([attribute("hidden_size", text.hidden_size as u64)?]),
            });
            hidden = selected;
        }

        let states = profile.states.clone();
        for (layer_index, layer_type) in text.layer_types.iter().copied().enumerate() {
            let attention_output = value_id(format!("value.layer.{layer_index}.attention"))?;
            let input_norm = required_weight(config, Some(layer_index as u32), "input_layernorm")?;
            let mut attention_inputs = vec![hidden.clone(), weight_value_id(input_norm)?];

            let (operation, required_version, mut attributes) = match layer_type {
                Qwen35LayerType::LinearAttention => {
                    for role in [
                        "linear_attn_conv",
                        "linear_attn_a_log",
                        "linear_attn_dt_bias",
                        "linear_attn_norm",
                        "linear_attn_out",
                    ] {
                        attention_inputs.push(weight_value_id(required_weight(
                            config,
                            Some(layer_index as u32),
                            role,
                        )?)?);
                    }
                    attention_inputs.insert(
                        2,
                        packed_linear_attention_value_id(
                            layer_index as u32,
                            PACKED_LINEAR_ATTN_QKVZBA_ROLE,
                        )?,
                    );
                    let conv_value = value_id(format!("value.state.layer.{layer_index}.conv"))?;
                    let delta_value = value_id(format!("value.state.layer.{layer_index}.delta"))?;
                    attention_inputs.extend([conv_value.clone(), delta_value.clone()]);
                    let (decay_parameterization, value_head_mapping) =
                        match config.recurrent_weight_abi {
                            RecurrentWeightAbi::LogRateGrouped => (
                                GatedDeltaDecayParameterization::LogRate,
                                GatedDeltaValueHeadMapping::GroupedByKeyHead,
                            ),
                            RecurrentWeightAbi::NegativeRateInterleaved => (
                                GatedDeltaDecayParameterization::NegativeRate,
                                GatedDeltaValueHeadMapping::InterleavedByKeyHead,
                            ),
                        };
                    (
                        operations.linear_attention.id,
                        operations.linear_attention.version,
                        BTreeMap::from([
                            attribute("key_heads", text.linear_attention.num_key_heads as u64)?,
                            attribute("value_heads", text.linear_attention.num_value_heads as u64)?,
                            attribute("key_head_dim", text.linear_attention.key_head_dim as u64)?,
                            attribute(
                                "value_head_dim",
                                text.linear_attention.value_head_dim as u64,
                            )?,
                            attribute("hidden_size", text.hidden_size as u64)?,
                            attribute(
                                "qkv_features",
                                (text.linear_qk_total_dim() * 2 + text.linear_value_total_dim())
                                    as u64,
                            )?,
                            attribute("value_features", text.linear_value_total_dim() as u64)?,
                            attribute(
                                "qkvz_features",
                                (text.linear_qk_total_dim() * 2 + text.linear_value_total_dim() * 2)
                                    as u64,
                            )?,
                            attribute(
                                "ba_features",
                                (text.linear_attention.num_value_heads * 2) as u64,
                            )?,
                            attribute(
                                "qkvzba_features",
                                (text.linear_qk_total_dim() * 2
                                    + text.linear_value_total_dim() * 2
                                    + text.linear_attention.num_value_heads * 2)
                                    as u64,
                            )?,
                            attribute("conv_kernel", text.linear_attention.conv_kernel_dim as u64)?,
                            attribute(
                                "conv_state_width",
                                text.linear_attention.conv_kernel_dim.saturating_sub(1) as u64,
                            )?,
                            attribute("epsilon", config.rms_norm_epsilon)?,
                            attribute("decay_parameterization", decay_parameterization)?,
                            attribute("value_head_mapping", value_head_mapping)?,
                        ]),
                    )
                }
                Qwen35LayerType::FullAttention => {
                    for role in [
                        "self_attn_q",
                        "self_attn_k",
                        "self_attn_v",
                        "self_attn_o",
                        "self_attn_q_norm",
                        "self_attn_k_norm",
                    ] {
                        attention_inputs.push(weight_value_id(required_weight(
                            config,
                            Some(layer_index as u32),
                            role,
                        )?)?);
                    }
                    let int8_kv = profile.kv_storage_format()?
                        == Some(KvStorageFormat::Int8PerTokenHeadF32ScaleV1);
                    let role = if int8_kv { "kv_quant" } else { "kv" };
                    attention_inputs
                        .push(value_id(format!("value.state.layer.{layer_index}.{role}"))?);
                    if int8_kv {
                        attention_inputs.push(value_id(format!(
                            "value.state.layer.{layer_index}.kv_scale"
                        ))?);
                    }
                    (
                        operations.causal_attention.id,
                        operations.causal_attention.version,
                        BTreeMap::from([
                            attribute("query_heads", text.num_attention_heads as u64)?,
                            attribute("key_value_heads", text.num_key_value_heads as u64)?,
                            attribute("head_dim", text.head_dim as u64)?,
                            attribute("hidden_size", text.hidden_size as u64)?,
                            attribute(
                                "query_features",
                                text.full_attention_query_total_dim() as u64,
                            )?,
                            attribute(
                                "query_projection_features",
                                text.full_attention_q_proj_total_dim() as u64,
                            )?,
                            attribute("kv_features", text.full_attention_kv_total_dim() as u64)?,
                            attribute("rope_dim", text.full_attention_rope_dim() as u64)?,
                            attribute("maximum_context_tokens", config.max_position_embeddings)?,
                            attribute(
                                "rope_theta",
                                canonical_positive_f64(text.rope_parameters.rope_theta)?,
                            )?,
                            attribute(
                                "rope_interleaved",
                                text.full_attention_text_rope_interleaved(),
                            )?,
                            attribute("output_gate", text.attn_output_gate)?,
                            attribute("causal", true)?,
                            attribute("epsilon", config.rms_norm_epsilon)?,
                        ]),
                    )
                }
            };
            attributes.insert(
                AttributeId::new("layer_index")?,
                SemanticValue::Unsigned(layer_index as u64),
            );
            if visual_prompt && layer_type == Qwen35LayerType::FullAttention {
                attention_inputs.extend([
                    value_id("value.input.rope_cos")?,
                    value_id("value.input.rope_sin")?,
                ]);
                attributes.insert(
                    AttributeId::new("rope_pairs")?,
                    SemanticValue::Unsigned((text.full_attention_rope_dim() / 2) as u64),
                );
                attributes.insert(
                    AttributeId::new("rope_interleaved")?,
                    SemanticValue::Bool(false),
                );
            }
            attributes.insert(
                AttributeId::new("hidden_size")?,
                SemanticValue::Unsigned(text.hidden_size as u64),
            );
            nodes.push(ProgramNode {
                id: node_id(format!("node.layer.{layer_index}.attention"))?,
                operation_id: operation_id(operation)?,
                required_version,
                work: ProgramNodeWorkSpec::tokens(hidden.clone(), 0),
                inputs: attention_inputs,
                outputs: vec![attention_output.clone()],
                attributes,
            });

            let normalized = value_id(format!("value.layer.{layer_index}.post_attention_norm"))?;
            let post_attention_norm =
                required_weight(config, Some(layer_index as u32), "post_attention_layernorm")?;
            nodes.push(ProgramNode {
                id: node_id(format!("node.layer.{layer_index}.post_attention_norm"))?,
                operation_id: operation_id(operations.post_attention_norm.id)?,
                required_version: operations.post_attention_norm.version,
                work: ProgramNodeWorkSpec::tokens(attention_output.clone(), 0),
                inputs: vec![
                    attention_output.clone(),
                    weight_value_id(post_attention_norm)?,
                ],
                outputs: vec![normalized.clone()],
                attributes: BTreeMap::from([
                    attribute("hidden_size", text.hidden_size as u64)?,
                    attribute("epsilon", config.rms_norm_epsilon)?,
                ]),
            });

            let mlp_output = value_id(format!("value.layer.{layer_index}.mlp"))?;
            let (
                feed_forward_operation,
                residual_operation,
                feed_forward_inputs,
                feed_forward_attributes,
            ) = if let Some(moe) = &text.moe {
                (
                    ROUTED_SHARED_SWIGLU_MOE_OPERATION_ID,
                    operations.moe_residual,
                    vec![
                        normalized,
                        moe_weight_value_id(layer_index as u32, MOE_ROUTER_ROLE)?,
                        moe_weight_value_id(layer_index as u32, MOE_ROUTED_GATE_UP_ROLE)?,
                        moe_weight_value_id(layer_index as u32, MOE_ROUTED_DOWN_ROLE)?,
                        moe_weight_value_id(layer_index as u32, MOE_SHARED_GATE_ROLE)?,
                        moe_weight_value_id(layer_index as u32, MOE_SHARED_GATE_UP_ROLE)?,
                        moe_weight_value_id(layer_index as u32, MOE_SHARED_DOWN_ROLE)?,
                    ],
                    BTreeMap::from([
                        attribute("hidden_size", text.hidden_size as u64)?,
                        attribute("expert_count", moe.num_experts as u64)?,
                        attribute("experts_per_token", moe.num_experts_per_tok as u64)?,
                        attribute("routed_intermediate_size", moe.moe_intermediate_size as u64)?,
                        attribute(
                            "shared_intermediate_size",
                            moe.shared_expert_intermediate_size as u64,
                        )?,
                        attribute("normalize_topk", moe.norm_topk_prob)?,
                    ]),
                )
            } else {
                let intermediate_size = text.dense_intermediate_size.ok_or_else(|| {
                    invalid_config(
                        "hf_config.text_config.intermediate_size",
                        "missing dense FFN size",
                    )
                })?;
                (
                    operations.dense_feed_forward.id,
                    operations.dense_residual,
                    vec![
                        normalized,
                        packed_gate_up_value_id(layer_index as u32)?,
                        weight_value_id(required_weight(
                            config,
                            Some(layer_index as u32),
                            "mlp_down",
                        )?)?,
                    ],
                    BTreeMap::from([
                        attribute("hidden_size", text.hidden_size as u64)?,
                        attribute("intermediate_size", intermediate_size as u64)?,
                    ]),
                )
            };
            nodes.push(ProgramNode {
                id: node_id(format!("node.layer.{layer_index}.feed_forward"))?,
                operation_id: operation_id(feed_forward_operation)?,
                required_version: if text.moe.is_some() {
                    ContractVersion::new(1, 0)
                } else {
                    operations.dense_feed_forward.version
                },
                work: ProgramNodeWorkSpec::tokens(feed_forward_inputs[0].clone(), 0),
                inputs: feed_forward_inputs,
                outputs: vec![mlp_output.clone()],
                attributes: feed_forward_attributes,
            });

            let layer_output = value_id(format!("value.layer.{layer_index}.output"))?;
            nodes.push(ProgramNode {
                id: node_id(format!("node.layer.{layer_index}.residual"))?,
                operation_id: operation_id(residual_operation.id)?,
                required_version: residual_operation.version,
                work: ProgramNodeWorkSpec::tokens(attention_output.clone(), 0),
                inputs: vec![attention_output, mlp_output],
                outputs: vec![layer_output.clone()],
                attributes: BTreeMap::from([attribute("hidden_size", text.hidden_size as u64)?]),
            });
            hidden = layer_output;
        }

        let final_norm = required_weight(config, None, "final_norm")?;
        let projection = config
            .weights
            .iter()
            .find(|weight| weight.layer_index.is_none() && weight.role == "lm_head")
            .unwrap_or(embedding);
        let final_hidden = value_id("value.output.final_hidden")?;
        nodes.push(ProgramNode {
            id: node_id("node.final_norm")?,
            operation_id: operation_id(operations.final_norm.id)?,
            required_version: operations.final_norm.version,
            work: ProgramNodeWorkSpec::tokens(hidden.clone(), 0),
            inputs: vec![hidden, weight_value_id(final_norm)?],
            outputs: vec![final_hidden.clone()],
            attributes: BTreeMap::from([
                attribute("hidden_size", text.hidden_size as u64)?,
                attribute("epsilon", config.rms_norm_epsilon)?,
            ]),
        });
        let logits = value_id("value.output.logits")?;
        nodes.push(ProgramNode {
            id: node_id("node.logits")?,
            operation_id: operation_id(operations.logits.id)?,
            required_version: operations.logits.version,
            work: ProgramNodeWorkSpec::tokens(final_hidden.clone(), 0),
            inputs: vec![final_hidden, weight_value_id(projection)?],
            outputs: vec![logits.clone()],
            attributes: BTreeMap::from([
                attribute("hidden_size", text.hidden_size as u64)?,
                attribute("out_features", config.vocab_size)?,
            ]),
        });
        let greedy_mask = value_id("value.input.greedy_token_mask")?;
        let greedy_repetition_token_ids = value_id("value.input.greedy_repetition_token_ids")?;
        let greedy_repetition_offsets = value_id("value.input.greedy_repetition_offsets")?;
        let greedy_repetition_penalty = value_id("value.input.greedy_repetition_penalty")?;
        let greedy_token = value_id("value.output.greedy_token")?;
        nodes.push(ProgramNode {
            id: node_id("node.greedy_token")?,
            operation_id: operation_id(operations.argmax.id)?,
            required_version: operations.argmax.version,
            work: ProgramNodeWorkSpec::Fixed,
            inputs: vec![
                logits.clone(),
                greedy_mask.clone(),
                greedy_repetition_token_ids.clone(),
                greedy_repetition_offsets.clone(),
                greedy_repetition_penalty.clone(),
            ],
            outputs: vec![greedy_token.clone()],
            attributes: BTreeMap::from([attribute("vocab_size", config.vocab_size)?]),
        });

        let visual_inputs = if visual_prompt {
            [
                "value.input.visual_rows",
                "value.input.visual_replace_mask",
                "value.input.rope_cos",
                "value.input.rope_sin",
            ]
            .into_iter()
            .map(value_id)
            .collect::<Result<Vec<_>, _>>()?
        } else {
            Vec::new()
        };
        let checkpoint_inputs = ProgramCheckpointInputs::new(
            value_id("value.input.token_ids")?,
            visual_inputs.iter().cloned().collect(),
        )?
        .with_output_only_inputs(BTreeSet::from([
            greedy_mask.clone(),
            greedy_repetition_token_ids.clone(),
            greedy_repetition_offsets.clone(),
            greedy_repetition_penalty.clone(),
        ]))?;
        let mut program_inputs = vec![
            value_id("value.input.token_ids")?,
            greedy_mask,
            greedy_repetition_token_ids,
            greedy_repetition_offsets,
            greedy_repetition_penalty,
        ];
        program_inputs.extend(visual_inputs);
        ModelProgram::new(
            self.family_id.clone(),
            program_inputs,
            vec![ProgramBlock {
                id: "block.decoder".to_owned(),
                nodes,
            }],
            states,
            weight_refs,
            vec![logits, greedy_token],
        )?
        .with_checkpoint_inputs(checkpoint_inputs)
    }
}
