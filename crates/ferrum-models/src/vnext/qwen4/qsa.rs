use super::*;

impl EdgeBuilder {
    fn append_mrope(
        &self,
        config: &Qwen4DecoderConfig,
        inputs: &mut Vec<ProgramValueId>,
        attrs: &mut BTreeMap<AttributeId, SemanticValue>,
    ) -> std::result::Result<(), VNextError> {
        if let Some(offsets) = &self.mrope_offsets {
            inputs.push(offsets.clone());
            let [_, height, width] = config.mrope_section();
            for (name, n) in [("mrope_height_pairs", height), ("mrope_width_pairs", width)] {
                attrs.insert(AttributeId::new(name)?, SemanticValue::Unsigned(n));
            }
        }
        Ok(())
    }
    /// When all complete groups fit the indexer budget, their ranking cannot
    /// exclude a single causal key. The admitted limit includes decode history.
    pub(super) fn qsa(
        &mut self,
        config: &Qwen4DecoderConfig,
        layer: usize,
        streams: ProgramValueId,
        output: ProgramValueId,
        context: u64,
    ) -> std::result::Result<(), VNextError> {
        let t = &config.text;
        if context == 0 || context > t.max_position_embeddings {
            return Err(VNextError::InvalidExecutionPlan {
                reason: "QSA context exceeds the model position range".into(),
            });
        }
        let width = |a: u64, b: u64| {
            a.checked_mul(b)
                .ok_or_else(|| VNextError::InvalidExecutionPlan {
                    reason: "QSA projection width overflows".into(),
                })
        };
        let q = width(t.num_attention_heads, t.head_dim)?;
        let q_gate = width(q, 2)?;
        let kv = width(t.num_key_value_heads, t.head_dim)?;
        let prefix = format!("model.language_model.layers.{layer}");
        let mixed = value(&format!("layer.{layer}.attention.input"))?;
        let inject = value(&format!("layer.{layer}.attention.gate"))?;
        self.mix(
            config,
            &format!("{prefix}.attn_hyper_connection"),
            HyperConnectionOp::Mix,
            streams.clone(),
            vec![mixed.clone(), inject.clone()],
        )?;
        let mut inputs = vec![mixed.clone()];
        let prefix = format!("{prefix}.self_attn");
        for (name, shape) in [
            ("q_proj", vec![q_gate, t.hidden_size]),
            ("k_proj", vec![kv, t.hidden_size]),
            ("v_proj", vec![kv, t.hidden_size]),
            ("o_proj", vec![t.hidden_size, q]),
            ("q_norm", vec![t.head_dim]),
            ("k_norm", vec![t.head_dim]),
        ] {
            inputs.push(self.weight(&format!("{prefix}.{name}.weight"), shape)?);
        }
        // BF16 and F16 KV have identical element width.
        let mut state = crate::vnext::numerical::kv_state(
            layer as u64,
            t.num_key_value_heads,
            t.head_dim,
            context,
        )?;
        state.tensor.element_type = ElementType::Bf16;
        inputs.push(state.value_id.clone());
        self.states.push(state);

        let mut attrs = BTreeMap::new();
        for (name, v) in [
            ("hidden_size", t.hidden_size),
            ("query_heads", t.num_attention_heads),
            ("key_value_heads", t.num_key_value_heads),
            ("head_dim", t.head_dim),
            ("query_features", q),
            ("query_projection_features", q_gate),
            ("kv_features", kv),
            ("rope_dim", config.rotary_width),
            ("maximum_context_tokens", context),
            ("indexer_budget", t.indexer_budget),
            ("layer_index", layer as u64),
        ] {
            attrs.insert(AttributeId::new(name)?, SemanticValue::Unsigned(v));
        }
        for (name, v) in [
            ("rope_interleaved", false),
            ("output_gate", true),
            ("causal", true),
        ] {
            attrs.insert(AttributeId::new(name)?, SemanticValue::Bool(v));
        }
        attrs.insert(
            AttributeId::new("rope_theta")?,
            SemanticValue::Rational(config.rope_theta),
        );
        attrs.insert(
            AttributeId::new("epsilon")?,
            SemanticValue::Rational(config.epsilon),
        );
        let operation = if context > t.indexer_budget {
            let mask = self.qsa_index(config, layer, mixed, &prefix, context)?;
            inputs.push(mask);
            attrs.insert(
                AttributeId::new("indexer_compress_ratio")?,
                SemanticValue::Unsigned(t.indexer_compress_ratio),
            );
            attrs.insert(
                AttributeId::new("indexer_mask_words")?,
                SemanticValue::Unsigned(context.div_ceil(t.indexer_compress_ratio).div_ceil(32)),
            );
            QSA_INDEXED_BF16_OPERATION_ID
        } else {
            QSA_WITHIN_BUDGET_BF16_OPERATION_ID
        };
        self.append_mrope(config, &mut inputs, &mut attrs)?;
        let operation = if self.mrope_offsets.is_some() {
            if context > t.indexer_budget {
                QsaMropeOp::Indexed.operation_id()
            } else {
                QsaMropeOp::WithinBudget.operation_id()
            }
        } else {
            operation
        };
        let block = value(&format!("layer.{layer}.attention.block"))?;
        self.nodes.push(node(
            &format!("layer.{layer}.qsa"),
            operation,
            inputs,
            vec![block.clone()],
            attrs,
        )?);
        self.nodes.push(node(
            &format!("layer.{layer}.attention.apply"),
            HyperConnectionOp::Apply.operation_id(),
            vec![streams, block, inject],
            vec![output],
            hyper_attributes(config)?,
        )?);
        Ok(())
    }
}

impl EdgeBuilder {
    fn qsa_index(
        &mut self,
        config: &Qwen4DecoderConfig,
        layer: usize,
        mixed: ProgramValueId,
        prefix: &str,
        context: u64,
    ) -> std::result::Result<ProgramValueId, VNextError> {
        let t = &config.text;
        let overflow = || VNextError::InvalidExecutionPlan {
            reason: "QSA index or cache dimensions overflow".into(),
        };
        let features = t
            .indexer_n_heads
            .checked_add(t.indexer_kv_heads)
            .and_then(|n| n.checked_mul(t.indexer_head_dim))
            .ok_or_else(overflow)?;
        let ratio = t.indexer_compress_ratio;
        let groups = context.div_ceil(ratio);
        let cache_rows = ratio.checked_add(groups).ok_or_else(overflow)?;
        let mut inputs = vec![mixed];
        for (name, shape) in [
            ("index_qk_proj", vec![features, t.hidden_size]),
            ("q_layernorm", vec![t.indexer_head_dim]),
            ("k_layernorm", vec![t.indexer_head_dim]),
        ] {
            inputs.push(self.weight(&format!("{prefix}.indexer.{name}.weight"), shape)?);
        }
        // BF16 raw-key ring, followed by one pooled, normalized and rotated
        // key per group. Reserve exactly the requested context at admission.
        let cache = value(&format!("layer.{layer}.state.index_keys"))?;
        self.states.push(StateSpec {
            id: StateId::new(format!("state.layer.{layer}.index_keys"))?,
            value_id: cache.clone(),
            tensor: tensor(vec![cache_rows, t.indexer_head_dim], ElementType::Bf16),
            lifetime: StateLifetime::Sequence,
            capacity_demand: StateCapacityDemand::FixedPerScope,
            initialization: StateInitialization::Zero,
            checkpoint: StateCheckpointCapability::Unsupported,
        });
        inputs.push(cache);
        let mut attrs = BTreeMap::new();
        for (k, n) in [
            ("hidden_size", t.hidden_size),
            ("indexer_qk_features", features),
            ("indexer_n_heads", t.indexer_n_heads),
            ("indexer_head_dim", t.indexer_head_dim),
            ("indexer_compress_ratio", ratio),
            ("indexer_budget", t.indexer_budget),
            ("indexer_cache_rows", cache_rows),
            ("indexer_mask_words", groups.div_ceil(32)),
            ("maximum_context_tokens", context),
            ("rope_dim", config.rotary_width),
            ("layer_index", layer as u64),
        ] {
            attrs.insert(AttributeId::new(k)?, SemanticValue::Unsigned(n));
        }
        attrs.insert(
            AttributeId::new("epsilon")?,
            SemanticValue::Rational(config.epsilon),
        );
        attrs.insert(
            AttributeId::new("rope_theta")?,
            SemanticValue::Rational(config.rope_theta),
        );
        let mask = value(&format!("layer.{layer}.qsa.selected_groups"))?;
        self.append_mrope(config, &mut inputs, &mut attrs)?;
        let operation = if self.mrope_offsets.is_some() {
            let anchor = value(&format!("layer.{layer}.state.index_group_start_mrope"))?;
            self.states.push(StateSpec {
                id: StateId::new(format!("state.layer.{layer}.index_group_start_mrope"))?,
                value_id: anchor.clone(),
                tensor: tensor(vec![3], ElementType::I32),
                lifetime: StateLifetime::Sequence,
                capacity_demand: StateCapacityDemand::FixedPerScope,
                initialization: StateInitialization::Zero,
                checkpoint: StateCheckpointCapability::Unsupported,
            });
            inputs.push(anchor);
            QsaMropeOp::SelectGroups.operation_id()
        } else {
            QSA_INDEX_SELECT_BF16_OPERATION_ID
        };
        self.push_with_dimension(
            node(
                &format!("layer.{layer}.qsa_index"),
                operation,
                inputs,
                vec![mask.clone()],
                attrs,
            )?,
            "indexer_mask_words",
            groups.div_ceil(32),
        );
        Ok(mask)
    }
}
