use super::*;

impl EdgeBuilder {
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
        if context == 0 || context > t.indexer_budget || context > t.max_position_embeddings {
            return Err(VNextError::InvalidExecutionPlan {
                reason: "QSA within-budget path exceeds available context or indexer budget".into(),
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
        let mut inputs = vec![mixed];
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
        let block = value(&format!("layer.{layer}.attention.block"))?;
        self.nodes.push(node(
            &format!("layer.{layer}.qsa"),
            QSA_WITHIN_BUDGET_BF16_OPERATION_ID,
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
