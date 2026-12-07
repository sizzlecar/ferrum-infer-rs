use super::*;

impl EdgeBuilder {
    pub(super) fn gated_delta(
        &mut self,
        config: &Qwen4DecoderConfig,
        layer: usize,
        streams: ProgramValueId,
        output: ProgramValueId,
    ) -> std::result::Result<(), VNextError> {
        let t = &config.text;
        let id = |piece: &str| value(&format!("layer.{layer}.{piece}"));
        let prefix = format!("model.language_model.layers.{layer}");
        let mixed = id("attention.input")?;
        let inject = id("attention.gate")?;
        self.mix(
            config,
            &format!("{prefix}.attn_hyper_connection"),
            HyperConnectionOp::Mix,
            streams.clone(),
            vec![mixed.clone(), inject.clone()],
        )?;
        let prefix = format!("{prefix}.linear_attn");
        let overflow = || VNextError::InvalidExecutionPlan {
            reason: "Qwen4 GDN projection dimensions overflow".into(),
        };
        let hidden = t.hidden_size;
        let heads = t.linear_num_value_heads;
        let kd = t.linear_key_head_dim;
        let vd = t.linear_value_head_dim;
        let v = vd.checked_mul(heads).ok_or_else(overflow)?;
        let qk = kd
            .checked_mul(t.linear_num_key_heads)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(overflow)?;
        let qkv = qk.checked_add(v).ok_or_else(overflow)?;
        let qkvz = qkv.checked_add(v).ok_or_else(overflow)?;
        let ba = 2u64.checked_mul(heads).ok_or_else(overflow)?;
        let packed = qkvz.checked_add(ba).ok_or_else(overflow)?;
        let conv = t.linear_conv_kernel_dim;
        let history = conv.checked_sub(1).filter(|n| *n > 0).ok_or_else(|| {
            VNextError::InvalidExecutionPlan {
                reason: "GDN requires nonempty convolution history".into(),
            }
        })?;
        let parts = [("qkv", qkv), ("z", v), ("b", heads), ("a", heads)]
            .into_iter()
            .map(|(suffix, rows)| {
                (
                    format!("{prefix}.in_proj_{suffix}.weight"),
                    vec![rows, hidden],
                )
            })
            .collect();
        let packed_weight = self.bind(
            &format!("{prefix}.packed_qkvzba"),
            parts,
            vec![packed, hidden],
            vec![packed, hidden],
            ElementType::Bf16,
        )?;
        let conv_name = format!("{prefix}.conv1d.weight");
        let conv_weight = self.bind(
            &conv_name,
            vec![(conv_name.clone(), vec![qkv, 1, conv])],
            vec![qkv, 1, conv],
            vec![qkv, conv],
            ElementType::Bf16,
        )?;
        let mut inputs = vec![mixed, packed_weight, conv_weight];
        for (weight, size) in [("A_log", heads), ("dt_bias", heads), ("norm.weight", vd)] {
            let name = format!("{prefix}.{weight}");
            inputs.push(self.bind_physical(
                &name,
                vec![(name.clone(), vec![size])],
                vec![size],
                vec![size],
                ElementType::F32,
                Dtype::BF16,
            )?);
        }
        inputs.push(self.weight(&format!("{prefix}.out_proj.weight"), vec![hidden, v])?);
        for (name, dtype, dims) in [
            ("conv", ElementType::Bf16, vec![qkv, history]),
            ("delta", ElementType::F32, vec![heads, vd, kd]),
        ] {
            let value_id = id(&format!("state.{name}"))?;
            self.states.push(StateSpec {
                id: StateId::new(format!("state.layer.{layer}.{name}"))?,
                value_id: value_id.clone(),
                tensor: tensor(dims, dtype),
                lifetime: StateLifetime::Sequence,
                capacity_demand: StateCapacityDemand::FixedPerScope,
                initialization: StateInitialization::Zero,
                checkpoint: StateCheckpointCapability::Unsupported,
            });
            inputs.push(value_id);
        }
        let mut attrs = BTreeMap::new();
        for (name, count) in [
            ("hidden_size", hidden),
            ("key_heads", t.linear_num_key_heads),
            ("value_heads", heads),
            ("key_head_dim", kd),
            ("value_head_dim", vd),
            ("qkv_features", qkv),
            ("value_features", v),
            ("qkvz_features", qkvz),
            ("ba_features", ba),
            ("qkvzba_features", packed),
            ("conv_kernel", conv),
            ("conv_state_width", history),
            ("layer_index", layer as u64),
        ] {
            attrs.insert(AttributeId::new(name)?, SemanticValue::Unsigned(count));
        }
        attrs.insert(
            AttributeId::new("decay_parameterization")?,
            SemanticValue::Text(GatedDeltaDecayParameterization::LogRate.as_str().into()),
        );
        attrs.insert(
            AttributeId::new("value_head_mapping")?,
            SemanticValue::Text(GatedDeltaValueHeadMapping::GroupedByKeyHead.as_str().into()),
        );
        attrs.insert(
            AttributeId::new("epsilon")?,
            SemanticValue::Rational(config.epsilon),
        );
        let block = id("attention.block")?;
        self.nodes.push(node(
            &format!("layer.{layer}.gated_delta"),
            if config.bf16_gdn_prefill {
                GATED_DELTA_SIGMOID_BLOCK_BF16_PREFILL_OPERATION_ID
            } else {
                GATED_DELTA_SIGMOID_BLOCK_BF16_OPERATION_ID
            },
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
