use super::*;

impl EdgeBuilder {
    pub(super) fn ple(
        &mut self,
        config: &Qwen4DecoderConfig,
        layer: usize,
        streams: ProgramValueId,
        rows: ProgramValueId,
        output: ProgramValueId,
    ) -> std::result::Result<(), VNextError> {
        let t = &config.text;
        let hyper = config.hyper_size;
        let width = t.ple_embed_dim;
        let kernel = t.ple_conv_kernel_size;
        let dilation = t.ngram_size;
        let history = kernel
            .checked_sub(1)
            .and_then(|n| n.checked_mul(dilation))
            .filter(|&n| n > 0)
            .ok_or_else(|| VNextError::InvalidExecutionPlan {
                reason: "invalid PLE short-convolution history length".into(),
            })?;
        let prefix = format!("model.language_model.layers.{layer}.ple");
        let mut inputs = vec![streams, rows];
        for (name, dims) in [
            ("key_proj", vec![hyper, width]),
            ("value_proj", vec![t.hidden_size, width]),
            ("norm_key", vec![hyper]),
            ("norm_query", vec![hyper]),
            ("norm_conv", vec![hyper]),
        ] {
            inputs.push(self.weight(&format!("{prefix}.{name}.weight"), dims)?);
        }
        let conv = format!("{prefix}.conv1d.weight");
        let physical = vec![hyper, 1, kernel];
        inputs.push(self.bind(
            &conv,
            vec![(conv.clone(), physical.clone())],
            physical,
            vec![hyper, kernel],
            ElementType::Bf16,
        )?);
        let state = value(&format!("layer.{layer}.state.ple_conv"))?;
        self.states.push(StateSpec {
            id: StateId::new(format!("state.layer.{layer}.ple_conv"))?,
            value_id: state.clone(),
            tensor: tensor(vec![hyper, history], ElementType::Bf16),
            lifetime: StateLifetime::Sequence,
            capacity_demand: StateCapacityDemand::FixedPerScope,
            initialization: StateInitialization::Zero,
            checkpoint: StateCheckpointCapability::Unsupported,
        });
        inputs.push(state);
        let mut attrs = hyper_attributes(config)?;
        for (key, v) in [
            ("embedding_width", width),
            ("conv_kernel", kernel),
            ("dilation", dilation),
            ("history_length", history),
            ("layer_index", layer as u64),
        ] {
            attrs.insert(AttributeId::new(key)?, SemanticValue::Unsigned(v));
        }
        attrs.insert(
            AttributeId::new("epsilon")?,
            SemanticValue::Rational(config.epsilon),
        );
        self.nodes.push(node(
            &format!("layer.{layer}.ple"),
            PLE_INJECT_BF16_OPERATION_ID,
            inputs,
            vec![output],
            attrs,
        )?);
        Ok(())
    }
}
