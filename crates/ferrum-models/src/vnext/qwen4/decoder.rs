use super::*;

impl EdgeBuilder {
    pub(super) fn embedding(
        &mut self,
        config: &Qwen4DecoderConfig,
        ids: ProgramValueId,
    ) -> std::result::Result<ProgramValueId, VNextError> {
        let (hidden, vocab) = (config.text.hidden_size, config.text.vocab_size);
        let embedding = value("embedding")?;
        let hyper = value("streams")?;
        let table = self.weight(
            "model.language_model.embed_tokens.weight",
            vec![vocab, hidden],
        )?;
        self.nodes.push(node(
            "embedding",
            TOKEN_EMBEDDING_BF16_OPERATION_ID,
            vec![ids.clone(), table],
            vec![embedding.clone()],
            BTreeMap::from([
                (
                    AttributeId::new("hidden_size")?,
                    SemanticValue::Unsigned(hidden),
                ),
                (
                    AttributeId::new("vocab_size")?,
                    SemanticValue::Unsigned(vocab),
                ),
            ]),
        )?);
        let embedding = if self.mrope_offsets.is_some() {
            let selected = value("visual_embedding")?;
            self.nodes.push(node(
                "visual_embedding_select",
                ROW_SELECT_BF16_OPERATION_ID,
                vec![
                    embedding,
                    ProgramValueId::new("value.input.visual_rows")?,
                    ProgramValueId::new("value.input.visual_replace_mask")?,
                ],
                vec![selected.clone()],
                BTreeMap::from([(
                    AttributeId::new("hidden_size")?,
                    SemanticValue::Unsigned(hidden),
                )]),
            )?);
            selected
        } else {
            embedding
        };
        self.push_with_dimension(
            node(
                "expand",
                HyperConnectionOp::Expand.operation_id(),
                vec![embedding],
                vec![hyper.clone()],
                hyper_attributes(config)?,
            )?,
            "hyper_size",
            config.hyper_size,
        );

        Ok(hyper)
    }
    pub(super) fn lm_head(
        &mut self,
        config: &Qwen4DecoderConfig,
        hyper: ProgramValueId,
    ) -> std::result::Result<ProgramValueId, VNextError> {
        let (hidden, vocab) = (config.text.hidden_size, config.text.vocab_size);
        let hidden_state = value("final_hidden")?;
        let logits = value("logits")?;
        self.mix(
            config,
            "model.language_model.hyper_connection_mixer",
            HyperConnectionOp::FinalMix,
            hyper.clone(),
            vec![hidden_state.clone()],
        )?;
        let head = self.weight("lm_head.weight", vec![vocab, hidden])?;
        self.nodes.push(node(
            "lm_head",
            LAST_TOKEN_DENSE_LINEAR_BF16_OPERATION_ID,
            vec![hidden_state, head],
            vec![logits.clone()],
            BTreeMap::from([
                (
                    AttributeId::new("hidden_size")?,
                    SemanticValue::Unsigned(hidden),
                ),
                (
                    AttributeId::new("out_features")?,
                    SemanticValue::Unsigned(vocab),
                ),
            ]),
        )?);

        Ok(logits)
    }
    pub(super) fn finish(
        self,
        family_name: &str,
        scope: &str,
        inputs: Vec<ProgramValueId>,
        outputs: Vec<ProgramValueId>,
    ) -> std::result::Result<Qwen4EdgeProgram, VNextError> {
        let family = ModelFamilyId::new(family_name)?;
        let weights = WeightSchema {
            format_id: WeightFormatId::new("weight-format.safetensors.dense")?,
            layout_id: WeightLayoutId::new(format!("weight-layout.qwen4.decoder.{scope}"))?,
            version: ContractVersion::new(1, 0),
            components: self.components,
            tensors: self.tensors,
        };
        weights.validate(&family)?;
        let program = ModelProgram::new(
            family,
            inputs,
            vec![ProgramBlock {
                id: format!("block.qwen4.{scope}"),
                nodes: self.nodes,
            }],
            self.states,
            self.references,
            outputs,
        )?
        .with_node_dimensions(self.dimensions)?;
        weights.validate_program_references(program.family_id(), &program)?;
        Ok(Qwen4EdgeProgram {
            program,
            weights,
            source_shapes: self.source_shapes,
        })
    }
}

impl Qwen4DecoderConfig {
    /// Compile the text-only decoder for unpadded requests. All admitted request
    /// histories, including generated tokens, must remain within this context.
    pub fn decoder_within_indexer_budget(
        &self,
        maximum_tokens: u64,
        moe_weights: Qwen4MoeWeights,
    ) -> Result<Qwen4EdgeProgram> {
        if maximum_tokens == 0
            || maximum_tokens > self.maximum_sequence_tokens()
            || maximum_tokens > self.text.indexer_budget
        {
            return Err(invalid("decoder context exceeds the QSA indexer budget"));
        }
        self.build_decoder(maximum_tokens, moe_weights, false)
            .map_err(invalid)
    }

    /// Compile the text decoder for an explicitly admitted context. Long
    /// requests retain index keys and carry a true per-query selection mask.
    pub fn decoder(
        &self,
        maximum_tokens: u64,
        moe_weights: Qwen4MoeWeights,
    ) -> Result<Qwen4EdgeProgram> {
        if maximum_tokens == 0 || maximum_tokens > self.maximum_sequence_tokens() {
            return Err(invalid("decoder context exceeds Qwen4 position range"));
        }
        self.build_decoder(maximum_tokens, moe_weights, false)
            .map_err(invalid)
    }

    pub fn decoder_with_vision(
        &self,
        maximum_tokens: u64,
        moe_weights: Qwen4MoeWeights,
    ) -> Result<Qwen4EdgeProgram> {
        if maximum_tokens == 0 || maximum_tokens > self.maximum_sequence_tokens() {
            return Err(invalid("decoder context exceeds Qwen4 position range"));
        }
        self.build_decoder(maximum_tokens, moe_weights, true)
            .map_err(invalid)
    }

    fn build_decoder(
        &self,
        maximum_tokens: u64,
        moe_weights: Qwen4MoeWeights,
        visual: bool,
    ) -> std::result::Result<Qwen4EdgeProgram, VNextError> {
        let ids = ProgramValueId::new("value.input.token_ids")?;
        let mut inputs = vec![ids.clone()];
        let mut conditioning = std::collections::BTreeSet::new();
        let mut builder = EdgeBuilder::default();
        if visual {
            let offsets = ProgramValueId::new("value.input.qwen4_mrope_offsets")?;
            for input in [
                ProgramValueId::new("value.input.visual_rows")?,
                ProgramValueId::new("value.input.visual_replace_mask")?,
                offsets.clone(),
            ] {
                inputs.push(input.clone());
                conditioning.insert(input);
            }
            builder.mrope_offsets = Some(offsets);
        }
        let mut streams = builder.embedding(self, ids.clone())?;
        for (layer, attention) in self.layers().iter().enumerate() {
            if self.has_ple(layer) {
                let rows = ProgramValueId::new(format!("value.input.qwen4_ple.layer{layer}.rows"))?;
                inputs.push(rows.clone());
                conditioning.insert(rows.clone());
                let enriched = value(&format!("layer.{layer}.ple.streams"))?;
                builder.ple(self, layer, streams, rows, enriched.clone())?;
                streams = enriched;
            }
            let attended = value(&format!("layer.{layer}.attention.streams"))?;
            match attention {
                super::super::Qwen4Attention::GatedDeltaNet => {
                    builder.gated_delta(self, layer, streams, attended.clone())?
                }
                super::super::Qwen4Attention::Indexed => {
                    builder.qsa(self, layer, streams, attended.clone(), maximum_tokens)?
                }
            }
            let mixed = value(&format!("layer.{layer}.mlp.input"))?;
            let gate = value(&format!("layer.{layer}.mlp.gate"))?;
            builder.mix(
                self,
                &format!("model.language_model.layers.{layer}.mlp_hyper_connection"),
                HyperConnectionOp::Mix,
                attended.clone(),
                vec![mixed.clone(), gate.clone()],
            )?;
            let mlp = value(&format!("layer.{layer}.mlp.block"))?;
            match moe_weights {
                Qwen4MoeWeights::Bf16 => builder.moe(self, layer, mixed, mlp.clone())?,
                Qwen4MoeWeights::ModelOptNvfp4 => {
                    builder.nvfp4_moe(self, layer, mixed, mlp.clone())?
                }
            }
            streams = value(&format!("layer.{layer}.output"))?;
            builder.nodes.push(node(
                &format!("layer.{layer}.mlp.apply"),
                HyperConnectionOp::Apply.operation_id(),
                vec![attended, mlp, gate],
                vec![streams.clone()],
                hyper_attributes(self)?,
            )?);
        }
        let logits = builder.lm_head(self, streams)?;
        let policy_inputs = [
            "value.input.greedy_token_mask",
            "value.input.greedy_repetition_token_ids",
            "value.input.greedy_repetition_offsets",
            "value.input.greedy_repetition_penalty",
        ]
        .into_iter()
        .map(ProgramValueId::new)
        .collect::<std::result::Result<Vec<_>, _>>()?;
        inputs.extend(policy_inputs.iter().cloned());
        let greedy = ProgramValueId::new("value.output.greedy_token")?;
        let mut argmax = node(
            "greedy_token",
            LAST_TOKEN_MASKED_ARGMAX_BF16_OPERATION_ID,
            std::iter::once(logits.clone())
                .chain(policy_inputs.iter().cloned())
                .collect(),
            vec![greedy.clone()],
            BTreeMap::from([(
                AttributeId::new("vocab_size")?,
                SemanticValue::Unsigned(self.text.vocab_size),
            )]),
        )?;
        argmax.work = ProgramNodeWorkSpec::Fixed;
        builder.nodes.push(argmax);
        if moe_weights == Qwen4MoeWeights::ModelOptNvfp4 {
            builder.bind_modelopt_projections(self)?;
        }
        let scope = match moe_weights {
            Qwen4MoeWeights::Bf16 => "bf16",
            Qwen4MoeWeights::ModelOptNvfp4 => "modelopt-nvfp4",
        };
        let mut decoder =
            builder.finish("family.qwen4.decoder", scope, inputs, vec![logits, greedy])?;
        let roles = ProgramCheckpointInputs::new(ids, conditioning)?
            .with_output_only_inputs(policy_inputs.into_iter().collect())?;
        decoder.program = decoder.program.with_checkpoint_inputs(roles)?;
        Ok(decoder)
    }
}
