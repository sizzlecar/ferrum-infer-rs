use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Qwen4MoeWeights {
    Bf16,
    ModelOptNvfp4,
}

impl EdgeBuilder {
    pub(super) fn moe(
        &mut self,
        config: &Qwen4DecoderConfig,
        layer: usize,
        mixed: ProgramValueId,
        out: ProgramValueId,
    ) -> std::result::Result<(), VNextError> {
        self.build_moe(config, layer, mixed, out, Qwen4MoeWeights::Bf16)
    }
    pub(super) fn nvfp4_moe(
        &mut self,
        config: &Qwen4DecoderConfig,
        layer: usize,
        mixed: ProgramValueId,
        out: ProgramValueId,
    ) -> std::result::Result<(), VNextError> {
        self.build_moe(config, layer, mixed, out, Qwen4MoeWeights::ModelOptNvfp4)
    }
    fn build_moe(
        &mut self,
        config: &Qwen4DecoderConfig,
        layer: usize,
        mixed: ProgramValueId,
        out: ProgramValueId,
        weights: Qwen4MoeWeights,
    ) -> std::result::Result<(), VNextError> {
        let t = &config.text;
        let (experts, hidden, inter, shared) = (
            t.num_experts,
            t.hidden_size,
            t.moe_intermediate_size,
            t.shared_expert_intermediate_size,
        );
        let prefix = format!("model.language_model.layers.{layer}.mlp");
        let mut inputs = vec![
            mixed,
            self.weight(&format!("{prefix}.gate.weight"), vec![experts, hidden])?,
        ];
        let operation = match weights {
            Qwen4MoeWeights::Bf16 => {
                let gate_up = format!("{prefix}.experts.gate_up_proj");
                let fused =
                    inter
                        .checked_mul(2)
                        .ok_or_else(|| VNextError::InvalidExecutionPlan {
                            reason: "Qwen4 gate/up width overflow".into(),
                        })?;
                inputs.push(self.bind(
                    &gate_up,
                    vec![(gate_up.clone(), vec![experts, fused, hidden])],
                    vec![experts, fused, hidden],
                    vec![experts, 2, inter, hidden],
                    ElementType::Bf16,
                )?);
                inputs.push(self.weight(
                    &format!("{prefix}.experts.down_proj"),
                    vec![experts, hidden, inter],
                )?);
                ROUTED_SHARED_SWIGLU_MOE_BF16_OPERATION_ID
            }
            Qwen4MoeWeights::ModelOptNvfp4 => {
                if hidden % 16 != 0 || inter % 16 != 0 {
                    return Err(VNextError::InvalidExecutionPlan {
                        reason: "NVFP4 experts require group-16 hidden and intermediate widths"
                            .into(),
                    });
                }
                for (projection, rows, k) in [
                    ("gate_proj", inter, hidden),
                    ("up_proj", inter, hidden),
                    ("down_proj", hidden, inter),
                ] {
                    for (suffix, dims, dtype, physical) in [
                        ("weight", vec![rows, k / 2], ElementType::U8, Dtype::U8),
                        (
                            "weight_scale",
                            vec![rows, k / 16],
                            ElementType::U8,
                            Dtype::F8_E4M3,
                        ),
                        ("weight_scale_2", vec![], ElementType::F32, Dtype::F32),
                        ("input_scale", vec![], ElementType::F32, Dtype::F32),
                    ] {
                        let keys: Vec<_> = (0..experts)
                            .map(|id| {
                                (
                                    format!("{prefix}.experts.{id}.{projection}.{suffix}"),
                                    dims.clone(),
                                )
                            })
                            .collect();
                        let mut stack = vec![experts];
                        stack.extend_from_slice(&dims);
                        let id = self.bind_physical(
                            &format!("{prefix}.experts.{projection}.{suffix}"),
                            keys,
                            stack.clone(),
                            stack,
                            dtype,
                            physical,
                        )?;
                        inputs.push(id);
                    }
                }
                ROUTED_SHARED_NVFP4_MOE_BF16_OPERATION_ID
            }
        };
        inputs.push(self.weight(
            &format!("{prefix}.shared_expert_gate.weight"),
            vec![1, hidden],
        )?);
        let shared_weights = ["gate_proj", "up_proj"]
            .into_iter()
            .map(|projection| {
                (
                    format!("{prefix}.shared_expert.{projection}.weight"),
                    vec![shared, hidden],
                )
            })
            .collect();
        inputs.push(self.bind(
            &format!("{prefix}.shared.gate_up"),
            shared_weights,
            vec![2, shared, hidden],
            vec![2, shared, hidden],
            ElementType::Bf16,
        )?);
        inputs.push(self.weight(
            &format!("{prefix}.shared_expert.down_proj.weight"),
            vec![hidden, shared],
        )?);
        let mut attrs = BTreeMap::new();
        if weights == Qwen4MoeWeights::ModelOptNvfp4 {
            if let Some(calibration) = config.shared_gate_up.get(&layer) {
                attrs.insert(
                    AttributeId::new(Nvfp4GateUpCalibration::ATTRIBUTE)?,
                    SemanticValue::Text(calibration.as_str().into()),
                );
            }
        }
        for (name, value) in [
            ("hidden_size", hidden),
            ("expert_count", experts),
            ("experts_per_token", t.num_experts_per_tok),
            ("routed_intermediate_size", inter),
            ("shared_intermediate_size", shared),
        ] {
            attrs.insert(AttributeId::new(name)?, SemanticValue::Unsigned(value));
        }
        attrs.insert(
            AttributeId::new("normalize_topk")?,
            SemanticValue::Bool(t.norm_topk_prob),
        );
        self.nodes.push(node(
            &format!("layer.{layer}.moe"),
            operation,
            inputs,
            vec![out],
            attrs,
        )?);
        Ok(())
    }
}
