use super::*;

pub(super) struct LayerGraph {
    pub program: ModelProgram,
    pub schema: WeightSchema,
    pub specs: BTreeMap<ProgramValueId, ProgramTensorSpec>,
}

fn tensor(dims: Vec<u64>) -> ProgramTensorSpec {
    ProgramTensorSpec {
        dimensions: dims,
        element_type: ElementType::F32,
        layout: ResolvedTensorLayout::Contiguous,
    }
}

struct Builder {
    rows: u64,
    block: String,
    storage: Umt5WeightStorage,
    nodes: Vec<ProgramNode>,
    components: Vec<WeightComponentSpec>,
    tensors: Vec<WeightTensorSpec>,
    weights: Vec<WeightReference>,
    specs: BTreeMap<ProgramValueId, ProgramTensorSpec>,
}
impl Builder {
    fn weight(
        &mut self,
        label: &str,
        dims: Vec<u64>,
        sources: Vec<String>,
    ) -> Result<ProgramValueId, VNextError> {
        self.typed_weight(label, dims, sources, ElementType::F32)
    }

    fn typed_weight(
        &mut self,
        label: &str,
        dims: Vec<u64>,
        sources: Vec<String>,
        element_type: ElementType,
    ) -> Result<ProgramValueId, VNextError> {
        let component = WeightId::new(format!("component.umt5.{label}"))?;
        let weight = WeightId::new(format!("weight.umt5.{label}"))?;
        let value = ProgramValueId::new(format!("value.umt5.weight.{label}"))?;
        self.components.push(WeightComponentSpec {
            id: component.clone(),
            role: WeightComponentRole::Values,
            external_names: sources,
            dimensions: dims.clone(),
            encoding: WeightEncoding::Dense { element_type },
            required: true,
        });
        self.tensors.push(WeightTensorSpec {
            id: weight.clone(),
            logical_element_type: element_type,
            dimensions: dims.clone(),
            physical_layout: PhysicalWeightLayout::Dense {
                component_id: component,
            },
            required: true,
        });
        self.weights.push(WeightReference {
            weight_id: weight,
            value_id: value.clone(),
            tensor: ProgramTensorSpec {
                element_type,
                ..tensor(dims)
            },
        });
        Ok(value)
    }
    fn emit(
        &mut self,
        label: &str,
        op: &str,
        inputs: Vec<ProgramValueId>,
        width: u64,
        attrs: Vec<(&str, SemanticValue)>,
    ) -> Result<ProgramValueId, VNextError> {
        self.emit_matrix(label, op, inputs, [self.rows, width], attrs)
    }

    fn emit_matrix(
        &mut self,
        label: &str,
        op: &str,
        inputs: Vec<ProgramValueId>,
        shape: [u64; 2],
        attrs: Vec<(&str, SemanticValue)>,
    ) -> Result<ProgramValueId, VNextError> {
        let output = ProgramValueId::new(format!("value.umt5.{label}"))?;
        self.specs.insert(output.clone(), tensor(shape.to_vec()));
        self.nodes.push(ProgramNode {
            id: NodeId::new(format!("node.umt5.{label}"))?,
            operation_id: OperationId::new(op)?,
            required_version: VERSION,
            work: ProgramNodeWorkSpec::Fixed,
            inputs,
            outputs: vec![output.clone()],
            attributes: attrs
                .into_iter()
                .map(|(key, v)| Ok((AttributeId::new(key)?, v)))
                .collect::<Result<_, VNextError>>()?,
        });
        Ok(output)
    }
    fn norm(
        &mut self,
        label: &str,
        source: String,
        input: &ProgramValueId,
    ) -> Result<ProgramValueId, VNextError> {
        let weight = self.weight(label, vec![XXL.hidden], vec![source])?;
        self.emit(
            label,
            HEAD_RMS_NORM_F32_OPERATION_ID,
            vec![input.clone(), weight],
            XXL.hidden,
            vec![
                ("head_dim", SemanticValue::Unsigned(XXL.hidden)),
                (
                    "epsilon",
                    SemanticValue::Rational(CanonicalRational::new(1, 1_000_000)?),
                ),
            ],
        )
    }
    fn dense(
        &mut self,
        label: &str,
        module: &str,
        input: &ProgramValueId,
        k: u64,
        n: u64,
    ) -> Result<ProgramValueId, VNextError> {
        let name = format!("{}.{module}.{label}", self.block);
        let matrix = format!("{name}.weight");
        let scale = format!("{name}.scale_weight");
        let weight = match self.storage {
            Umt5WeightStorage::ExpandedF32 => {
                self.weight(label, vec![n, k], vec![matrix, scale])?
            }
            Umt5WeightStorage::CompactFp8 => {
                let codes = self.typed_weight(
                    &format!("{label}.codes"),
                    vec![n, k],
                    vec![matrix],
                    ElementType::U8,
                )?;
                let table = self.weight(&format!("{label}.table"), vec![256], vec![scale])?;
                self.emit_matrix(
                    &format!("{label}.decoded"),
                    BYTE_LOOKUP_F32_OPERATION_ID,
                    vec![codes, table],
                    [n, k],
                    vec![],
                )?
            }
        };
        self.emit(
            label,
            DENSE_LINEAR_F32_OPERATION_ID,
            vec![input.clone(), weight],
            n,
            vec![
                ("in_features", SemanticValue::Unsigned(k)),
                ("out_features", SemanticValue::Unsigned(n)),
            ],
        )
    }
}

pub(super) fn build(c: &LayerConfig) -> Result<LayerGraph, VNextError> {
    let rows = u64::from(c.rows);
    let input = ProgramValueId::new(INPUT)?;
    let input_spec = BTreeMap::from([(input.clone(), tensor(vec![rows, XXL.hidden]))]);
    let mut g = Builder {
        storage: c.storage,
        rows,
        block: format!("encoder.block.{}", c.layer),
        nodes: vec![],
        components: vec![],
        tensors: vec![],
        weights: vec![],
        specs: input_spec.clone(),
    };
    let attention_norm = g.norm(
        "attention_norm",
        format!("{}.layer.0.layer_norm.weight", g.block),
        &input,
    )?;
    let attention = "layer.0.SelfAttention";
    let feed_forward = "layer.1.DenseReluDense";
    let h = XXL.hidden;
    let ff = XXL.feed_forward;
    let q = g.dense("q", attention, &attention_norm, h, h)?;
    let k = g.dense("k", attention, &attention_norm, h, h)?;
    let v = g.dense("v", attention, &attention_norm, h, h)?;
    let bias = g.weight(
        "relative_bias",
        vec![rows * 2 - 1, XXL.heads],
        vec![format!(
            "{}.{attention}.relative_attention_bias.weight",
            g.block
        )],
    )?;
    let a = g.emit(
        "attention",
        RELATIVE_BIAS_GQA_F32_OPERATION_ID,
        vec![q, k, v, bias],
        h,
        vec![
            ("sequence_length", SemanticValue::Unsigned(rows)),
            ("head_dim", SemanticValue::Unsigned(h / XXL.heads)),
            (
                "scale",
                SemanticValue::Rational(CanonicalRational::new(1, 1)?),
            ),
            (
                "segment_lengths",
                SemanticValue::Integers(vec![rows as i64]),
            ),
            ("segment_bidirectional", SemanticValue::Integers(vec![1])),
            ("key_run_counts", SemanticValue::Integers(vec![1])),
            (
                "key_run_lengths",
                SemanticValue::Integers(vec![rows as i64]),
            ),
            ("key_run_valid", SemanticValue::Integers(vec![1])),
        ],
    )?;
    let o = g.dense("o", attention, &a, h, h)?;
    let x = g.emit(
        "attention_residual",
        PLAIN_RESIDUAL_ADD_F32_OPERATION_ID,
        vec![input.clone(), o],
        h,
        vec![],
    )?;
    let norm = g.norm(
        "ffn_norm",
        format!("{}.layer.1.layer_norm.weight", g.block),
        &x,
    )?;
    let gate = g.dense("wi_0", feed_forward, &norm, h, ff)?;
    let up = g.dense("wi_1", feed_forward, &norm, h, ff)?;
    let activated = g.emit("gelu", GELU_TANH_F32_OPERATION_ID, vec![gate], ff, vec![])?;
    let gated = g.emit(
        "gated",
        MULTIPLY_F32_OPERATION_ID,
        vec![activated, up],
        ff,
        vec![],
    )?;
    let down = g.dense("wo", feed_forward, &gated, ff, h)?;
    let last = c.layer + 1 == XXL.layers;
    let residual = g.emit(
        if last { "ffn_residual" } else { "output" },
        PLAIN_RESIDUAL_ADD_F32_OPERATION_ID,
        vec![x, down],
        h,
        vec![],
    )?;
    let output = if last {
        g.norm(
            "output",
            "encoder.final_layer_norm.weight".into(),
            &residual,
        )?
    } else {
        residual
    };
    let family = ModelFamilyId::new("family.umt5.xxl.encoder_layer")?;
    let schema = WeightSchema {
        format_id: WeightFormatId::new("weight-format.safetensors.dense")?,
        layout_id: WeightLayoutId::new(match c.storage {
            Umt5WeightStorage::ExpandedF32 => "weight-layout.umt5.scaled_fp8.f32.v1",
            Umt5WeightStorage::CompactFp8 => "weight-layout.umt5.scaled_fp8.byte_lookup.v1",
        })?,
        version: VERSION,
        components: g.components,
        tensors: g.tensors,
    };
    schema.validate(&family)?;
    let program = ModelProgram::new(
        family,
        vec![input],
        vec![ProgramBlock {
            id: "block.umt5.encoder".into(),
            nodes: g.nodes,
        }],
        vec![],
        g.weights,
        vec![output],
    )?
    .with_input_tensor_specs(input_spec)?;
    Ok(LayerGraph {
        program,
        schema,
        specs: g.specs,
    })
}
