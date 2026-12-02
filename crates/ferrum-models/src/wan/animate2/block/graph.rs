use super::*;
use ferrum_quantization::comfy_convrot::COMFY_CONVROT_CANONICAL_WEIGHT_FORMAT_ID;
type Id = ProgramValueId;
type Specs = BTreeMap<Id, ProgramTensorSpec>;
type Attrs = Vec<(&'static str, SemanticValue)>;

pub(super) struct Built {
    pub program: ModelProgram,
    pub schema: WeightSchema,
    pub specs: Specs,
}
fn spec(dims: &[u64], ty: ElementType) -> ProgramTensorSpec {
    ProgramTensorSpec {
        dimensions: dims.to_vec(),
        element_type: ty,
        layout: ResolvedTensorLayout::Contiguous,
    }
}
fn uint(v: u64) -> SemanticValue {
    SemanticValue::Unsigned(v)
}
fn list(v: u64) -> SemanticValue {
    SemanticValue::Integers(vec![v as i64])
}
fn norm_attrs(key: &'static str) -> Result<Attrs, VNextError> {
    Ok(vec![
        (key, uint(WIDTH)),
        (
            "epsilon",
            SemanticValue::Rational(CanonicalRational::new(1, 1_000_000)?),
        ),
    ])
}
struct Builder {
    layer: usize,
    inputs: Specs,
    specs: Specs,
    nodes: Vec<ProgramNode>,
    components: Vec<WeightComponentSpec>,
    tensors: Vec<WeightTensorSpec>,
    weights: Vec<WeightReference>,
}
impl Builder {
    fn input(&mut self, name: &str, dims: &[u64], ty: ElementType) -> Result<Id, VNextError> {
        let id = Id::new(name)?;
        self.inputs.insert(id.clone(), spec(dims, ty));
        self.specs.insert(id.clone(), spec(dims, ty));
        Ok(id)
    }
    fn weight(&mut self, name: &str, dims: &[u64], ty: ElementType) -> Result<Id, VNextError> {
        let external = format!("blocks.{}.{name}", self.layer);
        let id = Id::new(format!("value.wan.weight.{external}"))?;
        if self.weights.iter().any(|w| w.value_id == id) {
            return Ok(id);
        }
        let comp = WeightId::new(format!("component.wan.{external}"))?;
        let weight = WeightId::new(format!("weight.wan.{external}"))?;
        self.components.push(WeightComponentSpec {
            id: comp.clone(),
            role: WeightComponentRole::Values,
            external_names: vec![external],
            dimensions: dims.to_vec(),
            encoding: WeightEncoding::Dense { element_type: ty },
            required: true,
        });
        self.tensors.push(WeightTensorSpec {
            id: weight.clone(),
            dimensions: dims.to_vec(),
            logical_element_type: ty,
            physical_layout: PhysicalWeightLayout::Dense { component_id: comp },
            required: true,
        });
        self.weights.push(WeightReference {
            weight_id: weight,
            value_id: id.clone(),
            tensor: spec(dims, ty),
        });
        Ok(id)
    }
    fn emit(
        &mut self,
        label: &str,
        op: &str,
        inputs: Vec<Id>,
        dims: &[u64],
        attrs: Attrs,
    ) -> Result<Id, VNextError> {
        let id = Id::new(format!("value.wan.block.{label}"))?;
        if self
            .specs
            .insert(id.clone(), spec(dims, ElementType::Bf16))
            .is_some()
        {
            return Err(invalid("duplicate Wan graph value"));
        }
        self.nodes.push(ProgramNode {
            id: NodeId::new(format!("node.wan.block.{label}"))?,
            operation_id: OperationId::new(op)?,
            required_version: VERSION,
            work: ProgramNodeWorkSpec::Fixed,
            inputs,
            outputs: vec![id.clone()],
            attributes: attrs
                .into_iter()
                .map(|(k, v)| Ok((AttributeId::new(k)?, v)))
                .collect::<Result<_, VNextError>>()?,
        });
        Ok(id)
    }
    fn gather(
        &mut self,
        label: &str,
        x: Id,
        start: u64,
        rows: u64,
        stride: u64,
        width: u64,
    ) -> Result<Id, VNextError> {
        self.emit(
            label,
            ROW_GATHER_BF16_OPERATION_ID,
            vec![x],
            &[rows, width],
            vec![
                ("batch", uint(1)),
                ("column_start", uint(0)),
                ("column_count", uint(width)),
                ("run_lengths", list(rows)),
                ("source_starts", list(start)),
                ("source_batch_strides", list(0)),
                ("source_row_strides", list(stride)),
            ],
        )
    }
    fn w8(
        &mut self,
        label: &str,
        module: &str,
        x: &Id,
        rows: u64,
        k: u64,
        n: u64,
    ) -> Result<Id, VNextError> {
        let w = self.weight(&format!("{module}.weight"), &[n, k], ElementType::I8)?;
        let s = self.weight(&format!("{module}.weight_scale"), &[n, 1], ElementType::F32)?;
        let b = self.weight(&format!("{module}.bias"), &[n], ElementType::Bf16)?;
        self.emit(
            label,
            COMFY_CONVROT_W8A8_BIAS_BF16_OPERATION_ID,
            vec![x.clone(), w, s, b],
            &[rows, n],
            vec![("in_features", uint(k)), ("out_features", uint(n))],
        )
    }
    fn norm_rms(&mut self, label: &str, module: &str, x: Id, rows: u64) -> Result<Id, VNextError> {
        let g = self.weight(&format!("{module}.weight"), &[WIDTH], ElementType::Bf16)?;
        self.emit(
            label,
            HEAD_RMS_NORM_BF16_OPERATION_ID,
            vec![x, g],
            &[rows, WIDTH],
            norm_attrs("head_dim")?,
        )
    }
    fn modulate(
        &mut self,
        label: &str,
        x: &Id,
        params: &Id,
        ones: &Id,
        zeros: &Id,
        offset: u64,
        rows: u64,
    ) -> Result<Id, VNextError> {
        let norm = self.emit(
            &format!("{label}.norm"),
            AFFINE_LAYER_NORM_BF16_OPERATION_ID,
            vec![x.clone(), ones.clone(), zeros.clone()],
            &[rows, WIDTH],
            norm_attrs("hidden_size")?,
        )?;
        let shift = self.gather(
            &format!("{label}.shift"),
            params.clone(),
            offset,
            rows,
            0,
            WIDTH,
        )?;
        let scale = self.gather(
            &format!("{label}.factor"),
            params.clone(),
            offset + 1,
            1,
            0,
            WIDTH,
        )?;
        self.emit(
            label,
            ADDCMUL_FMA_BF16_OPERATION_ID,
            vec![shift, scale, norm],
            &[rows, WIDTH],
            vec![("broadcast", SemanticValue::Text("row".into()))],
        )
    }
    fn finish(self, outputs: Vec<Id>) -> Result<Built, VNextError> {
        let family = ModelFamilyId::new(FAMILY)?;
        let schema = WeightSchema {
            format_id: WeightFormatId::new(COMFY_CONVROT_CANONICAL_WEIGHT_FORMAT_ID)?,
            layout_id: WeightLayoutId::new("weight-layout.wan.animate2.block")?,
            version: VERSION,
            components: self.components,
            tensors: self.tensors,
        };
        schema.validate(&family)?;
        let program = ModelProgram::new(
            family,
            self.inputs.keys().cloned().collect(),
            vec![ProgramBlock {
                id: "block.wan.animate2".into(),
                nodes: self.nodes,
            }],
            vec![],
            self.weights,
            outputs,
        )?
        .with_input_tensor_specs(self.inputs)?;
        Ok(Built {
            program,
            schema,
            specs: self.specs,
        })
    }
}
pub(super) fn build(c: &Configuration) -> Result<Built, VNextError> {
    let rows = c.grid.rows().map_err(invalid)?;
    let mut g = Builder {
        layer: c.layer,
        inputs: BTreeMap::new(),
        specs: BTreeMap::new(),
        nodes: vec![],
        components: vec![],
        tensors: vec![],
        weights: vec![],
    };
    let x = g.input(X, &[rows, WIDTH], ElementType::Bf16)?;
    let p = g.input(PARAMS, &[6, WIDTH], ElementType::Bf16)?;
    let f = g.input(ROPE, &[rows, HEAD_DIM / 2, 2], ElementType::F32)?;
    let ones = g.input(ONES, &[WIDTH], ElementType::Bf16)?;
    let zeros = g.input(ZEROS, &[WIDTH], ElementType::Bf16)?;
    let z = g.modulate("self_input", &x, &p, &ones, &zeros, 0, rows)?;
    let raw = g.w8("raw_k", "self_attn.k", &z, rows, WIDTH, WIDTH)?;
    let nk = g.norm_rms("normalized_k", "self_attn.norm_k", raw, rows)?;
    let k = g.emit(
        "k",
        ADJACENT_ROPE_BF16_OPERATION_ID,
        vec![nk, f],
        &[rows, WIDTH],
        vec![("head_dim", uint(HEAD_DIM))],
    )?;
    let v = g.w8("v", "self_attn.v", &z, rows, WIDTH, WIDTH)?;
    g.finish(vec![k, v])
}
