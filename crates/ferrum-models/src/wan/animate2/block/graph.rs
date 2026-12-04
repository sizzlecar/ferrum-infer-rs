use super::*;
mod branches;
mod feed_forward;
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
    Ok(vec![(key, uint(WIDTH)), epsilon()?])
}
fn epsilon() -> Result<(&'static str, SemanticValue), VNextError> {
    Ok((
        "epsilon",
        SemanticValue::Rational(CanonicalRational::new(1, 1_000_000)?),
    ))
}
struct Builder {
    grid: WanPatchGrid,
    rotary_frequency_layout: WanRotaryFrequencyLayout,
    layer: usize,
    bf16_io_layer_norm: bool,
    shared_prefix_attention: bool,
    attention_profile: WanAttentionProfile,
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
        self.emit_type(label, op, inputs, dims, attrs, ElementType::Bf16)
    }
    fn emit_type(
        &mut self,
        label: &str,
        op: &str,
        inputs: Vec<Id>,
        dims: &[u64],
        attrs: Attrs,
        dtype: ElementType,
    ) -> Result<Id, VNextError> {
        let id = Id::new(format!("value.wan.block.{label}"))?;
        if self.specs.insert(id.clone(), spec(dims, dtype)).is_some() {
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
        self.w8_with_input(
            label,
            module,
            x,
            rows,
            k,
            n,
            COMFY_CONVROT_W8A8_BIAS_BF16_OPERATION_ID,
        )
    }
    fn w8_with_input(
        &mut self,
        label: &str,
        module: &str,
        x: &Id,
        rows: u64,
        k: u64,
        n: u64,
        op: &str,
    ) -> Result<Id, VNextError> {
        let w = self.weight(&format!("{module}.weight"), &[n, k], ElementType::I8)?;
        let s = self.weight(&format!("{module}.weight_scale"), &[n, 1], ElementType::F32)?;
        let b = self.weight(&format!("{module}.bias"), &[n], ElementType::Bf16)?;
        self.emit(
            label,
            op,
            vec![x.clone(), w, s, b],
            &[rows, n],
            vec![("in_features", uint(k)), ("out_features", uint(n))],
        )
    }
    fn norm_rms(&mut self, label: &str, module: &str, x: Id, rows: u64) -> Result<Id, VNextError> {
        let g = self.weight(&format!("{module}.weight"), &[WIDTH], ElementType::Bf16)?;
        self.emit(
            label,
            ROW_RMS_NORM_SINGLE_ROUND_BF16_OPERATION_ID,
            vec![x, g],
            &[rows, WIDTH],
            vec![epsilon()?],
        )
    }
    fn rotate(&mut self, label: &str, input: Id, freqs: &Id, rows: u64) -> Result<Id, VNextError> {
        let mut attributes = vec![("head_dim", uint(HEAD_DIM))];
        let operation = match self.rotary_frequency_layout {
            WanRotaryFrequencyLayout::PerToken => ADJACENT_ROPE_BF16_OPERATION_ID,
            WanRotaryFrequencyLayout::PerAxis => {
                attributes.extend([
                    ("frames", uint(u64::from(self.grid.frames))),
                    ("height", uint(u64::from(self.grid.height))),
                    ("width", uint(u64::from(self.grid.width))),
                    ("temporal_pairs", uint(22)),
                    ("vertical_pairs", uint(21)),
                ]);
                AXIAL_ADJACENT_ROPE_BF16_OPERATION_ID
            }
        };
        self.emit(
            label,
            operation,
            vec![input, freqs.clone()],
            &[rows, WIDTH],
            attributes,
        )
    }
    fn project_kv(
        &mut self,
        prefix: &str,
        z: &Id,
        freqs: &Id,
        rows: u64,
    ) -> Result<(Id, Id), VNextError> {
        let raw = self.w8(
            &format!("{prefix}raw_k"),
            "self_attn.k",
            z,
            rows,
            WIDTH,
            WIDTH,
        )?;
        let normalized = self.norm_rms(
            &format!("{prefix}normalized_k"),
            "self_attn.norm_k",
            raw,
            rows,
        )?;
        let k = self.rotate(&format!("{prefix}k"), normalized, freqs, rows)?;
        let v = self.w8(&format!("{prefix}v"), "self_attn.v", z, rows, WIDTH, WIDTH)?;
        Ok((k, v))
    }

    fn publish_window_pose(
        &mut self,
        x: Id,
        p: &Id,
        freqs: &Id,
        rows: u64,
    ) -> Result<Vec<Id>, VNextError> {
        use crate::wan::animate2::pose_cache::{pose_codec_node, CODES, SCALES};
        let codes = Id::new(CODES)?;
        let scales = Id::new(SCALES)?;
        let restored = Id::new("value.wan.block.window_pose_input")?;
        self.specs
            .insert(codes.clone(), spec(&[rows, WIDTH], ElementType::I8));
        self.specs
            .insert(scales.clone(), spec(&[rows], ElementType::F32));
        self.specs
            .insert(restored.clone(), spec(&[rows, WIDTH], ElementType::Bf16));
        let packed = vec![codes.clone(), scales.clone()];
        self.nodes.push(pose_codec_node(
            ComfyConvRotRowOperation::Pack,
            vec![x],
            packed.clone(),
        )?);
        self.nodes.push(pose_codec_node(
            ComfyConvRotRowOperation::Unpack,
            packed,
            vec![restored.clone()],
        )?);
        let z = self.modulate("window_self_input", &restored, p, 0, rows)?;
        let (k, v) = self.project_kv("", &z, freqs, rows)?;
        Ok(vec![k, v, codes, scales])
    }
    fn modulate(
        &mut self,
        label: &str,
        x: &Id,
        params: &Id,
        offset: u64,
        rows: u64,
    ) -> Result<Id, VNextError> {
        if use_fp32_modulation(rows) {
            let (shift, factor) = MODULATION_PORTS[(offset / 3) as usize];
            let shift = self.input(shift, &[WIDTH], ElementType::F32)?;
            let factor = self.input(factor, &[WIDTH], ElementType::F32)?;
            if self.bf16_io_layer_norm {
                return self.emit(
                    label,
                    LAYER_NORM_F32_AFFINE_BF16_IO_OPERATION_ID,
                    vec![x.clone(), factor, shift],
                    &[rows, WIDTH],
                    vec![epsilon()?],
                );
            }
            let x = self.emit_type(
                &format!("{label}.float"),
                CAST_BF16_TO_F32_OPERATION_ID,
                vec![x.clone()],
                &[rows, WIDTH],
                vec![],
                ElementType::F32,
            )?;
            let norm = self.emit_type(
                &format!("{label}.norm"),
                LAYER_NORM_F32_OPERATION_ID,
                vec![x, factor, shift],
                &[rows, WIDTH],
                vec![epsilon()?],
                ElementType::F32,
            )?;
            return self.emit(
                label,
                CAST_F32_TO_BF16_OPERATION_ID,
                vec![norm],
                &[rows, WIDTH],
                vec![],
            );
        }
        let ones = self.input(ONES, &[WIDTH], ElementType::Bf16)?;
        let zeros = self.input(ZEROS, &[WIDTH], ElementType::Bf16)?;
        let norm = self.emit(
            &format!("{label}.norm"),
            AFFINE_LAYER_NORM_BF16_OPERATION_ID,
            vec![x.clone(), ones, zeros],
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
        grid: c.grid,
        rotary_frequency_layout: c.rotary_frequency_layout,
        layer: c.layer,
        bf16_io_layer_norm: c.bf16_io_layer_norm,
        shared_prefix_attention: c.shared_prefix_attention,
        attention_profile: c.attention,
        inputs: BTreeMap::new(),
        specs: BTreeMap::new(),
        nodes: vec![],
        components: vec![],
        tensors: vec![],
        weights: vec![],
    };
    let x = g.input(X, &[rows, WIDTH], ElementType::Bf16)?;
    let p = if use_fp32_modulation(rows) && matches!(c.branch, Branch::Reproject) {
        Id::new(PARAMS)?
    } else {
        g.input(PARAMS, &[6, WIDTH], ElementType::Bf16)?
    };
    let f = g.input(
        ROPE,
        &[
            c.rotary_frequency_layout.table_rows(c.grid, rows),
            HEAD_DIM / 2,
            2,
        ],
        ElementType::F32,
    )?;
    let window_fill = c.cache_phase == DevicePosePhase::PopulateWindowInt8;
    if window_fill && matches!(c.branch, Branch::Reproject) {
        let outputs = g.publish_window_pose(x, &p, &f, rows)?;
        return g.finish(outputs);
    }
    let z = g.modulate("self_input", &x, &p, 0, rows)?;
    // Pose self-attention keeps its uncompressed Q/K/V. In the windowed INT8
    // prepass only the pose residual is forwarded; generation reads the cache.
    let (k, v) = g.project_kv(if window_fill { "live." } else { "" }, &z, &f, rows)?;
    match c.branch {
        Branch::Reproject => g.finish(vec![k, v]),
        branch => {
            let q = g.w8("raw_q", "self_attn.q", &z, rows, WIDTH, WIDTH)?;
            let q = g.norm_rms("normalized_q", "self_attn.norm_q", q, rows)?;
            let q = g.rotate("q", q, &f, rows)?;
            let (context, self_attn) = match branch {
                Branch::Pose { context } => (
                    context,
                    g.attention("self_attention", q, k.clone(), v.clone(), rows, rows)?,
                ),
                Branch::Generation {
                    context,
                    pose,
                    reference_strength,
                } => (
                    context,
                    g.gen_self(q, k.clone(), v.clone(), c.grid, pose, reference_strength)?,
                ),
                Branch::Reproject => unreachable!(),
            };
            let a = g.w8("self_out", "self_attn.o", &self_attn, rows, WIDTH, WIDTH)?;
            let a = g.residual("self_residual", x.clone(), p.clone(), a, 2, rows)?;
            let context_rows = g.context_rows(c, context)?;
            let cross = g.cross(a, context_rows.clone(), context, rows)?;
            let ff = g.modulate("ffn_input", &cross, &p, 3, rows)?;
            let down = g.feed_forward(&ff, rows, c.feed_forward_chunk_rows)?;
            let out = g.residual("output", cross, p.clone(), down, 5, rows)?;
            let outputs = if window_fill {
                let mut outputs = vec![out];
                outputs.extend(g.publish_window_pose(x, &p, &f, rows)?);
                outputs
            } else if matches!(branch, Branch::Pose { .. }) {
                vec![out, k, v]
            } else if c.forwards_context() {
                let [image, text] = context_rows;
                vec![out, image, text]
            } else {
                vec![out]
            };
            g.finish(outputs)
        }
    }
}
