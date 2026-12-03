use super::*;
type Id = ProgramValueId;
type SpecMap = BTreeMap<Id, ProgramTensorSpec>;
pub(super) struct Graph {
    pub program: ModelProgram,
    pub weights: WeightSchema,
    pub specs: SpecMap,
}
#[derive(Default)]
struct Builder {
    inputs: SpecMap,
    specs: SpecMap,
    nodes: Vec<ProgramNode>,
    references: Vec<WeightReference>,
    components: Vec<WeightComponentSpec>,
    tensors: Vec<WeightTensorSpec>,
}
fn spec(dims: &[u64], element_type: ElementType) -> ProgramTensorSpec {
    ProgramTensorSpec {
        dimensions: dims.to_vec(),
        element_type,
        layout: ResolvedTensorLayout::Contiguous,
    }
}
impl Builder {
    fn input(&mut self, name: &str, dims: &[u64], ty: ElementType) -> Result<Id, VNextError> {
        let id = Id::new(name)?;
        let s = spec(dims, ty);
        self.inputs.insert(id.clone(), s.clone());
        self.specs.insert(id.clone(), s);
        Ok(id)
    }
    fn weight(&mut self, name: String, dims: &[u64], ty: ElementType) -> Result<Id, VNextError> {
        let id = Id::new(format!("value.wan.projections.weights.{name}"))?;
        let component = WeightId::new(format!("component.wan.projections.{name}"))?;
        let weight = WeightId::new(format!("weight.wan.projections.{name}"))?;
        self.components.push(WeightComponentSpec {
            id: component.clone(),
            role: WeightComponentRole::Values,
            external_names: vec![name],
            dimensions: dims.to_vec(),
            encoding: WeightEncoding::Dense { element_type: ty },
            required: true,
        });
        self.tensors.push(WeightTensorSpec {
            id: weight.clone(),
            dimensions: dims.to_vec(),
            logical_element_type: ty,
            physical_layout: PhysicalWeightLayout::Dense {
                component_id: component,
            },
            required: true,
        });
        self.references.push(WeightReference {
            weight_id: weight,
            value_id: id.clone(),
            tensor: spec(dims, ty),
        });
        Ok(id)
    }
    fn emit(
        &mut self,
        name: &str,
        op: &str,
        inputs: Vec<Id>,
        dims: &[u64],
        ty: ElementType,
        attrs: Vec<(&str, SemanticValue)>,
    ) -> Result<Id, VNextError> {
        let id = Id::new(format!("value.wan.projections.{name}"))?;
        self.specs.insert(id.clone(), spec(dims, ty));
        self.nodes.push(ProgramNode {
            id: NodeId::new(format!("node.wan.projections.{name}"))?,
            operation_id: OperationId::new(op)?,
            required_version: VERSION,
            inputs,
            outputs: vec![id.clone()],
            work: ProgramNodeWorkSpec::Fixed,
            attributes: attrs
                .into_iter()
                .map(|(k, v)| Ok((AttributeId::new(k)?, v)))
                .collect::<Result<_, VNextError>>()?,
        });
        Ok(id)
    }
    fn affine(
        &mut self,
        label: &str,
        module: &str,
        x: Id,
        rows: u64,
        k: u64,
        n: u64,
    ) -> Result<Id, VNextError> {
        let patch = module == "patch_embedding";
        let ty = if patch {
            ElementType::F32
        } else {
            ElementType::Bf16
        };
        let w = self.weight(format!("{module}.weight"), &[n, k], ty)?;
        let b = self.weight(format!("{module}.bias"), &[n], ty)?;
        let op = if patch {
            AFFINE_LINEAR_F32_TO_BF16_OPERATION_ID
        } else {
            AFFINE_LINEAR_BF16_OPERATION_ID
        };
        self.emit(
            label,
            op,
            vec![x, w, b],
            &[rows, n],
            ElementType::Bf16,
            vec![
                ("in_features", SemanticValue::Unsigned(k)),
                ("out_features", SemanticValue::Unsigned(n)),
            ],
        )
    }
    fn norm(
        &mut self,
        label: &str,
        module: &str,
        x: Id,
        rows: u64,
        d: u64,
    ) -> Result<Id, VNextError> {
        let w = self.weight(format!("{module}.weight"), &[d], ElementType::Bf16)?;
        let b = self.weight(format!("{module}.bias"), &[d], ElementType::Bf16)?;
        self.emit(
            label,
            AFFINE_LAYER_NORM_BF16_OPERATION_ID,
            vec![x, w, b],
            &[rows, d],
            ElementType::Bf16,
            vec![
                ("hidden_size", SemanticValue::Unsigned(d)),
                (
                    "epsilon",
                    SemanticValue::Rational(CanonicalRational::new(1, 100_000)?),
                ),
            ],
        )
    }
    fn head_modulation(&mut self, x: Id, rows: u64) -> Result<Id, VNextError> {
        if use_fp32_modulation(rows) {
            let factor = self.input(HEAD_FACTOR, &[WIDTH], ElementType::F32)?;
            let shift = self.input(HEAD_SHIFT, &[WIDTH], ElementType::F32)?;
            let dims = &[rows, WIDTH];
            let hidden = self.emit(
                "head_float",
                CAST_BF16_TO_F32_OPERATION_ID,
                vec![x],
                dims,
                ElementType::F32,
                vec![],
            )?;
            let norm = self.emit(
                "head_norm",
                LAYER_NORM_F32_OPERATION_ID,
                vec![hidden, factor, shift],
                dims,
                ElementType::F32,
                vec![(
                    "epsilon",
                    SemanticValue::Rational(CanonicalRational::new(1, 1_000_000)?),
                )],
            )?;
            return self.emit(
                "head_modulated",
                CAST_F32_TO_BF16_OPERATION_ID,
                vec![norm],
                dims,
                ElementType::Bf16,
                vec![],
            );
        }
        let gamma = self.input(UNIT_GAMMA, &[WIDTH], ElementType::Bf16)?;
        let beta = self.input(ZERO_BETA, &[WIDTH], ElementType::Bf16)?;
        let shift = self.input(HEAD_SHIFT, &[1, WIDTH], ElementType::Bf16)?;
        let factor = self.input(HEAD_FACTOR, &[1, WIDTH], ElementType::Bf16)?;
        let n = self.emit(
            "head_norm",
            AFFINE_LAYER_NORM_BF16_OPERATION_ID,
            vec![x, gamma, beta],
            &[rows, WIDTH],
            ElementType::Bf16,
            vec![
                ("hidden_size", SemanticValue::Unsigned(WIDTH)),
                (
                    "epsilon",
                    SemanticValue::Rational(CanonicalRational::new(1, 1_000_000)?),
                ),
            ],
        )?;
        let shift = self.emit(
            "head_shift_rows",
            ROW_GATHER_BF16_OPERATION_ID,
            vec![shift],
            &[rows, WIDTH],
            ElementType::Bf16,
            vec![
                ("batch", SemanticValue::Unsigned(1)),
                ("column_start", SemanticValue::Unsigned(0)),
                ("column_count", SemanticValue::Unsigned(WIDTH)),
                ("run_lengths", SemanticValue::Integers(vec![rows as i64])),
                ("source_starts", SemanticValue::Integers(vec![0])),
                ("source_batch_strides", SemanticValue::Integers(vec![0])),
                ("source_row_strides", SemanticValue::Integers(vec![0])),
            ],
        )?;
        self.emit(
            "head_modulated",
            ADDCMUL_FMA_BF16_OPERATION_ID,
            vec![shift, factor, n],
            &[rows, WIDTH],
            ElementType::Bf16,
            vec![("broadcast", SemanticValue::Text("row".into()))],
        )
    }
    fn nonlinear(&mut self, label: &str, op: &str, x: Id, dims: &[u64]) -> Result<Id, VNextError> {
        let x = self.emit(
            &format!("{label}.widen"),
            CAST_BF16_TO_F32_OPERATION_ID,
            vec![x],
            dims,
            ElementType::F32,
            vec![],
        )?;
        let x = self.emit(
            &format!("{label}.f32"),
            op,
            vec![x],
            dims,
            ElementType::F32,
            vec![],
        )?;
        self.emit(
            label,
            CAST_F32_TO_BF16_OPERATION_ID,
            vec![x],
            dims,
            ElementType::Bf16,
            vec![],
        )
    }
}
pub(super) fn build(config: WanProjection) -> Result<Graph, VNextError> {
    config.validate()?;
    let mut b = Builder::default();
    let outputs = match config {
        WanProjection::Patch { grid } => {
            let rows = grid.rows().map_err(invalid)?;
            let x = b.input(PATCHES, &[rows, 144], ElementType::F32)?;
            vec![b.affine("patch_output", "patch_embedding", x, rows, 144, WIDTH)?]
        }
        WanProjection::Head { grid } | WanProjection::HeadFromState { grid } => {
            let rows = grid.rows().map_err(invalid)?;
            let x = b.input(HEAD_INPUT, &[rows, WIDTH], ElementType::Bf16)?;
            let x = b.head_modulation(x, rows)?;
            vec![b.affine("head_output", "head.head", x, rows, WIDTH, 64)?]
        }
        WanProjection::Timestep => {
            let x = b.input(TIMESTEP, &[1, 256], ElementType::Bf16)?;
            let x = b.affine("time_hidden", "time_embedding.0", x, 1, 256, WIDTH)?;
            let x = b.nonlinear("time_silu", SILU_F32_OPERATION_ID, x, &[1, WIDTH])?;
            let e = b.affine("time_embedding", "time_embedding.2", x, 1, WIDTH, WIDTH)?;
            let x = b.nonlinear(
                "time_project_silu",
                SILU_F32_OPERATION_ID,
                e.clone(),
                &[1, WIDTH],
            )?;
            let e0 = b.affine(
                "time_projection",
                "time_projection.1",
                x,
                1,
                WIDTH,
                6 * WIDTH,
            )?;
            vec![e, e0]
        }
        WanProjection::Context { text_rows } => {
            let rows = u64::from(text_rows);
            let text = b.input(TEXT, &[rows, 4096], ElementType::Bf16)?;
            let image = b.input(IMAGE, &[257, 1280], ElementType::Bf16)?;
            let t = b.affine("text_hidden", "text_embedding.0", text, rows, 4096, WIDTH)?;
            let t = b.nonlinear("text_gelu", GELU_TANH_F32_OPERATION_ID, t, &[rows, WIDTH])?;
            let t = b.affine("text_output", "text_embedding.2", t, rows, WIDTH, WIDTH)?;
            let i = b.norm("image_norm", "img_emb.proj.0", image, 257, 1280)?;
            let i = b.affine("image_hidden", "img_emb.proj.1", i, 257, 1280, 1280)?;
            let i = b.emit(
                "image_gelu",
                GELU_ERF_BF16_OPERATION_ID,
                vec![i],
                &[257, 1280],
                ElementType::Bf16,
                vec![],
            )?;
            let i = b.affine("image_proj", "img_emb.proj.3", i, 257, 1280, WIDTH)?;
            let i = b.norm("image_output", "img_emb.proj.4", i, 257, WIDTH)?;
            vec![b.emit(
                "context",
                BATCHED_ROW_CONCAT_BF16_OPERATION_ID,
                vec![i, t],
                &[257 + rows, WIDTH],
                ElementType::Bf16,
                vec![("batch", SemanticValue::Unsigned(1))],
            )?]
        }
    };
    let family = ModelFamilyId::new(FAMILY)?;
    let weights = WeightSchema {
        format_id: WeightFormatId::new("weight-format.safetensors.dense")?,
        layout_id: WeightLayoutId::new("weight-layout.wan.projections")?,
        version: VERSION,
        components: b.components,
        tensors: b.tensors,
    };
    weights.validate(&family)?;
    let states = if matches!(config, WanProjection::HeadFromState { .. }) {
        let value_id = Id::new(HEAD_INPUT)?;
        let tensor = b
            .inputs
            .remove(&value_id)
            .ok_or_else(|| invalid("missing velocity head input"))?;
        vec![StateSpec {
            id: StateId::new("state.wan.projections.head_input")?,
            value_id,
            tensor,
            lifetime: StateLifetime::Request,
            capacity_demand: StateCapacityDemand::FixedPerScope,
            initialization: StateInitialization::None,
            checkpoint: StateCheckpointCapability::Unsupported,
        }]
    } else {
        vec![]
    };
    let program = ModelProgram::new(
        family,
        b.inputs.keys().cloned().collect(),
        vec![ProgramBlock {
            id: "block.wan.projections".into(),
            nodes: b.nodes,
        }],
        states,
        b.references,
        outputs,
    )?
    .with_input_tensor_specs(b.inputs)?;
    Ok(Graph {
        program,
        weights,
        specs: b.specs,
    })
}
