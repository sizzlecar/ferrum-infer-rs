use super::checkpoint::{CLASS, PATCH, POSITION};
use super::weights::{schema, weight_value};
use super::{invalid, Architecture, ClipVisionFamily, ClipVisionPatchPrecision};
use ferrum_runtime::*;
use std::collections::BTreeMap;

type Attributes = BTreeMap<AttributeId, SemanticValue>;
type Specs = BTreeMap<ProgramValueId, ProgramTensorSpec>;

fn attrs<const N: usize>(entries: [(&str, SemanticValue); N]) -> Result<Attributes, VNextError> {
    entries
        .into_iter()
        .map(|(key, value)| Ok((AttributeId::new(key)?, value)))
        .collect()
}
fn tensor(dimensions: Vec<u64>) -> ProgramTensorSpec {
    ProgramTensorSpec {
        dimensions,
        element_type: ElementType::F32,
        layout: ResolvedTensorLayout::Contiguous,
    }
}
struct Graph {
    nodes: Vec<ProgramNode>,
    specs: Specs,
    rows: u64,
}
impl Graph {
    fn emit(
        &mut self,
        name: &str,
        op: &str,
        inputs: Vec<ProgramValueId>,
        dimensions: Vec<u64>,
        attributes: Attributes,
    ) -> Result<ProgramValueId, VNextError> {
        let output = ProgramValueId::new(format!("value.clip_vision.{name}"))?;
        let spec = tensor(dimensions);
        spec.validate(name)?;
        if self.specs.insert(output.clone(), spec).is_some() {
            return Err(invalid("duplicate CLIP value"));
        }
        self.nodes.push(ProgramNode {
            id: NodeId::new(format!("node.clip_vision.{name}"))?,
            operation_id: OperationId::new(op)?,
            required_version: ContractVersion::new(1, 0),
            work: ProgramNodeWorkSpec::Fixed,
            inputs,
            outputs: vec![output.clone()],
            attributes,
        });
        Ok(output)
    }
    fn affine(
        &mut self,
        name: &str,
        x: &ProgramValueId,
        prefix: &str,
        k: u64,
        n: u64,
    ) -> Result<ProgramValueId, VNextError> {
        self.emit(
            name,
            AFFINE_LINEAR_F32_OPERATION_ID,
            vec![
                x.clone(),
                weight_value(&format!("{prefix}.weight"))?,
                weight_value(&format!("{prefix}.bias"))?,
            ],
            vec![self.rows, n],
            attrs([
                ("in_features", SemanticValue::Unsigned(k)),
                ("out_features", SemanticValue::Unsigned(n)),
            ])?,
        )
    }
    fn norm(
        &mut self,
        name: &str,
        x: &ProgramValueId,
        prefix: &str,
        h: u64,
    ) -> Result<ProgramValueId, VNextError> {
        self.emit(
            name,
            LAYER_NORM_F32_OPERATION_ID,
            vec![
                x.clone(),
                weight_value(&format!("{prefix}.weight"))?,
                weight_value(&format!("{prefix}.bias"))?,
            ],
            vec![self.rows, h],
            attrs([(
                "epsilon",
                SemanticValue::Rational(CanonicalRational::new(1, 100_000)?),
            )])?,
        )
    }
    fn add(
        &mut self,
        name: &str,
        x: ProgramValueId,
        y: ProgramValueId,
        h: u64,
    ) -> Result<ProgramValueId, VNextError> {
        self.emit(
            name,
            PLAIN_RESIDUAL_ADD_F32_OPERATION_ID,
            vec![x, y],
            vec![self.rows, h],
            Attributes::new(),
        )
    }
}

pub(super) fn build(
    a: Architecture,
    precision: ClipVisionPatchPrecision,
) -> Result<(ModelProgram, Specs), VNextError> {
    let rows = a.tokens() as u64;
    let h = a.hidden as u64;
    let m = a.inner as u64;
    let d = h / a.heads as u64;
    let k = (3 * a.patch * a.patch) as u64;
    let input = ProgramValueId::new(precision.patches_id())?;
    let inputs = BTreeMap::from([(input.clone(), tensor(vec![rows - 1, k]))]);
    let mut g = Graph {
        nodes: Vec::new(),
        specs: inputs.clone(),
        rows,
    };
    let patches = g.emit(
        "patch_embedding",
        DENSE_LINEAR_F32_OPERATION_ID,
        vec![input.clone(), weight_value(PATCH)?],
        vec![rows - 1, h],
        attrs([
            ("in_features", SemanticValue::Unsigned(k)),
            ("out_features", SemanticValue::Unsigned(h)),
        ])?,
    )?;
    let tokens = g.emit(
        "prepend_cls",
        BATCHED_SUFFIX_APPEND_F32_OPERATION_ID,
        vec![weight_value(CLASS)?, patches],
        vec![rows, h],
        attrs([
            ("batch", SemanticValue::Unsigned(1)),
            ("zero_rows", SemanticValue::Unsigned(0)),
        ])?,
    )?;
    let embedded = g.add("position_add", tokens, weight_value(POSITION)?, h)?;
    let mut x = g.norm("pre_norm", &embedded, "vision_model.pre_layrnorm", h)?;
    let scale =
        CanonicalRational::from_decimal_str(&((1.0 / (d as f64).sqrt()) as f32).to_string())?;
    let attention = attrs([
        ("sequence_length", SemanticValue::Unsigned(rows)),
        ("head_dim", SemanticValue::Unsigned(d)),
        ("scale", SemanticValue::Rational(scale)),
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
    ])?;
    // The upstream encoder indexes a negative intermediate after completing
    // each block. -2 in 32 blocks selects the residual after block 30.
    for layer in 0..a.layers - 1 {
        let prefix = format!("vision_model.encoder.layers.{layer}");
        let node = |suffix: &str| format!("layer.{layer}.{suffix}");
        let w = |suffix: &str| format!("{prefix}.{suffix}");
        let norm = g.norm(&node("norm1"), &x, &w("layer_norm1"), h)?;
        let mut qkv = Vec::with_capacity(3);
        for name in ["q_proj", "k_proj", "v_proj"] {
            qkv.push(g.affine(&node(name), &norm, &w(&format!("self_attn.{name}")), h, h)?);
        }
        let attn = g.emit(
            &node("attention"),
            STRUCTURED_GQA_ATTENTION_F32_OPERATION_ID,
            qkv,
            vec![rows, h],
            attention.clone(),
        )?;
        let attn = g.affine(&node("out_proj"), &attn, &w("self_attn.out_proj"), h, h)?;
        x = g.add(&node("attn_residual"), x, attn, h)?;
        let norm = g.norm(&node("norm2"), &x, &w("layer_norm2"), h)?;
        let fc = g.affine(&node("fc1"), &norm, &w("mlp.fc1"), h, m)?;
        let gelu = g.emit(
            &node("gelu"),
            GELU_ERF_F32_OPERATION_ID,
            vec![fc],
            vec![rows, m],
            Attributes::new(),
        )?;
        let update = g.affine(&node("fc2"), &gelu, &w("mlp.fc2"), m, h)?;
        let output = if layer + 2 == a.layers {
            "penultimate".to_string()
        } else {
            node("output")
        };
        x = g.add(&output, x, update, h)?;
    }
    let stored = schema(a)?;
    let weights = stored
        .tensors
        .iter()
        .zip(&stored.components)
        .map(|(w, c)| {
            Ok(WeightReference {
                weight_id: w.id.clone(),
                value_id: weight_value(&c.external_names[0])?,
                tensor: tensor(w.dimensions.clone()),
            })
        })
        .collect::<Result<Vec<_>, VNextError>>()?;
    let program = ModelProgram::new(
        ModelFamilyId::new(ClipVisionFamily::FAMILY_ID)?,
        vec![input],
        vec![ProgramBlock {
            id: "block.clip_vision".into(),
            nodes: g.nodes,
        }],
        vec![],
        weights,
        vec![x],
    )?
    .with_input_tensor_specs(inputs)?;
    Ok((program, g.specs))
}
