mod stream;
mod temporal;
use super::{
    invalid,
    topology::{layers, Layer},
    weights, WanVaeConfig, WanVaeFamily, WanVaePhase,
};
use ferrum_runtime::*;
use std::collections::BTreeMap;
pub(super) use temporal::PlaneMap;
use temporal::Window;

type Attributes = BTreeMap<AttributeId, SemanticValue>;
type Specs = BTreeMap<ProgramValueId, ProgramTensorSpec>;
#[derive(Clone)]
struct FrameTensor {
    id: ProgramValueId,
    // A batch of independent spatial frames. Temporal mixing is explicit.
    dims: [u64; 4],
}
#[derive(Default)]
struct Graph {
    phase: WanVaePhase,
    device_history: bool,
    fused_spatial_attention: bool,
    cache_inputs: Specs,
    cache_outputs: Specs,
    nodes: Vec<ProgramNode>,
    specs: Specs,
    maps: BTreeMap<ProgramValueId, PlaneMap>,
}
pub(super) struct Built {
    pub program: ModelProgram,
    pub cache_outputs: Specs,
    pub specs: Specs,
    pub maps: BTreeMap<ProgramValueId, PlaneMap>,
}
fn tensor(dims: impl Into<Vec<u64>>, dtype: ElementType) -> ProgramTensorSpec {
    ProgramTensorSpec {
        dimensions: dims.into(),
        element_type: dtype,
        layout: ResolvedTensorLayout::Contiguous,
    }
}
fn attrs<const N: usize>(values: [(&str, SemanticValue); N]) -> Result<Attributes, VNextError> {
    values
        .into_iter()
        .map(|(n, v)| Ok((AttributeId::new(n)?, v)))
        .collect()
}
fn scale(v: f32) -> Result<SemanticValue, VNextError> {
    // The scale is computed in f64 by the source model and cast to f32 for
    // the operation. Represent precisely that finite f32 binary mantissa.
    let bits = v.to_bits();
    let exponent = (bits >> 23) & 255;
    Ok(SemanticValue::Rational(CanonicalRational::new(
        i64::from((bits & 0x7fffff) | (1 << 23)),
        1u64 << (150 - exponent),
    )?))
}
impl Graph {
    fn emit(
        &mut self,
        n: &str,
        op: &str,
        inputs: Vec<ProgramValueId>,
        dims: impl Into<Vec<u64>>,
        attributes: Attributes,
    ) -> Result<ProgramValueId, VNextError> {
        let id = ProgramValueId::new(format!("value.wan.vae.{n}"))?;
        let spec = tensor(dims, ElementType::Bf16);
        spec.validate(n)?;
        if self.specs.insert(id.clone(), spec).is_some() {
            return Err(invalid("duplicate Wan VAE graph value"));
        }
        self.nodes.push(ProgramNode {
            id: NodeId::new(format!("node.wan.vae.{n}"))?,
            operation_id: OperationId::new(op)?,
            required_version: ContractVersion::new(1, 0),
            work: ProgramNodeWorkSpec::Fixed,
            inputs,
            outputs: vec![id.clone()],
            attributes,
        });
        Ok(id)
    }
    fn image(
        &mut self,
        n: &str,
        op: &str,
        inputs: Vec<ProgramValueId>,
        dims: [u64; 4],
        attrs: Attributes,
    ) -> Result<FrameTensor, VNextError> {
        Ok(FrameTensor {
            id: self.emit(n, op, inputs, dims, attrs)?,
            dims,
        })
    }
    fn conv(
        &mut self,
        n: &str,
        x: &FrameTensor,
        output: u64,
        edge: SpatialKernel,
    ) -> Result<FrameTensor, VNextError> {
        let [t, _, h, w] = x.dims;
        let (stride, padding, mode) = match edge {
            SpatialKernel::Point => (1, [0; 4], Conv2dPaddingMode::ImplicitZero),
            SpatialKernel::Same => (1, [1; 4], Conv2dPaddingMode::ImplicitZero),
            SpatialKernel::Down => (2, [0, 1, 0, 1], Conv2dPaddingMode::ExplicitZero),
        };
        let cfg = attrs([
            ("stride", SemanticValue::Integers(vec![stride; 2])),
            ("dilation", SemanticValue::Integers(vec![1; 2])),
            ("padding", SemanticValue::Integers(padding.to_vec())),
            ("padding_mode", SemanticValue::Text(mode.as_str().into())),
            ("groups", SemanticValue::Unsigned(1)),
        ])?;
        let stride = stride as u64;
        self.image(
            n,
            CONV2D_BF16_OPERATION_ID,
            vec![
                x.id.clone(),
                weights::value(&format!("{n}.weight"))?,
                weights::value(&format!("{n}.bias"))?,
            ],
            [t, output, h / stride, w / stride],
            cfg,
        )
    }
    fn causal(
        &mut self,
        n: &str,
        x: &FrameTensor,
        out: u64,
        k: u64,
    ) -> Result<FrameTensor, VNextError> {
        let staged;
        let x = if k == 1 {
            x
        } else if self.phase != WanVaePhase::Whole {
            staged = self.causal_stream(n, x)?;
            &staged
        } else if x.dims[0] > 1 {
            staged = self.halo(&format!("{n}.history"), x, Window::Causal)?;
            &staged
        } else {
            x
        };
        self.conv(
            n,
            x,
            out,
            if k == 1 {
                SpatialKernel::Point
            } else {
                SpatialKernel::Same
            },
        )
    }
    fn norm(&mut self, n: &str, x: &FrameTensor, image: bool) -> Result<FrameTensor, VNextError> {
        let cfg = attrs([
            (
                "epsilon",
                SemanticValue::Rational(CanonicalRational::new(1, 1_000_000_000_000)?),
            ),
            ("scale", scale((x.dims[1] as f64).sqrt() as f32)?),
            ("bf16_denominator", SemanticValue::Bool(true)),
        ])?;
        self.image(
            n,
            if image {
                CHANNEL_L2_NORM_IMAGE_BF16_OPERATION_ID
            } else {
                CHANNEL_L2_NORM_BF16_OPERATION_ID
            },
            vec![x.id.clone(), weights::value(&format!("{n}.gamma"))?],
            x.dims,
            cfg,
        )
    }
    fn silu(&mut self, n: &str, x: &FrameTensor) -> Result<FrameTensor, VNextError> {
        self.image(
            n,
            SILU_NCHW_BF16_OPERATION_ID,
            vec![x.id.clone()],
            x.dims,
            attrs([])?,
        )
    }
    fn add(
        &mut self,
        n: &str,
        x: &FrameTensor,
        y: &FrameTensor,
    ) -> Result<FrameTensor, VNextError> {
        if x.dims != y.dims {
            return Err(invalid("residual shapes differ"));
        }
        self.image(
            n,
            PLAIN_RESIDUAL_ADD_NCHW_BF16_OPERATION_ID,
            vec![x.id.clone(), y.id.clone()],
            x.dims,
            attrs([])?,
        )
    }
    fn residual(&mut self, n: &str, x: &FrameTensor, out: u64) -> Result<FrameTensor, VNextError> {
        let y = self.norm(&format!("{n}.residual.0"), x, false)?;
        let y = self.silu(&format!("{n}.residual.1"), &y)?;
        let y = self.causal(&format!("{n}.residual.2"), &y, out, 3)?;
        let y = self.norm(&format!("{n}.residual.3"), &y, false)?;
        let y = self.silu(&format!("{n}.residual.4"), &y)?;
        let y = self.causal(&format!("{n}.residual.6"), &y, out, 3)?;
        let shortcut = if x.dims[1] == out {
            x.clone()
        } else {
            self.causal(&format!("{n}.shortcut"), x, out, 1)?
        };
        self.add(n, &y, &shortcut)
    }
    fn attention(&mut self, n: &str, x: &FrameTensor) -> Result<FrameTensor, VNextError> {
        let c = x.dims[1];
        let z = self.norm(&format!("{n}.norm"), x, true)?;
        let qkv = self.conv(&format!("{n}.to_qkv"), &z, c * 3, SpatialKernel::Point)?;
        let z = self.image(
            &format!("{n}.attention"),
            if self.fused_spatial_attention {
                SPATIAL_ATTENTION_FUSED_BF16_OPERATION_ID
            } else {
                SPATIAL_ATTENTION_BF16_OPERATION_ID
            },
            vec![qkv.id],
            x.dims,
            attrs([("scale", scale((1. / (c as f64).sqrt()) as f32)?)])?,
        )?;
        let y = self.conv(&format!("{n}.proj"), &z, c, SpatialKernel::Point)?;
        self.add(n, &y, x)
    }
    fn spatial_gather(
        &mut self,
        n: &str,
        x: &FrameTensor,
        out: u64,
        factor: u64,
    ) -> Result<FrameTensor, VNextError> {
        let [t, _, h, w] = x.dims;
        self.image(
            n,
            SPATIAL_UPSAMPLE_GATHER_BF16_OPERATION_ID,
            vec![x.id.clone()],
            [t, out, h * factor, w * factor],
            attrs([
                ("scale_h", SemanticValue::Unsigned(factor)),
                ("scale_w", SemanticValue::Unsigned(factor)),
                ("channel_stride", SemanticValue::Unsigned(1)),
                (
                    "channel_offsets",
                    SemanticValue::Integers(vec![0; (factor * factor) as usize]),
                ),
            ])?,
        )
    }
}
#[derive(Clone, Copy)]
enum SpatialKernel {
    Point,
    Same,
    Down,
}
pub(super) fn build(c: &WanVaeConfig) -> Result<Built, VNextError> {
    c.validate()?;
    let mut g = Graph {
        phase: c.phase,
        device_history: c.device_history,
        fused_spatial_attention: c.fused_spatial_attention,
        ..Graph::default()
    };
    let mut x = FrameTensor {
        id: ProgramValueId::new(WanVaeFamily::INPUT_ID)?,
        dims: c.input_dims(),
    };
    let mut inputs = BTreeMap::from([(x.id.clone(), tensor(x.dims, ElementType::Bf16))]);
    g.specs = inputs.clone();
    for (n, layer) in layers(c.direction) {
        use Layer::*;
        x = match layer {
            Causal { output, k, .. } => g.causal(&n, &x, output, k)?,
            Residual { output, .. } => g.residual(&n, &x, output)?,
            Attention(_) => g.attention(&n, &x)?,
            Norm(_) => g.norm(&n, &x, false)?,
            Silu => g.silu(&n, &x)?,
            Down { channels, temporal } => {
                let y = g.conv(
                    &format!("{n}.resample.1"),
                    &x,
                    channels,
                    SpatialKernel::Down,
                )?;
                if temporal && g.phase != WanVaePhase::Whole {
                    g.stream_resample(&n, &y, false)?
                } else if temporal && y.dims[0] > 1 {
                    g.resample_time(&n, &y, false)?
                } else {
                    y
                }
            }
            Up { channels, temporal } => {
                if temporal && g.phase != WanVaePhase::Whole {
                    x = g.stream_resample(&n, &x, true)?;
                } else if temporal && x.dims[0] > 1 {
                    x = g.resample_time(&n, &x, true)?;
                }
                let y = g.spatial_gather(&format!("{n}.resample.0"), &x, channels, 2)?;
                g.conv(
                    &format!("{n}.resample.1"),
                    &y,
                    channels / 2,
                    SpatialKernel::Same,
                )?
            }
            Mean => g.spatial_gather(&n, &x, 16, 1)?,
        }
    }
    if x.dims != c.output_dims() || x.id.as_str() != c.output_id() {
        return Err(invalid("unexpected Wan VAE output"));
    }
    let schema = weights::schema(c)?;
    let references = schema
        .tensors
        .iter()
        .zip(&schema.components)
        .map(|(w, component)| {
            Ok(WeightReference {
                weight_id: w.id.clone(),
                value_id: weights::value(&component.external_names[0])?,
                tensor: tensor(w.dimensions.clone(), ElementType::Bf16),
            })
        })
        .collect::<Result<Vec<_>, VNextError>>()?;
    for id in g.maps.keys() {
        inputs.insert(id.clone(), g.specs[id].clone());
    }
    let mut states = Vec::new();
    for (id, tensor) in g.cache_inputs {
        if c.device_history {
            let layer = id
                .as_str()
                .strip_prefix("value.wan.vae.cache.in.")
                .ok_or_else(|| invalid("invalid VAE history input"))?;
            states.push(StateSpec {
                id: StateId::new(format!("state.wan.vae.{layer}"))?,
                value_id: id,
                tensor,
                lifetime: StateLifetime::Request,
                capacity_demand: StateCapacityDemand::FixedPerScope,
                initialization: StateInitialization::None,
                checkpoint: StateCheckpointCapability::Unsupported,
            });
        } else {
            inputs.insert(id, tensor);
        }
    }
    let mut output_ids = vec![x.id];
    output_ids.extend(g.cache_outputs.keys().cloned());
    let program = ModelProgram::new(
        ModelFamilyId::new(WanVaeFamily::FAMILY_ID)?,
        inputs.keys().cloned().collect(),
        vec![ProgramBlock {
            id: "block.wan.vae".into(),
            nodes: g.nodes,
        }],
        states,
        references,
        output_ids,
    )?
    .with_input_tensor_specs(inputs)?;
    Ok(Built {
        program,
        cache_outputs: g.cache_outputs,
        specs: g.specs,
        maps: g.maps,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wan::vae::WanVaeDirection;
    #[test]
    fn fused_spatial_attention_uses_a_separate_graph_contract_and_preserves_old_config() {
        for phase in [WanVaePhase::First, WanVaePhase::Continue] {
            for direction in [WanVaeDirection::Encode, WanVaeDirection::Decode] {
                let mut c = WanVaeConfig::stream_chunk(direction, phase, 576, 1024).unwrap();
                let old_wire = serde_json::to_value(c).unwrap();
                assert!(old_wire.get("fused_spatial_attention").is_none());
                let old: WanVaeConfig = serde_json::from_value(old_wire).unwrap();
                assert_eq!(c, old);
                c.fused_spatial_attention = true;
                assert_ne!(c.profile_id(), old.profile_id());
                let operations = |v: &WanVaeConfig| {
                    build(v)
                        .unwrap()
                        .program
                        .blocks()
                        .iter()
                        .flat_map(|b| &b.nodes)
                        .filter(|n| n.id.as_str().ends_with(".attention"))
                        .map(|n| n.operation_id.to_string())
                        .collect::<Vec<_>>()
                };
                assert_eq!(operations(&old), [SPATIAL_ATTENTION_BF16_OPERATION_ID]);
                assert_eq!(operations(&c), [SPATIAL_ATTENTION_FUSED_BF16_OPERATION_ID]);
            }
        }
    }
    #[test]
    fn internal_rank_views_preserve_distinct_recurrent_state_boundaries() {
        for direction in [WanVaeDirection::Encode, WanVaeDirection::Decode] {
            let mut config =
                WanVaeConfig::stream_chunk(direction, WanVaePhase::Continue, 32, 32).unwrap();
            config.device_history = true;
            let graph = build(&config).unwrap();
            let nodes = graph.program.blocks().iter().flat_map(|b| &b.nodes);
            let mut has_internal_view = false;
            for node in nodes {
                let op = node.operation_id.as_str();
                if op == MERGE_LEADING_BATCH_BF16_VIEW_OPERATION_ID
                    || op == SPLIT_LEADING_BATCH_BF16_VIEW_OPERATION_ID
                {
                    has_internal_view = true;
                    assert!(node
                        .outputs
                        .iter()
                        .all(|id| !graph.cache_outputs.contains_key(id)));
                }
                if node
                    .outputs
                    .iter()
                    .any(|id| graph.cache_outputs.contains_key(id))
                {
                    assert_eq!(op, MERGE_LEADING_BATCH_BF16_OPERATION_ID);
                }
                if node
                    .inputs
                    .iter()
                    .any(|id| id.as_str().starts_with("value.wan.vae.cache.in."))
                {
                    assert_eq!(op, BATCHED_ROW_CONCAT_BF16_OPERATION_ID);
                }
            }
            assert!(has_internal_view);
        }
    }

    #[test]
    fn original_first_and_subsequent_frames_build_both_directions() {
        for (t, latent) in [(1, 1), (5, 2), (9, 3)] {
            let enc = WanVaeConfig::new(WanVaeDirection::Encode, t, 832, 480).unwrap();
            let dec = WanVaeConfig::new(WanVaeDirection::Decode, t, 832, 480).unwrap();
            assert_eq!(enc.output_dims(), [latent, 16, 104, 60]);
            assert_eq!(dec.input_dims(), enc.output_dims());
            for config in [&enc, &dec] {
                let plan = build(config).unwrap();
                let output = ProgramValueId::new(config.output_id()).unwrap();
                assert_eq!(plan.specs[&output].dimensions, config.output_dims());
                assert_eq!(plan.maps.is_empty(), t == 1);
                let schema = weights::schema(config).unwrap();
                for name in [
                    "encoder.downsamples.5.time_conv.weight",
                    "decoder.upsamples.3.time_conv.weight",
                ] {
                    let expected = t > 1
                        && name.starts_with(if config.direction == WanVaeDirection::Encode {
                            "encoder"
                        } else {
                            "decoder"
                        });
                    assert_eq!(
                        schema
                            .components
                            .iter()
                            .any(|w| w.external_names[0] == name),
                        expected
                    );
                }
            }
        }
    }
}
