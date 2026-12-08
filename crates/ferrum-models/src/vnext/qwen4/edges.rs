//! The exact BF16 decoder entry and exit. Intermediate block states are real
//! external boundaries here; neither fragment is a standalone language model.
use super::config::{checked_product, invalid, Qwen4DecoderConfig};
use ferrum_quantization::SafetensorsArchive;
use ferrum_runtime::*;
use ferrum_types::Result;
use safetensors::Dtype;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen4DecoderEdge {
    /// IDs -> embeddings -> repeated streams -> input to the first attention.
    Input,
    /// Last block's materialized streams -> final mixer -> last-token logits.
    Output,
    /// Materialized residual streams enter this sublayer after any PLE injection.
    GatedDelta { layer: usize },
    /// QSA for a sequence whose entire context fits the checkpoint indexer budget.
    IndexedWithinBudget { layer: usize },
    /// The standalone MLP takes the output of the MLP hyper-connection mixer.
    Moe {
        layer: usize,
        weights: Qwen4MoeWeights,
    },
}

pub struct Qwen4EdgeProgram {
    pub program: ModelProgram,
    pub weights: WeightSchema,
    pub(super) source_shapes: BTreeMap<String, (Dtype, Vec<u64>)>,
}

fn tensor(dimensions: Vec<u64>, element_type: ElementType) -> ProgramTensorSpec {
    ProgramTensorSpec {
        dimensions,
        element_type,
        layout: ResolvedTensorLayout::Contiguous,
    }
}

fn value(name: &str) -> std::result::Result<ProgramValueId, VNextError> {
    ProgramValueId::new(format!("value.qwen4.{name}"))
}

fn node(
    name: &str,
    operation: &str,
    inputs: Vec<ProgramValueId>,
    outputs: Vec<ProgramValueId>,
    attributes: BTreeMap<AttributeId, SemanticValue>,
) -> std::result::Result<ProgramNode, VNextError> {
    Ok(ProgramNode {
        id: NodeId::new(format!("node.qwen4.{name}"))?,
        operation_id: OperationId::new(operation)?,
        required_version: ContractVersion::new(1, 0),
        work: ProgramNodeWorkSpec::tokens(inputs[0].clone(), 0),
        inputs,
        outputs,
        attributes,
    })
}

#[derive(Default)]
struct EdgeBuilder {
    mrope_offsets: Option<ProgramValueId>,
    components: Vec<WeightComponentSpec>,
    tensors: Vec<WeightTensorSpec>,
    references: Vec<WeightReference>,
    nodes: Vec<ProgramNode>,
    dimensions: BTreeMap<NodeId, BTreeMap<String, u64>>,
    states: Vec<StateSpec>,
    source_shapes: BTreeMap<String, (Dtype, Vec<u64>)>,
}

impl EdgeBuilder {
    fn push_with_dimension(&mut self, node: ProgramNode, symbol: &str, extent: u64) {
        self.dimensions.insert(
            node.id.clone(),
            BTreeMap::from([(symbol.to_owned(), extent)]),
        );
        self.nodes.push(node);
    }

    fn weight(
        &mut self,
        name: &str,
        dimensions: Vec<u64>,
    ) -> std::result::Result<ProgramValueId, VNextError> {
        self.bind(
            name,
            vec![(name.to_owned(), dimensions.clone())],
            dimensions.clone(),
            dimensions,
            ElementType::Bf16,
        )
    }

    fn bind(
        &mut self,
        name: &str,
        sources: Vec<(String, Vec<u64>)>,
        component_dimensions: Vec<u64>,
        logical_dimensions: Vec<u64>,
        dtype: ElementType,
    ) -> std::result::Result<ProgramValueId, VNextError> {
        let source_dtype = match dtype {
            ElementType::Bf16 => Dtype::BF16,
            ElementType::U8 => Dtype::U8,
            ElementType::F32 => Dtype::F32,
            _ => {
                return Err(VNextError::InvalidExecutionPlan {
                    reason: format!("unsupported Qwen4 checkpoint element type {dtype:?}"),
                })
            }
        };
        self.bind_physical(
            name,
            sources,
            component_dimensions,
            logical_dimensions,
            dtype,
            source_dtype,
        )
    }

    fn bind_physical(
        &mut self,
        name: &str,
        sources: Vec<(String, Vec<u64>)>,
        component_dimensions: Vec<u64>,
        logical_dimensions: Vec<u64>,
        dtype: ElementType,
        source_dtype: Dtype,
    ) -> std::result::Result<ProgramValueId, VNextError> {
        let id = WeightId::new(format!("weight.qwen4.{name}"))?;
        let component_id = WeightId::new(format!("component.qwen4.{name}"))?;
        let value_id = value(&format!("weight.{name}"))?;
        let physical_layout = crate::vnext::weight_layout::dense_or_reshaped_layout(
            "family.qwen4.decoder",
            component_id.clone(),
            &component_dimensions,
            &logical_dimensions,
        )?;
        let external_names = sources.iter().map(|(n, _)| n.to_owned()).collect();
        self.source_shapes.extend(
            sources
                .into_iter()
                .map(|(name, shape)| (name, (source_dtype, shape))),
        );
        self.components.push(WeightComponentSpec {
            id: component_id,
            role: WeightComponentRole::Values,
            external_names,
            dimensions: component_dimensions,
            encoding: WeightEncoding::Dense {
                element_type: dtype,
            },
            required: true,
        });
        self.tensors.push(WeightTensorSpec {
            id: id.clone(),
            dimensions: logical_dimensions.clone(),
            logical_element_type: dtype,
            physical_layout,
            required: true,
        });
        self.references.push(WeightReference {
            weight_id: id,
            value_id: value_id.clone(),
            tensor: tensor(logical_dimensions, dtype),
        });
        Ok(value_id)
    }

    fn mix(
        &mut self,
        config: &Qwen4DecoderConfig,
        scope: &str,
        op: HyperConnectionOp,
        input: ProgramValueId,
        outputs: Vec<ProgramValueId>,
    ) -> std::result::Result<(), VNextError> {
        let hyper = config.hyper_size;
        let rank = config.text.hc_lowrank;
        let mut inputs = vec![
            input,
            self.weight(&format!("{scope}.hc_norm.weight"), vec![hyper])?,
            self.weight(
                &format!("{scope}.input_mix_weight_down.weight"),
                vec![rank, hyper],
            )?,
            self.weight(
                &format!("{scope}.input_mix_weight_up.weight"),
                vec![hyper, rank],
            )?,
        ];
        if op == HyperConnectionOp::Mix {
            inputs.push(self.weight(
                &format!("{scope}.block_inject_weight.weight"),
                vec![config.text.hc_count, hyper],
            )?);
        }
        let mut attrs = hyper_attributes(config)?;
        attrs.insert(AttributeId::new("low_rank")?, SemanticValue::Unsigned(rank));
        attrs.insert(
            AttributeId::new("epsilon")?,
            SemanticValue::Rational(config.epsilon),
        );
        self.push_with_dimension(
            node(
                &format!("{scope}.mix"),
                op.operation_id(),
                inputs,
                outputs,
                attrs,
            )?,
            "hidden_size",
            config.text.hidden_size,
        );
        Ok(())
    }
}

fn hyper_attributes(
    c: &Qwen4DecoderConfig,
) -> std::result::Result<BTreeMap<AttributeId, SemanticValue>, VNextError> {
    Ok(BTreeMap::from([
        (
            AttributeId::new("hidden_size")?,
            SemanticValue::Unsigned(c.text.hidden_size),
        ),
        (
            AttributeId::new("stream_count")?,
            SemanticValue::Unsigned(c.text.hc_count),
        ),
        (
            AttributeId::new("hyper_size")?,
            SemanticValue::Unsigned(c.hyper_size),
        ),
    ]))
}

impl Qwen4DecoderConfig {
    pub fn bf16_edge(&self, edge: Qwen4DecoderEdge, tokens: u64) -> Result<Qwen4EdgeProgram> {
        if tokens == 0 || tokens > self.maximum_sequence_tokens() {
            return Err(invalid("edge token count is outside the decoder context"));
        }
        if edge == Qwen4DecoderEdge::Input && self.has_ple(0) {
            return Err(invalid(
                "this decoder entry requires PLE before its first hyper-connection",
            ));
        }
        if let Qwen4DecoderEdge::GatedDelta { layer } = edge {
            if self.layers().get(layer) != Some(&super::Qwen4Attention::GatedDeltaNet) {
                return Err(invalid("requested layer is not Gated DeltaNet"));
            }
        }
        if let Qwen4DecoderEdge::IndexedWithinBudget { layer } = edge {
            if self.layers().get(layer) != Some(&super::Qwen4Attention::Indexed)
                || tokens > self.text.indexer_budget
            {
                return Err(invalid(
                    "expected indexed attention within the checkpoint token budget",
                ));
            }
        }
        if let Qwen4DecoderEdge::Moe { layer, .. } = edge {
            if layer >= self.layers().len() {
                return Err(invalid("requested MoE layer does not exist"));
            }
        }
        checked_product(&[tokens, self.hyper_size])?;
        self.build_bf16_edge(edge, tokens).map_err(invalid)
    }

    fn build_bf16_edge(
        &self,
        edge: Qwen4DecoderEdge,
        tokens: u64,
    ) -> std::result::Result<Qwen4EdgeProgram, VNextError> {
        let mut builder = EdgeBuilder::default();
        let hidden = self.text.hidden_size;
        let (scope, input, spec, outputs) = match edge {
            Qwen4DecoderEdge::Input => {
                let ids = value("token_ids")?;
                let hyper = builder.embedding(self, ids.clone())?;
                let mixed = value("first_attention_input")?;
                let gates = value("first_attention_injection")?;
                builder.mix(
                    self,
                    "model.language_model.layers.0.attn_hyper_connection",
                    HyperConnectionOp::Mix,
                    hyper.clone(),
                    vec![mixed.clone(), gates.clone()],
                )?;
                (
                    "entry",
                    ids,
                    tensor(vec![tokens], ElementType::U32),
                    vec![hyper, mixed, gates],
                )
            }
            Qwen4DecoderEdge::Moe { layer, weights } => {
                let mixed = value("mlp.mixed")?;
                let result = value("mlp.output")?;
                match weights {
                    Qwen4MoeWeights::Bf16 => {
                        builder.moe(self, layer, mixed.clone(), result.clone())?
                    }
                    Qwen4MoeWeights::ModelOptNvfp4 => {
                        builder.nvfp4_moe(self, layer, mixed.clone(), result.clone())?
                    }
                }
                (
                    match weights {
                        Qwen4MoeWeights::Bf16 => "moe",
                        Qwen4MoeWeights::ModelOptNvfp4 => "moe_nvfp4",
                    },
                    mixed,
                    tensor(vec![tokens, hidden], ElementType::Bf16),
                    vec![result],
                )
            }
            Qwen4DecoderEdge::IndexedWithinBudget { layer } => {
                let input = value("pre_attention_streams")?;
                let output = value("post_attention_streams")?;
                builder.qsa(self, layer, input.clone(), output.clone(), tokens)?;
                (
                    "qsa",
                    input,
                    tensor(vec![tokens, self.hyper_size], ElementType::Bf16),
                    vec![output],
                )
            }
            Qwen4DecoderEdge::GatedDelta { layer } => {
                let input = value("pre_attention_streams")?;
                let output = value("post_attention_streams")?;
                builder.gated_delta(self, layer, input.clone(), output.clone())?;
                (
                    "gated_delta",
                    input,
                    tensor(vec![tokens, self.hyper_size], ElementType::Bf16),
                    vec![output],
                )
            }
            Qwen4DecoderEdge::Output => {
                let hyper = value("last_block_streams")?;
                let logits = builder.lm_head(self, hyper.clone())?;
                (
                    "exit",
                    hyper,
                    tensor(vec![tokens, self.hyper_size], ElementType::Bf16),
                    vec![logits],
                )
            }
        };
        let mut edge = builder.finish(
            &format!("family.qwen4.decoder.{scope}"),
            scope,
            vec![input.clone()],
            outputs,
        )?;
        edge.program = edge
            .program
            .with_input_tensor_specs(BTreeMap::from([(input, spec)]))?;
        Ok(edge)
    }
}

impl Qwen4EdgeProgram {
    /// Validate each component against its physical safetensors header before
    /// binding this fragment to an archive or requesting any transfer.
    pub fn validate_archive(&self, archive: &SafetensorsArchive) -> Result<()> {
        for (name, (expected_dtype, expected)) in &self.source_shapes {
            let (dtype, shape) = archive.tensor_layout(name)?;
            if dtype != *expected_dtype || shape != expected.as_slice() {
                return Err(invalid(format!(
                    "{name} expected {expected_dtype:?} {:?}, found {dtype:?} {shape:?}",
                    expected
                )));
            }
        }
        Ok(())
    }
}

#[path = "gated_delta.rs"]
mod gated_delta;

#[path = "mxfp8.rs"]
mod mxfp8;

#[path = "moe.rs"]
mod moe;
pub use moe::Qwen4MoeWeights;

#[path = "decoder.rs"]
mod decoder;
#[path = "ple.rs"]
mod ple;
#[path = "qsa.rs"]
mod qsa;
