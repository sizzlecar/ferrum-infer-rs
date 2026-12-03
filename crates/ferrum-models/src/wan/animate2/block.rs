//! Prepared, independently executable Wan transformer block components.
use super::super::rope::WanPatchGrid;
use super::pose_cache::DevicePosePhase;
use super::{BLOCKS, HEAD_DIM, WIDTH};
use ferrum_runtime::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

mod graph;
mod inputs;
const VERSION: ContractVersion = ContractVersion::new(1, 0);
const FAMILY: &str = "family.wan.animate2.block";
const PROFILE: &str = "wan.animate2.block.convrot_bf16.v1";
const METADATA: &str = "metadata.wan.animate2.block";
pub const X: &str = "value.wan.block.x";
pub const PARAMS: &str = "value.wan.block.parameters";
pub const ROPE: &str = "value.wan.block.rope";
pub const ONES: &str = "value.wan.block.unit_gamma";
pub const ZEROS: &str = "value.wan.block.zero_beta";
pub const K: &str = "value.wan.block.k";
pub const V: &str = "value.wan.block.v";
pub const OUTPUT: &str = "value.wan.block.output";
pub const CONTEXT: &str = "value.wan.block.context";
pub const POSE_K: &str = "value.wan.block.pose_k";
pub const POSE_V: &str = "value.wan.block.pose_v";
// Frozen CUDA modulation switches from torch.addcmul(norm(x), ...) to
// comfy-kitchen AdaLN at 16 Mi elements, preserving FP32 until the output.
pub(super) fn use_fp32_modulation(rows: u64) -> bool {
    rows >= (16_u64 * 1024 * 1024).div_ceil(WIDTH)
}
const MODULATION_PORTS: [(&str, &str); 2] = [
    ("value.wan.block.self_shift", "value.wan.block.self_factor"),
    ("value.wan.block.ffn_shift", "value.wan.block.ffn_factor"),
];
const REF_SCALE: &str = "value.wan.block.reference_scale";

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContextLengths {
    pub image: u32,
    pub text: u32,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(tag = "branch", rename_all = "snake_case", deny_unknown_fields)]
enum Branch {
    Reproject,
    Pose {
        context: ContextLengths,
    },
    Generation {
        context: ContextLengths,
        pose: bool,
        reference_strength: f32,
    },
}

fn invalid(reason: impl std::fmt::Display) -> VNextError {
    VNextError::InvalidExecutionPlan {
        reason: format!("Wan Animate-2 block: {reason}"),
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Configuration {
    layer: usize,
    grid: WanPatchGrid,
    branch: Branch,
    #[serde(default, skip_serializing_if = "DevicePosePhase::direct")]
    cache_phase: DevicePosePhase,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    share_layer_weights: bool,
}
impl Configuration {
    fn build(&self) -> Result<graph::Built, VNextError> {
        let mut g = graph::build(self)?;
        if self.share_layer_weights {
            // A complete pose block references all twelve original W8 projections.
            // One physical map must also back generation and K/V-only consumers.
            // This template only supplies weight IDs and extents.
            let inventory = graph::build(&Configuration {
                grid: WanPatchGrid {
                    frames: 1,
                    height: 1,
                    width: 1,
                },
                branch: Branch::Pose {
                    context: ContextLengths {
                        image: 257,
                        text: 512,
                    },
                },
                share_layer_weights: false,
                cache_phase: DevicePosePhase::Direct,
                ..self.clone()
            })?;
            g.program = ModelProgram::new(
                g.program.family_id().clone(),
                g.program.inputs().to_vec(),
                g.program.blocks().to_vec(),
                g.program.states().to_vec(),
                inventory.program.weights().to_vec(),
                g.program.outputs().to_vec(),
            )?
            .with_input_tensor_specs(g.program.input_tensor_specs().clone())?;
            g.schema = inventory.schema;
        }
        self.cache_phase.configure(&mut g.program, &mut g.specs)?;
        Ok(g)
    }
}
pub struct WanBlockPlan {
    config: Configuration,
    family: PreparedModelFamily,
    options: ProgramPlanCompileOptions,
}
impl WanBlockPlan {
    /// Prepare for an explicitly owned shared installation of this full layer.
    /// All window geometries and both branches retain the original checked
    /// component IDs; a caller still must bind the matching live weight owner.
    pub fn with_shared_layer_weights(self) -> Result<Self, VNextError> {
        prepare(Configuration {
            share_layer_weights: true,
            ..self.config
        })
    }
    /// A complete pose block may publish its pre-block input in the same
    /// submission that produces its residual and live K/V.
    pub fn with_device_cache(self, phase: DevicePosePhase) -> Result<Self, VNextError> {
        prepare(Configuration {
            cache_phase: phase,
            ..self.config
        })
    }
    pub fn family(&self) -> &PreparedModelFamily {
        &self.family
    }
    pub fn compile_options(&self) -> &ProgramPlanCompileOptions {
        &self.options
    }
}
/// Reproject the cached pre-block pose input through K/V, full-width K RMS,
/// and adjacent-pair RoPE. Arguments name the original source layer and grid.
pub fn kv_from_input(layer: usize, grid: WanPatchGrid) -> Result<WanBlockPlan, VNextError> {
    kv_with_device_cache(layer, grid, DevicePosePhase::Direct)
}
pub fn kv_with_device_cache(
    layer: usize,
    grid: WanPatchGrid,
    cache_phase: DevicePosePhase,
) -> Result<WanBlockPlan, VNextError> {
    prepare(Configuration {
        share_layer_weights: false,
        layer,
        grid,
        branch: Branch::Reproject,
        cache_phase,
    })
}
/// Execute one complete pose block, returning the next residual and this block's K/V.
pub fn forward_pose(
    layer: usize,
    grid: WanPatchGrid,
    context: ContextLengths,
) -> Result<WanBlockPlan, VNextError> {
    prepare(Configuration {
        share_layer_weights: false,
        layer,
        grid,
        cache_phase: DevicePosePhase::Direct,
        branch: Branch::Pose { context },
    })
}
/// Execute one complete generation block. Each non-reference frame may
/// additionally attend its corresponding pose frame.
pub fn forward_gen(
    layer: usize,
    grid: WanPatchGrid,
    context: ContextLengths,
    pose: bool,
    reference_strength: f32,
) -> Result<WanBlockPlan, VNextError> {
    prepare(Configuration {
        share_layer_weights: false,
        layer,
        grid,
        cache_phase: DevicePosePhase::Direct,
        branch: Branch::Generation {
            context,
            pose,
            reference_strength,
        },
    })
}
fn prepare(config: Configuration) -> Result<WanBlockPlan, VNextError> {
    if matches!(config.branch, Branch::Generation { .. }) && !config.cache_phase.direct()
        || matches!(config.branch, Branch::Pose { .. })
            && (config.cache_phase.reprojects()
                || config.cache_phase == DevicePosePhase::UploadedInt8)
    {
        return Err(invalid(
            "device cache phase is incompatible with this block branch",
        ));
    }
    match config.branch {
        Branch::Generation {
            reference_strength,
            pose,
            ..
        } if !reference_strength.is_finite()
            || !(0.0..=10.0).contains(&reference_strength)
            || (pose && config.grid.frames < 2) =>
        {
            return Err(invalid(
                "invalid generation reference strength or pose grid",
            ))
        }
        Branch::Pose { context } | Branch::Generation { context, .. }
            if context.image == 0 || context.text == 0 =>
        {
            return Err(invalid("both Wan I2V context segments must be nonempty"))
        }
        _ => {}
    }
    let family = TypedFamilyRegistration::new(Family(ModelFamilyId::new(FAMILY)?))
        .prepare_with_profile(
            &serde_json::to_value(&config).map_err(invalid)?,
            &NumericalProfileId::new(PROFILE).map_err(invalid)?,
        )?;
    let options = ProgramPlanCompileOptions::new(config.build()?.specs)?;
    Ok(WanBlockPlan {
        config,
        family,
        options,
    })
}
struct Family(ModelFamilyId);
impl ModelFamilyProvider for Family {
    type Config = Configuration;
    fn family_id(&self) -> &ModelFamilyId {
        &self.0
    }
    fn external_metadata_ids(&self) -> BTreeSet<ExternalModelMetadataId> {
        BTreeSet::from([ExternalModelMetadataId::new(METADATA).expect("valid Wan metadata ID")])
    }
    fn parse_config(&self, raw: &serde_json::Value) -> Result<Configuration, VNextError> {
        let c = serde_json::from_value(raw.clone()).map_err(invalid)?;
        self.validate_config_identity(raw, &c)?;
        Ok(c)
    }
    fn validate_config_identity(
        &self,
        raw: &serde_json::Value,
        c: &Configuration,
    ) -> Result<(), VNextError> {
        let rows = c.grid.rows().map_err(invalid)?;
        if c.layer >= BLOCKS
            || rows > u64::from(u32::MAX)
            || serde_json::to_value(c).map_err(invalid)? != *raw
        {
            return Err(invalid("invalid layer or grid"));
        }
        Ok(())
    }
    fn validated_external_metadata_id(
        &self,
        raw: &serde_json::Value,
        c: &Configuration,
    ) -> Result<ExternalModelMetadataId, VNextError> {
        self.validate_config_identity(raw, c)?;
        ExternalModelMetadataId::new(METADATA)
    }
    fn weights(&self, c: &Configuration) -> Result<ModelWeights, VNextError> {
        Ok(ModelWeights::Stored(c.build()?.schema))
    }
    fn numerical_profiles(&self, c: &Configuration) -> Result<FamilyNumericalProfiles, VNextError> {
        let graph = c.build()?;
        let mut operations = BTreeMap::new();
        let mut boundaries = BTreeMap::new();
        for node in graph.program.blocks().iter().flat_map(|b| &b.nodes) {
            let op = &node.operation_id;
            let staged = match op.as_str() {
                COMFY_CONVROT_W8A8_BIAS_BF16_OPERATION_ID => {
                    Some(StagedNumericalArithmetic::comfy_convrot_w8a8_bias_bf16())
                }
                COMFY_CONVROT_GELU_TANH_W8A8_BIAS_BF16_OPERATION_ID => {
                    Some(StagedNumericalArithmetic::comfy_convrot_gelu_tanh_w8a8_bias_bf16())
                }
                _ => None,
            };
            let float = op.as_str() != ROW_GATHER_BF16_OPERATION_ID && staged.is_none();
            operations
                .entry(op.clone())
                .or_insert_with(|| NumericalOperationContract {
                    operation_id: op.clone(),
                    version: VERSION,
                    multiplication_type: float.then_some(ElementType::F32),
                    accumulation_type: float.then_some(ElementType::F32),
                    staged_arithmetic: staged,
                    composite_arithmetic: None,
                });
            boundaries.extend(
                node.outputs
                    .iter()
                    .map(|id| (id.clone(), graph.specs[id].element_type)),
            );
        }
        let id = NumericalProfileId::new(PROFILE).map_err(invalid)?;
        FamilyNumericalProfiles::new(
            &self.0,
            VERSION,
            vec![NumericalExecutionProfile {
                id: id.clone(),
                family_id: self.0.clone(),
                version: VERSION,
                primary_activation: graph.program.outputs()[0].clone(),
                boundaries,
                states: graph.program.states().to_vec(),
                kv_storage: vec![],
                operations: operations.into_values().collect(),
            }],
            vec![id],
        )
    }
    fn semantic_program(
        &self,
        c: &Configuration,
        p: &NumericalExecutionProfile,
    ) -> Result<ModelProgram, VNextError> {
        if self.numerical_profiles(c)?.resolve(&p.id)? != p {
            return Err(invalid("unexpected numerical profile"));
        }
        Ok(c.build()?.program)
    }
    fn semantic_metadata(&self, _: &Configuration) -> Result<ModelSemanticMetadata, VNextError> {
        Ok(ModelSemanticMetadata::TensorComponent)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn resident_layers_share_the_same_physical_inventory_across_shapes_and_branches() {
        let p = WanPatchGrid {
            frames: 2,
            height: 6,
            width: 8,
        };
        let g = WanPatchGrid { frames: 3, ..p };
        let context = ContextLengths {
            image: 257,
            text: 512,
        };
        let source = forward_pose(0, p, context)
            .unwrap()
            .with_shared_layer_weights()
            .unwrap();
        for consumer in [
            forward_gen(0, g, context, true, 1.).unwrap(),
            kv_from_input(0, p).unwrap(),
        ] {
            let consumer = consumer.with_shared_layer_weights().unwrap();
            assert_eq!(
                source.family().stored_weight_schema().unwrap(),
                consumer.family().stored_weight_schema().unwrap()
            );
            assert_eq!(
                source.family().program().weights(),
                consumer.family().program().weights()
            );
        }
        let other = kv_from_input(1, p)
            .unwrap()
            .with_shared_layer_weights()
            .unwrap();
        assert_ne!(
            source.family().stored_weight_schema().unwrap(),
            other.family().stored_weight_schema().unwrap()
        );
    }
    #[test]
    fn cuda_adaln_threshold_preserves_fp32_affine_until_output() {
        for (rows, fused) in [(3276, false), (3277, true)] {
            let grid = WanPatchGrid {
                frames: 1,
                height: 1,
                width: rows,
            };
            let p = kv_from_input(0, grid).unwrap();
            let program = p.family().program();
            let nodes = &program.blocks()[0].nodes;
            assert_eq!(
                nodes
                    .iter()
                    .any(|n| n.operation_id.as_str() == LAYER_NORM_F32_OPERATION_ID),
                fused
            );
            assert_eq!(
                nodes
                    .iter()
                    .any(|n| n.operation_id.as_str() == ADDCMUL_FMA_BF16_OPERATION_ID),
                !fused
            );
            let inputs = program.inputs();
            assert_eq!(
                inputs.contains(&ProgramValueId::new(PARAMS).unwrap()),
                !fused
            );
            assert_eq!(inputs.contains(&ProgramValueId::new(ONES).unwrap()), !fused);
            for (site, (shift, factor)) in MODULATION_PORTS.iter().enumerate() {
                for name in [shift, factor] {
                    let id = ProgramValueId::new(*name).unwrap();
                    assert_eq!(inputs.contains(&id), fused && site == 0);
                    if inputs.contains(&id) {
                        assert_eq!(
                            p.compile_options().tensor_specs()[&id].element_type,
                            ElementType::F32
                        );
                    }
                }
            }
        }
    }
    #[test]
    fn cache_reprojection_prepares_both_kv_ports_from_the_selected_original_layer() {
        let grid = WanPatchGrid {
            frames: 2,
            height: 6,
            width: 8,
        };
        for layer in [0, 39] {
            let plan = kv_from_input(layer, grid).unwrap();
            let f = plan.family();
            assert_eq!(
                f.program().outputs(),
                [
                    ProgramValueId::new(K).unwrap(),
                    ProgramValueId::new(V).unwrap()
                ]
            );
            let schema = f.stored_weight_schema().unwrap();
            assert_eq!(schema.components.len(), 7);
            assert!(schema
                .components
                .iter()
                .all(|c| c.external_names[0].starts_with(&format!("blocks.{layer}.self_attn."))));
            assert_eq!(
                plan.compile_options().tensor_specs()[&ProgramValueId::new(K).unwrap()].dimensions,
                [96, 5120]
            );
        }
        assert!(kv_from_input(BLOCKS, grid).is_err());
    }
}

#[cfg(test)]
mod dual_branch_tests {
    use super::*;
    #[test]
    fn complete_pose_and_generation_blocks_wire_separate_contexts_and_previous_pose_frame() {
        let c = ContextLengths {
            image: 257,
            text: 512,
        };
        let p = forward_pose(
            39,
            WanPatchGrid {
                frames: 2,
                height: 6,
                width: 8,
            },
            c,
        )
        .unwrap();
        assert_eq!(p.family().program().outputs().len(), 3);
        let g = forward_gen(
            0,
            WanPatchGrid {
                frames: 3,
                height: 6,
                width: 8,
            },
            c,
            true,
            0.75,
        )
        .unwrap();
        let program = g.family().program();
        let nodes = &program.blocks()[0].nodes;
        assert_eq!(
            nodes
                .iter()
                .filter(|n| n.operation_id.as_str() == ROW_RMS_NORM_SINGLE_ROUND_BF16_OPERATION_ID)
                .count(),
            5
        );
        let down = nodes
            .iter()
            .find(|n| {
                n.operation_id.as_str() == COMFY_CONVROT_GELU_TANH_W8A8_BIAS_BF16_OPERATION_ID
            })
            .unwrap();
        assert_eq!(down.inputs[0].as_str(), "value.wan.block.ffn_up");
        let frames: Vec<_> = nodes
            .iter()
            .filter(|n| n.operation_id.as_str() == CROSS_ATTENTION_FUSED_BF16_OPERATION_ID)
            .collect();
        assert_eq!(frames.len(), 5);
        let visible = AttributeId::new("key_run_lengths").unwrap();
        assert_eq!(
            frames
                .iter()
                .map(|n| n.attributes[&visible].clone())
                .collect::<Vec<_>>(),
            [144, 192, 192, 257, 512].map(|n| SemanticValue::Integers(vec![n]))
        );
        assert_eq!(
            g.family().stored_weight_schema().unwrap().components.len(),
            43
        );
    }
}
