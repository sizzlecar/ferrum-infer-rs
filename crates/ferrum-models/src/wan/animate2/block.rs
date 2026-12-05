//! Prepared, independently executable Wan transformer block components.
use super::super::rope::WanPatchGrid;
use super::pose_cache::DevicePosePhase;
use super::{BLOCKS, CONDITIONING_STRENGTH_RANGE, HEAD_DIM, WIDTH};
use ferrum_runtime::*;
use ferrum_types::WanAttentionProfile;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

mod graph;
mod inputs;
#[cfg(test)]
mod retained_context_tests;
mod rotary;
pub use rotary::{WanBlockInputHost, WanRotaryFrequencyLayout, WanWindowRotary};
const VERSION: ContractVersion = ContractVersion::new(1, 0);
const FAMILY: &str = "family.wan.animate2.block";
const PROFILE: &str = "wan.animate2.block.convrot_bf16.v1";
const SAGE_PROFILE: &str = "wan.animate2.block.convrot_sage_dense_v1";
fn exact_attention(p: &WanAttentionProfile) -> bool {
    *p == WanAttentionProfile::Bf16Sdpa
}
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
/// Existing cross-attention row selections and their downstream read-only ports.
pub const IMAGE_CONTEXT_OUTPUT: &str = "value.wan.block.image_context";
pub const TEXT_CONTEXT_OUTPUT: &str = "value.wan.block.text_context";
pub const IMAGE_CONTEXT_STATE: &str = "value.wan.block.image_context_state";
pub const TEXT_CONTEXT_STATE: &str = "value.wan.block.text_context_state";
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

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContextLengths {
    pub image: u32,
    pub text: u32,
}
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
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
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Configuration {
    layer: usize,
    grid: WanPatchGrid,
    branch: Branch,
    #[serde(default, skip_serializing_if = "DevicePosePhase::direct")]
    cache_phase: DevicePosePhase,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    share_layer_weights: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    bf16_io_layer_norm: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    shared_prefix_attention: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    feed_forward_chunk_rows: Option<std::num::NonZeroU32>,
    #[serde(default, skip_serializing_if = "WanRotaryFrequencyLayout::per_token")]
    rotary_frequency_layout: WanRotaryFrequencyLayout,
    #[serde(default, skip_serializing_if = "exact_attention")]
    attention: WanAttentionProfile,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    generation_state: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    retain_generation_context: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pose_residual_state: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    generation_pose_state: bool,
}
impl Configuration {
    fn reads_context_state(&self) -> bool {
        self.retain_generation_context && self.layer > 0
    }

    fn forwards_context(&self) -> bool {
        self.retain_generation_context && self.layer < BLOCKS - 1
    }

    fn consumes_pose_residual(&self) -> bool {
        matches!(self.branch, Branch::Pose { .. })
            || matches!(self.branch, Branch::Reproject)
                && matches!(
                    self.cache_phase,
                    DevicePosePhase::Populate
                        | DevicePosePhase::PopulateInt8
                        | DevicePosePhase::PopulateWindowInt8
                )
    }

    fn profile_id(&self) -> &'static str {
        match self.attention {
            WanAttentionProfile::Bf16Sdpa => PROFILE,
            WanAttentionProfile::SageDenseV1 => SAGE_PROFILE,
        }
    }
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
                retain_generation_context: false,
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
        if self.retain_generation_context && !matches!(self.branch, Branch::Generation { .. }) {
            return Err(invalid(
                "retained generation context requires a generation block",
            ));
        }
        if self.generation_state
            || self.generation_pose_state
            || self.pose_residual_state
            || self.reads_context_state()
        {
            if (self.generation_state || self.generation_pose_state)
                && !matches!(self.branch, Branch::Generation { .. })
            {
                return Err(invalid("generation state requires a generation block"));
            }
            if self.pose_residual_state && !self.consumes_pose_residual() {
                return Err(invalid("pose residual requires a pose block"));
            }
            if self.generation_pose_state
                && !matches!(self.branch, Branch::Generation { pose: true, .. })
            {
                return Err(invalid(
                    "pose state requires a pose-conditioned generation block",
                ));
            }
            let mut inputs = g.program.input_tensor_specs().clone();
            let mut states = g.program.states().to_vec();
            for (enabled, port, state) in [
                (self.generation_state, X, "state.wan.generation_residual"),
                (self.pose_residual_state, X, "state.wan.pose_residual"),
                (
                    self.reads_context_state(),
                    IMAGE_CONTEXT_STATE,
                    "state.wan.projected_image_context",
                ),
                (
                    self.reads_context_state(),
                    TEXT_CONTEXT_STATE,
                    "state.wan.projected_text_context",
                ),
                (
                    self.generation_pose_state,
                    POSE_K,
                    "state.wan.generation_pose_k",
                ),
                (
                    self.generation_pose_state,
                    POSE_V,
                    "state.wan.generation_pose_v",
                ),
            ] {
                if enabled {
                    let value_id = ProgramValueId::new(port)?;
                    let tensor = inputs
                        .remove(&value_id)
                        .ok_or_else(|| invalid(format!("missing generation port {port}")))?;
                    states.push(StateSpec {
                        id: StateId::new(state)?,
                        value_id,
                        tensor,
                        lifetime: StateLifetime::Request,
                        capacity_demand: StateCapacityDemand::FixedPerScope,
                        initialization: StateInitialization::None,
                        checkpoint: StateCheckpointCapability::Unsupported,
                    });
                }
            }
            g.program = ModelProgram::new(
                g.program.family_id().clone(),
                inputs.keys().cloned().collect(),
                g.program.blocks().to_vec(),
                states,
                g.program.weights().to_vec(),
                g.program.outputs().to_vec(),
            )?
            .with_input_tensor_specs(inputs)?;
        }
        Ok(g)
    }
}
/// Typed pre-compilation identity for the complete weight schema and execution graph.
/// Captures no device handles, source bytes or request-local state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WanBlockSpec(Configuration);
impl WanBlockSpec {
    fn new(layer: usize, grid: WanPatchGrid, branch: Branch, cache_phase: DevicePosePhase) -> Self {
        Self(Configuration {
            layer,
            grid,
            branch,
            cache_phase,
            share_layer_weights: false,
            bf16_io_layer_norm: false,
            shared_prefix_attention: false,
            feed_forward_chunk_rows: None,
            rotary_frequency_layout: WanRotaryFrequencyLayout::default(),
            attention: WanAttentionProfile::Bf16Sdpa,
            generation_state: false,
            retain_generation_context: false,
            pose_residual_state: false,
            generation_pose_state: false,
        })
    }
    pub fn reproject(layer: usize, grid: WanPatchGrid, phase: DevicePosePhase) -> Self {
        Self::new(layer, grid, Branch::Reproject, phase)
    }
    pub fn pose(
        layer: usize,
        grid: WanPatchGrid,
        context: ContextLengths,
        phase: DevicePosePhase,
    ) -> Self {
        Self::new(layer, grid, Branch::Pose { context }, phase)
    }
    pub fn generation(
        layer: usize,
        grid: WanPatchGrid,
        context: ContextLengths,
        pose: bool,
        reference_strength: f32,
    ) -> Self {
        Self::new(
            layer,
            grid,
            Branch::Generation {
                context,
                pose,
                reference_strength,
            },
            DevicePosePhase::Direct,
        )
    }
    /// Whole-layer immutable owner, grouped generation queries and the requested numerical profile.
    pub fn resident(mut self, attention: WanAttentionProfile) -> Self {
        self.0.attention = attention;
        self.0.share_layer_weights = true;
        self.0.shared_prefix_attention =
            matches!(self.0.branch, Branch::Generation { pose: true, .. });
        self
    }
    /// Keep wide modulation's F32 normalization and affine arithmetic inside
    /// one provider call that reads and writes the original BF16 activation.
    pub fn with_bf16_io_layer_norm(mut self) -> Self {
        self.0.bf16_io_layer_norm = true;
        self
    }
    /// Partition the two per-row feed-forward projections. Each row retains its
    /// original rotation, activation scale, accumulator and bias.
    pub fn with_feed_forward_chunk_rows(mut self, rows: Option<std::num::NonZeroU32>) -> Self {
        self.0.feed_forward_chunk_rows = rows;
        self
    }

    pub fn with_rotary_frequency_layout(mut self, layout: WanRotaryFrequencyLayout) -> Self {
        self.0.rotary_frequency_layout = layout;
        self
    }

    /// Read the original BF16 residual from the preceding component's fenced
    /// device publication. All other generation ports keep their source ABI.
    pub fn with_generation_state(mut self) -> Self {
        self.0.generation_state = true;
        self
    }
    /// Forward the fixed projected image/text rows between this window's generation blocks.
    pub fn with_retained_generation_context(mut self) -> Self {
        self.0.retain_generation_context = true;
        self
    }

    /// Consume the previous pose block's hidden rows on device during a cold pass.
    pub fn with_pose_residual_state(mut self) -> Self {
        self.0.pose_residual_state = true;
        self
    }
    /// Consume the pose producer's unscaled BF16 key and value on device.
    pub fn with_generation_pose_state(mut self) -> Self {
        self.0.generation_pose_state = true;
        self
    }

    pub fn layer(self) -> usize {
        self.0.layer
    }
    pub fn prepare(self) -> Result<WanBlockPlan, VNextError> {
        prepare(self.0)
    }
}
pub struct WanBlockPlan {
    config: Configuration,
    family: PreparedModelFamily,
    options: ProgramPlanCompileOptions,
}
impl WanBlockPlan {
    /// Lower grouped queries in one operation with a shared immutable K/V prefix.
    pub fn with_shared_prefix_attention(self) -> Result<Self, VNextError> {
        if !matches!(self.config.branch, Branch::Generation { pose: true, .. })
            || self.config.shared_prefix_attention
        {
            return Ok(self);
        }
        prepare(Configuration {
            shared_prefix_attention: true,
            ..self.config
        })
    }

    pub fn with_attention(self, attention: WanAttentionProfile) -> Result<Self, VNextError> {
        if self.config.attention == attention {
            return Ok(self);
        }
        prepare(Configuration {
            attention,
            ..self.config
        })
    }
    /// Attach either branch or a K/V-only plan to the full layer's immutable weight schema.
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
    WanBlockSpec::reproject(layer, grid, cache_phase).prepare()
}
/// Execute one complete pose block, returning the next residual and this block's K/V.
pub fn forward_pose(
    layer: usize,
    grid: WanPatchGrid,
    context: ContextLengths,
) -> Result<WanBlockPlan, VNextError> {
    WanBlockSpec::pose(layer, grid, context, DevicePosePhase::Direct).prepare()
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
    WanBlockSpec::generation(layer, grid, context, pose, reference_strength).prepare()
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
        } if !CONDITIONING_STRENGTH_RANGE.contains(&reference_strength)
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
            &NumericalProfileId::new(config.profile_id()).map_err(invalid)?,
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
                SAGE_DENSE_ATTENTION_BF16_OPERATION_ID
                | SAGE_DENSE_SHARED_PREFIX_ATTENTION_BF16_OPERATION_ID => {
                    Some(StagedNumericalArithmetic::sage_dense_attention_bf16())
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
        let id = NumericalProfileId::new(c.profile_id()).map_err(invalid)?;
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
    fn feed_forward_tiles_share_the_original_weights_and_cover_the_tail() {
        let grid = WanPatchGrid {
            frames: 1,
            height: 2,
            width: 7,
        };
        let spec = WanBlockSpec::pose(
            0,
            grid,
            ContextLengths {
                image: 257,
                text: 512,
            },
            DevicePosePhase::Direct,
        );
        let flat = spec.prepare().unwrap();
        let tiled = spec
            .with_feed_forward_chunk_rows(std::num::NonZeroU32::new(6))
            .prepare()
            .unwrap();
        assert_eq!(
            flat.family().stored_weight_schema().unwrap(),
            tiled.family().stored_weight_schema().unwrap()
        );
        let nodes = &tiled.family().program().blocks()[0].nodes;
        let lengths: Vec<_> = nodes
            .iter()
            .filter(|n| {
                n.operation_id.as_str() == COMFY_CONVROT_GELU_TANH_W8A8_BIAS_BF16_OPERATION_ID
            })
            .map(|n| tiled.compile_options().tensor_specs()[&n.outputs[0]].dimensions[0])
            .collect();
        assert_eq!(lengths, [6, 6, 2]);
    }
    #[test]
    fn resident_generation_uses_a_single_shared_prefix_and_preserves_two_cross_softmaxes() {
        let grid = WanPatchGrid {
            frames: 3,
            height: 2,
            width: 2,
        };
        let context = ContextLengths {
            image: 257,
            text: 512,
        };
        let spec = WanBlockSpec::generation(0, grid, context, true, 1.0)
            .resident(WanAttentionProfile::Bf16Sdpa);
        assert_ne!(
            spec,
            WanBlockSpec::generation(0, grid, context, true, 0.5)
                .resident(WanAttentionProfile::Bf16Sdpa)
        );
        assert_ne!(
            spec,
            WanBlockSpec::generation(1, grid, context, true, 1.0)
                .resident(WanAttentionProfile::Bf16Sdpa)
        );
        let plan = spec.prepare().unwrap();
        let nodes = &plan.family().program().blocks()[0].nodes;
        assert!(nodes.iter().any(|n| n.operation_id.as_str()
            == SHARED_PREFIX_ATTENTION_BF16_OPERATION_ID
            && n.inputs.len() == 5));
        for id in [
            "node.wan.block.text.attention",
            "node.wan.block.image.attention",
        ] {
            assert_eq!(
                nodes
                    .iter()
                    .find(|n| n.id.as_str() == id)
                    .unwrap()
                    .operation_id
                    .as_str(),
                CROSS_ATTENTION_FUSED_BF16_OPERATION_ID
            );
        }
        assert!(!nodes
            .iter()
            .any(|n| n.id.as_str().starts_with("node.wan.block.frame.")));
    }
    #[test]
    fn fixed_generation_consumes_exact_residual_shape_with_identical_block_math() {
        let spec = WanBlockSpec::generation(
            1,
            WanPatchGrid {
                frames: 4,
                height: 2,
                width: 3,
            },
            ContextLengths {
                image: 257,
                text: 512,
            },
            true,
            0.75,
        )
        .resident(WanAttentionProfile::Bf16Sdpa);
        let host = spec.prepare().unwrap();
        let device = spec.with_generation_state().prepare().unwrap();
        let a = host.family().program();
        let b = device.family().program();
        let x = ProgramValueId::new(X).unwrap();
        assert!(!b.inputs().contains(&x));
        assert_eq!(b.states().len(), 1);
        assert_eq!(b.states()[0].value_id, x);
        assert_eq!(b.states()[0].tensor, a.input_tensor_specs()[&x]);
        assert_eq!(b.states()[0].tensor.dimensions, [24, WIDTH]);
        assert_eq!(a.blocks(), b.blocks());
        assert_eq!(a.weights(), b.weights());
        assert_eq!(a.outputs(), b.outputs());
    }
    #[test]
    fn windowed_int8_pose_uses_one_packed_input_for_generation_and_cache() {
        use crate::wan::animate2::pose_cache::{PoseCacheDtype, CODES, SCALES};
        let dtype = PoseCacheDtype::Int8ConvRot;
        assert_eq!(
            DevicePosePhase::populate_for_context(dtype, false),
            DevicePosePhase::PopulateInt8
        );
        assert_eq!(
            DevicePosePhase::populate_for_context(PoseCacheDtype::Bf16, true),
            DevicePosePhase::Populate
        );
        for (height, width) in [(2, 3), (36, 64)] {
            let grid = WanPatchGrid {
                frames: 8,
                height,
                width,
            };
            let context = ContextLengths {
                image: 257,
                text: 512,
            };
            let plan = WanBlockSpec::pose(
                1,
                grid,
                context,
                DevicePosePhase::populate_for_context(dtype, true),
            )
            .with_pose_residual_state()
            .prepare()
            .unwrap();
            let program = plan.family().program();
            let nodes = &program.blocks()[0].nodes;
            let node = |label: &str| {
                nodes
                    .iter()
                    .find(|n| n.id.as_str() == format!("node.wan.block.{label}"))
                    .unwrap()
            };
            let ids =
                |v: &[ProgramValueId]| v.iter().map(|v| v.as_str().to_owned()).collect::<Vec<_>>();
            let pack = node("pack_pose_input");
            let unpack = node("unpack_pose_input");
            assert_eq!(ids(&pack.inputs), [X]);
            assert_eq!(ids(&pack.outputs), [CODES, SCALES]);
            assert_eq!(unpack.inputs, pack.outputs);
            assert_eq!(ids(program.outputs()), [OUTPUT, K, V, CODES, SCALES]);
            assert_eq!(
                ids(&node("self_attention").inputs)[1..],
                ["value.wan.block.live.k", "value.wan.block.live.v"]
            );
            let modulation = if use_fp32_modulation(grid.rows().unwrap()) {
                "window_self_input.float"
            } else {
                "window_self_input.norm"
            };
            assert_eq!(node(modulation).inputs[0], unpack.outputs[0]);
            assert_eq!(
                node("raw_k").inputs[0],
                node("window_self_input").outputs[0]
            );
            assert_eq!(node("v").inputs[0], node("window_self_input").outputs[0]);
            assert_eq!(node("live.raw_k").inputs[1..], node("raw_k").inputs[1..]);
            assert_eq!(node("live.v").inputs[1..], node("v").inputs[1..]);
            assert_eq!(program.states()[0].value_id.as_str(), X);
        }
    }
    #[test]
    fn terminal_pose_preserves_the_full_blocks_cache_and_kv_computation() {
        use crate::wan::animate2::pose_cache::{CODES, SCALES};
        let context = ContextLengths {
            image: 257,
            text: 512,
        };
        for grid in [
            WanPatchGrid {
                frames: 2,
                height: 2,
                width: 3,
            },
            WanPatchGrid {
                frames: 9,
                height: 36,
                width: 64,
            },
            WanPatchGrid {
                frames: 21,
                height: 52,
                width: 30,
            },
        ] {
            for phase in [
                DevicePosePhase::Populate,
                DevicePosePhase::PopulateInt8,
                DevicePosePhase::PopulateWindowInt8,
            ] {
                let layer = BLOCKS - 1;
                let full = WanBlockSpec::pose(layer, grid, context, phase)
                    .with_pose_residual_state()
                    .prepare()
                    .unwrap();
                let tail = WanBlockSpec::reproject(layer, grid, phase)
                    .with_pose_residual_state()
                    .prepare()
                    .unwrap();
                let full = full.family().program();
                let tail = tail.family().program();
                let saved_input =
                    crate::wan::animate2::pose_cache::device_pose_input_mapping().unwrap();
                assert_eq!(tail.states(), full.states());
                assert_eq!(tail.outputs(), &full.outputs()[1..]);
                assert_eq!(
                    tail.outputs()
                        .iter()
                        .map(|id| id.as_str())
                        .collect::<Vec<_>>(),
                    if phase == DevicePosePhase::Populate {
                        vec![K, V, saved_input.source_output.as_str()]
                    } else {
                        vec![K, V, CODES, SCALES]
                    }
                );
                assert!(tail.inputs().iter().all(|port| port.as_str() != CONTEXT));
                for node in &tail.blocks()[0].nodes {
                    assert!(
                        full.blocks()[0].nodes.contains(node),
                        "unexpected terminal node {}",
                        node.id
                    );
                }
            }
        }
    }
    #[test]
    fn packed_pose_residual_matches_the_previous_block_output() {
        let grid = WanPatchGrid {
            frames: 8,
            height: 2,
            width: 3,
        };
        let context = ContextLengths {
            image: 257,
            text: 512,
        };
        let plan = |layer| {
            WanBlockSpec::pose(layer, grid, context, DevicePosePhase::PopulateInt8)
                .resident(WanAttentionProfile::SageDenseV1)
        };
        let source = plan(0).prepare().unwrap();
        let ordinary = plan(1).prepare().unwrap();
        let resident = plan(1).with_pose_residual_state().prepare().unwrap();
        let target = resident.family().program();
        let prior = ordinary.family().program();
        let [state] = target.states() else {
            panic!("expected a pose residual state")
        };
        assert_eq!(state.value_id.as_str(), X);
        assert_eq!(
            state.tensor,
            source.compile_options().tensor_specs()[&ProgramValueId::new(OUTPUT).unwrap()]
        );
        assert_eq!(state.tensor, prior.input_tensor_specs()[&state.value_id]);
        assert_eq!(target.blocks(), prior.blocks());
        assert_eq!(target.weights(), prior.weights());
        assert_eq!(target.outputs(), prior.outputs());
        assert!(!target.inputs().contains(&state.value_id));
    }

    #[test]
    fn fixed_pose_inputs_preserve_first_and_subsequent_generation_blocks() {
        use crate::wan::animate2::projections::{WanProjection, PATCH_OUTPUT};
        let grid = WanPatchGrid {
            frames: 4,
            height: 2,
            width: 3,
        };
        let (patch, patch_options) = (WanProjection::Patch { grid }).prepare().unwrap();
        let patch_output = ProgramValueId::new(PATCH_OUTPUT).unwrap();
        assert!(patch.program().outputs().contains(&patch_output));
        let context = ContextLengths {
            image: 257,
            text: 512,
        };
        let spec = WanBlockSpec::generation(0, grid, context, true, 1.0)
            .resident(WanAttentionProfile::Bf16Sdpa);
        let original = spec.prepare().unwrap();
        let original = original.family().program();
        for (residual, states) in [
            (false, vec![POSE_K, POSE_V]),
            (true, vec![X, POSE_K, POSE_V]),
        ] {
            let mut spec = spec.with_generation_pose_state();
            if residual {
                spec = spec.with_generation_state();
            }
            let plan = spec.prepare().unwrap();
            let p = plan.family().program();
            assert_eq!(p.states().len(), states.len());
            assert_eq!(
                p.inputs().contains(&ProgramValueId::new(X).unwrap()),
                !residual
            );
            for port in states {
                let state = p
                    .states()
                    .iter()
                    .find(|s| s.value_id.as_str() == port)
                    .unwrap();
                assert_eq!(state.tensor, original.input_tensor_specs()[&state.value_id]);
                if port == X {
                    assert_eq!(state.tensor, patch_options.tensor_specs()[&patch_output]);
                }
                assert_eq!(
                    state.tensor.dimensions,
                    [if port == X { 24 } else { 18 }, WIDTH]
                );
            }
            assert_eq!(p.blocks(), original.blocks());
            assert_eq!(p.weights(), original.weights());
            assert_eq!(p.outputs(), original.outputs());
        }
        assert!(WanBlockSpec::generation(0, grid, context, false, 1.0)
            .with_generation_pose_state()
            .prepare()
            .is_err());
    }
    #[test]
    fn sage_uses_its_own_profile_and_keeps_image_attention_in_bf16() {
        let g = WanPatchGrid {
            frames: 3,
            height: 2,
            width: 2,
        };
        let plan = forward_gen(
            0,
            g,
            ContextLengths {
                image: 257,
                text: 512,
            },
            true,
            1.0,
        )
        .unwrap()
        .with_attention(WanAttentionProfile::SageDenseV1)
        .unwrap();
        let family = plan.family();
        assert_eq!(family.numerical_profile().id.as_str(), SAGE_PROFILE);
        let nodes = &family.program().blocks()[0].nodes;
        let operation = |id: &str| {
            nodes
                .iter()
                .find(|n| n.id.as_str() == id)
                .unwrap()
                .operation_id
                .as_str()
        };
        assert_eq!(
            operation("node.wan.block.image.attention"),
            CROSS_ATTENTION_FUSED_BF16_OPERATION_ID
        );
        assert_eq!(
            operation("node.wan.block.text.attention"),
            SAGE_DENSE_ATTENTION_BF16_OPERATION_ID
        );
        assert_eq!(
            operation("node.wan.block.frame.1.attention"),
            SAGE_DENSE_ATTENTION_BF16_OPERATION_ID
        );
        let sage_grouped = WanBlockSpec::generation(
            0,
            g,
            ContextLengths {
                image: 257,
                text: 512,
            },
            true,
            1.0,
        )
        .resident(WanAttentionProfile::SageDenseV1)
        .prepare()
        .unwrap();
        assert!(sage_grouped.family().program().blocks()[0]
            .nodes
            .iter()
            .any(|n| n.operation_id.as_str()
                == SAGE_DENSE_SHARED_PREFIX_ATTENTION_BF16_OPERATION_ID
                && n.inputs.len() == 5));
        let grouped = forward_gen(
            0,
            g,
            ContextLengths {
                image: 257,
                text: 512,
            },
            true,
            1.0,
        )
        .unwrap()
        .with_shared_prefix_attention()
        .unwrap();
        let nodes = &grouped.family().program().blocks()[0].nodes;
        assert!(nodes.iter().any(|n| n.operation_id.as_str()
            == SHARED_PREFIX_ATTENTION_BF16_OPERATION_ID
            && n.inputs.len() == 5));
        assert!(!nodes
            .iter()
            .any(|n| n.id.as_str().starts_with("node.wan.block.frame.")));
    }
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
    fn bf16_io_layer_norm_replaces_only_wide_explicit_modulation_casts() {
        let grid = WanPatchGrid {
            frames: 8,
            height: 36,
            width: 64,
        };
        let ctx = ContextLengths {
            image: 257,
            text: 512,
        };
        for (block, sites) in [
            (
                WanBlockSpec::pose(0, grid, ctx, DevicePosePhase::PopulateWindowInt8),
                3,
            ),
            (WanBlockSpec::generation(0, grid, ctx, true, 1.), 2),
            (
                WanBlockSpec::reproject(0, grid, DevicePosePhase::Reproject),
                1,
            ),
        ] {
            let block = block.resident(WanAttentionProfile::Bf16Sdpa);
            let original = block.prepare().unwrap();
            let direct = block.with_bf16_io_layer_norm().prepare().unwrap();
            let program = direct.family().program();
            let old = original.family().program();
            assert_eq!(old.input_tensor_specs(), program.input_tensor_specs());
            assert_eq!(old.weights(), program.weights());
            assert_eq!(old.outputs(), program.outputs());
            let old_nodes = &old.blocks()[0].nodes;
            let nodes = &program.blocks()[0].nodes;
            assert_eq!(old_nodes.len(), nodes.len() + 2 * sites);
            let norm = OperationId::new(LAYER_NORM_F32_AFFINE_BF16_IO_OPERATION_ID).unwrap();
            assert_eq!(
                nodes.iter().filter(|n| n.operation_id == norm).count(),
                sites
            );
            assert_eq!(
                old_nodes
                    .iter()
                    .filter(|n| n.operation_id.as_str() == LAYER_NORM_F32_OPERATION_ID)
                    .count(),
                sites
            );
            let profile = direct.family().numerical_profile();
            let arithmetic = profile
                .operations
                .iter()
                .find(|op| op.operation_id == norm)
                .unwrap();
            assert_eq!(arithmetic.multiplication_type, Some(ElementType::F32));
            assert_eq!(arithmetic.accumulation_type, Some(ElementType::F32));
            for n in nodes.iter().filter(|n| n.operation_id == norm) {
                let cast = old_nodes.iter().find(|x| x.id == n.id).unwrap();
                assert_eq!(cast.operation_id.as_str(), CAST_F32_TO_BF16_OPERATION_ID);
                assert_eq!(cast.outputs, n.outputs);
                let affine = old_nodes.iter().find(|x| x.outputs == cast.inputs).unwrap();
                assert_eq!(affine.inputs[1..], n.inputs[1..]);
                assert_eq!(affine.attributes, n.attributes);
                let widen = old_nodes
                    .iter()
                    .find(|x| x.outputs[0] == affine.inputs[0])
                    .unwrap();
                assert_eq!(widen.operation_id.as_str(), CAST_BF16_TO_F32_OPERATION_ID);
                assert_eq!(widen.inputs[0], n.inputs[0]);
                assert_eq!(n.outputs.len(), 1);
                assert_eq!(profile.boundaries[&n.outputs[0]], ElementType::Bf16);
            }
        }
        let small = WanBlockSpec::reproject(
            0,
            WanPatchGrid {
                frames: 1,
                height: 1,
                width: 32,
            },
            DevicePosePhase::Reproject,
        )
        .resident(WanAttentionProfile::Bf16Sdpa);
        assert_eq!(
            small.prepare().unwrap().family().program(),
            small
                .with_bf16_io_layer_norm()
                .prepare()
                .unwrap()
                .family()
                .program()
        );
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
