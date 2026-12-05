use super::{invalid, program, weights, WanVaeDirection};
use ferrum_runtime::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WanVaePhase {
    #[default]
    Whole,
    /// One RGB frame or one latent, plus the initial per-layer histories.
    First,
    /// Four RGB frames or one latent, plus the rolling per-layer histories.
    Continue,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "WireConfig")]
pub struct WanVaeConfig {
    pub(super) direction: WanVaeDirection,
    pub(super) frames: u64,
    pub(super) phase: WanVaePhase,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub(super) device_history: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub(super) fused_spatial_attention: bool,
    height: u64,
    width: u64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireConfig {
    #[serde(default)]
    device_history: bool,
    #[serde(default)]
    fused_spatial_attention: bool,
    #[serde(default)]
    phase: WanVaePhase,
    direction: WanVaeDirection,
    frames: u64,
    height: u64,
    width: u64,
}
impl TryFrom<WireConfig> for WanVaeConfig {
    type Error = VNextError;
    fn try_from(w: WireConfig) -> Result<Self, VNextError> {
        let c = Self {
            direction: w.direction,
            frames: w.frames,
            height: w.height,
            width: w.width,
            phase: w.phase,
            device_history: w.device_history,
            fused_spatial_attention: w.fused_spatial_attention,
        };
        c.validate()?;
        Ok(c)
    }
}
impl WanVaeConfig {
    /// Frames and spatial extents describe the RGB video in both directions.
    pub fn new(
        direction: WanVaeDirection,
        frames: u64,
        height: u64,
        width: u64,
    ) -> Result<Self, VNextError> {
        let c = Self {
            phase: WanVaePhase::Whole,
            device_history: false,
            fused_spatial_attention: false,
            direction,
            frames,
            height,
            width,
        };
        c.validate()?;
        Ok(c)
    }
    /// Compile one reusable chunk of a causal stream. Use First once, then
    /// Continue once per four further pixel frames.
    pub fn stream_chunk(
        direction: WanVaeDirection,
        phase: WanVaePhase,
        height: u64,
        width: u64,
    ) -> Result<Self, VNextError> {
        let frames = match phase {
            WanVaePhase::Whole => {
                return Err(invalid("use the complete clip constructor for Whole"))
            }
            WanVaePhase::First => 1,
            WanVaePhase::Continue => 4,
        };
        let c = Self {
            direction,
            frames,
            height,
            width,
            device_history: false,
            fused_spatial_attention: false,
            phase,
        };
        c.validate()?;
        Ok(c)
    }
    pub(super) fn profile_id(&self) -> &'static str {
        if self.fused_spatial_attention {
            "wan.vae.bf16_fused_spatial_attention.v1"
        } else {
            WanVaeFamily::PROFILE_ID
        }
    }
    pub(super) fn validate(&self) -> Result<(), VNextError> {
        let valid_clock = match self.phase {
            WanVaePhase::Whole => self.frames > 0 && (self.frames - 1) % 4 == 0,
            WanVaePhase::First => self.frames == 1,
            WanVaePhase::Continue => self.frames == 4,
        };
        if (self.device_history && self.phase == WanVaePhase::Whole)
            || !valid_clock
            || self.height == 0
            || self.width == 0
            || self.height % 8 != 0
            || self.width % 8 != 0
        {
            return Err(invalid(
                "requires 4k+1 frames and positive pixel dimensions divisible by eight",
            ));
        }
        ResolvedTensorSpec::new(
            vec![self.frames, 3 * 384, self.height, self.width],
            ElementType::Bf16,
            ResolvedTensorLayout::Contiguous,
        )?
        .minimum_storage_bytes()?;
        Ok(())
    }
    pub fn input_dims(&self) -> [u64; 4] {
        match self.direction {
            WanVaeDirection::Encode => [self.frames, 3, self.height, self.width],
            WanVaeDirection::Decode => [
                (self.frames - 1) / 4 + 1,
                16,
                self.height / 8,
                self.width / 8,
            ],
        }
    }
    pub fn output_dims(&self) -> [u64; 4] {
        match self.direction {
            WanVaeDirection::Decode => [self.frames, 3, self.height, self.width],
            WanVaeDirection::Encode => [
                (self.frames - 1) / 4 + 1,
                16,
                self.height / 8,
                self.width / 8,
            ],
        }
    }
    pub fn output_id(&self) -> &'static str {
        match self.direction {
            WanVaeDirection::Encode => "value.wan.vae.posterior_mean",
            WanVaeDirection::Decode => "value.wan.vae.decoder.head.2",
        }
    }
    /// Deterministic I32 plane maps for the selected temporal geometry.
    /// Bind alongside the BF16 frames input; first-frame plans have no maps.
    pub fn temporal_inputs(
        &self,
        host: &HostMemoryAccount,
    ) -> Result<Vec<ManagedHostTensor>, VNextError> {
        program::build(self)?
            .maps
            .into_values()
            .map(|m| m.managed(host))
            .collect()
    }
    pub fn compile_options(&self) -> Result<ProgramPlanCompileOptions, VNextError> {
        ProgramPlanCompileOptions::new(program::build(self)?.specs)
    }
}

pub struct WanVaeFamily {
    id: ModelFamilyId,
}
impl WanVaeFamily {
    pub const FAMILY_ID: &'static str = "family.wan.vae";
    pub const PROFILE_ID: &'static str = "wan.vae.bf16_norm_f32_accum.v1";
    pub const INPUT_ID: &'static str = "value.wan.vae.input";
    const METADATA_ID: &'static str = "metadata.wan.vae";
    pub fn new() -> Result<Self, VNextError> {
        Ok(Self {
            id: ModelFamilyId::new(Self::FAMILY_ID)?,
        })
    }
}
impl ModelFamilyProvider for WanVaeFamily {
    type Config = WanVaeConfig;
    fn family_id(&self) -> &ModelFamilyId {
        &self.id
    }
    fn external_metadata_ids(&self) -> BTreeSet<ExternalModelMetadataId> {
        BTreeSet::from([
            ExternalModelMetadataId::new(Self::METADATA_ID).expect("constant Wan VAE metadata ID")
        ])
    }
    fn parse_config(&self, raw: &serde_json::Value) -> Result<Self::Config, VNextError> {
        let c: WanVaeConfig = serde_json::from_value(raw.clone()).map_err(invalid)?;
        c.validate()?;
        Ok(c)
    }
    fn validate_config_identity(
        &self,
        raw: &serde_json::Value,
        c: &Self::Config,
    ) -> Result<(), VNextError> {
        if self.parse_config(raw)? != *c {
            return Err(invalid("Wan VAE configuration differs"));
        }
        Ok(())
    }
    fn validated_external_metadata_id(
        &self,
        raw: &serde_json::Value,
        c: &Self::Config,
    ) -> Result<ExternalModelMetadataId, VNextError> {
        self.validate_config_identity(raw, c)?;
        ExternalModelMetadataId::new(Self::METADATA_ID)
    }
    fn weights(&self, c: &Self::Config) -> Result<ModelWeights, VNextError> {
        c.validate()?;
        Ok(ModelWeights::Stored(weights::schema(c)?))
    }
    fn numerical_profiles(&self, c: &Self::Config) -> Result<FamilyNumericalProfiles, VNextError> {
        let g = program::build(c)?;
        let nodes = || g.program.blocks().iter().flat_map(|b| &b.nodes);
        let operations = nodes()
            .map(|n| n.operation_id.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(|id| {
                let copy = matches!(
                    id.as_str(),
                    SPATIAL_UPSAMPLE_GATHER_BF16_OPERATION_ID
                        | NCHW_TO_PLANE_ROWS_BF16_OPERATION_ID
                        | PLANE_ROWS_TO_NCHW_BF16_OPERATION_ID
                        | ROW_INDEX_GATHER_OR_ZERO_BF16_OPERATION_ID
                        | MERGE_LEADING_BATCH_BF16_OPERATION_ID
                        | MERGE_LEADING_BATCH_BF16_VIEW_OPERATION_ID
                        | SPLIT_LEADING_BATCH_BF16_VIEW_OPERATION_ID
                        | BATCHED_ROW_CONCAT_BF16_OPERATION_ID
                );
                let add = id.as_str() == PLAIN_RESIDUAL_ADD_NCHW_BF16_OPERATION_ID;
                NumericalOperationContract {
                    operation_id: id,
                    version: ContractVersion::new(1, 0),
                    multiplication_type: (!copy && !add).then_some(ElementType::F32),
                    accumulation_type: (!copy).then_some(ElementType::F32),
                    staged_arithmetic: None,
                    composite_arithmetic: None,
                }
            })
            .collect();
        let p = NumericalExecutionProfile {
            id: NumericalProfileId::new(c.profile_id()).map_err(invalid)?,
            family_id: self.id.clone(),
            version: ContractVersion::new(1, 0),
            primary_activation: ProgramValueId::new(c.output_id())?,
            boundaries: nodes()
                .flat_map(|n| &n.outputs)
                .map(|id| (id.clone(), ElementType::Bf16))
                .collect(),
            operations,
            states: g.program.states().to_vec(),
            kv_storage: vec![],
        };
        let default = p.id.clone();
        FamilyNumericalProfiles::new(&self.id, ContractVersion::new(1, 0), vec![p], vec![default])
    }
    fn semantic_program(
        &self,
        c: &Self::Config,
        p: &NumericalExecutionProfile,
    ) -> Result<ModelProgram, VNextError> {
        if self.numerical_profiles(c)?.resolve(&p.id)? != p {
            return Err(invalid("Wan VAE numerical profile differs"));
        }
        Ok(program::build(c)?.program)
    }
    fn semantic_metadata(&self, _: &Self::Config) -> Result<ModelSemanticMetadata, VNextError> {
        Ok(ModelSemanticMetadata::TensorComponent)
    }
}
