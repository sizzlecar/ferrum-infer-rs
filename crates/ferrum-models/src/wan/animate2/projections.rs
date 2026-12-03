//! Patch, timestep, and encoder projections shared by the two Animate-2 branches.
use super::{block::use_fp32_modulation, WanAnimate2Checkpoint, WIDTH};
use crate::wan::rope::WanPatchGrid;
use ferrum_runtime::*;
use half::bf16;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

mod graph;
pub mod io;
mod weights;
pub use weights::WanProjectionWeights;
const FAMILY: &str = "family.wan.animate2.projections";
const PROFILE: &str = "wan.animate2.projections.bf16.v1";
const META: &str = "metadata.wan.animate2.projections";
const VERSION: ContractVersion = ContractVersion::new(1, 0);
pub const HEAD_INPUT: &str = "value.wan.projections.head_input";
pub const HEAD_SHIFT: &str = "value.wan.projections.head_shift";
pub const HEAD_FACTOR: &str = "value.wan.projections.head_factor";
pub const UNIT_GAMMA: &str = "value.wan.projections.unit_gamma";
pub const ZERO_BETA: &str = "value.wan.projections.zero_beta";
pub const HEAD_OUTPUT: &str = "value.wan.projections.head_output";
pub const PATCHES: &str = "value.wan.projections.patches";
pub const TIMESTEP: &str = "value.wan.projections.timestep";
pub const TEXT: &str = "value.wan.projections.text";
pub const IMAGE: &str = "value.wan.projections.image";
pub const PATCH_OUTPUT: &str = "value.wan.projections.patch_output";
pub const TIME_EMBEDDING: &str = "value.wan.projections.time_embedding";
pub const TIME_OUTPUT: &str = "value.wan.projections.time_projection";
pub const CONTEXT_OUTPUT: &str = "value.wan.projections.context";
fn invalid(err: impl std::fmt::Display) -> VNextError {
    VNextError::InvalidExecutionPlan {
        reason: format!("Wan Animate-2 projection: {err}"),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "stage", rename_all = "snake_case", deny_unknown_fields)]
pub enum WanProjection {
    Patch {
        grid: WanPatchGrid,
    },
    Head {
        grid: WanPatchGrid,
    },
    /// The final transformer block publishes its hidden rows as request state.
    HeadFromState {
        grid: WanPatchGrid,
    },
    Timestep,
    /// Number of text rows produced by the text encoder; CLIP supplies 257 rows.
    Context {
        text_rows: u32,
    },
}
impl WanProjection {
    pub fn prepare(self) -> Result<(PreparedModelFamily, ProgramPlanCompileOptions), VNextError> {
        let family = TypedFamilyRegistration::new(Family(ModelFamilyId::new(FAMILY)?))
            .prepare_with_profile(
                &serde_json::to_value(self).map_err(invalid)?,
                &NumericalProfileId::new(PROFILE).map_err(invalid)?,
            )?;
        Ok((
            family,
            ProgramPlanCompileOptions::new(graph::build(self)?.specs)?,
        ))
    }
    fn validate(self) -> Result<(), VNextError> {
        match self {
            Self::Patch { grid } | Self::Head { grid } | Self::HeadFromState { grid } => {
                let rows = grid.rows().map_err(invalid)?;
                if rows > i32::MAX as u64 {
                    return Err(invalid("too many patch tokens"));
                }
            }
            Self::Context { text_rows } if text_rows == 0 || text_rows > i32::MAX as u32 - 257 => {
                return Err(invalid("invalid context row count"))
            }
            _ => {}
        }
        Ok(())
    }
}
struct Family(ModelFamilyId);
impl ModelFamilyProvider for Family {
    type Config = WanProjection;
    fn family_id(&self) -> &ModelFamilyId {
        &self.0
    }
    fn external_metadata_ids(&self) -> BTreeSet<ExternalModelMetadataId> {
        BTreeSet::from([ExternalModelMetadataId::new(META).expect("constant ID")])
    }
    fn parse_config(&self, raw: &serde_json::Value) -> Result<Self::Config, VNextError> {
        let c = serde_json::from_value(raw.clone()).map_err(invalid)?;
        self.validate_config_identity(raw, &c)?;
        Ok(c)
    }
    fn validate_config_identity(
        &self,
        raw: &serde_json::Value,
        c: &Self::Config,
    ) -> Result<(), VNextError> {
        c.validate()?;
        if serde_json::to_value(c).map_err(invalid)? != *raw {
            return Err(invalid("config identity mismatch"));
        }
        Ok(())
    }
    fn validated_external_metadata_id(
        &self,
        raw: &serde_json::Value,
        c: &Self::Config,
    ) -> Result<ExternalModelMetadataId, VNextError> {
        self.validate_config_identity(raw, c)?;
        ExternalModelMetadataId::new(META)
    }
    fn weights(&self, c: &Self::Config) -> Result<ModelWeights, VNextError> {
        Ok(ModelWeights::Stored(graph::build(*c)?.weights))
    }
    fn numerical_profiles(&self, c: &Self::Config) -> Result<FamilyNumericalProfiles, VNextError> {
        let g = graph::build(*c)?;
        let mut operations = BTreeMap::new();
        let mut boundaries = BTreeMap::new();
        for node in g.program.blocks().iter().flat_map(|b| &b.nodes) {
            let op = &node.operation_id;
            let compute = !matches!(
                op.as_str(),
                CAST_BF16_TO_F32_OPERATION_ID
                    | CAST_F32_TO_BF16_OPERATION_ID
                    | BATCHED_ROW_CONCAT_BF16_OPERATION_ID
                    | ROW_GATHER_BF16_OPERATION_ID
            );
            operations
                .entry(op.clone())
                .or_insert_with(|| NumericalOperationContract {
                    operation_id: op.clone(),
                    version: VERSION,
                    multiplication_type: compute.then_some(ElementType::F32),
                    accumulation_type: compute.then_some(ElementType::F32),
                    staged_arithmetic: None,
                    composite_arithmetic: None,
                });
            for id in &node.outputs {
                boundaries.insert(id.clone(), g.specs[id].element_type);
            }
        }
        let id = NumericalProfileId::new(PROFILE).map_err(invalid)?;
        FamilyNumericalProfiles::new(
            &self.0,
            VERSION,
            vec![NumericalExecutionProfile {
                id: id.clone(),
                family_id: self.0.clone(),
                version: VERSION,
                primary_activation: g.program.outputs()[0].clone(),
                boundaries,
                states: g.program.states().to_vec(),
                kv_storage: vec![],
                operations: operations.into_values().collect(),
            }],
            vec![id],
        )
    }
    fn semantic_program(
        &self,
        c: &Self::Config,
        p: &NumericalExecutionProfile,
    ) -> Result<ModelProgram, VNextError> {
        if self.numerical_profiles(c)?.resolve(&p.id)? != p {
            return Err(invalid("unknown profile"));
        }
        Ok(graph::build(*c)?.program)
    }
    fn semantic_metadata(&self, _: &Self::Config) -> Result<ModelSemanticMetadata, VNextError> {
        Ok(ModelSemanticMetadata::TensorComponent)
    }
}
