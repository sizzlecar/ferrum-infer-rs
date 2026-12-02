//! Prepared, independently executable Wan transformer block components.
use super::super::rope::WanPatchGrid;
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
}
pub struct WanBlockPlan {
    config: Configuration,
    family: PreparedModelFamily,
    options: ProgramPlanCompileOptions,
}
impl WanBlockPlan {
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
    let config = Configuration { layer, grid };
    let family = TypedFamilyRegistration::new(Family(ModelFamilyId::new(FAMILY)?))
        .prepare_with_profile(
            &serde_json::to_value(&config).map_err(invalid)?,
            &NumericalProfileId::new(PROFILE).map_err(invalid)?,
        )?;
    let options = ProgramPlanCompileOptions::new(graph::build(&config)?.specs)?;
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
        Ok(ModelWeights::Stored(graph::build(c)?.schema))
    }
    fn numerical_profiles(&self, c: &Configuration) -> Result<FamilyNumericalProfiles, VNextError> {
        let graph = graph::build(c)?;
        let mut operations = BTreeMap::new();
        let mut boundaries = BTreeMap::new();
        for node in graph.program.blocks().iter().flat_map(|b| &b.nodes) {
            let op = &node.operation_id;
            let staged = (op.as_str() == COMFY_CONVROT_W8A8_BIAS_BF16_OPERATION_ID)
                .then(StagedNumericalArithmetic::comfy_convrot_w8a8_bias_bf16);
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
                    .map(|id| (id.clone(), ElementType::Bf16)),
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
                states: vec![],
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
        Ok(graph::build(c)?.program)
    }
    fn semantic_metadata(&self, _: &Configuration) -> Result<ModelSemanticMetadata, VNextError> {
        Ok(ModelSemanticMetadata::TensorComponent)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
