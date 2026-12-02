//! Independently admitted encoder layers. Each layer owns its seven decoded
//! projection weights, both pre-norms and its own relative position table.
use super::{forward_source::LayerSource, Umt5XxlCheckpoint, XXL};
use ferrum_runtime::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

mod graph;

const INPUT: &str = "value.umt5.input";
const OUTPUT: &str = "value.umt5.output";
const PROFILE: &str = "umt5.xxl.scaled_fp8.f32.v1";
const METADATA: &str = "metadata.umt5.xxl.scaled_fp8";
const VERSION: ContractVersion = ContractVersion::new(1, 0);

fn invalid(msg: impl std::fmt::Display) -> VNextError {
    VNextError::InvalidExecutionPlan {
        reason: format!("UMT5 encoder: {msg}"),
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LayerConfig {
    layer: usize,
    rows: u32,
}

/// Input and output are contiguous F32[valid_rows,4096]. The last of the 24
/// layers includes the final RMS normalization before masked rows are restored.
pub struct Umt5LayerPlan {
    config: LayerConfig,
    family: PreparedModelFamily,
    options: ProgramPlanCompileOptions,
}
impl Umt5LayerPlan {
    pub const LAYERS: usize = XXL.layers;
    pub const INPUT: &'static str = INPUT;
    pub const OUTPUT: &'static str = OUTPUT;

    pub fn new(layer: usize, valid_rows: usize) -> Result<Self, VNextError> {
        let config = LayerConfig {
            layer,
            rows: valid_rows.try_into().map_err(invalid)?,
        };
        let family = TypedFamilyRegistration::new(Family {
            id: ModelFamilyId::new("family.umt5.xxl.encoder_layer")?,
        })
        .prepare_with_profile(
            &serde_json::to_value(&config).map_err(invalid)?,
            &NumericalProfileId::new(PROFILE).map_err(invalid)?,
        )?;
        let options = ProgramPlanCompileOptions::new(graph::build(&config)?.specs)?;
        Ok(Self {
            config,
            family,
            options,
        })
    }
    pub fn family(&self) -> &PreparedModelFamily {
        &self.family
    }
    pub fn compile_options(&self) -> &ProgramPlanCompileOptions {
        &self.options
    }
    pub fn weight_source<'a>(
        &'a self,
        checkpoint: &'a Umt5XxlCheckpoint,
        host: &'a HostMemoryAccount,
    ) -> impl WeightComponentSource + 'a {
        LayerSource {
            checkpoint,
            host,
            rows: self.config.rows as usize,
        }
    }
}

struct Family {
    id: ModelFamilyId,
}
impl ModelFamilyProvider for Family {
    type Config = LayerConfig;
    fn family_id(&self) -> &ModelFamilyId {
        &self.id
    }
    fn external_metadata_ids(&self) -> BTreeSet<ExternalModelMetadataId> {
        BTreeSet::from([ExternalModelMetadataId::new(METADATA).expect("constant metadata ID")])
    }
    fn validate_config_identity(&self, raw: &Value, c: &LayerConfig) -> Result<(), VNextError> {
        if c.layer >= XXL.layers || c.rows == 0 || serde_json::to_value(c).map_err(invalid)? != *raw
        {
            return Err(invalid(
                "layer index, sequence length or canonical configuration is invalid",
            ));
        }
        Ok(())
    }
    fn validated_external_metadata_id(
        &self,
        raw: &Value,
        c: &LayerConfig,
    ) -> Result<ExternalModelMetadataId, VNextError> {
        self.validate_config_identity(raw, c)?;
        ExternalModelMetadataId::new(METADATA)
    }
    fn parse_config(&self, raw: &Value) -> Result<LayerConfig, VNextError> {
        let c = serde_json::from_value(raw.clone()).map_err(invalid)?;
        self.validate_config_identity(raw, &c)?;
        Ok(c)
    }
    fn weights(&self, c: &LayerConfig) -> Result<ModelWeights, VNextError> {
        Ok(ModelWeights::Stored(graph::build(c)?.schema))
    }
    fn numerical_profiles(&self, c: &LayerConfig) -> Result<FamilyNumericalProfiles, VNextError> {
        let graph = graph::build(c)?;
        let mut operations = BTreeMap::new();
        let mut boundaries = BTreeMap::new();
        for node in graph.program.blocks().iter().flat_map(|b| &b.nodes) {
            let id = &node.operation_id;
            operations
                .entry(id.clone())
                .or_insert_with(|| NumericalOperationContract {
                    operation_id: id.clone(),
                    version: VERSION,
                    multiplication_type: (id.as_str() != PLAIN_RESIDUAL_ADD_F32_OPERATION_ID)
                        .then_some(ElementType::F32),
                    accumulation_type: Some(ElementType::F32),
                    staged_arithmetic: None,
                    composite_arithmetic: None,
                });
            boundaries.extend(node.outputs.iter().map(|v| (v.clone(), ElementType::F32)));
        }
        let profile = NumericalProfileId::new(PROFILE).map_err(invalid)?;
        FamilyNumericalProfiles::new(
            &self.id,
            VERSION,
            vec![NumericalExecutionProfile {
                id: profile.clone(),
                family_id: self.id.clone(),
                version: VERSION,
                kv_storage: vec![],
                states: vec![],
                primary_activation: ProgramValueId::new(OUTPUT)?,
                boundaries,
                operations: operations.into_values().collect(),
            }],
            vec![profile],
        )
    }
    fn semantic_program(
        &self,
        c: &LayerConfig,
        profile: &NumericalExecutionProfile,
    ) -> Result<ModelProgram, VNextError> {
        if self.numerical_profiles(c)?.resolve(&profile.id)? != profile {
            return Err(invalid("unexpected layer numerical profile"));
        }
        Ok(graph::build(c)?.program)
    }
    fn semantic_metadata(&self, _: &LayerConfig) -> Result<ModelSemanticMetadata, VNextError> {
        Ok(ModelSemanticMetadata::TensorComponent)
    }
}
