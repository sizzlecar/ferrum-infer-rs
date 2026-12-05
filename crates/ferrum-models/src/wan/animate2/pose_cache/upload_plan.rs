//! Weightless transfer program used by the two alternating GPU staging slots.
use super::{invalid, EncodedHostPose, PoseCacheDtype, PoseWindowKey, CODES, SCALES};
use crate::wan::animate2::block;
use ferrum_runtime::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

const FAMILY: &str = "family.wan.pose_upload";
const PROFILE: &str = "wan.pose_upload.h256.v1";
const META: &str = "metadata.wan.pose_upload";
pub(super) const STAGED: &str = "value.wan.pose_upload.staged";
const VERSION: ContractVersion = ContractVersion::new(1, 0);
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PoseUploadPlan {
    rows: u64,
    width: u64,
    dtype: PoseCacheDtype,
}
impl PoseUploadPlan {
    pub fn new(key: &PoseWindowKey, dtype: PoseCacheDtype) -> Result<Self, VNextError> {
        let c = Self {
            rows: key.rows() as u64,
            width: key.hidden() as u64,
            dtype,
        };
        c.validate()?;
        Ok(c)
    }
    fn validate(self) -> Result<(), VNextError> {
        if self.rows == 0
            || self.rows > i32::MAX as u64
            || self.width == 0
            || self
                .rows
                .checked_mul(self.width)
                .and_then(|n| n.checked_mul(2))
                .is_none()
            || self.dtype == PoseCacheDtype::Int8ConvRot && self.width % 256 != 0
        {
            return Err(invalid("invalid pose upload matrix"));
        }
        Ok(())
    }
    pub fn prepare(self) -> Result<(PreparedModelFamily, ProgramPlanCompileOptions), VNextError> {
        self.validate()?;
        let family = TypedFamilyRegistration::new(Family(ModelFamilyId::new(FAMILY)?))
            .prepare_with_profile(
                &serde_json::to_value(self).map_err(invalid)?,
                &NumericalProfileId::new(PROFILE).map_err(invalid)?,
            )?;
        let mut specs = family.program().input_tensor_specs().clone();
        specs.insert(ProgramValueId::new(STAGED)?, self.spec(ElementType::Bf16));
        Ok((family, ProgramPlanCompileOptions::new(specs)?))
    }
    fn spec(self, ty: ElementType) -> ProgramTensorSpec {
        ProgramTensorSpec {
            dimensions: if ty == ElementType::F32 {
                vec![self.rows]
            } else {
                vec![self.rows, self.width]
            },
            element_type: ty,
            layout: ResolvedTensorLayout::Contiguous,
        }
    }
    fn op(self) -> &'static str {
        match self.dtype {
            PoseCacheDtype::Bf16 => ROW_GATHER_BF16_OPERATION_ID,
            PoseCacheDtype::Int8ConvRot => ComfyConvRotRowOperation::Unpack.id(),
        }
    }
    fn build(self, family: ModelFamilyId) -> Result<ModelProgram, VNextError> {
        let mut attrs = BTreeMap::new();
        let ports = match self.dtype {
            PoseCacheDtype::Bf16 => {
                for (n, v) in [
                    ("batch", SemanticValue::Unsigned(1)),
                    ("column_start", SemanticValue::Unsigned(0)),
                    ("column_count", SemanticValue::Unsigned(self.width)),
                    (
                        "run_lengths",
                        SemanticValue::Integers(vec![self.rows as i64]),
                    ),
                    ("source_starts", SemanticValue::Integers(vec![0])),
                    ("source_batch_strides", SemanticValue::Integers(vec![0])),
                    ("source_row_strides", SemanticValue::Integers(vec![1])),
                ] {
                    attrs.insert(AttributeId::new(n)?, v);
                }
                vec![(block::X, ElementType::Bf16)]
            }
            PoseCacheDtype::Int8ConvRot => {
                vec![(CODES, ElementType::I8), (SCALES, ElementType::F32)]
            }
        };
        let inputs: Vec<_> = ports
            .iter()
            .map(|(name, _)| ProgramValueId::new(*name))
            .collect::<Result<_, _>>()?;
        let specs = inputs
            .iter()
            .cloned()
            .zip(ports.into_iter().map(|(_, ty)| self.spec(ty)))
            .collect();
        let output = ProgramValueId::new(STAGED)?;
        ModelProgram::new(
            family,
            inputs.clone(),
            vec![ProgramBlock {
                id: "block.wan.pose_upload".into(),
                nodes: vec![ProgramNode {
                    id: NodeId::new("node.wan.pose_upload")?,
                    operation_id: OperationId::new(self.op())?,
                    required_version: VERSION,
                    work: ProgramNodeWorkSpec::Fixed,
                    inputs,
                    outputs: vec![output.clone()],
                    attributes: attrs,
                }],
            }],
            vec![],
            vec![],
            vec![output],
        )?
        .with_input_tensor_specs(specs)
    }
    pub fn encoded_inputs(
        self,
        encoded: EncodedHostPose,
    ) -> Result<Vec<ManagedHostTensor>, VNextError> {
        if self.dtype != PoseCacheDtype::Int8ConvRot
            || self.rows != encoded.rows()
            || self.width != encoded.width()
        {
            return Err(invalid("staging payload shape or dtype mismatch"));
        }
        [
            (CODES, ElementType::I8, encoded.codes().clone()),
            (SCALES, ElementType::F32, encoded.scales().clone()),
        ]
        .into_iter()
        .map(|(id, ty, bytes)| {
            let spec = self.spec(ty);
            ManagedHostTensor::new(
                ProgramValueId::new(id)?,
                ResolvedTensorSpec::new(spec.dimensions, ty, spec.layout)?,
                bytes,
            )
        })
        .collect()
    }
}
struct Family(ModelFamilyId);
impl ModelFamilyProvider for Family {
    type Config = PoseUploadPlan;
    fn family_id(&self) -> &ModelFamilyId {
        &self.0
    }
    fn external_metadata_ids(&self) -> BTreeSet<ExternalModelMetadataId> {
        BTreeSet::from([ExternalModelMetadataId::new(META).expect("valid metadata")])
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
            return Err(invalid("noncanonical pose upload config"));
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
    fn weights(&self, _: &Self::Config) -> Result<ModelWeights, VNextError> {
        Ok(ModelWeights::None)
    }
    fn numerical_profiles(&self, c: &Self::Config) -> Result<FamilyNumericalProfiles, VNextError> {
        let id = NumericalProfileId::new(PROFILE).map_err(invalid)?;
        let output = ProgramValueId::new(STAGED)?;
        let arithmetic = (c.dtype == PoseCacheDtype::Int8ConvRot).then_some(ElementType::F32);
        FamilyNumericalProfiles::new(
            &self.0,
            VERSION,
            vec![NumericalExecutionProfile {
                id: id.clone(),
                version: VERSION,
                family_id: self.0.clone(),
                primary_activation: output.clone(),
                boundaries: BTreeMap::from([(output, ElementType::Bf16)]),
                states: vec![],
                kv_storage: vec![],
                operations: vec![NumericalOperationContract {
                    operation_id: OperationId::new(c.op())?,
                    version: VERSION,
                    multiplication_type: arithmetic,
                    accumulation_type: arithmetic,
                    staged_arithmetic: None,
                    composite_arithmetic: None,
                }],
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
            return Err(invalid("unexpected pose upload profile"));
        }
        c.build(self.0.clone())
    }
    fn semantic_metadata(&self, _: &Self::Config) -> Result<ModelSemanticMetadata, VNextError> {
        Ok(ModelSemanticMetadata::TensorComponent)
    }
}
