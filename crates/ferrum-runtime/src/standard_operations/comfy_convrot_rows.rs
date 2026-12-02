//! Row-local regular H256 INT8 storage. Each complete row has an independent
//! F32 scale. Encoding uses BF16 division and deterministic RNE. Decoding
//! multiplies before four ordered H4 stages and rounds only at BF16 output.
use super::*;

pub const COMFY_PACK_ROWS_CAPABILITY: &str = "capability.operation.comfy_convrot.pack_rows.bf16_i8";
pub const COMFY_UNPACK_ROWS_CAPABILITY: &str =
    "capability.operation.comfy_convrot.unpack_rows.i8_bf16";
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComfyConvRotRowOperation {
    Pack,
    Unpack,
}
impl ComfyConvRotRowOperation {
    pub const fn id(self) -> &'static str {
        match self {
            Self::Pack => "operation.comfy_convrot.pack_rows.bf16_i8",
            Self::Unpack => "operation.comfy_convrot.unpack_rows.i8_bf16",
        }
    }
    pub const fn capability(self) -> &'static str {
        match self {
            Self::Pack => COMFY_PACK_ROWS_CAPABILITY,
            Self::Unpack => COMFY_UNPACK_ROWS_CAPABILITY,
        }
    }
    pub fn contract(self) -> Result<StandardOperationContract, VNextError> {
        let rows = DimensionConstraint::Symbol("rows".into());
        let dimensions = vec![rows.clone(), DimensionConstraint::Symbol("width".into())];
        let (plain_access, encoded_access) = match self {
            Self::Pack => (TensorAccess::Read, TensorAccess::Write),
            Self::Unpack => (TensorAccess::Write, TensorAccess::Read),
        };
        let plain = vec![contiguous_tensor(
            dimensions.clone(),
            [ElementType::Bf16],
            plain_access,
        )?];
        let encoded = vec![
            contiguous_tensor(dimensions, [ElementType::I8], encoded_access)?,
            contiguous_tensor(vec![rows], [ElementType::F32], encoded_access)?,
        ];
        let (inputs, outputs) = match self {
            Self::Pack => (plain, encoded),
            Self::Unpack => (encoded, plain),
        };
        let descriptor = OperationDescriptor {
            id: OperationId::new(self.id())?,
            version: ContractVersion::new(1, 0),
            inputs,
            outputs,
            attributes: AttributeSchema::new(BTreeMap::new())?,
            resources: ResourceRequirements {
                minimum_value_alignment_bytes: 16,
                ..no_auxiliary_resources()
            },
            oracle: OracleSpec::OperationDefined,
            provider: provider_requirement(self.capability(), ContractVersion::new(1, 0))?,
            profile_phase: ProfilePhase::Forward,
        };
        descriptor.validate()?;
        Ok(StandardOperationContract { descriptor })
    }
}
