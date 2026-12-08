//! Router logits and the shared SwiGLU expert remain BF16 for both formats.
//! The packed path consumes the checkpoint's E2M1 nibbles, linear-order E4M3
//! block scales and independent F32 weight/activation globals directly.
use super::*;

pub const ROUTED_SHARED_SWIGLU_MOE_BF16_OPERATION_ID: &str =
    "operation.routed_shared_swiglu_moe.bf16";
pub const ROUTED_SHARED_SWIGLU_MOE_BF16_CAPABILITY_ID: &str =
    "capability.operation.routed_shared_swiglu_moe.bf16";
pub const ROUTED_SHARED_NVFP4_MOE_BF16_OPERATION_ID: &str =
    "operation.routed_shared_nvfp4_moe.bf16";
pub const ROUTED_SHARED_NVFP4_MOE_BF16_CAPABILITY_ID: &str =
    "capability.operation.routed_shared_nvfp4_moe.bf16";

/// Equality has to be established from the immutable F32 input-scale values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Nvfp4GateUpCalibration {
    /// Gate and up use the same scale for each expert.
    PerExpert,
    /// Every routed expert uses the same gate and up input scale.
    Uniform,
}
impl Nvfp4GateUpCalibration {
    pub const ATTRIBUTE: &'static str = "shared_gate_up_input_calibration";
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PerExpert => "per_expert",
            Self::Uniform => "uniform",
        }
    }
    pub fn parse(v: &str) -> Option<Self> {
        match v {
            "per_expert" => Some(Self::PerExpert),
            "uniform" => Some(Self::Uniform),
            _ => None,
        }
    }
}

pub fn routed_shared_swiglu_moe_bf16_contract() -> Result<StandardOperationContract, VNextError> {
    causal_bf16::bf16_boundaries(
        routed_shared_swiglu_moe_contract()?,
        ROUTED_SHARED_SWIGLU_MOE_BF16_OPERATION_ID,
        ROUTED_SHARED_SWIGLU_MOE_BF16_CAPABILITY_ID,
    )
}

pub fn routed_shared_nvfp4_moe_bf16_contract() -> Result<StandardOperationContract, VNextError> {
    let mut contract = routed_shared_swiglu_moe_bf16_contract()?;
    let desc = &mut contract.descriptor;
    let read = TensorAccess::Read;
    let packed = |dims: &[&str], dtype| {
        contiguous_tensor(dims.iter().map(|d| symbol(d)).collect(), [dtype], read)
    };
    let mut inputs = vec![desc.inputs[0].clone(), desc.inputs[1].clone()];
    for dimensions in [
        [
            "routed_intermediate_size",
            "hidden_size_half",
            "hidden_size_groups",
        ],
        [
            "routed_intermediate_size",
            "hidden_size_half",
            "hidden_size_groups",
        ],
        [
            "hidden_size",
            "intermediate_size_half",
            "intermediate_size_groups",
        ],
    ] {
        let [rows, half, groups] = dimensions;
        inputs.push(packed(&["expert_count", rows, half], ElementType::U8)?);
        inputs.push(packed(&["expert_count", rows, groups], ElementType::U8)?);
        inputs.push(packed(&["expert_count"], ElementType::F32)?);
        inputs.push(packed(&["expert_count"], ElementType::F32)?);
    }
    inputs.extend_from_slice(&desc.inputs[4..]);
    desc.inputs = inputs;
    let mut attributes = desc.attributes.entries().clone();
    attributes.insert(
        AttributeId::new(Nvfp4GateUpCalibration::ATTRIBUTE)?,
        AttributeSpec {
            value_kind: AttributeValueKind::Text,
            required: false,
            constraint: AttributeConstraint::TextChoices {
                values: [
                    Nvfp4GateUpCalibration::Uniform,
                    Nvfp4GateUpCalibration::PerExpert,
                ]
                .into_iter()
                .map(|x| x.as_str().to_owned())
                .collect(),
            },
        },
    );
    desc.attributes = AttributeSchema::new(attributes)?;
    desc.id = OperationId::new(ROUTED_SHARED_NVFP4_MOE_BF16_OPERATION_ID)?;
    desc.provider = provider_requirement(ROUTED_SHARED_NVFP4_MOE_BF16_CAPABILITY_ID, desc.version)?;
    desc.validate()?;
    Ok(contract)
}
