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
    desc.id = OperationId::new(ROUTED_SHARED_NVFP4_MOE_BF16_OPERATION_ID)?;
    desc.provider = provider_requirement(ROUTED_SHARED_NVFP4_MOE_BF16_CAPABILITY_ID, desc.version)?;
    desc.validate()?;
    Ok(contract)
}
