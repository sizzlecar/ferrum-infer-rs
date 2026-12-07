//! Host-gathered lexical embeddings are projected into gated residual streams.
use super::*;

pub const PLE_INJECT_BF16_OPERATION_ID: &str = "operation.ple.inject.bf16";
pub const PLE_INJECT_BF16_CAPABILITY_ID: &str = "capability.operation.ple.inject.bf16";

/// Learned projections, per-stream normalization, gated value, and causal
/// dilated depthwise convolution. Each request owns its own convolution state.
pub fn ple_inject_bf16_contract() -> Result<StandardOperationContract, VNextError> {
    use TensorAccess::{Read, ReadWrite, Write};
    let tensor = |dims: &[&str], access| {
        contiguous_tensor(
            dims.iter().map(|name| symbol(name)).collect(),
            [ElementType::Bf16],
            access,
        )
    };
    let mut resources = no_auxiliary_resources();
    resources.scratch = ResourcePresenceRequirement::Required;
    // Providers can bind sequence-owned convolution history through a replay slot.
    resources.binding = ResourcePresenceRequirement::Optional;
    let version = ContractVersion::new(1, 0);
    let descriptor = OperationDescriptor {
        id: OperationId::new(PLE_INJECT_BF16_OPERATION_ID)?,
        version,
        inputs: vec![
            tensor(&["tokens", "hyper_size"], Read)?,
            tensor(&["tokens", "embedding_width"], Read)?,
            tensor(&["hyper_size", "embedding_width"], Read)?,
            tensor(&["hidden_size", "embedding_width"], Read)?,
            tensor(&["hyper_size"], Read)?,
            tensor(&["hyper_size"], Read)?,
            tensor(&["hyper_size"], Read)?,
            tensor(&["hyper_size", "conv_kernel"], Read)?,
            tensor(&["hyper_size", "history_length"], ReadWrite)?,
        ],
        outputs: vec![tensor(&["tokens", "hyper_size"], Write)?],
        attributes: AttributeSchema::new(BTreeMap::from([
            unsigned_attribute("hidden_size")?,
            unsigned_attribute("hyper_size")?,
            unsigned_attribute("stream_count")?,
            unsigned_attribute("embedding_width")?,
            unsigned_attribute("conv_kernel")?,
            unsigned_attribute("dilation")?,
            unsigned_attribute("history_length")?,
            positive_epsilon_attribute("epsilon")?,
            nonnegative_unsigned_attribute("layer_index")?,
        ]))?,
        resources,
        oracle: OracleSpec::OperationDefined,
        provider: provider_requirement(PLE_INJECT_BF16_CAPABILITY_ID, version)?,
        profile_phase: ProfilePhase::Forward,
    };
    descriptor.validate()?;
    Ok(StandardOperationContract { descriptor })
}
