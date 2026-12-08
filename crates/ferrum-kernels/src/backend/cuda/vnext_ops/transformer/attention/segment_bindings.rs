use super::super::segment_bindings::{state_addresses, ValidationRecipe};
use super::*;

pub(super) fn declare(
    invocation: &BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    precision: AttentionPrecision,
    validations: Vec<ValidationRecipe>,
) -> Result<Option<ferrum_runtime::SegmentBindingDeclaration>, String> {
    let ports = precision.inputs();
    state_addresses::declare(
        invocation,
        "vnext_gated_delta_recurrent_attention_bindings",
        &[
            (ports.conv_state, precision.activation(), 2),
            (ports.delta_state, ElementType::F32, 4),
        ],
        validations,
    )
}
