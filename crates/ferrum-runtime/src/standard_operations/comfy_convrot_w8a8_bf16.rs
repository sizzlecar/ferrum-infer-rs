//! Rotated signed INT8 weights and independent per-output F32 scales.
use super::*;
use crate::{ResolvedTensorLayout, ResolvedTensorSpec};

pub const COMFY_CONVROT_W8A8_BF16_OPERATION_ID: &str = "operation.comfy_convrot_w8a8.bf16";
pub const COMFY_CONVROT_W8A8_BF16_CAPABILITY_ID: &str =
    "capability.operation.comfy_convrot_w8a8.bf16";

pub const COMFY_CONVROT_W8A8_BIAS_BF16_OPERATION_ID: &str =
    "operation.comfy_convrot_w8a8.bias.bf16";
pub const COMFY_CONVROT_W8A8_BIAS_BF16_CAPABILITY_ID: &str =
    "capability.operation.comfy_convrot_w8a8.bias.bf16";

/// BF16 X[M,K], already-rotated I8 W[N,K], F32 channel scales [N,1] -> BF16
/// Y[M,N]. Scale shape is preserved from the canonical checkpoint; scalar,
/// [1], [N] and implicit broadcasting belong to other, unsupported contracts.
/// Regular H256, BF16/A8 row quantization, INT32 GEMM and epilogue follow the
/// separately versioned staged numerical declaration. No bias/correction.
pub fn comfy_convrot_w8a8_bf16_contract() -> Result<StandardOperationContract, VNextError> {
    w8_contract(false)
}

/// Fixed-arity overload of the same W8 projection with trailing BF16 bias [N].
/// Apply RN32(scaled + F32(bias[n])) immediately before the only BF16 store.
pub fn comfy_convrot_w8a8_bias_bf16_contract() -> Result<StandardOperationContract, VNextError> {
    w8_contract(true)
}

pub const COMFY_CONVROT_W8A8_F32_INPUT_BIAS_BF16_OPERATION_ID: &str =
    "operation.comfy_convrot_w8a8.f32_input.bias.bf16";
pub const COMFY_CONVROT_W8A8_F32_INPUT_BIAS_BF16_CAPABILITY_ID: &str =
    "capability.operation.comfy_convrot_w8a8.f32_input.bias.bf16";

/// The preceding activation remains F32 through regular H256. The quantizer
/// uses the original BF16 model's numerator, denominator and quotient
/// rounding. INT32 dot, per-row/output scaling and BF16 bias precede one
/// final BF16 output conversion, as in the original biased linear contract.
pub fn comfy_convrot_w8a8_f32_input_bias_bf16_contract(
) -> Result<StandardOperationContract, VNextError> {
    let mut descriptor = comfy_convrot_w8a8_bias_bf16_contract()?.descriptor;
    descriptor.id = OperationId::new(COMFY_CONVROT_W8A8_F32_INPUT_BIAS_BF16_OPERATION_ID)?;
    descriptor.provider = provider_requirement(
        COMFY_CONVROT_W8A8_F32_INPUT_BIAS_BF16_CAPABILITY_ID,
        ContractVersion::new(1, 0),
    )?;
    descriptor.inputs[0] = contiguous_tensor(
        descriptor.inputs[0].dimensions().to_vec(),
        [ElementType::F32],
        TensorAccess::Read,
    )?;
    descriptor.validate()?;
    Ok(StandardOperationContract { descriptor })
}
pub const COMFY_CONVROT_GELU_TANH_W8A8_BIAS_BF16_OPERATION_ID: &str =
    "operation.comfy_convrot_w8a8.gelu_tanh.bias.bf16";
pub const COMFY_CONVROT_GELU_TANH_W8A8_BIAS_BF16_CAPABILITY_ID: &str =
    "capability.operation.comfy_convrot_w8a8.gelu_tanh.bias.bf16";

/// Apply the source's FP32 tanh-GELU to each BF16 input inside H256, then
/// use the BF16 quantizer, exact INT32 dot and the original biased epilogue.
pub fn comfy_convrot_gelu_tanh_w8a8_bias_bf16_contract(
) -> Result<StandardOperationContract, VNextError> {
    let mut descriptor = comfy_convrot_w8a8_bias_bf16_contract()?.descriptor;
    descriptor.id = OperationId::new(COMFY_CONVROT_GELU_TANH_W8A8_BIAS_BF16_OPERATION_ID)?;
    descriptor.provider = provider_requirement(
        COMFY_CONVROT_GELU_TANH_W8A8_BIAS_BF16_CAPABILITY_ID,
        ContractVersion::new(1, 0),
    )?;
    descriptor.validate()?;
    Ok(StandardOperationContract { descriptor })
}
fn w8_contract(bias: bool) -> Result<StandardOperationContract, VNextError> {
    let (id, capability) = if bias {
        (
            COMFY_CONVROT_W8A8_BIAS_BF16_OPERATION_ID,
            COMFY_CONVROT_W8A8_BIAS_BF16_CAPABILITY_ID,
        )
    } else {
        (
            COMFY_CONVROT_W8A8_BF16_OPERATION_ID,
            COMFY_CONVROT_W8A8_BF16_CAPABILITY_ID,
        )
    };
    let mut descriptor = dense_linear_contract_with_type(
        id,
        ContractVersion::new(1, 0),
        capability,
        ElementType::Bf16,
        OracleSpec::OperationDefined,
    )?
    .descriptor;
    let symbol = |name: &str| DimensionConstraint::Symbol(name.to_owned());
    descriptor.inputs[1] = contiguous_tensor(
        vec![symbol("out_features"), symbol("in_features")],
        [ElementType::I8],
        TensorAccess::Read,
    )?;
    descriptor.inputs.push(contiguous_tensor(
        vec![symbol("out_features"), DimensionConstraint::Exact(1)],
        [ElementType::F32],
        TensorAccess::Read,
    )?);
    if bias {
        descriptor.inputs.push(contiguous_tensor(
            vec![symbol("out_features")],
            [ElementType::Bf16],
            TensorAccess::Read,
        )?);
    }
    descriptor.resources.scratch = ResourcePresenceRequirement::Required;
    descriptor.resources.minimum_value_alignment_bytes = 16;
    descriptor.validate()?;
    Ok(StandardOperationContract { descriptor })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComfyConvRotW8Scratch {
    pub rotated_activation: u64,
    pub quantized_activation: u64,
    pub row_scales: u64,
    pub accumulator: u64,
    pub total_bytes: u64,
}
impl ComfyConvRotW8Scratch {
    fn new(rows: u64, k: u64, n: u64) -> Result<Self, VNextError> {
        let bytes = |a: u64, b: u64, size: u64| {
            a.checked_mul(b)
                .and_then(|value| value.checked_mul(size))
                .ok_or_else(|| invalid("scratch extent overflows"))
        };
        let mut end = 0_u64;
        let mut reserve = |length: u64| -> Result<u64, VNextError> {
            let offset = end
                .checked_add(255)
                .map(|value| value & !255)
                .ok_or_else(|| invalid("alignment overflows"))?;
            end = offset
                .checked_add(length)
                .filter(|value| *value <= isize::MAX as u64)
                .ok_or_else(|| invalid("scratch exceeds address space"))?;
            Ok(offset)
        };
        let rotated_activation = reserve(bytes(rows, k, 4)?)?;
        let quantized_activation = reserve(bytes(rows, k, 1)?)?;
        let row_scales = reserve(bytes(rows, 1, 4)?)?;
        let accumulator = reserve(bytes(rows, n, 4)?)?;
        Ok(Self {
            rotated_activation,
            quantized_activation,
            row_scales,
            accumulator,
            total_bytes: end,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComfyConvRotW8A8Geometry {
    rows: u64,
    inputs: u64,
    outputs: u64,
    scratch: ComfyConvRotW8Scratch,
    arithmetic: u64,
}
impl ComfyConvRotW8A8Geometry {
    pub fn new(
        inputs: &[&ResolvedTensorSpec],
        output: &ResolvedTensorSpec,
        k: u64,
        n: u64,
    ) -> Result<Self, VNextError> {
        Self::new_for(
            inputs,
            output,
            k,
            n,
            false,
            ElementType::Bf16,
            ElementType::Bf16,
        )
    }

    /// Gate|up [M,2K] is consumed without a BF16 activation materialization;
    /// rotated/quantized scratch retains K columns, as in the raw contract.
    pub fn new_swiglu_f32(
        inputs: &[&ResolvedTensorSpec],
        output: &ResolvedTensorSpec,
        k: u64,
        n: u64,
    ) -> Result<Self, VNextError> {
        Self::new_for(
            inputs,
            output,
            k,
            n,
            true,
            ElementType::Bf16,
            ElementType::Bf16,
        )
    }

    /// F32 activation/output with the same direct-I8 canonical storage and
    /// scratch geometry. This does not select the BF16 quantization boundary.
    pub fn new_f32(
        inputs: &[&ResolvedTensorSpec],
        output: &ResolvedTensorSpec,
        k: u64,
        n: u64,
    ) -> Result<Self, VNextError> {
        Self::new_for(
            inputs,
            output,
            k,
            n,
            false,
            ElementType::F32,
            ElementType::F32,
        )
    }

    pub fn new_f32_input_with_bias(
        inputs: &[&ResolvedTensorSpec],
        output: &ResolvedTensorSpec,
        k: u64,
        n: u64,
    ) -> Result<Self, VNextError> {
        if inputs.len() != 4 {
            return Err(invalid("mixed-precision W8 requires a BF16 bias"));
        }
        Self::new_for(
            inputs,
            output,
            k,
            n,
            false,
            ElementType::F32,
            ElementType::Bf16,
        )
    }
    fn new_for(
        inputs: &[&ResolvedTensorSpec],
        output: &ResolvedTensorSpec,
        k: u64,
        n: u64,
        swiglu: bool,
        activation_type: ElementType,
        output_type: ElementType,
    ) -> Result<Self, VNextError> {
        let has_bias = inputs.len() == 4 && !swiglu && output_type == ElementType::Bf16;
        if inputs.len() != 3 && !has_bias {
            return Err(invalid(
                "requires canonical activation, weight, scales and an optional BF16 W8 bias",
            ));
        }
        if has_bias
            && (inputs[3].dimensions() != [n]
                || inputs[3].element_type() != ElementType::Bf16
                || inputs[3].layout() != &ResolvedTensorLayout::Contiguous)
        {
            return Err(invalid("bias must be contiguous BF16 [N]"));
        }
        let [m, width] = inputs[0].dimensions() else {
            return Err(invalid("activation must be rank two"));
        };
        let activation_width = k
            .checked_mul(if swiglu { 2 } else { 1 })
            .ok_or_else(|| invalid("activation width overflows"))?;
        if *m == 0
            || k == 0
            || n == 0
            || *width != activation_width
            || !k.is_multiple_of(256)
            || !n.is_multiple_of(4)
            || [*m, k, n].iter().any(|value| *value > i32::MAX as u64)
            || k.checked_mul(128 * 128)
                .is_none_or(|value| value > i32::MAX as u64)
        {
            return Err(invalid("positive i32 dimensions require K%256=0, N%4=0 and nonoverflowing signed INT8 dot products"));
        }
        for ((tensor, shape), dtype) in inputs
            .iter()
            .zip([vec![*m, activation_width], vec![n, k], vec![n, 1]])
            .zip([activation_type, ElementType::I8, ElementType::F32])
        {
            if tensor.dimensions() != shape
                || tensor.element_type() != dtype
                || tensor.layout() != &ResolvedTensorLayout::Contiguous
            {
                return Err(invalid(
                    "canonical INT8 weight/per-output scale dtype, shape or layout differs",
                ));
            }
        }
        if output.dimensions() != [*m, n]
            || output.element_type() != output_type
            || output.layout() != &ResolvedTensorLayout::Contiguous
        {
            return Err(invalid(
                "output must be contiguous [M,N] with the selected activation dtype",
            ));
        }
        for tensor in inputs.iter().copied().chain(std::iter::once(output)) {
            if tensor.minimum_storage_bytes()? > isize::MAX as u64 {
                return Err(invalid("tensor exceeds address space"));
            }
        }
        let scratch = ComfyConvRotW8Scratch::new(*m, k, n)?;
        let mut arithmetic = m
            .checked_mul(k)
            .and_then(|value| value.checked_mul(n))
            .and_then(|value| value.checked_mul(2))
            .ok_or_else(|| invalid("logical work overflows"))?;
        if has_bias {
            arithmetic = arithmetic
                .checked_add(*m * n)
                .ok_or_else(|| invalid("bias addition work overflows"))?;
        }
        if swiglu {
            arithmetic = m
                .checked_mul(k)
                .and_then(|value| value.checked_mul(5))
                .and_then(|value| arithmetic.checked_add(value))
                .ok_or_else(|| invalid("SwiGLU logical work overflows"))?;
        }
        Ok(Self {
            rows: *m,
            inputs: k,
            outputs: n,
            scratch,
            arithmetic,
        })
    }
    pub const fn rows(self) -> u64 {
        self.rows
    }
    pub const fn inputs(self) -> u64 {
        self.inputs
    }
    pub const fn outputs(self) -> u64 {
        self.outputs
    }
    pub const fn scratch(self) -> ComfyConvRotW8Scratch {
        self.scratch
    }
    /// Scratch for a single launch over at most this many complete activation rows.
    /// The operation's full tensor extents and logical arithmetic remain unchanged.
    pub fn scratch_for_row_limit(
        self,
        limit: std::num::NonZeroU64,
    ) -> Result<ComfyConvRotW8Scratch, VNextError> {
        if self.rows <= limit.get() {
            return Ok(self.scratch);
        }
        ComfyConvRotW8Scratch::new(limit.get(), self.inputs, self.outputs)
    }
    /// Prefix used when GEMM stores the final scaled output directly. Every
    /// rotation/quantization/decoded-weight span remains unchanged; the trailing
    /// I32 accumulator is omitted. This does not assert native availability.
    pub const fn scratch_without_accumulator_bytes(self) -> u64 {
        self.scratch.accumulator
    }
    pub const fn output_elements(self) -> u64 {
        self.rows * self.outputs
    }
    pub const fn logical_arithmetic_operations(self) -> u64 {
        self.arithmetic
    }
}
fn invalid(reason: impl Into<String>) -> VNextError {
    VNextError::InvalidExecutionPlan {
        reason: format!("Comfy ConvRot W8A8: {}", reason.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tensor(shape: &[u64], dtype: ElementType) -> ResolvedTensorSpec {
        ResolvedTensorSpec::new(shape.to_vec(), dtype, ResolvedTensorLayout::Contiguous).unwrap()
    }
    fn geometry(k: u64, scale_shape: &[u64]) -> Result<ComfyConvRotW8A8Geometry, VNextError> {
        ComfyConvRotW8A8Geometry::new(
            &[
                &tensor(&[3, k], ElementType::Bf16),
                &tensor(&[4, k], ElementType::I8),
                &tensor(scale_shape, ElementType::F32),
            ],
            &tensor(&[3, 4], ElementType::Bf16),
            k,
            4,
        )
    }
    #[test]
    fn f32_activation_with_bf16_quantizer_requires_f32_input_and_a_biased_bf16_output() {
        let f32_x = tensor(&[3, 256], ElementType::F32);
        let bf16_x = tensor(&[3, 256], ElementType::Bf16);
        let w = tensor(&[4, 256], ElementType::I8);
        let s = tensor(&[4, 1], ElementType::F32);
        let bias = tensor(&[4], ElementType::Bf16);
        let y = tensor(&[3, 4], ElementType::Bf16);
        let exact =
            ComfyConvRotW8A8Geometry::new_f32_input_with_bias(&[&f32_x, &w, &s, &bias], &y, 256, 4)
                .unwrap();
        let ordinary =
            ComfyConvRotW8A8Geometry::new(&[&bf16_x, &w, &s, &bias], &y, 256, 4).unwrap();
        assert_eq!(exact.scratch(), ordinary.scratch());
        assert!(ComfyConvRotW8A8Geometry::new_f32_input_with_bias(
            &[&bf16_x, &w, &s, &bias],
            &y,
            256,
            4
        )
        .is_err());
        assert!(
            ComfyConvRotW8A8Geometry::new_f32_input_with_bias(&[&f32_x, &w, &s], &y, 256, 4)
                .is_err()
        );
        assert!(ComfyConvRotW8A8Geometry::new_f32_input_with_bias(
            &[&f32_x, &w, &s, &bias],
            &tensor(&[3, 4], ElementType::F32),
            256,
            4
        )
        .is_err());
        assert!(comfy_convrot_w8a8_f32_input_bias_bf16_contract().is_ok());
    }
    #[test]
    fn bias_overload_preserves_the_original_signature_and_validates_its_channel_vector() {
        let plain = comfy_convrot_w8a8_bf16_contract().unwrap();
        let biased = comfy_convrot_w8a8_bias_bf16_contract().unwrap();
        assert_eq!(plain.descriptor().inputs, biased.descriptor().inputs[..3]);
        assert_eq!(
            biased.descriptor().inputs[3].dimensions(),
            &[DimensionConstraint::Symbol("out_features".into())]
        );
        assert!(biased
            .validate_signature(&plain.descriptor().inputs, &biased.descriptor().outputs)
            .is_err());
        let x = tensor(&[2, 256], ElementType::Bf16);
        let w = tensor(&[8, 256], ElementType::I8);
        let scale = tensor(&[8, 1], ElementType::F32);
        let y = tensor(&[2, 8], ElementType::Bf16);
        let geometry = |bias: &ResolvedTensorSpec| {
            ComfyConvRotW8A8Geometry::new(&[&x, &w, &scale, bias], &y, 256, 8)
        };
        assert!(geometry(&tensor(&[8], ElementType::Bf16)).is_ok());
        assert!(geometry(&tensor(&[8], ElementType::F32)).is_err());
        assert!(geometry(&tensor(&[1, 8], ElementType::Bf16)).is_err());
    }

    #[test]
    fn row_tile_workspace_matches_an_independent_short_projection() {
        let projection = |rows| {
            ComfyConvRotW8A8Geometry::new(
                &[
                    &tensor(&[rows, 256], ElementType::Bf16),
                    &tensor(&[4, 256], ElementType::I8),
                    &tensor(&[4, 1], ElementType::F32),
                ],
                &tensor(&[rows, 4], ElementType::Bf16),
                256,
                4,
            )
            .unwrap()
        };
        let limit = std::num::NonZeroU64::new(4096).unwrap();
        let full = projection(4097);
        assert_eq!(full.output_elements(), 4097 * 4);
        assert_eq!(
            full.scratch_for_row_limit(limit).unwrap(),
            projection(4096).scratch()
        );
        assert!(
            full.scratch_for_row_limit(limit).unwrap().total_bytes < full.scratch().total_bytes
        );
        assert_eq!(
            projection(1).scratch_for_row_limit(limit).unwrap(),
            projection(1).scratch()
        );
    }

    #[test]
    fn w8_scale_scope_and_integer_overflow_boundary_are_explicit() {
        let shape = geometry(256, &[4, 1]).unwrap();
        let scratch = shape.scratch();
        assert_eq!(scratch.total_bytes, scratch.accumulator + 3 * 4 * 4);
        assert_eq!(
            shape.scratch_without_accumulator_bytes() + 3 * 4 * 4,
            scratch.total_bytes
        );
        assert!(scratch.accumulator >= scratch.row_scales + 3 * 4);
        assert!(geometry(130816, &[4, 1]).is_ok());
        assert!(geometry(131072, &[4, 1]).is_err());
        for shape in [&[][..], &[1][..], &[4][..], &[1, 1][..]] {
            assert!(geometry(256, shape).is_err());
        }
        let w4 = ComfyConvRotW4A8Geometry::new(
            &[
                &tensor(&[3, 256], ElementType::Bf16),
                &tensor(&[4, 128], ElementType::I8),
                &tensor(&[4, 16], ElementType::U8),
                &tensor(&[4], ElementType::F32),
                &tensor(&[16], ElementType::F32),
            ],
            &tensor(&[3, 4], ElementType::Bf16),
            256,
            4,
        )
        .unwrap();
        assert!(scratch.total_bytes < w4.scratch().total_bytes);
    }
}
