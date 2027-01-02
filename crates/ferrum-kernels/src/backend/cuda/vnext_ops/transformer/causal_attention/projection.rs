//! Validate projection ABIs and resolve shared weights into the compute region table.

use super::*;

#[cfg(feature = "vllm-marlin")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CausalProjectionWeightAbi {
    F16,
    MarlinFp8,
    GptqMarlinInt4,
    CompressedTensorsMarlinInt4,
    CompressedTensorsMarlinSymmetricInt4,
}

#[cfg(feature = "vllm-marlin")]
pub(super) fn causal_projection_weight_abi(
    quantization_formats: &BTreeSet<QuantizationFormatId>,
) -> Result<CausalProjectionWeightAbi, String> {
    let mut formats = quantization_formats.iter();
    let Some(format) = formats.next() else {
        return Ok(CausalProjectionWeightAbi::F16);
    };
    if formats.next().is_some() {
        return Err("causal attention projection has more than one quantization format".to_owned());
    }
    match format.as_str() {
        MARLIN_FP8_QUANTIZATION_FORMAT_ID | MARLIN_FP8_GROUP128_QUANTIZATION_FORMAT_ID => {
            Ok(CausalProjectionWeightAbi::MarlinFp8)
        }
        GPTQ_MARLIN_QUANTIZATION_FORMAT_ID => Ok(CausalProjectionWeightAbi::GptqMarlinInt4),
        COMPRESSED_TENSORS_MARLIN_QUANTIZATION_FORMAT_ID => {
            Ok(CausalProjectionWeightAbi::CompressedTensorsMarlinInt4)
        }
        COMPRESSED_TENSORS_MARLIN_SYMMETRIC_QUANTIZATION_FORMAT_ID => {
            Ok(CausalProjectionWeightAbi::CompressedTensorsMarlinSymmetricInt4)
        }
        unknown => Err(format!(
            "causal attention projection quantization format `{unknown}` is not admitted"
        )),
    }
}

#[cfg(feature = "vllm-marlin")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CausalProjectionAbi {
    F16,
    MarlinFp8,
    MarlinInt4,
}

#[cfg(feature = "vllm-marlin")]
pub(super) fn causal_projection_abi(
    weights: impl IntoIterator<Item = CausalProjectionWeightAbi>,
) -> Result<CausalProjectionAbi, String> {
    let mut uses_fp8 = false;
    let mut uses_int4 = false;
    for weight in weights {
        match weight {
            CausalProjectionWeightAbi::F16 => {}
            CausalProjectionWeightAbi::MarlinFp8 => uses_fp8 = true,
            CausalProjectionWeightAbi::GptqMarlinInt4
            | CausalProjectionWeightAbi::CompressedTensorsMarlinInt4
            | CausalProjectionWeightAbi::CompressedTensorsMarlinSymmetricInt4 => uses_int4 = true,
        }
    }
    if uses_fp8 && uses_int4 {
        return Err(
            "causal attention cannot mix FP8 and INT4 projection ABIs in one operation".to_owned(),
        );
    }
    Ok(if uses_fp8 {
        CausalProjectionAbi::MarlinFp8
    } else if uses_int4 {
        CausalProjectionAbi::MarlinInt4
    } else {
        CausalProjectionAbi::F16
    })
}

#[derive(Debug, Clone, Copy)]
pub(super) enum CausalProjection {
    Mxfp8 {
        compact: [bool; 4],
        max_width: u64,
    },
    F16,
    Bf16,
    Native {
        transform_bytes_per_token: u64,
    },
    #[cfg(feature = "vllm-marlin")]
    MarlinFp8 {
        runtime: MarlinProjectionRuntime,
    },
    #[cfg(feature = "vllm-marlin")]
    MarlinInt4 {
        runtime: MarlinProjectionRuntime,
    },
}

impl CausalProjection {
    pub(super) fn for_operation(
        values: &[ResolvedValueBinding],
        ports: [u32; 4],
        support: ProjectionWeightSupport,
        allow_mxfp8: bool,
        #[cfg(feature = "vllm-marlin")] runtime: Option<MarlinProjectionRuntime>,
    ) -> Result<Self, String> {
        if allow_mxfp8 && support == ProjectionWeightSupport::DenseBf16 {
            let mut compact = [false; 4];
            let mut max_width = 0;
            for (slot, port) in ports.into_iter().enumerate() {
                let value = binding(values, ResolvedValueRole::Input, port)?;
                if super::super::mxfp8_weights::components(value)?.is_some() {
                    compact[slot] = true;
                    max_width = max_width.max(value.tensor().dimensions()[1]);
                } else {
                    support.validate_values(values, &[port])?;
                }
            }
            return Ok(if max_width > 0 {
                Self::Mxfp8 { compact, max_width }
            } else {
                Self::Bf16
            });
        }
        Self::from_values(
            values,
            ports,
            support,
            #[cfg(feature = "vllm-marlin")]
            runtime,
        )
    }

    pub(super) fn compact(self) -> [bool; 4] {
        match self {
            Self::Mxfp8 { compact, .. } => compact,
            _ => [false; 4],
        }
    }

    // The value matrix has exactly M rows. UE8M0 scales use blocks of 128 rows.
    // Round the per-row reservation to match the arena's 16-byte alignment.
    pub(super) fn mxfp8_scratch(self) -> Result<(u64, u64), String> {
        let Self::Mxfp8 { max_width, .. } = self else {
            return Ok((0, 0));
        };
        let fixed = (max_width / 32)
            .checked_mul(128)
            .ok_or("MXFP8 scale padding overflows")?;
        let per_row = aligned_bytes(
            max_width
                .checked_add(max_width / 32)
                .ok_or("MXFP8 row size overflows")?,
            1,
        )?;
        Ok((fixed, per_row))
    }

    pub(super) fn from_values(
        values: &[ResolvedValueBinding],
        ports: [u32; 4],
        support: ProjectionWeightSupport,
        #[cfg(feature = "vllm-marlin")] runtime: Option<MarlinProjectionRuntime>,
    ) -> Result<Self, String> {
        if support != ProjectionWeightSupport::LegacyFormats {
            support.validate_values(values, &ports)?;
            return Ok(if support == ProjectionWeightSupport::DenseBf16 {
                Self::Bf16
            } else {
                Self::F16
            });
        }
        if native_matrix::uses_native(values, &ports)? {
            return Ok(Self::Native {
                transform_bytes_per_token:
                    super::super::super::native_blocks::hadamard::workspace_bytes_per_token(values)?,
            });
        }
        #[cfg(not(feature = "vllm-marlin"))]
        {
            Ok(Self::F16)
        }
        #[cfg(feature = "vllm-marlin")]
        {
            let mut weights = Vec::with_capacity(4);
            for ordinal in ports {
                let value = binding(values, ResolvedValueRole::Input, ordinal)?;
                let weight = value.weight().ok_or_else(|| {
                    format!(
                    "causal attention projection input {ordinal} lacks its physical weight layout"
                )
                })?;
                weights.push(causal_projection_weight_abi(
                    &weight.quantization_formats(),
                )?);
            }
            Ok(match causal_projection_abi(weights)? {
                CausalProjectionAbi::F16 => Self::F16,
                CausalProjectionAbi::MarlinFp8 => Self::MarlinFp8 {
                    runtime: runtime
                        .ok_or("causal FP8 projection lacks its admitted Marlin runtime")?,
                },
                CausalProjectionAbi::MarlinInt4 => Self::MarlinInt4 {
                    runtime: runtime
                        .ok_or("causal INT4 projection lacks its admitted Marlin runtime")?,
                },
            })
        }
    }

    pub(super) fn workspace_bytes(self) -> Result<u64, String> {
        match self {
            Self::F16 | Self::Bf16 | Self::Mxfp8 { .. } | Self::Native { .. } => Ok(0),
            #[cfg(feature = "vllm-marlin")]
            Self::MarlinFp8 { runtime } | Self::MarlinInt4 { runtime } => runtime.workspace_bytes(),
        }
    }

    pub(super) fn transform_bytes_per_token(self) -> u64 {
        match self {
            Self::Native {
                transform_bytes_per_token,
            } => transform_bytes_per_token,
            _ => 0,
        }
    }

    pub(super) fn workspace_reservation_bytes(self) -> Result<u64, String> {
        super::super::aligned_projection_workspace_bytes(
            self.workspace_bytes()?,
            SCRATCH_ALIGNMENT,
            "causal attention projection workspace",
        )
    }

    pub(super) fn replay_tag(self) -> &'static str {
        match self {
            Self::F16 => "f16-cublas",
            Self::Bf16 => "bf16-cublas",
            Self::Mxfp8 { .. } => "mxfp8-group32",
            Self::Native { .. } => "native-compressed",
            #[cfg(feature = "vllm-marlin")]
            Self::MarlinFp8 { .. } => "mixed-fp8-marlin-f16-reduce",
            #[cfg(feature = "vllm-marlin")]
            Self::MarlinInt4 { .. } => "mixed-int4-marlin-f16-reduce",
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct SharedRegions {
    pub(super) input_norm: Option<usize>,
    pub(super) query_weight: SharedProjectionWeight,
    pub(super) key_weight: SharedProjectionWeight,
    pub(super) value_weight: SharedProjectionWeight,
    pub(super) output_weight: SharedProjectionWeight,
    pub(super) query_norm: usize,
    pub(super) key_norm: usize,
    pub(super) post_attention_norm: Option<usize>,
    pub(super) scratch: usize,
    pub(super) binding: usize,
}

#[derive(Debug, Clone)]
pub(super) enum SharedProjectionWeight {
    Mxfp8 {
        values: usize,
        scales: usize,
    },
    Native(native_matrix::SharedNativeMatrix),
    F16 {
        region: usize,
    },
    Bf16 {
        region: usize,
    },
    #[cfg(feature = "vllm-marlin")]
    Marlin {
        packed_region: usize,
        scales_region: usize,
        zero_points_region: Option<usize>,
        group_size: i32,
        weight_type: MarlinF16WeightType,
    },
}

impl SharedProjectionWeight {
    fn replay_tag(&self) -> &'static str {
        match *self {
            Self::F16 { .. } => "f16",
            Self::Bf16 { .. } => "bf16",
            Self::Mxfp8 { .. } => "mxfp8-group32",
            Self::Native(_) => "native-compressed",
            #[cfg(feature = "vllm-marlin")]
            Self::Marlin { weight_type, .. } => marlin_projection_replay_tag(weight_type),
        }
    }

    pub(super) fn bind_replay_abi(
        &self,
        replay_key: CudaCommandReplayKeyBuilder,
    ) -> CudaCommandReplayKeyBuilder {
        let replay_key = replay_key.bytes(self.replay_tag().as_bytes());
        match *self {
            Self::F16 { .. } | Self::Bf16 { .. } => replay_key.i32(0),
            Self::Mxfp8 { values, scales } => replay_key.u64(values as u64).u64(scales as u64),
            Self::Native(ref matrix) => {
                weights::key(replay_key.u64(matrix.first_region as u64), &matrix.parts)
            }
            #[cfg(feature = "vllm-marlin")]
            Self::Marlin { group_size, .. } => replay_key.i32(group_size),
        }
    }
}

#[cfg(feature = "vllm-marlin")]
pub(super) const fn marlin_projection_replay_tag(weight_type: MarlinF16WeightType) -> &'static str {
    match weight_type {
        MarlinF16WeightType::E4M3Fn => "marlin-fp8-e4m3fn",
        MarlinF16WeightType::U4 => "compressed-tensors-marlin-u4-zp",
        MarlinF16WeightType::U4B8 => "gptq-marlin-u4b8",
    }
}

pub(super) fn validate_signature(
    participant: &OperationInvocation<'_, CudaDeviceBuffer>,
    shape: CausalAttentionShape,
    semantics: CausalAttentionSemantics,
    precision: CausalPrecision,
) -> Result<(), String> {
    let value = |ordinal| binding(participant.bindings(), ResolvedValueRole::Input, ordinal);
    let hidden = value(0)?;
    let output = binding(participant.bindings(), ResolvedValueRole::Output, 0)?;
    let [tokens, hidden_width] = hidden.tensor().dimensions() else {
        return Err("causal attention hidden input is not two-dimensional".to_owned());
    };
    let [q, k, v, o] = semantics.projection_ports();
    let mut expected = vec![
        (
            value(q)?,
            vec![shape.query_projection_features, shape.hidden_size],
        ),
        (value(k)?, vec![shape.kv_features, shape.hidden_size]),
        (value(v)?, vec![shape.kv_features, shape.hidden_size]),
        (value(o)?, vec![shape.hidden_size, shape.query_features]),
        (value(o + 1)?, vec![shape.head_dim]),
        (value(o + 2)?, vec![shape.head_dim]),
    ];
    if !shape.qsa {
        expected.push((value(1)?, vec![shape.hidden_size]));
    }
    if semantics.has_post_attention_norm() {
        expected.push((value(9)?, vec![shape.hidden_size]));
    }
    if semantics == CausalAttentionSemantics::ExplicitRope {
        expected.extend([
            (value(9)?, vec![*tokens, shape.rope_dim / 2]),
            (value(10)?, vec![*tokens, shape.rope_dim / 2]),
        ]);
    }
    if semantics.is_mrope() {
        let offsets = value(semantics.input_count() - 1)?;
        if !super::super::typed_contiguous(offsets, ElementType::I32)
            || offsets.tensor().dimensions() != [*tokens, 3]
        {
            return Err("QSA M-RoPE requires three signed position offsets per token".into());
        }
    }
    if let Some(mask) = shape.group_mask {
        let bits = value(8)?;
        if !super::super::typed_contiguous(bits, ElementType::U32)
            || bits.tensor().dimensions() != [*tokens, mask.words as u64]
        {
            return Err("QSA group mask must have one contiguous U32 row per query".into());
        }
    }
    if shape.attention_k_eq_v && value(k)?.value_id() != value(v)?.value_id() {
        return Err(
            "causal attention attention_k_eq_v=true requires K and V to bind one typed value"
                .to_owned(),
        );
    }
    if *tokens == 0
        || *hidden_width != shape.hidden_size
        || output.tensor().dimensions() != [*tokens, shape.hidden_size]
        || hidden.tensor().element_type() != precision.hidden()
        || output.tensor().element_type() != precision.hidden()
        || !matches!(hidden.tensor().layout(), ResolvedTensorLayout::Contiguous)
        || !matches!(output.tensor().layout(), ResolvedTensorLayout::Contiguous)
        || expected.iter().any(|(binding, dimensions)| {
            binding.tensor().dimensions() != dimensions.as_slice()
                || !super::super::typed_contiguous(binding, precision.storage())
        })
        || value(semantics.kv_port())?.tensor().dimensions()
            != [2, shape.key_value_heads, shape.head_dim]
        || value(semantics.kv_port())?.tensor().element_type()
            != shape.kv_element_type_for(precision)
        || !matches!(
            value(semantics.kv_port())?.tensor().layout(),
            ResolvedTensorLayout::Contiguous
        )
        || (shape.int8_kv
            && (value(9)?.tensor().dimensions() != [2, shape.key_value_heads]
                || value(9)?.tensor().element_type() != ElementType::F32
                || !matches!(
                    value(9)?.tensor().layout(),
                    ResolvedTensorLayout::Contiguous
                )))
    {
        return Err("causal attention signature differs from its resolved shape".to_owned());
    }
    Ok(())
}

pub(super) fn push_shared_projection_weight(
    regions: &mut Vec<CudaBufferRegion>,
    invocation: &BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    ordinal: u32,
    logical_dimensions: &[u64],
) -> Result<SharedProjectionWeight, String> {
    if binding(
        invocation.participants()[0].bindings(),
        ResolvedValueRole::Input,
        ordinal,
    )?
    .tensor()
    .element_type()
        == ElementType::Bf16
    {
        if let Some([w, scale]) =
            super::super::mxfp8_weights::shared_regions(invocation, ordinal, logical_dimensions)?
        {
            let values = regions.len();
            regions.extend([w, scale]);
            return Ok(SharedProjectionWeight::Mxfp8 {
                values,
                scales: values + 1,
            });
        }
        for participant in invocation.participants() {
            ProjectionWeightSupport::DenseBf16
                .validate_values(participant.bindings(), &[ordinal])?;
        }
        return Ok(SharedProjectionWeight::Bf16 {
            region: push_shared_weight(regions, invocation, ordinal)?,
        });
    }
    let [expected_output_features, expected_input_features] = logical_dimensions else {
        return Err(format!(
            "causal attention projection input {ordinal} must have two logical dimensions"
        ));
    };
    if native_matrix::uses_native(invocation.participants()[0].bindings(), &[2, 3, 4, 5])? {
        return native_matrix::resolve_shared(regions, invocation, ordinal, logical_dimensions)
            .map(SharedProjectionWeight::Native);
    }
    #[cfg(feature = "vllm-marlin")]
    {
        let first_participant = &invocation.participants()[0];
        let first_binding = binding(
            first_participant.bindings(),
            ResolvedValueRole::Input,
            ordinal,
        )?;
        let first_layout = first_binding.weight().ok_or_else(|| {
            format!("causal attention projection input {ordinal} lacks its physical weight layout")
        })?;
        let quantization_formats = first_layout.quantization_formats();
        let weight_abi = causal_projection_weight_abi(&quantization_formats)?;
        if weight_abi == CausalProjectionWeightAbi::MarlinFp8 {
            let first =
                resolve_marlin_fp8_weight(first_participant, first_binding, logical_dimensions)?;
            if first.output_features() != *expected_output_features
                || first.input_features() != *expected_input_features
            {
                return Err(format!(
                    "causal attention projection input {ordinal} resolved inconsistent Marlin FP8 dimensions"
                ));
            }
            for participant in &invocation.participants()[1..] {
                let candidate = resolve_marlin_fp8_weight(
                    participant,
                    binding(participant.bindings(), ResolvedValueRole::Input, ordinal)?,
                    logical_dimensions,
                )?;
                if candidate.output_features() != first.output_features()
                    || candidate.input_features() != first.input_features()
                    || candidate.group_size() != first.group_size()
                    || !super::super::same_physical_region(
                        first.packed_region(),
                        candidate.packed_region(),
                    )
                    || !super::super::same_physical_region(
                        first.scales_region(),
                        candidate.scales_region(),
                    )
                {
                    return Err(format!(
                        "causal attention projection input {ordinal} is not one shared physical Marlin FP8 matrix"
                    ));
                }
            }
            let group_size = first.group_size();
            let [packed, scales] = first.into_regions();
            let packed_region = regions.len();
            regions.push(packed);
            let scales_region = regions.len();
            regions.push(scales);
            return Ok(SharedProjectionWeight::Marlin {
                packed_region,
                scales_region,
                zero_points_region: None,
                group_size,
                weight_type: MarlinF16WeightType::E4M3Fn,
            });
        }
        if weight_abi == CausalProjectionWeightAbi::CompressedTensorsMarlinInt4 {
            let first = resolve_compressed_tensors_marlin_matrix_weight(
                first_participant,
                first_binding,
                logical_dimensions,
            )?;
            for participant in &invocation.participants()[1..] {
                let candidate = resolve_compressed_tensors_marlin_matrix_weight(
                    participant,
                    binding(participant.bindings(), ResolvedValueRole::Input, ordinal)?,
                    logical_dimensions,
                )?;
                if candidate.logical_dimensions() != first.logical_dimensions()
                    || candidate.packed_physical_dimensions() != first.packed_physical_dimensions()
                    || candidate.scales_physical_dimensions() != first.scales_physical_dimensions()
                    || candidate.zero_points_physical_dimensions()
                        != first.zero_points_physical_dimensions()
                    || candidate.group_size() != first.group_size()
                    || !super::super::same_physical_region(
                        first.packed_region(),
                        candidate.packed_region(),
                    )
                    || !super::super::same_physical_region(
                        first.scales_region(),
                        candidate.scales_region(),
                    )
                    || !super::super::same_physical_region(
                        first.zero_points_region(),
                        candidate.zero_points_region(),
                    )
                {
                    return Err(format!(
                        "causal attention projection input {ordinal} is not one shared compressed-tensors Marlin matrix"
                    ));
                }
            }
            let group_size = i32::try_from(first.group_size()).map_err(|_| {
                format!("causal attention projection input {ordinal} group size exceeds i32")
            })?;
            let [packed, scales, zero_points] = first.into_regions();
            let packed_region = regions.len();
            regions.push(packed);
            let scales_region = regions.len();
            regions.push(scales);
            let zero_points_region = regions.len();
            regions.push(zero_points);
            return Ok(SharedProjectionWeight::Marlin {
                packed_region,
                scales_region,
                zero_points_region: Some(zero_points_region),
                group_size,
                weight_type: MarlinF16WeightType::U4,
            });
        }
        if weight_abi == CausalProjectionWeightAbi::CompressedTensorsMarlinSymmetricInt4 {
            let first = resolve_compressed_tensors_symmetric_marlin_matrix_weight(
                first_participant,
                first_binding,
                logical_dimensions,
            )?;
            if first.logical_dimensions() != logical_dimensions
                || first.logical_dimensions()
                    != [*expected_output_features, *expected_input_features]
            {
                return Err(format!(
                    "causal attention projection input {ordinal} resolved inconsistent symmetric compressed-tensors dimensions"
                ));
            }
            for participant in &invocation.participants()[1..] {
                let candidate = resolve_compressed_tensors_symmetric_marlin_matrix_weight(
                    participant,
                    binding(participant.bindings(), ResolvedValueRole::Input, ordinal)?,
                    logical_dimensions,
                )?;
                if candidate.logical_dimensions() != first.logical_dimensions()
                    || candidate.packed_physical_dimensions() != first.packed_physical_dimensions()
                    || candidate.scales_physical_dimensions() != first.scales_physical_dimensions()
                    || candidate.group_size() != first.group_size()
                    || !super::super::same_physical_region(
                        first.packed_region(),
                        candidate.packed_region(),
                    )
                    || !super::super::same_physical_region(
                        first.scales_region(),
                        candidate.scales_region(),
                    )
                {
                    return Err(format!(
                        "causal attention projection input {ordinal} is not one shared symmetric compressed-tensors Marlin matrix"
                    ));
                }
            }
            let group_size = i32::try_from(first.group_size()).map_err(|_| {
                format!("causal attention projection input {ordinal} group size exceeds i32")
            })?;
            let [packed, scales] = first.into_regions();
            let packed_region = regions.len();
            regions.push(packed);
            let scales_region = regions.len();
            regions.push(scales);
            return Ok(SharedProjectionWeight::Marlin {
                packed_region,
                scales_region,
                zero_points_region: None,
                group_size,
                weight_type: MarlinF16WeightType::U4B8,
            });
        }
        if weight_abi == CausalProjectionWeightAbi::GptqMarlinInt4 {
            let first = resolve_gptq_marlin_matrix_weight(
                first_participant,
                first_binding,
                logical_dimensions,
            )?;
            if first.logical_dimensions() != logical_dimensions
                || first.logical_dimensions()
                    != [*expected_output_features, *expected_input_features]
            {
                return Err(format!(
                    "causal attention projection input {ordinal} resolved inconsistent GPTQ-Marlin dimensions"
                ));
            }
            for participant in &invocation.participants()[1..] {
                let candidate = resolve_gptq_marlin_matrix_weight(
                    participant,
                    binding(participant.bindings(), ResolvedValueRole::Input, ordinal)?,
                    logical_dimensions,
                )?;
                if candidate.logical_dimensions() != first.logical_dimensions()
                    || candidate.packed_physical_dimensions() != first.packed_physical_dimensions()
                    || candidate.scales_physical_dimensions() != first.scales_physical_dimensions()
                    || candidate.group_size() != first.group_size()
                    || !super::super::same_physical_region(
                        first.packed_region(),
                        candidate.packed_region(),
                    )
                    || !super::super::same_physical_region(
                        first.scales_region(),
                        candidate.scales_region(),
                    )
                {
                    return Err(format!(
                        "causal attention projection input {ordinal} is not one shared physical GPTQ-Marlin matrix"
                    ));
                }
            }
            let group_size = i32::try_from(first.group_size()).map_err(|_| {
                format!("causal attention projection input {ordinal} group size exceeds i32")
            })?;
            let [packed, scales] = first.into_regions();
            let packed_region = regions.len();
            regions.push(packed);
            let scales_region = regions.len();
            regions.push(scales);
            return Ok(SharedProjectionWeight::Marlin {
                packed_region,
                scales_region,
                zero_points_region: None,
                group_size,
                weight_type: MarlinF16WeightType::U4B8,
            });
        }
        if weight_abi != CausalProjectionWeightAbi::F16 {
            return Err(format!(
                "causal attention projection input {ordinal} has an unhandled resolved weight ABI"
            ));
        }
    }

    Ok(SharedProjectionWeight::F16 {
        region: push_shared_weight(regions, invocation, ordinal)?,
    })
}

pub(super) fn push_shared_weight(
    regions: &mut Vec<CudaBufferRegion>,
    invocation: &BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    ordinal: u32,
) -> Result<usize, String> {
    let index = regions.len();
    let element_type = binding(
        invocation.participants()[0].bindings(),
        ResolvedValueRole::Input,
        ordinal,
    )?
    .tensor()
    .element_type();
    regions.push(super::super::shared_full_region(
        invocation,
        ResolvedValueRole::Input,
        ordinal,
        element_type,
    )?);
    Ok(index)
}

fn f16_contiguous(binding: &ResolvedValueBinding) -> bool {
    binding.tensor().element_type() == ElementType::F16
        && matches!(binding.tensor().layout(), ResolvedTensorLayout::Contiguous)
}
