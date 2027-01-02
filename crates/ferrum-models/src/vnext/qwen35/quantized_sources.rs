//! Validation of quantization recipes and their physical safetensors sources.

use super::*;

pub(super) fn validate_gptq_marlin_config(
    quantization: &Qwen35QuantizationConfig,
) -> Result<&Qwen35GptqQuantizationRecipe, VNextError> {
    let Qwen35QuantizationConfig::Gptq(recipe) = quantization else {
        return Err(invalid_config(
            "hf_config.quantization_config",
            "typed Marlin requires GPTQ INT4, power-of-two group_size, sym=true, and desc_act=false",
        ));
    };
    if recipe.bits != 4
        || recipe.group_size == 0
        || !recipe.group_size.is_power_of_two()
        || recipe.desc_act
        || !recipe.sym
    {
        return Err(invalid_config(
            "hf_config.quantization_config",
            "typed Marlin requires GPTQ INT4, power-of-two group_size, sym=true, and desc_act=false",
        ));
    }
    Ok(recipe)
}

pub(super) fn validate_safetensors_quantization_config(
    quantization: &Qwen35QuantizationConfig,
) -> Result<(), VNextError> {
    match quantization {
        Qwen35QuantizationConfig::Gptq(_) => validate_gptq_marlin_config(quantization).map(|_| ()),
        Qwen35QuantizationConfig::CompressedTensors(_) => {
            validate_compressed_tensors_marlin_config(quantization).map(|_| ())
        }
        Qwen35QuantizationConfig::Fp8(_) => Ok(()),
    }
}

pub(super) fn validate_block_fp8_config(
    quantization: &Qwen35QuantizationConfig,
) -> Result<&Qwen35Fp8QuantizationRecipe, VNextError> {
    let Qwen35QuantizationConfig::Fp8(recipe) = quantization else {
        return Err(invalid_config(
            "hf_config.quantization_config",
            "typed block-FP8 requires official E4M3 dynamic-activation metadata with a 128x128 weight grid",
        ));
    };
    if recipe.weight_block_size.as_array() != [128, 128] || recipe.modules_to_not_convert.is_empty()
    {
        return Err(invalid_config(
            "hf_config.quantization_config",
            "typed block-FP8 requires official E4M3 dynamic-activation metadata with a 128x128 weight grid and explicit dense exclusions",
        ));
    }
    Ok(recipe)
}

pub(super) fn validate_block_fp8_source_completeness(
    config: &Qwen35FamilyConfig,
    recipe: &Qwen35Fp8QuantizationRecipe,
) -> Result<(), VNextError> {
    let exclusions = recipe
        .modules_to_not_convert
        .iter()
        .map(String::as_str)
        .collect::<BTreeSet<_>>();
    let mut execution_pair_count = 0_usize;

    for weight in &config.weights {
        let is_eligible_projection =
            BLOCK_FP8_ELIGIBLE_PROJECTION_ROLES.contains(&weight.role.as_str());
        let source_name = match &weight.source_encoding {
            FamilyWeightSourceEncoding::Dense { .. } => weight.external_name.as_str(),
            FamilyWeightSourceEncoding::BlockFp8 { values, .. } => values.external_name.as_str(),
            FamilyWeightSourceEncoding::Gptq { .. }
            | FamilyWeightSourceEncoding::CompressedTensors { .. }
            | FamilyWeightSourceEncoding::BlockQuantized(_) => continue,
        };

        if !is_eligible_projection {
            if matches!(
                weight.source_encoding,
                FamilyWeightSourceEncoding::BlockFp8 { .. }
            ) {
                return Err(invalid_config(
                    "weights.source_encoding",
                    format!(
                        "non-projection role {:?} must not carry a block-FP8 value/inverse-scale pair",
                        weight.role
                    ),
                ));
            }
            continue;
        }

        let module = source_name.strip_suffix(".weight").ok_or_else(|| {
            invalid_config(
                "weights.source_encoding",
                format!(
                    "execution-eligible projection role {:?} source {source_name:?} does not identify a .weight tensor",
                    weight.role
                ),
            )
        })?;
        let is_typed_dense_exclusion = exclusions.contains(module);
        match (&weight.source_encoding, is_typed_dense_exclusion) {
            (FamilyWeightSourceEncoding::BlockFp8 { .. }, false) => {
                execution_pair_count = execution_pair_count.checked_add(1).ok_or_else(|| {
                    invalid_config(
                        "weights.source_encoding",
                        "block-FP8 execution pair count overflows usize",
                    )
                })?;
            }
            (FamilyWeightSourceEncoding::Dense { .. }, true) => {}
            (FamilyWeightSourceEncoding::Dense { .. }, false) => {
                return Err(invalid_config(
                    "weights.source_encoding",
                    format!(
                        "execution-eligible projection {module:?} is not listed in modules_to_not_convert and must provide a complete E4M3 .weight plus BF16 .weight_scale_inv pair"
                    ),
                ));
            }
            (FamilyWeightSourceEncoding::BlockFp8 { .. }, true) => {
                return Err(invalid_config(
                    "weights.source_encoding",
                    format!(
                        "typed dense exclusion {module:?} must not provide a block-FP8 value/inverse-scale pair"
                    ),
                ));
            }
            _ => {
                return Err(invalid_config(
                    "weights.source_encoding",
                    format!(
                        "execution-eligible projection {module:?} has an unsupported source bundle"
                    ),
                ));
            }
        }
    }

    if execution_pair_count == 0 {
        return Err(invalid_config(
            "weights.source_encoding",
            "block-FP8 package contains no execution-eligible E4M3 value/BF16 inverse-scale pair",
        ));
    }
    Ok(())
}

pub(super) fn validate_block_fp8_weight_source(
    weight: &FamilyWeight,
    values: &FamilyBlockFp8Tensor,
    scale_inv: &FamilyBlockFp8Tensor,
    quantization: &Qwen35QuantizationConfig,
) -> Result<(), VNextError> {
    let recipe = validate_block_fp8_config(quantization)?;
    let stem = values
        .external_name
        .strip_suffix(".weight")
        .unwrap_or_default();
    if weight.external_name != values.external_name
        || stem.is_empty()
        || scale_inv.external_name != format!("{stem}.weight_scale_inv")
        || values.dtype != FamilyBlockFp8Dtype::F8E4m3
        || scale_inv.dtype != FamilyBlockFp8Dtype::Bf16
        || weight.dimensions != values.dimensions
    {
        return Err(invalid_config(
            "weights.source_encoding",
            format!(
                "role {:?} has an invalid block-FP8 value/inverse-scale identity or dtype",
                weight.role
            ),
        ));
    }
    let [n, k] = weight.dimensions.as_slice() else {
        return Err(invalid_config(
            "weights.dimensions",
            "block-FP8 logical weight must have shape [N, K]",
        ));
    };
    let [output_block, input_block] = recipe.weight_block_size.as_array();
    let output_block = output_block as u64;
    let input_block = input_block as u64;
    let expected_scale_dimensions = [n.div_ceil(output_block), k.div_ceil(input_block)];
    if scale_inv.dimensions != expected_scale_dimensions {
        return Err(invalid_config(
            "weights.source_encoding.scale_inv.dimensions",
            format!(
                "role {:?} inverse-scale shape {:?} differs from the block grid {expected_scale_dimensions:?}",
                weight.role, scale_inv.dimensions
            ),
        ));
    }
    Ok(())
}

pub(super) fn validate_compressed_tensors_marlin_config(
    quantization: &Qwen35QuantizationConfig,
) -> Result<&Qwen35CompressedTensorsQuantizationRecipe, VNextError> {
    let Qwen35QuantizationConfig::CompressedTensors(recipe) = quantization else {
        return Err(invalid_config(
            "hf_config.quantization_config",
            "typed compressed-tensors Marlin requires pack-quantized INT4, group_size=32, asymmetric static Linear weights, and no activation quantization",
        ));
    };
    if recipe.format != "pack-quantized"
        || recipe.bits != 4
        || recipe.group_size != 32
        || recipe.desc_act
        || recipe.sym
        || recipe.weight_type != "int"
        || recipe.strategy != "group"
        || recipe.dynamic != Some(false)
        || recipe.targets != ["Linear"]
        || recipe.input_activations
        || recipe.output_activations
    {
        return Err(invalid_config(
            "hf_config.quantization_config",
            "typed compressed-tensors Marlin requires pack-quantized INT4, group_size=32, asymmetric static Linear weights, and no activation quantization",
        ));
    }
    Ok(recipe)
}

pub(super) fn validate_compressed_tensors_weight_source(
    weight: &FamilyWeight,
    weight_packed: &FamilyCompressedTensorsTensor,
    weight_scale: &FamilyCompressedTensorsTensor,
    weight_zero_point: &FamilyCompressedTensorsTensor,
    weight_shape: &FamilyCompressedTensorsTensor,
    quantization: &Qwen35QuantizationConfig,
) -> Result<(), VNextError> {
    let recipe = validate_compressed_tensors_marlin_config(quantization)?;
    let stem = weight_packed
        .external_name
        .strip_suffix(".weight_packed")
        .unwrap_or_default();
    if weight.external_name != weight_packed.external_name
        || stem.is_empty()
        || weight_scale.external_name != format!("{stem}.weight_scale")
        || weight_zero_point.external_name != format!("{stem}.weight_zero_point")
        || weight_shape.external_name != format!("{stem}.weight_shape")
        || weight_packed.dtype != FamilyCompressedTensorsDtype::I32
        || !matches!(
            weight_scale.dtype,
            FamilyCompressedTensorsDtype::F16 | FamilyCompressedTensorsDtype::Bf16
        )
        || weight_zero_point.dtype != FamilyCompressedTensorsDtype::I32
        || weight_shape.dtype != FamilyCompressedTensorsDtype::I64
        || weight_shape.dimensions != [2]
    {
        return Err(invalid_config(
            "weights.source_encoding",
            format!(
                "role {:?} has an invalid compressed-tensors sidecar identity or dtype",
                weight.role
            ),
        ));
    }
    let [n, k] = weight.dimensions.as_slice() else {
        return Err(invalid_config(
            "weights.dimensions",
            "compressed-tensors logical weight must have shape [N, K]",
        ));
    };
    let group_size = recipe.group_size as u64;
    if *n % 64 != 0
        || *k % 16 != 0
        || !k.is_multiple_of(group_size)
        || weight_packed.dimensions != [*n, *k / 8]
        || weight_scale.dimensions != [*n, *k / group_size]
        || weight_zero_point.dimensions != [*n / 8, *k / group_size]
    {
        return Err(invalid_config(
            "weights.source_encoding",
            format!(
                "role {:?} compressed-tensors headers do not form a group32 Marlin-aligned [N, K] matrix",
                weight.role
            ),
        ));
    }
    Ok(())
}

pub(super) fn validate_gptq_weight_source(
    weight: &FamilyWeight,
    qweight: &FamilyGptqTensor,
    scales: &FamilyGptqTensor,
    qzeros: &FamilyGptqTensor,
    g_idx: Option<&FamilyGptqTensor>,
    quantization: &Qwen35QuantizationConfig,
) -> Result<(), VNextError> {
    let recipe = validate_gptq_marlin_config(quantization)?;
    let qweight_stem = qweight
        .external_name
        .strip_suffix(".qweight")
        .unwrap_or_default();
    if weight.external_name != qweight.external_name
        || qweight_stem.is_empty()
        || scales.external_name != format!("{qweight_stem}.scales")
        || qzeros.external_name != format!("{qweight_stem}.qzeros")
        || g_idx.is_some_and(|source| source.external_name != format!("{qweight_stem}.g_idx"))
        || qweight.element_type != ElementType::I32
        || qzeros.element_type != ElementType::I32
        || !matches!(
            scales.element_type,
            ElementType::F16 | ElementType::Bf16 | ElementType::F32
        )
    {
        return Err(invalid_config(
            "weights.source_encoding",
            format!(
                "role {:?} has an invalid GPTQ sidecar identity or dtype",
                weight.role
            ),
        ));
    }
    let [packed_k, n] = qweight.dimensions.as_slice() else {
        return Err(invalid_config(
            "weights.source_encoding.qweight.dimensions",
            "GPTQ qweight must have shape [K/8, N]",
        ));
    };
    let k = packed_k
        .checked_mul(8)
        .ok_or_else(|| invalid_config("weights.dimensions", "GPTQ K dimension overflows"))?;
    let group_size = recipe.group_size as u64;
    if k % 16 != 0
        || *n % 16 != 0
        || !k.is_multiple_of(group_size)
        || weight.dimensions != [*n, k]
        || scales.dimensions != [k / group_size, *n]
        || qzeros.dimensions != [k / group_size, *n / 8]
        || !n.is_multiple_of(8)
    {
        return Err(invalid_config(
            "weights.source_encoding",
            format!(
                "role {:?} GPTQ headers do not form a Marlin-aligned [N, K] matrix",
                weight.role
            ),
        ));
    }
    if let Some(g_idx) = g_idx {
        if !g_idx.external_name.ends_with(".g_idx")
            || g_idx.element_type != ElementType::I32
            || g_idx.dimensions != [k]
        {
            return Err(invalid_config(
                "weights.source_encoding.g_idx",
                format!("role {:?} has an invalid GPTQ g_idx header", weight.role),
            ));
        }
    }
    Ok(())
}
