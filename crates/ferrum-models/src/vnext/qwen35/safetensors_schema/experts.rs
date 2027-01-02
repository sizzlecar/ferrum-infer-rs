//! Expert stacks and shared MoE weights for safetensors sources.

use super::*;

pub(super) fn append_safetensors_moe_weight_schema(
    config: &Qwen35FamilyConfig,
    text: &Qwen35TextConfig,
    quantization: &Qwen35QuantizationConfig,
    layer_index: u32,
    components: &mut Vec<WeightComponentSpec>,
    tensors: &mut Vec<WeightTensorSpec>,
) -> Result<(), VNextError> {
    append_safetensors_direct_moe_weight(
        config,
        text,
        quantization,
        layer_index,
        MOE_ROUTER_ROLE,
        MOE_ROUTER_ROLE,
        components,
        tensors,
    )?;

    let moe = text.moe.as_ref().ok_or_else(|| {
        invalid_config(
            "hf_config.text_config",
            "MoE schema requested for dense model",
        )
    })?;
    let (gate_role, up_role, down_role) =
        if matches!(quantization, Qwen35QuantizationConfig::Fp8(_)) {
            (
                "moe_per_expert_gate_proj",
                "moe_per_expert_up_proj",
                "moe_per_expert_down_proj",
            )
        } else {
            (
                "moe_per_expert_gate_proj_qweight",
                "moe_per_expert_up_proj_qweight",
                "moe_per_expert_down_proj_qweight",
            )
        };
    let gates = required_expert_weights(config, layer_index, gate_role, moe.num_experts)?;
    let ups = required_expert_weights(config, layer_index, up_role, moe.num_experts)?;
    let routed_gate_up_sources = gates
        .into_iter()
        .zip(ups)
        .flat_map(|(gate, up)| [gate, up])
        .collect::<Vec<_>>();
    append_safetensors_quantized_expert_stack(
        routed_gate_up_sources,
        moe_weight_id(layer_index, MOE_ROUTED_GATE_UP_ROLE)?,
        moe_logical_dimensions(text, MOE_ROUTED_GATE_UP_ROLE)?,
        quantization,
        components,
        tensors,
    )?;

    let downs = required_expert_weights(config, layer_index, down_role, moe.num_experts)?;
    append_safetensors_quantized_expert_stack(
        downs,
        moe_weight_id(layer_index, MOE_ROUTED_DOWN_ROLE)?,
        moe_logical_dimensions(text, MOE_ROUTED_DOWN_ROLE)?,
        quantization,
        components,
        tensors,
    )?;

    append_safetensors_direct_moe_weight(
        config,
        text,
        quantization,
        layer_index,
        "moe_shared_expert_gate",
        MOE_SHARED_GATE_ROLE,
        components,
        tensors,
    )?;
    append_safetensors_composite_moe_weight(
        config,
        text,
        quantization,
        layer_index,
        ["moe_shared_expert_gate_proj", "moe_shared_expert_up_proj"],
        MOE_SHARED_GATE_UP_ROLE,
        components,
        tensors,
    )?;
    append_safetensors_direct_moe_weight(
        config,
        text,
        quantization,
        layer_index,
        "moe_shared_expert_down_proj",
        MOE_SHARED_DOWN_ROLE,
        components,
        tensors,
    )
}

fn append_safetensors_quantized_expert_stack(
    sources: Vec<&FamilyWeight>,
    logical_id: WeightId,
    logical_dimensions: Vec<u64>,
    quantization: &Qwen35QuantizationConfig,
    components: &mut Vec<WeightComponentSpec>,
    tensors: &mut Vec<WeightTensorSpec>,
) -> Result<(), VNextError> {
    match quantization {
        Qwen35QuantizationConfig::Fp8(_) => append_safetensors_block_fp8_expert_stack(
            sources,
            logical_id,
            logical_dimensions,
            quantization,
            components,
            tensors,
        ),
        Qwen35QuantizationConfig::Gptq(_) => append_safetensors_gptq_expert_stack(
            sources,
            logical_id,
            logical_dimensions,
            quantization,
            components,
            tensors,
        ),
        Qwen35QuantizationConfig::CompressedTensors(_) => Err(invalid_config(
            "hf_config.quantization_config",
            "compressed-tensors MoE expert stacks are outside the fixed adoption contract",
        )),
    }
}

fn append_safetensors_block_fp8_expert_stack(
    sources: Vec<&FamilyWeight>,
    logical_id: WeightId,
    logical_dimensions: Vec<u64>,
    quantization: &Qwen35QuantizationConfig,
    components: &mut Vec<WeightComponentSpec>,
    tensors: &mut Vec<WeightTensorSpec>,
) -> Result<(), VNextError> {
    let recipe = validate_block_fp8_config(quantization)?;
    if logical_dimensions.len() < 3 {
        return Err(invalid_config(
            "weights.dimensions",
            "block-FP8 expert stack must expose an expert prefix and a matrix",
        ));
    }
    let matrix_axis = logical_dimensions.len() - 2;
    let source_count = logical_dimensions[..matrix_axis]
        .iter()
        .try_fold(1_u64, |count, extent| count.checked_mul(*extent))
        .ok_or_else(|| invalid_config("weights.dimensions", "expert stack size overflows"))?;
    if usize::try_from(source_count).ok() != Some(sources.len()) {
        return Err(invalid_config(
            "weights.dimensions",
            format!(
                "block-FP8 expert stack {logical_id} requires {source_count} ordered projections, got {}",
                sources.len()
            ),
        ));
    }

    let source_dimensions = &logical_dimensions[matrix_axis..];
    let mut value_sources = Vec::with_capacity(sources.len());
    let mut scale_sources = Vec::with_capacity(sources.len());
    for source in sources {
        if source.dimensions != source_dimensions {
            return Err(invalid_config(
                "weights.dimensions",
                format!(
                    "block-FP8 expert stack {logical_id} source {:?} shape {:?} differs from {source_dimensions:?}",
                    source.role, source.dimensions
                ),
            ));
        }
        let FamilyWeightSourceEncoding::BlockFp8 { values, scale_inv } = &source.source_encoding
        else {
            return Err(invalid_config(
                "weights.source_encoding",
                format!("block-FP8 expert stack {logical_id} contains a non-block-FP8 source"),
            ));
        };
        validate_block_fp8_weight_source(source, values, scale_inv, quantization)?;
        value_sources.push(values.external_name.clone());
        scale_sources.push(scale_inv.external_name.clone());
    }

    let spec = block_fp8_source_quantization_spec(quantization)?;
    let packed_dimensions = logical_dimensions.clone();
    let mut scale_dimensions = logical_dimensions.clone();
    let [output_block, input_block] = recipe.weight_block_size.as_array();
    scale_dimensions[matrix_axis] = scale_dimensions[matrix_axis].div_ceil(output_block as u64);
    scale_dimensions[matrix_axis + 1] =
        scale_dimensions[matrix_axis + 1].div_ceil(input_block as u64);
    let block_axes = [
        u32::try_from(matrix_axis)
            .map_err(|_| invalid_config("weights.dimensions", "FP8 output axis exceeds u32"))?,
        u32::try_from(matrix_axis + 1)
            .map_err(|_| invalid_config("weights.dimensions", "FP8 input axis exceeds u32"))?,
    ];

    let base = logical_id.to_string();
    let packed_id = WeightId::new(format!("{base}.packed"))?;
    let scales_id = WeightId::new(format!("{base}.inverse_scales"))?;
    components.push(WeightComponentSpec {
        id: packed_id.clone(),
        role: WeightComponentRole::PackedValues,
        external_names: value_sources,
        dimensions: packed_dimensions.clone(),
        encoding: WeightEncoding::Quantized(spec),
        required: true,
    });
    components.push(WeightComponentSpec {
        id: scales_id.clone(),
        role: WeightComponentRole::Scales,
        external_names: scale_sources,
        dimensions: scale_dimensions,
        encoding: WeightEncoding::Dense {
            element_type: ElementType::Bf16,
        },
        required: true,
    });
    tensors.push(WeightTensorSpec {
        id: logical_id,
        dimensions: logical_dimensions,
        logical_element_type: DENSE_MATERIALIZED_ELEMENT_TYPE,
        physical_layout: PhysicalWeightLayout::QuantizedBlockGrid {
            packed_values: PhysicalWeightComponentBinding::exact_contiguous(packed_id),
            packed_dimensions,
            scales: PhysicalWeightComponentBinding::exact_contiguous(scales_id),
            block_axes,
        },
        required: true,
    });
    Ok(())
}

fn append_safetensors_gptq_expert_stack(
    sources: Vec<&FamilyWeight>,
    logical_id: WeightId,
    logical_dimensions: Vec<u64>,
    quantization: &Qwen35QuantizationConfig,
    components: &mut Vec<WeightComponentSpec>,
    tensors: &mut Vec<WeightTensorSpec>,
) -> Result<(), VNextError> {
    validate_gptq_marlin_config(quantization)?;
    if logical_dimensions.len() < 3 {
        return Err(invalid_config(
            "weights.dimensions",
            "GPTQ expert stack must expose an expert axis and a matrix",
        ));
    }
    let source_count = logical_dimensions[..logical_dimensions.len() - 2]
        .iter()
        .try_fold(1_u64, |count, extent| count.checked_mul(*extent))
        .ok_or_else(|| invalid_config("weights.dimensions", "expert stack size overflows"))?;
    if usize::try_from(source_count).ok() != Some(sources.len()) {
        return Err(invalid_config(
            "weights.dimensions",
            format!(
                "GPTQ expert stack {logical_id} requires {source_count} ordered projections, got {}",
                sources.len()
            ),
        ));
    }

    let source_dimensions = &logical_dimensions[logical_dimensions.len() - 2..];
    let mut packed_sources = Vec::with_capacity(sources.len() * 3);
    let mut scale_sources = Vec::with_capacity(sources.len());
    let mut has_g_idx = None;
    for source in sources {
        if source.dimensions != source_dimensions {
            return Err(invalid_config(
                "weights.dimensions",
                format!(
                    "GPTQ expert stack {logical_id} source {:?} shape {:?} differs from {:?}",
                    source.role, source.dimensions, source_dimensions
                ),
            ));
        }
        let FamilyWeightSourceEncoding::Gptq {
            qweight,
            scales,
            qzeros,
            g_idx,
        } = &source.source_encoding
        else {
            return Err(invalid_config(
                "weights.source_encoding",
                format!("GPTQ expert stack {logical_id} contains a non-GPTQ source"),
            ));
        };
        validate_gptq_weight_source(
            source,
            qweight,
            scales,
            qzeros,
            g_idx.as_ref(),
            quantization,
        )?;
        match has_g_idx {
            None => has_g_idx = Some(g_idx.is_some()),
            Some(expected) if expected != g_idx.is_some() => {
                return Err(invalid_config(
                    "weights.source_encoding.g_idx",
                    format!(
                        "GPTQ expert stack {logical_id} mixes projections with and without g_idx"
                    ),
                ));
            }
            Some(_) => {}
        }
        packed_sources.extend([qweight.external_name.clone(), qzeros.external_name.clone()]);
        if let Some(g_idx) = g_idx {
            packed_sources.push(g_idx.external_name.clone());
        }
        scale_sources.push(scales.external_name.clone());
    }

    let spec = gptq_marlin_quantization_spec(quantization)?;
    let mut packed_dimensions = logical_dimensions.clone();
    let packed_axis = packed_dimensions.len() - 1;
    if !packed_dimensions[packed_axis].is_multiple_of(2) {
        return Err(invalid_config(
            "weights.dimensions",
            format!("GPTQ expert stack {logical_id} has an odd packed axis"),
        ));
    }
    packed_dimensions[packed_axis] /= 2;
    let mut scale_dimensions = logical_dimensions.clone();
    let group_axis = scale_dimensions.len() - 1;
    let group_size = validate_gptq_marlin_config(quantization)?.group_size as u64;
    if !scale_dimensions[group_axis].is_multiple_of(group_size) {
        return Err(invalid_config(
            "weights.dimensions",
            format!("GPTQ expert stack {logical_id} is not group aligned"),
        ));
    }
    scale_dimensions[group_axis] /= group_size;

    let base = logical_id.to_string();
    let packed_id = WeightId::new(format!("{base}.packed"))?;
    let scales_id = WeightId::new(format!("{base}.scales"))?;
    components.push(WeightComponentSpec {
        id: packed_id.clone(),
        role: WeightComponentRole::PackedValues,
        external_names: packed_sources,
        dimensions: packed_dimensions.clone(),
        encoding: WeightEncoding::Quantized(spec),
        required: true,
    });
    components.push(WeightComponentSpec {
        id: scales_id.clone(),
        role: WeightComponentRole::Scales,
        external_names: scale_sources,
        dimensions: scale_dimensions,
        encoding: WeightEncoding::Dense {
            element_type: ElementType::F16,
        },
        required: true,
    });
    tensors.push(WeightTensorSpec {
        id: logical_id,
        dimensions: logical_dimensions,
        logical_element_type: DENSE_MATERIALIZED_ELEMENT_TYPE,
        physical_layout: PhysicalWeightLayout::Quantized {
            packed_values: PhysicalWeightComponentBinding::exact_contiguous(packed_id),
            packed_dimensions,
            scales: PhysicalWeightComponentBinding::exact_contiguous(scales_id),
            zero_points: None,
            zero_point_packed_dimensions: None,
            axis_indices: None,
            permutation: None,
            codebook: None,
            group_axis: u32::try_from(group_axis)
                .map_err(|_| invalid_config("weights.dimensions", "GPTQ group axis exceeds u32"))?,
            group_padding: PhysicalWeightPadding::Exact,
        },
        required: true,
    });
    Ok(())
}

fn append_safetensors_direct_moe_weight(
    config: &Qwen35FamilyConfig,
    text: &Qwen35TextConfig,
    quantization: &Qwen35QuantizationConfig,
    layer_index: u32,
    source_role: &str,
    logical_role: &str,
    components: &mut Vec<WeightComponentSpec>,
    tensors: &mut Vec<WeightTensorSpec>,
) -> Result<(), VNextError> {
    let source = required_weight(config, Some(layer_index), source_role)?;
    let dimensions = moe_logical_dimensions(text, logical_role)?;
    let layout = append_safetensors_source_layout(source, &dimensions, quantization, components)?;
    tensors.push(WeightTensorSpec {
        id: moe_weight_id(layer_index, logical_role)?,
        dimensions,
        logical_element_type: DENSE_MATERIALIZED_ELEMENT_TYPE,
        physical_layout: layout,
        required: true,
    });
    Ok(())
}

fn append_safetensors_composite_moe_weight(
    config: &Qwen35FamilyConfig,
    text: &Qwen35TextConfig,
    quantization: &Qwen35QuantizationConfig,
    layer_index: u32,
    source_roles: [&str; 2],
    logical_role: &str,
    components: &mut Vec<WeightComponentSpec>,
    tensors: &mut Vec<WeightTensorSpec>,
) -> Result<(), VNextError> {
    let dimensions = moe_logical_dimensions(text, logical_role)?;
    let sources = source_roles
        .into_iter()
        .map(|role| required_weight(config, Some(layer_index), role))
        .collect::<Result<Vec<_>, _>>()?;
    let source_dimensions = &dimensions[1..];
    if sources.iter().all(|source| {
        matches!(
            &source.source_encoding,
            FamilyWeightSourceEncoding::Dense { .. }
        ) && source.dimensions == source_dimensions
    }) {
        let component_id = moe_component_id(layer_index, logical_role)?;
        components.push(WeightComponentSpec {
            id: component_id.clone(),
            role: WeightComponentRole::Values,
            external_names: sources
                .iter()
                .map(|source| source.external_name.clone())
                .collect(),
            dimensions: dimensions.clone(),
            encoding: WeightEncoding::Dense {
                element_type: materialized_element_type(logical_role),
            },
            required: true,
        });
        tensors.push(WeightTensorSpec {
            id: moe_weight_id(layer_index, logical_role)?,
            dimensions,
            logical_element_type: DENSE_MATERIALIZED_ELEMENT_TYPE,
            physical_layout: PhysicalWeightLayout::Dense { component_id },
            required: true,
        });
        return Ok(());
    }

    let mut extents = dimensions.clone();
    extents[0] = 1;
    let mut parts = Vec::with_capacity(2);
    for (partition, source) in sources.into_iter().enumerate() {
        let layout = append_safetensors_source_layout(source, &extents, quantization, components)?;
        let mut offsets = vec![0_u64; dimensions.len()];
        offsets[0] = partition as u64;
        parts.push(CompositeWeightPart {
            layout: Box::new(layout),
            logical_offsets: offsets,
            extents: extents.clone(),
        });
    }
    tensors.push(WeightTensorSpec {
        id: moe_weight_id(layer_index, logical_role)?,
        dimensions,
        logical_element_type: DENSE_MATERIALIZED_ELEMENT_TYPE,
        physical_layout: PhysicalWeightLayout::Composite { parts },
        required: true,
    });
    Ok(())
}
