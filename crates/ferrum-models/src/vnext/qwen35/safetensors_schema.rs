//! Mapping safetensors weights and quantization recipes to the runtime schema.

use super::*;

mod experts;
use experts::append_safetensors_moe_weight_schema;

pub(super) fn safetensors_weight_schema(
    config: &Qwen35FamilyConfig,
) -> Result<WeightSchema, VNextError> {
    let precision = config.dense_precision;
    if Qwen35TextConfig::from_hf_config_value(&config.hf_config)
        .map_err(|reason| invalid_config("hf_config", reason))?
        .is_moe()
    {
        return Err(invalid_config(
            "weight_format",
            "safetensors MoE requires the typed GPTQ source adapter",
        ));
    }
    let mut components = Vec::with_capacity(config.weights.len());
    let mut tensors = Vec::with_capacity(config.weights.len());
    for weight in &config.weights {
        if matches!(
            weight.role.as_str(),
            "mlp_up" | "linear_attn_z" | "linear_attn_b" | "linear_attn_a"
        ) {
            continue;
        }
        if weight.role == "linear_attn_qkv" {
            let layer_index = weight.layer_index.ok_or_else(|| {
                invalid_config(
                    "weights.linear_attn",
                    "linear-attention projection has no layer",
                )
            })?;
            let sources = [
                weight,
                required_weight(config, Some(layer_index), "linear_attn_z")?,
                required_weight(config, Some(layer_index), "linear_attn_b")?,
                required_weight(config, Some(layer_index), "linear_attn_a")?,
            ];
            let dimensions = packed_linear_attention_dimensions(sources)?;
            let component_id =
                packed_linear_attention_component_id(layer_index, PACKED_LINEAR_ATTN_QKVZBA_ROLE)?;
            components.push(WeightComponentSpec {
                id: component_id.clone(),
                role: WeightComponentRole::Values,
                external_names: sources
                    .iter()
                    .map(|source| source.external_name.clone())
                    .collect(),
                dimensions: dimensions.clone(),
                encoding: WeightEncoding::Dense {
                    element_type: precision.element_type(),
                },
                required: true,
            });
            tensors.push(WeightTensorSpec {
                id: packed_linear_attention_weight_id(layer_index, PACKED_LINEAR_ATTN_QKVZBA_ROLE)?,
                dimensions,
                logical_element_type: precision.element_type(),
                physical_layout: PhysicalWeightLayout::Dense { component_id },
                required: true,
            });
            continue;
        }
        let (component_id, tensor_id, external_names, physical_dimensions, logical_dimensions) =
            if weight.role == "mlp_gate" {
                let layer_index = weight.layer_index.ok_or_else(|| {
                    invalid_config("weights.mlp_gate", "dense gate weight has no layer")
                })?;
                let up = required_weight(config, Some(layer_index), "mlp_up")?;
                let dimensions = packed_gate_up_dimensions(weight, up)?;
                (
                    packed_gate_up_component_id(layer_index)?,
                    packed_gate_up_weight_id(layer_index)?,
                    vec![weight.external_name.clone(), up.external_name.clone()],
                    dimensions.clone(),
                    dimensions,
                )
            } else {
                (
                    component_id(weight)?,
                    weight_id(weight)?,
                    vec![weight.external_name.clone()],
                    weight.dimensions.clone(),
                    logical_weight_dimensions(weight)?,
                )
            };
        components.push(WeightComponentSpec {
            id: component_id.clone(),
            role: WeightComponentRole::Values,
            external_names,
            dimensions: physical_dimensions.clone(),
            encoding: dense_weight_encoding_with_precision(
                if weight.role == "mlp_gate" {
                    PACKED_GATE_UP_ROLE
                } else {
                    &weight.role
                },
                precision,
            )?,
            required: true,
        });
        let element_type = precision.materialized_element_type(if weight.role == "mlp_gate" {
            PACKED_GATE_UP_ROLE
        } else {
            &weight.role
        });
        tensors.push(WeightTensorSpec {
            id: tensor_id,
            dimensions: logical_dimensions.clone(),
            logical_element_type: element_type,
            physical_layout: dense_or_reshaped_layout(
                FAMILY_ID,
                component_id,
                &physical_dimensions,
                &logical_dimensions,
            )?,
            required: true,
        });
    }
    Ok(WeightSchema {
        format_id: WeightFormatId::new("weight-format.safetensors.dense")?,
        layout_id: WeightLayoutId::new(
            "weight-layout.qwen3_5.dense_hybrid.packed_gate_up.packed_gdn_qkvzba",
        )?,
        version: ContractVersion::new(1, 4),
        components,
        tensors,
    })
}

pub(super) fn safetensors_quantized_weight_schema(
    config: &Qwen35FamilyConfig,
) -> Result<WeightSchema, VNextError> {
    let text = Qwen35TextConfig::from_hf_config_value(&config.hf_config)
        .map_err(|reason| invalid_config("hf_config", reason))?;
    let quantization = text.quantization.as_ref().ok_or_else(|| {
        invalid_config(
            "hf_config.quantization_config",
            "quantized safetensors schema requires typed quantization metadata",
        )
    })?;
    validate_safetensors_quantization_config(quantization)?;
    let compressed_tensors =
        config.weight_format == FamilyWeightFormat::SafetensorsCompressedTensorsMarlin;
    let block_fp8 = config.weight_format == FamilyWeightFormat::SafetensorsBlockFp8;
    if compressed_tensors && text.is_moe() {
        return Err(invalid_config(
            "hf_config.quantization_config",
            "the fixed compressed-tensors adoption contract is dense-only",
        ));
    }
    let mut components = Vec::with_capacity(config.weights.len() * 3);
    let mut tensors = Vec::with_capacity(config.weights.len());
    for weight in &config.weights {
        if is_moe_source_role(&weight.role)
            || matches!(
                weight.role.as_str(),
                "mlp_up" | "linear_attn_z" | "linear_attn_b" | "linear_attn_a"
            )
        {
            continue;
        }
        if weight.role == "linear_attn_qkv" {
            let layer_index = weight.layer_index.ok_or_else(|| {
                invalid_config(
                    "weights.linear_attn",
                    "linear-attention projection has no layer",
                )
            })?;
            let sources = [
                weight,
                required_weight(config, Some(layer_index), "linear_attn_z")?,
                required_weight(config, Some(layer_index), "linear_attn_b")?,
                required_weight(config, Some(layer_index), "linear_attn_a")?,
            ];
            let logical_dimensions = packed_linear_attention_dimensions(sources)?;
            let physical_layout = if sources.iter().all(|source| {
                matches!(
                    &source.source_encoding,
                    FamilyWeightSourceEncoding::Dense { .. }
                )
            }) {
                let component_id = packed_linear_attention_component_id(
                    layer_index,
                    PACKED_LINEAR_ATTN_QKVZBA_ROLE,
                )?;
                components.push(WeightComponentSpec {
                    id: component_id.clone(),
                    role: WeightComponentRole::Values,
                    external_names: sources
                        .iter()
                        .map(|source| source.external_name.clone())
                        .collect(),
                    dimensions: logical_dimensions.clone(),
                    encoding: WeightEncoding::Dense {
                        element_type: DENSE_MATERIALIZED_ELEMENT_TYPE,
                    },
                    required: true,
                });
                PhysicalWeightLayout::Dense { component_id }
            } else {
                let mut row_offset = 0_u64;
                let mut parts = Vec::with_capacity(sources.len());
                for source in sources {
                    let extents = logical_weight_dimensions(source)?;
                    let layout = append_safetensors_source_layout(
                        source,
                        &extents,
                        quantization,
                        &mut components,
                    )?;
                    parts.push(CompositeWeightPart {
                        layout: Box::new(layout),
                        logical_offsets: vec![row_offset, 0],
                        extents: extents.clone(),
                    });
                    row_offset = row_offset.checked_add(extents[0]).ok_or_else(|| {
                        invalid_config(
                            "weights.linear_attn_projection",
                            "packed projection row offset overflows",
                        )
                    })?;
                }
                PhysicalWeightLayout::Composite { parts }
            };
            tensors.push(WeightTensorSpec {
                id: packed_linear_attention_weight_id(layer_index, PACKED_LINEAR_ATTN_QKVZBA_ROLE)?,
                dimensions: logical_dimensions,
                logical_element_type: DENSE_MATERIALIZED_ELEMENT_TYPE,
                physical_layout,
                required: true,
            });
            continue;
        }
        if weight.role == "mlp_gate" {
            let layer_index = weight.layer_index.ok_or_else(|| {
                invalid_config("weights.mlp_gate", "dense gate weight has no layer")
            })?;
            let up = required_weight(config, Some(layer_index), "mlp_up")?;
            let logical_dimensions = packed_gate_up_dimensions(weight, up)?;
            let partition_dimensions = vec![1, logical_dimensions[1], logical_dimensions[2]];
            let mut parts = Vec::with_capacity(2);
            for (partition, source) in [weight, up].into_iter().enumerate() {
                let layout = append_safetensors_source_layout(
                    source,
                    &partition_dimensions,
                    quantization,
                    &mut components,
                )?;
                parts.push(CompositeWeightPart {
                    layout: Box::new(layout),
                    logical_offsets: vec![partition as u64, 0, 0],
                    extents: partition_dimensions.clone(),
                });
            }
            tensors.push(WeightTensorSpec {
                id: packed_gate_up_weight_id(layer_index)?,
                dimensions: logical_dimensions,
                logical_element_type: DENSE_MATERIALIZED_ELEMENT_TYPE,
                physical_layout: PhysicalWeightLayout::Composite { parts },
                required: true,
            });
            continue;
        }

        let logical_dimensions = logical_weight_dimensions(weight)?;
        let layout = append_safetensors_source_layout(
            weight,
            &logical_dimensions,
            quantization,
            &mut components,
        )?;
        tensors.push(WeightTensorSpec {
            id: weight_id(weight)?,
            dimensions: logical_dimensions,
            logical_element_type: materialized_element_type(&weight.role),
            physical_layout: layout,
            required: true,
        });
    }
    if text.is_moe() {
        for layer_index in 0..text.num_hidden_layers {
            append_safetensors_moe_weight_schema(
                config,
                &text,
                quantization,
                layer_index as u32,
                &mut components,
                &mut tensors,
            )?;
        }
    }
    Ok(WeightSchema {
        format_id: WeightFormatId::new(if block_fp8 {
            "weight-format.safetensors.fp8-e4m3-block-grid-inverse-scale"
        } else if compressed_tensors {
            "weight-format.safetensors.compressed-tensors-marlin-int4"
        } else {
            "weight-format.safetensors.gptq-marlin-int4"
        })?,
        layout_id: WeightLayoutId::new(if block_fp8 && text.is_moe() {
            "weight-layout.qwen3_5.hybrid_moe.fp8_block_grid.expert_major.packed_gdn_qkvzba"
        } else if block_fp8 {
            "weight-layout.qwen3_5.dense_hybrid.fp8_block_grid.packed_gdn_qkvzba"
        } else if compressed_tensors {
            "weight-layout.qwen3_5.dense_hybrid.compressed_tensors_marlin_asymmetric.packed_gdn_qkvzba"
        } else if text.is_moe() {
            "weight-layout.qwen3_5.hybrid_moe.gptq_marlin_expert_major.packed_gdn_qkvzba"
        } else {
            "weight-layout.qwen3_5.dense_hybrid.gptq_marlin.packed_gdn_qkvzba"
        })?,
        version: if block_fp8 && text.is_moe() {
            ContractVersion::new(1, 0)
        } else if block_fp8 || compressed_tensors {
            ContractVersion::new(1, 0)
        } else if text.is_moe() {
            ContractVersion::new(3, 2)
        } else {
            ContractVersion::new(2, 2)
        },
        components,
        tensors,
    })
}

fn append_safetensors_source_layout(
    weight: &FamilyWeight,
    logical_dimensions: &[u64],
    quantization: &Qwen35QuantizationConfig,
    components: &mut Vec<WeightComponentSpec>,
) -> Result<PhysicalWeightLayout, VNextError> {
    match &weight.source_encoding {
        FamilyWeightSourceEncoding::Dense { .. } => {
            let component = WeightComponentSpec {
                id: component_id(weight)?,
                role: WeightComponentRole::Values,
                external_names: vec![weight.external_name.clone()],
                dimensions: weight.dimensions.clone(),
                encoding: dense_weight_encoding(&weight.role)?,
                required: true,
            };
            let layout = dense_or_reshaped_layout(
                FAMILY_ID,
                component.id.clone(),
                &weight.dimensions,
                logical_dimensions,
            )?;
            components.push(component);
            Ok(layout)
        }
        FamilyWeightSourceEncoding::Gptq {
            qweight,
            scales,
            qzeros,
            g_idx,
        } => {
            validate_gptq_weight_source(
                weight,
                qweight,
                scales,
                qzeros,
                g_idx.as_ref(),
                quantization,
            )?;
            if logical_dimensions.len() < 2
                || logical_dimensions[logical_dimensions.len() - 2..] != weight.dimensions
                || logical_dimensions[..logical_dimensions.len() - 2]
                    .iter()
                    .any(|extent| *extent != 1)
            {
                return Err(invalid_config(
                    "weights.dimensions",
                    format!(
                        "GPTQ source role {:?} cannot represent logical shape {logical_dimensions:?}",
                        weight.role
                    ),
                ));
            }
            let spec = gptq_marlin_quantization_spec(quantization)?;
            let mut packed_dimensions = logical_dimensions.to_vec();
            let packed_axis = packed_dimensions.len() - 1;
            packed_dimensions[packed_axis] /= 2;
            let mut scale_dimensions = logical_dimensions.to_vec();
            let group_axis = scale_dimensions.len() - 1;
            let group_size = validate_gptq_marlin_config(quantization)?.group_size as u64;
            scale_dimensions[group_axis] /= group_size;

            let base = component_id(weight)?.to_string();
            let packed_id = WeightId::new(format!("{base}.packed"))?;
            let scales_id = WeightId::new(format!("{base}.scales"))?;
            let mut packed_sources =
                vec![qweight.external_name.clone(), qzeros.external_name.clone()];
            if let Some(g_idx) = g_idx {
                packed_sources.push(g_idx.external_name.clone());
            }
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
                external_names: vec![scales.external_name.clone()],
                dimensions: scale_dimensions,
                encoding: WeightEncoding::Dense {
                    element_type: ElementType::F16,
                },
                required: true,
            });
            Ok(PhysicalWeightLayout::Quantized {
                packed_values: PhysicalWeightComponentBinding::exact_contiguous(packed_id),
                packed_dimensions,
                scales: PhysicalWeightComponentBinding::exact_contiguous(scales_id),
                zero_points: None,
                zero_point_packed_dimensions: None,
                axis_indices: None,
                permutation: None,
                codebook: None,
                group_axis: u32::try_from(group_axis).map_err(|_| {
                    invalid_config("weights.dimensions", "GPTQ group axis exceeds u32")
                })?,
                group_padding: PhysicalWeightPadding::Exact,
            })
        }
        FamilyWeightSourceEncoding::CompressedTensors {
            weight_packed,
            weight_scale,
            weight_zero_point,
            weight_shape,
        } => {
            validate_compressed_tensors_weight_source(
                weight,
                weight_packed,
                weight_scale,
                weight_zero_point,
                weight_shape,
                quantization,
            )?;
            if logical_dimensions.len() < 2
                || logical_dimensions[logical_dimensions.len() - 2..] != weight.dimensions
                || logical_dimensions[..logical_dimensions.len() - 2]
                    .iter()
                    .any(|extent| *extent != 1)
            {
                return Err(invalid_config(
                    "weights.dimensions",
                    format!(
                        "compressed-tensors source role {:?} cannot represent logical shape {logical_dimensions:?}",
                        weight.role
                    ),
                ));
            }
            let spec = compressed_tensors_marlin_quantization_spec(quantization)?;
            let mut packed_dimensions = logical_dimensions.to_vec();
            let packed_axis = packed_dimensions.len() - 1;
            packed_dimensions[packed_axis] /= 2;
            let mut scale_dimensions = logical_dimensions.to_vec();
            let group_axis = scale_dimensions.len() - 1;
            let group_size =
                validate_compressed_tensors_marlin_config(quantization)?.group_size as u64;
            scale_dimensions[group_axis] /= group_size;
            let mut zero_point_dimensions =
                logical_dimensions[..logical_dimensions.len() - 2].to_vec();
            zero_point_dimensions.extend([
                logical_dimensions[group_axis] / group_size,
                logical_dimensions[logical_dimensions.len() - 2] / 8,
            ]);

            let base = component_id(weight)?.to_string();
            let packed_id = WeightId::new(format!("{base}.packed"))?;
            let scales_id = WeightId::new(format!("{base}.scales"))?;
            let zero_points_id = WeightId::new(format!("{base}.zero_points"))?;
            components.push(WeightComponentSpec {
                id: packed_id.clone(),
                role: WeightComponentRole::PackedValues,
                external_names: vec![
                    weight_packed.external_name.clone(),
                    weight_shape.external_name.clone(),
                ],
                dimensions: packed_dimensions.clone(),
                encoding: WeightEncoding::Quantized(spec),
                required: true,
            });
            components.push(WeightComponentSpec {
                id: scales_id.clone(),
                role: WeightComponentRole::Scales,
                external_names: vec![weight_scale.external_name.clone()],
                dimensions: scale_dimensions,
                encoding: WeightEncoding::Dense {
                    element_type: ElementType::F16,
                },
                required: true,
            });
            components.push(WeightComponentSpec {
                id: zero_points_id.clone(),
                role: WeightComponentRole::ZeroPoints,
                external_names: vec![weight_zero_point.external_name.clone()],
                dimensions: zero_point_dimensions.clone(),
                encoding: WeightEncoding::Dense {
                    element_type: ElementType::I32,
                },
                required: true,
            });
            Ok(PhysicalWeightLayout::Quantized {
                packed_values: PhysicalWeightComponentBinding::exact_contiguous(packed_id),
                packed_dimensions,
                scales: PhysicalWeightComponentBinding::exact_contiguous(scales_id),
                zero_points: Some(PhysicalWeightComponentBinding::exact_contiguous(
                    zero_points_id,
                )),
                zero_point_packed_dimensions: Some(zero_point_dimensions),
                axis_indices: None,
                permutation: None,
                codebook: None,
                group_axis: u32::try_from(group_axis).map_err(|_| {
                    invalid_config(
                        "weights.dimensions",
                        "compressed-tensors group axis exceeds u32",
                    )
                })?,
                group_padding: PhysicalWeightPadding::Exact,
            })
        }
        FamilyWeightSourceEncoding::BlockFp8 { values, scale_inv } => {
            validate_block_fp8_weight_source(weight, values, scale_inv, quantization)?;
            if logical_dimensions.len() < 2
                || logical_dimensions[logical_dimensions.len() - 2..] != weight.dimensions
                || logical_dimensions[..logical_dimensions.len() - 2]
                    .iter()
                    .any(|extent| *extent != 1)
            {
                return Err(invalid_config(
                    "weights.dimensions",
                    format!(
                        "block-FP8 source role {:?} cannot represent logical shape {logical_dimensions:?}",
                        weight.role
                    ),
                ));
            }
            let spec = block_fp8_source_quantization_spec(quantization)?;
            let packed_dimensions = logical_dimensions.to_vec();
            let block_axes = [
                u32::try_from(logical_dimensions.len() - 2).map_err(|_| {
                    invalid_config("weights.dimensions", "FP8 output block axis exceeds u32")
                })?,
                u32::try_from(logical_dimensions.len() - 1).map_err(|_| {
                    invalid_config("weights.dimensions", "FP8 input block axis exceeds u32")
                })?,
            ];
            let mut scale_dimensions = logical_dimensions.to_vec();
            let [output_block, input_block] = validate_block_fp8_config(quantization)?
                .weight_block_size
                .as_array();
            scale_dimensions[block_axes[0] as usize] =
                scale_dimensions[block_axes[0] as usize].div_ceil(output_block as u64);
            scale_dimensions[block_axes[1] as usize] =
                scale_dimensions[block_axes[1] as usize].div_ceil(input_block as u64);

            let base = component_id(weight)?.to_string();
            let packed_id = WeightId::new(format!("{base}.packed"))?;
            let scales_id = WeightId::new(format!("{base}.inverse_scales"))?;
            components.push(WeightComponentSpec {
                id: packed_id.clone(),
                role: WeightComponentRole::PackedValues,
                external_names: vec![values.external_name.clone()],
                dimensions: packed_dimensions.clone(),
                encoding: WeightEncoding::Quantized(spec),
                required: true,
            });
            components.push(WeightComponentSpec {
                id: scales_id.clone(),
                role: WeightComponentRole::Scales,
                external_names: vec![scale_inv.external_name.clone()],
                dimensions: scale_dimensions,
                encoding: WeightEncoding::Dense {
                    element_type: ElementType::Bf16,
                },
                required: true,
            });
            Ok(PhysicalWeightLayout::QuantizedBlockGrid {
                packed_values: PhysicalWeightComponentBinding::exact_contiguous(packed_id),
                packed_dimensions,
                scales: PhysicalWeightComponentBinding::exact_contiguous(scales_id),
                block_axes,
            })
        }
        FamilyWeightSourceEncoding::BlockQuantized(_) => Err(invalid_config(
            "weights.source_encoding",
            "GGUF block quantization cannot enter the safetensors quantized schema",
        )),
    }
}

fn gptq_marlin_quantization_spec(
    quantization: &Qwen35QuantizationConfig,
) -> Result<QuantizationSpec, VNextError> {
    let recipe = validate_gptq_marlin_config(quantization)?;
    Ok(QuantizationSpec {
        format_id: QuantizationFormatId::new(GPTQ_MARLIN_INT4_FORMAT_ID)?,
        bits_per_weight: 4,
        grouping: QuantizationGrouping::fixed(u32::try_from(recipe.group_size).map_err(|_| {
            invalid_config(
                "hf_config.quantization_config.group_size",
                "GPTQ group size exceeds u32",
            )
        })?),
        packing: QuantizationPacking::Tiled,
        scale_type: ElementType::F16,
        zero_point_type: None,
    })
}

fn compressed_tensors_marlin_quantization_spec(
    quantization: &Qwen35QuantizationConfig,
) -> Result<QuantizationSpec, VNextError> {
    validate_compressed_tensors_marlin_config(quantization)?;
    Ok(QuantizationSpec {
        format_id: QuantizationFormatId::new(COMPRESSED_TENSORS_MARLIN_INT4_FORMAT_ID)?,
        bits_per_weight: 4,
        grouping: QuantizationGrouping::fixed(32),
        packing: QuantizationPacking::Tiled,
        scale_type: ElementType::F16,
        zero_point_type: Some(ElementType::I32),
    })
}

fn block_fp8_source_quantization_spec(
    quantization: &Qwen35QuantizationConfig,
) -> Result<QuantizationSpec, VNextError> {
    let recipe = validate_block_fp8_config(quantization)?;
    let [output_features, input_features] = recipe.weight_block_size.as_array();
    let output_features = u32::try_from(output_features)
        .ok()
        .and_then(NonZeroU32::new)
        .ok_or_else(|| {
            invalid_config(
                "hf_config.quantization_config.weight_block_size",
                "FP8 output block size is zero or exceeds u32",
            )
        })?;
    let input_features = u32::try_from(input_features)
        .ok()
        .and_then(NonZeroU32::new)
        .ok_or_else(|| {
            invalid_config(
                "hf_config.quantization_config.weight_block_size",
                "FP8 input block size is zero or exceeds u32",
            )
        })?;
    Ok(QuantizationSpec {
        format_id: QuantizationFormatId::new(BLOCK_FP8_E4M3_SOURCE_FORMAT_ID)?,
        bits_per_weight: 8,
        grouping: QuantizationGrouping::block_2d([output_features, input_features]),
        packing: QuantizationPacking::Linear,
        scale_type: ElementType::Bf16,
        zero_point_type: None,
    })
}
