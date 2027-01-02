//! GGUF logical weights, component layouts and quantization formats.

use super::*;

pub(super) fn gguf_weight_schema(config: &Qwen35FamilyConfig) -> Result<WeightSchema, VNextError> {
    let text = Qwen35TextConfig::from_hf_config_value(&config.hf_config)
        .map_err(|reason| invalid_config("hf_config", reason))?;
    let mut components = Vec::with_capacity(config.weights.len());
    let mut tensors = Vec::with_capacity(config.weights.len());
    for weight in &config.weights {
        if is_moe_source_role(&weight.role) {
            continue;
        }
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
            let logical_dimensions = packed_linear_attention_dimensions(sources)?;
            let mut row_offset = 0_u64;
            let mut parts = Vec::with_capacity(sources.len());
            for source in sources {
                let extents = logical_weight_dimensions(source)?;
                let component = gguf_component_spec(source)?;
                let layout = gguf_component_layout(source, component.id.clone(), &extents)?;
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
                components.push(component);
            }
            tensors.push(WeightTensorSpec {
                id: packed_linear_attention_weight_id(layer_index, PACKED_LINEAR_ATTN_QKVZBA_ROLE)?,
                dimensions: logical_dimensions,
                logical_element_type: DENSE_MATERIALIZED_ELEMENT_TYPE,
                physical_layout: PhysicalWeightLayout::Composite { parts },
                required: true,
            });
            continue;
        }
        if weight.role == "mlp_gate" {
            let layer_index = weight.layer_index.ok_or_else(|| {
                invalid_config("weights.mlp_gate", "dense gate weight has no layer")
            })?;
            let up = required_weight(config, Some(layer_index), "mlp_up")?;
            let packed_dimensions = packed_gate_up_dimensions(weight, up)?;
            let partition_dimensions = packed_dimensions[1..].to_vec();
            let composite_extents = std::iter::once(1_u64)
                .chain(partition_dimensions.iter().copied())
                .collect::<Vec<_>>();
            let mut parts = Vec::with_capacity(2);
            for (partition, source) in [weight, up].into_iter().enumerate() {
                let component = gguf_component_spec(source)?;
                let layout =
                    gguf_component_layout(source, component.id.clone(), &composite_extents)?;
                let mut logical_offsets = vec![0_u64; packed_dimensions.len()];
                logical_offsets[0] = partition as u64;
                parts.push(CompositeWeightPart {
                    layout: Box::new(layout),
                    logical_offsets,
                    extents: composite_extents.clone(),
                });
                components.push(component);
            }
            tensors.push(WeightTensorSpec {
                id: packed_gate_up_weight_id(layer_index)?,
                dimensions: packed_dimensions,
                logical_element_type: materialized_element_type(PACKED_GATE_UP_ROLE),
                physical_layout: PhysicalWeightLayout::Composite { parts },
                required: true,
            });
            continue;
        }

        let component = gguf_component_spec(weight)?;
        let logical_dimensions = logical_weight_dimensions(weight)?;
        let layout = gguf_component_layout(weight, component.id.clone(), &logical_dimensions)?;
        components.push(component);
        tensors.push(WeightTensorSpec {
            id: weight_id(weight)?,
            dimensions: logical_dimensions,
            logical_element_type: materialized_element_type(&weight.role),
            physical_layout: layout,
            required: true,
        });
    }
    if text.moe.is_some() {
        for layer_index in 0..text.num_hidden_layers {
            append_gguf_moe_weight_schema(
                config,
                &text,
                layer_index as u32,
                &mut components,
                &mut tensors,
            )?;
        }
    }
    let mut schema = WeightSchema {
        format_id: WeightFormatId::new("weight-format.gguf.native-block")?,
        layout_id: WeightLayoutId::new(if text.is_moe() {
            "weight-layout.qwen3_5.hybrid_moe.gguf.native.packed_gdn_qkvzba"
        } else {
            "weight-layout.qwen3_5.dense_hybrid.gguf.native.packed_gdn_qkvzba"
        })?,
        version: if text.is_moe() {
            ContractVersion::new(2, 2)
        } else {
            ContractVersion::new(1, 2)
        },
        components,
        tensors,
    };
    hadamard::apply_schema(config, &mut schema)?;
    Ok(schema)
}

fn append_gguf_moe_weight_schema(
    config: &Qwen35FamilyConfig,
    text: &Qwen35TextConfig,
    layer_index: u32,
    components: &mut Vec<WeightComponentSpec>,
    tensors: &mut Vec<WeightTensorSpec>,
) -> Result<(), VNextError> {
    let source = |role| required_weight(config, Some(layer_index), role);

    append_gguf_direct_logical_weight(
        source(MOE_ROUTER_ROLE)?,
        moe_weight_id(layer_index, MOE_ROUTER_ROLE)?,
        moe_logical_dimensions(text, MOE_ROUTER_ROLE)?,
        components,
        tensors,
    )?;
    append_gguf_composite_logical_weight(
        [
            source("moe_stacked_gate_proj")?,
            source("moe_stacked_up_proj")?,
        ],
        moe_weight_id(layer_index, MOE_ROUTED_GATE_UP_ROLE)?,
        moe_logical_dimensions(text, MOE_ROUTED_GATE_UP_ROLE)?,
        1,
        components,
        tensors,
    )?;
    append_gguf_direct_logical_weight(
        source("moe_stacked_down_proj")?,
        moe_weight_id(layer_index, MOE_ROUTED_DOWN_ROLE)?,
        moe_logical_dimensions(text, MOE_ROUTED_DOWN_ROLE)?,
        components,
        tensors,
    )?;
    append_gguf_direct_logical_weight(
        source("moe_shared_expert_gate")?,
        moe_weight_id(layer_index, MOE_SHARED_GATE_ROLE)?,
        moe_logical_dimensions(text, MOE_SHARED_GATE_ROLE)?,
        components,
        tensors,
    )?;
    append_gguf_composite_logical_weight(
        [
            source("moe_shared_expert_gate_proj")?,
            source("moe_shared_expert_up_proj")?,
        ],
        moe_weight_id(layer_index, MOE_SHARED_GATE_UP_ROLE)?,
        moe_logical_dimensions(text, MOE_SHARED_GATE_UP_ROLE)?,
        0,
        components,
        tensors,
    )?;
    append_gguf_direct_logical_weight(
        source("moe_shared_expert_down_proj")?,
        moe_weight_id(layer_index, MOE_SHARED_DOWN_ROLE)?,
        moe_logical_dimensions(text, MOE_SHARED_DOWN_ROLE)?,
        components,
        tensors,
    )
}

fn append_gguf_direct_logical_weight(
    source: &FamilyWeight,
    logical_id: WeightId,
    logical_dimensions: Vec<u64>,
    components: &mut Vec<WeightComponentSpec>,
    tensors: &mut Vec<WeightTensorSpec>,
) -> Result<(), VNextError> {
    let component = gguf_component_spec(source)?;
    let layout = gguf_component_layout(source, component.id.clone(), &logical_dimensions)?;
    components.push(component);
    tensors.push(WeightTensorSpec {
        id: logical_id,
        dimensions: logical_dimensions,
        logical_element_type: DENSE_MATERIALIZED_ELEMENT_TYPE,
        physical_layout: layout,
        required: true,
    });
    Ok(())
}

fn append_gguf_composite_logical_weight(
    sources: [&FamilyWeight; 2],
    logical_id: WeightId,
    logical_dimensions: Vec<u64>,
    partition_axis: usize,
    components: &mut Vec<WeightComponentSpec>,
    tensors: &mut Vec<WeightTensorSpec>,
) -> Result<(), VNextError> {
    if logical_dimensions.get(partition_axis).copied() != Some(2) {
        return Err(invalid_config(
            "weights.moe_composite",
            "MoE gate/up logical tensor must expose exactly two ordered partitions",
        ));
    }
    let mut part_dimensions = logical_dimensions.clone();
    part_dimensions[partition_axis] = 1;
    let mut parts = Vec::with_capacity(2);
    for (partition, source) in sources.into_iter().enumerate() {
        let component = gguf_component_spec(source)?;
        let layout = gguf_component_layout(source, component.id.clone(), &part_dimensions)?;
        let mut logical_offsets = vec![0_u64; logical_dimensions.len()];
        logical_offsets[partition_axis] = partition as u64;
        parts.push(CompositeWeightPart {
            layout: Box::new(layout),
            logical_offsets,
            extents: part_dimensions.clone(),
        });
        components.push(component);
    }
    tensors.push(WeightTensorSpec {
        id: logical_id,
        dimensions: logical_dimensions,
        logical_element_type: DENSE_MATERIALIZED_ELEMENT_TYPE,
        physical_layout: PhysicalWeightLayout::Composite { parts },
        required: true,
    });
    Ok(())
}

fn gguf_component_spec(weight: &FamilyWeight) -> Result<WeightComponentSpec, VNextError> {
    let (role, dimensions, encoding) = match &weight.source_encoding {
        FamilyWeightSourceEncoding::Dense { .. } => (
            WeightComponentRole::Values,
            weight.dimensions.clone(),
            WeightEncoding::Dense {
                element_type: materialized_element_type(&weight.role),
            },
        ),
        FamilyWeightSourceEncoding::BlockQuantized(spec) => {
            let mut dimensions = weight.dimensions.clone();
            let innermost = dimensions.last_mut().ok_or_else(|| {
                invalid_config("weights.dimensions", "GGUF block tensor has no axis")
            })?;
            let block_width = u64::from(spec.logical_values_per_block);
            if !innermost.is_multiple_of(block_width) {
                return Err(invalid_config(
                    "weights.dimensions",
                    "GGUF block tensor innermost dimension is not block aligned",
                ));
            }
            *innermost /= block_width;
            (
                WeightComponentRole::PackedValues,
                dimensions,
                WeightEncoding::BlockQuantized(spec.clone()),
            )
        }
        FamilyWeightSourceEncoding::Gptq { .. }
        | FamilyWeightSourceEncoding::CompressedTensors { .. }
        | FamilyWeightSourceEncoding::BlockFp8 { .. } => {
            return Err(invalid_config(
                "weights.source_encoding",
                "safetensors quantized components cannot enter the GGUF schema",
            ));
        }
    };
    Ok(WeightComponentSpec {
        id: component_id(weight)?,
        role,
        external_names: vec![weight.external_name.clone()],
        dimensions,
        encoding,
        required: true,
    })
}

fn gguf_component_layout(
    weight: &FamilyWeight,
    component_id: WeightId,
    logical_dimensions: &[u64],
) -> Result<PhysicalWeightLayout, VNextError> {
    match &weight.source_encoding {
        FamilyWeightSourceEncoding::Dense { .. } => dense_or_reshaped_layout(
            FAMILY_ID,
            component_id,
            &weight.dimensions,
            logical_dimensions,
        ),
        FamilyWeightSourceEncoding::BlockQuantized(spec) => {
            let block_axis = logical_dimensions
                .len()
                .checked_sub(1)
                .ok_or_else(|| invalid_config("weights.dimensions", "GGUF weight has no axis"))?;
            let block_width = u64::from(spec.logical_values_per_block);
            let mut logical_blocks = logical_dimensions.to_vec();
            let innermost = logical_blocks.last_mut().unwrap();
            if !innermost.is_multiple_of(block_width) {
                return Err(invalid_config(
                    "weights.dimensions",
                    "GGUF logical tensor innermost dimension is not block aligned",
                ));
            }
            *innermost /= block_width;
            let mut physical_blocks = weight.dimensions.clone();
            *physical_blocks.last_mut().unwrap() /= block_width;
            Ok(PhysicalWeightLayout::BlockQuantized {
                blocks: contiguous_or_reshaped_binding(
                    FAMILY_ID,
                    component_id,
                    &physical_blocks,
                    &logical_blocks,
                )?,
                block_axis: u32::try_from(block_axis).map_err(|_| {
                    invalid_config("weights.dimensions", "GGUF block axis exceeds u32")
                })?,
                block_padding: PhysicalWeightPadding::Exact,
            })
        }
        FamilyWeightSourceEncoding::Gptq { .. }
        | FamilyWeightSourceEncoding::CompressedTensors { .. }
        | FamilyWeightSourceEncoding::BlockFp8 { .. } => Err(invalid_config(
            "weights.source_encoding",
            "safetensors quantized components cannot enter the GGUF schema",
        )),
    }
}
