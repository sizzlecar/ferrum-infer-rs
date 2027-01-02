//! Resolve model configuration and weight headers from safetensors and GGUF.

use super::*;

pub(super) fn load_safetensors_family_config(
    sources: &ProductionModelSourceBundle,
    archive: &SafetensorsArchive,
) -> Result<Qwen35FamilyConfig, String> {
    let hf_config = compose_safetensors_hf_config(sources)?;
    let text = Qwen35TextConfig::from_hf_config_value(&hf_config)?;
    if let Some(quantization) = &text.quantization {
        validate_safetensors_quantization_config(quantization)
            .map_err(|error| error.to_string())?;
    }

    let text_value = hf_config.get("text_config").unwrap_or(&hf_config);
    let vocab_size = required_u64(text_value, "vocab_size")?;
    let max_position_embeddings = required_u64(text_value, "max_position_embeddings")?;
    let rms_norm_epsilon = hf_rms_norm_epsilon(&hf_config)?;
    let tokenizer_config_bytes = sources
        .tokenizer_config_json()
        .ok_or_else(|| "tokenizer source missing tokenizer_config.json".to_owned())?;
    let metadata = parse_hf_model_semantic_metadata_with_tokenizer(
        &hf_config,
        tokenizer_config_bytes,
        sources
            .tokenizer_json()
            .ok_or("Qwen3.5 requires a Hugging Face tokenizer.json")?,
        sources.chat_template_jinja(),
        sources.chat_template_json(),
    )?;

    let inventory = Qwen35WeightInventory::from_names(archive.tensor_names());
    let plan = inventory.detect_prefix_and_resolve(&text)?;
    if text
        .quantization
        .as_ref()
        .and_then(Qwen35QuantizationConfig::as_fp8)
        .is_some()
    {
        inventory
            .partition_resolved_plan(&plan)?
            .require_no_unknown()?;
    }
    let mut weights = Vec::new();
    append_resolved_weights(
        &mut weights,
        &plan.global_tensors,
        None,
        text.tie_word_embeddings,
        text.quantization.as_ref(),
        archive,
    )?;
    for layer in &plan.layers {
        append_resolved_weights(
            &mut weights,
            &layer.tensors,
            Some(layer.layer_index as u32),
            text.tie_word_embeddings,
            text.quantization.as_ref(),
            archive,
        )?;
    }
    weights.sort_by(|left, right| {
        (left.layer_index, left.role.as_str(), left.expert_index).cmp(&(
            right.layer_index,
            right.role.as_str(),
            right.expert_index,
        ))
    });

    Ok(Qwen35FamilyConfig {
        hf_config,
        dense_precision: Qwen35DensePrecision::F16,
        vocab_size,
        max_position_embeddings,
        rms_norm_epsilon,
        metadata,
        recurrent_weight_abi: RecurrentWeightAbi::LogRateGrouped,
        gguf_hadamard: None,
        weight_format: match text
            .quantization
            .as_ref()
            .map(Qwen35QuantizationConfig::quant_method)
        {
            Some("gptq") => FamilyWeightFormat::SafetensorsGptqMarlin,
            Some("compressed-tensors") => FamilyWeightFormat::SafetensorsCompressedTensorsMarlin,
            Some("fp8") => FamilyWeightFormat::SafetensorsBlockFp8,
            Some(other) => {
                return Err(format!(
                    "unsupported safetensors quantization method {other:?}"
                ))
            }
            None => FamilyWeightFormat::SafetensorsDense,
        },
        weights,
    })
}

pub(super) fn compose_safetensors_hf_config(
    sources: &ProductionModelSourceBundle,
) -> Result<Value, String> {
    let mut semantic: Value = serde_json::from_slice(sources.config_json())
        .map_err(|error| format!("parse semantic config.json: {error}"))?;
    let semantic_root = semantic
        .as_object_mut()
        .ok_or_else(|| "semantic config.json root must be an object".to_owned())?;
    let semantic_quantization = semantic_root
        .get("text_config")
        .and_then(Value::as_object)
        .and_then(|text| text.get("quantization_config"))
        .or_else(|| semantic_root.get("quantization_config"))
        .filter(|value| !value.is_null())
        .cloned();
    let physical_quantization = sources
        .weight_config_json()
        .map(|bytes| {
            serde_json::from_slice::<Value>(bytes)
                .map_err(|error| format!("parse physical weight config.json: {error}"))
        })
        .transpose()?
        .as_ref()
        .and_then(|physical| {
            physical
                .get("text_config")
                .and_then(Value::as_object)
                .and_then(|text| text.get("quantization_config"))
                .or_else(|| physical.get("quantization_config"))
        })
        .filter(|value| !value.is_null())
        .cloned();

    match (semantic_quantization, physical_quantization) {
        (Some(semantic_value), Some(physical_value)) if semantic_value != physical_value => {
            return Err("semantic and physical weight quantization_config values differ".to_owned())
        }
        (None, Some(physical_value)) => {
            semantic_root.insert("quantization_config".to_owned(), physical_value);
        }
        (Some(_), Some(_)) | (Some(_), None) | (None, None) => {}
    }
    Ok(semantic)
}

pub(super) fn load_gguf_family_config(
    sources: &ProductionModelSourceBundle,
    source: &NativeGgufFile,
) -> Result<Qwen35FamilyConfig, String> {
    let hf_config: Value = serde_json::from_slice(sources.config_json())
        .map_err(|error| format!("parse semantic config.json: {error}"))?;
    let text = Qwen35TextConfig::from_hf_config_value(&hf_config)?;
    if text.quantization.is_some() {
        return Err(
            "GGUF physical quantization must not be duplicated in Hugging Face semantic metadata"
                .to_owned(),
        );
    }
    let architecture = source
        .architecture()
        .map_err(|error| format!("read GGUF architecture: {error}"))?;
    let expected_architecture = gguf_architecture(&text);
    if architecture != expected_architecture {
        return Err(format!(
            "Qwen3.5 family package requires GGUF architecture {expected_architecture:?}, got {architecture:?}"
        ));
    }

    let text_value = hf_config.get("text_config").unwrap_or(&hf_config);
    let vocab_size = required_u64(text_value, "vocab_size")?;
    let max_position_embeddings = required_u64(text_value, "max_position_embeddings")?;
    let rms_norm_epsilon = hf_rms_norm_epsilon(&hf_config)?;
    let tokenizer_config_bytes = sources
        .tokenizer_config_json()
        .ok_or_else(|| "tokenizer source missing tokenizer_config.json".to_owned())?;
    let metadata = parse_hf_model_semantic_metadata_with_tokenizer(
        &hf_config,
        tokenizer_config_bytes,
        sources
            .tokenizer_json()
            .ok_or("Qwen3.5 requires a Hugging Face tokenizer.json")?,
        sources.chat_template_jinja(),
        sources.chat_template_json(),
    )?;

    let manifest = text.weight_manifest("model.language_model")?;
    let mut weights = Vec::new();
    append_gguf_weights(
        &mut weights,
        &manifest.global_tensors,
        None,
        text.tie_word_embeddings,
        expected_architecture,
        source,
    )?;
    for layer in &manifest.layers {
        append_gguf_weights(
            &mut weights,
            &layer.tensors,
            Some(layer.layer_index as u32),
            text.tie_word_embeddings,
            expected_architecture,
            source,
        )?;
    }
    weights.sort_by(|left, right| {
        (left.layer_index, left.role.as_str(), left.expert_index).cmp(&(
            right.layer_index,
            right.role.as_str(),
            right.expert_index,
        ))
    });

    Ok(Qwen35FamilyConfig {
        hf_config,
        dense_precision: Qwen35DensePrecision::F16,
        vocab_size,
        max_position_embeddings,
        rms_norm_epsilon,
        metadata,
        recurrent_weight_abi: RecurrentWeightAbi::NegativeRateInterleaved,
        gguf_hadamard: source.hadamard().cloned(),
        weight_format: FamilyWeightFormat::GgufNative,
        weights,
    })
}

fn append_gguf_weights(
    output: &mut Vec<FamilyWeight>,
    specs: &[Qwen35WeightSpec],
    layer_index: Option<u32>,
    tied_embeddings: bool,
    architecture: &str,
    source: &NativeGgufFile,
) -> Result<(), String> {
    for spec in specs
        .iter()
        .filter(|spec| !(tied_embeddings && spec.role == "lm_head"))
    {
        let Some(external_name) = ferrum_to_gguf_with_arch(architecture, &spec.name) else {
            if spec.required {
                return Err(format!(
                    "Qwen3.5 GGUF has no typed name mapping for required role {:?} source {:?}",
                    spec.role, spec.name
                ));
            }
            continue;
        };
        let Some(info) = source.tensor_info(&external_name) else {
            if spec.required {
                return Err(format!(
                    "Qwen3.5 GGUF is missing required role {:?} tensor {external_name:?}",
                    spec.role
                ));
            }
            continue;
        };
        let dimensions = info.dimensions.clone();
        output.push(FamilyWeight {
            layer_index,
            expert_index: None,
            role: spec.role.clone(),
            external_name,
            dimensions,
            source_encoding: gguf_source_encoding(&info.encoding)?,
        });
    }
    Ok(())
}

fn gguf_source_encoding(encoding: &WeightEncoding) -> Result<FamilyWeightSourceEncoding, String> {
    match encoding {
        WeightEncoding::Dense { element_type } => Ok(FamilyWeightSourceEncoding::Dense {
            element_type: *element_type,
        }),
        WeightEncoding::BlockQuantized(spec) => {
            spec.validate().map_err(|error| error.to_string())?;
            Ok(FamilyWeightSourceEncoding::BlockQuantized(spec.clone()))
        }
        _ => Err(format!(
            "unsupported Qwen3.5 GGUF source encoding {encoding:?}"
        )),
    }
}

pub(super) fn data_type_to_element_type(dtype: DataType) -> Result<ElementType, String> {
    match dtype {
        DataType::FP16 => Ok(ElementType::F16),
        DataType::BF16 => Ok(ElementType::Bf16),
        DataType::FP32 => Ok(ElementType::F32),
        _ => Err(format!("unsupported vNext state dtype {dtype}")),
    }
}

fn append_resolved_weights(
    output: &mut Vec<FamilyWeight>,
    resolved: &[Qwen35ResolvedWeightSpec],
    layer_index: Option<u32>,
    tied_embeddings: bool,
    quantization: Option<&Qwen35QuantizationConfig>,
    weights: &SafetensorsArchive,
) -> Result<(), String> {
    for weight in resolved
        .iter()
        .filter(|weight| weight.present && !(tied_embeddings && weight.role == "lm_head"))
    {
        let source = weight.source.as_ref().ok_or_else(|| {
            format!(
                "resolved Qwen3.5 tensor {:?} has no typed source bundle",
                weight.name
            )
        })?;
        let (external_name, dimensions, source_encoding) = match source {
            Qwen35ResolvedWeightSource::Dense { values } => {
                let tensor = weights.tensor(values).map_err(|error| error.to_string())?;
                let source_element_type = tensor.element_type().ok_or_else(|| {
                    format!(
                        "resolved dense Qwen3.5 tensor {values:?} has unsupported dtype {:?}",
                        tensor.dtype()
                    )
                })?;
                if !matches!(
                    source_element_type,
                    ElementType::F16 | ElementType::Bf16 | ElementType::F32
                ) {
                    return Err(format!(
                        "resolved dense Qwen3.5 tensor {values:?} must have a floating-point source dtype, got {source_element_type:?}"
                    ));
                }
                (
                    values.clone(),
                    tensor.shape().to_vec(),
                    FamilyWeightSourceEncoding::Dense {
                        element_type: source_element_type,
                    },
                )
            }
            Qwen35ResolvedWeightSource::BlockFp8 { values, scale_inv } => {
                let recipe = quantization
                    .and_then(Qwen35QuantizationConfig::as_fp8)
                    .ok_or_else(|| {
                        format!("resolved block-FP8 tensor {values:?} has no typed FP8 recipe")
                    })?;
                let values_source =
                    family_block_fp8_tensor(weights, values, FamilyBlockFp8Dtype::F8E4m3)?;
                let scale_source =
                    family_block_fp8_tensor(weights, scale_inv, FamilyBlockFp8Dtype::Bf16)?;
                let [n, k] = values_source.dimensions.as_slice() else {
                    return Err(format!(
                        "resolved block-FP8 values {values:?} must have shape [N, K]"
                    ));
                };
                let block = recipe.weight_block_size;
                let output_block = u64::try_from(block.output_features)
                    .map_err(|_| "FP8 output block size exceeds u64".to_owned())?;
                let input_block = u64::try_from(block.input_features)
                    .map_err(|_| "FP8 input block size exceeds u64".to_owned())?;
                let expected_scale_dimensions =
                    vec![n.div_ceil(output_block), k.div_ceil(input_block)];
                if scale_source.dimensions != expected_scale_dimensions {
                    return Err(format!(
                        "block-FP8 inverse-scale {scale_inv:?} shape {:?} differs from the typed grid {:?} for values [{n}, {k}]",
                        scale_source.dimensions, expected_scale_dimensions
                    ));
                }
                (
                    values.clone(),
                    values_source.dimensions.clone(),
                    FamilyWeightSourceEncoding::BlockFp8 {
                        values: values_source,
                        scale_inv: scale_source,
                    },
                )
            }
            Qwen35ResolvedWeightSource::Gptq {
                qweight,
                scales,
                qzeros,
                g_idx,
            } => {
                let qweight_source = family_gptq_tensor(weights, qweight)?;
                let scales_source = family_gptq_tensor(weights, scales)?;
                let qzeros_source = family_gptq_tensor(weights, qzeros)?;
                let g_idx_source = g_idx
                    .as_deref()
                    .map(|name| family_gptq_tensor(weights, name))
                    .transpose()?;
                let [packed_k, n] = qweight_source.dimensions.as_slice() else {
                    return Err(format!(
                        "resolved GPTQ qweight {qweight:?} must have shape [K/8, N]"
                    ));
                };
                let k = packed_k
                    .checked_mul(8)
                    .ok_or_else(|| format!("GPTQ qweight {qweight:?} K dimension overflows"))?;
                (
                    qweight.clone(),
                    vec![*n, k],
                    FamilyWeightSourceEncoding::Gptq {
                        qweight: qweight_source,
                        scales: scales_source,
                        qzeros: qzeros_source,
                        g_idx: g_idx_source,
                    },
                )
            }
            Qwen35ResolvedWeightSource::CompressedTensors {
                weight_packed,
                weight_scale,
                weight_zero_point,
                weight_shape,
            } => {
                let packed_source = family_compressed_tensors_tensor(weights, weight_packed)?;
                let scale_source = family_compressed_tensors_tensor(weights, weight_scale)?;
                let zero_point_source =
                    family_compressed_tensors_tensor(weights, weight_zero_point)?;
                let shape_source = family_compressed_tensors_tensor(weights, weight_shape)?;
                let tensor = weights
                    .tensor(weight_shape)
                    .map_err(|error| error.to_string())?;
                if tensor.dtype() != safetensors::Dtype::I64
                    || tensor.shape() != [2]
                    || tensor.bytes().len() != 16
                {
                    return Err(format!(
                        "compressed-tensors shape metadata {weight_shape:?} must be I64[2]"
                    ));
                }
                let dimensions = tensor
                    .bytes()
                    .chunks_exact(8)
                    .map(|bytes| {
                        let value = i64::from_le_bytes([
                            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6],
                            bytes[7],
                        ]);
                        u64::try_from(value).map_err(|_| {
                            format!(
                                "compressed-tensors shape metadata {weight_shape:?} contains a non-positive extent"
                            )
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                if dimensions.contains(&0) {
                    return Err(format!(
                        "compressed-tensors shape metadata {weight_shape:?} contains a zero extent"
                    ));
                }
                (
                    weight_packed.clone(),
                    dimensions,
                    FamilyWeightSourceEncoding::CompressedTensors {
                        weight_packed: packed_source,
                        weight_scale: scale_source,
                        weight_zero_point: zero_point_source,
                        weight_shape: shape_source,
                    },
                )
            }
        };
        output.push(FamilyWeight {
            layer_index,
            expert_index: weight.expert_index,
            role: weight.role.clone(),
            external_name,
            dimensions,
            source_encoding,
        });
    }
    Ok(())
}

fn family_gptq_tensor(
    weights: &SafetensorsArchive,
    external_name: &str,
) -> Result<FamilyGptqTensor, String> {
    let tensor = weights
        .tensor(external_name)
        .map_err(|error| error.to_string())?;
    let element_type = tensor.element_type().ok_or_else(|| {
        format!(
            "resolved GPTQ tensor {external_name:?} has unsupported dtype {:?}",
            tensor.dtype()
        )
    })?;
    Ok(FamilyGptqTensor {
        external_name: external_name.to_owned(),
        dimensions: tensor.shape().to_vec(),
        element_type,
    })
}

fn family_compressed_tensors_tensor(
    weights: &SafetensorsArchive,
    external_name: &str,
) -> Result<FamilyCompressedTensorsTensor, String> {
    let tensor = weights
        .tensor(external_name)
        .map_err(|error| error.to_string())?;
    let dtype = match tensor.dtype() {
        safetensors::Dtype::I32 => FamilyCompressedTensorsDtype::I32,
        safetensors::Dtype::I64 => FamilyCompressedTensorsDtype::I64,
        safetensors::Dtype::F16 => FamilyCompressedTensorsDtype::F16,
        safetensors::Dtype::BF16 => FamilyCompressedTensorsDtype::Bf16,
        other => {
            return Err(format!(
            "resolved compressed-tensors tensor {external_name:?} has unsupported dtype {other:?}"
        ))
        }
    };
    Ok(FamilyCompressedTensorsTensor {
        external_name: external_name.to_owned(),
        dimensions: tensor.shape().to_vec(),
        dtype,
    })
}

fn family_block_fp8_tensor(
    weights: &SafetensorsArchive,
    external_name: &str,
    expected_dtype: FamilyBlockFp8Dtype,
) -> Result<FamilyBlockFp8Tensor, String> {
    let tensor = weights
        .tensor(external_name)
        .map_err(|error| error.to_string())?;
    let dtype = match tensor.dtype() {
        safetensors::Dtype::F8_E4M3 => FamilyBlockFp8Dtype::F8E4m3,
        safetensors::Dtype::BF16 => FamilyBlockFp8Dtype::Bf16,
        other => {
            return Err(format!(
                "resolved block-FP8 tensor {external_name:?} has unsupported dtype {other:?}"
            ))
        }
    };
    if dtype != expected_dtype {
        return Err(format!(
            "resolved block-FP8 tensor {external_name:?} has dtype {dtype:?}, expected {expected_dtype:?}"
        ));
    }
    Ok(FamilyBlockFp8Tensor {
        external_name: external_name.to_owned(),
        dimensions: tensor.shape().to_vec(),
        dtype,
    })
}
