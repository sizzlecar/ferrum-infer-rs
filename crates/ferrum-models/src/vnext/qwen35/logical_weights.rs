//! Logical weight lookups, identifiers and packed tensor dimensions.

use super::*;

fn layer_weights(
    config: &Qwen35FamilyConfig,
    layer_index: u32,
    mlp: bool,
) -> impl Iterator<Item = &FamilyWeight> {
    config.weights.iter().filter(move |weight| {
        weight.layer_index == Some(layer_index)
            && (weight.role == "post_attention_layernorm" || weight.role.starts_with("mlp_")) == mlp
    })
}

pub(super) fn required_weight<'a>(
    config: &'a Qwen35FamilyConfig,
    layer_index: Option<u32>,
    role: &str,
) -> Result<&'a FamilyWeight, VNextError> {
    config
        .weights
        .iter()
        .find(|weight| weight.layer_index == layer_index && weight.role == role)
        .ok_or_else(|| invalid_config("weights", format!("missing role {role:?}")))
}

pub(super) fn required_expert_weights<'a>(
    config: &'a Qwen35FamilyConfig,
    layer_index: u32,
    role: &str,
    expert_count: usize,
) -> Result<Vec<&'a FamilyWeight>, VNextError> {
    let mut weights = config
        .weights
        .iter()
        .filter(|weight| weight.layer_index == Some(layer_index) && weight.role == role)
        .collect::<Vec<_>>();
    weights.sort_by_key(|weight| weight.expert_index);
    if weights.len() != expert_count
        || weights
            .iter()
            .enumerate()
            .any(|(expert, weight)| weight.expert_index != u32::try_from(expert).ok())
    {
        return Err(invalid_config(
            "weights",
            format!(
                "layer {layer_index} role {role:?} must contain exactly experts 0..{expert_count} in numeric order"
            ),
        ));
    }
    Ok(weights)
}

pub(super) fn is_moe_source_role(role: &str) -> bool {
    role.starts_with("moe_")
}

pub(super) fn moe_logical_dimensions(
    text: &Qwen35TextConfig,
    role: &str,
) -> Result<Vec<u64>, VNextError> {
    let moe = text.moe.as_ref().ok_or_else(|| {
        invalid_config(
            "hf_config.text_config.model_type",
            "MoE logical weight requested for a dense configuration",
        )
    })?;
    let hidden = text.hidden_size as u64;
    let experts = moe.num_experts as u64;
    let routed = moe.moe_intermediate_size as u64;
    let shared = moe.shared_expert_intermediate_size as u64;
    match role {
        MOE_ROUTER_ROLE => Ok(vec![experts, hidden]),
        MOE_ROUTED_GATE_UP_ROLE => Ok(vec![experts, 2, routed, hidden]),
        MOE_ROUTED_DOWN_ROLE => Ok(vec![experts, hidden, routed]),
        MOE_SHARED_GATE_ROLE => Ok(vec![1, hidden]),
        MOE_SHARED_GATE_UP_ROLE => Ok(vec![2, shared, hidden]),
        MOE_SHARED_DOWN_ROLE => Ok(vec![hidden, shared]),
        _ => Err(invalid_config(
            "weights.role",
            format!("unknown Qwen3.5 MoE logical weight role {role:?}"),
        )),
    }
}

pub(super) fn moe_weight_references(
    text: &Qwen35TextConfig,
    layer_index: u32,
) -> Result<Vec<WeightReference>, VNextError> {
    [
        MOE_ROUTER_ROLE,
        MOE_ROUTED_GATE_UP_ROLE,
        MOE_ROUTED_DOWN_ROLE,
        MOE_SHARED_GATE_ROLE,
        MOE_SHARED_GATE_UP_ROLE,
        MOE_SHARED_DOWN_ROLE,
    ]
    .into_iter()
    .map(|role| {
        Ok(WeightReference {
            weight_id: moe_weight_id(layer_index, role)?,
            value_id: moe_weight_value_id(layer_index, role)?,
            tensor: tensor_spec(
                moe_logical_dimensions(text, role)?,
                DENSE_MATERIALIZED_ELEMENT_TYPE,
            ),
        })
    })
    .collect()
}

pub(super) fn moe_weight_id(layer_index: u32, role: &str) -> Result<WeightId, VNextError> {
    WeightId::new(scoped_weight_key(Some(layer_index), role, "weight"))
}

pub(super) fn moe_component_id(layer_index: u32, role: &str) -> Result<WeightId, VNextError> {
    WeightId::new(scoped_weight_key(Some(layer_index), role, "component"))
}

pub(super) fn moe_weight_value_id(
    layer_index: u32,
    role: &str,
) -> Result<ProgramValueId, VNextError> {
    ProgramValueId::new(scoped_weight_key(Some(layer_index), role, "value.weight"))
}

pub(super) fn materialized_element_type(role: &str) -> ElementType {
    Qwen35DensePrecision::F16.materialized_element_type(role)
}

pub(super) fn logical_weight_dimensions(weight: &FamilyWeight) -> Result<Vec<u64>, VNextError> {
    if weight.role != "linear_attn_conv" {
        return Ok(weight.dimensions.clone());
    }
    match weight.dimensions.as_slice() {
        [channels, kernel] => Ok(vec![*channels, *kernel]),
        [channels, 1, kernel] => Ok(vec![*channels, *kernel]),
        dimensions => Err(invalid_config(
            "weights.dimensions",
            format!(
                "linear attention convolution weight must be [channels, kernel] or [channels, 1, kernel], got {dimensions:?}"
            ),
        )),
    }
}

pub(super) fn dense_weight_encoding(role: &str) -> Result<WeightEncoding, VNextError> {
    dense_weight_encoding_with_precision(role, Qwen35DensePrecision::F16)
}

pub(super) fn dense_weight_encoding_with_precision(
    role: &str,
    precision: Qwen35DensePrecision,
) -> Result<WeightEncoding, VNextError> {
    let element_type = precision.materialized_element_type(role);
    if matches!(
        role,
        "final_norm"
            | "input_layernorm"
            | "post_attention_layernorm"
            | "self_attn_q_norm"
            | "self_attn_k_norm"
    ) {
        return Ok(WeightEncoding::DenseAffine {
            element_type,
            scale: CanonicalRational::new(1, 1)?,
            bias: CanonicalRational::new(1, 1)?,
        });
    }
    Ok(WeightEncoding::Dense { element_type })
}

fn weight_key(weight: &FamilyWeight, prefix: &str) -> String {
    let key = scoped_weight_key(weight.layer_index, &weight.role, prefix);
    match weight.expert_index {
        Some(expert) => format!("{key}.expert.{expert}"),
        None => key,
    }
}

fn scoped_weight_key(layer_index: Option<u32>, role: &str, prefix: &str) -> String {
    match layer_index {
        Some(layer) => format!("{prefix}.layer.{layer}.{role}"),
        None => format!("{prefix}.global.{role}"),
    }
}

pub(super) fn packed_gate_up_dimensions(
    gate: &FamilyWeight,
    up: &FamilyWeight,
) -> Result<Vec<u64>, VNextError> {
    if gate.role != "mlp_gate"
        || up.role != "mlp_up"
        || gate.layer_index != up.layer_index
        || gate.dimensions != up.dimensions
        || gate.dimensions.len() != 2
    {
        return Err(invalid_config(
            "weights.mlp_gate_up",
            "gate/up sources must be same-layer matrices with identical shapes",
        ));
    }
    Ok(vec![2, gate.dimensions[0], gate.dimensions[1]])
}

pub(super) fn packed_gate_up_weight_id(layer_index: u32) -> Result<WeightId, VNextError> {
    WeightId::new(scoped_weight_key(
        Some(layer_index),
        PACKED_GATE_UP_ROLE,
        "weight",
    ))
}

pub(super) fn packed_gate_up_component_id(layer_index: u32) -> Result<WeightId, VNextError> {
    WeightId::new(scoped_weight_key(
        Some(layer_index),
        PACKED_GATE_UP_ROLE,
        "component",
    ))
}

pub(super) fn packed_gate_up_value_id(layer_index: u32) -> Result<ProgramValueId, VNextError> {
    ProgramValueId::new(scoped_weight_key(
        Some(layer_index),
        PACKED_GATE_UP_ROLE,
        "value.weight",
    ))
}

pub(super) fn packed_linear_attention_dimensions(
    sources: [&FamilyWeight; 4],
) -> Result<Vec<u64>, VNextError> {
    let expected_roles = [
        "linear_attn_qkv",
        "linear_attn_z",
        "linear_attn_b",
        "linear_attn_a",
    ];
    let layer_index = sources[0].layer_index;
    let mut hidden_size = None;
    let mut output_features = 0_u64;
    for (source, expected_role) in sources.into_iter().zip(expected_roles) {
        let [rows, hidden] = source.dimensions.as_slice() else {
            return Err(invalid_config(
                "weights.linear_attn_projection",
                "linear-attention projection sources must be matrices",
            ));
        };
        if source.role != expected_role
            || source.layer_index != layer_index
            || source.expert_index.is_some()
            || hidden_size.is_some_and(|expected| expected != *hidden)
        {
            return Err(invalid_config(
                "weights.linear_attn_projection",
                "linear-attention projection sources have incompatible roles, layers, or input widths",
            ));
        }
        hidden_size = Some(*hidden);
        output_features = output_features.checked_add(*rows).ok_or_else(|| {
            invalid_config(
                "weights.linear_attn_projection",
                "packed projection output width overflows",
            )
        })?;
    }
    Ok(vec![
        output_features,
        hidden_size.expect("four validated projection sources have a hidden width"),
    ])
}

pub(super) fn packed_linear_attention_weight_id(
    layer_index: u32,
    role: &str,
) -> Result<WeightId, VNextError> {
    WeightId::new(scoped_weight_key(Some(layer_index), role, "weight"))
}

pub(super) fn packed_linear_attention_component_id(
    layer_index: u32,
    role: &str,
) -> Result<WeightId, VNextError> {
    WeightId::new(scoped_weight_key(Some(layer_index), role, "component"))
}

pub(super) fn packed_linear_attention_value_id(
    layer_index: u32,
    role: &str,
) -> Result<ProgramValueId, VNextError> {
    ProgramValueId::new(scoped_weight_key(Some(layer_index), role, "value.weight"))
}

pub(super) fn weight_id(weight: &FamilyWeight) -> Result<WeightId, VNextError> {
    WeightId::new(weight_key(weight, "weight"))
}

pub(super) fn component_id(weight: &FamilyWeight) -> Result<WeightId, VNextError> {
    WeightId::new(weight_key(weight, "component"))
}

pub(super) fn weight_value_id(weight: &FamilyWeight) -> Result<ProgramValueId, VNextError> {
    ProgramValueId::new(weight_key(weight, "value.weight"))
}
