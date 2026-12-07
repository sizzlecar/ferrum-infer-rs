//! Materialize the declared mixed checkpoint components. Routed matrices keep
//! their packed representation; group-32 MXFP8 projection weights are decoded
//! at import and the operation separately rounds its activation groups.
use ferrum_quantization::SafetensorsArchive;
use ferrum_runtime::{
    ElementType, VNextError, WeightComponentPayload, WeightComponentSource, WeightComponentSpec,
    WeightEncoding,
};
use safetensors::Dtype;
use std::sync::Arc;

mod mxfp8;

pub struct Qwen4WeightSource {
    archive: Arc<SafetensorsArchive>,
}

impl Qwen4WeightSource {
    pub fn new(archive: Arc<SafetensorsArchive>) -> Self {
        Self { archive }
    }
}

impl WeightComponentSource for Qwen4WeightSource {
    fn component<'s>(
        &'s self,
        component: &WeightComponentSpec,
    ) -> Result<WeightComponentPayload<'s>, VNextError> {
        if component.encoding
            == (WeightEncoding::Dense {
                element_type: ElementType::Bf16,
            })
            && component
                .external_names
                .iter()
                .any(|name| name.ends_with(".weight_scale"))
        {
            return self.mxfp8_projection(component);
        }
        if let [name] = component.external_names.as_slice() {
            let is_mxfp8_values = matches!(&component.encoding, WeightEncoding::Quantized(spec)
                if spec.format_id.as_str() == "quantization.mxfp8.e4m3.ue8m0.group32");
            let is_scale = component.role == ferrum_runtime::WeightComponentRole::Scales
                && component.encoding
                    == (WeightEncoding::Dense {
                        element_type: ElementType::U8,
                    });
            if is_mxfp8_values || is_scale {
                let tensor =
                    self.archive
                        .tensor(name)
                        .map_err(|e| VNextError::InvalidExecutionPlan {
                            reason: e.to_string(),
                        })?;
                if is_mxfp8_values && tensor.dtype() != Dtype::F8_E4M3 {
                    return Err(VNextError::InvalidExecutionPlan {
                        reason: format!("{name} requires E4M3 values"),
                    });
                }
                // Routed NVFP4 scales are E4M3; their existing stacking adapter remains authoritative.
                if is_mxfp8_values || tensor.dtype() == Dtype::U8 {
                    return WeightComponentPayload::from_ordered_sources(
                        component,
                        vec![name.clone()],
                        vec![tensor.source_file().to_owned()],
                        tensor.shape().to_vec(),
                        ElementType::U8,
                        tensor.bytes(),
                    );
                }
            }
        }
        let scale_stack = component.encoding
            == (WeightEncoding::Dense {
                element_type: ElementType::U8,
            })
            && component
                .external_names
                .first()
                .is_some_and(|name| name.ends_with(".weight_scale"));
        if !scale_stack {
            let payload = self.archive.component(component)?;
            // ModelOpt stores one global factor per expert. A zero input
            // factor makes activation quantization divide by zero on device.
            if payload.element_type() == ElementType::F32
                && component.external_names.first().is_some_and(|name| {
                    name.ends_with(".input_scale") || name.ends_with(".weight_scale_2")
                })
            {
                for (name, bytes) in component
                    .external_names
                    .iter()
                    .zip(payload.bytes().chunks_exact(4))
                {
                    let scale = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                    if !scale.is_finite() || scale <= 0.0 {
                        return Err(VNextError::InvalidExecutionPlan {
                            reason: format!("NVFP4 global scale `{name}` must be finite and positive; found {scale}"),
                        });
                    }
                }
            }
            return Ok(payload);
        }
        let invalid = |reason: &str| VNextError::InvalidExecutionPlan {
            reason: format!("{}: {reason}", component.id),
        };
        let [experts, rows, groups] = component.dimensions.as_slice() else {
            return Err(invalid("expected expert x row x group E4M3 stack"));
        };
        if *experts != component.external_names.len() as u64 {
            return Err(invalid("expert scale source count differs from stack"));
        }
        let size = usize::try_from(component.physical_bytes()?)
            .map_err(|_| invalid("scale stack exceeds host address space"))?;
        let mut bytes = Vec::with_capacity(size);
        let mut files = Vec::with_capacity(component.external_names.len());
        for name in &component.external_names {
            let tensor = self
                .archive
                .tensor(name)
                .map_err(|e| invalid(&e.to_string()))?;
            if tensor.dtype() != Dtype::F8_E4M3 || tensor.shape() != [*rows, *groups] {
                return Err(invalid(&format!(
                    "{name}: expected linear-order E4M3 [{rows},{groups}]"
                )));
            }
            bytes.extend_from_slice(tensor.bytes());
            files.push(tensor.source_file().to_owned());
        }
        WeightComponentPayload::from_ordered_sources(
            component,
            component.external_names.clone(),
            files,
            component.dimensions.clone(),
            ElementType::U8,
            bytes,
        )
    }
}

#[cfg(test)]
mod tests;
