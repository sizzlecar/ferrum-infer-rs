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
        let scale_stack = component.encoding
            == (WeightEncoding::Dense {
                element_type: ElementType::U8,
            })
            && component
                .external_names
                .first()
                .is_some_and(|name| name.ends_with(".weight_scale"));
        if !scale_stack {
            return self.archive.component(component);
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
