use super::{checkpoint::*, invalid, Architecture, ClipVisionCheckpoint, ClipVisionFamily};
use ferrum_quantization::{
    ArchiveTensor, ManagedDenseArchiveSource, SafetensorsArchive, TensorArchive,
};
use ferrum_runtime::*;
use std::collections::BTreeMap;

fn matrix_shape(w: &StoredTensor, a: Architecture) -> Vec<u64> {
    match w.name.as_str() {
        PATCH => vec![a.hidden as u64, (3 * a.patch * a.patch) as u64],
        CLASS => vec![1, a.hidden as u64],
        _ => w.shape.clone(),
    }
}
pub(super) fn weight_value(name: &str) -> Result<ProgramValueId, VNextError> {
    ProgramValueId::new(format!("value.clip_vision.weight.{name}"))
}
pub(super) fn schema(a: Architecture) -> Result<WeightSchema, VNextError> {
    let mut components = Vec::new();
    let mut tensors = Vec::new();
    for w in inventory(a).into_iter().filter(|w| w.used) {
        let shape = matrix_shape(&w, a);
        let component_id = WeightId::new(format!("weight.component.clip_vision.{}", w.name))?;
        tensors.push(WeightTensorSpec {
            id: WeightId::new(format!("weight.clip_vision.{}", w.name))?,
            dimensions: shape.clone(),
            logical_element_type: ElementType::F32,
            physical_layout: PhysicalWeightLayout::Dense {
                component_id: component_id.clone(),
            },
            required: true,
        });
        components.push(WeightComponentSpec {
            id: component_id,
            role: WeightComponentRole::Values,
            external_names: vec![w.name],
            dimensions: shape,
            encoding: WeightEncoding::Dense {
                element_type: ElementType::F32,
            },
            required: true,
        });
    }
    let schema = WeightSchema {
        format_id: WeightFormatId::new("weight-format.safetensors.dense")?,
        layout_id: WeightLayoutId::new("weight-layout.clip_vision.h14.f16_to_f32")?,
        version: ContractVersion::new(1, 0),
        components,
        tensors,
    };
    schema.validate(&ModelFamilyId::new(ClipVisionFamily::FAMILY_ID)?)?;
    Ok(schema)
}

/// A matrix view of checked archive bytes. The patch kernel's C,H,W axes
/// flatten in their original contiguous order; the CLS vector gains one row.
/// The original mmap owner survives both views.
struct MatrixArchive<'a> {
    original: &'a SafetensorsArchive,
    components: BTreeMap<String, WeightComponentSpec>,
}
impl TensorArchive for MatrixArchive<'_> {
    fn tensor(&self, name: &str) -> ferrum_types::Result<ArchiveTensor<'_>> {
        let spec = self.components.get(name).ok_or_else(|| {
            ferrum_types::FerrumError::model(format!("unknown CLIP encoder weight {name}"))
        })?;
        let raw = self.original.tensor(name)?;
        ArchiveTensor::new(
            raw.external_name(),
            raw.source_file(),
            &spec.dimensions,
            WeightEncoding::Dense {
                element_type: ElementType::F16,
            },
            raw.retained_host_memory().clone(),
        )
    }
    fn tensor_names(&self) -> Box<dyn Iterator<Item = &str> + '_> {
        Box::new(self.components.keys().map(String::as_str))
    }
    fn tensor_count(&self) -> usize {
        self.components.len()
    }
}
impl WeightComponentSource for MatrixArchive<'_> {
    fn component<'s>(
        &'s self,
        c: &WeightComponentSpec,
    ) -> Result<WeightComponentPayload<'s>, VNextError> {
        let [name] = c.external_names.as_slice() else {
            return Err(invalid("CLIP weights require one external tensor"));
        };
        let spec = self
            .components
            .get(name)
            .ok_or_else(|| invalid("unknown CLIP encoder weight"))?;
        if c.id != spec.id
            || c.dimensions != spec.dimensions
            || c.encoding
                != (WeightEncoding::Dense {
                    element_type: ElementType::F16,
                })
        {
            return Err(invalid(
                "raw CLIP matrix view requires its declared F16 tensor",
            ));
        }
        let raw = self.original.tensor(name).map_err(invalid)?;
        WeightComponentPayload::new(
            c,
            name,
            raw.source_file(),
            c.dimensions.clone(),
            ElementType::F16,
            raw.bytes(),
        )?
        .with_retained_host_memory(raw.retained_host_memory().clone())
    }
}

pub struct ClipVisionWeightSource<'a> {
    views: MatrixArchive<'a>,
    host: &'a HostMemoryAccount,
}
impl<'a> ClipVisionCheckpoint<'a> {
    pub fn weight_source<'s>(
        &'s self,
        host: &'s HostMemoryAccount,
    ) -> Result<ClipVisionWeightSource<'s>, VNextError> {
        let components = schema(self.architecture)?
            .components
            .into_iter()
            .map(|w| (w.external_names[0].clone(), w))
            .collect();
        Ok(ClipVisionWeightSource {
            views: MatrixArchive {
                original: self.archive,
                components,
            },
            host,
        })
    }
}
impl WeightComponentSource for ClipVisionWeightSource<'_> {
    fn component<'s>(
        &'s self,
        c: &WeightComponentSpec,
    ) -> Result<WeightComponentPayload<'s>, VNextError> {
        let [name] = c.external_names.as_slice() else {
            return Err(invalid("CLIP weights require one external tensor"));
        };
        if self.views.components.get(name) != Some(c) {
            return Err(invalid(
                "CLIP weight component differs from its validated schema",
            ));
        }
        ManagedDenseArchiveSource::new(&self.views, self.host).into_component(c)
    }
}
