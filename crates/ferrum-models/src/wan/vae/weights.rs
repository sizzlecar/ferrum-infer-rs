use super::{checkpoint::inventory, invalid, WanVaeCheckpoint, WanVaeConfig, WanVaeFamily};
use ferrum_quantization::SafetensorsArchive;
use ferrum_runtime::*;
use std::collections::BTreeMap;

pub(super) fn value(name: &str) -> Result<ProgramValueId, VNextError> {
    ProgramValueId::new(format!("value.wan.vae.weight.{name}"))
}
pub(super) fn schema(c: &WanVaeConfig) -> Result<WeightSchema, VNextError> {
    let mut tensors = Vec::new();
    let mut components = Vec::new();
    for weight in inventory(c.direction) {
        if c.frames == 1 && weight.time_resampler {
            continue;
        }
        let dims = match weight.shape.as_slice() {
            &[o, i, t, y, x] => vec![o, if c.frames == 1 { i } else { i * t }, y, x],
            _ => weight.shape,
        };
        let component_id = WeightId::new(format!("weight.component.wan.vae.{}", weight.name))?;
        tensors.push(WeightTensorSpec {
            id: WeightId::new(format!("weight.wan.vae.{}", weight.name))?,
            dimensions: dims.clone(),
            logical_element_type: ElementType::Bf16,
            physical_layout: PhysicalWeightLayout::Dense {
                component_id: component_id.clone(),
            },
            required: true,
        });
        components.push(WeightComponentSpec {
            id: component_id,
            role: WeightComponentRole::Values,
            external_names: vec![weight.name],
            dimensions: dims,
            encoding: WeightEncoding::Dense {
                element_type: ElementType::Bf16,
            },
            required: true,
        });
    }
    let result = WeightSchema {
        format_id: WeightFormatId::new("weight-format.safetensors.dense")?,
        layout_id: WeightLayoutId::new(if c.frames == 1 {
            "weight-layout.wan.vae.bf16.causal_last_tap"
        } else {
            "weight-layout.wan.vae.bf16.causal_all_taps"
        })?,
        version: ContractVersion::new(1, 0),
        components,
        tensors,
    };
    result.validate(&ModelFamilyId::new(WanVaeFamily::FAMILY_ID)?)?;
    Ok(result)
}

pub struct WanVaeWeightSource<'a> {
    archive: &'a SafetensorsArchive,
    host: &'a HostMemoryAccount,
    components: BTreeMap<String, WeightComponentSpec>,
    first_frame: bool,
}

impl WanVaeCheckpoint<'_> {
    pub fn weight_source<'a>(
        &'a self,
        config: &WanVaeConfig,
        host: &'a HostMemoryAccount,
    ) -> Result<WanVaeWeightSource<'a>, VNextError> {
        config.validate()?;
        Ok(WanVaeWeightSource {
            archive: self.archive,
            host,
            first_frame: config.frames == 1,
            components: schema(config)?
                .components
                .into_iter()
                .map(|c| (c.external_names[0].clone(), c))
                .collect(),
        })
    }
}

impl WeightComponentSource for WanVaeWeightSource<'_> {
    fn component<'s>(
        &'s self,
        c: &WeightComponentSpec,
    ) -> Result<WeightComponentPayload<'s>, VNextError> {
        let [name] = c.external_names.as_slice() else {
            return Err(invalid("expected one Wan VAE tensor"));
        };
        if self.components.get(name) != Some(c) {
            return Err(invalid("component differs from the checked Wan VAE schema"));
        }
        let raw = self.archive.tensor(name).map_err(invalid)?;
        if let &[_, _, t, y, x] = raw.shape() {
            if self.first_frame && t > 1 {
                // Comfy CausalConv3d's single-frame fast path slices the last
                // temporal tap of each original (output,input) kernel.
                let plane = (y * x * 2) as usize;
                let kernel = t as usize * plane;
                let mut backing = self
                    .host
                    .allocate_zeroed(
                        HostMemoryClass::WeightBacking,
                        raw.bytes().len() / t as usize,
                    )
                    .map_err(invalid)?;
                for (source, dest) in raw
                    .bytes()
                    .chunks_exact(kernel)
                    .zip(backing.as_mut().chunks_exact_mut(plane))
                {
                    dest.copy_from_slice(&source[kernel - plane..]);
                }
                return WeightComponentPayload::from_managed_host(
                    c,
                    vec![name.clone()],
                    vec![raw.source_file().into()],
                    c.dimensions.clone(),
                    ElementType::Bf16,
                    backing.freeze(),
                );
            }
        }
        WeightComponentPayload::new(
            c,
            name,
            raw.source_file(),
            c.dimensions.clone(),
            ElementType::Bf16,
            raw.bytes(),
        )?
        .with_retained_host_memory(raw.retained_host_memory().clone())
    }
}
