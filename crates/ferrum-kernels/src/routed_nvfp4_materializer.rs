//! Single-copy execution layout for routed NVFP4 projections. The checkpoint
//! stays row-major. Installation permutes bytes into the native MMA A packets.
use ferrum_runtime::*;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

const EXPERT_ID: &str = "weight-materializer.cuda.routed-nvfp4-mma16x64";
pub(crate) const CAPABILITY: &str = "capability.weight-materializer.cuda.routed-nvfp4-mma16x64";

fn invalid(reason: impl Into<String>) -> VNextError {
    VNextError::InvalidExecutionPlan {
        reason: reason.into(),
    }
}

fn fragment_port(index: usize) -> Option<Nvfp4MmaFragment> {
    match index {
        2 | 6 | 10 => Some(Nvfp4MmaFragment::Values),
        3 | 7 | 11 => Some(Nvfp4MmaFragment::GroupScales),
        _ => None,
    }
}

fn plan(family: &PreparedModelFamily) -> Result<Option<WeightSchema>, VNextError> {
    let program = family.program();
    if !program
        .blocks()
        .iter()
        .flat_map(|block| &block.nodes)
        .any(|node| node.operation_id.as_str() == ROUTED_SHARED_NVFP4_MOE_BF16_OPERATION_ID)
    {
        return Ok(None);
    }
    let schema = family.stored_weight_schema()?;
    let refs = program
        .weights()
        .iter()
        .map(|r| (&r.value_id, &r.weight_id))
        .collect::<BTreeMap<_, _>>();
    let mut uses = BTreeMap::new();
    for node in program.blocks().iter().flat_map(|block| &block.nodes) {
        let routed = node.operation_id.as_str() == ROUTED_SHARED_NVFP4_MOE_BF16_OPERATION_ID;
        for (port, input) in node.inputs.iter().enumerate() {
            let kind = routed.then(|| fragment_port(port)).flatten();
            let Some(&weight) = refs.get(input) else {
                if kind.is_some() {
                    return Ok(None);
                }
                continue;
            };
            if uses
                .insert(weight, kind)
                .is_some_and(|previous| previous != kind)
            {
                return Ok(None);
            }
        }
    }
    let mut result = schema.clone();
    let mut components = result
        .components
        .iter_mut()
        .map(|c| (c.id.clone(), c))
        .collect::<BTreeMap<_, _>>();
    let mut packed = BTreeSet::new();
    for tensor in &mut result.tensors {
        let Some(&Some(fragment)) = uses.get(&tensor.id) else {
            continue;
        };
        let PhysicalWeightLayout::Dense { component_id } = &tensor.physical_layout else {
            return Ok(None);
        };
        let Some(component) = components.get_mut(component_id) else {
            return Ok(None);
        };
        let Some(dimensions) = fragment.packet_dimensions(&tensor.dimensions) else {
            return Ok(None);
        };
        if tensor.dimensions[0] > 256
            || tensor.dimensions[1] % 64 != 0
            || component.dimensions != tensor.dimensions
            || component.physical_element_type() != ElementType::U8
            || !packed.insert(component.id.clone())
        {
            return Ok(None);
        }
        component.dimensions = dimensions;
        tensor.physical_layout = PhysicalWeightLayout::Stored {
            component: PhysicalWeightComponentBinding {
                component_id: component.id.clone(),
                storage: PhysicalStorageLayout::Nvfp4Mma16x64 { fragment },
            },
        };
    }
    if packed.is_empty() {
        return Ok(None);
    }
    // Preserve other consumers of shared physical components as row-major.
    for tensor in &schema.tensors {
        if uses.get(&tensor.id).is_some_and(|role| role.is_some()) {
            continue;
        }
        if schema
            .physical_component_refs(&tensor.id)?
            .iter()
            .any(|c| packed.contains(&c.id))
        {
            return Ok(None);
        }
    }
    result.layout_id = WeightLayoutId::new("weight-layout.cuda.routed-nvfp4-mma16x64")?;
    result.validate(program.family_id())?;
    Ok(Some(result))
}

pub(crate) fn eligible(family: &PreparedModelFamily) -> Result<bool, VNextError> {
    Ok(plan(family)?.is_some())
}

/// These two physical transforms consume disjoint operation ports. An
/// immutable materializer describes exactly which transforms a plan installs.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum NativeLayout {
    Experts,
    GatedDelta,
    Both,
}

impl NativeLayout {
    pub(crate) fn for_features(experts: bool, gdn: bool) -> Option<Self> {
        match (experts, gdn) {
            (true, true) => Some(Self::Both),
            (true, false) => Some(Self::Experts),
            (false, true) => Some(Self::GatedDelta),
            (false, false) => None,
        }
    }
    pub(crate) fn id(self) -> &'static str {
        match self {
            Self::Experts => EXPERT_ID,
            Self::GatedDelta => "weight-materializer.cuda.gdn-mxfp8",
            Self::Both => "weight-materializer.cuda.routed-nvfp4-gdn-mxfp8",
        }
    }
    fn schema(self, family: &PreparedModelFamily) -> Result<WeightSchema, VNextError> {
        let mut schema = if self == Self::GatedDelta {
            family.stored_weight_schema()?.clone()
        } else {
            plan(family)?
                .ok_or_else(|| invalid("model does not support the native expert layout"))?
        };
        if self != Self::Experts {
            if !crate::mxfp8_materializer::apply_schema(family, &mut schema)? {
                return Err(invalid("model does not define MXFP8 GDN output weights"));
            }
            schema.layout_id = WeightLayoutId::new(if self == Self::Both {
                "weight-layout.cuda.routed-nvfp4-gdn-mxfp8"
            } else {
                "weight-layout.cuda.gdn-mxfp8"
            })?;
            schema.normalize();
            schema.validate(family.program().family_id())?;
        }
        Ok(schema)
    }
    pub(crate) fn materializer(self) -> Result<Box<dyn WeightMaterializer>, VNextError> {
        let mut hash = Sha256::new();
        hash.update(include_bytes!("routed_nvfp4_materializer.rs"));
        hash.update(include_bytes!("mxfp8_materializer.rs"));
        hash.update(include_bytes!("mxfp8_materializer/qkvzba.rs"));
        hash.update(self.id());
        let mut caps = BTreeSet::new();
        if self != Self::GatedDelta {
            caps.insert(CapabilityId::new(CAPABILITY)?);
        }
        if self != Self::Experts {
            caps.insert(CapabilityId::new(GDN_CAPABILITY)?);
        }
        let descriptor = WeightMaterializerDescriptor::new(
            WeightMaterializerId::new(self.id())?,
            ContractVersion::new(1, 0),
            format!("{:x}", hash.finalize()),
            WeightMaterializationFidelity::Exact,
            caps,
        )?;
        Ok(Box::new(Materializer {
            layout: self,
            descriptor,
        }))
    }
}

pub(crate) const GDN_CAPABILITY: &str = "capability.weight-materializer.cuda.gdn-mxfp8";
struct Materializer {
    layout: NativeLayout,
    descriptor: WeightMaterializerDescriptor,
}

fn convert<'a>(
    source: &'a dyn WeightComponentSource,
    sources: &[&WeightComponentSpec],
    output: &WeightComponentSpec,
    host: Option<&HostMemoryAccount>,
) -> Result<WeightComponentPayload<'a>, VNextError> {
    let &[input] = sources else {
        return Err(invalid("expected one NVFP4 source stack"));
    };
    if input == output {
        return source.component(input);
    }
    if crate::mxfp8_materializer::is_gdn_component(input, output) {
        return crate::mxfp8_materializer::convert(source, sources, output);
    }
    let input_bytes = source.component(input)?;
    let kind = [Nvfp4MmaFragment::Values, Nvfp4MmaFragment::GroupScales]
        .into_iter()
        .find(|kind| kind.packet_dimensions(&input.dimensions).as_ref() == Some(&output.dimensions))
        .ok_or_else(|| invalid("invalid source-to-fragment dimensions"))?;
    if input.id != output.id
        || input.encoding
            != (WeightEncoding::Dense {
                element_type: ElementType::U8,
            })
        || input.encoding != output.encoding
        || input.external_names != output.external_names
    {
        return Err(invalid(
            "NVFP4 physical conversion changed the component identity",
        ));
    }
    let sources = input_bytes.external_names().to_vec();
    let files = input_bytes.source_files().to_vec();
    let data = input_bytes.bytes();
    let row_bytes = usize::try_from(input.dimensions[2])
        .map_err(|_| invalid("NVFP4 row width exceeds usize"))?;
    if let Some(host) = host {
        let mut dest = host
            .allocate_zeroed(HostMemoryClass::WeightBacking, data.len())
            .map_err(|e| invalid(e.to_string()))?;
        repack(kind, data, dest.as_mut(), row_bytes);
        WeightComponentPayload::from_managed_host(
            output,
            sources,
            files,
            output.dimensions.clone(),
            ElementType::U8,
            dest.freeze(),
        )
    } else {
        let mut dest = vec![0; data.len()];
        repack(kind, data, &mut dest, row_bytes);
        WeightComponentPayload::from_ordered_sources(
            output,
            sources,
            files,
            output.dimensions.clone(),
            ElementType::U8,
            dest,
        )
    }
}

fn repack(kind: Nvfp4MmaFragment, source: &[u8], output: &mut [u8], stride: usize) {
    for (rows, dest) in source
        .chunks_exact(16 * stride)
        .zip(output.chunks_exact_mut(16 * stride))
    {
        match kind {
            Nvfp4MmaFragment::Values => {
                for (k, tile) in dest.chunks_exact_mut(512).enumerate() {
                    for (lane, packet) in tile.chunks_exact_mut(16).enumerate() {
                        let base = (lane / 4) * stride + k * 32 + (lane % 4) * 4;
                        for (out, off) in
                            packet
                                .chunks_exact_mut(4)
                                .zip([0, 8 * stride, 16, 8 * stride + 16])
                        {
                            out.copy_from_slice(&rows[base + off..base + off + 4]);
                        }
                    }
                }
            }
            Nvfp4MmaFragment::GroupScales => {
                for (k, tile) in dest.chunks_exact_mut(64).enumerate() {
                    for (row, word) in tile.chunks_exact_mut(4).enumerate() {
                        let offset = row * stride + 4 * k;
                        word.copy_from_slice(&rows[offset..offset + 4]);
                    }
                }
            }
        }
    }
}

impl WeightMaterializer for Materializer {
    fn descriptor(&self) -> &WeightMaterializerDescriptor {
        &self.descriptor
    }
    fn execution_schema(
        &self,
        family: &PreparedModelFamily,
        _: &DeviceDescriptor,
    ) -> Result<WeightSchema, VNextError> {
        self.layout.schema(family)
    }
    fn component_sources(
        &self,
        family: &PreparedModelFamily,
        schema: &WeightSchema,
    ) -> Result<BTreeMap<WeightId, Vec<WeightId>>, VNextError> {
        let scales = if self.layout == NativeLayout::Experts {
            BTreeMap::new()
        } else {
            crate::mxfp8_materializer::component_source_map(family)?
        };
        Ok(schema
            .components
            .iter()
            .map(|c| {
                (
                    c.id.clone(),
                    vec![scales.get(&c.id).unwrap_or(&c.id).clone()],
                )
            })
            .collect())
    }
    fn static_weight_transforms(
        &self,
        family: &PreparedModelFamily,
        schema: &WeightSchema,
    ) -> Result<Vec<StaticWeightTransformPlan>, VNextError> {
        if self.layout.schema(family)? != *schema {
            return Err(invalid(
                "routed NVFP4 execution schema disagrees with its consumers",
            ));
        }
        Ok(vec![])
    }
    fn additional_host_backing_bytes(
        &self,
        family: &PreparedModelFamily,
        _: Option<&dyn WeightComponentSource>,
    ) -> Result<usize, VNextError> {
        if self.layout == NativeLayout::GatedDelta {
            return Ok(0);
        }
        let prepared = self.layout.schema(family)?;
        let mut largest = 0;
        for tensor in &prepared.tensors {
            if let PhysicalWeightLayout::Stored { component } = &tensor.physical_layout {
                if matches!(
                    component.storage,
                    PhysicalStorageLayout::Nvfp4Mma16x64 { .. }
                ) {
                    largest = largest.max(prepared.physical_bytes(&tensor.id)?);
                }
            }
        }
        usize::try_from(largest).map_err(|_| invalid("NVFP4 backing exceeds usize"))
    }
    fn materialize_component<'a>(
        &self,
        source: &'a dyn WeightComponentSource,
        inputs: &[&WeightComponentSpec],
        output: &WeightComponentSpec,
    ) -> Result<WeightComponentPayload<'a>, VNextError> {
        convert(source, inputs, output, None)
    }
    fn materialize_components_with_host<'a>(
        &self,
        source: &'a dyn WeightComponentSource,
        inputs: &[&WeightComponentSpec],
        outputs: &[&WeightComponentSpec],
        host: &HostMemoryAccount,
    ) -> Result<Vec<WeightComponentPayload<'a>>, VNextError> {
        outputs
            .iter()
            .map(|output| convert(source, inputs, output, Some(host)))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packets_preserve_every_selected_dp4a_byte_and_group_scale() {
        // Several experts, output tiles and K tiles exercise all address digits.
        for (kind, stride) in [
            (Nvfp4MmaFragment::Values, 96usize),
            (Nvfp4MmaFragment::GroupScales, 12usize),
        ] {
            let source = (0..3 * 32 * stride)
                .map(|i| (i.wrapping_mul(0x35eb).rotate_left(11) ^ i >> 3 ^ i) as u8)
                .collect::<Vec<_>>();
            let mut packets = vec![0; source.len()];
            repack(kind, &source, &mut packets, stride);
            for (index, &byte) in source.iter().enumerate() {
                let row = index / stride;
                let col = index % stride;
                let offset = match kind {
                    Nvfp4MmaFragment::Values => {
                        let group = col / 8;
                        let tile = row / 16 * (stride / 32) + group / 4;
                        let lane = (row % 8) * 4 + group % 2 * 2 + (col % 8) / 4;
                        let register = (group % 4) / 2 * 2 + (row % 16) / 8;
                        ((tile * 32 + lane) * 4 + register) * 4 + col % 4
                    }
                    Nvfp4MmaFragment::GroupScales => {
                        let tile = row / 16 * (stride / 4) + col / 4;
                        (tile * 16 + row % 16) * 4 + col % 4
                    }
                };
                assert_eq!(packets[offset], byte);
            }
        }
    }
}
