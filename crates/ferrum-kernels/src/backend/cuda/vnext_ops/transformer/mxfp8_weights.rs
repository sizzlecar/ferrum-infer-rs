//! Resolve a group-32 projection matrix and its native swizzled UE8M0 scales.
use super::*;
use ferrum_runtime::{
    PhysicalStorageLayout, PhysicalWeightLayout, PhysicalWeightPadding, QuantizationGrouping,
    QuantizationPacking, WeightComponentRole, WeightEncoding, WeightId,
};

pub(super) fn components(value: &ResolvedValueBinding) -> Result<Option<[&WeightId; 2]>, String> {
    let weight = value.weight().ok_or("projection lacks its weight layout")?;
    if !weight
        .quantization_formats()
        .iter()
        .any(|f| f.as_str() == crate::mxfp8_materializer::FORMAT)
    {
        return Ok(None);
    }
    let PhysicalWeightLayout::Quantized {
        packed_values,
        packed_dimensions,
        scales,
        zero_points: None,
        zero_point_packed_dimensions: None,
        axis_indices: None,
        permutation: None,
        codebook: None,
        group_axis: 1,
        group_padding: PhysicalWeightPadding::Exact,
    } = weight.physical_layout()
    else {
        return Err("invalid MXFP8 physical layout".into());
    };
    let [n, k] = value.tensor().dimensions() else {
        return Err("MXFP8 requires a matrix".into());
    };
    if *n == 0
        || *k == 0
        || n % 128 != 0
        || k % 128 != 0
        || (value.tensor().element_type() != ElementType::Bf16
            || value.tensor().layout() != &ResolvedTensorLayout::Contiguous)
        || packed_dimensions != value.tensor().dimensions()
        || weight.components().len() != 2
        || [packed_values, scales]
            .iter()
            .any(|c| c.storage != PhysicalStorageLayout::exact_contiguous())
    {
        return Err("MXFP8 requires contiguous aligned logical and physical dimensions".into());
    }
    let packed = weight
        .components()
        .iter()
        .find(|c| c.component_id() == &packed_values.component_id)
        .ok_or("missing MXFP8 coefficients")?;
    let scale = weight
        .components()
        .iter()
        .find(|c| c.component_id() == &scales.component_id)
        .ok_or("missing MXFP8 scales")?;
    if packed.role() != WeightComponentRole::PackedValues
        || packed.physical_dimensions() != [*n, *k]
        || !matches!(packed.encoding(), WeightEncoding::Quantized(q) if q.format_id.as_str()==crate::mxfp8_materializer::FORMAT && q.bits_per_weight==8 && q.grouping==QuantizationGrouping::fixed(32) && q.packing==QuantizationPacking::Tiled && q.scale_type==ElementType::U8 && q.zero_point_type.is_none())
        || scale.role() != WeightComponentRole::Scales
        || scale.physical_dimensions() != [*n, *k / 32]
        || !matches!(
            scale.encoding(),
            WeightEncoding::Dense {
                element_type: ElementType::U8
            }
        )
    {
        return Err("MXFP8 component encodings differ from group-32 E4M3/UE8M0".into());
    }
    Ok(Some([packed.component_id(), scale.component_id()]))
}

pub(super) fn shared_regions(
    invocation: &BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    ordinal: u32,
    dimensions: &[u64],
) -> Result<Option<[CudaBufferRegion; 2]>, String> {
    let get=|participant:&OperationInvocation<'_,CudaDeviceBuffer>|->Result<Option<[CudaBufferRegion;2]>,String>{
        let bound=binding(participant.bindings(),ResolvedValueRole::Input,ordinal)?;
        let Some([packed,scales])=components(bound)? else {return Ok(None)};
        if bound.tensor().dimensions()!=dimensions {return Err("MXFP8 projection shape mismatch".into())}
        let bytes=dimensions.iter().try_fold(1u64,|a,&b|a.checked_mul(b)).ok_or("MXFP8 matrix extent overflows")?;
        let retain=|id:&WeightId,bytes:u64|{
            let storage=bound.storage().components().iter().find(|c|c.component_id()==Some(id))
                .ok_or("missing MXFP8 resolved storage")?;
            if storage.length_bytes()!=bytes || storage.element_type()!=ElementType::U8 {
                return Err("MXFP8 storage extent or element type mismatch".into())
            }
            super::super::tensor_storage::component(participant,storage,16)
        };
        Ok(Some([retain(packed,bytes)?,retain(scales,bytes/32)?]))
    };
    let Some(pair) = get(&invocation.participants()[0])? else {
        return Ok(None);
    };
    for participant in &invocation.participants()[1..] {
        let other = get(participant)?.ok_or("inconsistent MXFP8 participant layouts")?;
        if !pair
            .iter()
            .zip(other.iter())
            .all(|(a, b)| super::same_physical_region(a, b))
        {
            return Err("MXFP8 weights differ across participants".into());
        }
    }
    Ok(Some(pair))
}
