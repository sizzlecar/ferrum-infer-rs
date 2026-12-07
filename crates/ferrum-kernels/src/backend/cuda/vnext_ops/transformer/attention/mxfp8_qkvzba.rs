//! Resolve and launch group-scaled QKV/Z while preserving the BF16 B/A tail.
use super::super::mxfp8_weights;
use super::*;
use ferrum_runtime::{PhysicalWeightLayout, WeightComponentRole, WeightEncoding, WeightId};

pub(super) fn components(
    value: &ResolvedValueBinding,
) -> Result<Option<([&WeightId; 3], u64)>, String> {
    let weight = value
        .weight()
        .ok_or("QKVZBA operand has no physical layout")?;
    if !weight
        .quantization_formats()
        .iter()
        .any(|q| q.as_str() == crate::mxfp8_materializer::FORMAT)
    {
        return Ok(None);
    }
    let PhysicalWeightLayout::Composite { parts } = weight.physical_layout() else {
        return Err("MXFP8 QKVZBA requires a compound layout".into());
    };
    let [qkvz, ba] = parts.as_slice() else {
        return Err("MXFP8 QKVZBA requires a group-scaled QKVZ and a dense BA part".into());
    };
    let [n, k] = value.tensor().dimensions() else {
        return Err("MXFP8 QKVZBA expected a matrix".into());
    };
    let [q, width] = qkvz.extents.as_slice() else {
        return Err("MXFP8 QKVZ part is not rectangular".into());
    };
    if *q >= *n
        || width != k
        || qkvz.logical_offsets != [0, 0]
        || ba.logical_offsets != [*q, 0]
        || ba.extents != [n - q, *k]
        || weight.components().len() != 3
        || !contiguous(value, ElementType::Bf16)
    {
        return Err("MXFP8 QKVZBA parts must cover contiguous complete rows".into());
    }
    let [weights, scales] = mxfp8_weights::leaf_components(weight, &qkvz.layout, &qkvz.extents)?;
    let PhysicalWeightLayout::Dense { component_id } = ba.layout.as_ref() else {
        return Err("MXFP8 BA must remain dense".into());
    };
    let dense = weight
        .components()
        .iter()
        .find(|c| c.component_id() == component_id)
        .ok_or("BA physical component is missing")?;
    if dense.role() != WeightComponentRole::Values
        || dense.physical_dimensions() != ba.extents
        || !matches!(
            dense.encoding(),
            WeightEncoding::Dense {
                element_type: ElementType::Bf16
            }
        )
    {
        return Err("MXFP8 BA requires the exact BF16 components".into());
    }
    Ok(Some(([weights, scales, dense.component_id()], *q)))
}
pub(super) fn shared(
    invocation: &BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    port: u32,
    qkvz: u64,
    dimensions: &[u64],
) -> Result<Option<[CudaBufferRegion; 3]>, String> {
    mxfp8_weights::shared(invocation, |part| {
        let value = binding(part.bindings(), ResolvedValueRole::Input, port)?;
        let Some(([weights, scales, ba], q)) = components(value)? else {
            return Ok(None);
        };
        if q != qkvz || value.tensor().dimensions() != dimensions {
            return Err("GDN QKVZBA physical partition differs from the declared operation".into());
        }
        let bytes = checked_product(&[q, dimensions[1]])?;
        Ok(Some([
            mxfp8_weights::retain(part, value, weights, ElementType::U8, bytes)?,
            mxfp8_weights::retain(part, value, scales, ElementType::U8, bytes / 32)?,
            mxfp8_weights::retain(
                part,
                value,
                ba,
                ElementType::Bf16,
                checked_product(&[dimensions[0] - q, dimensions[1], 2])?,
            )?,
        ]))
    })
}
