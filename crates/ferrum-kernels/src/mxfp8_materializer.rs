//! Exact execution-weight materialization for group-32 MXFP8 projections.
//! Only a matrix explicitly declared by the operation as group-32 is eligible.
/// Row-major E4M3 with group-32 UE8M0 scales in 128-row by four-group tiles.
pub const FORMAT: &str = "quantization.mxfp8.e4m3.ue8m0.group32";
use ferrum_runtime::{
    AttributeId, ElementType, PhysicalWeightComponentBinding, PhysicalWeightLayout,
    PhysicalWeightPadding, PreparedModelFamily, QsaMropeOp, QuantizationFormatId,
    QuantizationGrouping, QuantizationPacking, QuantizationSpec, SemanticValue, VNextError,
    WeightComponentPayload, WeightComponentRole, WeightComponentSource, WeightComponentSpec,
    WeightEncoding, WeightId, WeightSchema, GATED_DELTA_SIGMOID_BLOCK_BF16_OPERATION_ID,
    GATED_DELTA_SIGMOID_BLOCK_BF16_PREFILL_OPERATION_ID, QSA_INDEXED_BF16_OPERATION_ID,
    QSA_WITHIN_BUDGET_BF16_OPERATION_ID,
};
use std::collections::{BTreeMap, BTreeSet};
mod qkvzba;
const SCALE_SUFFIX: &str = ".mxfp8_ue8m0_tiles";

fn invalid(reason: impl Into<String>) -> VNextError {
    VNextError::InvalidExecutionPlan {
        reason: reason.into(),
    }
}
fn gated_delta(operation: &str) -> bool {
    matches!(
        operation,
        GATED_DELTA_SIGMOID_BLOCK_BF16_OPERATION_ID
            | GATED_DELTA_SIGMOID_BLOCK_BF16_PREFILL_OPERATION_ID
    )
}

fn candidates(family: &PreparedModelFamily) -> Result<BTreeMap<WeightId, WeightId>, VNextError> {
    let schema = family.stored_weight_schema()?;
    let precision = AttributeId::new("projection_precision")?;
    let program = family.program();
    let refs = program
        .weights()
        .iter()
        .map(|w| (&w.value_id, &w.weight_id))
        .collect::<BTreeMap<_, _>>();
    let mut uses = BTreeMap::new();
    for node in program.blocks().iter().flat_map(|b| &b.nodes) {
        let operation = node.operation_id.as_str();
        let qsa = [
            QSA_WITHIN_BUDGET_BF16_OPERATION_ID,
            QSA_INDEXED_BF16_OPERATION_ID,
            QsaMropeOp::WithinBudget.operation_id(),
            QsaMropeOp::Indexed.operation_id(),
        ]
        .contains(&operation);
        let group32 = matches!(node.attributes.get(&precision), Some(SemanticValue::Text(value)) if value=="mxfp8_group32");
        for (port, value) in node.inputs.iter().enumerate() {
            if let Some(&id) = refs.get(value) {
                *uses.entry(id).or_insert(true) &= group32
                    && ((gated_delta(operation) && port == 6) || (qsa && (1..=4).contains(&port)));
            }
        }
    }
    let mut candidates = BTreeMap::new();
    for tensor in &schema.tensors {
        if uses.get(&tensor.id) != Some(&true) {
            continue;
        }
        let PhysicalWeightLayout::Dense { component_id } = &tensor.physical_layout else {
            continue;
        };
        let Some(component) = schema.components.iter().find(|c| &c.id == component_id) else {
            continue;
        };
        let [n, k] = component.dimensions.as_slice() else {
            continue;
        };
        if *n == 0
            || *k == 0
            || n % 128 != 0
            || k % 128 != 0
            || component.dimensions != tensor.dimensions
            || tensor.logical_element_type != ElementType::Bf16
            || component.encoding
                != (WeightEncoding::Dense {
                    element_type: ElementType::Bf16,
                })
        {
            continue;
        }
        if !matches!(component.external_names.as_slice(),[value,scale] if scale==&format!("{value}_scale"))
        {
            continue;
        }
        candidates.insert(tensor.id.clone(), component_id.clone());
    }
    // A different logical weight may share this checkpoint component. Its other
    // consumers must continue seeing the original physical representation.
    if !candidates.is_empty() {
        let mut unavailable = BTreeSet::new();
        for tensor in &schema.tensors {
            for component in schema.physical_component_refs(&tensor.id)? {
                if candidates.get(&tensor.id) != Some(&component.id) {
                    unavailable.insert(&component.id);
                }
            }
        }
        let mut seen = BTreeSet::new();
        for id in candidates.values() {
            if !seen.insert(id) {
                unavailable.insert(id);
            }
        }
        let unavailable = unavailable.into_iter().cloned().collect::<BTreeSet<_>>();
        candidates.retain(|_, id| !unavailable.contains(id));
    }
    Ok(candidates)
}
pub fn eligible(family: &PreparedModelFamily) -> Result<bool, VNextError> {
    Ok(!candidates(family)?.is_empty() || !qkvzba::candidates(family)?.is_empty())
}
fn scales_id(id: &WeightId) -> Result<WeightId, VNextError> {
    WeightId::new(format!("{}{SCALE_SUFFIX}", id.as_str()))
}
pub fn scale_index(row: usize, group: usize, groups: usize) -> usize {
    ((row / 128) * groups.div_ceil(4) + group / 4) * 512
        + (row % 32) * 16
        + (row % 128 / 32) * 4
        + group % 4
}

pub fn apply_schema(
    family: &PreparedModelFamily,
    schema: &mut WeightSchema,
) -> Result<bool, VNextError> {
    let weights = candidates(family)?;
    for tensor in &mut schema.tensors {
        let Some(source) = weights.get(&tensor.id) else {
            continue;
        };
        let component = schema
            .components
            .iter_mut()
            .find(|c| &c.id == source)
            .ok_or_else(|| invalid("missing GDN MXFP8 component"))?;
        let [n, k] = component.dimensions.as_slice() else {
            return Err(invalid("expected a 2D GDN MXFP8 matrix"));
        };
        let (n, k) = (*n, *k);
        let scale = component
            .external_names
            .pop()
            .ok_or_else(|| invalid("missing GDN MXFP8 scale"))?;
        let (layout, scales) = compact(component, n, k, vec![scale])?;
        schema.components.push(scales);
        tensor.physical_layout = layout;
    }
    let qkvz = qkvzba::apply(family, schema)?;
    Ok(!weights.is_empty() || qkvz)
}
fn compact(
    component: &mut WeightComponentSpec,
    n: u64,
    k: u64,
    scale_names: Vec<String>,
) -> Result<(PhysicalWeightLayout, WeightComponentSpec), VNextError> {
    let id = scales_id(&component.id)?;
    component.role = WeightComponentRole::PackedValues;
    component.encoding = WeightEncoding::Quantized(QuantizationSpec {
        format_id: QuantizationFormatId::new(FORMAT)?,
        bits_per_weight: 8,
        grouping: QuantizationGrouping::fixed(32),
        packing: QuantizationPacking::Tiled,
        scale_type: ElementType::U8,
        zero_point_type: None,
    });
    let scales = WeightComponentSpec {
        id: id.clone(),
        role: WeightComponentRole::Scales,
        external_names: scale_names,
        dimensions: vec![n, k / 32],
        encoding: WeightEncoding::Dense {
            element_type: ElementType::U8,
        },
        required: true,
    };
    let layout = PhysicalWeightLayout::Quantized {
        packed_values: PhysicalWeightComponentBinding::exact_contiguous(component.id.clone()),
        packed_dimensions: vec![n, k],
        scales: PhysicalWeightComponentBinding::exact_contiguous(id),
        zero_points: None,
        zero_point_packed_dimensions: None,
        axis_indices: None,
        permutation: None,
        codebook: None,
        group_axis: 1,
        group_padding: PhysicalWeightPadding::Exact,
    };
    Ok((layout, scales))
}

pub fn component_source_map(
    family: &PreparedModelFamily,
) -> Result<BTreeMap<WeightId, WeightId>, VNextError> {
    let mut map = candidates(family)?
        .into_values()
        .map(|id| Ok((scales_id(&id)?, id)))
        .collect::<Result<BTreeMap<_, _>, VNextError>>()?;
    for (id, _) in qkvzba::candidates(family)?.into_values() {
        map.insert(qkvzba::ba_id(&id)?, id.clone());
        map.insert(scales_id(&id)?, id);
    }
    Ok(map)
}

pub fn is_gdn_component(input: &WeightComponentSpec, output: &WeightComponentSpec) -> bool {
    matches!(&output.encoding,WeightEncoding::Quantized(q) if q.format_id.as_str()==FORMAT)
        || (output.id.as_str().strip_suffix(SCALE_SUFFIX) == Some(input.id.as_str()))
        || qkvzba::is_ba(input, output)
}
pub fn convert<'a>(
    source: &'a dyn WeightComponentSource,
    inputs: &[&WeightComponentSpec],
    out: &WeightComponentSpec,
) -> Result<WeightComponentPayload<'a>, VNextError> {
    let [input] = inputs else {
        return Err(invalid(
            "MXFP8 materialization requires one source component",
        ));
    };
    if *input == out {
        return source.component(input);
    }
    let names = &out.external_names;
    let (is_values, is_scales, is_ba) = if let [v, s] = input.external_names.as_slice() {
        (
            names.as_slice() == std::slice::from_ref(v),
            names.as_slice() == std::slice::from_ref(s),
            false,
        )
    } else if let Some((values, scales, ba)) = qkvzba::regions(input) {
        (
            names.iter().eq(values),
            names.iter().eq(scales),
            names.iter().eq(ba),
        )
    } else {
        return Err(invalid(
            "MXFP8 requires declared projection matrix and scale sources",
        ));
    };
    if is_ba && qkvzba::is_ba(input, out) {
        return source.component(out);
    }
    let is_values = is_values && out.id == input.id;
    if !is_values && !(is_scales && out.id == scales_id(&input.id)?) {
        return Err(invalid("MXFP8 materialization source mismatch"));
    }
    let raw = source.component(out)?;
    if is_values {
        return Ok(raw);
    }
    let [rows, groups] = out.dimensions.as_slice() else {
        return Err(invalid("MXFP8 scales require two axes"));
    };
    let (rows, groups) = (
        usize::try_from(*rows).map_err(|_| invalid("MXFP8 rows overflow"))?,
        usize::try_from(*groups).map_err(|_| invalid("MXFP8 groups overflow"))?,
    );
    let mut tiled = vec![0u8; raw.bytes().len()];
    for (row, line) in raw.bytes().chunks_exact(groups).enumerate() {
        if row >= rows {
            return Err(invalid("MXFP8 scale row exceeds source"));
        }
        for (group, &e) in line.iter().enumerate() {
            if e == 255 {
                return Err(invalid("MXFP8 scale uses a nonfinite exponent"));
            }
            tiled[scale_index(row, group, groups)] = e;
        }
    }
    WeightComponentPayload::from_ordered_sources(
        out,
        out.external_names.clone(),
        raw.source_files().to_vec(),
        out.dimensions.clone(),
        ElementType::U8,
        tiled,
    )
}

#[cfg(feature = "cuda")]
pub use crate::backend::cuda::mxfp8_device_supported as device_supported;
