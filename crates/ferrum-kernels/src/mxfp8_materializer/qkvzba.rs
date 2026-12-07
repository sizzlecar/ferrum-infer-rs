//! Compact QKV and Z as one group-scaled matrix. B and A are a separate BF16 leaf.
use super::*;
use ferrum_runtime::{CompositeWeightPart, ProgramValueId};

const BA_SUFFIX: &str = ".bf16_ba";
pub(super) fn ba_id(id: &WeightId) -> Result<WeightId, VNextError> {
    WeightId::new(format!("{id}{BA_SUFFIX}"))
}
pub(super) fn is_ba(src: &WeightComponentSpec, out: &WeightComponentSpec) -> bool {
    out.id.as_str().strip_suffix(BA_SUFFIX) == Some(src.id.as_str())
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Shape {
    pub qkvz: u64,
    pub ba: u64,
    pub hidden: u64,
}
pub(super) fn regions(
    src: &WeightComponentSpec,
) -> Option<([&String; 2], [&String; 2], [&String; 2])> {
    let [q, qs, z, zs, b, a] = src.external_names.as_slice() else {
        return None;
    };
    (qs == &format!("{q}_scale") && zs == &format!("{z}_scale")).then_some((
        [q, z],
        [qs, zs],
        [b, a],
    ))
}
pub(super) fn candidates(
    family: &PreparedModelFamily,
) -> Result<BTreeMap<WeightId, (WeightId, Shape)>, VNextError> {
    let program = family.program();
    let ids = [
        "projection_precision",
        "qkvz_features",
        "ba_features",
        "hidden_size",
        "value_features",
    ]
    .map(AttributeId::new);
    let [precision, qkvz, ba, hidden, value] = ids;
    let (precision, qkvz, ba, hidden, value) = (precision?, qkvz?, ba?, hidden?, value?);
    let refs = program
        .weights()
        .iter()
        .map(|r| (&r.value_id, &r.weight_id))
        .collect::<BTreeMap<&ProgramValueId, _>>();
    let mut uses = BTreeMap::new();
    for node in program.blocks().iter().flat_map(|b| &b.nodes) {
        let shape = if node.operation_id.as_str() == GATED_DELTA_SIGMOID_BLOCK_BF16_OPERATION_ID
            && matches!(node.attributes.get(&precision),Some(SemanticValue::Text(s)) if s=="mxfp8_group32")
        {
            match [&qkvz, &ba, &hidden, &value].map(|k| node.attributes.get(k)) {
                [Some(SemanticValue::Unsigned(q)), Some(SemanticValue::Unsigned(b)), Some(SemanticValue::Unsigned(k)), Some(SemanticValue::Unsigned(v))]
                    if *q > 0
                        && q % 128 == 0
                        && *b > 0
                        && b % 8 == 0
                        && *k > 0
                        && k % 128 == 0
                        && v >= k =>
                {
                    Some(Shape {
                        qkvz: *q,
                        ba: *b,
                        hidden: *k,
                    })
                }
                _ => None,
            }
        } else {
            None
        };
        for (i, v) in node.inputs.iter().enumerate() {
            if let Some(&id) = refs.get(v) {
                let desired = if i == 1 { shape } else { None };
                uses.entry(id)
                    .and_modify(|p| {
                        if *p != desired {
                            *p = None
                        }
                    })
                    .or_insert(desired);
            }
        }
    }
    let schema = family.stored_weight_schema()?;
    let mut result = BTreeMap::new();
    for tensor in &schema.tensors {
        let Some(&Some(shape)) = uses.get(&tensor.id) else {
            continue;
        };
        let PhysicalWeightLayout::Dense { component_id } = &tensor.physical_layout else {
            continue;
        };
        let Some(src) = schema.components.iter().find(|c| &c.id == component_id) else {
            continue;
        };
        if tensor.logical_element_type == ElementType::Bf16
            && src.encoding
                == (WeightEncoding::Dense {
                    element_type: ElementType::Bf16,
                })
            && shape
                .qkvz
                .checked_add(shape.ba)
                .is_some_and(|rows| tensor.dimensions == [rows, shape.hidden])
            && src.dimensions == tensor.dimensions
            && regions(src).is_some()
        {
            result.insert(tensor.id.clone(), (component_id.clone(), shape));
        }
    }
    if !result.is_empty() {
        let mut counts = BTreeMap::new();
        for t in &schema.tensors {
            for c in schema.physical_component_refs(&t.id)? {
                *counts.entry(&c.id).or_insert(0usize) += 1
            }
        }
        result.retain(|_, (id, _)| counts.get(id) == Some(&1));
    }
    Ok(result)
}
pub(super) fn apply(
    family: &PreparedModelFamily,
    schema: &mut WeightSchema,
) -> Result<bool, VNextError> {
    let choices = candidates(family)?;
    for tensor in &mut schema.tensors {
        let Some((source, s)) = choices.get(&tensor.id) else {
            continue;
        };
        let component = schema
            .components
            .iter_mut()
            .find(|c| &c.id == source)
            .ok_or_else(|| invalid("missing QKVZBA source"))?;
        let (values, scales, ba) =
            regions(component).ok_or_else(|| invalid("QKVZBA checkpoint ordering changed"))?;
        let values = values.map(Clone::clone).to_vec();
        let scales = scales.map(Clone::clone).to_vec();
        let ba = ba.map(Clone::clone).to_vec();
        let dense_id = ba_id(source)?;
        component.external_names = values;
        component.dimensions = vec![s.qkvz, s.hidden];
        let (layout, scale) = compact(component, s.qkvz, s.hidden, scales)?;
        let dense = WeightComponentSpec {
            id: dense_id.clone(),
            external_names: ba,
            dimensions: vec![s.ba, s.hidden],
            encoding: WeightEncoding::Dense {
                element_type: ElementType::Bf16,
            },
            role: WeightComponentRole::Values,
            required: true,
        };
        schema.components.extend([scale, dense]);
        tensor.physical_layout = PhysicalWeightLayout::Composite {
            parts: vec![
                CompositeWeightPart {
                    logical_offsets: vec![0, 0],
                    extents: vec![s.qkvz, s.hidden],
                    layout: Box::new(layout),
                },
                CompositeWeightPart {
                    logical_offsets: vec![s.qkvz, 0],
                    extents: vec![s.ba, s.hidden],
                    layout: Box::new(PhysicalWeightLayout::Dense {
                        component_id: dense_id,
                    }),
                },
            ],
        };
    }
    Ok(!choices.is_empty())
}
