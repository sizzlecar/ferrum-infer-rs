//! Read-only views of contiguous BF16 NCHW storage as [1,N*C,H*W] rows.
use super::*;
use crate::{ResolvedTensorLayout, ResolvedTensorSpec, SemanticValue};

pub const NCHW_TO_PLANE_ROWS_BF16_OPERATION_ID: &str = "operation.view.nchw_to_plane_rows.bf16";
pub const PLANE_ROWS_TO_NCHW_BF16_OPERATION_ID: &str = "operation.view.plane_rows_to_nchw.bf16";
pub const NCHW_TO_PLANE_ROWS_BF16_CAPABILITY_ID: &str =
    "capability.operation.view.nchw_to_plane_rows.bf16";
pub const PLANE_ROWS_TO_NCHW_BF16_CAPABILITY_ID: &str =
    "capability.operation.view.plane_rows_to_nchw.bf16";

pub fn nchw_to_plane_rows_bf16_contract() -> Result<StandardOperationContract, VNextError> {
    PlaneRowsBf16View::ToRows.contract()
}
pub fn plane_rows_to_nchw_bf16_contract() -> Result<StandardOperationContract, VNextError> {
    PlaneRowsBf16View::ToNchw.contract()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaneRowsBf16View {
    ToRows,
    ToNchw,
}

impl PlaneRowsBf16View {
    fn contract(self) -> Result<StandardOperationContract, VNextError> {
        let nchw = ["batch", "channels", "height", "width"]
            .map(symbol)
            .to_vec();
        let rows = vec![
            DimensionConstraint::Exact(1),
            symbol("planes"),
            symbol("spatial"),
        ];
        let (id, cap, input, output) = match self {
            Self::ToRows => (
                NCHW_TO_PLANE_ROWS_BF16_OPERATION_ID,
                NCHW_TO_PLANE_ROWS_BF16_CAPABILITY_ID,
                nchw,
                rows,
            ),
            Self::ToNchw => (
                PLANE_ROWS_TO_NCHW_BF16_OPERATION_ID,
                PLANE_ROWS_TO_NCHW_BF16_CAPABILITY_ID,
                rows,
                nchw,
            ),
        };
        let mut attrs = BTreeMap::new();
        if self == Self::ToNchw {
            for label in ["batch", "channels", "height", "width"] {
                let (k, v) = unsigned_attribute(label)?;
                attrs.insert(k, v);
            }
        }
        let src = contiguous_tensor(input, [ElementType::Bf16], TensorAccess::Read)?;
        let dst = TensorContract::new(
            output,
            src.element_types().clone(),
            src.layouts().to_vec(),
            TensorAccess::Read,
            AliasPolicy::ReadOnlyView { tensor_index: 0 },
        )?;
        let descriptor = OperationDescriptor {
            id: OperationId::new(id)?,
            version: ContractVersion::new(1, 0),
            inputs: vec![src],
            outputs: vec![dst],
            attributes: AttributeSchema::new(attrs)?,
            resources: no_auxiliary_resources(),
            oracle: OracleSpec::OperationDefined,
            provider: provider_requirement(cap, ContractVersion::new(1, 0))?,
            profile_phase: ProfilePhase::Forward,
        };
        descriptor.validate()?;
        Ok(StandardOperationContract { descriptor })
    }

    pub fn checked_elements(
        self,
        src: &ResolvedTensorSpec,
        dst: &ResolvedTensorSpec,
        attrs: &BTreeMap<AttributeId, SemanticValue>,
    ) -> Result<u64, VNextError> {
        let invalid = || VNextError::InvalidExecutionPlan {
            reason: "invalid contiguous BF16 NCHW / plane-row view".into(),
        };
        let (nchw, rows) = match self {
            Self::ToRows => (src, dst),
            Self::ToNchw => (dst, src),
        };
        let &[n, c, h, w] = nchw.dimensions() else {
            return Err(invalid());
        };
        let planes = n.checked_mul(c).ok_or_else(invalid)?;
        let spatial = h.checked_mul(w).ok_or_else(invalid)?;
        if planes == 0
            || spatial == 0
            || rows.dimensions() != [1, planes, spatial]
            || [src, dst].iter().any(|t| {
                t.element_type() != ElementType::Bf16
                    || t.layout() != &ResolvedTensorLayout::Contiguous
            })
            || src.minimum_storage_bytes()? > isize::MAX as u64
        {
            return Err(invalid());
        }
        match self {
            Self::ToRows if !attrs.is_empty() => return Err(invalid()),
            Self::ToNchw => {
                if attrs.len() != 4 {
                    return Err(invalid());
                }
                for (name, value) in [("batch", n), ("channels", c), ("height", h), ("width", w)] {
                    if attrs.get(&AttributeId::new(name)?) != Some(&SemanticValue::Unsigned(value))
                    {
                        return Err(invalid());
                    }
                }
            }
            _ => {}
        }
        planes.checked_mul(spatial).ok_or_else(invalid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn aliases_full_planes_and_checks_both_axis_products_on_restore() {
        let tensor = |dims| {
            ResolvedTensorSpec::new(dims, ElementType::Bf16, ResolvedTensorLayout::Contiguous)
                .unwrap()
        };
        let image = tensor(vec![3, 2, 5, 4]);
        let rows = tensor(vec![1, 6, 20]);
        assert_eq!(
            PlaneRowsBf16View::ToRows
                .checked_elements(&image, &rows, &BTreeMap::new())
                .unwrap(),
            120
        );
        assert!(PlaneRowsBf16View::ToRows
            .checked_elements(&image, &tensor(vec![1, 12, 10]), &BTreeMap::new())
            .is_err());
        let attrs = [("batch", 3), ("channels", 2), ("height", 5), ("width", 4)]
            .into_iter()
            .map(|(k, v)| (AttributeId::new(k).unwrap(), SemanticValue::Unsigned(v)))
            .collect();
        assert_eq!(
            PlaneRowsBf16View::ToNchw
                .checked_elements(&rows, &image, &attrs)
                .unwrap(),
            120
        );
        assert!(PlaneRowsBf16View::ToNchw
            .checked_elements(&rows, &tensor(vec![2, 3, 5, 4]), &attrs)
            .is_err());
        assert_eq!(
            plane_rows_to_nchw_bf16_contract()
                .unwrap()
                .descriptor
                .outputs[0]
                .alias(),
            &AliasPolicy::ReadOnlyView { tensor_index: 0 }
        );
    }
}
