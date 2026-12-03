//! Grouped dense attention over one immutable K/V prefix and independent K/V suffixes.
use super::*;
use crate::{ResolvedTensorLayout, ResolvedTensorSpec, SemanticValue};

pub const SHARED_PREFIX_ATTENTION_BF16_OPERATION_ID: &str =
    "operation.shared_prefix_attention.bf16";
pub const SHARED_PREFIX_ATTENTION_BF16_CAPABILITY_ID: &str =
    "capability.operation.shared_prefix_attention.bf16";

/// Input order: Q, prefix K/V, suffix K/V. Query group zero sees only the
/// prefix. Group i>0 sees the same prefix followed by suffix i−1. Suffixes
/// are equally sized, in increasing group order. Softmax spans the complete
/// visible sequence in each group, with the provider's fused numerical identity.
pub fn shared_prefix_attention_bf16_contract() -> Result<StandardOperationContract, VNextError> {
    let input = |rows| {
        contiguous_tensor(
            vec![symbol(rows), symbol("columns")],
            [ElementType::Bf16],
            TensorAccess::Read,
        )
    };
    let mut descriptor = cross_attention_fused_bf16_contract()?.descriptor;
    descriptor.id = OperationId::new(SHARED_PREFIX_ATTENTION_BF16_OPERATION_ID)?;
    descriptor.inputs = vec![
        input("query_rows")?,
        input("prefix_rows")?,
        input("prefix_rows")?,
        input("suffix_rows")?,
        input("suffix_rows")?,
    ];
    descriptor.attributes = AttributeSchema::new(BTreeMap::from([
        unsigned_attribute("groups")?,
        unsigned_attribute("head_dim")?,
        positive_rational_attribute("scale")?,
    ]))?;
    descriptor.provider = provider_requirement(
        SHARED_PREFIX_ATTENTION_BF16_CAPABILITY_ID,
        ContractVersion::new(1, 0),
    )?;
    descriptor.validate()?;
    Ok(StandardOperationContract { descriptor })
}

pub const SAGE_DENSE_SHARED_PREFIX_ATTENTION_BF16_OPERATION_ID: &str =
    "operation.sage_dense_shared_prefix_attention.bf16";
pub const SAGE_DENSE_SHARED_PREFIX_ATTENTION_BF16_CAPABILITY_ID: &str =
    "capability.operation.sage_dense_shared_prefix_attention.bf16";

/// Five-port dense Sage profile. Each group's Q128 and K64 tiles are
/// logically reset at its start. Full common K64 blocks have the same
/// codes/scales in every group. A trailing partial prefix block must be
/// requantized with each group's first suffix rows.
pub fn sage_dense_shared_prefix_attention_bf16_contract(
) -> Result<StandardOperationContract, VNextError> {
    let mut descriptor = shared_prefix_attention_bf16_contract()?.descriptor;
    descriptor.id = OperationId::new(SAGE_DENSE_SHARED_PREFIX_ATTENTION_BF16_OPERATION_ID)?;
    descriptor.provider = provider_requirement(
        SAGE_DENSE_SHARED_PREFIX_ATTENTION_BF16_CAPABILITY_ID,
        ContractVersion::new(1, 0),
    )?;
    descriptor.resources.scratch = ResourcePresenceRequirement::Required;
    descriptor.validate()?;
    Ok(StandardOperationContract { descriptor })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedPrefixAttentionBf16Geometry {
    groups: u32,
    query_per_group: u32,
    prefix_rows: u32,
    suffix_per_group: u32,
    columns: u64,
    head_dim: u64,
    scale: CanonicalRational,
    operations: u64,
}
impl SharedPrefixAttentionBf16Geometry {
    pub fn new(
        q: &ResolvedTensorSpec,
        k: &ResolvedTensorSpec,
        v: &ResolvedTensorSpec,
        suffix_k: &ResolvedTensorSpec,
        suffix_v: &ResolvedTensorSpec,
        y: &ResolvedTensorSpec,
        attrs: &BTreeMap<AttributeId, SemanticValue>,
    ) -> Result<Self, VNextError> {
        shared_prefix_attention_bf16_contract()?
            .descriptor
            .validate_attributes(attrs)?;
        let unsigned = |key| match attrs.get(&AttributeId::new(key)?) {
            Some(SemanticValue::Unsigned(n)) => Ok(*n),
            _ => Err(invalid("missing unsigned geometry attribute")),
        };
        let groups = unsigned("groups")?;
        let head_dim = unsigned("head_dim")?;
        let Some(SemanticValue::Rational(scale)) = attrs.get(&AttributeId::new("scale")?) else {
            return Err(invalid("missing attention scale"));
        };
        let scale_f32 = (scale.numerator() as f64 / scale.denominator() as f64) as f32;
        if groups < 2
            || !matches!(head_dim, 2 | 4 | 8 | 16 | 32 | 64 | 72 | 128 | 256)
            || scale_f32 <= 0.0
            || !scale_f32.is_finite()
        {
            return Err(invalid("invalid groups, head width or scale"));
        }
        let ([query_rows, columns], [prefix_rows, prefix_width], [suffix_rows, suffix_width]) =
            (q.dimensions(), k.dimensions(), suffix_k.dimensions())
        else {
            return Err(invalid(
                "expected rank-two query, prefix and suffix tensors",
            ));
        };
        if q != y
            || k != v
            || suffix_k != suffix_v
            || columns != prefix_width
            || columns != suffix_width
            || *columns == 0
            || columns % head_dim != 0
            || [q, k, suffix_k].iter().any(|t| {
                t.element_type() != ElementType::Bf16
                    || t.layout() != &ResolvedTensorLayout::Contiguous
            })
            || *query_rows == 0
            || query_rows % groups != 0
            || *prefix_rows == 0
            || *suffix_rows == 0
            || suffix_rows % (groups - 1) != 0
        {
            return Err(invalid(
                "incompatible contiguous Q/Y, prefix K/V or grouped suffix K/V",
            ));
        }
        for t in [q, k, suffix_k] {
            if t.minimum_storage_bytes()? > isize::MAX as u64 {
                return Err(invalid("tensor extent exceeds host address space"));
            }
        }
        let query = query_rows / groups;
        let suffix = suffix_rows / (groups - 1);
        let extended = prefix_rows
            .checked_add(suffix)
            .ok_or_else(|| invalid("combined key extent overflow"))?;
        if query > i32::MAX as u64 || extended > i32::MAX as u64 || groups > u32::MAX as u64 {
            return Err(invalid(
                "group count or individual sequence exceeds runtime index range",
            ));
        }
        // Same nominal QK, scale, softmax and PV accounting as CrossAttentionBf16Geometry.
        let work =
            |keys| u128::from(5 * head_dim + 6) * u128::from(keys) - u128::from(2 * head_dim + 5);
        let ops = (work(*prefix_rows) + u128::from(groups - 1) * work(extended))
            * u128::from(query)
            * u128::from(columns / head_dim);
        Ok(Self {
            groups: groups as u32,
            query_per_group: query as u32,
            prefix_rows: *prefix_rows as u32,
            suffix_per_group: suffix as u32,
            columns: *columns,
            head_dim,
            scale: *scale,
            operations: u64::try_from(ops)
                .map_err(|_| invalid("logical operation count exceeds u64"))?,
        })
    }
    pub fn groups(self) -> u32 {
        self.groups
    }
    pub fn query_per_group(self) -> u32 {
        self.query_per_group
    }
    pub fn prefix_rows(self) -> u32 {
        self.prefix_rows
    }
    pub fn suffix_per_group(self) -> u32 {
        self.suffix_per_group
    }
    pub fn columns(self) -> u64 {
        self.columns
    }
    pub fn head_dim(self) -> u64 {
        self.head_dim
    }
    pub fn heads(self) -> u64 {
        self.columns / self.head_dim
    }
    pub fn effective_scale(self) -> f32 {
        (self.scale.numerator() as f64 / self.scale.denominator() as f64) as f32
    }
    pub fn logical_arithmetic_operations(self) -> u64 {
        self.operations
    }
}
fn invalid(reason: &str) -> VNextError {
    VNextError::InvalidExecutionPlan {
        reason: format!("grouped shared-prefix attention: {reason}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn group_zero_sees_only_the_shared_prefix_and_each_suffix_stays_private() {
        let tensor = |rows| {
            ResolvedTensorSpec::new(
                vec![rows, 8],
                ElementType::Bf16,
                ResolvedTensorLayout::Contiguous,
            )
            .unwrap()
        };
        let mut attrs = BTreeMap::from([
            (
                AttributeId::new("groups").unwrap(),
                SemanticValue::Unsigned(3),
            ),
            (
                AttributeId::new("head_dim").unwrap(),
                SemanticValue::Unsigned(4),
            ),
            (
                AttributeId::new("scale").unwrap(),
                SemanticValue::Rational(CanonicalRational::new(1, 2).unwrap()),
            ),
        ]);
        let check = |q, p, s, a: &BTreeMap<_, _>| {
            SharedPrefixAttentionBf16Geometry::new(
                &tensor(q),
                &tensor(p),
                &tensor(p),
                &tensor(s),
                &tensor(s),
                &tensor(q),
                a,
            )
        };
        let g = check(9, 5, 4, &attrs).unwrap();
        assert_eq!(
            (
                g.groups(),
                g.query_per_group(),
                g.prefix_rows(),
                g.suffix_per_group(),
                g.heads()
            ),
            (3, 3, 5, 2, 2)
        );
        assert_eq!(
            g.logical_arithmetic_operations(),
            3 * 2 * ((26 * 5 - 13) + 2 * (26 * 7 - 13))
        );
        assert!(check(10, 5, 4, &attrs).is_err());
        assert!(check(9, 5, 3, &attrs).is_err());
        assert!(check(9, i32::MAX as u64, 4, &attrs).is_err());
        attrs.insert(
            AttributeId::new("groups").unwrap(),
            SemanticValue::Unsigned(1),
        );
        assert!(check(9, 5, 4, &attrs).is_err());
    }
}
