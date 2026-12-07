//! QSA group selection for unpadded text with per-sequence causal state.
use super::*;

pub const QSA_INDEX_SELECT_BF16_OPERATION_ID: &str = "operation.qsa.index_select.bf16";
pub const QSA_INDEX_SELECT_BF16_CAPABILITY_ID: &str = "capability.operation.qsa.index_select.bf16";

/// The optional three-axis coordinates affect rotary phases only. KV addressing
/// and group causality always use the original linear token positions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QsaMropeOp {
    WithinBudget,
    Indexed,
    SelectGroups,
}

impl QsaMropeOp {
    pub const fn operation_id(self) -> &'static str {
        match self {
            Self::WithinBudget => "operation.qsa.within_budget.mrope.bf16",
            Self::Indexed => "operation.qsa.indexed.mrope.bf16",
            Self::SelectGroups => "operation.qsa.index_select.mrope.bf16",
        }
    }

    pub const fn capability_id(self) -> &'static str {
        match self {
            Self::WithinBudget => "capability.operation.qsa.within_budget.mrope.bf16",
            Self::Indexed => "capability.operation.qsa.indexed.mrope.bf16",
            Self::SelectGroups => "capability.operation.qsa.index_select.mrope.bf16",
        }
    }

    pub fn contract(self) -> Result<StandardOperationContract, VNextError> {
        let mut contract = match self {
            Self::WithinBudget => qsa_within_budget_bf16_contract()?,
            Self::Indexed => qsa_indexed_bf16_contract()?,
            Self::SelectGroups => qsa_index_select_bf16_contract()?,
        };
        let d = &mut contract.descriptor;
        d.id = OperationId::new(self.operation_id())?;
        d.provider = provider_requirement(self.capability_id(), d.version)?;
        d.inputs.push(contiguous_tensor(
            vec![symbol("tokens"), DimensionConstraint::Exact(3)],
            [ElementType::I32],
            TensorAccess::Read,
        )?);
        if self == Self::SelectGroups {
            // Only one incomplete compression group survives between appends.
            d.inputs.push(contiguous_tensor(
                vec![DimensionConstraint::Exact(3)],
                [ElementType::I32],
                TensorAccess::ReadWrite,
            )?);
        }
        let mut attributes = d.attributes.entries().clone();
        attributes.extend([
            nonnegative_unsigned_attribute("mrope_height_pairs")?,
            nonnegative_unsigned_attribute("mrope_width_pairs")?,
        ]);
        d.attributes = AttributeSchema::new(attributes)?;
        d.validate()?;
        Ok(contract)
    }
}

/// Project the mixed hidden row into index queries and a raw key. Compress
/// complete non-overlapping groups, then rank them by the sum of rectified
/// query-head dot products. Bit g%32 of word g/32 selects complete group g.
/// The consumer includes the outstanding partial group separately.
pub fn qsa_index_select_bf16_contract() -> Result<StandardOperationContract, VNextError> {
    use TensorAccess::{Read, ReadWrite, Write};
    let tensor = |dims: &[&str], ty, access| {
        contiguous_tensor(dims.iter().map(|d| symbol(d)).collect(), [ty], access)
    };
    let bf = ElementType::Bf16;
    let version = ContractVersion::new(1, 0);
    let mut resources = no_auxiliary_resources();
    resources.scratch = ResourcePresenceRequirement::Required;
    let descriptor = OperationDescriptor {
        id: OperationId::new(QSA_INDEX_SELECT_BF16_OPERATION_ID)?,
        version,
        inputs: vec![
            tensor(&["tokens", "hidden_size"], bf, Read)?,
            tensor(&["indexer_qk_features", "hidden_size"], bf, Read)?,
            tensor(&["indexer_head_dim"], bf, Read)?,
            tensor(&["indexer_head_dim"], bf, Read)?,
            tensor(&["indexer_cache_rows", "indexer_head_dim"], bf, ReadWrite)?,
        ],
        outputs: vec![tensor(
            &["tokens", "indexer_mask_words"],
            ElementType::U32,
            Write,
        )?],
        attributes: AttributeSchema::new(BTreeMap::from([
            unsigned_attribute("hidden_size")?,
            unsigned_attribute("indexer_qk_features")?,
            unsigned_attribute("indexer_n_heads")?,
            unsigned_attribute("indexer_head_dim")?,
            unsigned_attribute("indexer_compress_ratio")?,
            unsigned_attribute("indexer_budget")?,
            unsigned_attribute("indexer_cache_rows")?,
            unsigned_attribute("indexer_mask_words")?,
            unsigned_attribute("maximum_context_tokens")?,
            unsigned_attribute("rope_dim")?,
            positive_rational_attribute("rope_theta")?,
            positive_epsilon_attribute("epsilon")?,
            nonnegative_unsigned_attribute("layer_index")?,
        ]))?,
        resources,
        oracle: OracleSpec::OperationDefined,
        provider: provider_requirement(QSA_INDEX_SELECT_BF16_CAPABILITY_ID, version)?,
        profile_phase: ProfilePhase::Forward,
    };
    descriptor.validate()?;
    Ok(StandardOperationContract { descriptor })
}
