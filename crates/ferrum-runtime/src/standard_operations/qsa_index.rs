//! QSA group selection for unpadded text with per-sequence causal state.
use super::*;

pub const QSA_INDEX_SELECT_BF16_OPERATION_ID: &str = "operation.qsa.index_select.bf16";
pub const QSA_INDEX_SELECT_BF16_CAPABILITY_ID: &str = "capability.operation.qsa.index_select.bf16";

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
