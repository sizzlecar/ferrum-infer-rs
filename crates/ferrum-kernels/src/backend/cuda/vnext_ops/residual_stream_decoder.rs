//! CUDA composition for BF16 residual-stream language decoders.
use super::*;
use ferrum_runtime::{
    gated_delta_sigmoid_block_bf16_contract, last_token_dense_linear_bf16_contract,
    last_token_masked_argmax_bf16_contract, ple_inject_bf16_contract,
    qsa_index_select_bf16_contract, qsa_indexed_bf16_contract, qsa_within_budget_bf16_contract,
    routed_shared_nvfp4_moe_bf16_contract, routed_shared_swiglu_moe_bf16_contract,
    token_embedding_bf16_contract, HyperConnectionOp, QsaMropeOp,
    GATED_DELTA_SIGMOID_BLOCK_BF16_CAPABILITY_ID, LAST_TOKEN_DENSE_LINEAR_BF16_CAPABILITY_ID,
    LAST_TOKEN_MASKED_ARGMAX_BF16_CAPABILITY_ID, PLE_INJECT_BF16_CAPABILITY_ID,
    QSA_INDEXED_BF16_CAPABILITY_ID, QSA_INDEX_SELECT_BF16_CAPABILITY_ID,
    QSA_WITHIN_BUDGET_BF16_CAPABILITY_ID, ROUTED_SHARED_NVFP4_MOE_BF16_CAPABILITY_ID,
    ROUTED_SHARED_SWIGLU_MOE_BF16_CAPABILITY_ID, TOKEN_EMBEDDING_BF16_CAPABILITY_ID,
};

pub(in crate::backend::cuda) fn capabilities() -> impl Iterator<Item = &'static str> {
    [
        TOKEN_EMBEDDING_BF16_CAPABILITY_ID,
        ferrum_runtime::ROW_SELECT_BF16_CAPABILITY_ID,
        LAST_TOKEN_DENSE_LINEAR_BF16_CAPABILITY_ID,
        LAST_TOKEN_MASKED_ARGMAX_BF16_CAPABILITY_ID,
        GATED_DELTA_SIGMOID_BLOCK_BF16_CAPABILITY_ID,
        #[cfg(ferrum_native_flashinfer_gdn)]
        ferrum_runtime::GATED_DELTA_SIGMOID_BLOCK_BF16_PREFILL_CAPABILITY_ID,
        QSA_WITHIN_BUDGET_BF16_CAPABILITY_ID,
        QSA_INDEXED_BF16_CAPABILITY_ID,
        QSA_INDEX_SELECT_BF16_CAPABILITY_ID,
        QsaMropeOp::WithinBudget.capability_id(),
        QsaMropeOp::Indexed.capability_id(),
        QsaMropeOp::SelectGroups.capability_id(),
        PLE_INJECT_BF16_CAPABILITY_ID,
        ROUTED_SHARED_SWIGLU_MOE_BF16_CAPABILITY_ID,
        ROUTED_SHARED_NVFP4_MOE_BF16_CAPABILITY_ID,
    ]
    .into_iter()
    .chain(
        HyperConnectionOp::ALL
            .into_iter()
            .map(|op| op.capability_id()),
    )
}

pub(in crate::backend::cuda) fn enabled(capabilities: &BTreeSet<CapabilityId>) -> bool {
    capabilities.iter().any(|id| {
        matches!(
            id.as_str(),
            GATED_DELTA_SIGMOID_BLOCK_BF16_CAPABILITY_ID
                | ferrum_runtime::GATED_DELTA_SIGMOID_BLOCK_BF16_PREFILL_CAPABILITY_ID
        )
    })
}

pub(super) fn install(
    runtime: &CudaDeviceRuntime,
    contracts: &mut Vec<Box<dyn OperationContract>>,
    providers: &mut Vec<Box<dyn OperationProvider<CudaDeviceRuntime>>>,
) -> Result<(), CudaDeviceRuntimeError> {
    for contract in [
        token_embedding_bf16_contract(),
        ferrum_runtime::row_select_bf16_contract(),
        last_token_dense_linear_bf16_contract(),
        last_token_masked_argmax_bf16_contract(),
        gated_delta_sigmoid_block_bf16_contract(),
        #[cfg(ferrum_native_flashinfer_gdn)]
        ferrum_runtime::gated_delta_sigmoid_block_bf16_prefill_contract(),
        qsa_within_budget_bf16_contract(),
        qsa_indexed_bf16_contract(),
        qsa_index_select_bf16_contract(),
        QsaMropeOp::WithinBudget.contract(),
        QsaMropeOp::Indexed.contract(),
        QsaMropeOp::SelectGroups.contract(),
        ple_inject_bf16_contract(),
        routed_shared_swiglu_moe_bf16_contract(),
        routed_shared_nvfp4_moe_bf16_contract(),
    ]
    .into_iter()
    .chain(HyperConnectionOp::ALL.into_iter().map(|op| op.contract()))
    {
        contracts.push(Box::new(contract.map_err(contract_error)?));
    }
    providers.push(Box::new(CudaTokenEmbeddingProvider::with_precision(
        runtime,
        TokenPrecision::Bf16,
    )?));
    providers.push(Box::new(
        transformer::CudaVisualRowSelectF16Provider::new_bf16(runtime)?,
    ));
    providers.push(Box::new(CudaLastTokenDenseLinearProvider::with_precision(
        runtime,
        TokenPrecision::Bf16,
    )?));
    providers.push(Box::new(CudaLastTokenMaskedArgmaxProvider::with_precision(
        runtime,
        ArgmaxPrecision::Bf16,
    )?));
    providers.push(Box::new(
        transformer::CudaGatedDeltaRecurrentAttentionProvider::new_sigmoid_block_bf16(runtime)?,
    ));
    #[cfg(ferrum_native_flashinfer_gdn)]
    if runtime
        .context()
        .compute_capability()
        .map_err(|e| CudaDeviceRuntimeError::driver("query fused GDN architecture", e))?
        == (12, 1)
    {
        providers.push(Box::new(
            transformer::CudaGatedDeltaRecurrentAttentionProvider::new_bf16_gdn_prefill(runtime)?,
        ));
    }
    for indexed in [false, true] {
        providers.push(Box::new(
            transformer::CudaCausalPagedAttentionProvider::new_qsa_mrope_bf16(runtime, indexed)?,
        ));
    }
    providers.push(Box::new(
        transformer::CudaCausalPagedAttentionProvider::new_qsa_within_budget_bf16(runtime)?,
    ));
    providers.push(Box::new(
        transformer::CudaCausalPagedAttentionProvider::new_qsa_indexed_bf16(runtime)?,
    ));
    providers.push(Box::new(transformer::qsa_index::Provider::new(
        runtime, false,
    )?));
    providers.push(Box::new(transformer::qsa_index::Provider::new(
        runtime, true,
    )?));
    providers.push(Box::new(transformer::ple_inject::Provider::new(runtime)?));
    providers.extend(transformer::hyper_connection::providers(runtime)?);
    providers.extend(transformer::routed_shared_bf16::providers(runtime)?);
    Ok(())
}
