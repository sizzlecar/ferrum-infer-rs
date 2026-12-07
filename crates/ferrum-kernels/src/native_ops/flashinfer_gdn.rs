//! Source declaration for the optional SM121a BF16 prefill package.
use ferrum_runtime::{gated_delta_sigmoid_block_bf16_prefill_contract, OperationContract};
use ferrum_types::{
    NativeOperatorBackend, NativeOperatorContractVersion, NativeOperatorProviderCatalog,
    NativeOperatorProviderCatalogRow, NATIVE_OPERATOR_PROVIDER_CATALOG_SCHEMA_VERSION,
};
use sha2::{Digest, Sha256};

pub fn provider_source_fingerprint() -> String {
    let mut hash = Sha256::new();
    for source in [
        include_bytes!("../../native/flashinfer-gdn-prefill/export.py").as_slice(),
        include_bytes!("../../native/flashinfer-gdn-prefill/boundary.cu"),
        include_bytes!("../backend/cuda/vnext_ops/transformer/attention/fused_prefill.rs"),
        include_bytes!("../backend/cuda/vnext_ops/transformer/attention.rs"),
        include_bytes!("../../kernels/linear_attention.cu"),
        include_bytes!("../../kernels/gated_delta_rule.cu"),
        include_bytes!("../../kernels/gated_delta_chunk32.cu"),
    ] {
        hash.update((source.len() as u64).to_le_bytes());
        hash.update(source);
    }
    format!("{:x}", hash.finalize())
}

pub fn provider_catalog_declaration() -> Result<NativeOperatorProviderCatalog, String> {
    let contract = gated_delta_sigmoid_block_bf16_prefill_contract().map_err(|e| e.to_string())?;
    let descriptor = contract.descriptor();
    let version =
        NativeOperatorContractVersion::new(descriptor.version.major, descriptor.version.minor);
    let catalog = NativeOperatorProviderCatalog {
        schema_version: NATIVE_OPERATOR_PROVIDER_CATALOG_SCHEMA_VERSION,
        backend: NativeOperatorBackend::Cuda,
        providers: vec![NativeOperatorProviderCatalogRow {
            operation_id: descriptor.id.to_string(),
            operation_contract_version: version,
            operation_fingerprint: descriptor.fingerprint().map_err(|e| e.to_string())?,
            provider_id: "provider.cuda.gated_delta.sigmoid_block.bf16_prefill".into(),
            provider_version: version,
            provider_implementation_fingerprint: provider_source_fingerprint(),
        }],
    };
    catalog.validate()?;
    Ok(catalog)
}
