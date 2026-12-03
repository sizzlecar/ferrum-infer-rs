//! Shared executable-provider descriptor and CPU-only source declaration.
//! Packaging does not initialize CUDA or claim an installed/qualified artifact.
//! The runtime separately verifies its compiled artifact and binds that actual
//! identity plus its prepared native plan into each admitted implementation.

use ferrum_runtime::*;
use ferrum_types::{
    NativeOperatorBackend, NativeOperatorContractVersion, NativeOperatorProviderCatalog,
    NativeOperatorProviderCatalogRow, NATIVE_OPERATOR_PROVIDER_CATALOG_SCHEMA_VERSION,
};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

pub const PROVIDER_ID: &str = "provider.cuda.sage_dense_attention.bf16";
pub const ESTIMATOR_ID: &str = "resource-estimator.cuda.sage_dense_attention.bf16";
pub const NUMERICAL_PROFILE_ID: &str = "cuda.sage_dense_attention.int8qk.fp16pv.bf16.v1";

#[derive(Clone, Copy, Debug)]
pub enum SageDenseOperation {
    Rectangular,
    SharedPrefix,
}
impl SageDenseOperation {
    pub fn contract(self) -> Result<StandardOperationContract, VNextError> {
        match self {
            Self::Rectangular => sage_dense_attention_bf16_contract(),
            Self::SharedPrefix => sage_dense_shared_prefix_attention_bf16_contract(),
        }
    }
    pub fn capability(self) -> &'static str {
        match self {
            Self::Rectangular => SAGE_DENSE_ATTENTION_BF16_CAPABILITY_ID,
            Self::SharedPrefix => SAGE_DENSE_SHARED_PREFIX_ATTENTION_BF16_CAPABILITY_ID,
        }
    }
}
/// Device-independent source identity shared by packaging and execution.
pub fn source_declaration_fingerprint() -> String {
    digest(&[
        b"ferrum.sage-dense-attention.provider-source.v1",
        NUMERICAL_PROFILE_ID.as_bytes(),
        include_bytes!("sage_dense.rs"),
        include_bytes!("../backend/cuda/vnext_ops/tensor_silu/sage_dense.rs"),
        include_bytes!("../backend/cuda/vnext_runtime/tensor_eager/optional_module.rs"),
        include_bytes!("../../native/sage-dense/abi.h"),
        include_bytes!("../../native/sage-dense/boundary.cu"),
        include_bytes!("../../native/sage-dense/source.seed.json"),
        include_bytes!("../../build.rs"),
        include_bytes!("../../build_selected.rs"),
    ])
}

/// The CUDA provider calls this same constructor after verifying its compiled
/// native artifact. Availability is not inferred from this source declaration.
pub fn provider_descriptor(
    device: &DeviceDescriptor,
    operation: SageDenseOperation,
) -> Result<OperationProviderDescriptor, VNextError> {
    let capability = CapabilityId::new(operation.capability())?;
    if !device.capabilities.contains(&capability) {
        return Err(VNextError::UnsupportedOperation {
            node_id: None,
            operation_id: operation.contract()?.descriptor().id.to_string(),
            device_id: device.id.to_string(),
            reason: "dense SageAttention capability is absent".into(),
        });
    }
    descriptor_for_device_id(&device.id, operation)
}

fn descriptor_for_device_id(
    device: &DeviceId,
    operation: SageDenseOperation,
) -> Result<OperationProviderDescriptor, VNextError> {
    let contract = operation.contract()?;
    let (provider, estimator_id) = match operation {
        SageDenseOperation::Rectangular => (PROVIDER_ID, ESTIMATOR_ID),
        SageDenseOperation::SharedPrefix => (
            "provider.cuda.sage_dense_shared_prefix_attention.bf16",
            "resource-estimator.cuda.sage_dense_shared_prefix_attention.bf16",
        ),
    };
    let implementation = source_declaration_fingerprint();
    let estimator = digest(&[estimator_id.as_bytes(), implementation.as_bytes()]);
    let bindings = (0..contract.descriptor().inputs.len())
        .map(|ordinal| {
            ProviderStorageBindingRequirement::new(
                ResolvedValueRole::Input,
                ordinal as u32,
                DynamicStorageRequirement::contiguous(),
            )
        })
        .chain(std::iter::once(ProviderStorageBindingRequirement::new(
            ResolvedValueRole::Output,
            0,
            DynamicStorageRequirement::contiguous(),
        )))
        .collect();
    OperationProviderDescriptor::new(
        ProviderId::new(provider)?,
        contract.descriptor().id.clone(),
        contract.descriptor().fingerprint()?,
        implementation,
        ProviderExecutionSemantics::bitwise_eager_only(),
        ContractVersion::new(1, 0),
        device.clone(),
        BTreeSet::from([CapabilityId::new(operation.capability())?]),
        BTreeSet::new(),
        BTreeSet::new(),
        bindings,
        estimator_id,
        ContractVersion::new(1, 0),
        estimator,
    )
    .map(|descriptor| descriptor.with_fixed_tensor_work(true))
}

/// Project the exact shared descriptor into the device-independent catalog.
/// The placeholder ID is never published as a runtime/device receipt and no
/// synthetic device memory/capability inventory is constructed here.
pub fn provider_catalog_declaration() -> Result<NativeOperatorProviderCatalog, String> {
    let id = DeviceId::new("device.cuda.source_declaration").map_err(|e| e.to_string())?;
    let mut providers = Vec::new();
    for kind in [
        SageDenseOperation::Rectangular,
        SageDenseOperation::SharedPrefix,
    ] {
        let descriptor = descriptor_for_device_id(&id, kind).map_err(|e| e.to_string())?;
        let contract = kind.contract().map_err(|e| e.to_string())?;
        let operation = contract.descriptor();
        providers.push(NativeOperatorProviderCatalogRow {
            operation_id: descriptor.operation_id().to_string(),
            operation_contract_version: NativeOperatorContractVersion::new(
                operation.version.major,
                operation.version.minor,
            ),
            operation_fingerprint: descriptor.operation_fingerprint().to_owned(),
            provider_id: descriptor.provider_id().to_string(),
            provider_version: NativeOperatorContractVersion::new(
                descriptor.version().major,
                descriptor.version().minor,
            ),
            provider_implementation_fingerprint: descriptor
                .provider_implementation_fingerprint()
                .to_owned(),
        });
    }
    let catalog = NativeOperatorProviderCatalog {
        schema_version: NATIVE_OPERATOR_PROVIDER_CATALOG_SCHEMA_VERSION,
        backend: NativeOperatorBackend::Cuda,
        providers,
    };
    catalog.validate()?;
    Ok(catalog)
}

fn digest(parts: &[&[u8]]) -> String {
    let mut hash = Sha256::new();
    for part in parts {
        hash.update((part.len() as u64).to_le_bytes());
        hash.update(part);
    }
    format!("{:x}", hash.finalize())
}
