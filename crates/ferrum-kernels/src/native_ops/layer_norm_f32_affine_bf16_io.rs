//! Shared executable-provider descriptor and CPU-only source declaration.
//! Packaging does not initialize CUDA or claim an installed/qualified artifact.
//! The runtime separately verifies its compiled artifact and binds that actual
//! identity plus its prepared native plan into each admitted implementation.

use ferrum_native_ops::layer_norm_f32_affine_bf16_io::NUMERICAL_IDENTITY;
use ferrum_runtime::*;
use ferrum_types::{
    NativeOperatorBackend, NativeOperatorContractVersion, NativeOperatorProviderCatalog,
    NativeOperatorProviderCatalogRow, NATIVE_OPERATOR_PROVIDER_CATALOG_SCHEMA_VERSION,
};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

pub const PROVIDER_ID: &str = "provider.cuda.layer_norm_f32_affine_bf16_io.native";
pub const ESTIMATOR_ID: &str = "resource-estimator.cuda.layer_norm_f32_affine_bf16_io.native";
pub const NUMERICAL_PROFILE_ID: &str =
    "cuda.layer_norm.f32_affine_bf16_io.cta256.two_pass.no_ftz.v1";

pub fn source_declaration_fingerprint() -> String {
    digest(&[
        NUMERICAL_PROFILE_ID.as_bytes(),
        NUMERICAL_IDENTITY.as_bytes(),
        include_bytes!("layer_norm_f32_affine_bf16_io.rs"),
        include_bytes!("../../../ferrum-native-ops/src/layer_norm_f32_affine_bf16_io.rs"),
        include_bytes!("../backend/cuda/vnext_ops/tensor_silu/layer_norm_f32_affine_bf16_io.rs"),
        include_bytes!("../backend/cuda/vnext_runtime/tensor_eager/optional_module.rs"),
        include_bytes!("../../native/layer-norm-f32-affine-bf16-io/abi.h"),
        include_bytes!("../../native/layer-norm-f32-affine-bf16-io/boundary.cu"),
        include_bytes!("../../native/layer-norm-f32-affine-bf16-io/source.seed.json"),
        include_bytes!("../../build_selected.rs"),
    ])
}

/// The CUDA provider calls this same constructor after verifying its compiled
/// native artifact. Availability is not inferred from this source declaration.
pub fn provider_descriptor(
    device: &DeviceDescriptor,
) -> Result<OperationProviderDescriptor, VNextError> {
    let capability = CapabilityId::new(LAYER_NORM_F32_AFFINE_BF16_IO_CAPABILITY_ID)?;
    if !device.capabilities.contains(&capability) {
        return Err(VNextError::UnsupportedOperation {
            node_id: None,
            operation_id: LAYER_NORM_F32_AFFINE_BF16_IO_OPERATION_ID.into(),
            device_id: device.id.to_string(),
            reason: "BF16 I/O LayerNorm capability is absent".into(),
        });
    }
    descriptor_for_device_id(&device.id)
}

fn descriptor_for_device_id(device: &DeviceId) -> Result<OperationProviderDescriptor, VNextError> {
    let contract = layer_norm_f32_affine_bf16_io_contract()?;
    let implementation = source_declaration_fingerprint();
    let estimator = digest(&[ESTIMATOR_ID.as_bytes(), implementation.as_bytes()]);
    let bindings = (0..3)
        .map(|ordinal| {
            ProviderStorageBindingRequirement::new(
                ResolvedValueRole::Input,
                ordinal,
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
        ProviderId::new(PROVIDER_ID)?,
        contract.descriptor().id.clone(),
        contract.descriptor().fingerprint()?,
        implementation,
        ProviderExecutionSemantics::bitwise_eager_only(),
        ContractVersion::new(1, 0),
        device.clone(),
        BTreeSet::from([CapabilityId::new(
            LAYER_NORM_F32_AFFINE_BF16_IO_CAPABILITY_ID,
        )?]),
        BTreeSet::from([
            WeightFormatId::new("weight-format.safetensors.dense")?,
            WeightFormatId::new("weight-format.comfy.convrot.canonical.v1")?,
        ]),
        BTreeSet::new(),
        bindings,
        ESTIMATOR_ID,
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
    let descriptor = descriptor_for_device_id(&id).map_err(|e| e.to_string())?;
    let contract = layer_norm_f32_affine_bf16_io_contract().map_err(|e| e.to_string())?;
    let operation = contract.descriptor();
    let catalog = NativeOperatorProviderCatalog {
        schema_version: NATIVE_OPERATOR_PROVIDER_CATALOG_SCHEMA_VERSION,
        backend: NativeOperatorBackend::Cuda,
        providers: vec![NativeOperatorProviderCatalogRow {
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
        }],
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

/// Enqueue the locked LayerNorm kernel on the caller's CUDA stream.
///
/// # Safety
/// All device spans and the stream must belong to the current CUDA context.
/// Keep every allocation alive until stream completion. Only the output may be
/// written, and it must not overlap any read operand.
pub unsafe fn launch(
    request: &ferrum_native_ops::layer_norm_f32_affine_bf16_io::Request,
    bindings: &ferrum_native_ops::layer_norm_f32_affine_bf16_io::Bindings,
    stream: *mut std::ffi::c_void,
) -> Result<(), i32> {
    #[cfg(feature = "cuda-layer-norm-f32-affine-bf16-io")]
    {
        unsafe extern "C" {
            fn ferrum_layer_norm_f32_affine_bf16_io_launch(
                request: *const ferrum_native_ops::layer_norm_f32_affine_bf16_io::Request,
                bindings: *const ferrum_native_ops::layer_norm_f32_affine_bf16_io::Bindings,
                stream: *mut std::ffi::c_void,
            ) -> std::ffi::c_int;
        }
        let status =
            unsafe { ferrum_layer_norm_f32_affine_bf16_io_launch(request, bindings, stream) };
        if status == 0 {
            Ok(())
        } else {
            Err(status)
        }
    }
    #[cfg(not(feature = "cuda-layer-norm-f32-affine-bf16-io"))]
    {
        let _ = (request, bindings, stream);
        Err(-3)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn source_catalog_projects_real_descriptor_without_artifact_or_device_bootstrap() {
        let catalog = provider_catalog_declaration().unwrap();
        let mut device = DeviceDescriptor {
            id: DeviceId::new("device.cuda.fixture").unwrap(),
            class: DeviceClass::Accelerator,
            ordinal: 0,
            total_memory_bytes: 1 << 20,
            runtime_implementation_fingerprint: "a".repeat(64),
            capabilities: BTreeSet::from([CapabilityId::new(
                LAYER_NORM_F32_AFFINE_BF16_IO_CAPABILITY_ID,
            )
            .unwrap()]),
            dynamic_storage_profiles: BTreeSet::from([DynamicStorageProfile::new(
                DynamicStorageAllocator::LinearArena,
                DynamicStorageView::Contiguous,
            )
            .unwrap()]),
        };
        let runtime = provider_descriptor(&device).unwrap();
        let row = &catalog.providers[0];
        assert_eq!(
            row.provider_implementation_fingerprint,
            runtime.provider_implementation_fingerprint()
        );
        assert_eq!(row.operation_fingerprint, runtime.operation_fingerprint());
        assert_eq!(row.provider_id, runtime.provider_id().as_str());
        assert!(runtime.supports_fixed_tensor_work());
        assert_eq!(
            catalog.canonical_json_bytes().unwrap(),
            provider_catalog_declaration()
                .unwrap()
                .canonical_json_bytes()
                .unwrap()
        );
        device.capabilities.clear();
        assert!(provider_descriptor(&device).is_err());
    }
}
