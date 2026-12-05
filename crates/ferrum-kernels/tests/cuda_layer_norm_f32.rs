#![cfg(feature = "cuda")]
#[path = "support/layer_norm_f32_component.rs"]
mod fixture;
use ferrum_kernels::backend::cuda::{
    vnext_ops::{cuda_tensor_runtime_config, cuda_vnext_tensor_providers, CudaTensorOperation},
    vnext_runtime::{CudaDeviceRuntime, CudaTensorRuntimeConfig},
};
use ferrum_runtime::*;
use std::sync::{Arc, Mutex};
static GPU: Mutex<()> = Mutex::new(());
#[test]
#[ignore = "requires configured CUDA host and pinned native operator-set lock"]
fn stored_f32_layer_norm_executes_two_pass_stats_without_half_or_fused_affine() {
    let _guard = GPU.lock().unwrap_or_else(|p| p.into_inner());
    let (runtime, registry, catalog, materializers) = composition(false);
    fixture::run(runtime, &registry, &catalog, &materializers);
}

#[cfg(feature = "cuda-layer-norm-f32-affine-bf16-io")]
#[test]
#[ignore = "requires configured CUDA host and pinned mixed-storage LayerNorm package"]
fn mixed_bf16_io_matches_the_three_node_f32_layer_norm() {
    let _guard = GPU.lock().unwrap_or_else(|p| p.into_inner());
    let (runtime, registry, catalog, materializers) = composition(true);
    fixture::compare_bf16(
        runtime,
        &registry,
        &catalog,
        &materializers,
        Some(LAYER_NORM_F32_AFFINE_BF16_IO_OPERATION_ID),
    );
}

fn composition(
    mixed: bool,
) -> (
    Arc<CudaDeviceRuntime>,
    OperationRuntimeRegistry<CudaDeviceRuntime>,
    CapabilityCatalog,
    WeightMaterializerRegistry,
) {
    let device = cuda_tensor_runtime_config(0, fixture::id("device.cuda.0")).unwrap();
    #[cfg(feature = "cuda-layer-norm-f32-affine-bf16-io")]
    let device = {
        let mut device = device;
        if mixed {
            device
                .capabilities
                .insert(CapabilityId::new(LAYER_NORM_F32_AFFINE_BF16_IO_CAPABILITY_ID).unwrap());
        }
        device
    };
    let runtime = Arc::new(
        CudaDeviceRuntime::new_tensor_eager(CudaTensorRuntimeConfig {
            device,
            usable_memory_bytes: 1 << 30,
            bootstrap_memory_bytes: 256 << 20,
            stream_memory_bytes: 16 << 20,
            maximum_streams: 2,
            maximum_in_flight_per_stream: 1,
            maximum_commands_per_submission: 64,
            opaque_memory_profile: "unqualified-layer-norm-f32-fixture-v1".into(),
        })
        .unwrap(),
    );
    let mut operations = vec![CudaTensorOperation::LayerNormF32];
    let mut contracts: Vec<Box<dyn OperationContract>> =
        vec![Box::new(layer_norm_f32_contract().unwrap())];
    if mixed {
        operations.extend([
            CudaTensorOperation::CastBf16ToF32,
            CudaTensorOperation::CastF32ToBf16,
        ]);
        contracts.extend([
            Box::new(cast_bf16_to_f32_contract().unwrap()) as Box<dyn OperationContract>,
            Box::new(cast_f32_to_bf16_contract().unwrap()),
        ]);
    }
    let providers = cuda_vnext_tensor_providers(&runtime, &operations).unwrap();
    #[cfg(feature = "cuda-layer-norm-f32-affine-bf16-io")]
    let providers = {
        let mut providers = providers;
        if mixed {
            use ferrum_kernels::backend::cuda::vnext_ops::cuda_vnext_layer_norm_f32_affine_bf16_io_provider;
            contracts.push(Box::new(layer_norm_f32_affine_bf16_io_contract().unwrap()));
            providers.push(
                cuda_vnext_layer_norm_f32_affine_bf16_io_provider(&runtime, 16 << 20).unwrap(),
            );
        }
        providers
    };
    let registry = OperationRuntimeRegistry::new(contracts, providers).unwrap();
    let materializers = WeightMaterializerRegistry::identity_only().unwrap();
    let d = runtime.descriptor();
    let engine = EngineProviderDescriptor::new(
        fixture::id("provider.engine.layer_norm_f32.fixture"),
        ContractVersion::new(1, 0),
        d.runtime_implementation_fingerprint.clone(),
        d.id.clone(),
        d.capabilities.clone(),
    )
    .unwrap();
    let catalog = materializers
        .augment_catalog(
            registry
                .capability_catalog(d.clone(), vec![engine])
                .unwrap(),
        )
        .unwrap();
    (runtime, registry, catalog, materializers)
}
