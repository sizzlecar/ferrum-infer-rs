//! Shared device, component catalog and admission policy for Animate-2 inference.
use crate::video_generation::{
    cuda::{VideoCudaFamily, VideoCudaRuntime},
    VideoCudaRuntimeConfig,
};
use anyhow::Result;
use ferrum_kernels::backend::cuda::{vnext_ops::*, vnext_runtime::*};
use ferrum_models::wan::vae::WanVaeExecution;
use ferrum_runtime::*;
mod operations;

pub struct WanCudaComposition {
    pub device: VideoCudaRuntime,
    pub(super) feed_forward_chunk_rows: Option<std::num::NonZeroU32>,
    pub registry: OperationRuntimeRegistry<CudaDeviceRuntime>,
    pub(super) encoder_plans: super::conditioning::EncoderPlans,
    pub(super) projection_plans: super::dit::ProjectionPlans,
    pub(super) block_plans: super::dit::BlockPlans,
    pub catalog: CapabilityCatalog,
}
impl VideoCudaFamily for WanCudaComposition {
    const OPAQUE_MEMORY_PROFILE: &'static str = "wan.animate2.product.cuda.v1";
    // The generation and cache transfer actors can overlap a static weight initialization.
    const MAXIMUM_STREAMS: usize = 3;

    fn configure_device(_: &mut CudaDeviceRuntimeConfig) -> Result<()> {
        Ok(())
    }

    fn register_providers(device: VideoCudaRuntime, c: &VideoCudaRuntimeConfig) -> Result<Self> {
        let cudnn = CudaCudnnConfig {
            library_path: c.library()?.to_owned(),
            dependency_libraries: c.cudnn_dependencies.clone(),
            opaque_memory_bytes: c.cudnn_opaque_bytes,
            workspace_limit_bytes: c.workspace_bytes,
            opaque_memory_profile: "wan.animate2.product.cudnn.v1".into(),
        };
        let mut providers = cuda_vnext_tensor_providers_with_cudnn_selection(
            &device.runtime,
            if c.cudnn_library.is_none() {
                CudnnLibrarySelection::Discovered(&cudnn)
            } else {
                (&cudnn).into()
            },
            Some(CudnnSdpaPlanPolicy {
                maximum_plans: c.maximum_native_plans,
                maximum_live_bindings: c.maximum_native_bindings,
                opaque_memory_bytes: c.plan_cache_bytes,
                workspace_limit_bytes: c.workspace_bytes,
            }),
            &[
                CudaCudnnOperation::Conv2dBf16,
                CudaCudnnOperation::CrossAttentionBf16,
                CudaCudnnOperation::SharedPrefixAttentionBf16,
            ],
            operations::ORDINARY,
        )?;
        providers.push(cuda_vnext_dense_f32_provider(&device.runtime)?);
        let registry = OperationRuntimeRegistry::new(operations::contracts()?, providers)?;
        let descriptor = device.runtime.descriptor();
        let engine = EngineProviderDescriptor::new(
            ProviderId::new("provider.engine.wan.animate2.product")?,
            ContractVersion::new(1, 0),
            descriptor.runtime_implementation_fingerprint.clone(),
            descriptor.id.clone(),
            descriptor.capabilities.clone(),
        )?;
        let catalog = device
            .materializers
            .augment_catalog(registry.capability_catalog(descriptor.clone(), vec![engine])?)?;
        Ok(Self {
            device,
            registry,
            feed_forward_chunk_rows: None,
            encoder_plans: Default::default(),
            projection_plans: Default::default(),
            block_plans: Default::default(),
            catalog,
        })
    }
}
impl WanCudaComposition {
    pub fn new(c: &VideoCudaRuntimeConfig) -> Result<Self> {
        VideoCudaRuntime::open(c)
    }
    pub fn vae(&self) -> WanVaeExecution<'_, CudaDeviceRuntime> {
        let device = &self.device;
        WanVaeExecution {
            runtime: &device.runtime,
            registry: &self.registry,
            catalog: &self.catalog,
            policy: &device.policy,
            materializers: &device.materializers,
            host: &device.host,
        }
    }
}
