//! Shared device, component catalog and admission policy for Animate-2 inference.
use crate::video_generation::{
    cuda::{VideoCudaFamily, VideoCudaRuntime},
    VideoCudaRuntimeConfig,
};
use anyhow::Result;
use ferrum_kernels::backend::cuda::{vnext_ops::*, vnext_runtime::*};
use ferrum_models::wan::vae::{WanVaeExecution, WanVaePlanCache};
use ferrum_runtime::*;
use ferrum_types::WanAttentionProfile;
mod operations;

pub struct WanCudaComposition {
    pub device: VideoCudaRuntime,
    pub(super) feed_forward_chunk_rows: Option<std::num::NonZeroU32>,
    pub registry: OperationRuntimeRegistry<CudaDeviceRuntime>,
    vae_plans: WanVaePlanCache<CudaDeviceRuntime>,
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
        Self::assemble(device, c, WanAttentionProfile::Bf16Sdpa)
    }
}

struct SageComposition(WanCudaComposition);
impl VideoCudaFamily for SageComposition {
    const OPAQUE_MEMORY_PROFILE: &'static str = "wan.animate2.product.cuda.sage_dense_v1";
    const MAXIMUM_STREAMS: usize = WanCudaComposition::MAXIMUM_STREAMS;
    fn configure_device(d: &mut CudaDeviceRuntimeConfig) -> Result<()> {
        anyhow::ensure!(cfg!(feature = "cuda-sage-dense-attention"),"sage_dense_v1 requires the cuda-sage-dense-attention build and its pinned SM120 native artifact");
        d.capabilities
            .insert(CapabilityId::new(SAGE_DENSE_ATTENTION_BF16_CAPABILITY_ID)?);
        d.capabilities.insert(CapabilityId::new(
            SAGE_DENSE_SHARED_PREFIX_ATTENTION_BF16_CAPABILITY_ID,
        )?);
        Ok(())
    }
    fn register_providers(device: VideoCudaRuntime, c: &VideoCudaRuntimeConfig) -> Result<Self> {
        WanCudaComposition::assemble(device, c, WanAttentionProfile::SageDenseV1).map(Self)
    }
}
impl WanCudaComposition {
    fn assemble(
        device: VideoCudaRuntime,
        c: &VideoCudaRuntimeConfig,
        profile: WanAttentionProfile,
    ) -> Result<Self> {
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
        let mut contracts = operations::contracts()?;
        if profile == WanAttentionProfile::SageDenseV1 {
            let config = CudaSageDenseConfig {
                opaque_memory_bytes: c.native_bytes,
                opaque_memory_profile: "wan.animate2.sage_dense_v1".into(),
            };
            providers.push(cuda_vnext_sage_dense_provider(&device.runtime, &config)?);
            providers.push(cuda_vnext_sage_dense_shared_prefix_provider(
                &device.runtime,
                &config,
            )?);
            contracts.push(Box::new(sage_dense_attention_bf16_contract()?));
            contracts.push(Box::new(sage_dense_shared_prefix_attention_bf16_contract()?));
        }
        let registry = OperationRuntimeRegistry::new(contracts, providers)?;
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
        let vae_plans = WanVaePlanCache::new(&device.runtime, &catalog, &device.policy);
        Ok(Self {
            vae_plans,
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
    pub fn with_attention(
        c: &VideoCudaRuntimeConfig,
        profile: WanAttentionProfile,
    ) -> Result<Self> {
        match profile {
            WanAttentionProfile::Bf16Sdpa => Self::new(c),
            WanAttentionProfile::SageDenseV1 => {
                VideoCudaRuntime::open::<SageComposition>(c).map(|s| s.0)
            }
        }
    }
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
            plans: &self.vae_plans,
        }
    }
}
