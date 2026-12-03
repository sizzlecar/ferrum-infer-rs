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
    // Generation, cache transfer and weight initialization can overlap.
    const MAXIMUM_STREAMS: usize = 3;
    fn configure_device(_: &mut CudaDeviceRuntimeConfig) -> Result<()> {
        Ok(())
    }
    fn register_providers(device: VideoCudaRuntime, c: &VideoCudaRuntimeConfig) -> Result<Self> {
        Self::assemble(device, c, WanAttentionProfile::Bf16Sdpa, false)
    }
}

impl WanCudaComposition {
    fn assemble(
        device: VideoCudaRuntime,
        c: &VideoCudaRuntimeConfig,
        profile: WanAttentionProfile,
        fused: bool,
    ) -> Result<Self> {
        let cudnn = CudaCudnnConfig {
            library_path: c.library()?.to_owned(),
            dependency_libraries: c.cudnn_dependencies.clone(),
            opaque_memory_bytes: c.cudnn_opaque_bytes,
            workspace_limit_bytes: c.workspace_bytes,
            opaque_memory_profile: "wan.animate2.product.cudnn.v1".into(),
        };
        let library = if c.cudnn_library.is_none() {
            CudnnLibrarySelection::Discovered(&cudnn)
        } else {
            (&cudnn).into()
        };
        let sdpa = Some(CudnnSdpaPlanPolicy {
            maximum_plans: c.maximum_native_plans,
            maximum_live_bindings: c.maximum_native_bindings,
            opaque_memory_bytes: c.plan_cache_bytes,
            workspace_limit_bytes: c.workspace_bytes,
        });
        let vendor = [
            CudaCudnnOperation::Conv2dBf16,
            CudaCudnnOperation::CrossAttentionBf16,
            CudaCudnnOperation::SharedPrefixAttentionBf16,
        ];
        let convrot = fused.then(|| CudaConvRotFusedOutputConfig {
            opaque_memory_bytes: crate::ConvRotOutputPolicy::CutlassFused.additional_opaque_bytes(),
            opaque_memory_profile: "cutlass_int8_fused_output_v1".into(),
        });
        let mut providers = cuda_vnext_tensor_providers_with_cudnn_and_fused_convrot(
            &device.runtime,
            library,
            sdpa,
            &vendor,
            operations::ORDINARY,
            convrot.as_ref(),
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
        Self::with_policies(c, profile, crate::ConvRotOutputPolicy::Separate)
    }
    pub fn with_policies(
        c: &VideoCudaRuntimeConfig,
        attention: WanAttentionProfile,
        output: crate::ConvRotOutputPolicy,
    ) -> Result<Self> {
        let fused = output.resolve(cuda_cutlass_int8_fused_output_has_bias())?;
        let opaque = match (attention, fused) {
            (WanAttentionProfile::Bf16Sdpa, false) => return Self::new(c),
            (WanAttentionProfile::Bf16Sdpa, true) => "wan.animate2.product.cuda.cutlass_w8",
            (WanAttentionProfile::SageDenseV1, false) => "wan.animate2.product.cuda.sage_dense_v1",
            (WanAttentionProfile::SageDenseV1, true) => {
                "wan.animate2.product.cuda.sage_dense_v1.cutlass_w8"
            }
        };
        VideoCudaRuntime::open_with(
            c,
            opaque,
            Self::MAXIMUM_STREAMS,
            |d| {
                if attention == WanAttentionProfile::SageDenseV1 {
                    anyhow::ensure!(cfg!(feature = "cuda-sage-dense-attention"), "sage_dense_v1 requires the cuda-sage-dense-attention build and its pinned SM120 native artifact");
                    d.capabilities
                        .insert(CapabilityId::new(SAGE_DENSE_ATTENTION_BF16_CAPABILITY_ID)?);
                    d.capabilities.insert(CapabilityId::new(
                        SAGE_DENSE_SHARED_PREFIX_ATTENTION_BF16_CAPABILITY_ID,
                    )?);
                }
                if fused {
                    cuda_tensor_runtime_config_enable_cutlass_int8_fused_output(d)?;
                }
                Ok(())
            },
            |device, c| Self::assemble(device, c, attention, fused),
        )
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
