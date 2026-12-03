//! Shared device, component catalog and admission policy for Animate-2 inference.
use crate::video_generation::{
    cuda::{VideoCudaFamily, VideoCudaRuntime},
    VideoCudaRuntimeConfig,
};
use anyhow::Result;
use ferrum_kernels::backend::cuda::{vnext_ops::*, vnext_runtime::*};
use ferrum_models::wan::vae::{WanVaeExecution, WanVaePlanCache};
use ferrum_runtime::*;
use ferrum_types::{SpatialAttentionProfile, WanAttentionProfile};
use std::{collections::BTreeMap, sync::Arc};
mod operations;

struct VaeRegistry {
    registry: OperationRuntimeRegistry<CudaDeviceRuntime>,
    plans: WanVaePlanCache<CudaDeviceRuntime>,
    catalog: CapabilityCatalog,
}

pub struct WanCudaComposition {
    pub device: VideoCudaRuntime,
    pub(super) feed_forward_chunk_rows: Option<std::num::NonZeroU32>,
    pub registry: OperationRuntimeRegistry<CudaDeviceRuntime>,
    vae_plans: WanVaePlanCache<CudaDeviceRuntime>,
    vae_alternatives: BTreeMap<u64, VaeRegistry>,
    default_vae_workspace: u64,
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
        Self::assemble(
            device,
            c,
            WanAttentionProfile::Bf16Sdpa,
            false,
            SpatialAttentionProfile::default(),
            &[],
        )
    }
}

impl WanCudaComposition {
    fn assemble(
        device: VideoCudaRuntime,
        c: &VideoCudaRuntimeConfig,
        profile: WanAttentionProfile,
        fused: bool,
        vae_spatial_attention: SpatialAttentionProfile,
        conv_workspaces: &[u64],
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
        let (mut providers, conv_providers) = cuda_vnext_providers_with_policies(
            &device.runtime,
            library,
            sdpa,
            &vendor,
            operations::ORDINARY,
            CudaTensorProviderPolicies {
                convrot: convrot.as_ref(),
                convolution_workspace_limits: conv_workspaces,
                spatial_attention: vae_spatial_attention,
            },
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
        let providers: Vec<Arc<dyn OperationProvider<CudaDeviceRuntime>>> =
            providers.into_iter().map(Arc::from).collect();
        let registry =
            OperationRuntimeRegistry::from_shared_providers(contracts, providers.clone())?;
        let descriptor = device.runtime.descriptor();
        let engine = EngineProviderDescriptor::new(
            ProviderId::new("provider.engine.wan.animate2.product")?,
            ContractVersion::new(1, 0),
            descriptor.runtime_implementation_fingerprint.clone(),
            descriptor.id.clone(),
            descriptor.capabilities.clone(),
        )?;
        let mut vae_alternatives = BTreeMap::new();
        for (&limit, conv) in conv_workspaces.iter().zip(conv_providers) {
            let contracts = operations::vae_contracts()?;
            let mut selected: Vec<_> = providers
                .iter()
                .filter(|provider| {
                    let id = provider.descriptor().operation_id();
                    id.as_str() != CONV2D_BF16_OPERATION_ID
                        && contracts.iter().any(|c| &c.descriptor().id == id)
                })
                .cloned()
                .collect();
            selected.push(Arc::from(conv));
            let registry = OperationRuntimeRegistry::from_shared_providers(contracts, selected)?;
            let catalog = device.materializers.augment_catalog(
                registry.capability_catalog(descriptor.clone(), vec![engine.clone()])?,
            )?;
            let plans = WanVaePlanCache::new(&device.runtime, &catalog, &device.policy);
            vae_alternatives.insert(
                limit,
                VaeRegistry {
                    registry,
                    catalog,
                    plans,
                },
            );
        }
        let catalog = device
            .materializers
            .augment_catalog(registry.capability_catalog(descriptor.clone(), vec![engine])?)?;
        let vae_plans = WanVaePlanCache::new(&device.runtime, &catalog, &device.policy);
        Ok(Self {
            vae_plans,
            vae_alternatives,
            default_vae_workspace: c.workspace_bytes,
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
        Self::with_geometry_workspaces(
            c,
            attention,
            output,
            SpatialAttentionProfile::default(),
            &[],
        )
    }
    pub(super) fn with_geometry_workspaces(
        c: &VideoCudaRuntimeConfig,
        attention: WanAttentionProfile,
        output: crate::ConvRotOutputPolicy,
        vae_spatial_attention: SpatialAttentionProfile,
        conv_workspaces: &[u64],
    ) -> Result<Self> {
        let fused = output.resolve(cuda_cutlass_int8_fused_output_has_bias())?;
        let opaque = match (attention, fused) {
            (WanAttentionProfile::Bf16Sdpa, false) => Self::OPAQUE_MEMORY_PROFILE,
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
            |device, c| {
                Self::assemble(
                    device,
                    c,
                    attention,
                    fused,
                    vae_spatial_attention,
                    conv_workspaces,
                )
            },
        )
    }
    pub fn new(c: &VideoCudaRuntimeConfig) -> Result<Self> {
        VideoCudaRuntime::open(c)
    }
    pub fn vae(&self) -> WanVaeExecution<'_, CudaDeviceRuntime> {
        self.vae_execution(None)
    }
    pub(super) fn vae_with_workspace(
        &self,
        limit: Option<u64>,
    ) -> Result<WanVaeExecution<'_, CudaDeviceRuntime>> {
        let selected = match limit {
            Some(n) if n != self.default_vae_workspace => {
                Some(self.vae_alternatives.get(&n).ok_or_else(|| {
                    anyhow::anyhow!("unregistered Wan VAE convolution workspace {n}")
                })?)
            }
            _ => None,
        };
        Ok(self.vae_execution(selected))
    }
    fn vae_execution<'a>(
        &'a self,
        alternate: Option<&'a VaeRegistry>,
    ) -> WanVaeExecution<'a, CudaDeviceRuntime> {
        let device = &self.device;
        WanVaeExecution {
            runtime: &device.runtime,
            registry: alternate.map_or(&self.registry, |v| &v.registry),
            catalog: alternate.map_or(&self.catalog, |v| &v.catalog),
            policy: &device.policy,
            materializers: &device.materializers,
            host: &device.host,
            plans: alternate.map_or(&self.vae_plans, |v| &v.plans),
        }
    }
}
