//! Shared device, component catalog and admission policy for Animate-2 inference.
use super::assets::{WanPipelineOptions, WanVaePolicy};
use crate::video_generation::{
    cuda::{VideoCudaFamily, VideoCudaRuntime},
    VideoCudaRuntimeConfig,
};
use anyhow::Result;
use ferrum_kernels::backend::cuda::{vnext_ops::*, vnext_runtime::*};
use ferrum_models::wan::vae::{WanVaeDirection, WanVaeExecution, WanVaePlanCache};
use ferrum_runtime::*;
use ferrum_types::{SpatialAttentionProfile, WanAttentionProfile};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};
mod operations;

struct VaeRegistry {
    registry: OperationRuntimeRegistry<CudaDeviceRuntime>,
    plans: WanVaePlanCache<CudaDeviceRuntime>,
    catalog: CapabilityCatalog,
}

pub struct WanCudaComposition {
    pub device: VideoCudaRuntime,
    pub(super) feed_forward_chunk_rows: Option<std::num::NonZeroU32>,
    pub(super) fuse_modulation_layer_norm: bool,
    pub(super) retain_projected_context: bool,
    pub registry: OperationRuntimeRegistry<CudaDeviceRuntime>,
    vae_plans: WanVaePlanCache<CudaDeviceRuntime>,
    vae_alternatives: BTreeMap<WanVaePolicy, VaeRegistry>,
    default_vae_policy: WanVaePolicy,
    pub(super) encoder_plans: super::conditioning::EncoderPlans,
    pub(super) projection_plans: super::dit::ProjectionPlans,
    pub(super) block_plans: super::dit::BlockPlans,
    pub catalog: CapabilityCatalog,
}
impl VideoCudaFamily for WanCudaComposition {
    const OPAQUE_MEMORY_PROFILE: &'static str = "wan.animate2.product.cuda.v1";
    // Generation, cache transfer and weight initialization can overlap.
    const MAXIMUM_STREAMS: usize = 3;
    fn configure_device(config: &mut CudaDeviceRuntimeConfig) -> Result<()> {
        if cfg!(feature = "cuda-layer-norm-f32-affine-bf16-io") {
            config.capabilities.insert(CapabilityId::new(
                LAYER_NORM_F32_AFFINE_BF16_IO_CAPABILITY_ID,
            )?);
        }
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
        vae_policies: &[WanVaePolicy],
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
        let default_vae_policy = WanVaePolicy {
            workspace_bytes: c.workspace_bytes,
            spatial_attention: vae_spatial_attention,
        };
        let conv_limits: Vec<_> = vae_policies
            .iter()
            .map(|p| p.workspace_bytes)
            .filter(|&n| n != c.workspace_bytes)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let strict_default = vae_spatial_attention.strict_profile().unwrap_or_default();
        let spatial_profiles: Vec<_> = vae_policies
            .iter()
            .filter_map(|p| p.spatial_attention.strict_profile())
            .filter(|&p| p != strict_default)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let (mut providers, conv_providers, spatial_providers) =
            cuda_vnext_providers_with_spatial_alternatives(
                &device.runtime,
                library,
                sdpa,
                &vendor,
                operations::ORDINARY,
                CudaTensorProviderPolicies {
                    convrot: convrot.as_ref(),
                    convolution_workspace_limits: &conv_limits,
                    spatial_attention: strict_default,
                },
                &spatial_profiles,
            )?;
        providers.push(cuda_vnext_dense_f32_provider(&device.runtime)?);
        let mut contracts = operations::contracts()?;
        #[cfg(feature = "cuda-layer-norm-f32-affine-bf16-io")]
        {
            providers.push(cuda_vnext_layer_norm_f32_affine_bf16_io_provider(
                &device.runtime,
                c.native_bytes,
            )?);
            contracts.push(Box::new(layer_norm_f32_affine_bf16_io_contract()?));
        }
        if Self::needs_fused_spatial(vae_spatial_attention, vae_policies) {
            providers.push(cuda_vnext_cutlass_spatial_bf16_provider(
                &device.runtime,
                c.native_bytes,
            )?);
            contracts.push(Box::new(spatial_attention_fused_bf16_contract()?));
        }
        let plans_for = |catalog: &CapabilityCatalog, profile| {
            let plans = WanVaePlanCache::new(&device.runtime, catalog, &device.policy);
            if profile == SpatialAttentionProfile::CutlassBf16 {
                plans.with_fused_spatial_attention()
            } else {
                plans
            }
        };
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
        let conv_by_limit: BTreeMap<_, Arc<dyn OperationProvider<CudaDeviceRuntime>>> = conv_limits
            .into_iter()
            .zip(conv_providers.into_iter().map(Arc::from))
            .collect();
        let spatial_by_profile: BTreeMap<_, Arc<dyn OperationProvider<CudaDeviceRuntime>>> =
            spatial_profiles
                .into_iter()
                .zip(spatial_providers.into_iter().map(Arc::from))
                .collect();
        for &policy in vae_policies.iter().filter(|&&p| p != default_vae_policy) {
            let mut contracts = operations::vae_contracts()?;
            if policy.spatial_attention == SpatialAttentionProfile::CutlassBf16 {
                contracts.push(Box::new(spatial_attention_fused_bf16_contract()?));
            }
            let selected = providers
                .iter()
                .filter(|provider| {
                    contracts
                        .iter()
                        .any(|c| &c.descriptor().id == provider.descriptor().operation_id())
                })
                .map(|provider| {
                    let replacement = match provider.descriptor().operation_id().as_str() {
                        CONV2D_BF16_OPERATION_ID => conv_by_limit.get(&policy.workspace_bytes),
                        SPATIAL_ATTENTION_BF16_OPERATION_ID => {
                            spatial_by_profile.get(&policy.spatial_attention)
                        }
                        _ => None,
                    };
                    Arc::clone(replacement.unwrap_or(provider))
                })
                .collect();
            let registry = OperationRuntimeRegistry::from_shared_providers(contracts, selected)?;
            let catalog = device.materializers.augment_catalog(
                registry.capability_catalog(descriptor.clone(), vec![engine.clone()])?,
            )?;
            let plans = plans_for(&catalog, policy.spatial_attention);
            vae_alternatives.insert(
                policy,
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
        let vae_plans = plans_for(&catalog, vae_spatial_attention);
        Ok(Self {
            vae_plans,
            vae_alternatives,
            default_vae_policy,
            device,
            registry,
            feed_forward_chunk_rows: None,
            retain_projected_context: false,
            fuse_modulation_layer_norm: cfg!(feature = "cuda-layer-norm-f32-affine-bf16-io"),
            encoder_plans: Default::default(),
            projection_plans: Default::default(),
            block_plans: Default::default(),
            catalog,
        })
    }
}
impl WanCudaComposition {
    fn needs_fused_spatial(default: SpatialAttentionProfile, policies: &[WanVaePolicy]) -> bool {
        default == SpatialAttentionProfile::CutlassBf16
            || policies
                .iter()
                .any(|p| p.spatial_attention == SpatialAttentionProfile::CutlassBf16)
    }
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
        Self::with_vae_policies(
            c,
            attention,
            output,
            SpatialAttentionProfile::default(),
            &[],
        )
    }
    pub(super) fn with_vae_policies(
        c: &VideoCudaRuntimeConfig,
        attention: WanAttentionProfile,
        output: crate::ConvRotOutputPolicy,
        vae_spatial_attention: SpatialAttentionProfile,
        vae_policies: &[WanVaePolicy],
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
                Self::configure_device(d)?;
                if Self::needs_fused_spatial(vae_spatial_attention, vae_policies) {
                    anyhow::ensure!(cfg!(feature = "cuda-cutlass-spatial-bf16-attention"), "cutlass_bf16 requires the cuda-cutlass-spatial-bf16-attention build and its pinned native artifact");
                    d.capabilities.insert(CapabilityId::new(
                        SPATIAL_ATTENTION_FUSED_BF16_CAPABILITY_ID,
                    )?);
                }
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
                    vae_policies,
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
    pub(super) fn vae_for(
        &self,
        options: WanPipelineOptions,
        direction: WanVaeDirection,
    ) -> Result<WanVaeExecution<'_, CudaDeviceRuntime>> {
        let policy = options.vae_policy(direction, self.default_vae_policy.workspace_bytes);
        let selected = if policy == self.default_vae_policy {
            None
        } else {
            Some(
                self.vae_alternatives
                    .get(&policy)
                    .ok_or_else(|| anyhow::anyhow!("unregistered Wan VAE policy {policy:?}"))?,
            )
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
