//! FastH3's CUDA capabilities and operation providers.
use crate::video_generation::cuda::{VideoCudaFamily, VideoCudaRuntime};
pub use crate::video_generation::VideoCudaRuntimeConfig as FastH3CudaConfig;
use anyhow::Result;
use ferrum_kernels::{
    backend::cuda::{vnext_ops::*, vnext_runtime::*},
    native_ops::sage_vsa_fp4::{CheckedVsaRegions, SageVsaFp4Config},
};
use ferrum_runtime::*;
use std::sync::Arc;
mod operations;

/// These are the original runtime, account and provider objects. Registries
/// differ only by their immutable VSA region interpretation, never by a new
/// device allocator or an additional NVFP4/PTX/cuDNN module installation.
pub struct FastH3CudaComposition {
    device: VideoCudaRuntime,
    providers: Vec<Arc<dyn OperationProvider<CudaDeviceRuntime>>>,
    sage: SageVsaFp4Config,
}
impl VideoCudaFamily for FastH3CudaComposition {
    const OPAQUE_MEMORY_PROFILE: &'static str = "fast_h3.product.cuda.v1";
    // FastH3 overlaps its retained worker lane and its initialization lane.
    const MAXIMUM_STREAMS: usize = 2;

    fn configure_device(device: &mut CudaDeviceRuntimeConfig) -> Result<()> {
        cuda_tensor_runtime_enable_cutlass_nvfp4(device)?;
        cuda_tensor_runtime_enable_sage_vsa_fp4_regions(device)?;
        cuda_tensor_runtime_enable_sage_vsa_fp4_quantize(device)?;
        Ok(())
    }
    fn register_providers(device: VideoCudaRuntime, c: &FastH3CudaConfig) -> Result<Self> {
        let runtime = &device.runtime;
        let vendor = [
            CudaCudnnOperation::Conv2dBf16,
            CudaCudnnOperation::Conv2dF32,
            CudaCudnnOperation::Conv3dF32,
            CudaCudnnOperation::ConvTranspose2dF32,
            CudaCudnnOperation::StructuredAttentionBf16,
            CudaCudnnOperation::SegmentedAttentionBf16,
            CudaCudnnOperation::CrossAttentionBf16,
            CudaCudnnOperation::CausalGqaBf16,
        ];
        let cudnn = CudaCudnnConfig {
            library_path: c.library()?.to_owned(),
            dependency_libraries: c.cudnn_dependencies.clone(),
            opaque_memory_bytes: c.cudnn_opaque_bytes,
            workspace_limit_bytes: c.workspace_bytes,
            opaque_memory_profile: "fast_h3.product.cudnn.v1".into(),
        };
        let mut providers = cuda_vnext_tensor_providers_with_cudnn_selection(
            runtime,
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
            &vendor,
            operations::ORDINARY,
        )?;
        providers.push(cuda_vnext_dense_bf16_provider(runtime)?);
        let sage = SageVsaFp4Config {
            opaque_memory_bytes: c.native_bytes,
            opaque_memory_profile: "fast_h3.product.sage.v1".into(),
        };
        providers.push(cuda_vnext_sparse_fp4_qkv_quantize_bf16_provider(
            runtime, &sage,
        )?);
        providers.extend(cuda_vnext_nvfp4_bf16_providers(
            runtime,
            &CutlassNvfp4Config {
                opaque_memory_bytes: c.native_bytes,
                opaque_memory_profile: "fast_h3.product.nvfp4.v1".into(),
            },
        )?);
        Ok(Self {
            device,
            providers: providers.into_iter().map(Arc::from).collect(),
            sage,
        })
    }
}

impl FastH3CudaComposition {
    pub fn new(c: &FastH3CudaConfig) -> Result<Self> {
        VideoCudaRuntime::open(c)
    }
    pub fn registry(
        &self,
        regions: Option<Arc<CheckedVsaRegions>>,
    ) -> Result<Arc<OperationRuntimeRegistry<CudaDeviceRuntime>>> {
        let with_regions = regions.is_some();
        let mut providers = self.providers.clone();
        if let Some(regions) = regions {
            providers.push(Arc::from(
                cuda_vnext_sparse_fp4_attention_region_topk_provider(
                    &self.runtime,
                    &self.sage,
                    regions,
                )?,
            ));
        }
        Ok(Arc::new(OperationRuntimeRegistry::from_shared_providers(
            operations::contracts(with_regions)?,
            providers,
        )?))
    }
    pub fn catalog(
        &self,
        registry: &OperationRuntimeRegistry<CudaDeviceRuntime>,
    ) -> Result<CapabilityCatalog> {
        let d = self.runtime.descriptor();
        let engine = EngineProviderDescriptor::new(
            ProviderId::new("provider.engine.fast_h3.product")?,
            ContractVersion::new(1, 0),
            d.runtime_implementation_fingerprint.clone(),
            d.id.clone(),
            d.capabilities.clone(),
        )?;
        Ok(self
            .materializers
            .augment_catalog(registry.capability_catalog(d.clone(), vec![engine])?)?)
    }
}

impl std::ops::Deref for FastH3CudaComposition {
    type Target = VideoCudaRuntime;
    fn deref(&self) -> &Self::Target {
        &self.device
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires CUDA SM120, pinned native operator lock and explicit cuDNN libraries; validates shared provider installation, not inference"]
    fn shared_cuda_composition_initializes_all_stage_provider_owners() {
        let library = std::env::var_os("FERRUM_TEST_CUDNN_LIBRARY")
            .expect("explicit test cuDNN library")
            .into();
        let dependencies = std::env::var_os("FERRUM_TEST_CUDNN_DEPENDENCIES")
            .map(|value| std::env::split_paths(&value).collect())
            .unwrap_or_default();
        let config = FastH3CudaConfig::rtx5090(library, dependencies);
        let composition = FastH3CudaComposition::new(&config).unwrap();
        let registry = composition.registry(None).unwrap();
        let _catalog = composition.catalog(&registry).unwrap();
        let actor = ferrum_execution::TensorSerialActor::new(composition.runtime.clone()).unwrap();
        assert!(!actor.is_failed());
        assert_eq!(composition.host.usage().unwrap().committed_bytes(), 0);
        drop((actor, registry));
        drop(composition);
    }
}
