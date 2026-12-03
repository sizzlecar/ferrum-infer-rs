//! One composition-independent installation per optional native package and CUDA context.
use super::*;

/// A static CUDART image occupies the context after the last provider drops.
/// Without a proven module unload the capacity claim survives that transition.
pub(crate) struct CudaOptionalModuleRetention {
    context: Arc<CudaContext>,
    identity: String,
    capacity: std::mem::ManuallyDrop<DeviceCapacityRetention>,
}
impl CudaOptionalModuleRetention {
    pub(crate) fn context(&self) -> &Arc<CudaContext> {
        &self.context
    }
}
enum NativeModule {
    DenseSage,
    SpatialFmha,
    LayerNorm,
}

impl CudaDeviceRuntime {
    pub(crate) fn retain_dense_sage_module(
        &self,
        identity: &str,
        bytes: u64,
    ) -> Result<Arc<CudaOptionalModuleRetention>, CudaDeviceRuntimeError> {
        self.retain_optional_module(identity, bytes, NativeModule::DenseSage)
    }
    pub(crate) fn retain_spatial_fmha_module(
        &self,
        identity: &str,
        bytes: u64,
    ) -> Result<Arc<CudaOptionalModuleRetention>, CudaDeviceRuntimeError> {
        self.retain_optional_module(identity, bytes, NativeModule::SpatialFmha)
    }
    pub(crate) fn retain_layer_norm_module(
        &self,
        identity: &str,
        bytes: u64,
    ) -> Result<Arc<CudaOptionalModuleRetention>, CudaDeviceRuntimeError> {
        self.retain_optional_module(identity, bytes, NativeModule::LayerNorm)
    }
    fn retain_optional_module(
        &self,
        identity: &str,
        bytes: u64,
        kind: NativeModule,
    ) -> Result<Arc<CudaOptionalModuleRetention>, CudaDeviceRuntimeError> {
        if identity.is_empty() || identity.len() > 256 || !identity.is_ascii() || bytes == 0 {
            return Err(CudaDeviceRuntimeError::contract(
                "invalid optional CUDA static module policy",
            ));
        }
        let owner = self.tensor_eager.as_ref().ok_or_else(|| {
            CudaDeviceRuntimeError::contract("optional CUDA requires a bounded tensor runtime")
        })?;
        let slot = match kind {
            NativeModule::DenseSage => &owner.sage_module,
            NativeModule::SpatialFmha => &owner.spatial_fmha_module,
            NativeModule::LayerNorm => &owner.layer_norm_module,
        };
        let mut slot = slot
            .lock()
            .map_err(|_| CudaDeviceRuntimeError::contract("optional CUDA module owner poisoned"))?;
        if let Some(installation) = slot.as_ref() {
            if installation.identity != identity || installation.capacity.bytes() != bytes {
                return Err(CudaDeviceRuntimeError::contract(
                    "optional CUDA module policy differs from the active installation",
                ));
            }
            return Ok(Arc::clone(installation));
        }
        let capacity = owner
            .capacity
            .reserve(DeviceOpaqueMemoryKind::Bootstrap, bytes)
            .map_err(CudaDeviceRuntimeError::capacity)?;
        let installation = Arc::new(CudaOptionalModuleRetention {
            context: Arc::clone(&self.context),
            identity: identity.to_owned(),
            capacity: std::mem::ManuallyDrop::new(capacity),
        });
        *slot = Some(Arc::clone(&installation));
        Ok(installation)
    }
}
