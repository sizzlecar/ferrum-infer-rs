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
impl CudaDeviceRuntime {
    pub(crate) fn retain_dense_sage_module(
        &self,
        identity: &str,
        bytes: u64,
    ) -> Result<Arc<CudaOptionalModuleRetention>, CudaDeviceRuntimeError> {
        self.retain_optional_attention_module(identity, bytes, false)
    }
    pub(crate) fn retain_spatial_fmha_module(
        &self,
        identity: &str,
        bytes: u64,
    ) -> Result<Arc<CudaOptionalModuleRetention>, CudaDeviceRuntimeError> {
        self.retain_optional_attention_module(identity, bytes, true)
    }
    fn retain_optional_attention_module(
        &self,
        identity: &str,
        bytes: u64,
        spatial: bool,
    ) -> Result<Arc<CudaOptionalModuleRetention>, CudaDeviceRuntimeError> {
        if identity.is_empty() || identity.len() > 256 || !identity.is_ascii() || bytes == 0 {
            return Err(CudaDeviceRuntimeError::contract(
                "invalid optional CUDA attention static module policy",
            ));
        }
        let owner = self.tensor_eager.as_ref().ok_or_else(|| {
            CudaDeviceRuntimeError::contract(
                "optional CUDA attention requires a bounded tensor runtime",
            )
        })?;
        let slot = if spatial {
            &owner.spatial_fmha_module
        } else {
            &owner.sage_module
        };
        let mut slot = slot.lock().map_err(|_| {
            CudaDeviceRuntimeError::contract("optional CUDA attention module owner poisoned")
        })?;
        if let Some(installation) = slot.as_ref() {
            if installation.identity != identity || installation.capacity.bytes() != bytes {
                return Err(CudaDeviceRuntimeError::contract(
                    "optional CUDA attention module policy differs from the active installation",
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
