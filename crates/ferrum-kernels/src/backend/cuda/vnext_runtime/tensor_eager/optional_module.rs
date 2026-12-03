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
        if identity.is_empty() || identity.len() > 256 || !identity.is_ascii() || bytes == 0 {
            return Err(CudaDeviceRuntimeError::contract(
                "invalid dense Sage static module policy",
            ));
        }
        let owner = self.tensor_eager.as_ref().ok_or_else(|| {
            CudaDeviceRuntimeError::contract("dense Sage requires a bounded tensor runtime")
        })?;
        let mut slot = owner
            .sage_module
            .lock()
            .map_err(|_| CudaDeviceRuntimeError::contract("dense Sage module owner poisoned"))?;
        if let Some(installation) = slot.as_ref() {
            if installation.identity != identity || installation.capacity.bytes() != bytes {
                return Err(CudaDeviceRuntimeError::contract(
                    "dense Sage module policy differs from the active installation",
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
