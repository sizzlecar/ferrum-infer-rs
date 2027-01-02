//! CUDA allocation ownership, pool observations and checked retained regions.

use super::*;

pub(super) struct CudaAllocation {
    pub(super) _base: Option<CudaSlice<u8>>,
    pub(super) idle_allocation_return: Option<idle_allocations::AllocationReturn>,
    pub(super) aligned_ptr: cudarc::driver::sys::CUdeviceptr,
    pub(super) requested_bytes: u64,
    pub(super) _tensor_owner: Option<Arc<tensor_eager::TensorEagerState>>,
}

/// Read-only observations of an allocator pool. This does
/// not identify a Ferrum capacity owner or certify physical reclamation.
pub(super) struct CudaAllocationPoolSnapshot {
    pub(super) pool_identity: usize,
    pub(super) release_threshold_bytes: u64,
    pub(super) reserved_bytes: u64,
    pub(super) used_bytes: u64,
}

impl fmt::Debug for CudaAllocationPoolSnapshot {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CudaAllocationPoolSnapshot")
            .field("pool_identity", &self.pool_identity)
            .field("release_threshold_bytes", &self.release_threshold_bytes)
            .field("reserved_bytes", &self.reserved_bytes)
            .field("used_bytes", &self.used_bytes)
            .finish()
    }
}

pub(super) fn allocation_pool_snapshot(
    context: &CudaContext,
) -> Result<Option<CudaAllocationPoolSnapshot>, DriverError> {
    use cudarc::driver::result;
    if !context.has_async_alloc() {
        return Ok(None);
    }
    // SAFETY: the live context supplies its valid device; each supported
    // attribute writes one u64. No pool configuration or synchronization is
    // performed, and a diagnostic error never changes allocation behavior.
    unsafe {
        let pool = result::device::get_mem_pool(context.cu_device())?;
        allocation_pool_snapshot_at(pool).map(Some)
    }
}

// The caller keeps the pool and its CUDA context alive for the observation.
pub(super) unsafe fn allocation_pool_snapshot_at(
    pool: cudarc::driver::sys::CUmemoryPool,
) -> Result<CudaAllocationPoolSnapshot, DriverError> {
    use cudarc::driver::{result, sys::CUmemPool_attribute as Attr};
    let read = |attribute| {
        let mut value = 0_u64;
        result::mem_pool::get_attribute(pool, attribute, (&mut value as *mut u64).cast())?;
        Ok::<_, DriverError>(value)
    };
    Ok(CudaAllocationPoolSnapshot {
        pool_identity: pool as usize,
        release_threshold_bytes: read(Attr::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD)?,
        reserved_bytes: read(Attr::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT)?,
        used_bytes: read(Attr::CU_MEMPOOL_ATTR_USED_MEM_CURRENT)?,
    })
}

unsafe impl Send for CudaAllocation {}
unsafe impl Sync for CudaAllocation {}

/// One core-owned CUDA allocation with its exact admitted descriptor.
pub struct CudaDeviceBuffer {
    pub(super) descriptor: BufferDescriptor,
    pub(super) runtime_instance: u64,
    pub(super) allocation: Arc<CudaAllocation>,
}

impl fmt::Debug for CudaDeviceBuffer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CudaDeviceBuffer")
            .field("descriptor", &self.descriptor)
            .field("runtime_instance", &self.runtime_instance)
            .finish_non_exhaustive()
    }
}

impl CudaDeviceBuffer {
    pub(super) fn region(
        &self,
        range: Range<u64>,
    ) -> Result<CudaBufferRegion, CudaDeviceRuntimeError> {
        self.region_with_retention(range, None)
    }

    pub(crate) fn retained_region(
        &self,
        range: Range<u64>,
        retention: DeviceBufferRetention,
    ) -> Result<CudaBufferRegion, CudaDeviceRuntimeError> {
        self.region_with_retention(range, Some(retention))
    }

    fn region_with_retention(
        &self,
        range: Range<u64>,
        core_retention: Option<DeviceBufferRetention>,
    ) -> Result<CudaBufferRegion, CudaDeviceRuntimeError> {
        if range.start >= range.end
            || range.end > self.descriptor.size_bytes
            || range.end > self.allocation.requested_bytes
        {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA buffer region is empty or outside its admitted allocation",
            ));
        }
        let device_ptr = self
            .allocation
            .aligned_ptr
            .checked_add(range.start)
            .ok_or_else(|| CudaDeviceRuntimeError::contract("CUDA buffer pointer overflow"))?;
        let reusable_address_scope = core_retention
            .as_ref()
            .and_then(DeviceBufferRetention::reusable_address_scope);
        Ok(CudaBufferRegion {
            _allocation: Arc::clone(&self.allocation),
            _core_retention: core_retention,
            reusable_address_scope,
            runtime_instance: self.runtime_instance,
            device_ptr,
            length_bytes: range.end - range.start,
            element_type: self.descriptor.element_type,
        })
    }
}

/// Owned physical CUDA range retained by an encoded command and its fence.
#[derive(Clone)]
pub(crate) struct CudaBufferRegion {
    pub(super) _allocation: Arc<CudaAllocation>,
    pub(super) _core_retention: Option<DeviceBufferRetention>,
    pub(super) reusable_address_scope: Option<DeviceReusableAddressScope>,
    pub(super) runtime_instance: u64,
    pub(super) device_ptr: cudarc::driver::sys::CUdeviceptr,
    pub(super) length_bytes: u64,
    pub(super) element_type: ElementType,
}

/// A retained allocation generation and its exact byte range. The allocation
/// Arc, not a recyclable device address, establishes identity. Users of this
/// key must keep the originating Plan-retained region alive for the entire key
/// lifetime; a weak cache entry alone must never authorize memory reuse.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct CudaPlanBackingIdentity {
    pub runtime_instance: u64,
    allocation: usize,
    byte_offset: u64,
    byte_len: u64,
}

impl CudaBufferRegion {
    pub(crate) const fn runtime_instance(&self) -> u64 {
        self.runtime_instance
    }
    pub(crate) fn context(&self) -> &Arc<CudaContext> {
        self._allocation
            ._base
            .as_ref()
            .expect("live allocation owns native backing")
            .context()
    }
    /// Physical offset in the retained allocation, including nested slices.
    /// This is shape/range evidence only; it does not confer Plan ownership.
    pub(crate) fn backing_byte_offset(&self) -> u64 {
        self.device_ptr - self._allocation.aligned_ptr
    }

    /// Restrict an already authorized range without changing its ownership or
    /// reusable scope. In particular, a persistent flag slice cannot extend
    /// into a neighbouring resource in the same underlying allocation.
    pub(crate) fn subregion(
        &self,
        offset: u64,
        bytes: u64,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        let device_ptr =
            checked_subregion_address(self.device_ptr, self.length_bytes, offset, bytes)?;
        Ok(Self {
            device_ptr,
            length_bytes: bytes,
            ..self.clone()
        })
    }

    pub(crate) fn plan_backing_identity(
        &self,
    ) -> Result<CudaPlanBackingIdentity, CudaDeviceRuntimeError> {
        if self._core_retention.is_none()
            || self.reusable_address_scope != Some(DeviceReusableAddressScope::Plan)
        {
            return Err(CudaDeviceRuntimeError::contract(
                "static weight validation requires an actual Plan-retained region",
            ));
        }
        Ok(CudaPlanBackingIdentity {
            runtime_instance: self.runtime_instance,
            allocation: Arc::as_ptr(&self._allocation) as usize,
            byte_offset: self.backing_byte_offset(),
            byte_len: self.length_bytes,
        })
    }

    pub(crate) const fn device_ptr(&self) -> cudarc::driver::sys::CUdeviceptr {
        self.device_ptr
    }

    pub(crate) const fn length_bytes(&self) -> u64 {
        self.length_bytes
    }

    pub(crate) const fn element_type(&self) -> ElementType {
        self.element_type
    }
}

pub(super) fn checked_subregion_address(
    address: u64,
    length: u64,
    offset: u64,
    bytes: u64,
) -> Result<u64, CudaDeviceRuntimeError> {
    if bytes == 0
        || offset.checked_add(bytes).is_none_or(|end| end > length)
        || address.checked_add(length).is_none()
    {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA subregion is empty, overflows, or exceeds its retained parent range",
        ));
    }
    address
        .checked_add(offset)
        .ok_or_else(|| CudaDeviceRuntimeError::contract("CUDA subregion address overflow"))
}
