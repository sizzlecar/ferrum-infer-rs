//! Observations of the original admission accounts. The driver/pool sample
//! is independent of both ledgers and is requested only at idle boundaries.
use ferrum_runtime::{
    DeviceCapacityUsage, DeviceMemoryAvailability, HostMemoryAccount, HostMemoryClass,
    HostMemoryUsage,
};
use serde::Serialize;
use std::sync::Arc;

#[derive(Debug, Serialize)]
pub struct VideoDeviceMemory {
    pub managed: DeviceCapacityUsage,
    /// Native CUDA host registration still held by the configured uploader.
    pub pinned_host_registered_bytes: Option<usize>,
    pub physical: Option<DeviceMemoryAvailability>,
}
pub(crate) type VideoDeviceMemoryProbe =
    Arc<dyn Fn(bool) -> anyhow::Result<Option<VideoDeviceMemory>> + Send + Sync>;

#[derive(Debug, Serialize)]
pub struct VideoHostMemoryClass {
    pub committed_bytes: usize,
    pub allocated_bytes: usize,
}
#[derive(Debug, Serialize)]
pub struct VideoHostMemory {
    pub committed_bytes: usize,
    pub allocated_bytes: usize,
    /// Included in allocated_bytes. Confirmed pageable cache backing available for reuse.
    pub reclaimable_cache_bytes: usize,
    pub input_preprocess: VideoHostMemoryClass,
    pub output: VideoHostMemoryClass,
    pub transfer_staging: VideoHostMemoryClass,
    pub weight_backing: VideoHostMemoryClass,
    /// Included in input_preprocess's commitment while the service FIFO lives.
    pub queue_backing_reserved_bytes: usize,
}
impl VideoHostMemory {
    fn new(
        usage: HostMemoryUsage,
        reclaimable_cache_bytes: usize,
        queue_backing_reserved_bytes: usize,
    ) -> Self {
        let class = |kind| VideoHostMemoryClass {
            committed_bytes: usage.class_committed_bytes(kind),
            allocated_bytes: usage.class_allocated_bytes(kind),
        };
        Self {
            committed_bytes: usage.committed_bytes(),
            allocated_bytes: usage.allocated_bytes(),
            reclaimable_cache_bytes,
            input_preprocess: class(HostMemoryClass::InputPreprocess),
            output: class(HostMemoryClass::Output),
            transfer_staging: class(HostMemoryClass::TransferStaging),
            weight_backing: class(HostMemoryClass::WeightBacking),
            queue_backing_reserved_bytes,
        }
    }
}
#[derive(Debug, Serialize)]
pub struct VideoMemoryObservation {
    pub host: VideoHostMemory,
    pub device: Option<VideoDeviceMemory>,
}
impl VideoMemoryObservation {
    pub(super) fn sample(
        host: &HostMemoryAccount,
        queue_bytes: usize,
        probe: Option<&VideoDeviceMemoryProbe>,
        physical: bool,
    ) -> anyhow::Result<Self> {
        let (usage, cache_bytes) = host.usage_with_reclaimable_cache()?;
        Ok(Self {
            host: VideoHostMemory::new(usage, cache_bytes, queue_bytes),
            device: match probe {
                Some(probe) => probe(physical)?,
                None => None,
            },
        })
    }
}
