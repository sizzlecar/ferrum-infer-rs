//! CUDA implementation of the vNext device ownership boundary.
//!
//! This module deliberately owns byte-addressed allocations instead of
//! adapting the legacy `Backend::Buffer`. vNext plans describe physical byte
//! regions, and operation providers must enqueue work only after core grants
//! submission authority.

use std::collections::BTreeSet;
use std::error::Error;
use std::fmt;
use std::ops::Range;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use cudarc::cublas::{result::CublasError, CudaBlas};
use cudarc::driver::{
    CudaContext, CudaEvent, CudaSlice, CudaStream, DevicePtr, DriverError, HostSlice,
    PinnedHostSlice,
};
#[cfg(feature = "vllm-marlin")]
use cudarc::driver::{CudaFunction, LaunchConfig, PushKernelArg};
#[cfg(feature = "vllm-marlin")]
use cudarc::nvrtc::Ptx;
use ferrum_runtime::{
    BufferDescriptor, CapabilityId, CopyRegion, DefinitelyNotSubmitted, DeviceBatchingForm,
    DeviceBufferRetention, DeviceClass, DeviceCommandBatch, DeviceCommandEntry,
    DeviceCommandLogicalWork, DeviceCommandPhase, DeviceComputePathRequirement, DeviceDescriptor,
    DeviceEnqueueStage, DeviceErrorReport, DeviceExecutionInterval, DeviceExecutionIntervalKind,
    DeviceExecutionPath, DeviceExecutionSpanKind, DeviceExecutionTiming, DeviceId,
    DeviceNativeOperationId, DeviceNativeWorkAttribution, DeviceProgramBindingUploadSnapshot,
    DeviceReplayedLogicalCommandAttribution, DeviceReplayedSegmentAttribution,
    DeviceReusableAddressScope, DeviceReusableExecutionCapture, DeviceReusableExecutionInvocation,
    DeviceReusableExecutionObservation, DeviceReusableExecutionPlan,
    DeviceReusableExecutionPreparation, DeviceReusableExecutionProgram,
    DeviceReusableExecutionProgramGapReason, DeviceReusableExecutionTrim, DeviceRuntime,
    DeviceSubmissionAttribution, DeviceSubmissionExecutionFacts, DeviceSubmissionExecutionSpan,
    DeviceSubmissionExecutionTiming, DeviceSubmissionStage, DeviceSubmissionTimingSink,
    DeviceTerminal, DeviceTerminalReceipt, DeviceTimingMeasurement, DeviceTimingMode,
    DeviceTimingUnavailableReason, DisabledDeviceSubmissionTimingSink, DynamicStorageProfile,
    ElementType, ExecutionFactsCapture, FenceIndeterminate, FenceQuery, HostTransferLayout,
    ManagedHostBuffer, ManagedHostBytes, ProgramBindingNodeBinding, ProjectionInvocationTemplate,
    ReadOnlyMappedHostMemoryRegion, RetainedHostMemoryRegion, StaticWeightTransformPlan,
    StaticWeightTransformRequest, StreamState, VNextError, DEVICE_COPY_NATIVE_OPERATION_ID,
    DEVICE_ZERO_NATIVE_OPERATION_ID, HOST_UPLOAD_NATIVE_OPERATION_ID,
};
use ferrum_types::{AttentionExecutionPolicy, ProgramBindingUploadStrategy};

use super::vnext_replay::{cuda_executable_candidates, CudaCommandReplayKey, CudaExecutableCache};
use super::vnext_tool_correlation;
use crate::backend::enqueue_timing;
use crate::backend::program_binding_upload::ProgramBindingUploadCounters;

mod allocation;
mod binding_scatter;
mod binding_transfers;
mod blas;
pub(super) use blas::CudaBlasOwner;
#[cfg(test)]
mod compact_upload_scatter_tests;
mod cudnn;
mod execution_facts;
mod idle_allocations;
mod idle_lanes;
pub use idle_allocations::{CudaNativeAllocationReuse, CudaTensorRuntimeOptions};
mod input_upload_packet;
#[cfg(test)]
mod input_upload_packet_tests;
mod pinned_host;
pub use pinned_host::CudaPinnedWeightUploadConfig;
mod resident_program;
mod segment_oracle;
mod segment_owners;
mod sequence_physical;
mod tensor_eager;
pub use idle_lanes::CudaNativeLaneReuse;
mod tensor_io;
mod terminal_readback;
pub use cudnn::CudnnSdpaPlanPolicy;
pub(crate) use cudnn::{
    ConvolutionDimensions, CudaCudnnOwner, CudnnConv2dDescriptor, CudnnConv3dDescriptor,
    CudnnConvScalar, PreparedConv,
};
pub use cudnn::{CudaCudnnConfig, CudnnLibrarySelection};
pub(crate) use cudnn::{
    CudaCudnnSdpaCache, CudnnSdpaBindings, CudnnSdpaExecution, CudnnSdpaPlan, CudnnSdpaSignature,
};
pub(crate) use resident_program::{ResidentColdParts, ResidentControlRule};
use segment_owners::CudaProgramBindingRetention;
pub(crate) use segment_owners::{CudaSegmentOwnerBuilder, CudaSegmentOwnerTable, CudaSegmentRange};
pub(crate) use sequence_physical::{
    CudaBindingProgramRanges, CudaPhysicalOwnerBuilder, CudaPhysicalRowWindow,
    CudaSequencePhysicalTable,
};
pub(crate) use tensor_eager::create_native;
pub(crate) use tensor_eager::{CudaCausalProviderRetention, TensorLaneRetention};
pub use tensor_eager::{
    CudaDenseCausalProfile, CudaDenseF16CausalProfile, CudaMemoryUtilization,
    CudaTensorAndCausalRuntimeAutoConfig, CudaTensorAndCausalRuntimeConfig,
    CudaTensorCachePreparation, CudaTensorExecutionProfile, CudaTensorMemoryObservation,
    CudaTensorRuntimeAutoConfig, CudaTensorRuntimeConfig, CUDA_TENSOR_AUTO_MEMORY_POLICY_VERSION,
    CUDA_TENSOR_MAX_COMMANDS_PER_SUBMISSION,
};
pub(crate) use tensor_eager::{
    CudaOptionalModuleRetention, CudaTensorNativeModuleRetention, CudaTensorProviderRetention,
    StaticNativeModule,
};
use tensor_io::validate_tensor_command;

static NEXT_RUNTIME_INSTANCE: AtomicU64 = AtomicU64::new(1);
static NEXT_STREAM_INSTANCE: AtomicU64 = AtomicU64::new(1);

#[cfg(target_os = "linux")]
fn replay_preparation_process_usage() -> Option<[i64; 5]> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    // getrusage writes the complete output on success. This process-wide
    // diagnostic distinguishes CPU work and paging from a blocked API call.
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
        return None;
    }
    let usage = unsafe { usage.assume_init() };
    Some([
        usage.ru_utime.tv_sec * 1_000_000 + usage.ru_utime.tv_usec,
        usage.ru_stime.tv_sec * 1_000_000 + usage.ru_stime.tv_usec,
        usage.ru_minflt,
        usage.ru_majflt,
        usage.ru_nivcsw,
    ])
}

pub(super) struct CudaSubmissionStageTimer<'sink, S>
where
    S: DeviceSubmissionTimingSink,
{
    sink: &'sink S,
    stage: DeviceSubmissionStage,
    started: Option<Instant>,
    trace_replay_preparation: bool,
    #[cfg(target_os = "linux")]
    preparation_usage: Option<[i64; 5]>,
}

impl<'sink, S> CudaSubmissionStageTimer<'sink, S>
where
    S: DeviceSubmissionTimingSink,
{
    #[inline(always)]
    pub(super) fn start(sink: &'sink S, stage: DeviceSubmissionStage) -> Self {
        // A bounded cold-path log can diagnose capture stalls without opening
        // per-command CUDA events or serializing a full execution profile.
        let trace_replay_preparation = matches!(
            stage,
            DeviceSubmissionStage::ReusableCaptureRecord
                | DeviceSubmissionStage::ReusableCaptureTopology
                | DeviceSubmissionStage::ReusableGraphInstantiate
                | DeviceSubmissionStage::ReusableGraphUpload
        ) && tracing::enabled!(target: "ferrum.cuda.replay_preparation", tracing::Level::DEBUG);
        Self {
            sink,
            stage,
            started: (S::ENABLED || trace_replay_preparation).then(Instant::now),
            trace_replay_preparation,
            #[cfg(target_os = "linux")]
            preparation_usage: trace_replay_preparation
                .then(replay_preparation_process_usage)
                .flatten(),
        }
    }
}

impl<S> Drop for CudaSubmissionStageTimer<'_, S>
where
    S: DeviceSubmissionTimingSink,
{
    fn drop(&mut self) {
        if let Some(started) = self.started.take() {
            if !std::thread::panicking() {
                let elapsed = started.elapsed();
                if S::ENABLED {
                    self.sink.record_device_submission(self.stage, elapsed);
                }
                if self.trace_replay_preparation {
                    #[cfg(target_os = "linux")]
                    let process_usage = self
                        .preparation_usage
                        .zip(replay_preparation_process_usage())
                        .map(|(start, end)| {
                            std::array::from_fn::<_, 5, _>(|index| {
                                end[index].saturating_sub(start[index])
                            })
                        });
                    #[cfg(target_os = "linux")]
                    tracing::debug!(
                        target: "ferrum.cuda.replay_preparation",
                        stage = ?self.stage,
                        elapsed_us = elapsed.as_micros() as u64,
                        process_usage = ?process_usage,
                        "CUDA replay preparation host timing; usage=[user_us,system_us,minor_faults,major_faults,involuntary_switches]"
                    );
                    #[cfg(not(target_os = "linux"))]
                    tracing::debug!(
                        target: "ferrum.cuda.replay_preparation",
                        stage = ?self.stage,
                        elapsed_us = elapsed.as_micros() as u64,
                        "CUDA replay preparation host timing"
                    );
                }
            }
        }
    }
}

/// Typed construction input supplied by the CUDA composition root.
///
/// Capability and storage profiles come from the installed provider bundle;
/// the device runtime does not infer them from a model, GPU name, or memory
/// size. The implementation fingerprint must identify that exact bundle.
pub struct CudaDeviceRuntimeConfig {
    pub ordinal: usize,
    pub device_id: DeviceId,
    pub attention_execution_policy: AttentionExecutionPolicy,
    pub runtime_implementation_fingerprint: String,
    pub capabilities: BTreeSet<CapabilityId>,
    pub dynamic_storage_profiles: BTreeSet<DynamicStorageProfile>,
}

#[derive(Clone, Copy)]
enum CudaRuntimePurpose {
    Execution,
    NativeCatalogDeclaration,
}

#[derive(Debug)]
pub enum CudaDeviceRuntimeError {
    Contract(String),
    Capacity(VNextError),
    PinnedHostCapacity {
        requested: usize,
        retained: usize,
        limit: usize,
    },
    Allocation(DriverError),
    Driver {
        operation: &'static str,
        source: DriverError,
    },
    Blas {
        operation: &'static str,
        source: CublasError,
    },
}

impl CudaDeviceRuntimeError {
    pub(super) fn capacity(error: VNextError) -> Self {
        Self::Capacity(error)
    }
    pub(super) fn contract(message: impl Into<String>) -> Self {
        Self::Contract(message.into())
    }

    pub(super) fn driver(operation: &'static str, source: DriverError) -> Self {
        Self::Driver { operation, source }
    }

    pub(super) fn blas(operation: &'static str, source: CublasError) -> Self {
        Self::Blas { operation, source }
    }

    fn driver_code(&self) -> Option<cudarc::driver::sys::CUresult> {
        match self {
            Self::Contract(_) | Self::Capacity(_) | Self::PinnedHostCapacity { .. } => None,
            Self::Allocation(source) | Self::Driver { source, .. } => Some(source.0),
            Self::Blas { .. } => None,
        }
    }

    fn allocation_failure_kind(&self) -> ferrum_runtime::DeviceAllocationFailureKind {
        match self {
            Self::Allocation(error)
                if error.0 == cudarc::driver::sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY =>
            {
                ferrum_runtime::DeviceAllocationFailureKind::Capacity
            }
            _ => ferrum_runtime::DeviceAllocationFailureKind::Unrecoverable,
        }
    }
}

impl fmt::Display for CudaDeviceRuntimeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Contract(message) => formatter.write_str(message),
            Self::Capacity(error) => write!(formatter, "{error}"),
            Self::PinnedHostCapacity { requested, retained, limit } => write!(formatter, "CUDA pinned Host capacity exceeded: owner={requested}, retained={retained}, limit={limit}"),
            Self::Allocation(source) => write!(formatter, "CUDA allocation failed: {source:?}"),
            Self::Driver { operation, source } => {
                write!(formatter, "CUDA {operation} failed: {source:?}")
            }
            Self::Blas { operation, source } => {
                write!(formatter, "CUDA {operation} failed: {source:?}")
            }
        }
    }
}

impl Error for CudaDeviceRuntimeError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Contract(_) | Self::PinnedHostCapacity { .. } => None,
            Self::Capacity(error) => Some(error),
            Self::Allocation(_) | Self::Driver { .. } => None,
            Self::Blas { source, .. } => Some(source),
        }
    }
}

struct CudaAllocation {
    _base: Option<CudaSlice<u8>>,
    idle_allocation_return: Option<idle_allocations::AllocationReturn>,
    aligned_ptr: cudarc::driver::sys::CUdeviceptr,
    requested_bytes: u64,
    _tensor_owner: Option<Arc<tensor_eager::TensorEagerState>>,
}

/// Read-only observations of an allocator pool. This does
/// not identify a Ferrum capacity owner or certify physical reclamation.
struct CudaAllocationPoolSnapshot {
    pool_identity: usize,
    release_threshold_bytes: u64,
    reserved_bytes: u64,
    used_bytes: u64,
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

fn allocation_pool_snapshot(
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
unsafe fn allocation_pool_snapshot_at(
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
    descriptor: BufferDescriptor,
    runtime_instance: u64,
    allocation: Arc<CudaAllocation>,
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
    fn region(&self, range: Range<u64>) -> Result<CudaBufferRegion, CudaDeviceRuntimeError> {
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
    _allocation: Arc<CudaAllocation>,
    _core_retention: Option<DeviceBufferRetention>,
    reusable_address_scope: Option<DeviceReusableAddressScope>,
    runtime_instance: u64,
    device_ptr: cudarc::driver::sys::CUdeviceptr,
    length_bytes: u64,
    element_type: ElementType,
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

fn checked_subregion_address(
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

#[cfg(test)]
mod retained_subregion_tests {
    use super::checked_subregion_address;

    #[test]
    fn cuda_retained_subregion_restricts_nested_flag_ranges_and_rejects_overflow() {
        let parent = checked_subregion_address(0x1000, 32, 8, 16).unwrap();
        assert_eq!(
            checked_subregion_address(parent, 16, 12, 4).unwrap(),
            0x1014
        );
        assert!(checked_subregion_address(parent, 16, 13, 4).is_err());
        assert!(checked_subregion_address(parent, 16, 16, 0).is_err());
        assert!(checked_subregion_address(parent, 16, u64::MAX, 4).is_err());
        assert!(checked_subregion_address(u64::MAX - 1, 8, 0, 4).is_err());
        assert_eq!(checked_subregion_address(0x1000, 4, 0, 4).unwrap(), 0x1000);
    }
}

type EnqueueAction = Box<
    dyn Fn(
            &CudaStream,
            &CudaBlas,
            &[CudaBufferRegion],
            &[Box<[u8]>],
        ) -> Result<(), CudaDeviceRuntimeError>
        + Send
        + 'static,
>;

/// Actual work returned only after a conditional dependency has been queued.
/// The cold scan consists of a flag memset and a kernel; every consumer queues
/// one stream wait, including the first consumer that publishes the event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CudaDependencyWork {
    ScanAndWait,
    Wait,
    Batch {
        compute: u64,
        transfer: u64,
        waits: u64,
    },
}

impl CudaDependencyWork {
    fn counts(self) -> (u64, u64, u64) {
        match self {
            Self::ScanAndWait => (1, 1, 1),
            Self::Wait => (0, 0, 1),
            Self::Batch {
                compute,
                transfer,
                waits,
            } => (compute, transfer, waits),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CudaEnqueuedWork {
    Static,
    Dependency(CudaDependencyWork),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CudaWorkDeclaration {
    Static,
    ConditionalDependency,
}

type ObservedEnqueueAction = Box<
    dyn Fn(
            &CudaStream,
            &CudaBlas,
            &[CudaBufferRegion],
            &[Box<[u8]>],
        ) -> Result<CudaEnqueuedWork, CudaDeviceRuntimeError>
        + Send
        + 'static,
>;

enum CudaEnqueueAction {
    Static(EnqueueAction),
    ConditionalDependency(ObservedEnqueueAction),
}

/// CUDA work captured by a reusable executable. Submission-scoped resource
/// dependencies must stay on `CudaDeviceCommand` so a cached executable never
/// retains request- or sequence-owned allocations.
pub(crate) struct CudaCommandExecutable {
    regions: Vec<CudaBufferRegion>,
    host_storage: Vec<Box<[u8]>>,
    // Only encode_upload grants this marker, after validating the typed copy.
    host_upload_layout: Option<HostTransferLayout>,
    work_declaration: CudaWorkDeclaration,
    enqueue: Mutex<CudaEnqueueAction>,
    // Functions in enqueue drop before their separately admitted module quota.
    _causal_modules: Option<Arc<CudaCausalProviderRetention>>,
}

impl CudaCommandExecutable {
    fn static_work(
        regions: Vec<CudaBufferRegion>,
        host_storage: Vec<Box<[u8]>>,
        enqueue: EnqueueAction,
    ) -> Self {
        let causal_modules = causal_retention_for_regions(&regions);
        Self {
            regions,
            host_storage,
            host_upload_layout: None,
            work_declaration: CudaWorkDeclaration::Static,
            enqueue: Mutex::new(CudaEnqueueAction::Static(enqueue)),
            _causal_modules: causal_modules,
        }
    }
}

fn causal_retention_for_regions(
    regions: &[CudaBufferRegion],
) -> Option<Arc<CudaCausalProviderRetention>> {
    regions.iter().find_map(|region| {
        region
            ._allocation
            ._tensor_owner
            .as_ref()
            .and_then(|owner| owner.causal_retention())
    })
}

/// A snapshot of provider numerical status, retained by the submission rather
/// than a cached graph. Typed program-binding slots are non-aliasing throughout
/// the wave and can be sampled after replay. Eager scratch must be sampled
/// immediately after its command before another operation can reuse it.
struct CudaCompletionReadback {
    source: CudaBufferRegion,
    offsets: Vec<u64>,
    failure_mask: u32,
    deferred: bool,
    host: Mutex<PinnedHostSlice<u32>>,
}

impl CudaCompletionReadback {
    fn enqueue(&self, stream: &CudaStream) -> Result<(), CudaDeviceRuntimeError> {
        let mut host = self
            .host
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // The guard records the pinned allocation's own completion event so an
        // exceptional enqueue path cannot free host memory still used by DMA.
        let (values, _guard) = unsafe { host.stream_synced_mut_slice(stream) };
        for (value, offset) in values.iter_mut().zip(&self.offsets) {
            unsafe {
                cudarc::driver::result::memcpy_dtoh_async(
                    std::slice::from_mut(value),
                    self.source.device_ptr + offset,
                    stream.cu_stream(),
                )
            }
            .map_err(|error| CudaDeviceRuntimeError::driver("numerical status snapshot", error))?;
        }
        Ok(())
    }

    fn failed(&self) -> Result<bool, CudaDeviceRuntimeError> {
        let host = self
            .host
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let values = host.as_slice().map_err(|error| {
            CudaDeviceRuntimeError::driver("numerical status completion", error)
        })?;
        Ok(values.iter().any(|value| value & self.failure_mask != 0))
    }
}

pub(crate) struct CudaProgramBindingWrite {
    destination_offset_bytes: u64,
    payload: Box<[u8]>,
    live_payload_bytes: u64,
}

impl CudaProgramBindingWrite {
    pub(crate) fn new(
        destination_offset_bytes: u64,
        payload: Box<[u8]>,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        if payload.is_empty() {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA program binding write payload is empty",
            ));
        }
        let live_payload_bytes = u64::try_from(payload.len()).map_err(|_| {
            CudaDeviceRuntimeError::contract("CUDA program binding payload exceeds u64")
        })?;
        Ok(Self {
            destination_offset_bytes,
            payload,
            live_payload_bytes,
        })
    }

    /// Only the causal provider calls this after establishing writable logical
    /// tails. The shared width is the largest complete live payload in this
    /// node, never the logical row capacity or the physical arena capacity.
    pub(crate) fn uniform_live_prefix(
        writes: &mut [Self],
        logical_row_bytes: u64,
    ) -> Result<(), CudaDeviceRuntimeError> {
        let width = crate::backend::program_binding_rows::uniform_live_prefix_width(
            writes.iter().map(|write| write.payload.len()),
            logical_row_bytes,
        )
        .map_err(CudaDeviceRuntimeError::contract)?;
        for write in writes {
            if write.payload.len() != width {
                write.payload = crate::backend::program_binding_rows::pad_live_prefix(
                    std::mem::take(&mut write.payload),
                    width,
                )
                .map_err(CudaDeviceRuntimeError::contract)?;
            }
        }
        Ok(())
    }
}

struct CudaProgramBindingPatch {
    binding: ProgramBindingNodeBinding,
    destination: CudaBufferRegion,
    writes: Vec<CudaProgramBindingWrite>,
    retention: CudaProgramBindingRetention,
}

struct CudaProgramBindingTransfer {
    destination_offset_bytes: u64,
    destination_stride_bytes: u64,
    row_bytes: usize,
    row_count: usize,
    payload: Box<[u8]>,
}

fn coalesce_program_binding_transfers(
    mut writes: Vec<CudaProgramBindingWrite>,
    arena_size_bytes: u64,
) -> Result<Vec<CudaProgramBindingTransfer>, CudaDeviceRuntimeError> {
    use binding_transfers::{coalesce_sorted_writes, BindingWrite};
    writes.sort_by_key(|write| write.destination_offset_bytes);
    let spans = writes
        .iter()
        .map(|write| {
            let length = u64::try_from(write.payload.len()).map_err(|_| {
                CudaDeviceRuntimeError::contract("CUDA program binding payload exceeds u64")
            })?;
            BindingWrite::new(write.destination_offset_bytes, length)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let layouts = coalesce_sorted_writes(&spans, arena_size_bytes)?;
    layouts
        .into_iter()
        .map(|layout| {
            let row_bytes = checked_usize(layout.row_bytes, "binding row")?;
            let packed_bytes = row_bytes
                .checked_mul(layout.row_count)
                .ok_or_else(|| CudaDeviceRuntimeError::contract("binding payload overflows"))?;
            let payload = if layout.source_write_ranges.len() == 1
                && layout.source_write_ranges[0].len() == 1
            {
                std::mem::take(&mut writes[layout.source_write_ranges[0].start].payload)
            } else {
                let mut payload = Vec::new();
                payload.try_reserve_exact(packed_bytes).map_err(|error| {
                    CudaDeviceRuntimeError::contract(format!(
                        "program binding packed payload allocation failed: {error}"
                    ))
                })?;
                for range in layout.source_write_ranges {
                    for write in &writes[range] {
                        payload.extend_from_slice(&write.payload);
                    }
                }
                payload.into_boxed_slice()
            };
            debug_assert_eq!(payload.len(), packed_bytes);
            Ok(CudaProgramBindingTransfer {
                destination_offset_bytes: layout.destination_offset_bytes,
                destination_stride_bytes: layout.destination_stride_bytes,
                row_bytes,
                row_count: layout.row_count,
                payload,
            })
        })
        .collect()
}

/// Read-only logical projections of one compiled prelude. Payload ranges point
/// into its sole host-storage packet; no per-node payload copy is retained.
struct CudaBindingProgramWrite {
    destination_offset_bytes: u64,
    payload: Range<usize>,
    live_payload_bytes: u64,
}

struct CudaBindingProgramNode {
    runtime_instance: u64,
    operation: &'static str,
    batching_form: DeviceBatchingForm,
    participant_start: u32,
    compute_dispatch_count: u64,
    transfer_command_count: u64,
    reusable_address_scope: Option<DeviceReusableAddressScope>,
    binding: ProgramBindingNodeBinding,
    destination: CudaBufferRegion,
    writes: Vec<CudaBindingProgramWrite>,
    ranges: CudaBindingProgramRanges,
    numerical_status: Option<(Vec<u64>, u32)>,
    numerical_status_deferred: bool,
    participants: u32,
    tokens: u64,
}

struct CudaBindingProgramProjection {
    nodes: Vec<CudaBindingProgramNode>,
    owners: Arc<CudaSegmentOwnerTable>,
    descriptor_count: u32,
    compact: bool,
}

/// One fresh frame writes directly into a shared byte buffer. Rules are visited
/// in compiled node order, without constructing provider commands or patches.
pub(crate) struct CudaBindingProgramSink {
    payload: Vec<u8>,
    nodes: Vec<CudaBindingProgramNode>,
}

impl CudaBindingProgramSink {
    pub(crate) fn new() -> Self {
        Self {
            payload: Vec::new(),
            nodes: Vec::new(),
        }
    }

    pub(crate) fn begin_node(
        &mut self,
        operation: &'static str,
        binding: ProgramBindingNodeBinding,
        destination: CudaBufferRegion,
        participants: u32,
        tokens: u64,
    ) -> Result<(), CudaDeviceRuntimeError> {
        if participants == 0
            || destination.element_type != ElementType::U8
            || destination.length_bytes == 0
            || destination.length_bytes > binding.slot().capacity_size_bytes()
            || self.nodes.last().is_some_and(|previous| {
                previous.binding.node_index() >= binding.node_index() || previous.writes.is_empty()
            })
        {
            return Err(CudaDeviceRuntimeError::contract(
                "compiled binding node order, destination or work differs",
            ));
        }
        if let Some(first) = self.nodes.first() {
            if binding.plan_hash() != first.binding.plan_hash()
                || binding.layout().fingerprint() != first.binding.layout().fingerprint()
                || binding.lane_slot_identity() != first.binding.lane_slot_identity()
                || participants != first.participants
                || tokens != first.tokens
                || destination.runtime_instance != first.destination.runtime_instance
                || !Arc::ptr_eq(&destination._allocation, &first.destination._allocation)
            {
                return Err(CudaDeviceRuntimeError::contract(
                    "compiled binding nodes do not share one exact arena and wave",
                ));
            }
        }
        self.nodes.push(CudaBindingProgramNode {
            runtime_instance: destination.runtime_instance,
            batching_form: DeviceBatchingForm::ParticipantLoop,
            participant_start: 0,
            compute_dispatch_count: 0,
            transfer_command_count: u64::from(participants),
            reusable_address_scope: None,
            operation,
            binding,
            destination,
            participants,
            tokens,
            writes: Vec::new(),
            ranges: CudaBindingProgramRanges::Indexed(Vec::new()),
            numerical_status: None,
            numerical_status_deferred: true,
        });
        Ok(())
    }

    pub(crate) fn write(
        &mut self,
        offset: u64,
        bytes: usize,
        fill: impl FnOnce(&mut Vec<u8>) -> Result<(), String>,
    ) -> Result<(), CudaDeviceRuntimeError> {
        let node = self.nodes.last_mut().ok_or_else(|| {
            CudaDeviceRuntimeError::contract("compiled binding write has no node")
        })?;
        let count = u64::try_from(bytes)
            .map_err(|_| CudaDeviceRuntimeError::contract("compiled binding bytes exceed u64"))?;
        let end = offset
            .checked_add(count)
            .filter(|end| *end <= node.destination.length_bytes)
            .ok_or_else(|| {
                CudaDeviceRuntimeError::contract("compiled binding write exceeds its live slot")
            })?;
        if bytes == 0
            || node.writes.last().is_some_and(|last| {
                last.destination_offset_bytes
                    .checked_add(last.live_payload_bytes)
                    .is_none_or(|end| offset < end)
            })
        {
            return Err(CudaDeviceRuntimeError::contract(
                "compiled binding writes overlap or are empty",
            ));
        }
        let start = self.payload.len();
        let expected = start.checked_add(bytes).ok_or_else(|| {
            CudaDeviceRuntimeError::contract("compiled binding payload overflows")
        })?;
        self.payload.try_reserve(bytes).map_err(|_| {
            CudaDeviceRuntimeError::contract("compiled binding payload allocation failed")
        })?;
        fill(&mut self.payload).map_err(CudaDeviceRuntimeError::contract)?;
        if self.payload.len() != expected || end < offset {
            return Err(CudaDeviceRuntimeError::contract(
                "compiled binding rule emitted a different payload length",
            ));
        }
        node.writes.push(CudaBindingProgramWrite {
            destination_offset_bytes: offset,
            payload: start..expected,
            live_payload_bytes: count,
        });
        Ok(())
    }

    pub(crate) fn end_node(
        &mut self,
        ranges: Vec<CudaSegmentRange>,
        numerical_status: Option<(Vec<u64>, u32)>,
    ) -> Result<(), CudaDeviceRuntimeError> {
        self.end_ranges(CudaBindingProgramRanges::Indexed(ranges), numerical_status)
    }

    pub(crate) fn end_physical_node(
        &mut self,
        ranges: Vec<CudaPhysicalRowWindow>,
        numerical_status: Option<(Vec<u64>, u32)>,
    ) -> Result<(), CudaDeviceRuntimeError> {
        self.end_ranges(CudaBindingProgramRanges::Physical(ranges), numerical_status)
    }

    fn end_ranges(
        &mut self,
        ranges: CudaBindingProgramRanges,
        numerical_status: Option<(Vec<u64>, u32)>,
    ) -> Result<(), CudaDeviceRuntimeError> {
        let node = self.nodes.last_mut().ok_or_else(|| {
            CudaDeviceRuntimeError::contract("compiled binding completion has no node")
        })?;
        if node.writes.is_empty() {
            return Err(CudaDeviceRuntimeError::contract(
                "compiled binding node emitted no live writes",
            ));
        }
        if let Some((offsets, mask)) = &numerical_status {
            if offsets.is_empty()
                || *mask == 0
                || offsets.iter().any(|offset| {
                    offset % 4 != 0
                        || offset
                            .checked_add(4)
                            .is_none_or(|end| end > node.destination.length_bytes)
                })
            {
                return Err(CudaDeviceRuntimeError::contract(
                    "compiled binding status differs from its exact destination",
                ));
            }
        }
        node.ranges = ranges;
        node.numerical_status = numerical_status;
        Ok(())
    }

    pub(crate) fn node_indices(&self) -> Result<Vec<u32>, CudaDeviceRuntimeError> {
        self.nodes
            .iter()
            .map(|node| {
                u32::try_from(node.binding.node_index()).map_err(|_| {
                    CudaDeviceRuntimeError::contract("compiled binding node index exceeds u32")
                })
            })
            .collect()
    }

    fn finish(
        mut self,
        owners: Arc<CudaSegmentOwnerTable>,
        scatter: &binding_scatter::BindingScatter,
        allocation_stream: &Arc<CudaStream>,
        upload_counters: Arc<ProgramBindingUploadCounters>,
    ) -> Result<CudaDeviceCommand, CudaDeviceRuntimeError> {
        let invalid = CudaDeviceRuntimeError::contract;
        let first = self
            .nodes
            .first()
            .ok_or_else(|| invalid("compiled binding program has no live prelude"))?;
        let layout = first.binding.layout();
        if self.nodes.len() != layout.slots().len()
            || self
                .nodes
                .iter()
                .zip(layout.slots())
                .any(|(node, slot)| node.binding.slot() != slot || node.writes.is_empty())
        {
            return Err(invalid(
                "compiled binding program does not cover its complete layout",
            ));
        }
        let physical_bytes = layout.physical_size_bytes();
        let arena_ptr = first
            .destination
            .device_ptr
            .checked_sub(first.binding.slot().physical_offset_bytes())
            .ok_or_else(|| invalid("compiled arena pointer underflows"))?;
        let arena_end = arena_ptr
            .checked_add(physical_bytes)
            .ok_or_else(|| invalid("compiled arena end overflows"))?;
        let allocation_end = first
            .destination
            ._allocation
            .aligned_ptr
            .checked_add(first.destination._allocation.requested_bytes)
            .ok_or_else(|| invalid("compiled allocation end overflows"))?;
        if arena_ptr < first.destination._allocation.aligned_ptr || arena_end > allocation_end {
            return Err(invalid(
                "compiled arena exceeds its actual admitted allocation",
            ));
        }
        let runtime_instance = first.destination.runtime_instance;
        let participants = first.participants;
        let tokens = first.tokens;
        let mut upload_plan = DeviceProgramBindingUploadSnapshot {
            physical_arena_bytes: physical_bytes,
            ..Default::default()
        };
        let mut row_indices = Vec::new();
        let mut checks = Vec::new();
        for (node_index, node) in self.nodes.iter().enumerate() {
            let slot_offset = node.binding.slot().physical_offset_bytes();
            if arena_ptr.checked_add(slot_offset) != Some(node.destination.device_ptr) {
                return Err(invalid(
                    "compiled binding destination differs from the current arena slot",
                ));
            }
            upload_plan.logical_arena_bytes = upload_plan
                .logical_arena_bytes
                .checked_add(node.destination.length_bytes)
                .ok_or_else(|| invalid("compiled logical byte count overflows"))?;
            node.ranges.validate_runtime(&owners, runtime_instance)?;
            for (write_index, write) in node.writes.iter().enumerate() {
                upload_plan.live_payload_bytes = upload_plan
                    .live_payload_bytes
                    .checked_add(write.live_payload_bytes)
                    .ok_or_else(|| invalid("compiled live byte count overflows"))?;
                let destination = slot_offset
                    .checked_add(write.destination_offset_bytes)
                    .ok_or_else(|| invalid("compiled write offset overflows"))?;
                row_indices.push((destination, node_index, write_index));
            }
            if let Some((offsets, failure_mask)) = &node.numerical_status {
                let mut host = unsafe {
                    node.destination
                        .context()
                        .alloc_pinned::<u32>(offsets.len())
                }
                .map_err(|error| {
                    CudaDeviceRuntimeError::driver("numerical status host allocation", error)
                })?;
                host.as_mut_slice()
                    .map_err(|error| {
                        CudaDeviceRuntimeError::driver("numerical status initialization", error)
                    })?
                    .fill(0);
                checks.push(Arc::new(CudaCompletionReadback {
                    source: node.destination.clone(),
                    offsets: offsets.clone(),
                    failure_mask: *failure_mask,
                    deferred: true,
                    host: Mutex::new(host),
                }));
            }
        }
        // Only scalar positions are ordered; no node command is constructed or
        // decomposed. Reuse the original sparse grouping policy exactly.
        row_indices.sort_by_key(|row| row.0);
        let spans = row_indices
            .iter()
            .map(|(offset, n, w)| {
                binding_transfers::BindingWrite::new(
                    *offset,
                    self.nodes[*n].writes[*w].live_payload_bytes,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let transfers = binding_transfers::coalesce_sorted_writes(&spans, physical_bytes)?;
        let count = u32::try_from(transfers.len())
            .map_err(|_| invalid("compiled transfer count exceeds u32"))?;
        let header = transfers
            .len()
            .checked_mul(40)
            .ok_or_else(|| invalid("compiled packet header overflows"))?;
        let total = header
            .checked_add(self.payload.len())
            .ok_or_else(|| invalid("compiled packet overflows"))?;
        let mut packet = Vec::new();
        packet
            .try_reserve_exact(total)
            .map_err(|_| invalid("compiled packet allocation failed"))?;
        packet.resize(header, 0);
        let mut copies = Vec::with_capacity(transfers.len());
        for (descriptor, transfer) in transfers.iter().enumerate() {
            let start = packet.len();
            for source_rows in &transfer.source_write_ranges {
                for row in source_rows.clone() {
                    let (_, node, write) = row_indices[row];
                    let write = &mut self.nodes[node].writes[write];
                    let begin = packet.len();
                    packet.extend_from_slice(&self.payload[write.payload.clone()]);
                    write.payload = begin..packet.len();
                }
            }
            let bytes = checked_usize(transfer.row_bytes, "compiled row bytes")?;
            if bytes.checked_mul(transfer.row_count) != Some(packet.len() - start) {
                return Err(invalid("compiled transfer payload differs from its rows"));
            }
            for (field, value) in [
                start as u64,
                transfer.destination_offset_bytes,
                transfer.row_bytes,
                transfer.row_count as u64,
                transfer.destination_stride_bytes,
            ]
            .into_iter()
            .enumerate()
            {
                let offset = descriptor * 40 + field * 8;
                packet[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
            }
            copies.push((
                start..packet.len(),
                transfer.destination_offset_bytes,
                bytes,
                transfer.row_count,
                checked_usize(transfer.destination_stride_bytes, "compiled row pitch")?,
            ));
        }
        if packet.len() != total {
            return Err(invalid(
                "compiled packet omitted or duplicated a live write",
            ));
        }
        let owner = scatter.prepare_encoded(allocation_stream, packet.len(), count)?;
        let compact = owner.is_some();
        upload_plan.compact_scatter_preludes = u64::from(compact);
        upload_plan.compact_scatter_sparse_fallback_preludes = u64::from(!compact);
        upload_plan.planned_upload_bytes = if compact {
            packet.len() as u64
        } else {
            upload_plan.live_payload_bytes
        };
        let projection = Arc::new(CudaBindingProgramProjection {
            nodes: self.nodes,
            owners: Arc::clone(&owners),
            descriptor_count: count,
            compact,
        });
        let destinations = projection
            .nodes
            .iter()
            .map(|node| node.destination.clone())
            .collect();
        let executable = Arc::new(CudaCommandExecutable::static_work(
            destinations,
            vec![packet.into_boxed_slice()],
            Box::new(move |stream, _blas, _regions, host_storage| {
                let [packet] = host_storage else {
                    return Err(CudaDeviceRuntimeError::contract(
                        "compiled prelude requires one packet",
                    ));
                };
                let mut attempt = upload_counters.attempt(upload_plan);
                if let Some(owner) = &owner {
                    owner.upload(stream, packet)?;
                    attempt.copied(packet.len() as u64, false);
                    owner.scatter(stream, arena_ptr)?;
                    attempt.scatter_dispatched();
                } else {
                    for (source, destination, width, rows, pitch) in &copies {
                        let payload = &packet[source.clone()];
                        let device = arena_ptr.checked_add(*destination).ok_or_else(|| {
                            CudaDeviceRuntimeError::contract("compiled fallback pointer overflows")
                        })?;
                        if *rows == 1 {
                            unsafe {
                                cudarc::driver::result::memcpy_htod_async(
                                    device,
                                    payload,
                                    stream.cu_stream(),
                                )
                            }
                            .map_err(|error| {
                                CudaDeviceRuntimeError::driver(
                                    "compiled sparse binding upload",
                                    error,
                                )
                            })?;
                        } else {
                            let copy = cudarc::driver::sys::CUDA_MEMCPY2D {
                                srcXInBytes: 0,
                                srcY: 0,
                                srcMemoryType:
                                    cudarc::driver::sys::CUmemorytype::CU_MEMORYTYPE_HOST,
                                srcHost: payload.as_ptr().cast(),
                                srcDevice: 0,
                                srcArray: std::ptr::null_mut(),
                                srcPitch: *width,
                                dstXInBytes: 0,
                                dstY: 0,
                                dstMemoryType:
                                    cudarc::driver::sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
                                dstHost: std::ptr::null_mut(),
                                dstDevice: device,
                                dstArray: std::ptr::null_mut(),
                                dstPitch: *pitch,
                                WidthInBytes: *width,
                                Height: *rows,
                            };
                            unsafe {
                                cudarc::driver::sys::cuMemcpy2DAsync_v2(&copy, stream.cu_stream())
                            }
                            .result()
                            .map_err(|error| {
                                CudaDeviceRuntimeError::driver(
                                    "compiled strided binding upload",
                                    error,
                                )
                            })?;
                        }
                        attempt.copied(payload.len() as u64, *rows != 1);
                    }
                }
                attempt.succeeded();
                Ok(())
            }),
        ));
        Ok(CudaDeviceCommand {
            runtime_instance,
            operation: if compact {
                "vnext_program_binding_compact_scatter_v1"
            } else {
                "vnext_program_binding_prelude"
            },
            batching_form: DeviceBatchingForm::ParticipantLoop,
            participant_start: 0,
            participant_count: participants,
            token_count: tokens,
            compute_dispatch_count: u64::from(compact),
            transfer_command_count: if compact { 1 } else { u64::from(count) },
            executable: Some(executable),
            fence_dependencies: Vec::new(),
            binding_owner_tables: vec![owners],
            replay_key: None,
            reusable_address_scope: None,
            replay_gap_reason: None,
            program_binding_patch: None,
            binding_program: Some(projection),
            reusable_execution: None,
            tensor_work: None,
            tensor_transfer: None,
            tensor_flight: None,
            execution_facts: None,
            completion_checks: checks,
        })
    }
}

/// Encoded CUDA work. Buffer and host-transfer storage stays alive until the
/// returned fence reaches a terminal state.
pub struct CudaDeviceCommand {
    completion_checks: Vec<Arc<CudaCompletionReadback>>,
    runtime_instance: u64,
    operation: &'static str,
    batching_form: DeviceBatchingForm,
    participant_start: u32,
    participant_count: u32,
    token_count: u64,
    compute_dispatch_count: u64,
    transfer_command_count: u64,
    executable: Option<Arc<CudaCommandExecutable>>,
    fence_dependencies: Vec<CudaBufferRegion>,
    // Submission-specific ownership must never enter a cached executable.
    binding_owner_tables: Vec<Arc<CudaSegmentOwnerTable>>,
    replay_key: Option<CudaCommandReplayKey>,
    reusable_address_scope: Option<DeviceReusableAddressScope>,
    replay_gap_reason: Option<DeviceReusableExecutionProgramGapReason>,
    program_binding_patch: Option<CudaProgramBindingPatch>,
    binding_program: Option<Arc<CudaBindingProgramProjection>>,
    reusable_execution: Option<DeviceReusableExecutionInvocation>,
    tensor_work: Option<DeviceCommandLogicalWork>,
    // Never copied into a cached executable. The original accounted owner is
    // retained by this submission, its fence, or its quarantine record.
    tensor_transfer: Option<tensor_io::TensorTransfer>,
    // Pure provider descriptions, independent of replay keys and resource owners.
    execution_facts: Option<Arc<[ProjectionInvocationTemplate]>>,
    tensor_flight: Option<Arc<tensor_eager::TensorFlightRetention>>,
}

impl fmt::Debug for CudaDeviceCommand {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CudaDeviceCommand")
            .field("runtime_instance", &self.runtime_instance)
            .field("operation", &self.operation)
            .field("batching_form", &self.batching_form)
            .field("participant_start", &self.participant_start)
            .field("participant_count", &self.participant_count)
            .field("token_count", &self.token_count)
            .field("compute_dispatch_count", &self.compute_dispatch_count)
            .field("transfer_command_count", &self.transfer_command_count)
            .field(
                "captured_region_count",
                &self
                    .executable
                    .as_ref()
                    .map_or(0, |executable| executable.regions.len()),
            )
            .field(
                "captured_host_storage_count",
                &self
                    .executable
                    .as_ref()
                    .map_or(0, |executable| executable.host_storage.len()),
            )
            .field("fence_dependency_count", &self.fence_dependencies.len())
            .field("replayable", &self.replay_key.is_some())
            .field(
                "typed_program_binding_patch",
                &self.program_binding_patch.is_some(),
            )
            .field(
                "direct_reusable_execution",
                &self.reusable_execution.is_some(),
            )
            .finish_non_exhaustive()
    }
}

impl CudaDeviceCommand {
    pub(crate) fn with_execution_facts(
        mut self,
        facts: Arc<[ProjectionInvocationTemplate]>,
    ) -> Self {
        self.execution_facts = Some(facts);
        self
    }

    pub(crate) fn execution_facts(&self) -> Option<Arc<[ProjectionInvocationTemplate]>> {
        self.execution_facts.as_ref().map(Arc::clone)
    }

    pub(crate) fn with_numerical_status(
        mut self,
        source: CudaBufferRegion,
        offsets: Vec<u64>,
        failure_mask: u32,
        deferred: bool,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        if source.runtime_instance != self.runtime_instance
            || offsets.is_empty()
            || failure_mask == 0
            || offsets.iter().any(|offset| {
                offset % 4 != 0
                    || offset
                        .checked_add(4)
                        .is_none_or(|end| end > source.length_bytes)
            })
            || (deferred
                && self.program_binding_patch.as_ref().is_none_or(|patch| {
                    patch.destination.device_ptr != source.device_ptr
                        || patch.destination.length_bytes != source.length_bytes
                }))
        {
            return Err(CudaDeviceRuntimeError::contract(
                "numerical status differs from its owned CUDA binding",
            ));
        }
        let mut host =
            unsafe { source.context().alloc_pinned::<u32>(offsets.len()) }.map_err(|error| {
                CudaDeviceRuntimeError::driver("numerical status host allocation", error)
            })?;
        host.as_mut_slice()
            .map_err(|error| {
                CudaDeviceRuntimeError::driver("numerical status initialization", error)
            })?
            .fill(0);
        self.completion_checks
            .push(Arc::new(CudaCompletionReadback {
                source,
                offsets,
                failure_mask,
                deferred,
                host: Mutex::new(host),
            }));
        if !deferred {
            // The submission-specific host destination must not enter a cached
            // CUDA graph. Typed, non-aliasing binding checks keep replay enabled.
            self.replay_key = None;
            self.reusable_address_scope = None;
        }
        Ok(self)
    }

    /// Backend-local operation providers use this constructor after translating
    /// every logical invocation view into owned physical regions.
    pub(crate) fn operation(
        operation: &'static str,
        regions: Vec<CudaBufferRegion>,
        enqueue: impl Fn(&CudaStream, &[CudaBufferRegion]) -> Result<(), CudaDeviceRuntimeError>
            + Send
            + 'static,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::operation_inner(
            operation,
            regions,
            Vec::new(),
            None,
            move |stream, _blas, regions, _host_storage| enqueue(stream, regions),
        )
    }

    /// An eager retained-plan dependency whose cold scan is conditional on
    /// shared event publication. Its enqueue receipt, never the declaration,
    /// determines the physical work attributed to this submission.
    pub(crate) fn conditional_dependency(
        operation: DeviceNativeOperationId,
        regions: Vec<CudaBufferRegion>,
        enqueue: impl Fn(
                &CudaStream,
                &[CudaBufferRegion],
            ) -> Result<CudaDependencyWork, CudaDeviceRuntimeError>
            + Send
            + 'static,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        let runtime_instance = common_runtime_instance(&regions)?;
        let causal_modules = causal_retention_for_regions(&regions);
        Ok(Self {
            runtime_instance,
            operation: operation.as_str(),
            batching_form: DeviceBatchingForm::Scalar,
            participant_start: 0,
            participant_count: 0,
            token_count: 0,
            compute_dispatch_count: 0,
            transfer_command_count: 0,
            executable: Some(Arc::new(CudaCommandExecutable {
                regions,
                host_storage: Vec::new(),
                host_upload_layout: None,
                work_declaration: CudaWorkDeclaration::ConditionalDependency,
                enqueue: Mutex::new(CudaEnqueueAction::ConditionalDependency(Box::new(
                    move |stream, _blas, regions, _storage| {
                        enqueue(stream, regions).map(CudaEnqueuedWork::Dependency)
                    },
                ))),
                _causal_modules: causal_modules,
            })),
            fence_dependencies: Vec::new(),
            binding_owner_tables: Vec::new(),
            replay_key: None,
            reusable_address_scope: None,
            replay_gap_reason: None,
            binding_program: None,
            program_binding_patch: None,
            reusable_execution: None,
            tensor_work: None,
            tensor_transfer: None,
            tensor_flight: None,
            execution_facts: None,
            completion_checks: Vec::new(),
        })
    }

    pub(crate) fn replayable_operation(
        operation: &'static str,
        regions: Vec<CudaBufferRegion>,
        replay_key: CudaCommandReplayKey,
        enqueue: impl Fn(&CudaStream, &[CudaBufferRegion]) -> Result<(), CudaDeviceRuntimeError>
            + Send
            + 'static,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::operation_inner(
            operation,
            regions,
            Vec::new(),
            Some(replay_key),
            move |stream, _blas, regions, _host_storage| enqueue(stream, regions),
        )
    }

    pub(crate) fn operation_with_blas(
        operation: &'static str,
        regions: Vec<CudaBufferRegion>,
        enqueue: impl Fn(&CudaStream, &CudaBlas, &[CudaBufferRegion]) -> Result<(), CudaDeviceRuntimeError>
            + Send
            + 'static,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::operation_inner(
            operation,
            regions,
            Vec::new(),
            None,
            move |stream, blas, regions, _host_storage| enqueue(stream, blas, regions),
        )
    }

    /// Encodes eager work while retaining additional submission-scoped
    /// allocations through the completion fence. Fence dependencies are not
    /// executable inputs and never make the command replayable.
    pub(crate) fn operation_with_blas_and_fence_dependencies(
        operation: &'static str,
        regions: Vec<CudaBufferRegion>,
        fence_dependencies: Vec<CudaBufferRegion>,
        enqueue: impl Fn(&CudaStream, &CudaBlas, &[CudaBufferRegion]) -> Result<(), CudaDeviceRuntimeError>
            + Send
            + 'static,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::operation_inner(
            operation,
            regions,
            fence_dependencies,
            None,
            move |stream, blas, regions, _host_storage| enqueue(stream, blas, regions),
        )
    }

    pub(crate) fn replayable_operation_with_blas(
        operation: &'static str,
        regions: Vec<CudaBufferRegion>,
        replay_key: CudaCommandReplayKey,
        enqueue: impl Fn(&CudaStream, &CudaBlas, &[CudaBufferRegion]) -> Result<(), CudaDeviceRuntimeError>
            + Send
            + 'static,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::operation_inner(
            operation,
            regions,
            Vec::new(),
            Some(replay_key),
            move |stream, blas, regions, _host_storage| enqueue(stream, blas, regions),
        )
    }

    /// Encodes replayable work whose launch addresses are stable while keeping
    /// additional submission-scoped allocations alive through the completion
    /// fence. Fence dependencies do not participate in graph identity or scope.
    pub(crate) fn replayable_operation_with_blas_and_fence_dependencies(
        operation: &'static str,
        regions: Vec<CudaBufferRegion>,
        fence_dependencies: Vec<CudaBufferRegion>,
        replay_key: CudaCommandReplayKey,
        enqueue: impl Fn(&CudaStream, &CudaBlas, &[CudaBufferRegion]) -> Result<(), CudaDeviceRuntimeError>
            + Send
            + 'static,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::operation_inner(
            operation,
            regions,
            fence_dependencies,
            Some(replay_key),
            move |stream, blas, regions, _host_storage| enqueue(stream, blas, regions),
        )
    }

    pub(crate) fn operation_with_host_storage_and_blas(
        operation: &'static str,
        regions: Vec<CudaBufferRegion>,
        host_storage: Vec<Box<[u8]>>,
        enqueue: impl Fn(
                &CudaStream,
                &CudaBlas,
                &[CudaBufferRegion],
                &[Box<[u8]>],
            ) -> Result<(), CudaDeviceRuntimeError>
            + Send
            + 'static,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::operation_with_host_storage_and_blas_inner(
            operation,
            regions,
            host_storage,
            Vec::new(),
            None,
            enqueue,
        )
    }

    pub(crate) fn replayable_operation_with_host_storage_and_blas(
        operation: &'static str,
        regions: Vec<CudaBufferRegion>,
        host_storage: Vec<Box<[u8]>>,
        replay_key: CudaCommandReplayKey,
        enqueue: impl Fn(
                &CudaStream,
                &CudaBlas,
                &[CudaBufferRegion],
                &[Box<[u8]>],
            ) -> Result<(), CudaDeviceRuntimeError>
            + Send
            + 'static,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::operation_with_host_storage_and_blas_inner(
            operation,
            regions,
            host_storage,
            Vec::new(),
            Some(replay_key),
            enqueue,
        )
    }

    pub(crate) fn replayable_operation_with_host_storage_blas_and_fence_dependencies(
        operation: &'static str,
        regions: Vec<CudaBufferRegion>,
        host_storage: Vec<Box<[u8]>>,
        fence_dependencies: Vec<CudaBufferRegion>,
        replay_key: CudaCommandReplayKey,
        enqueue: impl Fn(
                &CudaStream,
                &CudaBlas,
                &[CudaBufferRegion],
                &[Box<[u8]>],
            ) -> Result<(), CudaDeviceRuntimeError>
            + Send
            + 'static,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::operation_with_host_storage_and_blas_inner(
            operation,
            regions,
            host_storage,
            fence_dependencies,
            Some(replay_key),
            enqueue,
        )
    }

    fn operation_with_host_storage_and_blas_inner(
        operation: &'static str,
        regions: Vec<CudaBufferRegion>,
        host_storage: Vec<Box<[u8]>>,
        fence_dependencies: Vec<CudaBufferRegion>,
        replay_key: Option<CudaCommandReplayKey>,
        enqueue: impl Fn(
                &CudaStream,
                &CudaBlas,
                &[CudaBufferRegion],
                &[Box<[u8]>],
            ) -> Result<(), CudaDeviceRuntimeError>
            + Send
            + 'static,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        let runtime_instance = common_runtime_instance(&regions)?;
        validate_fence_dependencies(runtime_instance, &fence_dependencies)?;
        if host_storage.iter().any(|storage| storage.is_empty()) {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA operation host storage contains an empty region",
            ));
        }
        let (replay_key, reusable_address_scope, replay_gap_reason) =
            bind_replay_contract(replay_key, operation, &regions, &host_storage);
        Ok(Self {
            runtime_instance,
            operation,
            batching_form: DeviceBatchingForm::Scalar,
            participant_start: 0,
            participant_count: 0,
            token_count: 0,
            compute_dispatch_count: 0,
            transfer_command_count: 0,
            executable: Some(Arc::new(CudaCommandExecutable::static_work(
                regions,
                host_storage,
                Box::new(enqueue),
            ))),
            fence_dependencies,
            binding_owner_tables: Vec::new(),
            replay_key,
            reusable_address_scope,
            replay_gap_reason,
            binding_program: None,
            program_binding_patch: None,
            reusable_execution: None,
            tensor_work: None,
            tensor_transfer: None,
            tensor_flight: None,
            execution_facts: None,
            completion_checks: Vec::new(),
        })
    }

    fn operation_inner(
        operation: &'static str,
        regions: Vec<CudaBufferRegion>,
        fence_dependencies: Vec<CudaBufferRegion>,
        replay_key: Option<CudaCommandReplayKey>,
        enqueue: impl Fn(
                &CudaStream,
                &CudaBlas,
                &[CudaBufferRegion],
                &[Box<[u8]>],
            ) -> Result<(), CudaDeviceRuntimeError>
            + Send
            + 'static,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        let runtime_instance = common_runtime_instance(&regions)?;
        validate_fence_dependencies(runtime_instance, &fence_dependencies)?;
        let host_storage = Vec::new();
        let (replay_key, reusable_address_scope, replay_gap_reason) =
            bind_replay_contract(replay_key, operation, &regions, &host_storage);
        Ok(Self {
            runtime_instance,
            operation,
            batching_form: DeviceBatchingForm::Scalar,
            participant_start: 0,
            participant_count: 0,
            token_count: 0,
            compute_dispatch_count: 0,
            transfer_command_count: 0,
            executable: Some(Arc::new(CudaCommandExecutable::static_work(
                regions,
                host_storage,
                Box::new(enqueue),
            ))),
            fence_dependencies,
            binding_owner_tables: Vec::new(),
            replay_key,
            reusable_address_scope,
            replay_gap_reason,
            binding_program: None,
            program_binding_patch: None,
            reusable_execution: None,
            tensor_work: None,
            tensor_transfer: None,
            tensor_flight: None,
            execution_facts: None,
            completion_checks: Vec::new(),
        })
    }

    fn transfer(
        runtime_instance: u64,
        operation: &'static str,
        regions: Vec<CudaBufferRegion>,
        host_storage: Vec<Box<[u8]>>,
        enqueue: EnqueueAction,
    ) -> Self {
        let executable = Arc::new(CudaCommandExecutable::static_work(
            regions,
            host_storage,
            enqueue,
        ));
        Self {
            runtime_instance,
            operation,
            batching_form: DeviceBatchingForm::Scalar,
            participant_start: 0,
            participant_count: 0,
            token_count: 0,
            compute_dispatch_count: 0,
            transfer_command_count: 1,
            executable: Some(executable),
            fence_dependencies: Vec::new(),
            binding_owner_tables: Vec::new(),
            replay_key: None,
            reusable_address_scope: None,
            replay_gap_reason: None,
            binding_program: None,
            program_binding_patch: None,
            reusable_execution: None,
            tensor_work: None,
            tensor_transfer: None,
            tensor_flight: None,
            execution_facts: None,
            completion_checks: Vec::new(),
        }
    }

    pub(crate) fn program_binding_patch(
        operation: &'static str,
        binding: ProgramBindingNodeBinding,
        destination: CudaBufferRegion,
        writes: Vec<CudaProgramBindingWrite>,
        fence_dependencies: Vec<CudaBufferRegion>,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        let runtime_instance = destination.runtime_instance;
        validate_fence_dependencies(runtime_instance, &fence_dependencies)?;
        Self::program_binding_patch_with_retention(
            operation,
            binding,
            destination,
            writes,
            CudaProgramBindingRetention::Legacy(fence_dependencies),
        )
    }

    pub(crate) fn indexed_program_binding_patch(
        operation: &'static str,
        binding: ProgramBindingNodeBinding,
        destination: CudaBufferRegion,
        writes: Vec<CudaProgramBindingWrite>,
        owners: Arc<CudaSegmentOwnerTable>,
        ranges: Vec<CudaSegmentRange>,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        for range in &ranges {
            if owners.region(range)?.runtime_instance != destination.runtime_instance {
                return Err(CudaDeviceRuntimeError::contract(
                    "segment owner belongs to another CUDA runtime",
                ));
            }
        }
        Self::program_binding_patch_with_retention(
            operation,
            binding,
            destination,
            writes,
            CudaProgramBindingRetention::Indexed { owners, ranges },
        )
    }

    fn program_binding_patch_with_retention(
        operation: &'static str,
        binding: ProgramBindingNodeBinding,
        destination: CudaBufferRegion,
        mut writes: Vec<CudaProgramBindingWrite>,
        retention: CudaProgramBindingRetention,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        let runtime_instance = destination.runtime_instance;
        let slot = binding.slot();
        if destination.element_type != ElementType::U8
            || destination.length_bytes == 0
            || destination.length_bytes > slot.capacity_size_bytes()
            || writes.is_empty()
        {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA program binding destination differs from its compiled slot",
            ));
        }
        writes.sort_by_key(|write| write.destination_offset_bytes);
        let mut prior_end = 0_u64;
        for write in &writes {
            let payload_bytes = u64::try_from(write.payload.len()).map_err(|_| {
                CudaDeviceRuntimeError::contract("CUDA program binding payload exceeds u64")
            })?;
            let end = write
                .destination_offset_bytes
                .checked_add(payload_bytes)
                .ok_or_else(|| {
                    CudaDeviceRuntimeError::contract(
                        "CUDA program binding write range overflows u64",
                    )
                })?;
            if write.destination_offset_bytes < prior_end || end > destination.length_bytes {
                return Err(CudaDeviceRuntimeError::contract(
                    "CUDA program binding writes overlap or exceed the logical slot",
                ));
            }
            prior_end = end;
        }
        Ok(Self {
            runtime_instance,
            operation,
            batching_form: DeviceBatchingForm::Scalar,
            participant_start: 0,
            participant_count: 0,
            token_count: 0,
            compute_dispatch_count: 0,
            transfer_command_count: 0,
            executable: None,
            fence_dependencies: Vec::new(),
            binding_owner_tables: Vec::new(),
            replay_key: None,
            reusable_address_scope: None,
            replay_gap_reason: None,
            binding_program: None,
            program_binding_patch: Some(CudaProgramBindingPatch {
                binding,
                destination,
                writes,
                retention,
            }),
            reusable_execution: None,
            tensor_work: None,
            tensor_transfer: None,
            tensor_flight: None,
            execution_facts: None,
            completion_checks: Vec::new(),
        })
    }

    pub(crate) fn with_work_attribution(
        mut self,
        batching_form: DeviceBatchingForm,
        participant_count: u32,
        token_count: u64,
        compute_dispatch_count: u64,
        transfer_command_count: u64,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        if self.tensor_work.is_some()
            || participant_count == 0
            || (compute_dispatch_count == 0 && transfer_command_count == 0)
        {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA operation attribution has no participants or native work",
            ));
        }
        self.batching_form = batching_form;
        self.participant_start = 0;
        self.participant_count = participant_count;
        self.token_count = token_count;
        self.compute_dispatch_count = compute_dispatch_count;
        self.transfer_command_count = transfer_command_count;
        Ok(self)
    }

    /// Eager fixed-tensor work; these counts are observations, not resource authority.
    pub(crate) fn with_tensor_work(
        mut self,
        element_count: u64,
        arithmetic_operations: u64,
        compute_dispatch_count: u64,
        transfer_command_count: u64,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        if self.participant_count != 0
            || self.token_count != 0
            || self.tensor_work.is_some()
            || self.replay_key.is_some()
            || self.reusable_address_scope.is_some()
            || self.reusable_execution.is_some()
            || self.work_declaration() != CudaWorkDeclaration::Static
            || (compute_dispatch_count == 0 && transfer_command_count == 0)
        {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA tensor work requires an unattributed eager command",
            ));
        }
        let work = DeviceCommandLogicalWork::tensor(element_count, arithmetic_operations)
            .map_err(|error| CudaDeviceRuntimeError::contract(error.to_string()))?;
        self.batching_form = work.batching_form();
        self.participant_start = work.participant_start();
        self.participant_count = work.participant_count();
        self.tensor_work = Some(work);
        self.compute_dispatch_count = compute_dispatch_count;
        self.transfer_command_count = transfer_command_count;
        Ok(self)
    }

    fn with_initialization_native_work(
        mut self,
        compute_dispatch_count: u64,
        transfer_command_count: u64,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        if compute_dispatch_count == 0 || transfer_command_count == 0 {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA static transform attribution requires compute and transfer work",
            ));
        }
        self.compute_dispatch_count = compute_dispatch_count;
        self.transfer_command_count = transfer_command_count;
        Ok(self)
    }

    fn bind_core_logical_work(
        mut self,
        logical_work: DeviceCommandLogicalWork,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        if self.participant_count != 0 || self.token_count != 0 || self.tensor_work.is_some() {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA core logical work cannot replace provider command attribution",
            ));
        }
        self.batching_form = logical_work.batching_form();
        self.participant_start = logical_work.participant_start();
        self.participant_count = logical_work.participant_count();
        match logical_work.token_count() {
            Some(tokens) => self.token_count = tokens,
            None => self.tensor_work = Some(logical_work),
        }
        Ok(self)
    }

    fn reusable_execution(
        runtime_instance: u64,
        invocation: DeviceReusableExecutionInvocation,
    ) -> Self {
        let participant_count = invocation.participant_count();
        let token_count = invocation.token_count();
        let executable = Arc::new(CudaCommandExecutable::static_work(
            Vec::new(),
            Vec::new(),
            Box::new(|_, _, _, _| {
                Err(CudaDeviceRuntimeError::contract(
                    "direct reusable execution must be resolved by the owning stream cache",
                ))
            }),
        ));
        Self {
            runtime_instance,
            operation: "vnext_reusable_execution",
            batching_form: DeviceBatchingForm::ParticipantLoop,
            participant_start: 0,
            participant_count,
            token_count,
            compute_dispatch_count: 1,
            transfer_command_count: 0,
            executable: Some(executable),
            fence_dependencies: Vec::new(),
            binding_owner_tables: Vec::new(),
            replay_key: None,
            reusable_address_scope: None,
            replay_gap_reason: None,
            binding_program: None,
            program_binding_patch: None,
            reusable_execution: Some(invocation),
            tensor_work: None,
            tensor_transfer: None,
            tensor_flight: None,
            execution_facts: None,
            completion_checks: Vec::new(),
        }
    }

    fn coalesced_program_bindings(
        mut commands: Vec<Self>,
        upload_counters: Arc<ProgramBindingUploadCounters>,
        scatter: Option<(&binding_scatter::BindingScatter, &Arc<CudaStream>)>,
    ) -> Result<Vec<Self>, CudaDeviceRuntimeError> {
        if commands.is_empty() {
            return Ok(commands);
        }
        let typed_patch_count = commands
            .iter()
            .filter(|command| command.program_binding_patch.is_some())
            .count();
        if typed_patch_count == 0 {
            if commands.len() == 1 {
                return Ok(commands);
            }
            return Self::coalesced_opaque_program_bindings(commands);
        }
        if typed_patch_count != commands.len() {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA program binding prelude mixes typed and opaque patches",
            ));
        }

        let runtime_instance = commands[0].runtime_instance;
        let participant_start = commands[0].participant_start;
        let participant_count = commands[0].participant_count;
        let token_count = commands[0].token_count;
        if participant_count == 0
            || commands.iter().any(|command| {
                command.runtime_instance != runtime_instance
                    || command.participant_start != participant_start
                    || command.participant_count != participant_count
                    || command.token_count != token_count
                    || command.compute_dispatch_count != 0
                    || command.transfer_command_count == 0
                    || command.replay_key.is_some()
                    || command.reusable_address_scope.is_some()
            })
        {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA typed program bindings are not one compatible prelude",
            ));
        }

        let completion_checks = commands
            .iter_mut()
            .flat_map(|command| std::mem::take(&mut command.completion_checks))
            .collect::<Vec<_>>();
        if completion_checks.iter().any(|check| !check.deferred) {
            return Err(CudaDeviceRuntimeError::contract(
                "program-binding prelude has eager numerical checks",
            ));
        }
        let mut patches = commands
            .iter_mut()
            .map(|command| {
                command.program_binding_patch.take().ok_or_else(|| {
                    CudaDeviceRuntimeError::contract(
                        "CUDA typed program binding patch disappeared during coalescing",
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        patches.sort_by_key(|patch| patch.binding.node_index());
        let first = patches.first().expect("non-empty typed patch set");
        let layout = first.binding.layout();
        let lane_slot = first.binding.lane_slot_identity();
        let plan_hash = first.binding.plan_hash();
        if patches.len() != layout.slots().len()
            || patches.iter().zip(layout.slots()).any(|(patch, slot)| {
                patch.binding.node_index() != slot.node_index()
                    || patch.binding.plan_hash() != plan_hash
                    || patch.binding.layout().fingerprint() != layout.fingerprint()
                    || patch.binding.lane_slot_identity() != lane_slot
                    || patch.binding.slot() != slot
            })
        {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA typed program bindings do not cover one compiled layout exactly",
            ));
        }

        let layout_physical_size_bytes = layout.physical_size_bytes();
        let first_destination = first.destination.clone();
        let first_slot_offset_bytes = first.binding.slot().physical_offset_bytes();
        let arena_device_ptr = first_destination
            .device_ptr
            .checked_sub(first_slot_offset_bytes)
            .ok_or_else(|| {
                CudaDeviceRuntimeError::contract(
                    "CUDA program binding arena base pointer underflows",
                )
            })?;
        let allocation_end = first_destination
            ._allocation
            .aligned_ptr
            .checked_add(first_destination._allocation.requested_bytes)
            .ok_or_else(|| {
                CudaDeviceRuntimeError::contract("CUDA program binding allocation end overflows")
            })?;
        let arena_end = arena_device_ptr
            .checked_add(layout_physical_size_bytes)
            .ok_or_else(|| {
                CudaDeviceRuntimeError::contract("CUDA program binding arena end overflows")
            })?;
        if arena_device_ptr < first_destination._allocation.aligned_ptr
            || arena_end > allocation_end
        {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA compiled program binding arena exceeds its admitted allocation",
            ));
        }

        let mut fence_dependencies = Vec::new();
        let mut binding_owner_tables = commands
            .iter_mut()
            .flat_map(|command| std::mem::take(&mut command.binding_owner_tables))
            .collect::<Vec<_>>();
        let mut arena_writes = Vec::new();
        let mut upload_plan = DeviceProgramBindingUploadSnapshot {
            physical_arena_bytes: layout_physical_size_bytes,
            ..Default::default()
        };
        for patch in patches {
            let slot = patch.binding.slot();
            let expected_device_ptr = arena_device_ptr
                .checked_add(slot.physical_offset_bytes())
                .ok_or_else(|| {
                    CudaDeviceRuntimeError::contract("CUDA program binding slot pointer overflows")
                })?;
            if patch.destination.runtime_instance != runtime_instance
                || patch.destination.device_ptr != expected_device_ptr
                || patch.destination.element_type != ElementType::U8
                || !Arc::ptr_eq(
                    &patch.destination._allocation,
                    &first_destination._allocation,
                )
            {
                return Err(CudaDeviceRuntimeError::contract(
                    "CUDA program binding patch destination differs from its arena slot",
                ));
            }
            upload_plan.logical_arena_bytes = upload_plan
                .logical_arena_bytes
                .checked_add(patch.destination.length_bytes)
                .ok_or_else(|| {
                    CudaDeviceRuntimeError::contract("program binding logical byte count overflows")
                })?;
            for mut write in patch.writes {
                upload_plan.live_payload_bytes = upload_plan
                    .live_payload_bytes
                    .checked_add(write.live_payload_bytes)
                    .ok_or_else(|| {
                        CudaDeviceRuntimeError::contract(
                            "program binding live byte count overflows",
                        )
                    })?;
                let bytes = u64::try_from(write.payload.len()).map_err(|_| {
                    CudaDeviceRuntimeError::contract("program binding upload exceeds u64")
                })?;
                upload_plan.planned_upload_bytes = upload_plan
                    .planned_upload_bytes
                    .checked_add(bytes)
                    .ok_or_else(|| {
                        CudaDeviceRuntimeError::contract(
                            "program binding upload byte count overflows",
                        )
                    })?;
                write.destination_offset_bytes = slot
                    .physical_offset_bytes()
                    .checked_add(write.destination_offset_bytes)
                    .ok_or_else(|| {
                        CudaDeviceRuntimeError::contract(
                            "CUDA sparse program binding write offset overflows",
                        )
                    })?;
                arena_writes.push(write);
            }
            match patch.retention {
                CudaProgramBindingRetention::Legacy(regions) => fence_dependencies.extend(regions),
                CudaProgramBindingRetention::Indexed { owners, .. } => {
                    binding_owner_tables.push(owners)
                }
            }
        }

        let transfers =
            coalesce_program_binding_transfers(arena_writes, layout_physical_size_bytes)?;
        let transfer_command_count = u64::try_from(transfers.len()).map_err(|_| {
            CudaDeviceRuntimeError::contract(
                "CUDA sparse program binding transfer count exceeds u64",
            )
        })?;
        let mut regions = Vec::with_capacity(transfers.len());
        let mut transfer_shapes = Vec::with_capacity(transfers.len());
        for transfer in &transfers {
            let row_bytes_u64 = u64::try_from(transfer.row_bytes).map_err(|_| {
                CudaDeviceRuntimeError::contract("CUDA sparse program binding row size exceeds u64")
            })?;
            let trailing_rows =
                u64::try_from(transfer.row_count.saturating_sub(1)).map_err(|_| {
                    CudaDeviceRuntimeError::contract(
                        "CUDA sparse program binding row count exceeds u64",
                    )
                })?;
            let destination_span_bytes = transfer
                .destination_stride_bytes
                .checked_mul(trailing_rows)
                .and_then(|span| span.checked_add(row_bytes_u64))
                .ok_or_else(|| {
                    CudaDeviceRuntimeError::contract(
                        "CUDA sparse program binding destination span overflows",
                    )
                })?;
            let destination_end = transfer
                .destination_offset_bytes
                .checked_add(destination_span_bytes)
                .ok_or_else(|| {
                    CudaDeviceRuntimeError::contract(
                        "CUDA sparse program binding destination end overflows",
                    )
                })?;
            if destination_end > layout_physical_size_bytes {
                return Err(CudaDeviceRuntimeError::contract(
                    "CUDA sparse program binding transfer exceeds its arena",
                ));
            }
            let device_ptr = arena_device_ptr
                .checked_add(transfer.destination_offset_bytes)
                .ok_or_else(|| {
                    CudaDeviceRuntimeError::contract(
                        "CUDA sparse program binding destination pointer overflows",
                    )
                })?;
            regions.push(CudaBufferRegion {
                _allocation: Arc::clone(&first_destination._allocation),
                _core_retention: first_destination._core_retention.clone(),
                reusable_address_scope: first_destination.reusable_address_scope,
                runtime_instance,
                device_ptr,
                length_bytes: destination_span_bytes,
                element_type: ElementType::U8,
            });
            transfer_shapes.push((
                checked_usize(
                    transfer.destination_stride_bytes,
                    "CUDA sparse program binding destination stride",
                )?,
                transfer.row_bytes,
                transfer.row_count,
            ));
        }
        // Every original authority, layout, exact-allocation and range check
        // above also applies to scatter. Opaque commands never reach this path.
        let compact = match scatter {
            Some((scatter, allocation_stream)) => {
                scatter.prepare(allocation_stream, &transfers, layout_physical_size_bytes)?
            }
            None => None,
        };
        if let Some(binding_scatter::PreparedScatter { bytes, owner }) = compact {
            upload_plan.compact_scatter_preludes = 1;
            upload_plan.planned_upload_bytes = u64::try_from(bytes.len()).map_err(|_| {
                CudaDeviceRuntimeError::contract("compact program binding packet exceeds u64")
            })?;
            let executable = Arc::new(CudaCommandExecutable::static_work(
                regions,
                vec![bytes],
                Box::new(move |stream, _blas, _regions, host_storage| {
                    let mut upload_attempt = upload_counters.attempt(upload_plan);
                    let [payload] = host_storage else {
                        return Err(CudaDeviceRuntimeError::contract(
                            "compact program binding prelude requires exactly one packet",
                        ));
                    };
                    owner.upload(stream, payload)?;
                    upload_attempt.copied(payload.len() as u64, false);
                    owner.scatter(stream, arena_device_ptr)?;
                    upload_attempt.scatter_dispatched();
                    upload_attempt.succeeded();
                    Ok(())
                }),
            ));
            return Ok(vec![Self {
                runtime_instance,
                operation: "vnext_program_binding_compact_scatter_v1",
                batching_form: DeviceBatchingForm::ParticipantLoop,
                participant_start,
                participant_count,
                token_count,
                compute_dispatch_count: 1,
                transfer_command_count: 1,
                executable: Some(executable),
                fence_dependencies,
                binding_owner_tables,
                replay_key: None,
                reusable_address_scope: None,
                replay_gap_reason: None,
                binding_program: None,
                program_binding_patch: None,
                reusable_execution: None,
                tensor_work: None,
                tensor_transfer: None,
                tensor_flight: None,
                execution_facts: None,
                completion_checks,
            }]);
        }
        if scatter.is_some() {
            upload_plan.compact_scatter_sparse_fallback_preludes = 1;
        }
        let host_storage = transfers
            .into_iter()
            .map(|transfer| transfer.payload)
            .collect();
        let executable = Arc::new(CudaCommandExecutable::static_work(
            regions,
            host_storage,
            Box::new(move |stream, _blas, regions, host_storage| {
                let mut upload_attempt = upload_counters.attempt(upload_plan);
                if regions.len() != host_storage.len() || regions.len() != transfer_shapes.len() {
                    return Err(CudaDeviceRuntimeError::contract(
                        "CUDA sparse program binding transfer storage differs from its shape",
                    ));
                }
                for ((region, payload), &(destination_pitch, row_bytes, row_count)) in
                    regions.iter().zip(host_storage).zip(&transfer_shapes)
                {
                    if row_count == 1 {
                        unsafe {
                            cudarc::driver::result::memcpy_htod_async(
                                region.device_ptr,
                                payload.as_ref(),
                                stream.cu_stream(),
                            )
                        }
                        .map_err(|error| {
                            CudaDeviceRuntimeError::driver("sparse program binding upload", error)
                        })?;
                        upload_attempt.copied(payload.len() as u64, false);
                        continue;
                    }
                    let copy = cudarc::driver::sys::CUDA_MEMCPY2D {
                        srcXInBytes: 0,
                        srcY: 0,
                        srcMemoryType: cudarc::driver::sys::CUmemorytype::CU_MEMORYTYPE_HOST,
                        srcHost: payload.as_ptr().cast(),
                        srcDevice: 0,
                        srcArray: std::ptr::null_mut(),
                        srcPitch: row_bytes,
                        dstXInBytes: 0,
                        dstY: 0,
                        dstMemoryType: cudarc::driver::sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
                        dstHost: std::ptr::null_mut(),
                        dstDevice: region.device_ptr,
                        dstArray: std::ptr::null_mut(),
                        dstPitch: destination_pitch,
                        WidthInBytes: row_bytes,
                        Height: row_count,
                    };
                    unsafe { cudarc::driver::sys::cuMemcpy2DAsync_v2(&copy, stream.cu_stream()) }
                        .result()
                        .map_err(|error| {
                            CudaDeviceRuntimeError::driver(
                                "strided sparse program binding upload",
                                error,
                            )
                        })?;
                    upload_attempt.copied(payload.len() as u64, true);
                }
                upload_attempt.succeeded();
                Ok(())
            }),
        ));
        Ok(vec![Self {
            runtime_instance,
            operation: "vnext_program_binding_prelude",
            batching_form: DeviceBatchingForm::ParticipantLoop,
            participant_start,
            participant_count,
            token_count,
            compute_dispatch_count: 0,
            transfer_command_count,
            executable: Some(executable),
            fence_dependencies,
            binding_owner_tables,
            replay_key: None,
            reusable_address_scope: None,
            replay_gap_reason: None,
            binding_program: None,
            program_binding_patch: None,
            reusable_execution: None,
            tensor_work: None,
            tensor_transfer: None,
            tensor_flight: None,
            execution_facts: None,
            completion_checks,
        }])
    }

    fn coalesced_opaque_program_bindings(
        mut commands: Vec<Self>,
    ) -> Result<Vec<Self>, CudaDeviceRuntimeError> {
        let runtime_instance = commands[0].runtime_instance;
        let participant_start = commands[0].participant_start;
        let participant_count = commands[0].participant_count;
        let token_count = commands[0].token_count;
        if participant_count == 0
            || commands.iter().any(|command| {
                command.runtime_instance != runtime_instance
                    || command.participant_start != participant_start
                    || command.participant_count != participant_count
                    || command.token_count != token_count
                    || command.compute_dispatch_count != 0
                    || command.transfer_command_count == 0
                    || command.replay_key.is_some()
                    || command.reusable_address_scope.is_some()
                    || !command.completion_checks.is_empty()
            })
        {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA program bindings are not one compatible eager prelude",
            ));
        }
        let transfer_command_count = commands.iter().try_fold(0_u64, |total, command| {
            total
                .checked_add(command.transfer_command_count)
                .ok_or_else(|| {
                    CudaDeviceRuntimeError::contract(
                        "CUDA program binding transfer count overflows u64",
                    )
                })
        })?;
        let binding_owner_tables = commands
            .iter_mut()
            .flat_map(|command| std::mem::take(&mut command.binding_owner_tables))
            .collect();
        let executable = Arc::new(CudaCommandExecutable::static_work(
            Vec::new(),
            Vec::new(),
            Box::new(move |stream, blas, _regions, _host_storage| {
                commands
                    .iter()
                    .try_for_each(|command| command.enqueue(stream, blas).map(|_| ()))
            }),
        ));
        Ok(vec![Self {
            runtime_instance,
            operation: "vnext_program_binding_prelude",
            batching_form: DeviceBatchingForm::ParticipantLoop,
            participant_start,
            participant_count,
            token_count,
            compute_dispatch_count: 0,
            transfer_command_count,
            executable: Some(executable),
            fence_dependencies: Vec::new(),
            binding_owner_tables,
            replay_key: None,
            reusable_address_scope: None,
            replay_gap_reason: None,
            binding_program: None,
            program_binding_patch: None,
            reusable_execution: None,
            tensor_work: None,
            tensor_transfer: None,
            tensor_flight: None,
            execution_facts: None,
            completion_checks: Vec::new(),
        }])
    }

    pub(crate) fn enqueue(
        &self,
        stream: &CudaStream,
        blas: &CudaBlas,
    ) -> Result<CudaEnqueuedWork, CudaDeviceRuntimeError> {
        if let Some(upload) = &self.tensor_transfer {
            upload.enqueue(stream)?;
            return Ok(CudaEnqueuedWork::Static);
        }
        let executable = self.executable.as_ref().ok_or_else(|| {
            CudaDeviceRuntimeError::contract(
                "uncoalesced CUDA program binding patch cannot enqueue",
            )
        })?;
        let enqueue = executable
            .enqueue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let work = match &*enqueue {
            CudaEnqueueAction::Static(enqueue) => {
                enqueue(stream, blas, &executable.regions, &executable.host_storage)?;
                CudaEnqueuedWork::Static
            }
            CudaEnqueueAction::ConditionalDependency(enqueue) => {
                enqueue(stream, blas, &executable.regions, &executable.host_storage)?
            }
        };
        for check in self
            .completion_checks
            .iter()
            .filter(|check| !check.deferred)
        {
            check.enqueue(stream)?;
        }
        Ok(work)
    }

    pub(crate) const fn replay_key(&self) -> Option<CudaCommandReplayKey> {
        self.replay_key
    }

    fn work_declaration(&self) -> CudaWorkDeclaration {
        self.executable
            .as_ref()
            .map_or(CudaWorkDeclaration::Static, |executable| {
                executable.work_declaration
            })
    }

    fn interval_kind(&self, work: CudaEnqueuedWork) -> DeviceExecutionIntervalKind {
        match work {
            CudaEnqueuedWork::Dependency(CudaDependencyWork::ScanAndWait) => {
                DeviceExecutionIntervalKind::Compute
            }
            CudaEnqueuedWork::Dependency(CudaDependencyWork::Wait) => {
                DeviceExecutionIntervalKind::Dependency
            }
            CudaEnqueuedWork::Dependency(CudaDependencyWork::Batch { compute, .. }) => {
                if compute > 0 {
                    DeviceExecutionIntervalKind::Compute
                } else {
                    DeviceExecutionIntervalKind::Dependency
                }
            }
            CudaEnqueuedWork::Static if self.compute_dispatch_count > 0 => {
                DeviceExecutionIntervalKind::Compute
            }
            CudaEnqueuedWork::Static => DeviceExecutionIntervalKind::Transfer,
        }
    }

    pub(crate) fn reusable_execution_invocation(
        &self,
    ) -> Option<&DeviceReusableExecutionInvocation> {
        self.reusable_execution.as_ref()
    }

    pub(crate) fn replayed_logical_attribution(
        &self,
        logical_command_ordinal: u32,
        node_index: u32,
        reusable_graph_node_count: u32,
    ) -> Option<DeviceReplayedLogicalCommandAttribution> {
        DeviceReplayedLogicalCommandAttribution::new(
            logical_command_ordinal,
            node_index,
            DeviceNativeOperationId::new(self.operation)?,
            self.batching_form,
            self.participant_count,
            self.token_count,
            self.compute_dispatch_count,
            self.transfer_command_count,
            u64::from(reusable_graph_node_count),
        )
    }

    pub(crate) const fn reusable_address_scope(&self) -> Option<DeviceReusableAddressScope> {
        self.reusable_address_scope
    }

    pub(crate) const fn replay_gap_reason(
        &self,
    ) -> Option<DeviceReusableExecutionProgramGapReason> {
        self.replay_gap_reason
    }

    pub(crate) fn executable(&self) -> Arc<CudaCommandExecutable> {
        Arc::clone(
            self.executable
                .as_ref()
                .expect("replayable CUDA command owns an executable"),
        )
    }
}

fn bind_replay_contract(
    replay_key: Option<CudaCommandReplayKey>,
    operation: &'static str,
    regions: &[CudaBufferRegion],
    host_storage: &[Box<[u8]>],
) -> (
    Option<CudaCommandReplayKey>,
    Option<DeviceReusableAddressScope>,
    Option<DeviceReusableExecutionProgramGapReason>,
) {
    let Some(key) = replay_key else {
        return (
            None,
            None,
            Some(DeviceReusableExecutionProgramGapReason::ProviderReplayKeyMissing),
        );
    };
    let mut scope = DeviceReusableAddressScope::Plan;
    for region in regions {
        let Some(region_scope) = region.reusable_address_scope else {
            return (
                None,
                None,
                Some(DeviceReusableExecutionProgramGapReason::ReusableAddressScopeMissing),
            );
        };
        match region_scope {
            DeviceReusableAddressScope::Plan => {}
            DeviceReusableAddressScope::ExecutionLane(lane_id) => {
                match scope {
                    DeviceReusableAddressScope::Plan => {
                        scope = DeviceReusableAddressScope::ExecutionLane(lane_id);
                    }
                    DeviceReusableAddressScope::ExecutionLane(current) if current == lane_id => {}
                    DeviceReusableAddressScope::ExecutionLane(_) => return (
                        None,
                        None,
                        Some(DeviceReusableExecutionProgramGapReason::ReusableAddressScopeConflict),
                    ),
                }
            }
        }
    }
    (
        Some(
            key.bind_runtime_payload(
                operation,
                regions
                    .iter()
                    .map(|region| (region.device_ptr, region.length_bytes, region.element_type)),
                host_storage,
            ),
        ),
        Some(scope),
        None,
    )
}

fn common_runtime_instance(regions: &[CudaBufferRegion]) -> Result<u64, CudaDeviceRuntimeError> {
    let runtime_instance = regions
        .first()
        .map(|region| region.runtime_instance)
        .ok_or_else(|| CudaDeviceRuntimeError::contract("CUDA operation has no buffer regions"))?;
    if regions
        .iter()
        .any(|region| region.runtime_instance != runtime_instance)
    {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA operation mixes buffers from different runtime instances",
        ));
    }
    Ok(runtime_instance)
}

fn validate_fence_dependencies(
    runtime_instance: u64,
    dependencies: &[CudaBufferRegion],
) -> Result<(), CudaDeviceRuntimeError> {
    if dependencies
        .iter()
        .any(|region| region.runtime_instance != runtime_instance)
    {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA operation retains fence dependencies from another runtime instance",
        ));
    }
    Ok(())
}

fn cuda_submission_attribution(
    command_phases: &[ferrum_runtime::DeviceCommandPhase],
    command_node_indices: &[Option<u32>],
    commands: &[CudaDeviceCommand],
    execution_paths: &[DeviceExecutionPath],
    reusable_graph_node_counts: Option<&[Option<u64>]>,
    replayed_segments: Vec<DeviceReplayedSegmentAttribution>,
    observed_dependencies: Option<&[Option<CudaDependencyWork>]>,
) -> Result<DeviceSubmissionAttribution, CudaDeviceRuntimeError> {
    if command_phases.len() != commands.len()
        || command_node_indices.len() != commands.len()
        || execution_paths.len() != commands.len()
        || reusable_graph_node_counts.is_some_and(|counts| counts.len() != commands.len())
        || observed_dependencies.is_some_and(|work| work.len() != commands.len())
    {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA command attribution differs from its submitted batch",
        ));
    }
    let rows = commands
        .iter()
        .enumerate()
        .map(|(command_index, command)| {
            let command_index = u32::try_from(command_index)
                .map_err(|_| CudaDeviceRuntimeError::contract("CUDA command index exceeds u32"))?;
            let native_op_id =
                DeviceNativeOperationId::new(command.operation).ok_or_else(|| {
                    CudaDeviceRuntimeError::contract(
                        "CUDA command attribution has a non-portable native operation identity",
                    )
                })?;
            let observed = observed_dependencies.and_then(|work| work[command_index as usize]);
            let (compute, transfer, dependency) = match (command.work_declaration(), observed) {
                (CudaWorkDeclaration::Static, None) => (
                    command.compute_dispatch_count,
                    command.transfer_command_count,
                    0,
                ),
                (CudaWorkDeclaration::ConditionalDependency, Some(work)) => {
                    validate_conditional_dependency(
                        command,
                        command_phases[command_index as usize],
                        command_node_indices[command_index as usize],
                        execution_paths[command_index as usize],
                        reusable_graph_node_counts
                            .and_then(|counts| counts[command_index as usize]),
                    )?;
                    work.counts()
                }
                _ => {
                    return Err(CudaDeviceRuntimeError::contract(
                        "CUDA observed dependency work differs from its declaration",
                    ))
                }
            };
            if let Some(work) = command.tensor_work {
                validate_tensor_command(command)?;
                if execution_paths[command_index as usize] != DeviceExecutionPath::Eager
                    || reusable_graph_node_counts
                        .and_then(|counts| counts[command_index as usize])
                        .is_some()
                    || dependency != 0
                {
                    return Err(CudaDeviceRuntimeError::contract(
                        "CUDA tensor work cannot use token replay attribution",
                    ));
                }
                return DeviceNativeWorkAttribution::with_logical_work(
                    command_index,
                    command_node_indices[command_index as usize],
                    command_phases[command_index as usize],
                    native_op_id,
                    DeviceExecutionPath::Eager,
                    work,
                    compute,
                    transfer,
                )
                .ok_or_else(|| {
                    CudaDeviceRuntimeError::contract("invalid CUDA tensor attribution")
                });
            }
            DeviceNativeWorkAttribution::with_participant_range_and_dependencies(
                command_index,
                command_node_indices[command_index as usize],
                command_phases[command_index as usize],
                native_op_id,
                execution_paths[command_index as usize],
                command.batching_form,
                command.participant_start,
                command.participant_count,
                command.token_count,
                compute,
                transfer,
                reusable_graph_node_counts.and_then(|counts| counts[command_index as usize]),
                dependency,
            )
            .ok_or_else(|| {
                CudaDeviceRuntimeError::contract(
                    "CUDA command attribution has invalid native work metadata",
                )
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    DeviceSubmissionAttribution::with_replayed_segments(rows, replayed_segments).ok_or_else(|| {
        CudaDeviceRuntimeError::contract("CUDA submission attribution is empty or unordered")
    })
}

fn validate_conditional_dependency(
    command: &CudaDeviceCommand,
    phase: ferrum_runtime::DeviceCommandPhase,
    node_index: Option<u32>,
    execution_path: DeviceExecutionPath,
    graph_nodes: Option<u64>,
) -> Result<(), CudaDeviceRuntimeError> {
    use ferrum_runtime::DeviceCommandPhase;
    if command.tensor_work.is_some()
        || command.tensor_transfer.is_some()
        || phase != DeviceCommandPhase::DynamicBinding
        || node_index.is_some()
        || execution_path != DeviceExecutionPath::Eager
        || graph_nodes.is_some()
        || command.batching_form != DeviceBatchingForm::Scalar
        || command.participant_start != 0
        || command.participant_count != 0
        || command.token_count != 0
        || command.compute_dispatch_count != 0
        || command.transfer_command_count != 0
        || command.replay_key.is_some()
        || command.reusable_address_scope.is_some()
        || command.reusable_execution.is_some()
        || command.program_binding_patch.is_some()
        || !command.completion_checks.is_empty()
    {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA conditional dependency must remain an eager retained-plan prefix",
        ));
    }
    Ok(())
}

/// Validate encoded metadata before any enqueue. A conditional declaration
/// authorizes its eager dependency, but does not claim that a scan occurred.
fn validate_cuda_submission_attribution(
    phases: &[ferrum_runtime::DeviceCommandPhase],
    node_indices: &[Option<u32>],
    commands: &[CudaDeviceCommand],
    paths: &[DeviceExecutionPath],
    graph_counts: Option<&[Option<u64>]>,
) -> Result<(), CudaDeviceRuntimeError> {
    if phases.len() != commands.len()
        || node_indices.len() != commands.len()
        || paths.len() != commands.len()
        || graph_counts.is_some_and(|counts| counts.len() != commands.len())
        || commands.is_empty()
    {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA command attribution differs from its submitted batch",
        ));
    }
    for (index, command) in commands.iter().enumerate() {
        let native_op_id = DeviceNativeOperationId::new(command.operation).ok_or_else(|| {
            CudaDeviceRuntimeError::contract(
                "CUDA command attribution has a non-portable native operation identity",
            )
        })?;
        let command_index = u32::try_from(index)
            .map_err(|_| CudaDeviceRuntimeError::contract("CUDA command index exceeds u32"))?;
        let graph_nodes = graph_counts.and_then(|counts| counts[index]);
        if command.work_declaration() == CudaWorkDeclaration::ConditionalDependency {
            validate_conditional_dependency(
                command,
                phases[index],
                node_indices[index],
                paths[index],
                graph_nodes,
            )?;
        } else if let Some(work) = command.tensor_work {
            validate_tensor_command(command)?;
            if paths[index] != DeviceExecutionPath::Eager
                || graph_nodes.is_some()
                || DeviceNativeWorkAttribution::with_logical_work(
                    command_index,
                    node_indices[index],
                    phases[index],
                    native_op_id,
                    paths[index],
                    work,
                    command.compute_dispatch_count,
                    command.transfer_command_count,
                )
                .is_none()
            {
                return Err(CudaDeviceRuntimeError::contract(
                    "invalid CUDA eager tensor attribution",
                ));
            }
        } else if DeviceNativeWorkAttribution::with_participant_range(
            command_index,
            node_indices[index],
            phases[index],
            native_op_id,
            paths[index],
            command.batching_form,
            command.participant_start,
            command.participant_count,
            command.token_count,
            command.compute_dispatch_count,
            command.transfer_command_count,
            graph_nodes,
        )
        .is_none()
        {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA command attribution has invalid native work metadata",
            ));
        }
    }
    Ok(())
}

pub struct CudaDeviceStream {
    id: u64,
    runtime_instance: u64,
    stream: Arc<CudaStream>,
    blas: Option<Arc<CudaBlasOwner>>,
    state: Arc<CudaStreamState>,
    executable_cache: CudaExecutableCache,
    terminal_readback_pool: Arc<terminal_readback::Pool>,
    tensor_lane: Option<Arc<tensor_eager::TensorLaneRetention>>,
    idle_native_lanes: std::sync::Weak<idle_lanes::IdleNativeLanes>,
}

impl fmt::Debug for CudaDeviceStream {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CudaDeviceStream")
            .field("id", &self.id)
            .field("runtime_instance", &self.runtime_instance)
            .field("state", &self.state.snapshot())
            .finish_non_exhaustive()
    }
}

impl Drop for CudaDeviceStream {
    fn drop(&mut self) {
        if !self.state.is_quiescent() {
            // An indeterminate lane must retain captured pointer ownership.
            // Normal executor shutdown reaches quiescence and destroys every
            // graph without a device-wide synchronization.
            self.executable_cache.leak_if_in_flight();
            self.return_retired_native_lane();
            return;
        }
        self.return_retired_native_lane();
    }
}

struct CudaStreamState {
    recording: AtomicBool,
    failed: AtomicBool,
    in_flight: AtomicU64,
}

impl CudaStreamState {
    fn new() -> Self {
        Self {
            recording: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            in_flight: AtomicU64::new(0),
        }
    }

    fn snapshot(&self) -> StreamState {
        if self.failed.load(Ordering::Acquire) {
            StreamState::Failed
        } else if self.recording.load(Ordering::Acquire) {
            StreamState::Recording
        } else if self.in_flight.load(Ordering::Acquire) == 0 {
            StreamState::Ready
        } else {
            StreamState::Submitted
        }
    }

    fn is_quiescent(&self) -> bool {
        !self.failed.load(Ordering::Acquire)
            && !self.recording.load(Ordering::Acquire)
            && self.in_flight.load(Ordering::Acquire) == 0
    }

    fn begin_submission(&self) -> Result<(), CudaDeviceRuntimeError> {
        if self.failed.load(Ordering::Acquire)
            || self
                .recording
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
        {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA stream is failed or already recording a submission",
            ));
        }
        if self.failed.load(Ordering::Acquire) {
            self.recording.store(false, Ordering::Release);
            return Err(CudaDeviceRuntimeError::contract("CUDA stream is failed"));
        }
        Ok(())
    }

    fn submission_recorded(&self) -> Result<(), CudaDeviceRuntimeError> {
        self.in_flight
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |current| {
                current.checked_add(1)
            })
            .map_err(|_| CudaDeviceRuntimeError::contract("CUDA in-flight count overflowed"))?;
        self.recording.store(false, Ordering::Release);
        Ok(())
    }

    fn finish_one(&self) {
        let _ = self
            .in_flight
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |current| {
                current.checked_sub(1)
            });
    }

    fn fail(&self) {
        self.failed.store(true, Ordering::Release);
        self.recording.store(false, Ordering::Release);
    }

    fn synchronized(&self) {
        self.in_flight.store(0, Ordering::Release);
        self.recording.store(false, Ordering::Release);
    }
}

pub struct CudaDeviceFence {
    event: CudaEvent,
    timing: CudaFenceTiming,
    command_timing: CudaFenceCommandTiming,
    attribution: Option<DeviceSubmissionAttribution>,
    execution_facts: Option<DeviceSubmissionExecutionFacts>,
    stream_state: Arc<CudaStreamState>,
    terminal_accounted: AtomicBool,
    _stream: Arc<CudaStream>,
    _blas: Option<Arc<CudaBlasOwner>>,
    _commands: Vec<CudaDeviceCommand>,
}

impl Drop for CudaDeviceFence {
    fn drop(&mut self) {
        if self
            ._commands
            .iter()
            .any(|command| command.tensor_flight.is_some())
            && !self.terminal_accounted.load(Ordering::Acquire)
            && (self.stream_state.recording.load(Ordering::Acquire)
                || self.stream_state.in_flight.load(Ordering::Acquire) != 0)
        {
            // A caller dropping an unobserved fence cannot revoke DMA owners.
            // Core normally recovers through its reaper; abandonment retains
            // the native owners and their quotas conservatively.
            self.stream_state.fail();
            std::mem::forget(Arc::clone(&self._stream));
            std::mem::forget(self._blas.clone());
            std::mem::forget(std::mem::take(&mut self._commands));
        }
    }
}

enum CudaFenceTiming {
    NotRequested,
    Events { start: CudaEvent },
    Unavailable,
}

impl CudaFenceTiming {
    fn origin(&self) -> Option<&CudaEvent> {
        match self {
            Self::Events { start } => Some(start),
            Self::NotRequested | Self::Unavailable => None,
        }
    }
}

enum CudaExecutionSpanEventMeasurement {
    Events { start: CudaEvent, end: CudaEvent },
    Unavailable(DeviceTimingUnavailableReason),
}

struct CudaExecutionSpanEventTiming {
    start_command_index: u32,
    end_command_index: u32,
    span_kind: DeviceExecutionSpanKind,
    interval_kind: DeviceExecutionIntervalKind,
    operation: &'static str,
    reusable_executable_fingerprint: Option<Arc<str>>,
    measurement: CudaExecutionSpanEventMeasurement,
}

impl CudaExecutionSpanEventTiming {
    fn new(
        start_command_index: usize,
        end_command_index: usize,
        span_kind: DeviceExecutionSpanKind,
        interval_kind: DeviceExecutionIntervalKind,
        operation: &'static str,
        reusable_executable_fingerprint: Option<Arc<str>>,
        events: Option<(CudaEvent, CudaEvent)>,
    ) -> Option<Self> {
        let start_command_index = u32::try_from(start_command_index).ok()?;
        let end_command_index = u32::try_from(end_command_index).ok()?;
        let measurement = events.map_or(
            CudaExecutionSpanEventMeasurement::Unavailable(
                DeviceTimingUnavailableReason::BackendMeasurementFailed,
            ),
            |(start, end)| CudaExecutionSpanEventMeasurement::Events { start, end },
        );
        Some(Self {
            start_command_index,
            end_command_index,
            span_kind,
            interval_kind,
            operation,
            reusable_executable_fingerprint,
            measurement,
        })
    }

    fn resolve(&self, origin: &CudaEvent) -> Option<DeviceSubmissionExecutionSpan> {
        let span = match &self.measurement {
            CudaExecutionSpanEventMeasurement::Events { start, end } => {
                let interval = cuda_event_elapsed_ns(origin, start)
                    .zip(cuda_event_elapsed_ns(origin, end))
                    .and_then(|(start_offset_ns, end_offset_ns)| {
                        DeviceExecutionInterval::new_labeled(
                            self.interval_kind,
                            start_offset_ns,
                            end_offset_ns,
                            self.operation,
                        )
                    });
                match interval {
                    Some(interval) => DeviceSubmissionExecutionSpan::measured(
                        self.start_command_index,
                        self.end_command_index,
                        self.span_kind,
                        vec![interval],
                    ),
                    None => DeviceSubmissionExecutionSpan::unavailable(
                        self.start_command_index,
                        self.end_command_index,
                        self.span_kind,
                        DeviceTimingUnavailableReason::BackendMeasurementFailed,
                    ),
                }
            }
            CudaExecutionSpanEventMeasurement::Unavailable(reason) => {
                DeviceSubmissionExecutionSpan::unavailable(
                    self.start_command_index,
                    self.end_command_index,
                    self.span_kind,
                    *reason,
                )
            }
        }?;
        match &self.reusable_executable_fingerprint {
            Some(fingerprint) => {
                span.with_reusable_executable_fingerprint(fingerprint.as_ref().to_owned())
            }
            None => Some(span),
        }
    }
}

enum CudaFenceCommandTiming {
    NotRequested,
    Unavailable(DeviceTimingUnavailableReason),
    Spans {
        command_count: u32,
        spans: Vec<CudaExecutionSpanEventTiming>,
    },
}

impl CudaFenceCommandTiming {
    fn measurement(
        &self,
        origin: Option<&CudaEvent>,
    ) -> DeviceTimingMeasurement<DeviceSubmissionExecutionTiming> {
        match self {
            Self::NotRequested => DeviceTimingMeasurement::NotRequested,
            Self::Unavailable(reason) => DeviceTimingMeasurement::Unavailable(*reason),
            Self::Spans {
                command_count,
                spans,
            } => {
                let Some(origin) = origin else {
                    return DeviceTimingMeasurement::Unavailable(
                        DeviceTimingUnavailableReason::BackendMeasurementFailed,
                    );
                };
                let spans = spans
                    .iter()
                    .map(|span| span.resolve(origin))
                    .collect::<Option<Vec<_>>>()
                    .and_then(|spans| {
                        DeviceSubmissionExecutionTiming::from_spans(*command_count, spans)
                    });
                spans.map_or_else(
                    || {
                        DeviceTimingMeasurement::Unavailable(
                            DeviceTimingUnavailableReason::BackendMeasurementFailed,
                        )
                    },
                    DeviceTimingMeasurement::Measured,
                )
            }
        }
    }
}

impl fmt::Debug for CudaDeviceFence {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CudaDeviceFence")
            .field("stream_state", &self.stream_state.snapshot())
            .finish_non_exhaustive()
    }
}

impl CudaDeviceFence {
    fn numerical_terminal(&self) -> DeviceTerminal<CudaDeviceRuntimeError> {
        for check in self
            ._commands
            .iter()
            .flat_map(|command| &command.completion_checks)
        {
            match check.failed() {
                Ok(false) => {}
                Ok(true) => {
                    return DeviceTerminal::FailedButQuiescent(CudaDeviceRuntimeError::contract(
                        "CUDA INT8 KV write encountered non-finite values",
                    ))
                }
                Err(error) => return DeviceTerminal::FailedButQuiescent(error),
            }
        }
        DeviceTerminal::Succeeded
    }
    fn mark_terminal(&self) {
        if !self.terminal_accounted.swap(true, Ordering::AcqRel) {
            self.stream_state.finish_one();
        }
    }

    fn execution_timing(&self) -> DeviceTimingMeasurement<DeviceExecutionTiming> {
        let start = match &self.timing {
            CudaFenceTiming::Events { start } => start,
            _ => {
                return match &self.timing {
                    CudaFenceTiming::NotRequested => DeviceTimingMeasurement::NotRequested,
                    CudaFenceTiming::Unavailable => DeviceTimingMeasurement::Unavailable(
                        DeviceTimingUnavailableReason::BackendMeasurementFailed,
                    ),
                    CudaFenceTiming::Events { .. } => unreachable!(),
                };
            }
        };
        cuda_event_elapsed_ns(start, &self.event).map_or_else(
            || {
                DeviceTimingMeasurement::Unavailable(
                    DeviceTimingUnavailableReason::BackendMeasurementFailed,
                )
            },
            |elapsed_ns| {
                DeviceTimingMeasurement::Measured(DeviceExecutionTiming::device_event_elapsed(
                    elapsed_ns,
                ))
            },
        )
    }

    fn terminal_receipt<E>(&self, terminal: DeviceTerminal<E>) -> DeviceTerminalReceipt<E> {
        match &self.timing {
            CudaFenceTiming::NotRequested => DeviceTerminalReceipt::unprofiled(terminal),
            CudaFenceTiming::Events { .. } | CudaFenceTiming::Unavailable => {
                match &self.command_timing {
                    CudaFenceCommandTiming::NotRequested => {
                        DeviceTerminalReceipt::profiled(terminal, self.execution_timing())
                    }
                    CudaFenceCommandTiming::Unavailable(_)
                    | CudaFenceCommandTiming::Spans { .. } => {
                        DeviceTerminalReceipt::profiled_with_submission_timing(
                            terminal,
                            self.execution_timing(),
                            self.command_timing.measurement(self.timing.origin()),
                        )
                    }
                }
            }
        }
    }
}

fn cuda_event_elapsed_ns(start: &CudaEvent, end: &CudaEvent) -> Option<u64> {
    let elapsed_ms =
        unsafe { cudarc::driver::result::event::elapsed(start.cu_event(), end.cu_event()) }.ok()?;
    if !elapsed_ms.is_finite() || elapsed_ms < 0.0 {
        return None;
    }
    let elapsed_ns = f64::from(elapsed_ms) * 1_000_000.0;
    (elapsed_ns <= u64::MAX as f64).then(|| elapsed_ns.round() as u64)
}

struct QuarantinedSubmission {
    stream_id: u64,
    _stream: Arc<CudaStream>,
    _blas: Option<Arc<CudaBlasOwner>>,
    _commands: Vec<CudaDeviceCommand>,
}

#[cfg(feature = "vllm-marlin")]
const MXFP4_BLOCKS_TO_GPTQ_WORDS_FUNCTION: &str = "gpt_oss_mxfp4_blocks_to_gptq_words";
#[cfg(feature = "vllm-marlin")]
const MXFP4_SCALES_TO_MARLIN_FUNCTION: &str = "gpt_oss_mxfp4_scales_to_marlin";

#[cfg(feature = "vllm-marlin")]
#[derive(Clone)]
struct Mxfp4MarlinPrepareFunctions {
    blocks_to_gptq_words: CudaFunction,
    scales_to_marlin: CudaFunction,
}

#[cfg(feature = "vllm-marlin")]
impl Mxfp4MarlinPrepareFunctions {
    fn load(context: &Arc<CudaContext>) -> Result<Self, CudaDeviceRuntimeError> {
        let module = context
            .load_module(Ptx::from_src(crate::ptx::MXFP4_MARLIN_PREPARE.to_owned()))
            .map_err(|error| {
                CudaDeviceRuntimeError::driver("GPT-OSS MXFP4 prepare module load", error)
            })?;
        let blocks_to_gptq_words = module
            .load_function(MXFP4_BLOCKS_TO_GPTQ_WORDS_FUNCTION)
            .map_err(|error| {
                CudaDeviceRuntimeError::driver("GPT-OSS MXFP4 block transpose load", error)
            })?;
        let scales_to_marlin = module
            .load_function(MXFP4_SCALES_TO_MARLIN_FUNCTION)
            .map_err(|error| {
                CudaDeviceRuntimeError::driver("GPT-OSS MXFP4 scale prepare load", error)
            })?;
        Ok(Self {
            blocks_to_gptq_words,
            scales_to_marlin,
        })
    }
}

/// Concrete CUDA primitive runtime consumed by the shared vNext resource and
/// operation dispatch layers.
pub struct CudaDeviceRuntime {
    descriptor: DeviceDescriptor,
    attention_execution_policy: AttentionExecutionPolicy,
    program_binding_upload_strategy: ProgramBindingUploadStrategy,
    program_binding_upload_counters: Arc<ProgramBindingUploadCounters>,
    binding_scatter: Option<binding_scatter::BindingScatter>,
    input_upload_scatter: binding_scatter::BindingScatter,
    pinned_weight_upload: Option<(
        pinned_host::CudaPinnedHostRegistry,
        CudaPinnedWeightUploadConfig,
    )>,
    segment_binding_oracle: ferrum_runtime::SegmentBindingOracleMode,
    segment_binding_oracle_audited_nodes: AtomicU64,
    segment_binding_owner_view_mode: ferrum_runtime::SegmentBindingOwnerViewMode,
    segment_binding_indexed_encodes: AtomicU64,
    physical_segment_binding_encodes: AtomicU64,
    resident_decode_program_encodes: AtomicU64,
    resident_decode_program_refreshes: AtomicU64,
    sequence_physical_binding_tables_compiled: AtomicU64,
    packed_decode_prepare_gate: bool,
    causal_decode_attention_grouping: ferrum_types::CausalDecodeAttentionGrouping,
    execution_context_limit: Option<usize>,
    q4_mmvq_weight_decode: ferrum_types::Q4MmvqWeightDecode,
    q5_mmvq_weight_decode: ferrum_types::Q5MmvqWeightDecode,
    q8_projection_weight_preparation: ferrum_types::Q8ProjectionWeightPreparation,
    causal_decode_kv_reuse: ferrum_types::CausalDecodeKvReuse,
    q4_shared_weight_decode_encodes: Arc<AtomicU64>,
    q5_shared_weight_decode_encodes: Arc<AtomicU64>,
    runtime_instance: u64,
    context: Arc<CudaContext>,
    allocation_stream: Arc<CudaStream>,
    #[cfg(feature = "vllm-marlin")]
    mxfp4_marlin_prepare: Mxfp4MarlinPrepareFunctions,
    quarantined: Mutex<Vec<QuarantinedSubmission>>,
    idle_native_lanes: Option<Arc<idle_lanes::IdleNativeLanes>>,
    idle_native_allocations: Option<Arc<idle_allocations::IdleAllocations>>,
    tensor_eager: Option<Arc<tensor_eager::TensorEagerState>>,
}

impl Drop for CudaDeviceRuntime {
    fn drop(&mut self) {
        if self.tensor_eager.is_some() {
            // Failed synchronization never authorizes releasing a native
            // submission or returning its host/device capacity allowances.
            let pending = std::mem::take(
                self.quarantined
                    .get_mut()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
            );
            if !pending.is_empty() {
                std::mem::forget(pending);
            }
        }
    }
}

impl fmt::Debug for CudaDeviceRuntime {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CudaDeviceRuntime")
            .field("descriptor", &self.descriptor)
            .field("runtime_instance", &self.runtime_instance)
            .finish_non_exhaustive()
    }
}

impl CudaDeviceRuntime {
    /// Check native driver/context availability before selecting this backend.
    /// This does not load operators, allocate model resources or require the
    /// optional Candle compatibility backend.
    pub fn probe_device(ordinal: usize) -> Result<(), CudaDeviceRuntimeError> {
        CudaContext::new(ordinal)
            .map(|_| ())
            .map_err(|error| CudaDeviceRuntimeError::driver("context creation", error))
    }

    /// Host account padding must be charged before allocating registered slots.
    pub fn pinned_weight_upload_alignment() -> Result<usize, CudaDeviceRuntimeError> {
        pinned_host::CudaPinnedHostRegistry::required_alignment()
    }

    pub fn new(config: CudaDeviceRuntimeConfig) -> Result<Self, CudaDeviceRuntimeError> {
        Self::new_with_program_binding_upload_strategy(config, ProgramBindingUploadStrategy::Sparse)
    }

    pub fn new_with_program_binding_upload_strategy(
        config: CudaDeviceRuntimeConfig,
        strategy: ProgramBindingUploadStrategy,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::new_for_purpose(config, CudaRuntimePurpose::Execution, strategy)
    }

    /// Only the non-executing catalog exporter may use this constructor. Its
    /// result is consumed into source declarations, never returned as a runtime
    /// or used for family selection, admission, or kernel launches.
    pub(super) fn new_for_native_catalog(
        config: CudaDeviceRuntimeConfig,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::new_for_purpose(
            config,
            CudaRuntimePurpose::NativeCatalogDeclaration,
            ProgramBindingUploadStrategy::Sparse,
        )
    }

    fn new_for_purpose(
        mut config: CudaDeviceRuntimeConfig,
        purpose: CudaRuntimePurpose,
        program_binding_upload_strategy: ProgramBindingUploadStrategy,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        if !config.attention_execution_policy.is_resolved() {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA runtime requires a resolved attention execution policy",
            ));
        }
        let context = CudaContext::new(config.ordinal)
            .map_err(|error| CudaDeviceRuntimeError::driver("context creation", error))?;
        // Advertise the fragment op only when both the embedded module and
        // the actual device support its SM80 MMA instructions.
        let major = context.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .map_err(|error| CudaDeviceRuntimeError::driver("MMA compute capability", error))?;
        // The general runtime offers the BF16 decoder only on capable GPUs.
        // Explicit bounded BF16 configurations retain their original hard check.
        if major < 8 && super::vnext_ops::residual_stream_decoder::enabled(&config.capabilities) {
            config.capabilities.retain(|id| {
                !super::vnext_ops::residual_stream_decoder::capabilities()
                    .any(|name| name == id.as_str())
            });
        }
        crate::backend::cuda_tensor_causal_policy::validate_causal_compute_capability(
            &config.capabilities,
            major,
        )
        .map_err(CudaDeviceRuntimeError::contract)?;
        if major < 8 || !super::vnext_ops::rn_fragment_mma_compiled() {
            config.capabilities.retain(|capability| {
                capability.as_str()
                    != ferrum_runtime::DENSE_SWIGLU_GGUF_RN_F16_FRAGMENT_M1_TO8_CAPABILITY_ID
            });
        }
        let minor = context.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .map_err(|error| CudaDeviceRuntimeError::driver("DP4A compute capability", error))?;
        let q6_head_capability = ferrum_runtime::LAST_TOKEN_DENSE_LINEAR_Q6_MMQ_F32_CAPABILITY_ID;
        if major >= 8 && matches!(purpose, CudaRuntimePurpose::NativeCatalogDeclaration) {
            config.capabilities.insert(
                CapabilityId::new(q6_head_capability)
                    .map_err(|e| CudaDeviceRuntimeError::contract(e.to_string()))?,
            );
        } else if major < 8 || !super::vnext_ops::q6_mmq_f32_compiled() {
            config
                .capabilities
                .retain(|cap| cap.as_str() != q6_head_capability);
        }
        for profile in [
            ferrum_runtime::UpstreamMarkerV2Profile::SwiGlu,
            ferrum_runtime::UpstreamMarkerV2Profile::GatedDelta,
            ferrum_runtime::UpstreamMarkerV2Profile::Causal,
            ferrum_runtime::UpstreamMarkerV2Profile::SwiGluPrefill,
            ferrum_runtime::UpstreamMarkerV2Profile::SwiGluG32MmqPrefill,
            ferrum_runtime::UpstreamMarkerV2Profile::GatedDeltaPrefill,
            ferrum_runtime::UpstreamMarkerV2Profile::GatedDeltaG32MmqPrefill,
            ferrum_runtime::UpstreamMarkerV2Profile::CausalPrefill,
            ferrum_runtime::UpstreamMarkerV2Profile::CausalG32MmqPrefill,
            ferrum_runtime::UpstreamMarkerV2Profile::SwiGluExtraPrefill,
            ferrum_runtime::UpstreamMarkerV2Profile::GatedDeltaExtraPrefill,
            ferrum_runtime::UpstreamMarkerV2Profile::CausalExtraPrefill,
            ferrum_runtime::UpstreamMarkerV2Profile::SwiGluExtraLargePrefill,
            ferrum_runtime::UpstreamMarkerV2Profile::SwiGluExtraAllRows,
            ferrum_runtime::UpstreamMarkerV2Profile::GatedDeltaExtraLargePrefill,
            ferrum_runtime::UpstreamMarkerV2Profile::GatedDeltaExtraAllRows,
            ferrum_runtime::UpstreamMarkerV2Profile::CausalExtraLargePrefill,
            ferrum_runtime::UpstreamMarkerV2Profile::CausalExtraAllRows,
        ] {
            if major >= 8 && matches!(purpose, CudaRuntimePurpose::NativeCatalogDeclaration) {
                config.capabilities.insert(
                    CapabilityId::new(profile.capability_id())
                        .map_err(|error| CudaDeviceRuntimeError::contract(error.to_string()))?,
                );
            } else if major < 8
                || !super::vnext_ops::upstream_profile_compiled(
                    profile.prefill() || profile.hybrid(),
                )
                || (profile.extra()
                    && !super::vnext_ops::upstream_extra_profile_compiled(profile.extra_prefill()))
                || (profile.hybrid()
                    && !super::vnext_ops::q8act_g32_profile_compiled(
                        ferrum_runtime::Q8ActSwiGluProfile::Q4KQ5KIq4Xs,
                    ))
            {
                config
                    .capabilities
                    .retain(|capability| capability.as_str() != profile.capability_id());
            }
        }
        for profile in [
            ferrum_runtime::Q8ActSwiGluProfile::Iq4Xs,
            ferrum_runtime::Q8ActSwiGluProfile::Q4KQ5KIq4Xs,
        ] {
            if major * 10 + minor < 61 || !super::vnext_ops::q8act_g32_profile_compiled(profile) {
                config
                    .capabilities
                    .retain(|capability| capability.as_str() != profile.capability_id());
            }
        }
        // vNext owns all cross-stream ordering through explicit commands and
        // fences. Per-slice implicit events would create a second authority.
        if major * 10 + minor < 61
            || !super::vnext_ops::q8act_g32_profile_compiled(
                ferrum_runtime::Q8ActSwiGluProfile::Q4KQ5KIq4Xs,
            )
        {
            for profile in [
                ferrum_runtime::Q8ActAttentionProfile::GatedDelta,
                ferrum_runtime::Q8ActAttentionProfile::Causal,
            ] {
                config
                    .capabilities
                    .retain(|capability| capability.as_str() != profile.capability_id());
            }
        }
        unsafe {
            context.disable_event_tracking();
        }
        let allocation_stream = context
            .new_stream()
            .map_err(|error| CudaDeviceRuntimeError::driver("allocation stream creation", error))?;
        let input_upload_scatter = binding_scatter::BindingScatter::load(&context)?;
        let binding_scatter =
            if program_binding_upload_strategy == ProgramBindingUploadStrategy::CompactScatter {
                Some(input_upload_scatter.clone())
            } else {
                None
            };
        #[cfg(feature = "vllm-marlin")]
        let mxfp4_marlin_prepare = Mxfp4MarlinPrepareFunctions::load(&context)?;
        let total_memory_bytes = u64::try_from(
            context
                .total_mem()
                .map_err(|error| CudaDeviceRuntimeError::driver("memory query", error))?,
        )
        .map_err(|_| CudaDeviceRuntimeError::contract("CUDA memory size exceeds u64"))?;
        let ordinal = u32::try_from(config.ordinal)
            .map_err(|_| CudaDeviceRuntimeError::contract("CUDA ordinal exceeds u32"))?;
        let descriptor = DeviceDescriptor {
            id: config.device_id,
            class: DeviceClass::Accelerator,
            ordinal,
            total_memory_bytes,
            runtime_implementation_fingerprint: config.runtime_implementation_fingerprint,
            capabilities: config.capabilities,
            dynamic_storage_profiles: config.dynamic_storage_profiles,
        };
        descriptor
            .validate()
            .map_err(|error| CudaDeviceRuntimeError::contract(error.to_string()))?;
        let runtime_instance = NEXT_RUNTIME_INSTANCE
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
                current.checked_add(1)
            })
            .map_err(|_| CudaDeviceRuntimeError::contract("CUDA runtime identity exhausted"))?;
        Ok(Self {
            descriptor,
            attention_execution_policy: config.attention_execution_policy,
            program_binding_upload_strategy,
            program_binding_upload_counters: Arc::new(ProgramBindingUploadCounters::default()),
            binding_scatter,
            input_upload_scatter,
            pinned_weight_upload: None,
            segment_binding_oracle: ferrum_runtime::SegmentBindingOracleMode::Disabled,
            segment_binding_oracle_audited_nodes: AtomicU64::new(0),
            segment_binding_owner_view_mode: ferrum_runtime::SegmentBindingOwnerViewMode::Legacy,
            segment_binding_indexed_encodes: AtomicU64::new(0),
            physical_segment_binding_encodes: AtomicU64::new(0),
            resident_decode_program_encodes: AtomicU64::new(0),
            resident_decode_program_refreshes: AtomicU64::new(0),
            sequence_physical_binding_tables_compiled: AtomicU64::new(0),
            packed_decode_prepare_gate: false,
            causal_decode_attention_grouping:
                ferrum_types::CausalDecodeAttentionGrouping::Contiguous,
            execution_context_limit: None,
            q4_mmvq_weight_decode: ferrum_types::Q4MmvqWeightDecode::Baseline,
            q5_mmvq_weight_decode: ferrum_types::Q5MmvqWeightDecode::Baseline,
            q8_projection_weight_preparation:
                ferrum_types::Q8ProjectionWeightPreparation::Compressed,
            causal_decode_kv_reuse: ferrum_types::CausalDecodeKvReuse::None,
            q4_shared_weight_decode_encodes: Arc::new(AtomicU64::new(0)),
            q5_shared_weight_decode_encodes: Arc::new(AtomicU64::new(0)),
            runtime_instance,
            context,
            allocation_stream,
            #[cfg(feature = "vllm-marlin")]
            mxfp4_marlin_prepare,
            quarantined: Mutex::new(Vec::new()),
            idle_native_lanes: None,
            idle_native_allocations: None,
            tensor_eager: None,
        })
    }

    /// Constructor-only diagnostic selection, before any runtime owner is shared.
    pub fn with_segment_binding_oracle(
        mut self,
        mode: ferrum_runtime::SegmentBindingOracleMode,
    ) -> Self {
        self.segment_binding_oracle = mode;
        self
    }

    /// Successfully compared node encodings, not submissions or GPU completions.
    pub fn segment_binding_oracle_audited_nodes(&self) -> u64 {
        self.segment_binding_oracle_audited_nodes
            .load(Ordering::Relaxed)
    }

    /// Explicit diagnostic selection; ordinary construction remains Legacy.
    pub fn with_segment_binding_owner_view_mode(
        mut self,
        mode: ferrum_runtime::SegmentBindingOwnerViewMode,
    ) -> Self {
        self.segment_binding_owner_view_mode = mode;
        self
    }

    /// Successful indexed host encodes, not submissions or GPU completions.
    pub fn segment_binding_indexed_encodes(&self) -> u64 {
        self.segment_binding_indexed_encodes.load(Ordering::Relaxed)
    }

    /// Successful physical-table host encodes, not submissions or GPU completions.
    pub fn physical_segment_binding_encodes(&self) -> u64 {
        self.physical_segment_binding_encodes
            .load(Ordering::Relaxed)
    }

    pub fn resident_decode_program_encodes(&self) -> u64 {
        self.resident_decode_program_encodes.load(Ordering::Relaxed)
    }

    /// Successful host append refreshes, not submissions or GPU completions.
    pub fn resident_decode_program_refreshes(&self) -> u64 {
        self.resident_decode_program_refreshes
            .load(Ordering::Relaxed)
    }

    pub fn sequence_physical_binding_tables_compiled(&self) -> u64 {
        self.sequence_physical_binding_tables_compiled
            .load(Ordering::Relaxed)
    }

    /// Constructor-only selection for canonical packed decode preparation.
    pub fn with_packed_decode_prepare_gate(mut self, enabled: bool) -> Self {
        self.packed_decode_prepare_gate = enabled;
        self
    }

    pub(super) fn packed_decode_prepare_gate_enabled(&self) -> bool {
        self.packed_decode_prepare_gate
    }

    /// Constructor-only selection, before providers and replay identities are built.
    pub fn with_causal_decode_attention_grouping(
        mut self,
        grouping: ferrum_types::CausalDecodeAttentionGrouping,
    ) -> Self {
        self.causal_decode_attention_grouping = grouping;
        self
    }

    pub(super) fn causal_decode_attention_grouping(
        &self,
    ) -> ferrum_types::CausalDecodeAttentionGrouping {
        self.causal_decode_attention_grouping
    }

    /// Stable execution ceiling selected before providers and replay identities are built.
    pub fn with_execution_context_limit(mut self, limit: Option<usize>) -> Self {
        self.execution_context_limit = limit;
        self
    }

    pub fn execution_context_limit(&self) -> Option<usize> {
        self.execution_context_limit
    }

    pub fn with_q4_mmvq_weight_decode(mut self, mode: ferrum_types::Q4MmvqWeightDecode) -> Self {
        self.q4_mmvq_weight_decode = mode;
        self
    }

    /// Requested weight-decode policy; Auto is resolved by each prepared plan.
    pub fn q4_mmvq_weight_decode(&self) -> ferrum_types::Q4MmvqWeightDecode {
        self.q4_mmvq_weight_decode
    }

    /// Successful host enqueues under the explicit CompareReference diagnostic,
    /// including capture. Disabled product execution does not update this counter.
    /// Hot graph replay does not call the adapter and does not advance this
    /// diagnostic counter; this is not a count of hardware kernel executions.
    pub fn q4_shared_weight_decode_encodes(&self) -> u64 {
        self.q4_shared_weight_decode_encodes.load(Ordering::Relaxed)
    }

    pub(super) fn q4_shared_weight_decode_counter(&self) -> Option<Arc<AtomicU64>> {
        (self.segment_binding_oracle == ferrum_runtime::SegmentBindingOracleMode::CompareReference)
            .then(|| self.q4_shared_weight_decode_encodes.clone())
    }

    pub fn with_q5_mmvq_weight_decode(mut self, mode: ferrum_types::Q5MmvqWeightDecode) -> Self {
        self.q5_mmvq_weight_decode = mode;
        self
    }

    pub fn with_q8_projection_weight_preparation(
        mut self,
        mode: ferrum_types::Q8ProjectionWeightPreparation,
    ) -> Self {
        // Auto needs whole-plan capacity selection, which belongs to product
        // startup. A standalone runtime has only the conservative layout.
        self.q8_projection_weight_preparation = match mode {
            ferrum_types::Q8ProjectionWeightPreparation::Auto => {
                ferrum_types::Q8ProjectionWeightPreparation::Compressed
            }
            explicit => explicit,
        };
        self
    }

    /// Concrete immutable storage mode used by provider layout/fingerprints.
    pub fn q8_projection_weight_preparation(&self) -> ferrum_types::Q8ProjectionWeightPreparation {
        self.q8_projection_weight_preparation
    }

    pub fn with_causal_decode_kv_reuse(mut self, mode: ferrum_types::CausalDecodeKvReuse) -> Self {
        self.causal_decode_kv_reuse = mode;
        self
    }

    pub fn causal_decode_kv_reuse(&self) -> ferrum_types::CausalDecodeKvReuse {
        self.causal_decode_kv_reuse
    }

    /// Requested weight-decode policy; Auto is resolved by each prepared plan.
    pub fn q5_mmvq_weight_decode(&self) -> ferrum_types::Q5MmvqWeightDecode {
        self.q5_mmvq_weight_decode
    }

    /// Successful host enqueues under the explicit CompareReference diagnostic,
    /// including capture. Disabled product execution does not update this counter.
    /// Hot graph replay does not call the adapter and does not advance this
    /// diagnostic counter; this is not a count of hardware kernel executions.
    pub fn q5_shared_weight_decode_encodes(&self) -> u64 {
        self.q5_shared_weight_decode_encodes.load(Ordering::Relaxed)
    }

    pub(super) fn q5_shared_weight_decode_counter(&self) -> Option<Arc<AtomicU64>> {
        (self.segment_binding_oracle == ferrum_runtime::SegmentBindingOracleMode::CompareReference)
            .then(|| self.q5_shared_weight_decode_encodes.clone())
    }

    pub(super) fn program_binding_upload_strategy(&self) -> ProgramBindingUploadStrategy {
        self.program_binding_upload_strategy
    }

    pub(super) fn context(&self) -> &Arc<CudaContext> {
        &self.context
    }

    /// Distinguishes independently admitted runtimes even on the same GPU.
    pub(super) const fn instance_identity(&self) -> u64 {
        self.runtime_instance
    }

    fn validate_buffer(&self, buffer: &CudaDeviceBuffer) -> Result<(), CudaDeviceRuntimeError> {
        if buffer.runtime_instance != self.runtime_instance {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA buffer belongs to another runtime instance",
            ));
        }
        Ok(())
    }

    fn validate_stream(&self, stream: &CudaDeviceStream) -> Result<(), CudaDeviceRuntimeError> {
        if stream.runtime_instance != self.runtime_instance {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA stream belongs to another runtime instance",
            ));
        }
        Ok(())
    }

    fn quarantined(&self) -> MutexGuard<'_, Vec<QuarantinedSubmission>> {
        self.quarantined
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn quarantine(&self, stream: &CudaDeviceStream, commands: Vec<CudaDeviceCommand>) {
        self.quarantined().push(QuarantinedSubmission {
            stream_id: stream.id,
            _stream: Arc::clone(&stream.stream),
            _blas: stream.blas.clone(),
            _commands: commands,
        });
    }

    fn release_quarantine(&self, stream_id: u64) {
        self.quarantined()
            .retain(|submission| submission.stream_id != stream_id);
    }
}

#[cfg(feature = "vllm-marlin")]
const BLOCK_FP8_GROUP128_STATIC_TRANSFORM_OPERATION: &str =
    "static_weight.block_fp8_to_marlin_fp8_group128";
#[cfg(feature = "vllm-marlin")]
const GPT_OSS_MXFP4_STATIC_TRANSFORM_OPERATION: &str = "static_weight.gpt_oss_mxfp4_to_marlin";

#[cfg(feature = "vllm-marlin")]
#[derive(Clone, Copy)]
struct BlockFp8Group128CudaTransform {
    size_n: u64,
    size_k: u64,
    matrices_per_output: usize,
    source_matrix_count: usize,
    output_matrix_count: usize,
    value_matrix_bytes: u64,
    source_scale_matrix_bytes: u64,
    packed_matrix_bytes: u64,
    scale_matrix_bytes: u64,
}

#[cfg(feature = "vllm-marlin")]
#[derive(Clone, Copy)]
struct GptOssMxfp4CudaTransform {
    expert_count: u64,
    size_n: i32,
    logical_size_k: i32,
    execution_size_k: i32,
    execution_expert_packed_bytes: u64,
    execution_expert_scale_bytes: u64,
    source_expert_packed_host_bytes: usize,
    source_expert_scale_host_bytes: usize,
    packed_grid: u32,
    scale_grid: u32,
}

#[cfg(feature = "vllm-marlin")]
fn checked_product(
    values: impl IntoIterator<Item = u64>,
    context: &'static str,
) -> Result<u64, CudaDeviceRuntimeError> {
    values.into_iter().try_fold(1_u64, |product, value| {
        product
            .checked_mul(value)
            .ok_or_else(|| CudaDeviceRuntimeError::contract(format!("{context} overflows u64")))
    })
}

#[cfg(feature = "vllm-marlin")]
fn validate_static_transform_regions(
    packed: &CudaBufferRegion,
    scales: &CudaBufferRegion,
    scratch: &CudaBufferRegion,
) -> Result<(), CudaDeviceRuntimeError> {
    if packed.device_ptr() % 4 != 0 || scales.device_ptr() % 2 != 0 || scratch.device_ptr() % 4 != 0
    {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA static weight transform has a misaligned packed, scale, or scratch address",
        ));
    }
    let regions = [packed, scales, scratch];
    for left in 0..regions.len() {
        let left_end = regions[left]
            .device_ptr()
            .checked_add(regions[left].length_bytes())
            .ok_or_else(|| {
                CudaDeviceRuntimeError::contract(
                    "CUDA static weight transform region address overflows",
                )
            })?;
        for right in left + 1..regions.len() {
            let right_end = regions[right]
                .device_ptr()
                .checked_add(regions[right].length_bytes())
                .ok_or_else(|| {
                    CudaDeviceRuntimeError::contract(
                        "CUDA static weight transform region address overflows",
                    )
                })?;
            if regions[left].device_ptr() < right_end && regions[right].device_ptr() < left_end {
                return Err(CudaDeviceRuntimeError::contract(
                    "CUDA static weight transform packed, scale, and scratch regions must not overlap",
                ));
            }
        }
    }
    Ok(())
}

#[cfg(feature = "vllm-marlin")]
fn encode_block_fp8_group128_static_transform(
    runtime: &CudaDeviceRuntime,
    request: StaticWeightTransformRequest<'_, '_, CudaDeviceBuffer>,
) -> Result<CudaDeviceCommand, CudaDeviceRuntimeError> {
    let (
        source_values_id,
        source_scales_id,
        packed_values_id,
        scales_id,
        logical_dimensions,
        matrices_per_output,
    ) = match request.plan() {
        StaticWeightTransformPlan::BlockFp8ToMarlinFp8Group128 {
            source_values_id,
            source_scales_id,
            packed_values_id,
            scales_id,
            logical_dimensions,
            matrices_per_output,
        } => (
            source_values_id,
            source_scales_id,
            packed_values_id,
            scales_id,
            logical_dimensions,
            *matrices_per_output,
        ),
        StaticWeightTransformPlan::GptOssMxfp4ToMarlin { .. } => {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA block-FP8 encoder received a GPT-OSS MXFP4 transform plan",
            ));
        }
    };

    if logical_dimensions.len() < 2 || !matches!(matrices_per_output, 1 | 2) {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA block-FP8 static transform has an unsupported rank or fusion count",
        ));
    }
    let rank = logical_dimensions.len();
    let size_n = logical_dimensions[rank - 2];
    let size_k = logical_dimensions[rank - 1];
    if size_n == 0
        || size_k == 0
        || !size_n.is_multiple_of(128)
        || !size_k.is_multiple_of(128)
        || (matrices_per_output == 2 && (rank < 4 || logical_dimensions[rank - 3] != 2))
    {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA block-FP8 static transform requires positive 128-aligned matrices and typed gate/up fusion",
        ));
    }

    let source_matrix_count_u64 = checked_product(
        logical_dimensions[..rank - 2].iter().copied(),
        "CUDA block-FP8 source matrix count",
    )?;
    if !source_matrix_count_u64.is_multiple_of(u64::from(matrices_per_output)) {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA block-FP8 source matrix count is not divisible by its fusion count",
        ));
    }
    let source_matrix_count = checked_usize(
        source_matrix_count_u64,
        "CUDA block-FP8 source matrix count",
    )?;
    let matrices_per_output = usize::try_from(matrices_per_output).expect("1 or 2 fits usize");
    let output_matrix_count = source_matrix_count / matrices_per_output;
    if output_matrix_count == 0 {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA block-FP8 static transform has no output matrix",
        ));
    }

    let value_matrix_bytes = size_n.checked_mul(size_k).ok_or_else(|| {
        CudaDeviceRuntimeError::contract("CUDA block-FP8 matrix byte size overflows u64")
    })?;
    let source_scale_matrix_bytes = (size_n / 128)
        .checked_mul(size_k / 128)
        .and_then(|elements| elements.checked_mul(ElementType::Bf16.size_bytes()))
        .ok_or_else(|| {
            CudaDeviceRuntimeError::contract(
                "CUDA block-FP8 source scale matrix byte size overflows u64",
            )
        })?;
    let fused_n = size_n
        .checked_mul(matrices_per_output as u64)
        .ok_or_else(|| CudaDeviceRuntimeError::contract("CUDA block-FP8 fused N overflows u64"))?;
    let packed_matrix_bytes = fused_n.checked_mul(size_k).ok_or_else(|| {
        CudaDeviceRuntimeError::contract("CUDA block-FP8 packed matrix byte size overflows u64")
    })?;
    let scale_matrix_bytes = fused_n
        .checked_mul(size_k / 128)
        .and_then(|elements| elements.checked_mul(ElementType::F16.size_bytes()))
        .ok_or_else(|| {
            CudaDeviceRuntimeError::contract(
                "CUDA block-FP8 destination scale matrix byte size overflows u64",
            )
        })?;
    let packed_total_bytes = packed_matrix_bytes
        .checked_mul(output_matrix_count as u64)
        .ok_or_else(|| {
            CudaDeviceRuntimeError::contract("CUDA block-FP8 packed stack size overflows u64")
        })?;
    let scales_total_bytes = scale_matrix_bytes
        .checked_mul(output_matrix_count as u64)
        .ok_or_else(|| {
            CudaDeviceRuntimeError::contract("CUDA block-FP8 scale stack size overflows u64")
        })?;

    let sources = request.sources();
    let destinations = request.destinations();
    if sources.len() != 2
        || destinations.len() != 2
        || sources[0].component_id() != source_values_id
        || sources[1].component_id() != source_scales_id
        || destinations[0].component().id != *packed_values_id
        || destinations[1].component().id != *scales_id
    {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA block-FP8 static transform source or destination identity/order differs from its plan",
        ));
    }

    let mut expected_source_scale_dimensions = logical_dimensions.clone();
    expected_source_scale_dimensions[rank - 2] /= 128;
    expected_source_scale_dimensions[rank - 1] /= 128;
    let mut expected_destination_scale_dimensions = logical_dimensions.clone();
    expected_destination_scale_dimensions[rank - 1] /= 128;
    if sources[0].dimensions() != logical_dimensions.as_slice()
        || sources[1].dimensions() != expected_source_scale_dimensions.as_slice()
        || destinations[0].component().dimensions != *logical_dimensions
        || destinations[1].component().dimensions != expected_destination_scale_dimensions
        || sources[0].element_type() != ElementType::U8
        || sources[1].element_type() != ElementType::Bf16
        || destinations[0].component().physical_element_type() != ElementType::U8
        || destinations[1].component().physical_element_type() != ElementType::F16
    {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA block-FP8 static transform source/destination shape or element type differs from the group-128 ABI",
        ));
    }
    let source_values_total_bytes = value_matrix_bytes
        .checked_mul(source_matrix_count_u64)
        .ok_or_else(|| {
            CudaDeviceRuntimeError::contract("CUDA block-FP8 source stack size overflows u64")
        })?;
    let source_scales_total_bytes = source_scale_matrix_bytes
        .checked_mul(source_matrix_count_u64)
        .ok_or_else(|| {
            CudaDeviceRuntimeError::contract("CUDA block-FP8 source scale stack size overflows u64")
        })?;
    if sources[0].total_bytes() != source_values_total_bytes
        || sources[1].total_bytes() != source_scales_total_bytes
        || destinations[0]
            .component()
            .physical_bytes()
            .map_err(|error| CudaDeviceRuntimeError::contract(error.to_string()))?
            != packed_total_bytes
        || destinations[1]
            .component()
            .physical_bytes()
            .map_err(|error| CudaDeviceRuntimeError::contract(error.to_string()))?
            != scales_total_bytes
    {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA block-FP8 static transform component byte extents differ from the exact product ABI",
        ));
    }

    let value_segment_bytes =
        checked_usize(value_matrix_bytes, "CUDA block-FP8 value segment byte size")?;
    let scale_segment_bytes = checked_usize(
        source_scale_matrix_bytes,
        "CUDA block-FP8 scale segment byte size",
    )?;
    if sources[0].segments().len() != source_matrix_count
        || sources[1].segments().len() != source_matrix_count
    {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA block-FP8 static transform requires one ordered retained source segment per matrix",
        ));
    }
    let mut retained_sources = Vec::with_capacity(source_matrix_count.saturating_mul(2));
    for (matrix, segment) in sources[0].segments().iter().enumerate() {
        let retained = segment.retained_host_memory().ok_or_else(|| {
            CudaDeviceRuntimeError::contract(format!(
                "CUDA block-FP8 value matrix {matrix} lacks retained stable host memory"
            ))
        })?;
        if segment.bytes().len() != value_segment_bytes
            || retained.length_bytes() != value_segment_bytes
            || !std::ptr::eq(segment.bytes().as_ptr(), retained.bytes().as_ptr())
        {
            return Err(CudaDeviceRuntimeError::contract(format!(
                "CUDA block-FP8 value matrix {matrix} segment differs from its exact retained range"
            )));
        }
        retained_sources.push(retained.clone());
    }
    for (matrix, segment) in sources[1].segments().iter().enumerate() {
        let retained = segment.retained_host_memory().ok_or_else(|| {
            CudaDeviceRuntimeError::contract(format!(
                "CUDA block-FP8 scale matrix {matrix} lacks retained stable host memory"
            ))
        })?;
        if segment.bytes().len() != scale_segment_bytes
            || retained.length_bytes() != scale_segment_bytes
            || !std::ptr::eq(segment.bytes().as_ptr(), retained.bytes().as_ptr())
        {
            return Err(CudaDeviceRuntimeError::contract(format!(
                "CUDA block-FP8 scale matrix {matrix} segment differs from its exact retained range"
            )));
        }
        for (block, bytes) in segment.bytes().chunks_exact(2).enumerate() {
            let inverse_scale = half::bf16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
            let marlin_scale = half::f16::from_f32(inverse_scale * 256.0);
            if !inverse_scale.is_finite()
                || inverse_scale <= 0.0
                || !marlin_scale.is_finite()
                || marlin_scale == half::f16::ZERO
            {
                return Err(CudaDeviceRuntimeError::contract(format!(
                    "CUDA block-FP8 scale matrix {matrix} block {block} cannot be represented by the group-128 Marlin F16 ABI"
                )));
            }
        }
        retained_sources.push(retained.clone());
    }

    let packed_destination = &destinations[0];
    let scales_destination = &destinations[1];
    let scratch = request.scratch();
    runtime.validate_buffer(packed_destination.buffer())?;
    runtime.validate_buffer(scales_destination.buffer())?;
    runtime.validate_buffer(scratch)?;
    if packed_destination.buffer().descriptor.element_type != ElementType::U8
        || scales_destination.buffer().descriptor.element_type != ElementType::F16
        || scratch.descriptor.element_type != ElementType::U8
    {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA block-FP8 static transform buffer element types differ from U8/F16/U8",
        ));
    }
    let admitted_scratch_bytes = request
        .plan()
        .scratch_bytes()
        .map_err(|error| CudaDeviceRuntimeError::contract(error.to_string()))?;
    if admitted_scratch_bytes != packed_matrix_bytes
        || scratch.descriptor.size_bytes < admitted_scratch_bytes
    {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA block-FP8 static transform scratch differs from its single fused-matrix plan",
        ));
    }
    let packed_end = checked_end(
        packed_destination.destination_offset_bytes(),
        packed_total_bytes,
        packed_destination.buffer().descriptor.size_bytes,
        "CUDA block-FP8 packed destination",
    )?;
    let scales_end = checked_end(
        scales_destination.destination_offset_bytes(),
        scales_total_bytes,
        scales_destination.buffer().descriptor.size_bytes,
        "CUDA block-FP8 scales destination",
    )?;
    let packed_region = packed_destination
        .buffer()
        .region(packed_destination.destination_offset_bytes()..packed_end)?;
    let scales_region = scales_destination
        .buffer()
        .region(scales_destination.destination_offset_bytes()..scales_end)?;
    let scratch_region = scratch.region(0..admitted_scratch_bytes)?;
    validate_static_transform_regions(&packed_region, &scales_region, &scratch_region)?;

    let transform = BlockFp8Group128CudaTransform {
        size_n,
        size_k,
        matrices_per_output,
        source_matrix_count,
        output_matrix_count,
        value_matrix_bytes,
        source_scale_matrix_bytes,
        packed_matrix_bytes,
        scale_matrix_bytes,
    };
    let compute_dispatch_count = (output_matrix_count as u64).checked_mul(2).ok_or_else(|| {
        CudaDeviceRuntimeError::contract(
            "CUDA block-FP8 static transform dispatch count overflows u64",
        )
    })?;
    let transfer_command_count = source_matrix_count_u64.checked_mul(2).ok_or_else(|| {
        CudaDeviceRuntimeError::contract(
            "CUDA block-FP8 static transform transfer count overflows u64",
        )
    })?;
    let command = CudaDeviceCommand::operation(
        BLOCK_FP8_GROUP128_STATIC_TRANSFORM_OPERATION,
        vec![packed_region, scales_region, scratch_region],
        move |stream, regions| {
            debug_assert_eq!(regions.len(), 3);
            for output_matrix in 0..transform.output_matrix_count {
                for matrix_lane in 0..transform.matrices_per_output {
                    let source_matrix = output_matrix * transform.matrices_per_output + matrix_lane;
                    let scratch_offset = (matrix_lane as u64)
                        .checked_mul(transform.value_matrix_bytes)
                        .ok_or_else(|| {
                            CudaDeviceRuntimeError::contract(
                                "CUDA block-FP8 scratch value offset overflows",
                            )
                        })?;
                    let scratch_pointer = regions[2]
                        .device_ptr()
                        .checked_add(scratch_offset)
                        .ok_or_else(|| {
                            CudaDeviceRuntimeError::contract(
                                "CUDA block-FP8 scratch value pointer overflows",
                            )
                        })?;
                    unsafe {
                        cudarc::driver::result::memcpy_htod_async(
                            scratch_pointer,
                            retained_sources[source_matrix].bytes(),
                            stream.cu_stream(),
                        )
                    }
                    .map_err(|error| {
                        CudaDeviceRuntimeError::driver("block-FP8 value upload", error)
                    })?;
                }
                let packed_offset = (output_matrix as u64)
                    .checked_mul(transform.packed_matrix_bytes)
                    .ok_or_else(|| {
                        CudaDeviceRuntimeError::contract(
                            "CUDA block-FP8 packed destination offset overflows",
                        )
                    })?;
                let packed_pointer = regions[0]
                    .device_ptr()
                    .checked_add(packed_offset)
                    .ok_or_else(|| {
                        CudaDeviceRuntimeError::contract(
                            "CUDA block-FP8 packed destination pointer overflows",
                        )
                    })?;
                unsafe {
                    super::vllm_marlin::launch_block_fp8_group128_repack(
                        stream,
                        regions[2].device_ptr(),
                        packed_pointer,
                        transform.size_k,
                        transform.size_n * transform.matrices_per_output as u64,
                    )
                }
                .map_err(|error| CudaDeviceRuntimeError::contract(error.to_string()))?;

                for matrix_lane in 0..transform.matrices_per_output {
                    let source_matrix = output_matrix * transform.matrices_per_output + matrix_lane;
                    let scratch_offset = (matrix_lane as u64)
                        .checked_mul(transform.source_scale_matrix_bytes)
                        .ok_or_else(|| {
                            CudaDeviceRuntimeError::contract(
                                "CUDA block-FP8 scratch scale offset overflows",
                            )
                        })?;
                    let scratch_pointer = regions[2]
                        .device_ptr()
                        .checked_add(scratch_offset)
                        .ok_or_else(|| {
                            CudaDeviceRuntimeError::contract(
                                "CUDA block-FP8 scratch scale pointer overflows",
                            )
                        })?;
                    unsafe {
                        cudarc::driver::result::memcpy_htod_async(
                            scratch_pointer,
                            retained_sources[transform.source_matrix_count + source_matrix].bytes(),
                            stream.cu_stream(),
                        )
                    }
                    .map_err(|error| {
                        CudaDeviceRuntimeError::driver("block-FP8 scale upload", error)
                    })?;
                }
                let scales_offset = (output_matrix as u64)
                    .checked_mul(transform.scale_matrix_bytes)
                    .ok_or_else(|| {
                        CudaDeviceRuntimeError::contract(
                            "CUDA block-FP8 scale destination offset overflows",
                        )
                    })?;
                let scales_pointer = regions[1]
                    .device_ptr()
                    .checked_add(scales_offset)
                    .ok_or_else(|| {
                        CudaDeviceRuntimeError::contract(
                            "CUDA block-FP8 scale destination pointer overflows",
                        )
                    })?;
                unsafe {
                    super::vllm_marlin::launch_block_fp8_group128_scales(
                        stream,
                        regions[2].device_ptr(),
                        scales_pointer,
                        transform.size_k,
                        transform.size_n * transform.matrices_per_output as u64,
                    )
                }
                .map_err(|error| CudaDeviceRuntimeError::contract(error.to_string()))?;
            }
            Ok(())
        },
    )?;
    command.with_initialization_native_work(compute_dispatch_count, transfer_command_count)
}

#[cfg(feature = "vllm-marlin")]
fn encode_gpt_oss_mxfp4_static_transform(
    runtime: &CudaDeviceRuntime,
    request: StaticWeightTransformRequest<'_, '_, CudaDeviceBuffer>,
) -> Result<CudaDeviceCommand, CudaDeviceRuntimeError> {
    let (
        source_blocks_id,
        source_scales_id,
        packed_values_id,
        scales_id,
        logical_dimensions,
        execution_dimensions,
    ) = match request.plan() {
        StaticWeightTransformPlan::GptOssMxfp4ToMarlin {
            source_blocks_id,
            source_scales_id,
            packed_values_id,
            scales_id,
            logical_dimensions,
            execution_dimensions,
        } => (
            source_blocks_id,
            source_scales_id,
            packed_values_id,
            scales_id,
            logical_dimensions,
            execution_dimensions,
        ),
        StaticWeightTransformPlan::BlockFp8ToMarlinFp8Group128 { .. } => {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA GPT-OSS MXFP4 encoder received a block-FP8 transform plan",
            ));
        }
    };
    let [expert_count, size_n_u64, logical_size_k_u64] = logical_dimensions.as_slice() else {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA GPT-OSS MXFP4 transform requires exact [E,N,K] dimensions",
        ));
    };
    let [execution_expert_count, execution_size_n_u64, execution_size_k_u64] =
        execution_dimensions.as_slice()
    else {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA GPT-OSS MXFP4 transform requires exact [E,N,K] execution dimensions",
        ));
    };
    let expert_count = *expert_count;
    let size_n_u64 = *size_n_u64;
    let logical_size_k_u64 = *logical_size_k_u64;
    let execution_size_k_u64 = *execution_size_k_u64;
    if expert_count == 0
        || size_n_u64 == 0
        || logical_size_k_u64 == 0
        || !size_n_u64.is_multiple_of(64)
        || !logical_size_k_u64.is_multiple_of(64)
        || execution_expert_count != &expert_count
        || execution_size_n_u64 != &size_n_u64
        || execution_size_k_u64 < logical_size_k_u64
        || !execution_size_k_u64.is_multiple_of(64)
    {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA GPT-OSS MXFP4 transform requires matching logical/execution E,N and non-shrinking 64-aligned K",
        ));
    }
    let size_n = i32::try_from(size_n_u64)
        .map_err(|_| CudaDeviceRuntimeError::contract("CUDA GPT-OSS MXFP4 N exceeds native i32"))?;
    let logical_size_k = i32::try_from(logical_size_k_u64).map_err(|_| {
        CudaDeviceRuntimeError::contract("CUDA GPT-OSS MXFP4 logical K exceeds native i32")
    })?;
    let execution_size_k = i32::try_from(execution_size_k_u64).map_err(|_| {
        CudaDeviceRuntimeError::contract("CUDA GPT-OSS MXFP4 execution K exceeds native i32")
    })?;
    let source_expert_packed_bytes = size_n_u64
        .checked_mul(logical_size_k_u64)
        .and_then(|elements| elements.checked_div(2))
        .ok_or_else(|| {
            CudaDeviceRuntimeError::contract(
                "CUDA GPT-OSS MXFP4 source expert packed byte size overflows u64",
            )
        })?;
    let source_expert_scale_bytes =
        size_n_u64
            .checked_mul(logical_size_k_u64 / 32)
            .ok_or_else(|| {
                CudaDeviceRuntimeError::contract(
                    "CUDA GPT-OSS MXFP4 source expert scale byte size overflows u64",
                )
            })?;
    let execution_expert_packed_bytes = size_n_u64
        .checked_mul(execution_size_k_u64)
        .and_then(|elements| elements.checked_div(2))
        .ok_or_else(|| {
            CudaDeviceRuntimeError::contract(
                "CUDA GPT-OSS MXFP4 execution expert packed byte size overflows u64",
            )
        })?;
    let execution_expert_scale_bytes = size_n_u64
        .checked_mul(execution_size_k_u64 / 32)
        .ok_or_else(|| {
            CudaDeviceRuntimeError::contract(
                "CUDA GPT-OSS MXFP4 execution expert scale byte size overflows u64",
            )
        })?;
    let source_packed_total_bytes = source_expert_packed_bytes
        .checked_mul(expert_count)
        .ok_or_else(|| {
            CudaDeviceRuntimeError::contract(
                "CUDA GPT-OSS MXFP4 source packed stack size overflows u64",
            )
        })?;
    let source_scales_total_bytes = source_expert_scale_bytes
        .checked_mul(expert_count)
        .ok_or_else(|| {
            CudaDeviceRuntimeError::contract(
                "CUDA GPT-OSS MXFP4 source scale stack size overflows u64",
            )
        })?;
    let execution_packed_total_bytes = execution_expert_packed_bytes
        .checked_mul(expert_count)
        .ok_or_else(|| {
            CudaDeviceRuntimeError::contract(
                "CUDA GPT-OSS MXFP4 execution packed stack size overflows u64",
            )
        })?;
    let execution_scales_total_bytes = execution_expert_scale_bytes
        .checked_mul(expert_count)
        .ok_or_else(|| {
            CudaDeviceRuntimeError::contract(
                "CUDA GPT-OSS MXFP4 execution scale stack size overflows u64",
            )
        })?;

    let sources = request.sources();
    let destinations = request.destinations();
    if sources.len() != 2
        || destinations.len() != 2
        || sources[0].component_id() != source_blocks_id
        || sources[1].component_id() != source_scales_id
        || destinations[0].component().id != *packed_values_id
        || destinations[1].component().id != *scales_id
    {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA GPT-OSS MXFP4 transform source or destination identity/order differs from its plan",
        ));
    }
    let expected_source_blocks_dimensions = [expert_count, size_n_u64, logical_size_k_u64 / 32, 16];
    let expected_source_scales_dimensions = [expert_count, size_n_u64, logical_size_k_u64 / 32];
    let expected_execution_packed_dimensions = [expert_count, size_n_u64, execution_size_k_u64 / 2];
    let expected_execution_scales_dimensions =
        [expert_count, size_n_u64, execution_size_k_u64 / 32];
    if sources[0].dimensions() != expected_source_blocks_dimensions
        || sources[1].dimensions() != expected_source_scales_dimensions
        || destinations[0].component().dimensions != expected_execution_packed_dimensions
        || destinations[1].component().dimensions != expected_execution_scales_dimensions
        || sources[0].element_type() != ElementType::U8
        || sources[1].element_type() != ElementType::U8
        || destinations[0].component().physical_element_type() != ElementType::U8
        || destinations[1].component().physical_element_type() != ElementType::U8
    {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA GPT-OSS MXFP4 transform shape or element type differs from the exact source/Marlin ABI",
        ));
    }
    if sources[0].total_bytes() != source_packed_total_bytes
        || sources[1].total_bytes() != source_scales_total_bytes
        || destinations[0]
            .component()
            .physical_bytes()
            .map_err(|error| CudaDeviceRuntimeError::contract(error.to_string()))?
            != execution_packed_total_bytes
        || destinations[1]
            .component()
            .physical_bytes()
            .map_err(|error| CudaDeviceRuntimeError::contract(error.to_string()))?
            != execution_scales_total_bytes
    {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA GPT-OSS MXFP4 transform component byte extents differ from the exact ABI",
        ));
    }
    if sources[0].segments().len() != 1 || sources[1].segments().len() != 1 {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA GPT-OSS MXFP4 transform requires one retained mmap segment per source tensor",
        ));
    }
    let block_segment = &sources[0].segments()[0];
    let scale_segment = &sources[1].segments()[0];
    let retained_blocks = block_segment.retained_host_memory().ok_or_else(|| {
        CudaDeviceRuntimeError::contract(
            "CUDA GPT-OSS MXFP4 blocks lack retained stable host memory",
        )
    })?;
    let retained_scales = scale_segment.retained_host_memory().ok_or_else(|| {
        CudaDeviceRuntimeError::contract(
            "CUDA GPT-OSS MXFP4 scales lack retained stable host memory",
        )
    })?;
    let packed_total_host_bytes = checked_usize(
        source_packed_total_bytes,
        "CUDA GPT-OSS MXFP4 packed source byte size",
    )?;
    let scales_total_host_bytes = checked_usize(
        source_scales_total_bytes,
        "CUDA GPT-OSS MXFP4 scale source byte size",
    )?;
    if block_segment.bytes().len() != packed_total_host_bytes
        || retained_blocks.length_bytes() != packed_total_host_bytes
        || !std::ptr::eq(
            block_segment.bytes().as_ptr(),
            retained_blocks.bytes().as_ptr(),
        )
        || scale_segment.bytes().len() != scales_total_host_bytes
        || retained_scales.length_bytes() != scales_total_host_bytes
        || !std::ptr::eq(
            scale_segment.bytes().as_ptr(),
            retained_scales.bytes().as_ptr(),
        )
    {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA GPT-OSS MXFP4 source segments differ from their retained mmap ranges",
        ));
    }

    let packed_destination = &destinations[0];
    let scales_destination = &destinations[1];
    let scratch = request.scratch();
    runtime.validate_buffer(packed_destination.buffer())?;
    runtime.validate_buffer(scales_destination.buffer())?;
    runtime.validate_buffer(scratch)?;
    if packed_destination.buffer().descriptor.element_type != ElementType::U8
        || scales_destination.buffer().descriptor.element_type != ElementType::U8
        || scratch.descriptor.element_type != ElementType::U8
    {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA GPT-OSS MXFP4 transform buffers must all use U8 storage",
        ));
    }
    let admitted_scratch_bytes = request
        .plan()
        .scratch_bytes()
        .map_err(|error| CudaDeviceRuntimeError::contract(error.to_string()))?;
    if admitted_scratch_bytes != execution_expert_packed_bytes
        || scratch.descriptor.size_bytes < admitted_scratch_bytes
    {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA GPT-OSS MXFP4 scratch differs from its one-expert bounded plan",
        ));
    }
    let packed_end = checked_end(
        packed_destination.destination_offset_bytes(),
        execution_packed_total_bytes,
        packed_destination.buffer().descriptor.size_bytes,
        "CUDA GPT-OSS MXFP4 packed destination",
    )?;
    let scales_end = checked_end(
        scales_destination.destination_offset_bytes(),
        execution_scales_total_bytes,
        scales_destination.buffer().descriptor.size_bytes,
        "CUDA GPT-OSS MXFP4 scales destination",
    )?;
    let packed_region = packed_destination
        .buffer()
        .region(packed_destination.destination_offset_bytes()..packed_end)?;
    let scales_region = scales_destination
        .buffer()
        .region(scales_destination.destination_offset_bytes()..scales_end)?;
    let scratch_region = scratch.region(0..admitted_scratch_bytes)?;
    validate_static_transform_regions(&packed_region, &scales_region, &scratch_region)?;

    let packed_word_count = execution_expert_packed_bytes / 4;
    let packed_grid = u32::try_from(packed_word_count.div_ceil(256)).map_err(|_| {
        CudaDeviceRuntimeError::contract("CUDA GPT-OSS MXFP4 packed grid exceeds u32")
    })?;
    let scale_grid = u32::try_from(execution_expert_scale_bytes.div_ceil(256)).map_err(|_| {
        CudaDeviceRuntimeError::contract("CUDA GPT-OSS MXFP4 scale grid exceeds u32")
    })?;
    let transform = GptOssMxfp4CudaTransform {
        expert_count,
        size_n,
        logical_size_k,
        execution_size_k,
        execution_expert_packed_bytes,
        execution_expert_scale_bytes,
        source_expert_packed_host_bytes: checked_usize(
            source_expert_packed_bytes,
            "CUDA GPT-OSS MXFP4 source expert packed byte size",
        )?,
        source_expert_scale_host_bytes: checked_usize(
            source_expert_scale_bytes,
            "CUDA GPT-OSS MXFP4 source expert scale byte size",
        )?,
        packed_grid,
        scale_grid,
    };
    let compute_dispatch_count = expert_count.checked_mul(3).ok_or_else(|| {
        CudaDeviceRuntimeError::contract("CUDA GPT-OSS MXFP4 dispatch count overflows u64")
    })?;
    let transfer_command_count = expert_count.checked_mul(2).ok_or_else(|| {
        CudaDeviceRuntimeError::contract("CUDA GPT-OSS MXFP4 transfer count overflows u64")
    })?;
    let retained_blocks = retained_blocks.clone();
    let retained_scales = retained_scales.clone();
    let functions = runtime.mxfp4_marlin_prepare.clone();
    let command = CudaDeviceCommand::operation(
        GPT_OSS_MXFP4_STATIC_TRANSFORM_OPERATION,
        vec![packed_region, scales_region, scratch_region],
        move |stream, regions| {
            debug_assert_eq!(regions.len(), 3);
            for expert in 0..transform.expert_count {
                let packed_offset = expert
                    .checked_mul(transform.execution_expert_packed_bytes)
                    .ok_or_else(|| {
                        CudaDeviceRuntimeError::contract(
                            "CUDA GPT-OSS MXFP4 expert packed offset overflows",
                        )
                    })?;
                let scale_offset = expert
                    .checked_mul(transform.execution_expert_scale_bytes)
                    .ok_or_else(|| {
                        CudaDeviceRuntimeError::contract(
                            "CUDA GPT-OSS MXFP4 expert scale offset overflows",
                        )
                    })?;
                let packed_pointer = regions[0]
                    .device_ptr()
                    .checked_add(packed_offset)
                    .ok_or_else(|| {
                        CudaDeviceRuntimeError::contract(
                            "CUDA GPT-OSS MXFP4 packed pointer overflows",
                        )
                    })?;
                let scale_pointer = regions[1]
                    .device_ptr()
                    .checked_add(scale_offset)
                    .ok_or_else(|| {
                        CudaDeviceRuntimeError::contract(
                            "CUDA GPT-OSS MXFP4 scale pointer overflows",
                        )
                    })?;
                let expert_index = usize::try_from(expert).map_err(|_| {
                    CudaDeviceRuntimeError::contract(
                        "CUDA GPT-OSS MXFP4 expert index exceeds host address space",
                    )
                })?;
                let block_start = expert_index
                    .checked_mul(transform.source_expert_packed_host_bytes)
                    .ok_or_else(|| {
                        CudaDeviceRuntimeError::contract(
                            "CUDA GPT-OSS MXFP4 host block offset overflows",
                        )
                    })?;
                let block_end = block_start
                    .checked_add(transform.source_expert_packed_host_bytes)
                    .ok_or_else(|| {
                        CudaDeviceRuntimeError::contract(
                            "CUDA GPT-OSS MXFP4 host block end overflows",
                        )
                    })?;
                unsafe {
                    cudarc::driver::result::memcpy_htod_async(
                        packed_pointer,
                        &retained_blocks.bytes()[block_start..block_end],
                        stream.cu_stream(),
                    )
                }
                .map_err(|error| {
                    CudaDeviceRuntimeError::driver("GPT-OSS MXFP4 block upload", error)
                })?;
                let scratch_pointer = regions[2].device_ptr();
                let mut transpose = stream.launch_builder(&functions.blocks_to_gptq_words);
                transpose.arg(&packed_pointer);
                transpose.arg(&scratch_pointer);
                transpose.arg(&transform.size_n);
                transpose.arg(&transform.logical_size_k);
                transpose.arg(&transform.execution_size_k);
                unsafe {
                    transpose.launch(LaunchConfig {
                        grid_dim: (transform.packed_grid, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(|error| {
                    CudaDeviceRuntimeError::driver("GPT-OSS MXFP4 block transpose", error)
                })?;
                unsafe {
                    super::vllm_marlin::vllm_gptq_marlin_repack_raw(
                        stream,
                        scratch_pointer,
                        packed_pointer,
                        transform.execution_size_k,
                        transform.size_n,
                    )
                }
                .map_err(|error| {
                    CudaDeviceRuntimeError::contract(format!(
                        "GPT-OSS MXFP4 native Marlin repack failed: {error}"
                    ))
                })?;

                let scale_start = expert_index
                    .checked_mul(transform.source_expert_scale_host_bytes)
                    .ok_or_else(|| {
                        CudaDeviceRuntimeError::contract(
                            "CUDA GPT-OSS MXFP4 host scale offset overflows",
                        )
                    })?;
                let scale_end = scale_start
                    .checked_add(transform.source_expert_scale_host_bytes)
                    .ok_or_else(|| {
                        CudaDeviceRuntimeError::contract(
                            "CUDA GPT-OSS MXFP4 host scale end overflows",
                        )
                    })?;
                unsafe {
                    cudarc::driver::result::memcpy_htod_async(
                        scratch_pointer,
                        &retained_scales.bytes()[scale_start..scale_end],
                        stream.cu_stream(),
                    )
                }
                .map_err(|error| {
                    CudaDeviceRuntimeError::driver("GPT-OSS MXFP4 scale upload", error)
                })?;
                let mut scales = stream.launch_builder(&functions.scales_to_marlin);
                scales.arg(&scratch_pointer);
                scales.arg(&scale_pointer);
                scales.arg(&transform.size_n);
                scales.arg(&transform.logical_size_k);
                scales.arg(&transform.execution_size_k);
                unsafe {
                    scales.launch(LaunchConfig {
                        grid_dim: (transform.scale_grid, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(|error| {
                    CudaDeviceRuntimeError::driver("GPT-OSS MXFP4 scale prepare", error)
                })?;
            }
            Ok(())
        },
    )?;
    command.with_initialization_native_work(compute_dispatch_count, transfer_command_count)
}

fn checked_usize(value: u64, context: &'static str) -> Result<usize, CudaDeviceRuntimeError> {
    usize::try_from(value).map_err(|_| {
        CudaDeviceRuntimeError::contract(format!("{context} exceeds host address space"))
    })
}

fn checked_end(
    offset: u64,
    length: u64,
    capacity: u64,
    context: &'static str,
) -> Result<u64, CudaDeviceRuntimeError> {
    let end = offset
        .checked_add(length)
        .ok_or_else(|| CudaDeviceRuntimeError::contract(format!("{context} range overflows")))?;
    if length == 0 || end > capacity {
        return Err(CudaDeviceRuntimeError::contract(format!(
            "{context} range is empty or outside its buffer"
        )));
    }
    Ok(end)
}

impl DeviceRuntime for CudaDeviceRuntime {
    type Buffer = CudaDeviceBuffer;
    type Stream = CudaDeviceStream;
    type Command = CudaDeviceCommand;
    type Fence = CudaDeviceFence;
    type Error = CudaDeviceRuntimeError;

    fn device_capacity_owner(&self) -> Option<&ferrum_runtime::DeviceCapacityOwner> {
        self.tensor_eager.as_ref().map(|state| &state.capacity)
    }

    fn descriptor(&self) -> &DeviceDescriptor {
        &self.descriptor
    }

    fn attention_execution_policy(&self) -> AttentionExecutionPolicy {
        self.attention_execution_policy
    }

    fn prefers_prepared_contiguous_scratch(&self) -> bool {
        self.tensor_eager.is_none() && self.context.has_async_alloc()
    }

    fn memory_availability(
        &self,
    ) -> Result<Option<ferrum_runtime::DeviceMemoryAvailability>, Self::Error> {
        // Observe without synchronizing: a stream sync can trim the CUDA pool
        // and turn this capacity query into an allocation-policy change.
        // Retired slices and future allocations share allocation_stream, so
        // their async frees remain ordered before any subsequent allocation.
        // Bytes not yet reflected by the counters are conservatively unavailable.
        let (free, total) = self
            .context
            .mem_get_info()
            .map_err(|error| CudaDeviceRuntimeError::driver("memory availability", error))?;
        let reusable_pool_bytes = self
            .allocation_pool_snapshot()
            .map_err(|error| CudaDeviceRuntimeError::driver("memory pool availability", error))?
            .map_or(0, |pool| {
                pool.reserved_bytes.saturating_sub(pool.used_bytes)
            });
        Ok(Some(ferrum_runtime::DeviceMemoryAvailability {
            total_bytes: total as u64,
            free_bytes: free as u64,
            reusable_pool_bytes,
        }))
    }

    fn allocate(
        &self,
        permit: ferrum_runtime::DeviceAllocationPermit<'_>,
    ) -> Result<Self::Buffer, Self::Error> {
        let request = permit.into_request();
        let extra_alignment = if self.tensor_eager.is_some() {
            if request.alignment_bytes() == 0 || request.alignment_bytes() > 256 {
                return Err(CudaDeviceRuntimeError::contract(
                    "CUDA tensor allocations support alignment up to 256 bytes",
                ));
            }
            0
        } else {
            request.alignment_bytes().checked_sub(1).ok_or_else(|| {
                CudaDeviceRuntimeError::contract("CUDA allocation alignment is zero")
            })?
        };
        let allocation_bytes = request
            .size_bytes()
            .checked_add(extra_alignment)
            .ok_or_else(|| CudaDeviceRuntimeError::contract("CUDA allocation size overflows"))?;
        let allocation_bytes = checked_usize(allocation_bytes, "CUDA allocation size")?;
        let trace_enabled = tracing::enabled!(tracing::Level::DEBUG);
        let pool_before = trace_enabled.then(|| self.allocation_pool_snapshot());
        let allocation_started = trace_enabled.then(Instant::now);
        let cache_lookup_started = trace_enabled.then(Instant::now);
        let reused = self
            .idle_native_allocations
            .as_ref()
            .map(|cache| cache.take(allocation_bytes, request.alignment_bytes()))
            .transpose()?
            .flatten();
        let cache_lookup_us = cache_lookup_started.map_or(0, |started| {
            u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX)
        });
        let native_allocation_reused = reused.is_some();
        let native_allocation_started = trace_enabled.then(Instant::now);
        let base = match reused {
            Some(base) => Ok(base),
            None => allocation::allocate(
                &self.context,
                &self.allocation_stream,
                self.tensor_allocation_pool(),
                allocation_bytes,
            ),
        }
        .map_err(|error| {
            tracing::error!(
                resource_id = %request.resource_id(),
                allocation_bytes,
                device_memory_free_total = ?self.context.mem_get_info(),
                allocator_pool = ?self.allocation_pool_snapshot(),
                error = ?error,
                "CUDA allocation failed; native memory snapshot (not a reservation)"
            );
            error
        })?;
        let native_allocation_path_us = native_allocation_started.map_or(0, |started| {
            u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX)
        });
        let alloc_us = allocation_started.map_or(0, |started| {
            u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX)
        });
        let (base_ptr, base_use) = base.device_ptr(&self.allocation_stream);
        drop(base_use);
        let alignment = request.alignment_bytes();
        if self.tensor_eager.is_some() && base_ptr % alignment != 0 {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA allocation did not satisfy its admitted alignment",
            ));
        }
        let aligned_ptr = base_ptr
            .checked_add(alignment - 1)
            .map(|pointer| pointer & !(alignment - 1))
            .ok_or_else(|| CudaDeviceRuntimeError::contract("CUDA aligned pointer overflows"))?;
        let pool_before_sync = trace_enabled.then(|| self.allocation_pool_snapshot());
        let synchronization_started = trace_enabled.then(Instant::now);
        self.allocation_stream
            .synchronize()
            .map_err(|error| CudaDeviceRuntimeError::driver("allocation synchronization", error))?;
        if trace_enabled {
            let sync_us = synchronization_started.map_or(0, |started| {
                u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX)
            });
            let pool_after_sync = self.allocation_pool_snapshot();
            tracing::debug!(
                runtime_instance = self.runtime_instance,
                resource_id = %request.resource_id(),
                allocation_bytes,
                alloc_us,
                cache_lookup_us,
                native_allocation_path_us,
                sync_us,
                async_allocator = self.context.has_async_alloc(),
                native_allocation_reused,
                ?pool_before,
                ?pool_before_sync,
                ?pool_after_sync,
                "CUDA allocation host timing"
            );
        }
        let descriptor = BufferDescriptor {
            resource_id: request.resource_id().clone(),
            size_bytes: request.size_bytes(),
            alignment_bytes: request.alignment_bytes(),
            usage: request.usage(),
            element_type: request.element_type(),
        };
        Ok(CudaDeviceBuffer {
            descriptor,
            runtime_instance: self.runtime_instance,
            allocation: Arc::new(CudaAllocation {
                _base: Some(base),
                idle_allocation_return: self.idle_native_allocations.as_ref().map(|cache| {
                    idle_allocations::AllocationReturn {
                        cache: Arc::downgrade(cache),
                        alignment: request.alignment_bytes(),
                    }
                }),
                aligned_ptr,
                requested_bytes: request.size_bytes(),
                _tensor_owner: self.tensor_eager.clone(),
            }),
        })
    }

    fn allocation_failure_kind(
        &self,
        error: &Self::Error,
    ) -> ferrum_runtime::DeviceAllocationFailureKind {
        error.allocation_failure_kind()
    }

    fn buffer_descriptor(&self, buffer: &Self::Buffer) -> BufferDescriptor {
        buffer.descriptor.clone()
    }

    fn immutable_runtime_metadata(
        &self,
    ) -> Option<ferrum_runtime::ImmutableRuntimeMetadata<'_, Self>> {
        // The descriptor is installed once by the runtime constructor. Stream,
        // allocator, quarantine and graph-cache state are not this capability.
        Some(ferrum_runtime::ImmutableRuntimeMetadata::declare(
            self,
            &self.descriptor,
        ))
    }

    fn immutable_buffer_metadata<'a>(
        &'a self,
        buffer: &'a Self::Buffer,
    ) -> Option<ferrum_runtime::ImmutableBufferMetadata<'a, Self>> {
        if buffer.runtime_instance != self.runtime_instance {
            return None;
        }
        // The exact facade owns an immutable descriptor and allocation Arc.
        // This does not certify a pool's current chunk, lease or logical window.
        Some(ferrum_runtime::ImmutableBufferMetadata::declare(
            self,
            buffer,
            &buffer.descriptor,
        ))
    }

    fn encode_static_weight_transform(
        &self,
        request: StaticWeightTransformRequest<'_, '_, Self::Buffer>,
    ) -> Option<Result<Self::Command, Self::Error>> {
        if self.tensor_eager.is_some() {
            return None;
        }
        #[cfg(feature = "vllm-marlin")]
        {
            Some(match request.plan() {
                StaticWeightTransformPlan::BlockFp8ToMarlinFp8Group128 { .. } => {
                    encode_block_fp8_group128_static_transform(self, request)
                }
                StaticWeightTransformPlan::GptOssMxfp4ToMarlin { .. } => {
                    encode_gpt_oss_mxfp4_static_transform(self, request)
                }
            })
        }
        #[cfg(not(feature = "vllm-marlin"))]
        {
            let _ = request;
            None
        }
    }

    fn create_stream(&self) -> Result<Self::Stream, Self::Error> {
        let id = NEXT_STREAM_INSTANCE
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
                current.checked_add(1)
            })
            .map_err(|_| CudaDeviceRuntimeError::contract("CUDA stream identity exhausted"))?;
        let create = || {
            let trace_enabled = tracing::enabled!(tracing::Level::DEBUG);
            let stream_started = trace_enabled.then(Instant::now);
            let stream = self
                .context
                .new_stream()
                .map_err(|error| CudaDeviceRuntimeError::driver("stream creation", error))?;
            let stream_create_us = stream_started.map_or(0, |started| {
                u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX)
            });
            let blas_started = (trace_enabled && self.tensor_eager.is_none()).then(Instant::now);
            let blas = if self.tensor_eager.is_some() {
                None
            } else {
                Some(Arc::new(CudaBlasOwner::new(Arc::clone(&stream), 0)?))
            };
            if trace_enabled {
                tracing::debug!(
                    stream_id = id,
                    runtime_instance = self.runtime_instance,
                    stream_create_us,
                    blas_created = blas.is_some(),
                    blas_create_us = blas_started.map_or(0, |started| {
                        u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX)
                    }),
                    "CUDA stream native creation host timing"
                );
            }
            Ok((stream, blas))
        };
        let reused = self
            .idle_native_lanes
            .as_ref()
            .map(|cache| cache.take())
            .transpose()?
            .flatten();
        let ((stream, blas), tensor_lane) = if let Some(cached) = reused {
            let (native, lane) = cached.into_parts();
            tracing::debug!(
                stream_id = id,
                previous_stream_id = native.previous_stream_id,
                runtime_instance = self.runtime_instance,
                native_lane_reused = true,
                "CUDA native lane acquisition"
            );
            ((native.stream, Some(native.blas)), Some(lane))
        } else if let Some(owner) = &self.tensor_eager {
            if self.idle_native_lanes.is_some() {
                tracing::debug!(
                    stream_id = id,
                    runtime_instance = self.runtime_instance,
                    native_lane_reused = false,
                    "CUDA native lane acquisition"
                );
            }
            let lane = owner.reserve_lane()?;
            let (native, lane) = tensor_eager::create_native(lane, create)?;
            (native, Some(lane))
        } else {
            (create()?, None)
        };
        Ok(CudaDeviceStream {
            id,
            runtime_instance: self.runtime_instance,
            stream,
            blas,
            state: Arc::new(CudaStreamState::new()),
            executable_cache: CudaExecutableCache::new().with_tensor_lane(
                tensor_lane
                    .clone()
                    .filter(|lane| lane.replay_limit().is_some()),
            ),
            terminal_readback_pool: Arc::new(terminal_readback::Pool::new()),
            tensor_lane,
            idle_native_lanes: self
                .idle_native_lanes
                .as_ref()
                .map_or_else(std::sync::Weak::new, Arc::downgrade),
        })
    }

    fn stream_state(&self, stream: &Self::Stream) -> StreamState {
        if stream.runtime_instance != self.runtime_instance {
            return StreamState::Failed;
        }
        stream.state.snapshot()
    }

    fn configure_reusable_executables(
        &self,
        stream: &mut Self::Stream,
        plan: DeviceReusableExecutionPlan,
    ) -> Result<DeviceReusableExecutionPreparation, Self::Error> {
        self.validate_stream(stream)?;
        if !stream.state.is_quiescent() {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA reusable executable preparation requires its quiescent owning stream",
            ));
        }
        stream
            .executable_cache
            .configure(plan)
            .map_err(CudaDeviceRuntimeError::contract)
    }

    fn seal_reusable_executables(
        &self,
        stream: &mut Self::Stream,
    ) -> Result<DeviceReusableExecutionPreparation, Self::Error> {
        self.validate_stream(stream)?;
        if !stream.state.is_quiescent() {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA reusable executable sealing requires its quiescent owning stream",
            ));
        }
        stream
            .executable_cache
            .seal()
            .map_err(CudaDeviceRuntimeError::contract)
    }

    fn reusable_executable_preparation(
        &self,
        stream: &Self::Stream,
    ) -> Result<DeviceReusableExecutionPreparation, Self::Error> {
        self.validate_stream(stream)?;
        if !stream.state.is_quiescent() {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA reusable executable inspection requires its quiescent owning stream",
            ));
        }
        stream
            .executable_cache
            .preparation()
            .map_err(CudaDeviceRuntimeError::contract)
    }

    fn reusable_execution_catalog(
        &self,
        stream: &Self::Stream,
    ) -> Result<Vec<DeviceReusableExecutionProgram>, Self::Error> {
        self.validate_stream(stream)?;
        if !stream.state.is_quiescent() {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA reusable execution catalog requires its quiescent owning stream",
            ));
        }
        stream
            .executable_cache
            .catalog()
            .map_err(CudaDeviceRuntimeError::contract)
    }

    fn reusable_execution_entry_identity(
        &self,
        stream: &Self::Stream,
        program: &ferrum_runtime::DeviceReusableExecutionProgramId,
    ) -> Result<Option<ferrum_runtime::DeviceReusableExecutionEntryIdentity>, Self::Error> {
        self.validate_stream(stream)?;
        if !stream.state.is_quiescent() {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA recipe entry inspection requires its quiescent owning stream",
            ));
        }
        Ok(stream.executable_cache.recipe_program_owner(program))
    }

    fn encode_segment_bindings(
        &self,
        patch: ferrum_runtime::PreparedSegmentBindingPatch<'_, Self::Buffer>,
    ) -> Result<Option<Vec<ferrum_runtime::EncodedSegmentBindingNode<Self::Command>>>, Self::Error>
    {
        let indexed =
            patch.owner_view_mode() == ferrum_runtime::SegmentBindingOwnerViewMode::Indexed;
        let encoded = super::vnext_ops::encode_segment_bindings(patch)?;
        if indexed && encoded.is_some() {
            self.segment_binding_indexed_encodes
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
                    value.checked_add(1)
                })
                .map_err(|_| CudaDeviceRuntimeError::contract("indexed segment count exhausted"))?;
        }
        Ok(encoded)
    }

    fn compile_segment_binding_program(
        &self,
        declarations: &[(u32, &ferrum_runtime::SegmentBindingDeclaration)],
    ) -> Result<Option<Arc<dyn std::any::Any + Send + Sync>>, Self::Error> {
        if self.segment_binding_owner_view_mode
            != ferrum_runtime::SegmentBindingOwnerViewMode::Indexed
            || self.program_binding_upload_strategy != ProgramBindingUploadStrategy::CompactScatter
            || self.binding_scatter.is_none()
        {
            return Ok(None);
        }
        super::vnext_ops::compile_segment_binding_program(declarations)
    }

    fn encode_compiled_segment_bindings(
        &self,
        program: &(dyn std::any::Any + Send + Sync),
        frame: &mut ferrum_runtime::PreparedSegmentBindingFrame<'_, Self::Buffer>,
    ) -> Result<Option<ferrum_runtime::EncodedSegmentBindingProgram<Self::Command>>, Self::Error>
    {
        if self.segment_binding_owner_view_mode
            != ferrum_runtime::SegmentBindingOwnerViewMode::Indexed
            || self.program_binding_upload_strategy != ProgramBindingUploadStrategy::CompactScatter
        {
            return Err(CudaDeviceRuntimeError::contract(
                "compiled segment runtime configuration changed",
            ));
        }
        let scatter = self.binding_scatter.as_ref().ok_or_else(|| {
            CudaDeviceRuntimeError::contract("compiled segment scatter module is absent")
        })?;
        let (nodes, sink, owners) =
            super::vnext_ops::encode_compiled_segment_bindings(program, frame)?;
        let program_binding_nodes = sink.node_indices()?;
        let command = sink.finish(
            owners,
            scatter,
            &self.allocation_stream,
            Arc::clone(&self.program_binding_upload_counters),
        )?;
        self.segment_binding_indexed_encodes
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
                value.checked_add(1)
            })
            .map_err(|_| CudaDeviceRuntimeError::contract("indexed segment count exhausted"))?;
        Ok(Some(ferrum_runtime::EncodedSegmentBindingProgram {
            nodes,
            program_bindings: vec![command],
            program_binding_nodes,
        }))
    }

    fn supports_physical_segment_bindings(&self) -> bool {
        self.segment_binding_owner_view_mode == ferrum_runtime::SegmentBindingOwnerViewMode::Indexed
            && self.program_binding_upload_strategy == ProgramBindingUploadStrategy::CompactScatter
            && self.binding_scatter.is_some()
    }

    fn compile_resident_decode_program(
        &self,
        program: &(dyn std::any::Any + Send + Sync),
        wave: &ferrum_runtime::PreparedPhysicalSegmentWave<'_, Self::Buffer>,
    ) -> Result<Option<Arc<dyn std::any::Any + Send + Sync>>, Self::Error> {
        if !self.supports_physical_segment_bindings() {
            return Ok(None);
        }
        let Some(parts) = super::vnext_ops::compile_resident_decode_parts(program, wave)? else {
            return Ok(None);
        };
        resident_program::compile(self, parts)
    }

    fn refresh_resident_decode_program(
        &self,
        previous: &(dyn std::any::Any + Send + Sync),
        refresh: &ferrum_runtime::DeviceResidentDecodeRefresh<'_, Self::Buffer>,
    ) -> Result<Option<Arc<dyn std::any::Any + Send + Sync>>, Self::Error> {
        if !self.supports_physical_segment_bindings() {
            return Ok(None);
        }
        let refreshed = resident_program::refresh(self, previous, refresh)?;
        if refreshed.is_some() {
            self.resident_decode_program_refreshes
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
                .map_err(|_| {
                    CudaDeviceRuntimeError::contract("resident refresh count exhausted")
                })?;
        }
        Ok(refreshed)
    }

    fn encode_resident_decode_program(
        &self,
        program: &(dyn std::any::Any + Send + Sync),
        request: &mut ferrum_runtime::DeviceResidentDecodeRequest<'_>,
    ) -> Result<Option<ferrum_runtime::DeviceEncodedResidentDecode<Self::Command>>, Self::Error>
    {
        if !self.supports_physical_segment_bindings() {
            return Ok(None);
        }
        let encoded = resident_program::encode(self, program, request)?;
        if encoded.is_some() {
            self.resident_decode_program_encodes
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
                .map_err(|_| CudaDeviceRuntimeError::contract("resident encode count exhausted"))?;
        }
        Ok(encoded)
    }

    fn compile_sequence_physical_bindings(
        &self,
        table: &ferrum_runtime::SequencePhysicalBindingTable<Self::Buffer>,
    ) -> Result<Option<Arc<dyn std::any::Any + Send + Sync>>, Self::Error> {
        if !self.supports_physical_segment_bindings() {
            return Ok(None);
        }
        let Some(table) = CudaSequencePhysicalTable::compile(table, self.runtime_instance)? else {
            return Ok(None);
        };
        self.sequence_physical_binding_tables_compiled
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
                value.checked_add(1)
            })
            .map_err(|_| {
                CudaDeviceRuntimeError::contract("physical table compilation count exhausted")
            })?;
        Ok(Some(table))
    }

    fn encode_physical_segment_bindings(
        &self,
        program: &(dyn std::any::Any + Send + Sync),
        wave: &mut ferrum_runtime::PreparedPhysicalSegmentWave<'_, Self::Buffer>,
    ) -> Result<Option<ferrum_runtime::EncodedSegmentBindingProgram<Self::Command>>, Self::Error>
    {
        if !self.supports_physical_segment_bindings() {
            return Err(CudaDeviceRuntimeError::contract(
                "physical segment runtime configuration changed",
            ));
        }
        let scatter = self.binding_scatter.as_ref().ok_or_else(|| {
            CudaDeviceRuntimeError::contract("physical segment scatter module is absent")
        })?;
        let (nodes, sink, owners) =
            super::vnext_ops::encode_physical_segment_bindings(program, wave)?;
        let program_binding_nodes = sink.node_indices()?;
        let command = sink.finish(
            owners,
            scatter,
            &self.allocation_stream,
            Arc::clone(&self.program_binding_upload_counters),
        )?;
        self.segment_binding_indexed_encodes
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
                value.checked_add(1)
            })
            .map_err(|_| CudaDeviceRuntimeError::contract("indexed segment count exhausted"))?;
        self.physical_segment_binding_encodes
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
                value.checked_add(1)
            })
            .map_err(|_| CudaDeviceRuntimeError::contract("physical segment count exhausted"))?;
        Ok(Some(ferrum_runtime::EncodedSegmentBindingProgram {
            nodes,
            program_bindings: vec![command],
            program_binding_nodes,
        }))
    }

    fn segment_binding_owner_view_mode(&self) -> ferrum_runtime::SegmentBindingOwnerViewMode {
        self.segment_binding_owner_view_mode
    }

    fn segment_binding_oracle_mode(&self) -> ferrum_runtime::SegmentBindingOracleMode {
        self.segment_binding_oracle
    }

    fn compare_segment_binding_reference(
        &self,
        actual: ferrum_runtime::SegmentBindingOracleCommands<'_, Self::Command>,
        reference: ferrum_runtime::SegmentBindingOracleCommands<'_, Self::Command>,
    ) -> Result<Option<()>, Self::Error> {
        if self.segment_binding_oracle == ferrum_runtime::SegmentBindingOracleMode::Disabled {
            return Ok(None);
        }
        segment_oracle::compare(actual, reference)?;
        self.segment_binding_oracle_audited_nodes
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
                value.checked_add(1)
            })
            .map_err(|_| CudaDeviceRuntimeError::contract("segment oracle count exhausted"))?;
        Ok(Some(()))
    }

    fn compare_segment_binding_program_reference(
        &self,
        program_bindings: &[Self::Command],
        program_binding_nodes: &[u32],
        nodes: &[(
            u32,
            ferrum_runtime::SegmentBindingOracleCommands<'_, Self::Command>,
            ferrum_runtime::SegmentBindingOracleCommands<'_, Self::Command>,
        )],
    ) -> Result<Option<()>, Self::Error> {
        if self.segment_binding_oracle == ferrum_runtime::SegmentBindingOracleMode::Disabled {
            return Ok(None);
        }
        segment_oracle::compare_program(program_bindings, program_binding_nodes, nodes)?;
        let count = u64::try_from(nodes.len()).map_err(|_| {
            CudaDeviceRuntimeError::contract("segment oracle node count exceeds u64")
        })?;
        self.segment_binding_oracle_audited_nodes
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
                value.checked_add(count)
            })
            .map_err(|_| CudaDeviceRuntimeError::contract("segment oracle count exhausted"))?;
        Ok(Some(()))
    }

    fn encode_reusable_execution(
        &self,
        invocation: DeviceReusableExecutionInvocation,
    ) -> Result<Option<Self::Command>, Self::Error> {
        if invocation.program_id().runtime_implementation_fingerprint()
            != self.descriptor.runtime_implementation_fingerprint
        {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA reusable execution reference targets another runtime implementation",
            ));
        }
        Ok(Some(CudaDeviceCommand::reusable_execution(
            self.runtime_instance,
            invocation,
        )))
    }

    fn trim_reusable_executables(
        &self,
        stream: &mut Self::Stream,
    ) -> Result<DeviceReusableExecutionTrim, Self::Error> {
        if stream.runtime_instance != self.runtime_instance || !stream.state.is_quiescent() {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA reusable executable trim requires its quiescent owning stream",
            ));
        }
        let (released_executables, released_rejections) = stream.executable_cache.trim_quiescent();
        Ok(DeviceReusableExecutionTrim::new(
            released_executables,
            released_rejections,
        ))
    }

    fn encode_copy(
        &self,
        source: &Self::Buffer,
        destination: &Self::Buffer,
        region: CopyRegion,
    ) -> Result<Self::Command, Self::Error> {
        self.validate_buffer(source)?;
        self.validate_buffer(destination)?;
        region
            .validate_bounds(&source.descriptor, &destination.descriptor)
            .map_err(|error| CudaDeviceRuntimeError::contract(error.to_string()))?;
        if source.descriptor.element_type != destination.descriptor.element_type {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA copy requires matching source and destination element types",
            ));
        }
        let source_region = source.region(
            region.source_offset_bytes()..region.source_offset_bytes() + region.length_bytes(),
        )?;
        let destination_region = destination.region(
            region.destination_offset_bytes()
                ..region.destination_offset_bytes() + region.length_bytes(),
        )?;
        let regions = vec![source_region, destination_region];
        Ok(CudaDeviceCommand::transfer(
            self.runtime_instance,
            DEVICE_COPY_NATIVE_OPERATION_ID.as_str(),
            regions,
            Vec::new(),
            Box::new(|stream, _blas, regions, _host_storage| {
                let bytes = checked_usize(regions[0].length_bytes, "CUDA copy length")?;
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(
                        regions[1].device_ptr,
                        regions[0].device_ptr,
                        bytes,
                        stream.cu_stream(),
                    )
                }
                .map_err(|error| CudaDeviceRuntimeError::driver("device copy", error))
            }),
        ))
    }

    fn encode_tensor_state_copy(
        &self,
        request: ferrum_runtime::DeviceTensorStateCopy<'_, Self::Buffer>,
    ) -> Result<Self::Command, Self::Error> {
        let source = request.source();
        let destination = request.destination();
        self.validate_buffer(source)?;
        self.validate_buffer(destination)?;
        let region = request.region();
        region
            .validate_bounds(&source.descriptor, &destination.descriptor)
            .map_err(|e| CudaDeviceRuntimeError::contract(e.to_string()))?;
        let element_bytes = source.descriptor.element_type.size_bytes();
        if source.descriptor.usage != ferrum_runtime::BufferUsage::Activations
            || destination.descriptor.usage != ferrum_runtime::BufferUsage::State
            || source.descriptor.element_type != destination.descriptor.element_type
            || region.source_offset_bytes() % element_bytes != 0
            || region.destination_offset_bytes() % element_bytes != 0
            || region.length_bytes() % element_bytes != 0
        {
            return Err(CudaDeviceRuntimeError::contract(
                "fixed tensor state copy requires matching complete activation/state elements",
            ));
        }
        let source = source.retained_region(
            region.source_offset_bytes()..region.source_offset_bytes() + region.length_bytes(),
            request.source_retention().clone(),
        )?;
        let destination = destination.retained_region(
            region.destination_offset_bytes()
                ..region.destination_offset_bytes() + region.length_bytes(),
            request.destination_retention().clone(),
        )?;
        CudaDeviceCommand::tensor_state_copy(self.runtime_instance, source, destination)
    }

    fn encode_upload(
        &self,
        source: &[u8],
        source_layout: HostTransferLayout,
        destination: &Self::Buffer,
        destination_offset_bytes: u64,
    ) -> Result<Self::Command, Self::Error> {
        if self.tensor_eager.is_some() {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA tensor eager uploads require accounted host owners",
            ));
        }
        self.validate_buffer(destination)?;
        source_layout
            .validate_bytes(source.len())
            .map_err(|error| CudaDeviceRuntimeError::contract(error.to_string()))?;
        if source_layout.element_type() != destination.descriptor.element_type {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA upload layout differs from destination element type",
            ));
        }
        let source_bytes = u64::try_from(source.len())
            .map_err(|_| CudaDeviceRuntimeError::contract("CUDA upload size exceeds u64"))?;
        let destination_end = checked_end(
            destination_offset_bytes,
            source_bytes,
            destination.descriptor.size_bytes,
            "CUDA upload",
        )?;
        let destination_region = destination.region(destination_offset_bytes..destination_end)?;
        let host_storage = vec![source.to_vec().into_boxed_slice()];
        let mut command = CudaDeviceCommand::transfer(
            self.runtime_instance,
            HOST_UPLOAD_NATIVE_OPERATION_ID.as_str(),
            vec![destination_region],
            host_storage,
            Box::new(|stream, _blas, regions, host_storage| {
                unsafe {
                    cudarc::driver::result::memcpy_htod_async(
                        regions[0].device_ptr,
                        host_storage[0].as_ref(),
                        stream.cu_stream(),
                    )
                }
                .map_err(|error| CudaDeviceRuntimeError::driver("host upload", error))
            }),
        );
        Arc::get_mut(
            command
                .executable
                .as_mut()
                .expect("fresh CUDA upload executable"),
        )
        .expect("fresh CUDA upload has one owner")
        .host_upload_layout = Some(source_layout);
        Ok(command)
    }

    fn supports_managed_tensor_io(&self) -> bool {
        self.tensor_eager.is_some()
    }

    fn supports_managed_static_weight_sources(&self) -> bool {
        self.tensor_eager.is_some()
    }

    fn static_weight_source_retention(&self) -> ferrum_runtime::StaticWeightSourceRetention {
        if self.tensor_eager.is_some() {
            // Typed uploads copy into device-owned storage. Their original
            // Host owners remain with the fence or quarantine until proven
            // quiescent and dropped; they never enter a plan/replay cache.
            ferrum_runtime::StaticWeightSourceRetention::FencedCopy
        } else {
            ferrum_runtime::StaticWeightSourceRetention::UnknownOrPlanRetained
        }
    }

    fn supports_readonly_mapped_static_weight_sources(&self) -> bool {
        self.tensor_eager.is_some()
    }

    fn encode_readonly_mapped_static_weight_upload(
        &self,
        source: ReadOnlyMappedHostMemoryRegion,
        layout: HostTransferLayout,
        destination: &Self::Buffer,
        destination_offset_bytes: u64,
    ) -> Result<Option<Self::Command>, Self::Error> {
        if self.tensor_eager.is_none() {
            return Ok(None);
        }
        self.validate_buffer(destination)?;
        tensor_io::validate_mapped_weight_layout(
            layout,
            source.length_bytes(),
            destination.descriptor.usage,
            destination.descriptor.element_type,
        )?;
        let region = CopyRegion::new(0, destination_offset_bytes, source.length_bytes() as u64)
            .map_err(|error| CudaDeviceRuntimeError::contract(error.to_string()))?;
        let (_, range) = tensor_io::transfer_range(
            layout,
            source.length_bytes() as u64,
            destination.descriptor.size_bytes,
            region,
        )?;
        CudaDeviceCommand::mapped_weight_upload(
            self.runtime_instance,
            source,
            destination.region(range.start as u64..range.end as u64)?,
            layout,
        )
        .map(Some)
    }

    fn encode_managed_upload(
        &self,
        source: ManagedHostBytes,
        layout: HostTransferLayout,
        destination: &Self::Buffer,
        destination_offset_bytes: u64,
    ) -> Result<Option<Self::Command>, Self::Error> {
        if self.tensor_eager.is_none() {
            return Ok(None);
        }
        self.validate_buffer(destination)?;
        let purpose = tensor_io::UploadPurpose::new(source.class(), destination.descriptor.usage)?;
        layout
            .validate_bytes(source.len())
            .map_err(|error| CudaDeviceRuntimeError::contract(error.to_string()))?;
        if layout.element_type() != destination.descriptor.element_type {
            return Err(CudaDeviceRuntimeError::contract(
                "managed CUDA upload dtype differs",
            ));
        }
        let region = CopyRegion::new(0, destination_offset_bytes, source.len() as u64)
            .map_err(|error| CudaDeviceRuntimeError::contract(error.to_string()))?;
        let (_, range) = tensor_io::transfer_range(
            layout,
            source.len() as u64,
            destination.descriptor.size_bytes,
            region,
        )?;
        if destination.descriptor.usage == ferrum_runtime::BufferUsage::Weights {
            if let Some((registry, policy)) = &self.pinned_weight_upload {
                if policy.registers_weight_backing(source.backing_bytes()) {
                    registry.register(&source)?;
                }
            }
        }
        CudaDeviceCommand::managed_upload(
            self.runtime_instance,
            source,
            destination.region(range.start as u64..range.end as u64)?,
            layout,
            purpose,
        )
        .map(Some)
    }

    fn encode_zero(
        &self,
        destination: &Self::Buffer,
        destination_offset_bytes: u64,
        length_bytes: u64,
    ) -> Result<Self::Command, Self::Error> {
        self.validate_buffer(destination)?;
        let destination_end = checked_end(
            destination_offset_bytes,
            length_bytes,
            destination.descriptor.size_bytes,
            "CUDA zero",
        )?;
        let destination_region = destination.region(destination_offset_bytes..destination_end)?;
        if let Some(owner) = &self.tensor_eager {
            if !crate::backend::cuda_tensor_causal_policy::permits_zero(
                owner.execution_profile(),
                destination.descriptor.usage,
            ) {
                return Err(CudaDeviceRuntimeError::contract(
                    "CUDA bounded zero usage is not authorized by its execution profile",
                ));
            }
            return CudaDeviceCommand::static_zero(self.runtime_instance, destination_region);
        }
        Ok(CudaDeviceCommand::transfer(
            self.runtime_instance,
            DEVICE_ZERO_NATIVE_OPERATION_ID.as_str(),
            vec![destination_region],
            Vec::new(),
            Box::new(|stream, _blas, regions, _host_storage| {
                let bytes = checked_usize(regions[0].length_bytes, "CUDA zero length")?;
                unsafe {
                    cudarc::driver::result::memset_d8_async(
                        regions[0].device_ptr,
                        0,
                        bytes,
                        stream.cu_stream(),
                    )
                }
                .map_err(|error| CudaDeviceRuntimeError::driver("device zero", error))
            }),
        ))
    }

    fn coalesce_program_bindings(
        &self,
        commands: Vec<Self::Command>,
    ) -> Result<Vec<Self::Command>, Self::Error> {
        CudaDeviceCommand::coalesced_program_bindings(
            commands,
            Arc::clone(&self.program_binding_upload_counters),
            self.binding_scatter
                .as_ref()
                .map(|scatter| (scatter, &self.allocation_stream)),
        )
    }

    fn program_binding_upload_snapshot(&self) -> Option<DeviceProgramBindingUploadSnapshot> {
        Some(self.program_binding_upload_counters.snapshot())
    }

    fn submit(
        &self,
        stream: &mut Self::Stream,
        commands: DeviceCommandBatch<Self::Command>,
    ) -> Result<Self::Fence, DefinitelyNotSubmitted<Self::Error>> {
        self.submit_with_timing(stream, commands, &DisabledDeviceSubmissionTimingSink)
    }

    fn submit_with_timing<S>(
        &self,
        stream: &mut Self::Stream,
        mut commands: DeviceCommandBatch<Self::Command>,
        timing_sink: &S,
    ) -> Result<Self::Fence, DefinitelyNotSubmitted<Self::Error>>
    where
        S: DeviceSubmissionTimingSink,
    {
        let validate_stage =
            CudaSubmissionStageTimer::start(timing_sink, DeviceSubmissionStage::ValidateAndPrepare);
        if let Err(error) = self.validate_stream(stream) {
            return Err(DefinitelyNotSubmitted::new(error));
        }
        if commands.is_empty() {
            return Err(DefinitelyNotSubmitted::new(
                CudaDeviceRuntimeError::contract("CUDA command batch is empty"),
            ));
        }
        let bounded_replay = self
            .tensor_eager
            .as_ref()
            .is_some_and(|state| state.decode_replay().is_some());
        if self.tensor_eager.is_some()
            && !bounded_replay
            && commands.reusable_execution_capture().is_some()
        {
            return Err(DefinitelyNotSubmitted::new(
                CudaDeviceRuntimeError::contract(
                    "CUDA tensor eager runtime cannot capture reusable executables",
                ),
            ));
        }
        let mut terminal_readback = commands.take_terminal_readback();
        if self.tensor_eager.is_some() && terminal_readback.is_some() {
            return Err(DefinitelyNotSubmitted::new(
                CudaDeviceRuntimeError::contract(
                    "CUDA tensor eager output uses synchronous managed readback",
                ),
            ));
        }
        if terminal_readback.as_ref().is_some_and(|tail| {
            tail.runtime_instance != self.runtime_instance
                || tail.replay_key.is_some()
                || tail.reusable_execution.is_some()
                || !tail.completion_checks.is_empty()
        }) {
            return Err(DefinitelyNotSubmitted::new(
                CudaDeviceRuntimeError::contract(
                    "CUDA terminal readback tail is foreign or replayable",
                ),
            ));
        }
        let timing_mode = commands.timing_mode();
        let facts_capture = commands.execution_facts_capture();
        if let Some(state) = &self.tensor_eager {
            state
                .validate_submission(commands.len(), timing_mode, facts_capture)
                .map_err(DefinitelyNotSubmitted::new)?;
        }
        let compute_path_requirement = commands.compute_path_requirement();
        if self.tensor_eager.is_some()
            && !bounded_replay
            && !matches!(
                compute_path_requirement,
                DeviceComputePathRequirement::Adaptive | DeviceComputePathRequirement::EagerOnly
            )
        {
            return Err(DefinitelyNotSubmitted::new(
                CudaDeviceRuntimeError::contract(
                    "bounded tensor/causal runtime requires eager execution without replay",
                ),
            ));
        }
        let declared_eager_compute_node_indices = commands
            .declared_eager_compute_node_indices()
            .iter()
            .copied()
            .collect::<BTreeSet<_>>();
        let declared_eager_compute_node_count =
            commands.declared_eager_compute_node_indices().len();
        let logical_attribution = commands
            .attribution_requirement()
            .logical_execution_path_required();
        let reusable_execution_capture = commands.reusable_execution_capture().cloned();
        let entries = commands
            .into_entries()
            .into_iter()
            .map(|entry| {
                let (phase, node_index, logical_work, command) = entry.into_parts();
                let mut command = match logical_work {
                    Some(logical_work) => command.bind_core_logical_work(logical_work)?,
                    None => command,
                };
                validate_tensor_command(&command)?;
                command.validate_managed_transfer()?;
                if let Some(owner) = &self.tensor_eager {
                    if owner.execution_profile() != CudaTensorExecutionProfile::TensorOnly {
                        command.prepare_bounded_causal_phase(
                            phase,
                            bounded_replay,
                            reusable_execution_capture
                                .as_ref()
                                .map(DeviceReusableExecutionCapture::program_id),
                        )?;
                    } else {
                        command.validate_tensor_phase(phase)?;
                    }
                } else if command.tensor_work.is_some() || command.tensor_transfer.is_some() {
                    return Err(CudaDeviceRuntimeError::contract(
                        "CUDA tensor work requires a bounded tensor eager runtime",
                    ));
                }
                if (command.tensor_work.is_some()
                    || (command.tensor_transfer.is_some() && !bounded_replay))
                    && (reusable_execution_capture.is_some()
                        || !matches!(
                            compute_path_requirement,
                            DeviceComputePathRequirement::Adaptive
                                | DeviceComputePathRequirement::EagerOnly
                        ))
                {
                    return Err(CudaDeviceRuntimeError::contract(
                        "CUDA tensor submissions require eager execution without capture",
                    ));
                }
                if command.work_declaration() == CudaWorkDeclaration::ConditionalDependency {
                    validate_conditional_dependency(
                        &command,
                        phase,
                        node_index,
                        DeviceExecutionPath::Eager,
                        None,
                    )?;
                }
                Ok((phase, node_index, command))
            })
            .collect::<Result<Vec<_>, CudaDeviceRuntimeError>>()
            .map_err(DefinitelyNotSubmitted::new)?;
        // Core has already validated every input's authority and typed range.
        let mut execution_facts = (facts_capture == ExecutionFactsCapture::On).then(|| {
            execution_facts::CudaSubmissionComputeFacts::new(&entries, entries.len() as u32)
        });
        // Compact only fresh eager uploads, before physical command indices,
        // timing spans, or replay candidates are derived from these entries.
        let entries = input_upload_packet::coalesce(self, entries, timing_sink)
            .map_err(DefinitelyNotSubmitted::new)?;
        if let Some(facts) = execution_facts.as_mut() {
            facts.after_upload_coalescing(&entries);
        }
        let declaration_shape_matches = match compute_path_requirement {
            DeviceComputePathRequirement::ReplayedWithDeclaredEagerBoundaries => {
                !declared_eager_compute_node_indices.is_empty()
                    && declared_eager_compute_node_indices.len()
                        == declared_eager_compute_node_count
            }
            _ => declared_eager_compute_node_indices.is_empty(),
        };
        let mut compute_command_count = 0_usize;
        let mut direct_compute_command_count = 0_usize;
        let mut observed_eager_compute_node_indices = BTreeSet::new();
        let mut exact_boundary_shape = true;
        for (phase, node_index, command) in &entries {
            if *phase != DeviceCommandPhase::Compute {
                continue;
            }
            compute_command_count += 1;
            if let Some(invocation) = command.reusable_execution_invocation() {
                direct_compute_command_count += 1;
                if declared_eager_compute_node_indices
                    .iter()
                    .any(|node_index| invocation.segment().contains_node(*node_index))
                {
                    exact_boundary_shape = false;
                }
            } else if compute_path_requirement
                == DeviceComputePathRequirement::ReplayedWithDeclaredEagerBoundaries
            {
                exact_boundary_shape &= node_index.is_some_and(|node_index| {
                    declared_eager_compute_node_indices.contains(&node_index)
                        && observed_eager_compute_node_indices.insert(node_index)
                });
            }
        }
        let command_count = u32::try_from(entries.len()).map_err(|_| {
            DefinitelyNotSubmitted::new(CudaDeviceRuntimeError::contract(
                "CUDA command count exceeds u32",
            ))
        })?;
        let command_phases = entries
            .iter()
            .map(|(phase, _, _)| *phase)
            .collect::<Vec<_>>();
        let command_node_indices = (timing_mode.kernel_attribution_enabled()
            || logical_attribution
            || reusable_execution_capture.is_some())
        .then(|| {
            entries
                .iter()
                .map(|(_, node_index, _)| *node_index)
                .collect::<Vec<_>>()
        });
        let mut commands = entries
            .into_iter()
            .map(|(_, _, command)| command)
            .collect::<Vec<_>>();
        let physical_span_attribution = timing_mode.physical_span_attribution_enabled();
        let kernel_attribution = timing_mode.kernel_attribution_enabled();
        let native_attribution = kernel_attribution || logical_attribution;
        if kernel_attribution {
            vnext_tool_correlation::prepare();
        }
        let mut execution_paths =
            native_attribution.then(|| vec![DeviceExecutionPath::Eager; commands.len()]);
        let mut reusable_graph_node_counts = native_attribution.then(|| vec![None; commands.len()]);
        if commands
            .iter()
            .any(|command| command.runtime_instance != self.runtime_instance)
        {
            return Err(DefinitelyNotSubmitted::new(
                CudaDeviceRuntimeError::contract(
                    "CUDA command batch contains work from another runtime instance",
                ),
            ));
        }
        let contains_direct_execution = direct_compute_command_count != 0;
        let compute_path_matches = match compute_path_requirement {
            DeviceComputePathRequirement::Adaptive => true,
            DeviceComputePathRequirement::EagerOnly => direct_compute_command_count == 0,
            DeviceComputePathRequirement::ReplayedOnly => {
                compute_command_count > 0 && direct_compute_command_count == compute_command_count
            }
            DeviceComputePathRequirement::ReplayedWithDeclaredEagerBoundaries => {
                declaration_shape_matches
                    && exact_boundary_shape
                    && direct_compute_command_count > 0
                    && direct_compute_command_count < compute_command_count
                    && observed_eager_compute_node_indices == declared_eager_compute_node_indices
            }
        };
        if !compute_path_matches {
            return Err(DefinitelyNotSubmitted::new(
                CudaDeviceRuntimeError::contract(
                    "CUDA compute commands do not satisfy the required execution path",
                ),
            ));
        }
        if reusable_execution_capture.is_some() && contains_direct_execution {
            return Err(DefinitelyNotSubmitted::new(
                CudaDeviceRuntimeError::contract(
                    "CUDA reusable execution capture cannot contain direct program references",
                ),
            ));
        }
        if kernel_attribution && contains_direct_execution {
            return Err(DefinitelyNotSubmitted::new(
                CudaDeviceRuntimeError::contract(
                    "CUDA kernel attribution requires full logical command encoding",
                ),
            ));
        }
        if let (Some(command_node_indices), Some(execution_paths)) =
            (&command_node_indices, &execution_paths)
        {
            if let Err(error) = validate_cuda_submission_attribution(
                &command_phases,
                command_node_indices,
                &commands,
                execution_paths,
                reusable_graph_node_counts.as_deref(),
            ) {
                return Err(DefinitelyNotSubmitted::new(error));
            }
        }
        if let Err(error) = self.context.bind_to_thread() {
            return Err(DefinitelyNotSubmitted::new(CudaDeviceRuntimeError::driver(
                "submission context binding",
                error,
            )));
        }
        // Typed transfers do not use cuBLAS. Any other command (including a
        // legacy terminal tail) establishes the dependency before a submission
        // is armed or any work can enqueue on this original stream.
        let requires_blas =
            blas::submission_requires_blas(commands.iter().chain(terminal_readback.iter()));
        self.ensure_submission_blas(stream, requires_blas)
            .map_err(DefinitelyNotSubmitted::new)?;
        if let Some(lane) = &stream.tensor_lane {
            let flight = lane.reserve_flight().map_err(DefinitelyNotSubmitted::new)?;
            commands[0].tensor_flight = Some(flight);
        }
        for invocation in commands
            .iter()
            .filter_map(CudaDeviceCommand::reusable_execution_invocation)
        {
            let resident = if logical_attribution {
                stream
                    .executable_cache
                    .contains_attributable_program_segment(invocation)
            } else {
                stream.executable_cache.contains_program_segment(invocation)
            };
            match resident {
                Ok(true) => {}
                Ok(false) => {
                    return Err(DefinitelyNotSubmitted::new(
                        CudaDeviceRuntimeError::contract(if logical_attribution {
                            "CUDA direct reusable execution lacks sealed logical attribution"
                        } else {
                            "CUDA direct reusable execution is not resident in the sealed catalog"
                        }),
                    ))
                }
                Err(error) => {
                    return Err(DefinitelyNotSubmitted::new(
                        CudaDeviceRuntimeError::contract(error.to_string()),
                    ))
                }
            }
        }
        let executable_candidates = if self.tensor_eager.is_some() && !bounded_replay {
            Vec::new()
        } else {
            match compute_path_requirement {
                DeviceComputePathRequirement::Adaptive => {
                    let eager_boundary_node_indices = reusable_execution_capture
                        .as_ref()
                        .map(DeviceReusableExecutionCapture::eager_boundary_node_indices)
                        .unwrap_or_default();
                    match cuda_executable_candidates(
                        &command_phases,
                        &commands,
                        command_node_indices.as_deref(),
                        eager_boundary_node_indices,
                    ) {
                        Ok(candidates) => candidates,
                        Err(error) => return Err(DefinitelyNotSubmitted::new(error)),
                    }
                }
                DeviceComputePathRequirement::EagerOnly
                | DeviceComputePathRequirement::ReplayedOnly
                | DeviceComputePathRequirement::ReplayedWithDeclaredEagerBoundaries => Vec::new(),
            }
        };
        let capture_allowed =
            (self.tensor_eager.is_none() || bounded_replay) && stream.state.is_quiescent();
        let mut commands = tensor_io::SubmissionGuard::new(self, stream, commands);
        if let Err(error) = stream.state.begin_submission() {
            return Err(DefinitelyNotSubmitted::new(error));
        }
        commands.arm();
        let mut replay_observation = DeviceReusableExecutionObservation::default();
        if S::ENABLED {
            for _ in &executable_candidates {
                replay_observation.observe_candidate_segment();
            }
        }
        let preparation = match stream.executable_cache.prepare_all(
            &self.context,
            &stream.stream,
            stream.blas.as_ref(),
            &commands,
            &executable_candidates,
            capture_allowed,
            facts_capture,
            timing_sink,
        ) {
            Ok(preparation) => preparation,
            Err(error) => {
                stream.state.fail();
                self.quarantine(stream, commands.take());
                panic!(
                    "CUDA submission became indeterminate while preparing reusable executables: {error}"
                );
            }
        };
        if S::ENABLED {
            for _ in 0..preparation.captured_segments() {
                replay_observation.observe_captured_segment();
            }
            for _ in 0..preparation.uploaded_segments() {
                replay_observation.observe_uploaded_segment();
            }
            for _ in 0..preparation.cache_hit_segments() {
                replay_observation.observe_cache_hit_segment();
            }
            for _ in 0..preparation.cached_rejected_segments() {
                replay_observation.observe_cached_rejected_segment();
            }
            for _ in 0..preparation.capture_rejected_segments() {
                replay_observation.observe_capture_rejection();
            }
            for _ in 0..preparation.quiescence_deferred_segments() {
                replay_observation.observe_quiescence_deferred_segment();
            }
            for _ in 0..preparation.warmup_required_segments() {
                replay_observation.observe_warmup_required_segment();
            }
            for _ in 0..preparation.amortization_deferred_segments() {
                replay_observation.observe_amortization_deferred_segment();
            }
            for _ in 0..preparation.capacity_deferred_segments() {
                replay_observation.observe_capacity_deferred_segment();
            }
            for _ in 0..preparation.outside_preparation_segments() {
                replay_observation.observe_outside_preparation_segment();
            }
            for _ in 0..preparation.evicted_segments() {
                replay_observation.observe_evicted_segment();
            }
            timing_sink.record_reusable_preparation(
                reusable_execution_capture
                    .as_ref()
                    .map(DeviceReusableExecutionCapture::program_id)
                    .or_else(|| {
                        commands.iter().find_map(|command| {
                            command
                                .reusable_execution_invocation()
                                .map(|invocation| invocation.program_id())
                        })
                    }),
                capture_allowed,
                replay_observation,
            );
        }
        if let Some(capture) = reusable_execution_capture.as_ref() {
            let command_node_indices = command_node_indices
                .as_deref()
                .expect("reusable execution capture retained node attribution");
            if let Err(error) = stream.executable_cache.register_program(
                compute_path_requirement,
                capture,
                &executable_candidates,
                &command_phases,
                command_node_indices,
                &commands,
                &preparation,
                timing_sink,
            ) {
                stream.state.fail();
                self.quarantine(stream, commands.take());
                panic!(
                    "CUDA submission became indeterminate while registering a reusable program: {error}"
                );
            }
        }
        drop(validate_stage);

        let begin_timing_stage =
            CudaSubmissionStageTimer::start(timing_sink, DeviceSubmissionStage::BeginTiming);
        let timing = match timing_mode {
            DeviceTimingMode::Off => CudaFenceTiming::NotRequested,
            DeviceTimingMode::Completion
            | DeviceTimingMode::Replay
            | DeviceTimingMode::Kernel
            | DeviceTimingMode::Verification => {
                match stream
                    .stream
                    .record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))
                {
                    Ok(start) => CudaFenceTiming::Events { start },
                    Err(_) => CudaFenceTiming::Unavailable,
                }
            }
        };
        drop(begin_timing_stage);

        let enqueue_stage =
            CudaSubmissionStageTimer::start(timing_sink, DeviceSubmissionStage::EnqueueCommands);
        let mut command_spans =
            physical_span_attribution.then(|| Vec::with_capacity(commands.len()));
        let mut replayed_segments = logical_attribution.then(Vec::new);
        // Off mode retains no per-command observation allocation. Receipts are
        // values local to this enqueue; cached executables never hold them.
        let mut observed_dependencies = native_attribution.then(|| vec![None; commands.len()]);
        let mut index = 0;
        let mut executable_candidate_index = 0;
        let mut eager_capture_cost: Option<super::vnext_replay::CudaEagerCaptureCost> = None;
        while index < commands.len() {
            if let Some(invocation) = commands[index].reusable_execution_invocation() {
                let start = command_spans.as_ref().and_then(|_| {
                    stream
                        .stream
                        .record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))
                        .ok()
                });
                let launched = stream.executable_cache.launch_program_segment(
                    &stream.stream,
                    invocation,
                    timing_mode,
                    logical_attribution,
                    facts_capture,
                    timing_sink,
                );
                let end = command_spans.as_ref().and_then(|_| {
                    stream
                        .stream
                        .record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))
                        .ok()
                });
                match launched {
                    Ok(Some(launch)) => {
                        if let Some(facts) = execution_facts.as_mut() {
                            facts.resident_replay(index, invocation.segment(), &launch);
                        }
                        if let Some(replayed_segments) = replayed_segments.as_mut() {
                            let physical_command_index = u32::try_from(index).expect(
                                "CUDA direct replay command index was validated before submission",
                            );
                            let reusable_executable_fingerprint = launch
                                .reusable_executable_fingerprint()
                                .expect("attributable CUDA replay retained its fingerprint");
                            let logical_commands = launch
                                .replayed_logical_commands()
                                .expect("attributable CUDA replay retained its logical commands");
                            let reusable_graph_node_count =
                                logical_commands.iter().try_fold(0_u64, |total, command| {
                                    total.checked_add(command.reusable_graph_node_count())
                                });
                            let Some(reusable_graph_node_count) = reusable_graph_node_count else {
                                stream.state.fail();
                                self.quarantine(stream, commands.take());
                                panic!(
                                    "CUDA submission became indeterminate because replay graph attribution overflowed u64"
                                );
                            };
                            let replayed = DeviceReplayedSegmentAttribution::new(
                                physical_command_index,
                                invocation.program_id().clone(),
                                invocation.segment().clone(),
                                reusable_executable_fingerprint.to_string(),
                                logical_commands.as_ref().to_vec(),
                            );
                            let Some(replayed) = replayed else {
                                stream.state.fail();
                                self.quarantine(stream, commands.take());
                                panic!(
                                    "CUDA submission became indeterminate because sealed replay attribution drifted"
                                );
                            };
                            execution_paths
                                .as_mut()
                                .expect("logical CUDA attribution retained execution paths")
                                [index] = DeviceExecutionPath::Replayed;
                            reusable_graph_node_counts
                                .as_mut()
                                .expect("logical CUDA attribution retained graph counts")[index] =
                                Some(reusable_graph_node_count);
                            replayed_segments.push(replayed);
                        }
                        if let Some(command_spans) = command_spans.as_mut() {
                            command_spans.push(
                                CudaExecutionSpanEventTiming::new(
                                    index,
                                    index + 1,
                                    DeviceExecutionSpanKind::ReusableExecutable,
                                    DeviceExecutionIntervalKind::Compute,
                                    "cuda direct reusable executable",
                                    launch.reusable_executable_fingerprint(),
                                    start.zip(end),
                                )
                                .expect("CUDA direct replay index was validated as u32"),
                            );
                        }
                        if S::ENABLED {
                            replay_observation.observe_replayed_segment(
                                invocation.segment().logical_command_count() as usize,
                            );
                        }
                        index += 1;
                        continue;
                    }
                    Ok(None) => {
                        stream.state.fail();
                        self.quarantine(stream, commands.take());
                        panic!("CUDA reusable execution disappeared after pre-submit validation");
                    }
                    Err(error) => {
                        stream.state.fail();
                        self.quarantine(stream, commands.take());
                        panic!(
                            "CUDA submission became indeterminate while launching a reusable program: {error}"
                        );
                    }
                }
            }
            while executable_candidates
                .get(executable_candidate_index)
                .is_some_and(|candidate| candidate.start() < index)
            {
                executable_candidate_index += 1;
            }
            let replay_candidate = executable_candidates
                .get(executable_candidate_index)
                .filter(|candidate| candidate.start() == index);
            let replayed = match replay_candidate {
                Some(candidate)
                    if physical_span_attribution && stream.executable_cache.contains(candidate) =>
                {
                    let start = command_spans.as_ref().and_then(|_| {
                        stream
                            .stream
                            .record_event(Some(
                                cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT,
                            ))
                            .ok()
                    });
                    let launched = stream.executable_cache.launch(
                        &stream.stream,
                        candidate,
                        timing_mode,
                        facts_capture,
                        timing_sink,
                    );
                    let end = command_spans.as_ref().and_then(|_| {
                        stream
                            .stream
                            .record_event(Some(
                                cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT,
                            ))
                            .ok()
                    });
                    match launched {
                        Ok(Some(launch)) => Some(Ok((
                            candidate.end(),
                            start.zip(end),
                            launch.reusable_executable_fingerprint(),
                            launch.reusable_graph_node_counts(),
                            launch,
                        ))),
                        Ok(None) => None,
                        Err(error) => Some(Err(error)),
                    }
                }
                Some(candidate) if !physical_span_attribution => {
                    match stream.executable_cache.launch(
                        &stream.stream,
                        candidate,
                        timing_mode,
                        facts_capture,
                        timing_sink,
                    ) {
                        Ok(Some(launch)) => Some(Ok((candidate.end(), None, None, None, launch))),
                        Ok(None) => None,
                        Err(error) => Some(Err(error)),
                    }
                }
                Some(_) | None => None,
            };
            match replayed {
                Some(Ok((
                    segment_end,
                    events,
                    reusable_executable_fingerprint,
                    graph_node_counts,
                    launch,
                ))) => {
                    if let Some(facts) = execution_facts.as_mut() {
                        facts.adaptive_replay(index, segment_end, &launch);
                    }
                    if let Some(execution_paths) = execution_paths.as_mut() {
                        execution_paths[index..segment_end].fill(DeviceExecutionPath::Replayed);
                    }
                    if let (Some(target), Some(observed)) =
                        (reusable_graph_node_counts.as_mut(), graph_node_counts)
                    {
                        debug_assert_eq!(observed.len(), segment_end - index);
                        for (target, observed) in target[index..segment_end]
                            .iter_mut()
                            .zip(observed.iter().copied())
                        {
                            *target = Some(u64::from(observed));
                        }
                    }
                    if let Some(command_spans) = command_spans.as_mut() {
                        command_spans.push(
                            CudaExecutionSpanEventTiming::new(
                                index,
                                segment_end,
                                DeviceExecutionSpanKind::ReusableExecutable,
                                DeviceExecutionIntervalKind::Compute,
                                "cuda reusable executable",
                                reusable_executable_fingerprint,
                                events,
                            )
                            .expect("CUDA replay range was validated as u32"),
                        );
                    }
                    if S::ENABLED {
                        replay_observation.observe_replayed_segment(segment_end - index);
                    }
                    index = segment_end;
                    continue;
                }
                Some(Err(error)) => {
                    stream.state.fail();
                    self.quarantine(stream, commands.take());
                    panic!(
                        "CUDA submission became indeterminate while launching a reusable executable: {error}"
                    );
                }
                None => {}
            }
            if let Some(candidate) = replay_candidate {
                debug_assert!(eager_capture_cost.is_none());
                eager_capture_cost = stream.executable_cache.begin_eager_cost(candidate);
            }
            let command_start = command_spans.as_ref().and_then(|_| {
                stream
                    .stream
                    .record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))
                    .ok()
            });
            let work = match enqueue_timing::measure(
                timing_sink,
                DeviceEnqueueStage::EagerCommand,
                false,
                || {
                    catch_unwind(AssertUnwindSafe(|| {
                        stream.enqueue_command(&commands[index])
                    }))
                },
            ) {
                Ok(Ok(work)) => work,
                Ok(Err(error)) => {
                    stream.state.fail();
                    self.quarantine(stream, commands.take());
                    panic!(
                        "CUDA submission became indeterminate while enqueueing its batch: {error}"
                    );
                }
                Err(payload) => {
                    stream.state.fail();
                    self.quarantine(stream, commands.take());
                    resume_unwind(payload);
                }
            };
            if let (Some(observed), CudaEnqueuedWork::Dependency(work)) =
                (observed_dependencies.as_mut(), work)
            {
                observed[index] = Some(work);
            }
            if command_phases[index] == DeviceCommandPhase::Compute {
                if let Some(facts) = execution_facts.as_mut() {
                    facts.eager(index, &commands[index]);
                }
            }
            if let Some(command_spans) = command_spans.as_mut() {
                let command_end = stream
                    .stream
                    .record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))
                    .ok();
                let command = &commands[index];
                let interval_kind = command.interval_kind(work);
                command_spans.push(
                    CudaExecutionSpanEventTiming::new(
                        index,
                        index + 1,
                        DeviceExecutionSpanKind::EagerCommand,
                        interval_kind,
                        command.operation,
                        None,
                        command_start.zip(command_end),
                    )
                    .expect("CUDA eager command index was validated as u32"),
                );
            }
            if S::ENABLED {
                replay_observation.observe_eager_command();
            }
            index += 1;
            if eager_capture_cost
                .as_ref()
                .is_some_and(|observation| observation.end() == index)
            {
                stream
                    .executable_cache
                    .finish_eager_cost(eager_capture_cost.take().expect("observed segment end"));
            }
        }
        // Snapshot non-aliasing typed binding statuses after all eager or
        // replayed computation and before the fence. The prelude commands own
        // both their source regions and pinned host destinations until terminal.
        let numerical_snapshot = enqueue_timing::measure(
            timing_sink,
            DeviceEnqueueStage::DeferredSnapshotReadback,
            false,
            || {
                commands
                    .iter()
                    .flat_map(|command| &command.completion_checks)
                    .filter(|check| check.deferred)
                    .try_for_each(|check| check.enqueue(&stream.stream))
            },
        );
        if let Err(error) = numerical_snapshot {
            stream.state.fail();
            self.quarantine(stream, commands.take());
            panic!(
                "CUDA submission became indeterminate while snapshotting numerical status: {error}"
            );
        }
        // This fresh host destination is deliberately outside every captured
        // segment and its logical attribution. Keep all tail owners through
        // the original fence, or through quarantine after any partial enqueue.
        if let Some(tail) = terminal_readback.as_ref() {
            if let Err(error) = stream.enqueue_command(tail) {
                commands.push(terminal_readback.take().expect("present terminal tail"));
                stream.state.fail();
                self.quarantine(stream, commands.take());
                panic!(
                    "CUDA submission became indeterminate while copying terminal outputs: {error}"
                );
            }
        }
        drop(enqueue_stage);
        if S::ENABLED {
            timing_sink.record_reusable_execution(replay_observation);
        }
        let attribution = match command_node_indices
            .as_ref()
            .zip(execution_paths.as_ref())
            .map(|(command_node_indices, execution_paths)| {
                cuda_submission_attribution(
                    &command_phases,
                    command_node_indices,
                    &commands,
                    execution_paths,
                    reusable_graph_node_counts.as_deref(),
                    replayed_segments.unwrap_or_default(),
                    observed_dependencies.as_deref(),
                )
            }) {
            None => None,
            Some(Ok(attribution)) => Some(attribution),
            Some(Err(error)) => {
                if let Some(tail) = terminal_readback.take() {
                    commands.push(tail);
                }
                stream.state.fail();
                self.quarantine(stream, commands.take());
                panic!(
                    "CUDA submission became indeterminate while binding native attribution: {error}"
                );
            }
        };
        let command_timing = match timing_mode {
            DeviceTimingMode::Off | DeviceTimingMode::Completion => {
                CudaFenceCommandTiming::NotRequested
            }
            DeviceTimingMode::Replay
            | DeviceTimingMode::Kernel
            | DeviceTimingMode::Verification => command_spans.map_or(
                CudaFenceCommandTiming::Unavailable(
                    DeviceTimingUnavailableReason::BackendMeasurementFailed,
                ),
                |spans| CudaFenceCommandTiming::Spans {
                    command_count,
                    spans,
                },
            ),
        };
        if let Some(tail) = terminal_readback.take() {
            commands.push(tail);
        }

        let fence_stage = CudaSubmissionStageTimer::start(
            timing_sink,
            DeviceSubmissionStage::RecordFenceAndAccount,
        );
        let fence_flags = match timing_mode {
            DeviceTimingMode::Off => None,
            DeviceTimingMode::Completion
            | DeviceTimingMode::Replay
            | DeviceTimingMode::Kernel
            | DeviceTimingMode::Verification => {
                Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)
            }
        };
        let event = match stream.stream.record_event(fence_flags) {
            Ok(event) => event,
            Err(error) => {
                stream.state.fail();
                self.quarantine(stream, commands.take());
                panic!("CUDA submission became indeterminate while recording its fence: {error:?}");
            }
        };
        if let Err(error) = stream.state.submission_recorded() {
            stream.state.fail();
            self.quarantine(stream, commands.take());
            panic!("CUDA submission became indeterminate while accounting its fence: {error}");
        }
        let fence = CudaDeviceFence {
            event,
            timing,
            command_timing,
            attribution,
            execution_facts: execution_facts
                .map(execution_facts::CudaSubmissionComputeFacts::finish),
            stream_state: Arc::clone(&stream.state),
            terminal_accounted: AtomicBool::new(false),
            _stream: Arc::clone(&stream.stream),
            _blas: stream.blas.clone(),
            _commands: commands.take(),
        };
        drop(fence_stage);
        Ok(fence)
    }

    fn submission_attribution(&self, fence: &Self::Fence) -> Option<DeviceSubmissionAttribution> {
        fence.attribution.clone()
    }

    fn submission_execution_facts(
        &self,
        fence: &Self::Fence,
    ) -> Result<Option<DeviceSubmissionExecutionFacts>, Self::Error> {
        Ok(fence.execution_facts.clone())
    }

    fn query_fence(&self, fence: &Self::Fence) -> FenceQuery<Self::Error> {
        if let Err(error) = fence.event.context().bind_to_thread() {
            fence.stream_state.fail();
            return FenceQuery::Indeterminate(CudaDeviceRuntimeError::driver(
                "fence context binding",
                error,
            ));
        }
        match unsafe { cudarc::driver::result::event::query(fence.event.cu_event()) } {
            Ok(()) => {
                fence.mark_terminal();
                FenceQuery::Terminal(fence.terminal_receipt(fence.numerical_terminal()))
            }
            Err(error) if error.0 == cudarc::driver::sys::CUresult::CUDA_ERROR_NOT_READY => {
                FenceQuery::Pending
            }
            Err(error) => {
                fence.stream_state.fail();
                FenceQuery::Indeterminate(CudaDeviceRuntimeError::driver("fence query", error))
            }
        }
    }

    fn wait_fence(
        &self,
        fence: &Self::Fence,
    ) -> Result<DeviceTerminalReceipt<Self::Error>, FenceIndeterminate<Self::Error>> {
        match fence.event.synchronize() {
            Ok(()) => {
                fence.mark_terminal();
                Ok(fence.terminal_receipt(fence.numerical_terminal()))
            }
            Err(error) => {
                fence.stream_state.fail();
                Err(FenceIndeterminate::new(CudaDeviceRuntimeError::driver(
                    "fence wait",
                    error,
                )))
            }
        }
    }

    fn synchronize(&self, stream: &mut Self::Stream) -> Result<(), Self::Error> {
        self.validate_stream(stream)?;
        match stream.stream.synchronize() {
            Ok(()) => {
                self.release_quarantine(stream.id);
                stream.state.synchronized();
                Ok(())
            }
            Err(error) => {
                stream.state.fail();
                Err(CudaDeviceRuntimeError::driver(
                    "stream synchronization",
                    error,
                ))
            }
        }
    }

    fn prepare_terminal_u32_readbacks(
        &self,
        stream: &mut Self::Stream,
        request: ferrum_runtime::DeviceScalarU32ReadbackBatch<'_, Self::Buffer>,
    ) -> Result<Option<ferrum_runtime::DevicePreparedTerminalReadback<Self::Command>>, Self::Error>
    {
        terminal_readback::prepare(self, stream, request)
    }

    fn finish_terminal_u32_readbacks(
        &self,
        payload: Arc<dyn std::any::Any + Send + Sync>,
    ) -> Option<Result<Vec<u32>, Self::Error>> {
        Some(terminal_readback::finish(self, payload))
    }

    fn readback(
        &self,
        stream: &mut Self::Stream,
        source: &Self::Buffer,
        region: CopyRegion,
        output_layout: HostTransferLayout,
    ) -> Result<Vec<u8>, Self::Error> {
        if self.tensor_eager.is_some() {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA tensor eager readback requires accounted output storage",
            ));
        }
        self.validate_stream(stream)?;
        self.validate_buffer(source)?;
        if output_layout.element_type() != source.descriptor.element_type {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA readback layout differs from source element type",
            ));
        }
        let output_bytes = output_layout
            .byte_len()
            .map_err(|error| CudaDeviceRuntimeError::contract(error.to_string()))?;
        let source_end = checked_end(
            region.source_offset_bytes(),
            region.length_bytes(),
            source.descriptor.size_bytes,
            "CUDA readback source",
        )?;
        let output_end = checked_end(
            region.destination_offset_bytes(),
            region.length_bytes(),
            output_bytes,
            "CUDA readback output",
        )?;
        self.synchronize(stream)?;
        let source_region = source.region(region.source_offset_bytes()..source_end)?;
        let mut output = vec![0_u8; checked_usize(output_bytes, "CUDA readback output")?];
        let output_start = checked_usize(
            region.destination_offset_bytes(),
            "CUDA readback output offset",
        )?;
        let output_end = checked_usize(output_end, "CUDA readback output end")?;
        unsafe {
            cudarc::driver::result::memcpy_dtoh_sync(
                &mut output[output_start..output_end],
                source_region.device_ptr,
            )
        }
        .map_err(|error| CudaDeviceRuntimeError::driver("host readback", error))?;
        Ok(output)
    }

    fn readback_managed_into(
        &self,
        stream: &mut Self::Stream,
        source: &Self::Buffer,
        region: CopyRegion,
        layout: HostTransferLayout,
        destination: &mut ManagedHostBuffer,
    ) -> Result<bool, Self::Error> {
        if self.tensor_eager.is_none() {
            return Ok(false);
        }
        self.validate_stream(stream)?;
        self.validate_buffer(source)?;
        if layout.element_type() != source.descriptor.element_type
            || !matches!(
                destination.class(),
                ferrum_runtime::HostMemoryClass::Output
                    | ferrum_runtime::HostMemoryClass::InputPreprocess
            )
        {
            return Err(CudaDeviceRuntimeError::contract(
                "managed CUDA readback dtype or host class differs",
            ));
        }
        let (source_range, destination_range) = tensor_io::transfer_range(
            layout,
            source.descriptor.size_bytes,
            destination.len() as u64,
            region,
        )?;
        let source_region = source.region(source_range.start as u64..source_range.end as u64)?;
        self.synchronize(stream)?;
        // Synchronous D2H never stores a borrowed host destination. On failure,
        // Core discards the entire output, including any partially written bytes.
        unsafe {
            cudarc::driver::result::memcpy_dtoh_sync(
                &mut destination.as_mut()[destination_range],
                source_region.device_ptr,
            )
        }
        .map_err(|error| CudaDeviceRuntimeError::driver("managed host readback", error))?;
        Ok(true)
    }

    fn describe_error(&self, error: &Self::Error) -> Result<DeviceErrorReport, VNextError> {
        let (code, retryable) = match error {
            CudaDeviceRuntimeError::Capacity(VNextError::DeviceCapacityUnavailable(_)) => {
                ("cuda_device_capacity_unavailable", true)
            }
            CudaDeviceRuntimeError::Capacity(_) => ("cuda_device_capacity_contract", false),
            CudaDeviceRuntimeError::Blas { source, .. }
                if source.0 == cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_ALLOC_FAILED =>
            {
                ("cuda_blas_allocation_failed", true)
            }
            CudaDeviceRuntimeError::Blas { .. } => ("cuda_blas_error", false),
            _ => match error.driver_code() {
                Some(cudarc::driver::sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY) => {
                    ("cuda_out_of_memory", true)
                }
                Some(code) => (
                    match code {
                        cudarc::driver::sys::CUresult::CUDA_ERROR_NOT_READY => "cuda_not_ready",
                        cudarc::driver::sys::CUresult::CUDA_ERROR_INVALID_CONTEXT => {
                            "cuda_invalid_context"
                        }
                        cudarc::driver::sys::CUresult::CUDA_ERROR_ILLEGAL_ADDRESS => {
                            "cuda_illegal_address"
                        }
                        _ => "cuda_driver_error",
                    },
                    false,
                ),
                None => ("cuda_runtime_contract", false),
            },
        };
        DeviceErrorReport::new(code, error.to_string(), retryable)
    }
}

#[cfg(test)]
mod on_demand_tests;

#[cfg(test)]
mod terminal_packet_tests;

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "vllm-marlin")]
    use crate::marlin_repack::repack_gptq_to_marlin;
    #[cfg(feature = "vllm-marlin")]
    use crate::mxfp4_marlin_materializer::{
        prepare_mxfp4_expert_scales_for_marlin, transpose_mxfp4_expert_blocks_to_gptq_words,
    };
    #[cfg(feature = "vllm-marlin")]
    use cudarc::driver::DevicePtrMut;
    use ferrum_runtime::DeviceCommandPhase;

    #[test]
    #[ignore = "requires an actual CUDA device"]
    fn numerical_status_snapshot_survives_eager_scratch_reuse_and_keeps_stream_usable() {
        let runtime = CudaDeviceRuntime::new(
            crate::backend::cuda::vnext_ops::cuda_vnext_runtime_config(
                0,
                DeviceId::new("device.test.numerical-status").unwrap(),
                AttentionExecutionPolicy::Portable,
            )
            .unwrap(),
        )
        .unwrap();
        let stream = runtime.create_stream().unwrap();
        let base = stream.stream.alloc_zeros::<u8>(4).unwrap();
        let pointer = base.device_ptr(&stream.stream).0;
        let region = CudaBufferRegion {
            _allocation: Arc::new(CudaAllocation {
                _base: Some(base),
                idle_allocation_return: None,
                aligned_ptr: pointer,
                requested_bytes: 4,
                _tensor_owner: None,
            }),
            _core_retention: None,
            reusable_address_scope: None,
            runtime_instance: runtime.runtime_instance,
            device_ptr: pointer,
            length_bytes: 4,
            element_type: ElementType::U8,
        };
        for should_fail in [true, false] {
            let command = CudaDeviceCommand::operation(
                "test.numerical_status",
                vec![region.clone()],
                move |stream, regions| {
                    unsafe {
                        cudarc::driver::result::memset_d8_async(
                            regions[0].device_ptr,
                            if should_fail { 0xff } else { 0 },
                            4,
                            stream.cu_stream(),
                        )
                    }
                    .map_err(|error| CudaDeviceRuntimeError::driver("test status write", error))
                },
            )
            .unwrap()
            .with_numerical_status(region.clone(), vec![0], 1 << 31, false)
            .unwrap();
            stream.state.begin_submission().unwrap();
            stream.enqueue_command(&command).unwrap();
            // A following operation overwrites the entire scratch word. Its
            // value must not erase the earlier operation's failure snapshot.
            unsafe {
                cudarc::driver::result::memset_d8_async(pointer, 0, 4, stream.stream.cu_stream())
            }
            .unwrap();
            let event = stream.stream.record_event(None).unwrap();
            stream.state.submission_recorded().unwrap();
            let fence = CudaDeviceFence {
                event,
                timing: CudaFenceTiming::NotRequested,
                command_timing: CudaFenceCommandTiming::NotRequested,
                attribution: None,
                execution_facts: None,
                stream_state: stream.state.clone(),
                terminal_accounted: AtomicBool::new(false),
                _stream: stream.stream.clone(),
                _blas: stream.blas.clone(),
                _commands: vec![command],
            };
            fence.event.synchronize().unwrap();
            assert_eq!(fence.numerical_terminal().is_succeeded(), !should_fail);
            assert!(matches!(
                runtime.query_fence(&fence),
                FenceQuery::Terminal(_)
            ));
            assert!(!stream.state.failed.load(Ordering::Acquire));
        }
    }

    fn program_binding_write(offset: u64, payload: Vec<u8>) -> CudaProgramBindingWrite {
        CudaProgramBindingWrite::new(offset, payload.into_boxed_slice()).unwrap()
    }

    #[test]
    fn uniform_live_prefixes_coalesce_without_rewriting_capacity_or_slot_gaps() {
        // Two active causal rows plus a dense GDN slot, with an unused-capacity
        // gap before that slot. The gap is not part of either upload strategy.
        let sparse = vec![
            program_binding_write(16, vec![1; 32]),
            program_binding_write(80, vec![2; 40]),
            program_binding_write(192, vec![3; 16]),
        ];
        let mut complete = vec![
            program_binding_write(16, vec![1; 32]),
            program_binding_write(80, vec![2; 40]),
        ];
        CudaProgramBindingWrite::uniform_live_prefix(&mut complete, 64).unwrap();
        complete.push(program_binding_write(192, vec![3; 16]));
        assert_eq!(
            complete
                .iter()
                .map(|write| write.live_payload_bytes)
                .sum::<u64>(),
            88
        );
        let sparse = coalesce_program_binding_transfers(sparse, 256).unwrap();
        let complete = coalesce_program_binding_transfers(complete, 256).unwrap();
        assert_eq!(sparse.len(), 3);
        assert_eq!(complete.len(), 2);
        assert_eq!(complete[0].destination_offset_bytes, 16);
        assert_eq!(complete[0].row_count, 2);
        assert_eq!(complete[0].row_bytes, 40);
        assert_eq!(complete[0].payload.len(), 80);
        let mut actual = vec![0xa5; 256];
        for transfer in complete {
            for row in 0..transfer.row_count {
                let offset = usize::try_from(transfer.destination_offset_bytes).unwrap()
                    + row * usize::try_from(transfer.destination_stride_bytes).unwrap();
                actual[offset..offset + transfer.row_bytes].copy_from_slice(
                    &transfer.payload[row * transfer.row_bytes..(row + 1) * transfer.row_bytes],
                );
            }
        }
        assert!(actual[..16].iter().all(|&byte| byte == 0xa5));
        assert_eq!(&actual[16..48], &[1; 32]);
        assert!(actual[48..56].iter().all(|&byte| byte == 0));
        assert!(actual[56..80].iter().all(|&byte| byte == 0xa5));
        assert_eq!(&actual[80..120], &[2; 40]);
        assert!(actual[120..192].iter().all(|&byte| byte == 0xa5));
        assert_eq!(&actual[192..208], &[3; 16]);
        assert!(actual[208..].iter().all(|&byte| byte == 0xa5));
    }

    #[test]
    #[ignore = "requires an sm89 CUDA host and the vLLM Marlin repack artifact"]
    #[cfg(feature = "vllm-marlin")]
    fn gpt_oss_mxfp4_runtime_materializer_two_expert_padding_matches_cpu_layout() {
        const EXPERTS: usize = 2;
        const N: usize = 2880;
        const LOGICAL_K: usize = 2880;
        const PHYSICAL_K: usize = 2944;

        let logical_packed = N * LOGICAL_K / 2;
        let physical_packed = N * PHYSICAL_K / 2;
        let logical_scales = N * LOGICAL_K / 32;
        let physical_scales = N * PHYSICAL_K / 32;
        let blocks = (0..EXPERTS * logical_packed)
            .map(|index| ((index * 13 + index / logical_packed * 97) & 0xff) as u8)
            .collect::<Vec<_>>();
        let scales = (0..EXPERTS * logical_scales)
            .map(|index| 119 + ((index * 3 + index / logical_scales * 11) % 17) as u8)
            .collect::<Vec<_>>();

        let context = CudaContext::new(0).unwrap();
        let stream = context.default_stream();
        let functions = Mxfp4MarlinPrepareFunctions::load(&context).unwrap();
        let mut packed_device: CudaSlice<u8> =
            stream.alloc_zeros(EXPERTS * physical_packed).unwrap();
        let mut scales_device: CudaSlice<u8> =
            stream.alloc_zeros(EXPERTS * physical_scales).unwrap();
        let mut scratch_device: CudaSlice<u8> = stream.alloc_zeros(physical_packed).unwrap();
        let n = N as i32;
        let logical_k = LOGICAL_K as i32;
        let physical_k = PHYSICAL_K as i32;
        {
            let (packed, _packed_guard) = packed_device.device_ptr_mut(&stream);
            let (prepared_scales, _scales_guard) = scales_device.device_ptr_mut(&stream);
            let (scratch, _scratch_guard) = scratch_device.device_ptr_mut(&stream);
            for expert in 0..EXPERTS {
                let expert_packed = packed + (expert * physical_packed) as u64;
                let expert_scales = prepared_scales + (expert * physical_scales) as u64;
                unsafe {
                    cudarc::driver::result::memcpy_htod_async(
                        expert_packed,
                        &blocks[expert * logical_packed..(expert + 1) * logical_packed],
                        stream.cu_stream(),
                    )
                }
                .unwrap();
                let mut transpose = stream.launch_builder(&functions.blocks_to_gptq_words);
                transpose.arg(&expert_packed);
                transpose.arg(&scratch);
                transpose.arg(&n);
                transpose.arg(&logical_k);
                transpose.arg(&physical_k);
                unsafe {
                    transpose.launch(LaunchConfig {
                        grid_dim: (((physical_packed / 4) as u32).div_ceil(256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .unwrap();
                unsafe {
                    crate::backend::cuda::vllm_marlin::vllm_gptq_marlin_repack_raw(
                        &stream,
                        scratch,
                        expert_packed,
                        physical_k,
                        n,
                    )
                }
                .unwrap();
                unsafe {
                    cudarc::driver::result::memcpy_htod_async(
                        scratch,
                        &scales[expert * logical_scales..(expert + 1) * logical_scales],
                        stream.cu_stream(),
                    )
                }
                .unwrap();
                let mut prepare = stream.launch_builder(&functions.scales_to_marlin);
                prepare.arg(&scratch);
                prepare.arg(&expert_scales);
                prepare.arg(&n);
                prepare.arg(&logical_k);
                prepare.arg(&physical_k);
                unsafe {
                    prepare.launch(LaunchConfig {
                        grid_dim: ((physical_scales as u32).div_ceil(256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .unwrap();
            }
            stream.synchronize().unwrap();
        }

        let actual_packed = stream.clone_dtoh(&packed_device).unwrap();
        let actual_scales = stream.clone_dtoh(&scales_device).unwrap();
        for expert in 0..EXPERTS {
            let mut padded_blocks = vec![0_u8; physical_packed];
            let mut padded_scales = vec![0_u8; physical_scales];
            for row in 0..N {
                padded_blocks[row * PHYSICAL_K / 2..row * PHYSICAL_K / 2 + LOGICAL_K / 2]
                    .copy_from_slice(
                        &blocks[expert * logical_packed + row * LOGICAL_K / 2
                            ..expert * logical_packed + (row + 1) * LOGICAL_K / 2],
                    );
                padded_scales[row * PHYSICAL_K / 32..row * PHYSICAL_K / 32 + LOGICAL_K / 32]
                    .copy_from_slice(
                        &scales[expert * logical_scales + row * LOGICAL_K / 32
                            ..expert * logical_scales + (row + 1) * LOGICAL_K / 32],
                    );
            }
            let words =
                transpose_mxfp4_expert_blocks_to_gptq_words(&padded_blocks, N, PHYSICAL_K).unwrap();
            let expected_packed = repack_gptq_to_marlin(&words, PHYSICAL_K, N)
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect::<Vec<_>>();
            let expected_scales =
                prepare_mxfp4_expert_scales_for_marlin(&padded_scales, N, PHYSICAL_K).unwrap();
            assert_eq!(
                &actual_packed[expert * physical_packed..(expert + 1) * physical_packed],
                expected_packed.as_slice()
            );
            assert_eq!(
                &actual_scales[expert * physical_scales..(expert + 1) * physical_scales],
                expected_scales.as_slice()
            );
        }
    }

    #[test]
    fn sparse_program_binding_transfers_preserve_live_bytes_and_destination_offsets() {
        let transfers = coalesce_program_binding_transfers(
            vec![
                program_binding_write(16, vec![9, 10]),
                program_binding_write(2, vec![3]),
                program_binding_write(0, vec![1, 2]),
            ],
            32,
        )
        .unwrap();

        assert_eq!(transfers.len(), 2);
        assert_eq!(transfers[0].destination_offset_bytes, 0);
        assert_eq!(transfers[0].destination_stride_bytes, 3);
        assert_eq!(transfers[0].row_bytes, 3);
        assert_eq!(transfers[0].row_count, 1);
        assert_eq!(transfers[0].payload.as_ref(), &[1, 2, 3]);
        assert_eq!(transfers[1].destination_offset_bytes, 16);
        assert_eq!(transfers[1].payload.as_ref(), &[9, 10]);
        assert_eq!(
            transfers
                .iter()
                .map(|transfer| transfer.payload.len())
                .sum::<usize>(),
            5,
            "sparse planning must not materialize the unwritten arena gap",
        );
    }

    #[test]
    fn sparse_program_binding_transfers_reject_overlap_and_arena_overflow() {
        let overlap = coalesce_program_binding_transfers(
            vec![
                program_binding_write(0, vec![1, 2, 3, 4]),
                program_binding_write(3, vec![5, 6]),
            ],
            8,
        );
        assert!(matches!(overlap, Err(CudaDeviceRuntimeError::Contract(_))));

        let overflow =
            coalesce_program_binding_transfers(vec![program_binding_write(7, vec![1, 2])], 8);
        assert!(matches!(overflow, Err(CudaDeviceRuntimeError::Contract(_))));
    }

    #[test]
    fn sparse_program_binding_transfers_pack_thirty_two_fixed_stride_rows() {
        let row_bytes = 80_usize;
        let stride = 131_088_u64;
        let writes = (0_u8..32)
            .map(|row| program_binding_write(128 + u64::from(row) * stride, vec![row; row_bytes]))
            .collect();
        let transfers = coalesce_program_binding_transfers(writes, 5_000_000).unwrap();

        assert_eq!(transfers.len(), 1);
        let transfer = &transfers[0];
        assert_eq!(transfer.destination_offset_bytes, 128);
        assert_eq!(transfer.destination_stride_bytes, stride);
        assert_eq!(transfer.row_bytes, row_bytes);
        assert_eq!(transfer.row_count, 32);
        assert_eq!(transfer.payload.len(), 32 * row_bytes);
        for row in 0_u8..32 {
            let start = usize::from(row) * row_bytes;
            assert!(transfer.payload[start..start + row_bytes]
                .iter()
                .all(|byte| *byte == row));
        }
    }

    #[test]
    fn sparse_program_binding_transfers_split_when_row_length_changes() {
        let transfers = coalesce_program_binding_transfers(
            vec![
                program_binding_write(0, vec![1; 8]),
                program_binding_write(64, vec![2; 8]),
                program_binding_write(128, vec![3; 16]),
                program_binding_write(256, vec![4; 16]),
                program_binding_write(384, vec![5; 8]),
            ],
            512,
        )
        .unwrap();

        assert_eq!(transfers.len(), 3);
        assert_eq!(
            transfers
                .iter()
                .map(|transfer| (transfer.row_bytes, transfer.row_count))
                .collect::<Vec<_>>(),
            vec![(8, 2), (16, 2), (8, 1)],
        );
        assert_eq!(
            transfers
                .iter()
                .map(|transfer| transfer.destination_stride_bytes)
                .collect::<Vec<_>>(),
            vec![64, 128, 8],
        );
    }

    #[test]
    fn sparse_program_binding_transfers_join_interleaved_equal_width_rows() {
        let transfers = coalesce_program_binding_transfers(
            vec![
                program_binding_write(0, vec![1; 2]),
                program_binding_write(2, vec![2; 2]),
                program_binding_write(16, vec![3; 8]),
                program_binding_write(64, vec![4; 1]),
                program_binding_write(65, vec![5; 3]),
                program_binding_write(80, vec![6; 8]),
                program_binding_write(128, vec![7; 4]),
                program_binding_write(144, vec![8; 8]),
            ],
            152,
        )
        .unwrap();
        assert_eq!(transfers.len(), 2);
        assert_eq!(transfers[0].destination_offset_bytes, 0);
        assert_eq!(transfers[0].destination_stride_bytes, 64);
        assert_eq!(transfers[0].row_bytes, 4);
        assert_eq!(transfers[0].row_count, 3);
        assert_eq!(
            transfers[0].payload.as_ref(),
            &[1, 1, 2, 2, 4, 5, 5, 5, 7, 7, 7, 7]
        );
        assert_eq!(transfers[1].destination_offset_bytes, 16);
        assert_eq!(transfers[1].destination_stride_bytes, 64);
        assert_eq!(transfers[1].row_bytes, 8);
        assert_eq!(transfers[1].row_count, 3);
        assert_eq!(
            transfers[1].payload.as_ref(),
            [vec![3; 8], vec![6; 8], vec![8; 8]].concat()
        );
    }

    #[test]
    fn uniform_live_prefix_qwen_layout_limits_uploads_to_current_batch() {
        const PARTICIPANTS: u64 = 32;
        const LOGICAL_CAUSAL_ROW: u64 = 24 + 262_144 / 16 * 8;
        let recurrent_slot = PARTICIPANTS * 16;
        let group_capacity = 3 * recurrent_slot + PARTICIPANTS * LOGICAL_CAUSAL_ROW;
        let arena_size = 16 * group_capacity;
        let make_writes = |uniform: bool| {
            let mut writes = Vec::new();
            for group in 0..16 {
                let base = group * group_capacity;
                for recurrent in 0..3 {
                    for participant in 0..PARTICIPANTS {
                        writes.push(program_binding_write(
                            base + recurrent * recurrent_slot + participant * 16,
                            vec![1; 16],
                        ));
                    }
                }
                let mut causal = (0..PARTICIPANTS)
                    .map(|participant| {
                        program_binding_write(
                            base + 3 * recurrent_slot + participant * LOGICAL_CAUSAL_ROW,
                            vec![2; (24 + (participant + 1) * 8) as usize],
                        )
                    })
                    .collect::<Vec<_>>();
                if uniform {
                    CudaProgramBindingWrite::uniform_live_prefix(&mut causal, LOGICAL_CAUSAL_ROW)
                        .unwrap();
                }
                writes.extend(causal);
            }
            writes
        };
        let sparse = make_writes(false);
        let uniform = make_writes(true);
        let live = |writes: &[CudaProgramBindingWrite]| {
            writes
                .iter()
                .map(|write| write.live_payload_bytes)
                .sum::<u64>()
        };
        assert_eq!(live(&sparse), live(&uniform));
        let expected_upload = 48 * PARTICIPANTS * 16 + 16 * PARTICIPANTS * (24 + PARTICIPANTS * 8);
        let mut expected = std::collections::BTreeMap::new();
        for write in &uniform {
            for (index, byte) in write.payload.iter().enumerate() {
                assert!(expected
                    .insert(write.destination_offset_bytes + index as u64, *byte)
                    .is_none());
            }
        }
        let sparse = coalesce_program_binding_transfers(sparse, arena_size).unwrap();
        let uniform = coalesce_program_binding_transfers(uniform, arena_size).unwrap();
        assert_eq!(sparse.len(), 32);
        assert_eq!(uniform.len(), 17);
        assert_eq!(
            uniform
                .iter()
                .map(|transfer| transfer.payload.len() as u64)
                .sum::<u64>(),
            expected_upload
        );
        assert!(expected_upload < arena_size);
        let mut actual = std::collections::BTreeMap::new();
        for transfer in &uniform {
            for row in 0..transfer.row_count {
                let offset = transfer.destination_offset_bytes
                    + row as u64 * transfer.destination_stride_bytes;
                for byte in 0..transfer.row_bytes {
                    assert!(actual
                        .insert(
                            offset + byte as u64,
                            transfer.payload[row * transfer.row_bytes + byte]
                        )
                        .is_none());
                }
            }
        }
        assert_eq!(
            actual, expected,
            "all and only authorized live prefixes were copied"
        );
        eprintln!("uniform_live_prefix_layout sparse_calls={} uniform_calls={} sparse_bytes={} uniform_bytes={} arena_bytes={}", sparse.len(), uniform.len(), sparse.iter().map(|transfer| transfer.payload.len()).sum::<usize>(), expected_upload, arena_size);
    }

    #[test]
    fn qwen_max_context_sixty_four_patches_keep_only_live_binding_payload() {
        const PARTICIPANTS: u64 = 32;
        const RECURRENT_ROW_BYTES: u64 = 16;
        const CAUSAL_ROW_BYTES: usize = 80;
        const MAXIMUM_CONTEXT_TOKENS: u64 = 262_144;
        const PAGE_TOKENS: u64 = 16;
        const ADDRESS_BYTES: u64 = 8;
        const CONTROL_BYTES: u64 = 16;

        let causal_row_capacity =
            CONTROL_BYTES + MAXIMUM_CONTEXT_TOKENS.div_ceil(PAGE_TOKENS) * ADDRESS_BYTES;
        let recurrent_slot_capacity = PARTICIPANTS * RECURRENT_ROW_BYTES;
        let causal_slot_capacity = PARTICIPANTS * causal_row_capacity;
        let group_capacity = 3 * recurrent_slot_capacity + causal_slot_capacity;
        let arena_size = 16 * group_capacity;
        assert_eq!(arena_size, 67_141_632);

        let mut logical_patches = Vec::with_capacity(64);
        for group in 0_u64..16 {
            let group_offset = group * group_capacity;
            for recurrent in 0_u64..3 {
                let slot_offset = group_offset + recurrent * recurrent_slot_capacity;
                logical_patches.push(
                    (0_u64..PARTICIPANTS)
                        .map(|participant| {
                            program_binding_write(
                                slot_offset + participant * RECURRENT_ROW_BYTES,
                                vec![
                                    u8::try_from(recurrent).unwrap();
                                    usize::try_from(RECURRENT_ROW_BYTES).unwrap()
                                ],
                            )
                        })
                        .collect::<Vec<_>>(),
                );
            }
            let causal_slot_offset = group_offset + 3 * recurrent_slot_capacity;
            logical_patches.push(
                (0_u64..PARTICIPANTS)
                    .map(|participant| {
                        program_binding_write(
                            causal_slot_offset + participant * causal_row_capacity,
                            vec![u8::try_from(group).unwrap(); CAUSAL_ROW_BYTES],
                        )
                    })
                    .collect::<Vec<_>>(),
            );
        }
        assert_eq!(logical_patches.len(), 64);

        let writes = logical_patches.into_iter().flatten().collect::<Vec<_>>();
        let mut expected = std::collections::BTreeMap::new();
        for write in &writes {
            for (byte, value) in write.payload.iter().copied().enumerate() {
                assert!(expected
                    .insert(write.destination_offset_bytes + byte as u64, value)
                    .is_none());
            }
        }
        let transfers = coalesce_program_binding_transfers(writes, arena_size).unwrap();
        let live_payload_bytes = transfers
            .iter()
            .map(|transfer| transfer.payload.len())
            .sum::<usize>();
        assert_eq!(live_payload_bytes, 65_536);
        assert_eq!(transfers.len(), 17);
        assert_eq!(transfers[0].destination_offset_bytes, 0);
        assert_eq!(transfers[0].row_bytes, 1_616);
        assert_eq!(transfers[0].row_count, 16);
        assert_eq!(transfers[0].destination_stride_bytes, group_capacity);
        assert_eq!(
            transfers[1].destination_offset_bytes,
            3 * recurrent_slot_capacity + causal_row_capacity,
        );
        assert_eq!(transfers[1].destination_stride_bytes, causal_row_capacity);
        assert_eq!(transfers[1].row_bytes, CAUSAL_ROW_BYTES);
        assert_eq!(transfers[1].row_count, 31);
        assert_eq!(
            transfers[2].destination_offset_bytes,
            group_capacity + 3 * recurrent_slot_capacity + causal_row_capacity
        );
        let mut actual = std::collections::BTreeMap::new();
        for transfer in &transfers {
            assert_eq!(
                transfer.payload.len(),
                transfer.row_bytes * transfer.row_count
            );
            for row in 0..transfer.row_count {
                let destination = transfer.destination_offset_bytes
                    + row as u64 * transfer.destination_stride_bytes;
                for byte in 0..transfer.row_bytes {
                    let address = destination + byte as u64;
                    assert!(address < arena_size);
                    assert!(
                        actual
                            .insert(address, transfer.payload[row * transfer.row_bytes + byte])
                            .is_none(),
                        "live destination byte may be written only once"
                    );
                }
            }
        }
        assert_eq!(
            actual, expected,
            "exact live bytes; no arena hole is written"
        );
    }

    pub(super) fn command(operation: &'static str) -> CudaDeviceCommand {
        CudaDeviceCommand {
            runtime_instance: 1,
            operation,
            batching_form: DeviceBatchingForm::Scalar,
            participant_start: 0,
            participant_count: 1,
            token_count: 1,
            compute_dispatch_count: 1,
            transfer_command_count: 0,
            executable: Some(Arc::new(CudaCommandExecutable::static_work(
                Vec::new(),
                Vec::new(),
                Box::new(|_, _, _, _| Ok(())),
            ))),
            fence_dependencies: Vec::new(),
            binding_owner_tables: Vec::new(),
            replay_key: None,
            reusable_address_scope: None,
            replay_gap_reason: None,
            binding_program: None,
            program_binding_patch: None,
            reusable_execution: None,
            tensor_work: None,
            tensor_transfer: None,
            tensor_flight: None,
            execution_facts: None,
            completion_checks: Vec::new(),
        }
    }

    #[test]
    fn kernel_attribution_retains_core_identity_and_cuda_work_shape() {
        let compute = command("test_compute")
            .with_work_attribution(DeviceBatchingForm::Packed, 2, 8, 3, 0)
            .unwrap();
        let binding = command("test_binding")
            .with_work_attribution(DeviceBatchingForm::ParticipantLoop, 2, 8, 0, 2)
            .unwrap();
        let attribution = cuda_submission_attribution(
            &[
                DeviceCommandPhase::Compute,
                DeviceCommandPhase::DynamicBinding,
            ],
            &[Some(0), Some(0)],
            &[compute, binding],
            &[DeviceExecutionPath::Eager, DeviceExecutionPath::Replayed],
            Some(&[None, Some(2)]),
            Vec::new(),
            None,
        )
        .unwrap();

        let [compute, binding] = attribution.commands() else {
            panic!("expected two CUDA attribution rows")
        };
        assert_eq!(compute.command_index(), 0);
        assert_eq!(compute.node_index(), Some(0));
        assert_eq!(compute.command_phase(), DeviceCommandPhase::Compute);
        assert_eq!(compute.native_op_id(), "test_compute");
        assert_eq!(compute.execution_path(), DeviceExecutionPath::Eager);
        assert_eq!(compute.batching_form(), DeviceBatchingForm::Packed);
        assert_eq!(compute.participant_count(), 2);
        assert_eq!(compute.token_count(), Some(8));
        assert_eq!(compute.compute_dispatch_count(), 3);
        assert_eq!(compute.transfer_command_count(), 0);

        assert_eq!(binding.command_index(), 1);
        assert_eq!(binding.command_phase(), DeviceCommandPhase::DynamicBinding);
        assert_eq!(binding.execution_path(), DeviceExecutionPath::Replayed);
        assert_eq!(binding.reusable_graph_node_count(), Some(2));
        assert_eq!(binding.compute_dispatch_count(), 0);
        assert_eq!(binding.transfer_command_count(), 2);
    }

    fn conditional_dependency_command() -> CudaDeviceCommand {
        let mut command = command("test.retained_dependency");
        command.participant_count = 0;
        command.token_count = 0;
        command.compute_dispatch_count = 0;
        let executable = Arc::get_mut(command.executable.as_mut().unwrap()).unwrap();
        executable.work_declaration = CudaWorkDeclaration::ConditionalDependency;
        executable.enqueue = Mutex::new(CudaEnqueueAction::ConditionalDependency(Box::new(
            |_, _, _, _| panic!("metadata preflight must not enqueue"),
        )));
        command
    }

    #[test]
    fn cuda_conditional_dependency_requires_observed_work_and_keeps_cold_warm_counts() {
        let commands = [conditional_dependency_command()];
        let phases = [DeviceCommandPhase::DynamicBinding];
        let nodes = [None];
        let paths = [DeviceExecutionPath::Eager];
        validate_cuda_submission_attribution(&phases, &nodes, &commands, &paths, None).unwrap();
        assert!(cuda_submission_attribution(
            &phases, &nodes, &commands, &paths, None, Vec::new(), None,
        ).is_err(), "a declaration is not an observed receipt");
        for (work, counts, interval) in [
            (
                CudaDependencyWork::ScanAndWait,
                (1, 1, 1),
                DeviceExecutionIntervalKind::Compute,
            ),
            (
                CudaDependencyWork::Wait,
                (0, 0, 1),
                DeviceExecutionIntervalKind::Dependency,
            ),
            (
                CudaDependencyWork::Batch {
                    compute: 2,
                    transfer: 2,
                    waits: 5,
                },
                (2, 2, 5),
                DeviceExecutionIntervalKind::Compute,
            ),
            (
                CudaDependencyWork::Batch {
                    compute: 0,
                    transfer: 0,
                    waits: 5,
                },
                (0, 0, 5),
                DeviceExecutionIntervalKind::Dependency,
            ),
        ] {
            let attribution = cuda_submission_attribution(
                &phases,
                &nodes,
                &commands,
                &paths,
                None,
                Vec::new(),
                Some(&[Some(work)]),
            )
            .unwrap();
            let row = &attribution.commands()[0];
            assert_eq!(
                (
                    row.compute_dispatch_count(),
                    row.transfer_command_count(),
                    row.dependency_wait_count()
                ),
                counts
            );
            assert_eq!(
                commands[0].interval_kind(CudaEnqueuedWork::Dependency(work)),
                interval
            );
        }
        // Independent submission storage remains valid when a newer warm
        // receipt is materialized before the earlier cold receipt.
        let cold = [Some(CudaDependencyWork::ScanAndWait)];
        let warm = [Some(CudaDependencyWork::Wait)];
        let b = cuda_submission_attribution(
            &phases,
            &nodes,
            &commands,
            &paths,
            None,
            Vec::new(),
            Some(&warm),
        )
        .unwrap();
        let a = cuda_submission_attribution(
            &phases,
            &nodes,
            &commands,
            &paths,
            None,
            Vec::new(),
            Some(&cold),
        )
        .unwrap();
        assert_eq!(a.commands()[0].compute_dispatch_count(), 1);
        assert_eq!(b.commands()[0].compute_dispatch_count(), 0);
    }

    #[test]
    fn cuda_conditional_dependency_rejects_capture_logical_work_and_untyped_zero_work() {
        for (phase, node, path) in [
            (
                DeviceCommandPhase::Compute,
                None,
                DeviceExecutionPath::Eager,
            ),
            (
                DeviceCommandPhase::DynamicBinding,
                Some(0),
                DeviceExecutionPath::Eager,
            ),
            (
                DeviceCommandPhase::DynamicBinding,
                None,
                DeviceExecutionPath::Replayed,
            ),
        ] {
            assert!(validate_cuda_submission_attribution(
                &[phase],
                &[node],
                &[conditional_dependency_command()],
                &[path],
                None
            )
            .is_err());
        }
        let check = |command| {
            validate_cuda_submission_attribution(
                &[DeviceCommandPhase::DynamicBinding],
                &[None],
                &[command],
                &[DeviceExecutionPath::Eager],
                None,
            )
        };
        let mut logical = conditional_dependency_command();
        logical.participant_count = 1;
        assert!(check(logical).is_err());
        let mut packed = conditional_dependency_command();
        packed.batching_form = DeviceBatchingForm::Packed;
        assert!(check(packed).is_err());
        let mut untyped = command("test.zero");
        untyped.compute_dispatch_count = 0;
        assert!(check(untyped).is_err());
        let static_command = [command("test.static")];
        assert!(
            cuda_submission_attribution(
                &[DeviceCommandPhase::Compute],
                &[Some(0)],
                &static_command,
                &[DeviceExecutionPath::Eager],
                None,
                Vec::new(),
                Some(&[Some(CudaDependencyWork::Wait)]),
            )
            .is_err(),
            "a conditional receipt cannot replace static work"
        );
    }

    #[test]
    fn core_logical_work_binds_node_workspace_zero_attribution() {
        let zero = || {
            CudaDeviceCommand::transfer(
                1,
                DEVICE_ZERO_NATIVE_OPERATION_ID.as_str(),
                Vec::new(),
                Vec::new(),
                Box::new(|_, _, _, _| Ok(())),
            )
        };
        let error = cuda_submission_attribution(
            &[DeviceCommandPhase::Initialization],
            &[Some(0)],
            &[zero()],
            &[DeviceExecutionPath::Eager],
            Some(&[None]),
            Vec::new(),
            None,
        )
        .unwrap_err();
        assert!(error.to_string().contains("invalid native work metadata"));

        let logical_work =
            DeviceCommandLogicalWork::new(DeviceBatchingForm::Packed, 1, 164).unwrap();
        let bound = zero().bind_core_logical_work(logical_work).unwrap();
        let attribution = cuda_submission_attribution(
            &[DeviceCommandPhase::Initialization],
            &[Some(0)],
            &[bound],
            &[DeviceExecutionPath::Eager],
            Some(&[None]),
            Vec::new(),
            None,
        )
        .unwrap();
        let [command] = attribution.commands() else {
            panic!("expected one node workspace initialization row")
        };
        assert_eq!(command.node_index(), Some(0));
        assert_eq!(command.command_phase(), DeviceCommandPhase::Initialization);
        assert_eq!(command.batching_form(), DeviceBatchingForm::Packed);
        assert_eq!(command.participant_count(), 1);
        assert_eq!(command.token_count(), Some(164));
        assert_eq!(command.compute_dispatch_count(), 0);
        assert_eq!(command.transfer_command_count(), 1);
    }

    #[test]
    fn cuda_work_attribution_rejects_empty_native_work() {
        let error = command("test_invalid")
            .with_work_attribution(DeviceBatchingForm::Scalar, 1, 1, 0, 0)
            .unwrap_err();
        assert!(error.to_string().contains("no participants or native work"));
    }

    #[test]
    fn cuda_work_attribution_rejects_non_portable_native_operation_identity() {
        let invalid = command("human readable label")
            .with_work_attribution(DeviceBatchingForm::Scalar, 1, 1, 1, 0)
            .unwrap();
        let error = cuda_submission_attribution(
            &[DeviceCommandPhase::Compute],
            &[Some(0)],
            &[invalid],
            &[DeviceExecutionPath::Eager],
            Some(&[None]),
            Vec::new(),
            None,
        )
        .unwrap_err();
        assert!(error
            .to_string()
            .contains("non-portable native operation identity"));
    }
}

#[cfg(test)]
mod row_bias_retention_tests;
