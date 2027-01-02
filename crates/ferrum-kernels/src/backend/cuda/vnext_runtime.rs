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

mod attribution;
mod binding_patch;
mod binding_program;
mod buffer;
mod command;
mod construction;
mod readback;
mod stream;
mod submission;
mod transfers;
#[cfg(feature = "vllm-marlin")]
mod weight_transform;

use attribution::{
    cuda_submission_attribution, validate_conditional_dependency,
    validate_cuda_submission_attribution,
};
#[cfg(test)]
use binding_patch::coalesce_program_binding_transfers;
pub(crate) use binding_patch::CudaProgramBindingWrite;
use binding_patch::{CudaProgramBindingPatch, CudaProgramBindingTransfer};
use binding_program::CudaBindingProgramProjection;
pub(crate) use binding_program::CudaBindingProgramSink;
pub use buffer::CudaDeviceBuffer;
use buffer::{
    allocation_pool_snapshot, allocation_pool_snapshot_at, checked_subregion_address,
    CudaAllocation, CudaAllocationPoolSnapshot,
};
pub(crate) use buffer::{CudaBufferRegion, CudaPlanBackingIdentity};
pub use command::CudaDeviceCommand;
use command::{validate_fence_dependencies, CudaEnqueueAction, CudaWorkDeclaration};
pub(crate) use command::{CudaCommandExecutable, CudaDependencyWork, CudaEnqueuedWork};
use readback::CudaCompletionReadback;
#[cfg(test)]
use stream::cuda_event_elapsed_ns;
pub use stream::{CudaDeviceFence, CudaDeviceStream};
use stream::{
    CudaExecutionSpanEventTiming, CudaFenceCommandTiming, CudaFenceTiming, CudaStreamState,
    QuarantinedSubmission,
};
#[cfg(feature = "vllm-marlin")]
use weight_transform::{
    encode_block_fp8_group128_static_transform, encode_gpt_oss_mxfp4_static_transform,
    Mxfp4MarlinPrepareFunctions,
};

/// Additional runtime implementation units used by both CUDA implementation fingerprints.
/// The caller already accounts for this module and the existing CUDA helper sources.
pub(super) fn implementation_sources() -> &'static [&'static [u8]] {
    &[
        include_bytes!("vnext_runtime/buffer.rs"),
        include_bytes!("vnext_runtime/command.rs"),
        include_bytes!("vnext_runtime/binding_program.rs"),
        include_bytes!("vnext_runtime/binding_patch.rs"),
        include_bytes!("vnext_runtime/attribution.rs"),
        include_bytes!("vnext_runtime/stream.rs"),
        include_bytes!("vnext_runtime/construction.rs"),
        include_bytes!("vnext_runtime/weight_transform.rs"),
        include_bytes!("vnext_runtime/transfers.rs"),
        include_bytes!("vnext_runtime/submission.rs"),
        include_bytes!("vnext_runtime/readback.rs"),
    ]
}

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
        self.encode_device_copy(source, destination, region)
    }

    fn encode_tensor_state_copy(
        &self,
        request: ferrum_runtime::DeviceTensorStateCopy<'_, Self::Buffer>,
    ) -> Result<Self::Command, Self::Error> {
        self.encode_tensor_copy(request)
    }

    fn encode_upload(
        &self,
        source: &[u8],
        source_layout: HostTransferLayout,
        destination: &Self::Buffer,
        destination_offset_bytes: u64,
    ) -> Result<Self::Command, Self::Error> {
        self.encode_host_upload(source, source_layout, destination, destination_offset_bytes)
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
        self.encode_mapped_weight_upload(source, layout, destination, destination_offset_bytes)
    }

    fn encode_managed_upload(
        &self,
        source: ManagedHostBytes,
        layout: HostTransferLayout,
        destination: &Self::Buffer,
        destination_offset_bytes: u64,
    ) -> Result<Option<Self::Command>, Self::Error> {
        self.encode_managed_host_upload(source, layout, destination, destination_offset_bytes)
    }

    fn encode_zero(
        &self,
        destination: &Self::Buffer,
        destination_offset_bytes: u64,
        length_bytes: u64,
    ) -> Result<Self::Command, Self::Error> {
        self.encode_zero_fill(destination, destination_offset_bytes, length_bytes)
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
        commands: DeviceCommandBatch<Self::Command>,
        timing_sink: &S,
    ) -> Result<Self::Fence, DefinitelyNotSubmitted<Self::Error>>
    where
        S: DeviceSubmissionTimingSink,
    {
        self.submit_commands(stream, commands, timing_sink)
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
        self.readback_bytes(stream, source, region, output_layout)
    }

    fn readback_managed_into(
        &self,
        stream: &mut Self::Stream,
        source: &Self::Buffer,
        region: CopyRegion,
        layout: HostTransferLayout,
        destination: &mut ManagedHostBuffer,
    ) -> Result<bool, Self::Error> {
        self.readback_into_buffer(stream, source, region, layout, destination)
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
mod tests;

#[cfg(test)]
mod row_bias_retention_tests;
