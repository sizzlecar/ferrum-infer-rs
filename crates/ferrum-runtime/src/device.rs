use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::error::Error;
use std::num::NonZeroU64;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::Duration;

use ferrum_types::AttentionExecutionPolicy;

mod immutable_metadata;
pub use immutable_metadata::{
    DeviceReusableExecutionEntryIdentity, ImmutableBufferMetadata, ImmutableRuntimeMetadata,
};
mod program_binding_upload;
pub use program_binding_upload::DeviceProgramBindingUploadSnapshot;
mod native_memory;
pub use native_memory::{
    DeviceMemoryAvailability, DeviceNativeMemoryScope, DeviceNativeMemorySnapshot,
};
mod resident_program;
mod tensor_state_copy;
mod terminal_readback;
pub use resident_program::{
    DeviceEncodedResidentDecode, DeviceResidentDecodeRefresh, DeviceResidentDecodeRequest,
};
pub use tensor_state_copy::DeviceTensorStateCopy;
pub use terminal_readback::{
    DevicePreparedTerminalReadback, DeviceScalarU32ReadbackBatch, DeviceScalarU32ReadbackSource,
};

use super::{
    CapabilityId, DeviceAllocationPermit, DeviceId, DynamicStorageProfile, ElementType,
    EncodedRetainedPlanDependency, ExecutionIdentityEnvelope, FailureDomain, FailureEnvelope,
    IdentifiedFailure, PlanHash, RetainedPlanDependencyIdentity, ReusableExecutionBucketId,
    ReusableExecutionCatalogLifetime, ReusableExecutionOnDemandAdmission,
    ReusableExecutionProgramPreparation, StaticWeightTransformPlan, VNextError,
    WeightComponentPayload, WeightComponentSegments, WeightComponentSpec,
};

/// Backend-neutral device capability for an explicit cold-path reusable
/// executable preparation lifecycle.
pub const DEVICE_REUSABLE_EXECUTION_CAPABILITY_ID: &str = "capability.device.reusable_execution.v1";
/// A runtime may extend its bounded executable cache between completed real
/// submissions. This capability does not grant mutation of the model plan.
pub const DEVICE_ON_DEMAND_REUSABLE_EXECUTION_CAPABILITY_ID: &str =
    "capability.device.reusable_execution.on_demand.v1";
/// Backend-neutral declaration that a composition can compile a native
/// invocation-adaptive attention provider.
pub const DEVICE_NATIVE_ADAPTIVE_ATTENTION_CAPABILITY_ID: &str =
    "capability.device.native_adaptive_attention.v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct ExecutionLaneId(NonZeroU64);

impl ExecutionLaneId {
    pub(crate) fn mint() -> Result<Self, VNextError> {
        static NEXT_LANE_ID: AtomicU64 = AtomicU64::new(1);
        let raw = NEXT_LANE_ID
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
                current.checked_add(1)
            })
            .map_err(|_| VNextError::InvalidExecutionPlan {
                reason: "execution lane identity space is exhausted".to_owned(),
            })?;
        NonZeroU64::new(raw)
            .map(Self)
            .ok_or_else(|| VNextError::InvalidExecutionPlan {
                reason: "execution lane identity must be non-zero".to_owned(),
            })
    }

    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

/// Cleanup pressure is independent from model size and normal request
/// concurrency. Once one plan accumulates this many non-quiescent owners, new
/// execution authority is rejected until an explicit recovery worker drains
/// the backlog.
pub const MAX_DEFERRED_DEVICE_CLEANUP_TASKS: usize = 64;
pub const MAX_DEFERRED_DEVICE_CLEANUP_MAINTENANCE_TASKS: usize = 64;

const _: () = assert!(
    MAX_DEFERRED_DEVICE_CLEANUP_TASKS > 0
        && MAX_DEFERRED_DEVICE_CLEANUP_TASKS <= 64
        && MAX_DEFERRED_DEVICE_CLEANUP_MAINTENANCE_TASKS > 0
        && MAX_DEFERRED_DEVICE_CLEANUP_MAINTENANCE_TASKS <= 64
);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct DeferredDeviceCleanupDomainId(NonZeroU64);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DeferredDeviceCleanupDisposition {
    Completed,
    Retryable,
    Quarantined,
}

pub(crate) trait DeferredDeviceCleanupTask: Send + 'static {
    fn try_cleanup(&mut self) -> DeferredDeviceCleanupDisposition;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DeferredDeviceCleanupTaskState {
    Pending,
    Retryable,
    Quarantined,
    Panicked,
}

struct DeferredDeviceCleanupEntry {
    task_id: NonZeroU64,
    task: Box<dyn DeferredDeviceCleanupTask>,
    state: DeferredDeviceCleanupTaskState,
}

#[derive(Default)]
struct DeferredDeviceCleanupDomain {
    queued: VecDeque<DeferredDeviceCleanupEntry>,
    in_progress: usize,
    submitted_total: u64,
    attempted_total: u64,
    completed_total: u64,
    panicked_total: u64,
}

#[derive(Default)]
struct DeferredDeviceCleanupRegistry {
    domains: BTreeMap<DeferredDeviceCleanupDomainId, DeferredDeviceCleanupDomain>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DeferredDeviceCleanupStatus {
    queued: usize,
    in_progress: usize,
    retryable: usize,
    quarantined: usize,
    panicked: usize,
    submitted_total: u64,
    attempted_total: u64,
    completed_total: u64,
    panicked_total: u64,
}

impl DeferredDeviceCleanupStatus {
    pub const fn queued(&self) -> usize {
        self.queued
    }

    pub const fn in_progress(&self) -> usize {
        self.in_progress
    }

    pub const fn pending(&self) -> usize {
        self.queued + self.in_progress
    }

    pub const fn retryable(&self) -> usize {
        self.retryable
    }

    pub const fn quarantined(&self) -> usize {
        self.quarantined
    }

    pub const fn panicked(&self) -> usize {
        self.panicked
    }

    pub const fn submitted_total(&self) -> u64 {
        self.submitted_total
    }

    pub const fn attempted_total(&self) -> u64 {
        self.attempted_total
    }

    pub const fn completed_total(&self) -> u64 {
        self.completed_total
    }

    pub const fn panicked_total(&self) -> u64 {
        self.panicked_total
    }

    pub const fn is_saturated(&self) -> bool {
        self.pending() >= MAX_DEFERRED_DEVICE_CLEANUP_TASKS
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DeferredDeviceCleanupMaintenanceReceipt {
    attempted: usize,
    completed: usize,
    retryable: usize,
    quarantined: usize,
    panicked: usize,
    status_after: DeferredDeviceCleanupStatus,
}

impl DeferredDeviceCleanupMaintenanceReceipt {
    pub const fn attempted(&self) -> usize {
        self.attempted
    }

    pub const fn completed(&self) -> usize {
        self.completed
    }

    pub const fn retryable(&self) -> usize {
        self.retryable
    }

    pub const fn quarantined(&self) -> usize {
        self.quarantined
    }

    pub const fn panicked(&self) -> usize {
        self.panicked
    }

    pub const fn status_after(&self) -> &DeferredDeviceCleanupStatus {
        &self.status_after
    }
}

static NEXT_DEFERRED_DEVICE_CLEANUP_DOMAIN_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_DEFERRED_DEVICE_CLEANUP_TASK_ID: AtomicU64 = AtomicU64::new(1);
static DEFERRED_DEVICE_CLEANUP_REGISTRY: OnceLock<Mutex<DeferredDeviceCleanupRegistry>> =
    OnceLock::new();

fn deferred_device_cleanup_registry() -> &'static Mutex<DeferredDeviceCleanupRegistry> {
    DEFERRED_DEVICE_CLEANUP_REGISTRY
        .get_or_init(|| Mutex::new(DeferredDeviceCleanupRegistry::default()))
}

fn lock_deferred_device_cleanup_registry() -> MutexGuard<'static, DeferredDeviceCleanupRegistry> {
    deferred_device_cleanup_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

pub(crate) fn new_deferred_device_cleanup_domain() -> DeferredDeviceCleanupDomainId {
    let raw = NEXT_DEFERRED_DEVICE_CLEANUP_DOMAIN_ID
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
            current.checked_add(1)
        })
        .expect("deferred device cleanup domain identity space is exhausted");
    DeferredDeviceCleanupDomainId(
        NonZeroU64::new(raw).expect("deferred device cleanup domain ids start at one"),
    )
}

/// Transfers one aggregate owner into a process-reachable registry. This path
/// performs no backend call and never drops or forgets a non-quiescent task.
/// Recovery is driven explicitly through bounded maintenance on a scheduler
/// recovery thread.
pub(crate) fn defer_device_cleanup<T>(domain_id: DeferredDeviceCleanupDomainId, task: T)
where
    T: DeferredDeviceCleanupTask,
{
    let task_id = NEXT_DEFERRED_DEVICE_CLEANUP_TASK_ID
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
            current.checked_add(1)
        })
        .expect("deferred device cleanup task identity space is exhausted");
    let mut registry = lock_deferred_device_cleanup_registry();
    let domain = registry.domains.entry(domain_id).or_default();
    domain.queued.push_back(DeferredDeviceCleanupEntry {
        task_id: NonZeroU64::new(task_id).expect("deferred device cleanup task ids start at one"),
        task: Box::new(task),
        state: DeferredDeviceCleanupTaskState::Pending,
    });
    domain.submitted_total = domain.submitted_total.saturating_add(1);
}

pub(crate) fn deferred_device_cleanup_status(
    domain_id: DeferredDeviceCleanupDomainId,
) -> DeferredDeviceCleanupStatus {
    let registry = lock_deferred_device_cleanup_registry();
    registry
        .domains
        .get(&domain_id)
        .map(deferred_device_cleanup_domain_status)
        .unwrap_or_else(empty_deferred_device_cleanup_status)
}

pub(crate) fn maintain_deferred_device_cleanups(
    domain_id: DeferredDeviceCleanupDomainId,
    maximum_tasks: usize,
) -> DeferredDeviceCleanupMaintenanceReceipt {
    debug_assert!(
        maximum_tasks > 0 && maximum_tasks <= MAX_DEFERRED_DEVICE_CLEANUP_MAINTENANCE_TASKS
    );
    let selected = {
        let registry = lock_deferred_device_cleanup_registry();
        registry
            .domains
            .get(&domain_id)
            .map(|domain| {
                domain
                    .queued
                    .iter()
                    .take(maximum_tasks)
                    .map(|entry| entry.task_id)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default()
    };

    let mut attempted = 0;
    let mut completed = 0;
    let mut retryable = 0;
    let mut quarantined = 0;
    let mut panicked = 0;
    for task_id in selected {
        let Some(mut entry) = ({
            let mut registry = lock_deferred_device_cleanup_registry();
            let domain = registry.domains.entry(domain_id).or_default();
            let entry = domain
                .queued
                .iter()
                .position(|entry| entry.task_id == task_id)
                .and_then(|position| domain.queued.remove(position));
            if entry.is_some() {
                domain.in_progress = domain.in_progress.saturating_add(1);
            }
            entry
        }) else {
            continue;
        };
        attempted += 1;
        let outcome = catch_unwind(AssertUnwindSafe(|| entry.task.try_cleanup()));
        let mut registry = lock_deferred_device_cleanup_registry();
        let domain = registry.domains.entry(domain_id).or_default();
        domain.in_progress = domain.in_progress.saturating_sub(1);
        domain.attempted_total = domain.attempted_total.saturating_add(1);
        match outcome {
            Ok(DeferredDeviceCleanupDisposition::Completed) => {
                domain.completed_total = domain.completed_total.saturating_add(1);
                completed += 1;
            }
            Ok(DeferredDeviceCleanupDisposition::Retryable) => {
                entry.state = DeferredDeviceCleanupTaskState::Retryable;
                domain.queued.push_back(entry);
                retryable += 1;
            }
            Ok(DeferredDeviceCleanupDisposition::Quarantined) => {
                entry.state = DeferredDeviceCleanupTaskState::Quarantined;
                domain.queued.push_back(entry);
                quarantined += 1;
            }
            Err(_) => {
                entry.state = DeferredDeviceCleanupTaskState::Panicked;
                domain.queued.push_back(entry);
                domain.panicked_total = domain.panicked_total.saturating_add(1);
                panicked += 1;
            }
        }
    }

    let status_after = deferred_device_cleanup_status(domain_id);
    DeferredDeviceCleanupMaintenanceReceipt {
        attempted,
        completed,
        retryable,
        quarantined,
        panicked,
        status_after,
    }
}

pub(crate) fn retire_deferred_device_cleanup_domain(
    domain_id: DeferredDeviceCleanupDomainId,
) -> bool {
    let mut registry = lock_deferred_device_cleanup_registry();
    if registry
        .domains
        .get(&domain_id)
        .is_some_and(|domain| !domain.queued.is_empty() || domain.in_progress != 0)
    {
        return false;
    }
    registry.domains.remove(&domain_id);
    true
}

fn deferred_device_cleanup_domain_status(
    domain: &DeferredDeviceCleanupDomain,
) -> DeferredDeviceCleanupStatus {
    DeferredDeviceCleanupStatus {
        queued: domain.queued.len(),
        in_progress: domain.in_progress,
        retryable: domain
            .queued
            .iter()
            .filter(|entry| entry.state == DeferredDeviceCleanupTaskState::Retryable)
            .count(),
        quarantined: domain
            .queued
            .iter()
            .filter(|entry| entry.state == DeferredDeviceCleanupTaskState::Quarantined)
            .count(),
        panicked: domain
            .queued
            .iter()
            .filter(|entry| entry.state == DeferredDeviceCleanupTaskState::Panicked)
            .count(),
        submitted_total: domain.submitted_total,
        attempted_total: domain.attempted_total,
        completed_total: domain.completed_total,
        panicked_total: domain.panicked_total,
    }
}

const fn empty_deferred_device_cleanup_status() -> DeferredDeviceCleanupStatus {
    DeferredDeviceCleanupStatus {
        queued: 0,
        in_progress: 0,
        retryable: 0,
        quarantined: 0,
        panicked: 0,
        submitted_total: 0,
        attempted_total: 0,
        completed_total: 0,
        panicked_total: 0,
    }
}

/// Backend-neutral device classes. Concrete backend names do not belong here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceClass {
    Host,
    Accelerator,
    Reference,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceDescriptor {
    pub id: DeviceId,
    pub class: DeviceClass,
    pub ordinal: u32,
    pub total_memory_bytes: u64,
    pub runtime_implementation_fingerprint: String,
    pub capabilities: BTreeSet<CapabilityId>,
    pub dynamic_storage_profiles: BTreeSet<DynamicStorageProfile>,
}

impl DeviceDescriptor {
    pub fn validate(&self) -> Result<(), VNextError> {
        if self.total_memory_bytes == 0
            || self.dynamic_storage_profiles.is_empty()
            || self.runtime_implementation_fingerprint.len() != 64
            || !self
                .runtime_implementation_fingerprint
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        {
            return Err(VNextError::InvalidExecutionPlan {
                reason: format!(
                    "device `{}` has invalid capacity or runtime implementation fingerprint",
                    self.id
                ),
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct BufferRequest {
    resource_id: super::ResourceId,
    size_bytes: u64,
    alignment_bytes: u64,
    usage: BufferUsage,
    element_type: ElementType,
}

impl BufferRequest {
    pub fn new(
        resource_id: super::ResourceId,
        size_bytes: u64,
        alignment_bytes: u64,
        usage: BufferUsage,
        element_type: ElementType,
    ) -> Result<Self, super::VNextError> {
        if size_bytes == 0 || alignment_bytes == 0 || !alignment_bytes.is_power_of_two() {
            return Err(super::VNextError::InvalidExecutionPlan {
                reason: "buffer request has invalid size or alignment".to_owned(),
            });
        }
        Ok(Self {
            resource_id,
            size_bytes,
            alignment_bytes,
            usage,
            element_type,
        })
    }

    pub fn resource_id(&self) -> &super::ResourceId {
        &self.resource_id
    }

    pub fn size_bytes(&self) -> u64 {
        self.size_bytes
    }

    pub fn alignment_bytes(&self) -> u64 {
        self.alignment_bytes
    }

    pub fn usage(&self) -> BufferUsage {
        self.usage
    }

    pub fn element_type(&self) -> ElementType {
        self.element_type
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BufferDescriptor {
    pub resource_id: super::ResourceId,
    pub size_bytes: u64,
    pub alignment_bytes: u64,
    pub usage: BufferUsage,
    pub element_type: ElementType,
}

/// Opaque core ownership retained by backend commands that outlive the
/// borrowed buffer view used to encode them. Backends may clone and store this
/// value, but cannot inspect or manufacture resource ownership.
#[derive(Clone)]
pub struct DeviceBufferRetention {
    _primary_owner: Arc<dyn Send + Sync + 'static>,
    _secondary_owner: Option<Arc<dyn Send + Sync + 'static>>,
    reusable_address_scope: Option<DeviceReusableAddressScope>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceReusableAddressScope {
    Plan,
    ExecutionLane(ExecutionLaneId),
}

impl DeviceBufferRetention {
    /// Compares the exact retained owners without exposing or issuing ownership.
    /// Equal allocation addresses or descriptors do not establish this identity.
    pub fn same_owners(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self._primary_owner, &other._primary_owner)
            && match (&self._secondary_owner, &other._secondary_owner) {
                (None, None) => true,
                (Some(left), Some(right)) => Arc::ptr_eq(left, right),
                _ => false,
            }
            && self.reusable_address_scope == other.reusable_address_scope
    }

    pub(crate) fn plan<T>(owner: Arc<T>) -> Self
    where
        T: Send + Sync + 'static,
    {
        Self {
            _primary_owner: owner,
            _secondary_owner: None,
            reusable_address_scope: Some(DeviceReusableAddressScope::Plan),
        }
    }

    pub(crate) fn pair<T, U>(primary_owner: Arc<T>, secondary_owner: Arc<U>) -> Self
    where
        T: Send + Sync + 'static,
        U: Send + Sync + 'static,
    {
        Self {
            _primary_owner: primary_owner,
            _secondary_owner: Some(secondary_owner),
            reusable_address_scope: None,
        }
    }

    pub(crate) fn lane_pair<T, U>(
        lane_id: ExecutionLaneId,
        primary_owner: Arc<T>,
        secondary_owner: Arc<U>,
    ) -> Self
    where
        T: Send + Sync + 'static,
        U: Send + Sync + 'static,
    {
        Self {
            _primary_owner: primary_owner,
            _secondary_owner: Some(secondary_owner),
            reusable_address_scope: Some(DeviceReusableAddressScope::ExecutionLane(lane_id)),
        }
    }

    pub const fn reusable_address_scope(&self) -> Option<DeviceReusableAddressScope> {
        self.reusable_address_scope
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BufferUsage {
    Weights,
    Activations,
    State,
    /// Provider/runtime workspace whose lifetime spans operations but is not
    /// model semantic state (for example packed metadata or persistent scratch).
    Persistent,
    /// Request-shaped provider control data written before reusable compute.
    Binding,
    Scratch,
    Transfer,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct CopyRegion {
    source_offset_bytes: u64,
    destination_offset_bytes: u64,
    length_bytes: u64,
}

impl CopyRegion {
    pub fn new(
        source_offset_bytes: u64,
        destination_offset_bytes: u64,
        length_bytes: u64,
    ) -> Result<Self, super::VNextError> {
        if length_bytes == 0
            || source_offset_bytes.checked_add(length_bytes).is_none()
            || destination_offset_bytes.checked_add(length_bytes).is_none()
        {
            return Err(super::VNextError::InvalidExecutionPlan {
                reason: "copy region is empty or overflows u64".to_owned(),
            });
        }
        Ok(Self {
            source_offset_bytes,
            destination_offset_bytes,
            length_bytes,
        })
    }

    pub fn validate_bounds(
        &self,
        source: &BufferDescriptor,
        destination: &BufferDescriptor,
    ) -> Result<(), super::VNextError> {
        let source_end = self
            .source_offset_bytes
            .checked_add(self.length_bytes)
            .ok_or_else(|| super::VNextError::InvalidExecutionPlan {
                reason: "source copy range overflows u64".to_owned(),
            })?;
        let destination_end = self
            .destination_offset_bytes
            .checked_add(self.length_bytes)
            .ok_or_else(|| super::VNextError::InvalidExecutionPlan {
                reason: "destination copy range overflows u64".to_owned(),
            })?;
        if source_end > source.size_bytes || destination_end > destination.size_bytes {
            return Err(super::VNextError::InvalidExecutionPlan {
                reason: "copy region exceeds a buffer boundary".to_owned(),
            });
        }
        Ok(())
    }

    pub fn source_offset_bytes(self) -> u64 {
        self.source_offset_bytes
    }

    pub fn destination_offset_bytes(self) -> u64 {
        self.destination_offset_bytes
    }

    pub fn length_bytes(self) -> u64 {
        self.length_bytes
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamState {
    Ready,
    Recording,
    Submitted,
    Failed,
}

/// Backend timing is enabled monotonically before product requests start.
/// `Off` must not allocate backend events or add host clock reads to the hot
/// path; `Completion` measures only the existing submission terminal and
/// readback boundaries; `Replay` measures physical executable/eager spans;
/// `Kernel`
/// additionally attributes backend-observed physical work to immutable-plan
/// node indices. `Verification` retains full logical/kernel attribution.
/// Execution-path selection and scratch initialization are independent typed
/// submission policy; timing cannot silently change either one.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
#[serde(rename_all = "snake_case")]
pub enum DeviceTimingMode {
    #[default]
    Off = 0,
    Completion = 1,
    Replay = 2,
    Kernel = 3,
    Verification = 4,
}

impl DeviceTimingMode {
    pub const fn completion_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    pub const fn physical_span_attribution_enabled(self) -> bool {
        matches!(self, Self::Replay | Self::Kernel | Self::Verification)
    }

    pub const fn kernel_attribution_enabled(self) -> bool {
        matches!(self, Self::Kernel | Self::Verification)
    }

    pub const fn direct_reusable_execution_allowed(self) -> bool {
        !matches!(self, Self::Kernel | Self::Verification)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceExecutionPath {
    Eager,
    Replayed,
}

impl DeviceExecutionPath {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Eager => "eager",
            Self::Replayed => "replayed",
        }
    }
}

/// Required compute implementation for one physical submission.
///
/// Initialization and dynamic/result binding commands remain eager boundaries;
/// this requirement applies only to provider compute. Backends must reject a
/// batch before submission when they cannot honor the requested path.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceComputePathRequirement {
    #[default]
    Adaptive,
    EagerOnly,
    ReplayedOnly,
    /// Every replay-eligible node must execute from a sealed resident segment,
    /// while only core-declared topology boundaries may remain eager.
    ReplayedWithDeclaredEagerBoundaries,
}

/// Backend evidence required for one physical submission.
///
/// This is independent from timing: deterministic correctness needs actual
/// eager/replay path attribution without enabling per-kernel profiling or
/// changing the selected compute path.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceSubmissionAttributionRequirement {
    #[default]
    None,
    LogicalExecutionPath,
}

impl DeviceSubmissionAttributionRequirement {
    pub const fn logical_execution_path_required(self) -> bool {
        matches!(self, Self::LogicalExecutionPath)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceBatchingForm {
    Scalar,
    Packed,
    ParticipantLoop,
}

impl DeviceBatchingForm {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Packed => "packed",
            Self::ParticipantLoop => "participant_loop",
        }
    }
}

/// Logical work domains are explicit; tensor elements are never token counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DeviceLogicalWork {
    Tokens {
        token_count: u64,
    },
    Tensor {
        element_count: u64,
        arithmetic_operations: u64,
    },
}

impl DeviceLogicalWork {
    pub const fn token_count(self) -> Option<u64> {
        match self {
            Self::Tokens { token_count } => Some(token_count),
            Self::Tensor { .. } => None,
        }
    }
}

/// Core-owned logical work bound to a node-scoped device command.
///
/// Providers describe their own command work directly. Core-created commands,
/// such as scratch initialization, use this value so backend-native
/// attribution remains bound to the exact batch node instead of inventing a
/// participant or token count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct DeviceCommandLogicalWork {
    batching_form: DeviceBatchingForm,
    participant_start: u32,
    participant_count: u32,
    work: DeviceLogicalWork,
}

impl DeviceCommandLogicalWork {
    pub fn new(
        batching_form: DeviceBatchingForm,
        participant_count: u32,
        token_count: u64,
    ) -> Result<Self, super::VNextError> {
        Self::for_participant_range(batching_form, 0, participant_count, token_count)
    }

    pub fn for_participant_range(
        batching_form: DeviceBatchingForm,
        participant_start: u32,
        participant_count: u32,
        token_count: u64,
    ) -> Result<Self, super::VNextError> {
        if participant_count == 0 || participant_start.checked_add(participant_count).is_none() {
            return Err(super::VNextError::InvalidExecutionPlan {
                reason: "node-scoped device command has an empty or overflowing logical participant range"
                    .to_owned(),
            });
        }
        Ok(Self {
            batching_form,
            participant_start,
            participant_count,
            work: DeviceLogicalWork::Tokens { token_count },
        })
    }

    pub const fn batching_form(self) -> DeviceBatchingForm {
        self.batching_form
    }

    pub const fn participant_start(self) -> u32 {
        self.participant_start
    }

    pub const fn participant_count(self) -> u32 {
        self.participant_count
    }

    pub const fn participant_end(self) -> u32 {
        self.participant_start + self.participant_count
    }

    pub const fn token_count(self) -> Option<u64> {
        self.work.token_count()
    }

    pub const fn work(self) -> DeviceLogicalWork {
        self.work
    }

    /// Counts are derived from validated tensor dimensions by core/provider;
    /// they are observations, never allocation authority.
    pub fn tensor(
        element_count: u64,
        arithmetic_operations: u64,
    ) -> Result<Self, super::VNextError> {
        if element_count == 0 {
            return Err(super::VNextError::InvalidExecutionPlan {
                reason: "tensor logical work is empty".to_owned(),
            });
        }
        Ok(Self {
            batching_form: DeviceBatchingForm::Scalar,
            participant_start: 0,
            participant_count: 1,
            work: DeviceLogicalWork::Tensor {
                element_count,
                arithmetic_operations,
            },
        })
    }
}

/// Typed host boundaries inside one backend submission. These intervals use
/// the host monotonic clock and must not be combined with device-event time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceSubmissionStage {
    ValidateAndPrepare,
    /// Nested host intervals within `ValidateAndPrepare`, not additive stages.
    InputPacketAllocate,
    InputPacketAllocationSync,
    ReusableCaptureRecord,
    ReusableCaptureTopology,
    ReusableGraphInstantiate,
    ReusableGraphUpload,
    BeginTiming,
    EnqueueCommands,
    RecordFenceAndAccount,
}

/// Per-call host intervals nested inside command enqueue. These are not
/// additional submission stages or GPU execution durations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceEnqueueStage {
    GraphLaunch,
    EagerCommand,
    DeferredSnapshotReadback,
}

/// Aggregate reusable-execution work observed inside one backend submission.
///
/// The observation carries no execution authority and is recorded only by an
/// enabled diagnostic sink. Backends update one stack value while submitting;
/// the product sink aggregates it without allocating on the hot path.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct DeviceReusableExecutionObservation {
    candidate_segments: u64,
    captured_segments: u64,
    uploaded_segments: u64,
    cache_hit_segments: u64,
    cached_rejected_segments: u64,
    capture_rejected_segments: u64,
    warmup_required_segments: u64,
    amortization_deferred_segments: u64,
    quiescence_deferred_segments: u64,
    capacity_deferred_segments: u64,
    outside_preparation_segments: u64,
    evicted_segments: u64,
    replayed_segments: u64,
    replayed_commands: u64,
    eager_commands: u64,
}

impl DeviceReusableExecutionObservation {
    pub fn observe_candidate_segment(&mut self) {
        self.candidate_segments = self.candidate_segments.saturating_add(1);
    }

    pub fn observe_captured_segment(&mut self) {
        self.captured_segments = self.captured_segments.saturating_add(1);
    }

    pub fn observe_uploaded_segment(&mut self) {
        self.uploaded_segments = self.uploaded_segments.saturating_add(1);
    }

    pub fn observe_cache_hit_segment(&mut self) {
        self.cache_hit_segments = self.cache_hit_segments.saturating_add(1);
    }

    pub fn observe_cached_rejected_segment(&mut self) {
        self.cached_rejected_segments = self.cached_rejected_segments.saturating_add(1);
    }

    pub fn observe_capture_rejection(&mut self) {
        self.capture_rejected_segments = self.capture_rejected_segments.saturating_add(1);
    }

    pub fn observe_quiescence_deferred_segment(&mut self) {
        self.quiescence_deferred_segments = self.quiescence_deferred_segments.saturating_add(1);
    }

    pub fn observe_warmup_required_segment(&mut self) {
        self.warmup_required_segments = self.warmup_required_segments.saturating_add(1);
    }

    pub fn observe_amortization_deferred_segment(&mut self) {
        self.amortization_deferred_segments = self.amortization_deferred_segments.saturating_add(1);
    }

    pub fn observe_capacity_deferred_segment(&mut self) {
        self.capacity_deferred_segments = self.capacity_deferred_segments.saturating_add(1);
    }

    pub fn observe_outside_preparation_segment(&mut self) {
        self.outside_preparation_segments = self.outside_preparation_segments.saturating_add(1);
    }

    pub fn observe_evicted_segment(&mut self) {
        self.evicted_segments = self.evicted_segments.saturating_add(1);
    }

    pub fn observe_replayed_segment(&mut self, command_count: usize) {
        self.replayed_segments = self.replayed_segments.saturating_add(1);
        self.replayed_commands = self
            .replayed_commands
            .saturating_add(u64::try_from(command_count).unwrap_or(u64::MAX));
    }

    pub fn observe_eager_command(&mut self) {
        self.eager_commands = self.eager_commands.saturating_add(1);
    }

    pub const fn candidate_segments(self) -> u64 {
        self.candidate_segments
    }

    pub const fn captured_segments(self) -> u64 {
        self.captured_segments
    }

    pub const fn uploaded_segments(self) -> u64 {
        self.uploaded_segments
    }

    pub const fn cache_hit_segments(self) -> u64 {
        self.cache_hit_segments
    }

    pub const fn cached_rejected_segments(self) -> u64 {
        self.cached_rejected_segments
    }

    pub const fn capture_rejected_segments(self) -> u64 {
        self.capture_rejected_segments
    }

    pub const fn quiescence_deferred_segments(self) -> u64 {
        self.quiescence_deferred_segments
    }

    pub const fn warmup_required_segments(self) -> u64 {
        self.warmup_required_segments
    }

    pub const fn amortization_deferred_segments(self) -> u64 {
        self.amortization_deferred_segments
    }

    pub const fn capacity_deferred_segments(self) -> u64 {
        self.capacity_deferred_segments
    }

    pub const fn outside_preparation_segments(self) -> u64 {
        self.outside_preparation_segments
    }

    pub const fn evicted_segments(self) -> u64 {
        self.evicted_segments
    }

    pub const fn replayed_segments(self) -> u64 {
        self.replayed_segments
    }

    pub const fn replayed_commands(self) -> u64 {
        self.replayed_commands
    }

    pub const fn eager_commands(self) -> u64 {
        self.eager_commands
    }
}

/// Cold-path receipt for releasing backend reusable executables after an
/// execution lane has reached proven quiescence.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct DeviceReusableExecutionTrim {
    released_executables: u64,
    released_rejections: u64,
}

/// Cold-path capacity selected by the model execution plan before reusable
/// device executables are prepared.
///
/// The value is an upper bound on resident executable descriptors, not a
/// hardware- or model-name heuristic. Product composition derives it from the
/// immutable execution plan and the startup shape matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct DeviceReusableExecutionPlan {
    maximum_executables: usize,
    #[serde(skip_serializing_if = "ReusableExecutionCatalogLifetime::is_startup_sealed")]
    catalog_lifetime: ReusableExecutionCatalogLifetime,
    preparation: ReusableExecutionProgramPreparation,
    #[serde(skip_serializing_if = "ReusableExecutionOnDemandAdmission::is_after_warmup")]
    on_demand_admission: ReusableExecutionOnDemandAdmission,
}

impl DeviceReusableExecutionPlan {
    pub fn new(maximum_executables: usize) -> Result<Self, super::VNextError> {
        if maximum_executables == 0 {
            return Err(super::VNextError::InvalidExecutionPlan {
                reason: "reusable execution plan requires non-zero capacity".to_owned(),
            });
        }
        Ok(Self {
            maximum_executables,
            catalog_lifetime: ReusableExecutionCatalogLifetime::StartupSealed,
            preparation: ReusableExecutionProgramPreparation::BeforeReadiness,
            on_demand_admission: ReusableExecutionOnDemandAdmission::AfterWarmup,
        })
    }

    pub fn on_demand(maximum_executables: usize) -> Result<Self, super::VNextError> {
        let mut plan = Self::new(maximum_executables)?;
        plan.catalog_lifetime = ReusableExecutionCatalogLifetime::OnDemandBounded;
        plan.preparation = ReusableExecutionProgramPreparation::OnDemand;
        Ok(plan)
    }

    /// Prepare real startup work before readiness, then retain bounded learning.
    pub fn startup_and_on_demand(maximum_executables: usize) -> Result<Self, super::VNextError> {
        let mut plan = Self::on_demand(maximum_executables)?;
        plan.preparation = ReusableExecutionProgramPreparation::BeforeReadiness;
        Ok(plan)
    }

    pub fn with_on_demand_admission(
        mut self,
        admission: ReusableExecutionOnDemandAdmission,
    ) -> Result<Self, super::VNextError> {
        if self.catalog_lifetime.is_startup_sealed() && !admission.is_after_warmup() {
            return Err(super::VNextError::InvalidExecutionPlan {
                reason: "on-demand capture admission requires a bounded on-demand catalog"
                    .to_owned(),
            });
        }
        self.on_demand_admission = admission;
        Ok(self)
    }

    pub const fn preparation(self) -> ReusableExecutionProgramPreparation {
        self.preparation
    }

    pub const fn on_demand_admission(self) -> ReusableExecutionOnDemandAdmission {
        self.on_demand_admission
    }

    pub const fn catalog_lifetime(self) -> ReusableExecutionCatalogLifetime {
        self.catalog_lifetime
    }

    pub const fn maximum_executables(self) -> usize {
        self.maximum_executables
    }
}

/// Opaque provider-owned topology identity for one reusable compute program.
///
/// The core aggregates these fixed-size values with node and provider identity.
/// Backends keep kernel-selection details private while the program catalog can
/// still reject a stale executable before any command is encoded or submitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct DeviceReusableExecutionTopologyFingerprint([u8; 32]);

impl DeviceReusableExecutionTopologyFingerprint {
    pub const fn from_sha256(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    pub const fn static_program() -> Self {
        Self([0; 32])
    }

    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

/// Runtime-local identity for one immutable reusable program.
///
/// The bucket binds execution topology and capacity, while the plan and lane
/// bind provider semantics and every lane-stable physical address. Request and
/// sequence identities are deliberately excluded because their live state is
/// supplied through explicit per-wave bindings.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct DeviceReusableExecutionProgramId {
    plan_hash: PlanHash,
    runtime_implementation_fingerprint: String,
    lane_id: ExecutionLaneId,
    bucket_id: ReusableExecutionBucketId,
    program_binding_layout_fingerprint: String,
    lane_stable_layout_fingerprint: String,
    lane_slot_id: u64,
    immediate_sequences: u32,
    immediate_tokens: u64,
    immediate_pages: u64,
    topology_fingerprint: DeviceReusableExecutionTopologyFingerprint,
}

impl DeviceReusableExecutionProgramId {
    pub fn new(
        plan_hash: PlanHash,
        runtime_implementation_fingerprint: String,
        lane_id: ExecutionLaneId,
        bucket_id: ReusableExecutionBucketId,
        program_binding_layout_fingerprint: String,
        lane_stable_layout_fingerprint: String,
        lane_slot_id: u64,
        immediate_sequences: u32,
        immediate_tokens: u64,
        immediate_pages: u64,
    ) -> Result<Self, VNextError> {
        let is_sha256 = |value: &str| {
            let digest = value.strip_prefix("sha256/").unwrap_or(value);
            digest.len() == 64
                && digest
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        };
        if !is_sha256(&runtime_implementation_fingerprint)
            || !is_sha256(&program_binding_layout_fingerprint)
            || !is_sha256(&lane_stable_layout_fingerprint)
            || immediate_sequences == 0
            || immediate_tokens == 0
        {
            return Err(VNextError::InvalidExecutionPlan {
                reason: "reusable execution program identity is incomplete or non-canonical"
                    .to_owned(),
            });
        }
        Ok(Self {
            plan_hash,
            runtime_implementation_fingerprint,
            lane_id,
            bucket_id,
            program_binding_layout_fingerprint,
            lane_stable_layout_fingerprint,
            lane_slot_id,
            immediate_sequences,
            immediate_tokens,
            immediate_pages,
            topology_fingerprint: DeviceReusableExecutionTopologyFingerprint::static_program(),
        })
    }

    pub fn with_topology_fingerprint(
        mut self,
        topology_fingerprint: DeviceReusableExecutionTopologyFingerprint,
    ) -> Self {
        self.topology_fingerprint = topology_fingerprint;
        self
    }

    pub fn plan_hash(&self) -> &PlanHash {
        &self.plan_hash
    }

    pub fn runtime_implementation_fingerprint(&self) -> &str {
        &self.runtime_implementation_fingerprint
    }

    pub const fn lane_id(&self) -> ExecutionLaneId {
        self.lane_id
    }

    pub fn bucket_id(&self) -> &ReusableExecutionBucketId {
        &self.bucket_id
    }

    pub fn program_binding_layout_fingerprint(&self) -> &str {
        &self.program_binding_layout_fingerprint
    }

    pub fn lane_stable_layout_fingerprint(&self) -> &str {
        &self.lane_stable_layout_fingerprint
    }

    pub const fn lane_slot_id(&self) -> u64 {
        self.lane_slot_id
    }

    pub const fn immediate_sequences(&self) -> u32 {
        self.immediate_sequences
    }

    pub const fn immediate_tokens(&self) -> u64 {
        self.immediate_tokens
    }

    pub const fn immediate_pages(&self) -> u64 {
        self.immediate_pages
    }

    pub const fn topology_fingerprint(&self) -> DeviceReusableExecutionTopologyFingerprint {
        self.topology_fingerprint
    }

    /// Stable identity used by detached execution evidence. This hashes every
    /// field that selects one exact resident program without serializing
    /// backend-private executable contents.
    pub fn fingerprint(&self) -> String {
        const DOMAIN: &[u8] = b"ferrum.runtime-vnext.reusable-program-id.v1\0";
        let mut digest = Sha256::new();
        digest.update(DOMAIN);
        for value in [
            self.plan_hash.as_str(),
            self.runtime_implementation_fingerprint.as_str(),
            self.bucket_id.as_str(),
            self.program_binding_layout_fingerprint.as_str(),
            self.lane_stable_layout_fingerprint.as_str(),
        ] {
            digest.update(
                u64::try_from(value.len())
                    .expect("validated reusable program identity strings fit u64")
                    .to_le_bytes(),
            );
            digest.update(value.as_bytes());
        }
        digest.update(self.lane_id.get().to_le_bytes());
        digest.update(self.lane_slot_id.to_le_bytes());
        digest.update(self.immediate_sequences.to_le_bytes());
        digest.update(self.immediate_tokens.to_le_bytes());
        digest.update(self.immediate_pages.to_le_bytes());
        digest.update(self.topology_fingerprint.as_bytes());
        format!("{:x}", digest.finalize())
    }
}

/// Core metadata attached to a full eager encoding while a backend prepares
/// reusable programs. The backend may publish a catalog entry only when every
/// referenced segment is resident and the observed node topology is stable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DeviceReusableExecutionCapture {
    program_id: DeviceReusableExecutionProgramId,
    node_count: u32,
    eager_boundary_node_indices: Box<[u32]>,
    per_wave_binding_node_indices: Box<[u32]>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    retained_plan_dependencies: Vec<RetainedPlanDependencyIdentity>,
}

impl DeviceReusableExecutionCapture {
    pub(crate) fn with_retained_plan_dependencies(
        mut self,
        identities: Vec<RetainedPlanDependencyIdentity>,
    ) -> Self {
        self.retained_plan_dependencies = identities;
        self
    }
    pub fn retained_plan_dependencies(&self) -> &[RetainedPlanDependencyIdentity] {
        &self.retained_plan_dependencies
    }

    pub fn new(
        program_id: DeviceReusableExecutionProgramId,
        node_count: u32,
        eager_boundary_node_indices: Vec<u32>,
        mut per_wave_binding_node_indices: Vec<u32>,
    ) -> Result<Self, VNextError> {
        if node_count == 0
            || eager_boundary_node_indices
                .windows(2)
                .any(|pair| pair[0] >= pair[1])
            || eager_boundary_node_indices
                .iter()
                .any(|node_index| *node_index >= node_count)
        {
            return Err(VNextError::InvalidExecutionPlan {
                reason: "reusable execution capture topology is empty or non-canonical".to_owned(),
            });
        }
        per_wave_binding_node_indices.sort_unstable();
        per_wave_binding_node_indices.dedup();
        if per_wave_binding_node_indices
            .iter()
            .any(|node_index| *node_index >= node_count)
        {
            return Err(VNextError::InvalidExecutionPlan {
                reason: "reusable execution binding node is outside the captured topology"
                    .to_owned(),
            });
        }
        Ok(Self {
            program_id,
            node_count,
            eager_boundary_node_indices: eager_boundary_node_indices.into_boxed_slice(),
            per_wave_binding_node_indices: per_wave_binding_node_indices.into_boxed_slice(),
            retained_plan_dependencies: Vec::new(),
        })
    }

    pub fn program_id(&self) -> &DeviceReusableExecutionProgramId {
        &self.program_id
    }

    pub const fn node_count(&self) -> u32 {
        self.node_count
    }

    pub fn eager_boundary_node_indices(&self) -> &[u32] {
        &self.eager_boundary_node_indices
    }

    pub fn per_wave_binding_node_indices(&self) -> &[u32] {
        &self.per_wave_binding_node_indices
    }
}

/// Exact reason why one replay-eligible plan node is absent from a resident
/// reusable executable. These rows preserve the cold-path failure class after
/// the backend publishes a partial product catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceReusableExecutionProgramGapReason {
    MissingComputeCommand,
    ProviderReplayKeyMissing,
    ReusableAddressScopeMissing,
    ReusableAddressScopeConflict,
    CaptureRejected,
    CachedCaptureRejected,
    WarmupRequired,
    AmortizationDeferred,
    QuiescenceDeferred,
    CapacityDeferred,
    Evicted,
    OutsidePreparation,
}

impl DeviceReusableExecutionProgramGapReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MissingComputeCommand => "missing_compute_command",
            Self::ProviderReplayKeyMissing => "provider_replay_key_missing",
            Self::ReusableAddressScopeMissing => "reusable_address_scope_missing",
            Self::ReusableAddressScopeConflict => "reusable_address_scope_conflict",
            Self::CaptureRejected => "capture_rejected",
            Self::CachedCaptureRejected => "cached_capture_rejected",
            Self::WarmupRequired => "warmup_required",
            Self::AmortizationDeferred => "amortization_deferred",
            Self::QuiescenceDeferred => "quiescence_deferred",
            Self::CapacityDeferred => "capacity_deferred",
            Self::Evicted => "evicted",
            Self::OutsidePreparation => "outside_preparation",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceReusableExecutionProgramState {
    Partial,
    DeterminismReady,
}

/// One classified replay-eligible gap in a partial reusable program.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct DeviceReusableExecutionProgramGap {
    node_index: u32,
    reason: DeviceReusableExecutionProgramGapReason,
}

impl DeviceReusableExecutionProgramGap {
    pub const fn new(node_index: u32, reason: DeviceReusableExecutionProgramGapReason) -> Self {
        Self { node_index, reason }
    }

    pub const fn node_index(self) -> u32 {
        self.node_index
    }

    pub const fn reason(self) -> DeviceReusableExecutionProgramGapReason {
        self.reason
    }
}

/// One contiguous node range owned by a resident backend executable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DeviceReusableExecutionSegment {
    ordinal: u32,
    start_node_index: u32,
    end_node_index: u32,
    logical_command_count: u32,
}

impl DeviceReusableExecutionSegment {
    pub fn new(
        ordinal: u32,
        start_node_index: u32,
        end_node_index: u32,
        logical_command_count: u32,
    ) -> Result<Self, VNextError> {
        if end_node_index <= start_node_index || logical_command_count == 0 {
            return Err(VNextError::InvalidExecutionPlan {
                reason: "reusable execution segment is empty".to_owned(),
            });
        }
        Ok(Self {
            ordinal,
            start_node_index,
            end_node_index,
            logical_command_count,
        })
    }

    pub const fn ordinal(&self) -> u32 {
        self.ordinal
    }

    pub const fn start_node_index(&self) -> u32 {
        self.start_node_index
    }

    pub const fn end_node_index(&self) -> u32 {
        self.end_node_index
    }

    pub const fn logical_command_count(&self) -> u32 {
        self.logical_command_count
    }

    pub const fn contains_node(&self, node_index: u32) -> bool {
        node_index >= self.start_node_index && node_index < self.end_node_index
    }
}

/// Catalog row assembled during backend preparation and published only after
/// that preparation window is sealed. A partial row may contain only typed
/// gaps; product requests can reference resident segments, while determinism
/// requires [`Self::is_determinism_ready`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DeviceReusableExecutionProgram {
    program_id: DeviceReusableExecutionProgramId,
    node_count: u32,
    eager_boundary_node_indices: Box<[u32]>,
    segments: Box<[DeviceReusableExecutionSegment]>,
    per_wave_binding_node_indices: Box<[u32]>,
    gaps: Box<[DeviceReusableExecutionProgramGap]>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    retained_plan_dependencies: Vec<RetainedPlanDependencyIdentity>,
}

impl DeviceReusableExecutionProgram {
    /// Reclassification (for example backend eviction) may change residency,
    /// never the immutable Plan prerequisites of this same typed program.
    pub fn reclassification_capture(&self) -> DeviceReusableExecutionCapture {
        DeviceReusableExecutionCapture {
            program_id: self.program_id.clone(),
            node_count: self.node_count,
            eager_boundary_node_indices: self.eager_boundary_node_indices.clone(),
            per_wave_binding_node_indices: self.per_wave_binding_node_indices.clone(),
            retained_plan_dependencies: self.retained_plan_dependencies.clone(),
        }
    }

    pub fn validate_retained_plan_dependency_seal(&self, next: &Self) -> Result<(), VNextError> {
        if self.program_id != next.program_id
            || self.retained_plan_dependencies != next.retained_plan_dependencies
        {
            return Err(VNextError::InvalidExecutionPlan {
                reason: "resident program changed its retained Plan dependency seal".to_owned(),
            });
        }
        Ok(())
    }

    pub fn retained_plan_dependencies(&self) -> &[RetainedPlanDependencyIdentity] {
        &self.retained_plan_dependencies
    }

    pub fn new(
        capture: &DeviceReusableExecutionCapture,
        segments: Vec<DeviceReusableExecutionSegment>,
        mut per_wave_binding_node_indices: Vec<u32>,
        gaps: Vec<DeviceReusableExecutionProgramGap>,
    ) -> Result<Self, VNextError> {
        if (segments.is_empty() && gaps.is_empty())
            || segments
                .iter()
                .enumerate()
                .any(|(ordinal, segment)| segment.ordinal() as usize != ordinal)
            || segments
                .windows(2)
                .any(|pair| pair[0].end_node_index() > pair[1].start_node_index())
        {
            return Err(VNextError::InvalidExecutionPlan {
                reason: "reusable execution program segments are empty, unordered, or overlap"
                    .to_owned(),
            });
        }
        let node_count = capture.node_count() as usize;
        let mut coverage = vec![0_u8; node_count];
        for node_index in capture.eager_boundary_node_indices() {
            coverage[*node_index as usize] = 1;
        }
        for segment in &segments {
            let start = segment.start_node_index() as usize;
            let end = segment.end_node_index() as usize;
            let Some(range) = coverage.get_mut(start..end) else {
                return Err(VNextError::InvalidExecutionPlan {
                    reason: "reusable execution segment is outside the captured topology"
                        .to_owned(),
                });
            };
            if range.iter().any(|marker| *marker != 0) {
                return Err(VNextError::InvalidExecutionPlan {
                    reason: "reusable execution segment overlaps an eager boundary or another classification"
                        .to_owned(),
                });
            }
            range.fill(2);
        }
        if gaps
            .windows(2)
            .any(|pair| pair[0].node_index() >= pair[1].node_index())
        {
            return Err(VNextError::InvalidExecutionPlan {
                reason: "reusable execution program gaps are unordered or duplicated".to_owned(),
            });
        }
        for gap in &gaps {
            let Some(marker) = coverage.get_mut(gap.node_index() as usize) else {
                return Err(VNextError::InvalidExecutionPlan {
                    reason: "reusable execution program gap is outside the captured topology"
                        .to_owned(),
                });
            };
            if *marker != 0 {
                return Err(VNextError::InvalidExecutionPlan {
                    reason: "reusable execution program gap overlaps a resident segment or eager boundary"
                        .to_owned(),
                });
            }
            *marker = 3;
        }
        if coverage.iter().any(|marker| *marker == 0) {
            return Err(VNextError::InvalidExecutionPlan {
                reason: "reusable execution program does not classify every captured topology node"
                    .to_owned(),
            });
        }
        per_wave_binding_node_indices.sort_unstable();
        per_wave_binding_node_indices.dedup();
        if per_wave_binding_node_indices.iter().any(|node_index| {
            !segments
                .iter()
                .any(|segment| segment.contains_node(*node_index))
        }) {
            return Err(VNextError::InvalidExecutionPlan {
                reason: "reusable execution binding node is outside every resident segment"
                    .to_owned(),
            });
        }
        Ok(Self {
            program_id: capture.program_id().clone(),
            node_count: capture.node_count(),
            eager_boundary_node_indices: capture
                .eager_boundary_node_indices()
                .to_vec()
                .into_boxed_slice(),
            segments: segments.into_boxed_slice(),
            per_wave_binding_node_indices: per_wave_binding_node_indices.into_boxed_slice(),
            gaps: gaps.into_boxed_slice(),
            retained_plan_dependencies: capture.retained_plan_dependencies.clone(),
        })
    }

    pub fn program_id(&self) -> &DeviceReusableExecutionProgramId {
        &self.program_id
    }

    pub const fn node_count(&self) -> u32 {
        self.node_count
    }

    pub fn eager_boundary_node_indices(&self) -> &[u32] {
        &self.eager_boundary_node_indices
    }

    pub fn segments(&self) -> &[DeviceReusableExecutionSegment] {
        &self.segments
    }

    pub fn per_wave_binding_node_indices(&self) -> &[u32] {
        &self.per_wave_binding_node_indices
    }

    pub fn gaps(&self) -> &[DeviceReusableExecutionProgramGap] {
        &self.gaps
    }

    pub const fn state(&self) -> DeviceReusableExecutionProgramState {
        if self.gaps.is_empty() {
            DeviceReusableExecutionProgramState::DeterminismReady
        } else {
            DeviceReusableExecutionProgramState::Partial
        }
    }

    pub fn has_resident_segments(&self) -> bool {
        !self.segments.is_empty()
    }

    pub fn is_determinism_ready(&self) -> bool {
        self.state() == DeviceReusableExecutionProgramState::DeterminismReady
    }
}

/// One exact invocation of a segment from the sealed reusable program catalog.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DeviceReusableExecutionInvocation {
    program_id: DeviceReusableExecutionProgramId,
    segment: DeviceReusableExecutionSegment,
    participant_count: u32,
    token_count: u64,
}

impl DeviceReusableExecutionInvocation {
    pub fn new(
        program_id: DeviceReusableExecutionProgramId,
        segment: DeviceReusableExecutionSegment,
        participant_count: u32,
        token_count: u64,
    ) -> Result<Self, VNextError> {
        if participant_count == 0
            || token_count == 0
            || program_id.immediate_sequences() != participant_count
            || program_id.immediate_tokens() != token_count
        {
            return Err(VNextError::InvalidExecutionPlan {
                reason: "reusable execution invocation differs from its program work shape"
                    .to_owned(),
            });
        }
        Ok(Self {
            program_id,
            segment,
            participant_count,
            token_count,
        })
    }

    pub fn program_id(&self) -> &DeviceReusableExecutionProgramId {
        &self.program_id
    }

    pub const fn segment(&self) -> &DeviceReusableExecutionSegment {
        &self.segment
    }

    pub const fn participant_count(&self) -> u32 {
        self.participant_count
    }

    pub const fn token_count(&self) -> u64 {
        self.token_count
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceReusableExecutionPreparationState {
    Unsupported,
    Preparing,
    Ready,
}

/// Backend receipt for the configured preparation lifecycle.
///
/// Startup preparation transitions through `Preparing` to `Ready`; the declared
/// catalog lifetime determines whether later capture remains possible.
/// On-demand preparation starts `Ready` with an empty bounded cache and may
/// prepare recurring real work after its warmup completes. The device plan
/// declares which lifecycle applies; readiness alone does not authorize capture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct DeviceReusableExecutionPreparation {
    state: DeviceReusableExecutionPreparationState,
    #[serde(skip_serializing_if = "ReusableExecutionCatalogLifetime::is_startup_sealed")]
    catalog_lifetime: ReusableExecutionCatalogLifetime,
    maximum_executables: u64,
    resident_executables: u64,
    rejected_executables: u64,
    captured_executables: u64,
    uploaded_executables: u64,
    capacity_deferred_executables: u64,
}

impl DeviceReusableExecutionPreparation {
    pub const fn unsupported() -> Self {
        Self {
            state: DeviceReusableExecutionPreparationState::Unsupported,
            catalog_lifetime: ReusableExecutionCatalogLifetime::StartupSealed,
            maximum_executables: 0,
            resident_executables: 0,
            rejected_executables: 0,
            captured_executables: 0,
            uploaded_executables: 0,
            capacity_deferred_executables: 0,
        }
    }

    pub fn preparing(plan: DeviceReusableExecutionPlan) -> Self {
        Self {
            state: DeviceReusableExecutionPreparationState::Preparing,
            catalog_lifetime: plan.catalog_lifetime(),
            maximum_executables: u64::try_from(plan.maximum_executables()).unwrap_or(u64::MAX),
            ..Self::unsupported()
        }
    }

    pub fn preparing_with_progress(
        plan: DeviceReusableExecutionPlan,
        resident_executables: usize,
        rejected_executables: usize,
        captured_executables: u64,
        uploaded_executables: u64,
        capacity_deferred_executables: u64,
    ) -> Result<Self, super::VNextError> {
        Self::with_progress(
            DeviceReusableExecutionPreparationState::Preparing,
            plan,
            resident_executables,
            rejected_executables,
            captured_executables,
            uploaded_executables,
            capacity_deferred_executables,
        )
    }

    pub fn ready(
        plan: DeviceReusableExecutionPlan,
        resident_executables: usize,
        rejected_executables: usize,
        captured_executables: u64,
        uploaded_executables: u64,
        capacity_deferred_executables: u64,
    ) -> Result<Self, super::VNextError> {
        Self::with_progress(
            DeviceReusableExecutionPreparationState::Ready,
            plan,
            resident_executables,
            rejected_executables,
            captured_executables,
            uploaded_executables,
            capacity_deferred_executables,
        )
    }

    fn with_progress(
        state: DeviceReusableExecutionPreparationState,
        plan: DeviceReusableExecutionPlan,
        resident_executables: usize,
        rejected_executables: usize,
        captured_executables: u64,
        uploaded_executables: u64,
        capacity_deferred_executables: u64,
    ) -> Result<Self, super::VNextError> {
        if resident_executables > plan.maximum_executables()
            || uploaded_executables < u64::try_from(resident_executables).unwrap_or(u64::MAX)
            || captured_executables < uploaded_executables
        {
            return Err(super::VNextError::InvalidExecutionPlan {
                reason: "reusable execution preparation receipt is internally inconsistent"
                    .to_owned(),
            });
        }
        Ok(Self {
            state,
            catalog_lifetime: plan.catalog_lifetime(),
            maximum_executables: u64::try_from(plan.maximum_executables()).unwrap_or(u64::MAX),
            resident_executables: u64::try_from(resident_executables).unwrap_or(u64::MAX),
            rejected_executables: u64::try_from(rejected_executables).unwrap_or(u64::MAX),
            captured_executables,
            uploaded_executables,
            capacity_deferred_executables,
        })
    }

    pub const fn state(self) -> DeviceReusableExecutionPreparationState {
        self.state
    }

    pub const fn catalog_lifetime(self) -> ReusableExecutionCatalogLifetime {
        self.catalog_lifetime
    }

    pub const fn maximum_executables(self) -> u64 {
        self.maximum_executables
    }

    pub const fn resident_executables(self) -> u64 {
        self.resident_executables
    }

    pub const fn rejected_executables(self) -> u64 {
        self.rejected_executables
    }

    pub const fn captured_executables(self) -> u64 {
        self.captured_executables
    }

    pub const fn uploaded_executables(self) -> u64 {
        self.uploaded_executables
    }

    pub const fn capacity_deferred_executables(self) -> u64 {
        self.capacity_deferred_executables
    }
}

impl DeviceReusableExecutionTrim {
    pub fn new(released_executables: usize, released_rejections: usize) -> Self {
        Self {
            released_executables: u64::try_from(released_executables).unwrap_or(u64::MAX),
            released_rejections: u64::try_from(released_rejections).unwrap_or(u64::MAX),
        }
    }

    pub const fn released_executables(self) -> u64 {
        self.released_executables
    }

    pub const fn released_rejections(self) -> u64 {
        self.released_rejections
    }
}

/// Diagnostic-only sink for backend submission attribution.
///
/// `ENABLED = false` is the compile-time off path: a backend must not read a
/// clock or call `record_device_submission` in that specialization. Enabled
/// implementations run on the submission thread and must not block, allocate,
/// or panic.
pub trait DeviceSubmissionTimingSink: Send + Sync {
    const ENABLED: bool;

    fn record_device_submission(&self, stage: DeviceSubmissionStage, elapsed: Duration);

    /// One entered enqueue call, including a call that returns an error.
    /// `wall` uses the host monotonic clock; `thread_cpu` is optional CPU time
    /// from the calling thread over that call's measurement envelope. Missing
    /// CPU timing must remain unavailable rather than being reported as zero.
    /// Backends must skip both clocks and this callback when `ENABLED = false`.
    fn record_device_enqueue(
        &self,
        _stage: DeviceEnqueueStage,
        _wall: Duration,
        _thread_cpu: Option<Duration>,
    ) {
    }

    fn record_reusable_execution(&self, _observation: DeviceReusableExecutionObservation) {}

    /// One submission's actual backend preparation, before command enqueue.
    /// The borrowed identity is diagnostic only; callbacks must not retain it.
    fn record_reusable_preparation(
        &self,
        _program_id: Option<&DeviceReusableExecutionProgramId>,
        _capture_allowed: bool,
        _observation: DeviceReusableExecutionObservation,
    ) {
    }

    /// The actual node gaps before an on-demand empty program is discarded.
    fn record_reusable_program_gaps(
        &self,
        _program_id: &DeviceReusableExecutionProgramId,
        _gaps: &[DeviceReusableExecutionProgramGap],
    ) {
    }
}

pub struct DisabledDeviceSubmissionTimingSink;

impl DeviceSubmissionTimingSink for DisabledDeviceSubmissionTimingSink {
    const ENABLED: bool = false;

    fn record_device_submission(&self, _stage: DeviceSubmissionStage, _elapsed: Duration) {
        unreachable!("disabled device submission timing cannot record")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceTimingUnavailableReason {
    BackendUnsupported,
    BackendMeasurementFailed,
    DurationOverflow,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "status", content = "detail")]
pub enum DeviceTimingMeasurement<T> {
    NotRequested,
    Measured(T),
    Unavailable(DeviceTimingUnavailableReason),
}

impl<T> DeviceTimingMeasurement<T> {
    pub const fn measured(&self) -> Option<&T> {
        match self {
            Self::Measured(measured) => Some(measured),
            Self::NotRequested | Self::Unavailable(_) => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceTimingClock {
    DeviceEventElapsed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceExecutionTiming {
    elapsed_ns: u64,
    clock: DeviceTimingClock,
}

impl DeviceExecutionTiming {
    pub const fn device_event_elapsed(elapsed_ns: u64) -> Self {
        Self {
            elapsed_ns,
            clock: DeviceTimingClock::DeviceEventElapsed,
        }
    }

    pub const fn elapsed_ns(self) -> u64 {
        self.elapsed_ns
    }

    pub const fn clock(self) -> DeviceTimingClock {
        self.clock
    }
}

/// One backend-counter interval relative to the first sampled command in an
/// exact submission. Intervals remain in a device elapsed-time domain; they
/// must not be subtracted from host timestamps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceExecutionIntervalKind {
    Compute,
    Transfer,
    /// Device ordering work, such as waiting on a previously published event.
    Dependency,
}

impl DeviceExecutionIntervalKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Compute => "compute",
            Self::Transfer => "transfer",
            Self::Dependency => "dependency",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct DeviceExecutionInterval {
    kind: DeviceExecutionIntervalKind,
    start_offset_ns: u64,
    end_offset_ns: u64,
    subwork_id: Option<&'static str>,
}

impl DeviceExecutionInterval {
    pub fn new(
        kind: DeviceExecutionIntervalKind,
        start_offset_ns: u64,
        end_offset_ns: u64,
    ) -> Option<Self> {
        (end_offset_ns > start_offset_ns).then_some(Self {
            kind,
            start_offset_ns,
            end_offset_ns,
            subwork_id: None,
        })
    }

    pub fn new_labeled(
        kind: DeviceExecutionIntervalKind,
        start_offset_ns: u64,
        end_offset_ns: u64,
        subwork_id: &'static str,
    ) -> Option<Self> {
        (!subwork_id.is_empty() && end_offset_ns > start_offset_ns).then_some(Self {
            kind,
            start_offset_ns,
            end_offset_ns,
            subwork_id: Some(subwork_id),
        })
    }

    pub const fn kind(self) -> DeviceExecutionIntervalKind {
        self.kind
    }

    pub const fn start_offset_ns(self) -> u64 {
        self.start_offset_ns
    }

    pub const fn end_offset_ns(self) -> u64 {
        self.end_offset_ns
    }

    pub const fn subwork_id(self) -> Option<&'static str> {
        self.subwork_id
    }

    pub const fn elapsed_ns(self) -> u64 {
        self.end_offset_ns - self.start_offset_ns
    }
}

/// Backend-counter timing for one command entry in a core-owned submission.
/// A command may own multiple physical encoder intervals, for example a
/// gather-compute-scatter implementation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DeviceCommandExecutionTiming {
    command_index: u32,
    intervals: Box<[DeviceExecutionInterval]>,
    elapsed_ns: u64,
}

impl DeviceCommandExecutionTiming {
    pub fn new(command_index: u32, intervals: Vec<DeviceExecutionInterval>) -> Option<Self> {
        if intervals.is_empty()
            || intervals
                .windows(2)
                .any(|pair| pair[0].end_offset_ns() > pair[1].start_offset_ns())
        {
            return None;
        }
        let elapsed_ns = intervals.iter().try_fold(0_u64, |total, interval| {
            total.checked_add(interval.elapsed_ns())
        })?;
        Some(Self {
            command_index,
            intervals: intervals.into_boxed_slice(),
            elapsed_ns,
        })
    }

    pub const fn command_index(&self) -> u32 {
        self.command_index
    }

    pub fn intervals(&self) -> &[DeviceExecutionInterval] {
        &self.intervals
    }

    pub fn elapsed_ns(&self) -> u64 {
        self.elapsed_ns
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceExecutionSpanKind {
    EagerCommand,
    ReusableExecutable,
}

impl DeviceExecutionSpanKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EagerCommand => "eager_command",
            Self::ReusableExecutable => "reusable_executable",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case", tag = "status", content = "detail")]
pub enum DeviceExecutionSpanMeasurement {
    Measured {
        intervals: Box<[DeviceExecutionInterval]>,
        elapsed_ns: u64,
    },
    Unavailable(DeviceTimingUnavailableReason),
}

impl DeviceExecutionSpanMeasurement {
    pub fn measured(intervals: Vec<DeviceExecutionInterval>) -> Option<Self> {
        if intervals.is_empty()
            || intervals
                .windows(2)
                .any(|pair| pair[0].end_offset_ns() > pair[1].start_offset_ns())
        {
            return None;
        }
        let elapsed_ns = intervals.iter().try_fold(0_u64, |total, interval| {
            total.checked_add(interval.elapsed_ns())
        })?;
        Some(Self::Measured {
            intervals: intervals.into_boxed_slice(),
            elapsed_ns,
        })
    }

    pub const fn unavailable(reason: DeviceTimingUnavailableReason) -> Self {
        Self::Unavailable(reason)
    }

    pub fn intervals(&self) -> Option<&[DeviceExecutionInterval]> {
        match self {
            Self::Measured { intervals, .. } => Some(intervals),
            Self::Unavailable(_) => None,
        }
    }

    pub const fn elapsed_ns(&self) -> Option<u64> {
        match self {
            Self::Measured { elapsed_ns, .. } => Some(*elapsed_ns),
            Self::Unavailable(_) => None,
        }
    }

    pub const fn unavailable_reason(&self) -> Option<DeviceTimingUnavailableReason> {
        match self {
            Self::Measured { .. } => None,
            Self::Unavailable(reason) => Some(*reason),
        }
    }
}

/// One physical device interval owner inside an exact submission.
///
/// Eager spans own one core command. Reusable executable spans own one
/// contiguous command range, because a single CUDA graph launch cannot be
/// truthfully duplicated across each logical command it contains.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DeviceSubmissionExecutionSpan {
    start_command_index: u32,
    end_command_index: u32,
    kind: DeviceExecutionSpanKind,
    measurement: DeviceExecutionSpanMeasurement,
    #[serde(skip_serializing_if = "Option::is_none")]
    reusable_executable_fingerprint: Option<Box<str>>,
}

impl DeviceSubmissionExecutionSpan {
    pub fn measured(
        start_command_index: u32,
        end_command_index: u32,
        kind: DeviceExecutionSpanKind,
        intervals: Vec<DeviceExecutionInterval>,
    ) -> Option<Self> {
        let measurement = DeviceExecutionSpanMeasurement::measured(intervals)?;
        Self::new(start_command_index, end_command_index, kind, measurement)
    }

    pub fn unavailable(
        start_command_index: u32,
        end_command_index: u32,
        kind: DeviceExecutionSpanKind,
        reason: DeviceTimingUnavailableReason,
    ) -> Option<Self> {
        Self::new(
            start_command_index,
            end_command_index,
            kind,
            DeviceExecutionSpanMeasurement::unavailable(reason),
        )
    }

    fn new(
        start_command_index: u32,
        end_command_index: u32,
        kind: DeviceExecutionSpanKind,
        measurement: DeviceExecutionSpanMeasurement,
    ) -> Option<Self> {
        if end_command_index <= start_command_index
            || (kind == DeviceExecutionSpanKind::EagerCommand
                && end_command_index != start_command_index.checked_add(1)?)
        {
            return None;
        }
        Some(Self {
            start_command_index,
            end_command_index,
            kind,
            measurement,
            reusable_executable_fingerprint: None,
        })
    }

    pub fn with_reusable_executable_fingerprint(mut self, fingerprint: String) -> Option<Self> {
        if self.kind != DeviceExecutionSpanKind::ReusableExecutable
            || fingerprint.len() != 64
            || !fingerprint
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        {
            return None;
        }
        self.reusable_executable_fingerprint = Some(fingerprint.into_boxed_str());
        Some(self)
    }

    fn from_command(command: DeviceCommandExecutionTiming) -> Option<Self> {
        let end_command_index = command.command_index.checked_add(1)?;
        Self::measured(
            command.command_index,
            end_command_index,
            DeviceExecutionSpanKind::EagerCommand,
            command.intervals.into_vec(),
        )
    }

    pub const fn start_command_index(&self) -> u32 {
        self.start_command_index
    }

    pub const fn end_command_index(&self) -> u32 {
        self.end_command_index
    }

    pub const fn command_count(&self) -> u32 {
        self.end_command_index - self.start_command_index
    }

    pub const fn kind(&self) -> DeviceExecutionSpanKind {
        self.kind
    }

    pub const fn measurement(&self) -> &DeviceExecutionSpanMeasurement {
        &self.measurement
    }

    pub fn reusable_executable_fingerprint(&self) -> Option<&str> {
        self.reusable_executable_fingerprint.as_deref()
    }

    pub const fn contains_command(&self, command_index: u32) -> bool {
        command_index >= self.start_command_index && command_index < self.end_command_index
    }
}

/// Terminal backend-counter evidence for one exact submission. Physical spans
/// cover every core command exactly once, remain ordered, and may explicitly
/// mark a range unavailable without discarding measured sibling spans.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DeviceSubmissionExecutionTiming {
    command_count: u32,
    spans: Box<[DeviceSubmissionExecutionSpan]>,
}

impl DeviceSubmissionExecutionTiming {
    pub fn new(commands: Vec<DeviceCommandExecutionTiming>) -> Option<Self> {
        let command_count = commands.last()?.command_index().checked_add(1)?;
        let spans = commands
            .into_iter()
            .map(DeviceSubmissionExecutionSpan::from_command)
            .collect::<Option<Vec<_>>>()?;
        Self::from_spans(command_count, spans)
    }

    pub fn from_spans(
        command_count: u32,
        spans: Vec<DeviceSubmissionExecutionSpan>,
    ) -> Option<Self> {
        if command_count == 0 || spans.is_empty() {
            return None;
        }
        let mut expected_start = 0_u32;
        for span in &spans {
            if span.start_command_index() != expected_start
                || span.end_command_index() > command_count
            {
                return None;
            }
            expected_start = span.end_command_index();
        }
        if expected_start != command_count {
            return None;
        }
        Some(Self {
            command_count,
            spans: spans.into_boxed_slice(),
        })
    }

    pub const fn command_count(&self) -> u32 {
        self.command_count
    }

    pub fn spans(&self) -> &[DeviceSubmissionExecutionSpan] {
        &self.spans
    }

    pub fn span_for_command(&self, command_index: u32) -> Option<&DeviceSubmissionExecutionSpan> {
        let index = self
            .spans
            .partition_point(|span| span.end_command_index() <= command_index);
        self.spans
            .get(index)
            .filter(|span| span.contains_command(command_index))
    }
}

/// A terminal and its optional backend clock evidence are inseparable. This
/// prevents timing from being queried before the exact fence proves quiescence.
#[derive(Debug, Serialize)]
#[must_use = "a device terminal receipt owns exact fence timing evidence"]
pub struct DeviceTerminalReceipt<E> {
    terminal: DeviceTerminal<E>,
    execution_timing: DeviceTimingMeasurement<DeviceExecutionTiming>,
    submission_timing: DeviceTimingMeasurement<DeviceSubmissionExecutionTiming>,
}

impl<E> DeviceTerminalReceipt<E> {
    pub fn unprofiled(terminal: DeviceTerminal<E>) -> Self {
        Self {
            terminal,
            execution_timing: DeviceTimingMeasurement::NotRequested,
            submission_timing: DeviceTimingMeasurement::NotRequested,
        }
    }

    pub fn profiled(
        terminal: DeviceTerminal<E>,
        execution_timing: DeviceTimingMeasurement<DeviceExecutionTiming>,
    ) -> Self {
        Self {
            terminal,
            execution_timing,
            submission_timing: DeviceTimingMeasurement::NotRequested,
        }
    }

    pub fn profiled_with_submission_timing(
        terminal: DeviceTerminal<E>,
        execution_timing: DeviceTimingMeasurement<DeviceExecutionTiming>,
        submission_timing: DeviceTimingMeasurement<DeviceSubmissionExecutionTiming>,
    ) -> Self {
        Self {
            terminal,
            execution_timing,
            submission_timing,
        }
    }

    pub const fn terminal(&self) -> &DeviceTerminal<E> {
        &self.terminal
    }

    pub const fn execution_timing(&self) -> &DeviceTimingMeasurement<DeviceExecutionTiming> {
        &self.execution_timing
    }

    pub const fn submission_timing(
        &self,
    ) -> &DeviceTimingMeasurement<DeviceSubmissionExecutionTiming> {
        &self.submission_timing
    }

    pub fn into_parts(
        self,
    ) -> (
        DeviceTerminal<E>,
        DeviceTimingMeasurement<DeviceExecutionTiming>,
        DeviceTimingMeasurement<DeviceSubmissionExecutionTiming>,
    ) {
        (self.terminal, self.execution_timing, self.submission_timing)
    }
}

/// A submit failure that guarantees no device-visible work was enqueued.
///
/// This wrapper is deliberately distinct from an arbitrary runtime error:
/// only this outcome may release prepared resources or authorize an exact
/// retry without first reaching a fence terminal state.
#[derive(Debug, Serialize)]
#[must_use = "a definitely-not-submitted failure owns the only safe retry classification"]
pub struct DefinitelyNotSubmitted<E> {
    error: E,
}

impl<E> DefinitelyNotSubmitted<E> {
    pub fn new(error: E) -> Self {
        Self { error }
    }

    pub fn error(&self) -> &E {
        &self.error
    }

    pub fn into_error(self) -> E {
        self.error
    }
}

/// A quiescent device terminal. Both variants prove that command-owned
/// buffers are no longer accessed by the device.
#[derive(Debug, Serialize)]
#[serde(rename_all = "snake_case", tag = "status", content = "error")]
#[must_use = "a device terminal determines whether in-flight resources are release-safe"]
pub enum DeviceTerminal<E> {
    Succeeded,
    FailedButQuiescent(E),
}

impl<E> DeviceTerminal<E> {
    pub const fn is_succeeded(&self) -> bool {
        matches!(self, Self::Succeeded)
    }
}

/// Non-blocking fence observation. An indeterminate query retains the fence
/// and routes ownership to blocking recovery; it is not a terminal failure.
#[derive(Debug, Serialize)]
#[serde(rename_all = "snake_case", tag = "status", content = "detail")]
#[must_use = "a fence query must preserve pending or indeterminate ownership"]
pub enum FenceQuery<E> {
    Pending,
    Terminal(DeviceTerminalReceipt<E>),
    Indeterminate(E),
}

impl<E> FenceQuery<E> {
    pub const fn is_pending(&self) -> bool {
        matches!(self, Self::Pending)
    }
}

/// Blocking wait could not prove fence quiescence. The fence and all
/// in-flight ownership must remain retained for lane recovery or quarantine.
#[derive(Debug, Serialize)]
#[must_use = "an indeterminate fence retains recovery and quarantine ownership"]
pub struct FenceIndeterminate<E> {
    error: E,
}

impl<E> FenceIndeterminate<E> {
    pub fn new(error: E) -> Self {
        Self { error }
    }

    pub fn error(&self) -> &E {
        &self.error
    }

    pub fn into_error(self) -> E {
        self.error
    }
}

/// Backend-provided description of one device error. The backend cannot pick
/// a failure domain or execution identity; core attaches both after checking
/// the concrete runtime device.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DeviceErrorReport {
    failure: FailureEnvelope,
}

/// Classification of a failed `DeviceRuntime::allocate` call only. Capacity
/// proves that this call created no live buffer and submitted no inference
/// work. A generic retryable error or a failure during synchronization is not
/// sufficient evidence; backends must opt in using their native error type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceAllocationFailureKind {
    Capacity,
    Unrecoverable,
}

impl DeviceErrorReport {
    pub fn new(
        code: impl Into<String>,
        message: impl Into<String>,
        retryable: bool,
    ) -> Result<Self, VNextError> {
        Ok(Self {
            failure: FailureEnvelope::new(FailureDomain::Device, code, message, retryable)?,
        })
    }

    pub fn code(&self) -> &str {
        self.failure.code()
    }

    pub fn message(&self) -> &str {
        self.failure.message()
    }

    pub const fn retryable(&self) -> bool {
        self.failure.retryable()
    }

    fn into_failure(self) -> FailureEnvelope {
        self.failure
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct HostTransferLayout {
    element_type: ElementType,
    element_count: u64,
}

impl HostTransferLayout {
    pub fn new(element_type: ElementType, element_count: u64) -> Result<Self, super::VNextError> {
        if element_count == 0
            || element_count
                .checked_mul(element_type.size_bytes())
                .is_none()
        {
            return Err(super::VNextError::InvalidExecutionPlan {
                reason: "host transfer layout is empty or overflows u64".to_owned(),
            });
        }
        Ok(Self {
            element_type,
            element_count,
        })
    }

    pub fn byte_len(self) -> Result<u64, super::VNextError> {
        self.element_count
            .checked_mul(self.element_type.size_bytes())
            .ok_or_else(|| super::VNextError::InvalidExecutionPlan {
                reason: "host transfer byte count overflows u64".to_owned(),
            })
    }

    pub fn validate_bytes(self, bytes: usize) -> Result<(), super::VNextError> {
        if self.byte_len()? != bytes as u64 {
            return Err(super::VNextError::InvalidExecutionPlan {
                reason: "host transfer byte count does not match its element layout".to_owned(),
            });
        }
        Ok(())
    }

    pub fn element_type(self) -> ElementType {
        self.element_type
    }

    pub fn element_count(self) -> u64 {
        self.element_count
    }
}

/// Semantic phase of one command inside a core-owned submission batch.
///
/// Backends may use this phase to compile reusable device executables, but
/// they must preserve the original ordering and may only reuse `Compute`
/// commands whose backend provider supplied an exact replay contract.
/// Initialization, dynamic binding, and result binding commands are explicit
/// eager barriers: replaying them can reset live state, reuse stale request
/// data, or write results into an earlier request's backing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceCommandPhase {
    Initialization,
    DynamicBinding,
    Compute,
    ResultBinding,
}

/// Stable operation identity for backend-native work attribution.
///
/// This identity is emitted into replay, determinism, and profile artifacts,
/// so it must remain portable across filesystems and analysis tools. Human
/// display labels belong in backend errors rather than this field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct DeviceNativeOperationId(&'static str);

impl DeviceNativeOperationId {
    pub const MAX_BYTES: usize = 256;

    pub const fn new(value: &'static str) -> Option<Self> {
        let bytes = value.as_bytes();
        if bytes.is_empty() || bytes.len() > Self::MAX_BYTES {
            return None;
        }
        let mut index = 0;
        while index < bytes.len() {
            let byte = bytes[index];
            if !matches!(
                byte,
                b'a'..=b'z'
                    | b'A'..=b'Z'
                    | b'0'..=b'9'
                    | b'.'
                    | b'_'
                    | b':'
                    | b'/'
                    | b'-'
            ) {
                return None;
            }
            index += 1;
        }
        Some(Self(value))
    }

    pub const fn as_str(self) -> &'static str {
        self.0
    }

    const fn built_in(value: &'static str) -> Self {
        match Self::new(value) {
            Some(identity) => identity,
            None => panic!("built-in native operation identity must be portable"),
        }
    }
}

pub const DEVICE_COPY_NATIVE_OPERATION_ID: DeviceNativeOperationId =
    DeviceNativeOperationId::built_in("device.copy");
pub const HOST_UPLOAD_NATIVE_OPERATION_ID: DeviceNativeOperationId =
    DeviceNativeOperationId::built_in("host.upload");
pub const DEVICE_ZERO_NATIVE_OPERATION_ID: DeviceNativeOperationId =
    DeviceNativeOperationId::built_in("device.zero");

/// Backend-observed physical work for one core-owned command entry.
///
/// Rows are created only when core explicitly requests attribution. The node
/// index is issued by core and binds backend work back to the immutable plan;
/// backend labels and counters carry observation only and grant no execution
/// authority.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DeviceNativeWorkAttribution {
    command_index: u32,
    node_index: Option<u32>,
    command_phase: DeviceCommandPhase,
    native_op_id: DeviceNativeOperationId,
    execution_path: DeviceExecutionPath,
    batching_form: DeviceBatchingForm,
    participant_start: u32,
    participant_count: u32,
    work: DeviceLogicalWork,
    compute_dispatch_count: u64,
    transfer_command_count: u64,
    dependency_wait_count: u64,
    reusable_graph_node_count: Option<u64>,
}

impl DeviceNativeWorkAttribution {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        command_index: u32,
        node_index: Option<u32>,
        command_phase: DeviceCommandPhase,
        native_op_id: DeviceNativeOperationId,
        execution_path: DeviceExecutionPath,
        batching_form: DeviceBatchingForm,
        participant_count: u32,
        token_count: u64,
        compute_dispatch_count: u64,
        transfer_command_count: u64,
        reusable_graph_node_count: Option<u64>,
    ) -> Option<Self> {
        Self::with_participant_range(
            command_index,
            node_index,
            command_phase,
            native_op_id,
            execution_path,
            batching_form,
            0,
            participant_count,
            token_count,
            compute_dispatch_count,
            transfer_command_count,
            reusable_graph_node_count,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_participant_range(
        command_index: u32,
        node_index: Option<u32>,
        command_phase: DeviceCommandPhase,
        native_op_id: DeviceNativeOperationId,
        execution_path: DeviceExecutionPath,
        batching_form: DeviceBatchingForm,
        participant_start: u32,
        participant_count: u32,
        token_count: u64,
        compute_dispatch_count: u64,
        transfer_command_count: u64,
        reusable_graph_node_count: Option<u64>,
    ) -> Option<Self> {
        Self::with_participant_range_and_dependencies(
            command_index,
            node_index,
            command_phase,
            native_op_id,
            execution_path,
            batching_form,
            participant_start,
            participant_count,
            token_count,
            compute_dispatch_count,
            transfer_command_count,
            reusable_graph_node_count,
            0,
        )
    }

    /// Observe an eager dynamic binding's actual dependency waits after enqueue.
    ///
    /// Dependency waits carry no logical node or participant work. Conditional
    /// preparation may also enqueue compute and transfers; those counters must
    /// describe the work actually enqueued, not a preflight declaration.
    #[allow(clippy::too_many_arguments)]
    pub fn with_participant_range_and_dependencies(
        command_index: u32,
        node_index: Option<u32>,
        command_phase: DeviceCommandPhase,
        native_op_id: DeviceNativeOperationId,
        execution_path: DeviceExecutionPath,
        batching_form: DeviceBatchingForm,
        participant_start: u32,
        participant_count: u32,
        token_count: u64,
        compute_dispatch_count: u64,
        transfer_command_count: u64,
        reusable_graph_node_count: Option<u64>,
        dependency_wait_count: u64,
    ) -> Option<Self> {
        if (compute_dispatch_count == 0
            && transfer_command_count == 0
            && dependency_wait_count == 0)
            || (dependency_wait_count > 0
                && (command_phase != DeviceCommandPhase::DynamicBinding
                    || batching_form != DeviceBatchingForm::Scalar
                    || node_index.is_some()
                    || participant_start != 0
                    || participant_count != 0
                    || token_count != 0
                    || execution_path != DeviceExecutionPath::Eager))
            || (node_index.is_some() && participant_count == 0)
            || participant_start.checked_add(participant_count).is_none()
            || (node_index.is_none() && participant_start != 0)
            || (reusable_graph_node_count.is_some()
                && execution_path != DeviceExecutionPath::Replayed)
        {
            return None;
        }
        Some(Self {
            command_index,
            node_index,
            command_phase,
            native_op_id,
            execution_path,
            batching_form,
            participant_start,
            participant_count,
            work: DeviceLogicalWork::Tokens { token_count },
            compute_dispatch_count,
            transfer_command_count,
            dependency_wait_count,
            reusable_graph_node_count,
        })
    }

    pub const fn command_index(&self) -> u32 {
        self.command_index
    }

    pub const fn node_index(&self) -> Option<u32> {
        self.node_index
    }

    pub const fn command_phase(&self) -> DeviceCommandPhase {
        self.command_phase
    }

    pub const fn native_op_id(&self) -> &'static str {
        self.native_op_id.as_str()
    }

    pub const fn execution_path(&self) -> DeviceExecutionPath {
        self.execution_path
    }

    pub const fn batching_form(&self) -> DeviceBatchingForm {
        self.batching_form
    }

    pub const fn participant_start(&self) -> u32 {
        self.participant_start
    }

    pub const fn participant_count(&self) -> u32 {
        self.participant_count
    }

    pub const fn participant_end(&self) -> u32 {
        self.participant_start + self.participant_count
    }

    pub const fn token_count(&self) -> Option<u64> {
        self.work.token_count()
    }

    pub const fn logical_work(&self) -> DeviceLogicalWork {
        self.work
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_logical_work(
        command_index: u32,
        node_index: Option<u32>,
        command_phase: DeviceCommandPhase,
        native_op_id: DeviceNativeOperationId,
        execution_path: DeviceExecutionPath,
        logical: DeviceCommandLogicalWork,
        compute_dispatch_count: u64,
        transfer_command_count: u64,
    ) -> Option<Self> {
        if compute_dispatch_count == 0 && transfer_command_count == 0 {
            return None;
        }
        if node_index.is_none() && logical.participant_start() != 0 {
            return None;
        }
        Some(Self {
            command_index,
            node_index,
            command_phase,
            native_op_id,
            execution_path,
            batching_form: logical.batching_form(),
            participant_start: logical.participant_start(),
            participant_count: logical.participant_count(),
            work: logical.work(),
            compute_dispatch_count,
            transfer_command_count,
            dependency_wait_count: 0,
            reusable_graph_node_count: None,
        })
    }

    pub const fn compute_dispatch_count(&self) -> u64 {
        self.compute_dispatch_count
    }

    pub const fn transfer_command_count(&self) -> u64 {
        self.transfer_command_count
    }

    /// Successful device dependency-wait enqueues, excluding event recording.
    pub const fn dependency_wait_count(&self) -> u64 {
        self.dependency_wait_count
    }

    /// Actual native graph nodes captured for this replayed command.
    ///
    /// This observation may include kernels, copies, memsets, and dependency
    /// nodes selected internally by a native library.
    pub const fn reusable_graph_node_count(&self) -> Option<u64> {
        self.reusable_graph_node_count
    }
}

/// One logical plan-node command sealed inside a physical reusable executable.
///
/// A CUDA graph segment launches as one physical command, but release
/// determinism must still prove which immutable-plan nodes were replayed and
/// how much native graph work each logical command contributed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DeviceReplayedLogicalCommandAttribution {
    logical_command_ordinal: u32,
    node_index: u32,
    native_op_id: DeviceNativeOperationId,
    batching_form: DeviceBatchingForm,
    participant_count: u32,
    token_count: u64,
    compute_dispatch_count: u64,
    transfer_command_count: u64,
    reusable_graph_node_count: u64,
}

impl DeviceReplayedLogicalCommandAttribution {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        logical_command_ordinal: u32,
        node_index: u32,
        native_op_id: DeviceNativeOperationId,
        batching_form: DeviceBatchingForm,
        participant_count: u32,
        token_count: u64,
        compute_dispatch_count: u64,
        transfer_command_count: u64,
        reusable_graph_node_count: u64,
    ) -> Option<Self> {
        if participant_count == 0
            || (compute_dispatch_count == 0 && transfer_command_count == 0)
            || reusable_graph_node_count == 0
        {
            return None;
        }
        Some(Self {
            logical_command_ordinal,
            node_index,
            native_op_id,
            batching_form,
            participant_count,
            token_count,
            compute_dispatch_count,
            transfer_command_count,
            reusable_graph_node_count,
        })
    }

    pub const fn logical_command_ordinal(&self) -> u32 {
        self.logical_command_ordinal
    }

    pub const fn node_index(&self) -> u32 {
        self.node_index
    }

    pub const fn native_op_id(&self) -> &'static str {
        self.native_op_id.as_str()
    }

    pub const fn batching_form(&self) -> DeviceBatchingForm {
        self.batching_form
    }

    pub const fn participant_count(&self) -> u32 {
        self.participant_count
    }

    pub const fn token_count(&self) -> u64 {
        self.token_count
    }

    pub const fn compute_dispatch_count(&self) -> u64 {
        self.compute_dispatch_count
    }

    pub const fn transfer_command_count(&self) -> u64 {
        self.transfer_command_count
    }

    pub const fn reusable_graph_node_count(&self) -> u64 {
        self.reusable_graph_node_count
    }
}

/// Logical-node attribution for one physical reusable executable launch.
///
/// Physical timing remains indexed by `physical_command_index`; the ordered
/// logical rows bind that launch back to every plan node captured in the
/// sealed program segment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DeviceReplayedSegmentAttribution {
    physical_command_index: u32,
    program_id: DeviceReusableExecutionProgramId,
    segment: DeviceReusableExecutionSegment,
    reusable_executable_fingerprint: String,
    logical_commands: Box<[DeviceReplayedLogicalCommandAttribution]>,
}

impl DeviceReplayedSegmentAttribution {
    pub fn new(
        physical_command_index: u32,
        program_id: DeviceReusableExecutionProgramId,
        segment: DeviceReusableExecutionSegment,
        reusable_executable_fingerprint: String,
        logical_commands: Vec<DeviceReplayedLogicalCommandAttribution>,
    ) -> Option<Self> {
        let canonical_sha256 = reusable_executable_fingerprint.len() == 64
            && reusable_executable_fingerprint
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte));
        if !canonical_sha256
            || segment
                .start_node_index()
                .checked_add(segment.logical_command_count())
                != Some(segment.end_node_index())
            || logical_commands.len() != segment.logical_command_count() as usize
            || logical_commands
                .iter()
                .enumerate()
                .any(|(ordinal, command)| {
                    u32::try_from(ordinal).ok() != Some(command.logical_command_ordinal())
                        || segment
                            .start_node_index()
                            .checked_add(command.logical_command_ordinal())
                            != Some(command.node_index())
                })
        {
            return None;
        }
        Some(Self {
            physical_command_index,
            program_id,
            segment,
            reusable_executable_fingerprint,
            logical_commands: logical_commands.into_boxed_slice(),
        })
    }

    pub const fn physical_command_index(&self) -> u32 {
        self.physical_command_index
    }

    pub fn program_id(&self) -> &DeviceReusableExecutionProgramId {
        &self.program_id
    }

    pub const fn segment(&self) -> &DeviceReusableExecutionSegment {
        &self.segment
    }

    pub fn reusable_executable_fingerprint(&self) -> &str {
        &self.reusable_executable_fingerprint
    }

    pub fn logical_commands(&self) -> &[DeviceReplayedLogicalCommandAttribution] {
        &self.logical_commands
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DeviceSubmissionAttribution {
    commands: Box<[DeviceNativeWorkAttribution]>,
    replayed_segments: Box<[DeviceReplayedSegmentAttribution]>,
}

impl DeviceSubmissionAttribution {
    pub fn new(commands: Vec<DeviceNativeWorkAttribution>) -> Option<Self> {
        Self::with_replayed_segments(commands, Vec::new())
    }

    pub fn with_replayed_segments(
        commands: Vec<DeviceNativeWorkAttribution>,
        replayed_segments: Vec<DeviceReplayedSegmentAttribution>,
    ) -> Option<Self> {
        if commands.is_empty()
            || commands
                .windows(2)
                .any(|pair| pair[0].command_index() >= pair[1].command_index())
            || replayed_segments.windows(2).any(|pair| {
                pair[0].physical_command_index() >= pair[1].physical_command_index()
                    || pair[0].segment().end_node_index() > pair[1].segment().start_node_index()
            })
        {
            return None;
        }
        for segment in &replayed_segments {
            let physical_index = commands
                .binary_search_by_key(&segment.physical_command_index(), |command| {
                    command.command_index()
                })
                .ok()?;
            let physical = commands.get(physical_index)?;
            let logical_graph_node_count = segment
                .logical_commands()
                .iter()
                .try_fold(0_u64, |total, logical| {
                    total.checked_add(logical.reusable_graph_node_count())
                })?;
            if physical.command_index() != segment.physical_command_index()
                || physical.command_phase() != DeviceCommandPhase::Compute
                || physical.execution_path() != DeviceExecutionPath::Replayed
                || physical.reusable_graph_node_count() != Some(logical_graph_node_count)
                || physical.node_index() != Some(segment.segment().start_node_index())
                || physical.participant_start() != 0
                || physical.participant_count() != segment.program_id().immediate_sequences()
                || physical.token_count() != Some(segment.program_id().immediate_tokens())
                || segment
                    .logical_commands()
                    .iter()
                    .any(|logical| logical.participant_count() != physical.participant_count())
            {
                return None;
            }
        }
        Some(Self {
            commands: commands.into_boxed_slice(),
            replayed_segments: replayed_segments.into_boxed_slice(),
        })
    }

    pub fn commands(&self) -> &[DeviceNativeWorkAttribution] {
        &self.commands
    }

    pub fn replayed_segments(&self) -> &[DeviceReplayedSegmentAttribution] {
        &self.replayed_segments
    }
}

/// Provider-encoded work for one logical operation.
///
/// Core owns the phase boundaries: request-specific inputs are written before
/// compute, and request-specific outputs are materialized afterwards. A
/// backend may optimize the compute command, but cannot accidentally capture
/// either dynamic boundary into a reusable executable.
#[must_use = "encoded device operations must be appended to a submission batch"]
pub struct EncodedDeviceOperation<C> {
    retained_plan_dependencies: Vec<EncodedRetainedPlanDependency<C>>,
    program_bindings: Vec<C>,
    dynamic_bindings: Vec<C>,
    compute: Option<C>,
    result_bindings: Vec<C>,
}

impl<C> EncodedDeviceOperation<C> {
    pub fn with_retained_plan_dependency(
        mut self,
        dependency: EncodedRetainedPlanDependency<C>,
    ) -> Self {
        self.retained_plan_dependencies.push(dependency);
        self
    }
    pub fn retained_plan_dependency_count(&self) -> usize {
        self.retained_plan_dependencies.len()
    }
    pub(crate) fn take_retained_plan_dependencies(
        &mut self,
    ) -> Vec<EncodedRetainedPlanDependency<C>> {
        std::mem::take(&mut self.retained_plan_dependencies)
    }

    pub fn compute(command: C) -> Self {
        Self {
            retained_plan_dependencies: Vec::new(),
            program_bindings: Vec::new(),
            dynamic_bindings: Vec::new(),
            compute: Some(command),
            result_bindings: Vec::new(),
        }
    }

    /// A proven read-only storage view has no device work. It remains a plan
    /// node for dependency/lifetime analysis; submission does not invent a
    /// kernel or transfer for this metadata operation.
    pub fn read_only_view(bindings: &[crate::ResolvedValueBinding]) -> Result<Self, VNextError> {
        let operation = Self {
            retained_plan_dependencies: Vec::new(),
            program_bindings: Vec::new(),
            dynamic_bindings: Vec::new(),
            compute: None,
            result_bindings: Vec::new(),
        };
        operation.validate_compute_bindings(bindings, true)?;
        Ok(operation)
    }

    pub const fn compute_command_count(&self) -> usize {
        self.compute.is_some() as usize
    }

    pub(crate) fn validate_compute_bindings(
        &self,
        bindings: &[crate::ResolvedValueBinding],
        fixed_tensor: bool,
    ) -> Result<(), VNextError> {
        if self.compute.is_some() {
            return Ok(());
        }
        let outputs = bindings
            .iter()
            .filter(|b| b.role() == crate::ResolvedValueRole::Output);
        if !fixed_tensor
            || !self.retained_plan_dependencies.is_empty()
            || !self.program_bindings.is_empty()
            || !self.dynamic_bindings.is_empty()
            || !self.result_bindings.is_empty()
            || bindings
                .iter()
                .any(|b| b.access() != crate::TensorAccess::Read)
            || outputs.clone().count() == 0
            || outputs.into_iter().any(|output| {
                let crate::AliasPolicy::ReadOnlyView { tensor_index } = output.alias() else {
                    return true;
                };
                !bindings.iter().any(|input| {
                    input.role() == crate::ResolvedValueRole::Input
                        && input.ordinal() == *tensor_index
                        && input.storage() == output.storage()
                })
            })
        {
            return Err(VNextError::InvalidExecutionPlan {
                reason: "command-free encoding requires only fixed read-only exact storage views"
                    .into(),
            });
        }
        Ok(())
    }

    /// Adds a binding that may execute in the wave-level program prelude.
    ///
    /// Providers may use this only for writes into their own non-aliasing
    /// binding workspace. The command must not read provider outputs or depend
    /// on earlier compute in the same wave.
    pub fn with_program_binding(mut self, command: C) -> Self {
        self.program_bindings.push(command);
        self
    }

    pub fn with_dynamic_binding(mut self, command: C) -> Self {
        self.dynamic_bindings.push(command);
        self
    }

    pub fn with_result_binding(mut self, command: C) -> Self {
        self.result_bindings.push(command);
        self
    }

    pub fn dynamic_binding_count(&self) -> usize {
        self.dynamic_bindings.len()
    }

    pub fn program_binding_count(&self) -> usize {
        self.program_bindings.len()
    }

    pub fn result_binding_count(&self) -> usize {
        self.result_bindings.len()
    }

    pub(crate) fn into_parts(self) -> (Vec<C>, Vec<C>, Option<C>, Vec<C>) {
        assert!(
            self.retained_plan_dependencies.is_empty(),
            "retained dependency channel was not consumed by core"
        );
        (
            self.program_bindings,
            self.dynamic_bindings,
            self.compute,
            self.result_bindings,
        )
    }
}

/// Per-wave commands that remain outside one resident reusable compute
/// segment. Program bindings may be coalesced into the wave prelude; dynamic
/// and result bindings preserve their position around the segment launch.
#[must_use = "reusable execution bindings must accompany their segment launch"]
pub struct EncodedReusableExecutionBindings<C> {
    retained_plan_dependencies: Vec<EncodedRetainedPlanDependency<C>>,
    program_bindings: Vec<C>,
    dynamic_bindings: Vec<C>,
    result_bindings: Vec<C>,
}

impl<C> EncodedReusableExecutionBindings<C> {
    pub(crate) fn segment_binding_oracle_commands(
        &self,
    ) -> super::SegmentBindingOracleCommands<'_, C> {
        super::SegmentBindingOracleCommands {
            program_bindings: &self.program_bindings,
            dynamic_bindings: &self.dynamic_bindings,
            result_bindings: &self.result_bindings,
            retained_dependencies: self
                .retained_plan_dependencies
                .iter()
                .map(|d| &d.command)
                .collect(),
        }
    }

    pub(crate) fn retained_dependency_identities(
        &self,
    ) -> impl Iterator<Item = &RetainedPlanDependencyIdentity> {
        self.retained_plan_dependencies.iter().map(|d| d.identity())
    }

    pub fn with_retained_plan_dependency(
        mut self,
        dependency: EncodedRetainedPlanDependency<C>,
    ) -> Self {
        self.retained_plan_dependencies.push(dependency);
        self
    }
    pub fn retained_plan_dependency_count(&self) -> usize {
        self.retained_plan_dependencies.len()
    }
    pub(crate) fn take_retained_plan_dependencies(
        &mut self,
    ) -> Vec<EncodedRetainedPlanDependency<C>> {
        std::mem::take(&mut self.retained_plan_dependencies)
    }

    pub fn empty() -> Self {
        Self {
            retained_plan_dependencies: Vec::new(),
            program_bindings: Vec::new(),
            dynamic_bindings: Vec::new(),
            result_bindings: Vec::new(),
        }
    }

    pub fn with_program_binding(mut self, command: C) -> Self {
        self.program_bindings.push(command);
        self
    }

    pub fn with_dynamic_binding(mut self, command: C) -> Self {
        self.dynamic_bindings.push(command);
        self
    }

    pub fn with_result_binding(mut self, command: C) -> Self {
        self.result_bindings.push(command);
        self
    }

    pub fn from_operation(mut operation: EncodedDeviceOperation<C>) -> Self {
        let retained_plan_dependencies = operation.take_retained_plan_dependencies();
        let (program_bindings, dynamic_bindings, _compute, result_bindings) =
            operation.into_parts();
        Self {
            retained_plan_dependencies,
            program_bindings,
            dynamic_bindings,
            result_bindings,
        }
    }

    pub fn program_binding_count(&self) -> usize {
        self.program_bindings.len()
    }

    pub fn dynamic_binding_count(&self) -> usize {
        self.dynamic_bindings.len()
    }

    pub fn result_binding_count(&self) -> usize {
        self.result_bindings.len()
    }

    pub(crate) fn into_parts(self) -> (Vec<C>, Vec<C>, Vec<C>) {
        assert!(
            self.retained_plan_dependencies.is_empty(),
            "retained dependency channel was not consumed by core"
        );
        (
            self.program_bindings,
            self.dynamic_bindings,
            self.result_bindings,
        )
    }
}

/// One command plus the core-issued semantic phase that constrains backend
/// execution optimizations.
pub struct DeviceCommandEntry<C> {
    phase: DeviceCommandPhase,
    node_index: Option<u32>,
    logical_work: Option<DeviceCommandLogicalWork>,
    command: C,
}

impl<C> DeviceCommandEntry<C> {
    pub const fn phase(&self) -> DeviceCommandPhase {
        self.phase
    }

    pub const fn node_index(&self) -> Option<u32> {
        self.node_index
    }

    pub const fn logical_work(&self) -> Option<DeviceCommandLogicalWork> {
        self.logical_work
    }

    pub const fn command(&self) -> &C {
        &self.command
    }

    pub fn into_parts(
        self,
    ) -> (
        DeviceCommandPhase,
        Option<u32>,
        Option<DeviceCommandLogicalWork>,
        C,
    ) {
        (self.phase, self.node_index, self.logical_work, self.command)
    }
}

/// Core-owned physical submission unit.
///
/// Operation providers produce individual commands, while the execution
/// runtime decides which commands share one ordered device submission and
/// completion fence. Construction stays private to core so a backend cannot
/// silently split one admitted lane segment into unrelated submissions.
#[must_use = "encoded device command batches must be submitted"]
pub struct DeviceCommandBatch<C> {
    commands: Vec<DeviceCommandEntry<C>>,
    terminal_readback: Option<C>,
    timing_mode: DeviceTimingMode,
    compute_path_requirement: DeviceComputePathRequirement,
    declared_eager_compute_node_indices: Vec<u32>,
    attribution_requirement: DeviceSubmissionAttributionRequirement,
    execution_facts_capture: crate::ExecutionFactsCapture,
    reusable_execution_capture: Option<DeviceReusableExecutionCapture>,
}

impl<C> DeviceCommandBatch<C> {
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self {
            commands: Vec::with_capacity(capacity),
            timing_mode: DeviceTimingMode::Off,
            compute_path_requirement: DeviceComputePathRequirement::Adaptive,
            declared_eager_compute_node_indices: Vec::new(),
            attribution_requirement: DeviceSubmissionAttributionRequirement::None,
            execution_facts_capture: crate::ExecutionFactsCapture::Off,
            reusable_execution_capture: None,
            terminal_readback: None,
        }
    }

    pub(crate) fn with_capacity_and_timing(capacity: usize, timing_mode: DeviceTimingMode) -> Self {
        Self {
            commands: Vec::with_capacity(capacity),
            timing_mode,
            compute_path_requirement: DeviceComputePathRequirement::Adaptive,
            declared_eager_compute_node_indices: Vec::new(),
            attribution_requirement: DeviceSubmissionAttributionRequirement::None,
            execution_facts_capture: crate::ExecutionFactsCapture::Off,
            reusable_execution_capture: None,
            terminal_readback: None,
        }
    }

    pub(crate) fn with_capacity_timing_and_compute_path(
        capacity: usize,
        timing_mode: DeviceTimingMode,
        compute_path_requirement: DeviceComputePathRequirement,
    ) -> Self {
        Self {
            commands: Vec::with_capacity(capacity),
            timing_mode,
            compute_path_requirement,
            declared_eager_compute_node_indices: Vec::new(),
            attribution_requirement: DeviceSubmissionAttributionRequirement::None,
            execution_facts_capture: crate::ExecutionFactsCapture::Off,
            reusable_execution_capture: None,
            terminal_readback: None,
        }
    }

    pub(crate) fn set_declared_eager_compute_node_indices(
        &mut self,
        node_indices: Vec<u32>,
    ) -> Result<(), VNextError> {
        if self.compute_path_requirement
            != DeviceComputePathRequirement::ReplayedWithDeclaredEagerBoundaries
            || node_indices.is_empty()
            || node_indices.windows(2).any(|pair| pair[0] >= pair[1])
            || !self.declared_eager_compute_node_indices.is_empty()
        {
            return Err(VNextError::InvalidExecutionPlan {
                reason: "declared eager compute boundaries are absent, unordered, duplicated, or attached to the wrong path requirement"
                    .to_owned(),
            });
        }
        self.declared_eager_compute_node_indices = node_indices;
        Ok(())
    }

    pub(crate) fn require_logical_execution_path_attribution(&mut self) {
        self.attribution_requirement = DeviceSubmissionAttributionRequirement::LogicalExecutionPath;
    }

    pub(crate) fn set_execution_facts_capture(&mut self, capture: crate::ExecutionFactsCapture) {
        self.execution_facts_capture = capture;
    }

    /// Independent observation request. Backends must not use this to alter
    /// command selection, reusable qualification, or submission identities.
    pub const fn execution_facts_capture(&self) -> crate::ExecutionFactsCapture {
        self.execution_facts_capture
    }

    pub(crate) fn set_reusable_execution_capture(
        &mut self,
        capture: DeviceReusableExecutionCapture,
    ) -> Result<(), VNextError> {
        if self.reusable_execution_capture.is_some() {
            return Err(VNextError::InvalidExecutionPlan {
                reason: "device command batch already owns reusable execution capture metadata"
                    .to_owned(),
            });
        }
        self.reusable_execution_capture = Some(capture);
        Ok(())
    }

    pub fn reusable_execution_capture(&self) -> Option<&DeviceReusableExecutionCapture> {
        self.reusable_execution_capture.as_ref()
    }

    pub(crate) fn push_initialization(&mut self, command: C) {
        self.commands.push(DeviceCommandEntry {
            phase: DeviceCommandPhase::Initialization,
            node_index: None,
            logical_work: None,
            command,
        });
    }

    pub(crate) fn push_node_initialization(
        &mut self,
        node_index: u32,
        logical_work: DeviceCommandLogicalWork,
        command: C,
    ) {
        self.commands.push(DeviceCommandEntry {
            phase: DeviceCommandPhase::Initialization,
            node_index: Some(node_index),
            logical_work: Some(logical_work),
            command,
        });
    }

    pub(crate) fn push_dynamic_binding(&mut self, command: C) {
        self.commands.push(DeviceCommandEntry {
            phase: DeviceCommandPhase::DynamicBinding,
            node_index: None,
            logical_work: None,
            command,
        });
    }

    #[cfg(test)]
    pub(crate) fn push_compute(&mut self, command: C) {
        self.commands.push(DeviceCommandEntry {
            phase: DeviceCommandPhase::Compute,
            node_index: None,
            logical_work: None,
            command,
        });
    }

    pub(crate) fn push_result_binding(&mut self, command: C) {
        self.commands.push(DeviceCommandEntry {
            phase: DeviceCommandPhase::ResultBinding,
            node_index: None,
            logical_work: None,
            command,
        });
    }

    pub(crate) fn push_operation(&mut self, node_index: u32, operation: EncodedDeviceOperation<C>) {
        let (program_bindings, dynamic_bindings, compute, result_bindings) = operation.into_parts();
        for command in program_bindings {
            self.commands.push(DeviceCommandEntry {
                phase: DeviceCommandPhase::DynamicBinding,
                node_index: Some(node_index),
                logical_work: None,
                command,
            });
        }
        self.push_operation_parts(node_index, dynamic_bindings, compute, result_bindings);
    }

    pub(crate) fn push_operation_parts(
        &mut self,
        node_index: u32,
        dynamic_bindings: Vec<C>,
        compute: Option<C>,
        result_bindings: Vec<C>,
    ) {
        for command in dynamic_bindings {
            self.commands.push(DeviceCommandEntry {
                phase: DeviceCommandPhase::DynamicBinding,
                node_index: Some(node_index),
                logical_work: None,
                command,
            });
        }
        if let Some(command) = compute {
            self.commands.push(DeviceCommandEntry {
                phase: DeviceCommandPhase::Compute,
                node_index: Some(node_index),
                logical_work: None,
                command,
            });
        }
        for command in result_bindings {
            self.commands.push(DeviceCommandEntry {
                phase: DeviceCommandPhase::ResultBinding,
                node_index: Some(node_index),
                logical_work: None,
                command,
            });
        }
    }

    pub fn len(&self) -> usize {
        self.commands.len()
    }

    pub fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }

    pub(crate) fn entries(&self) -> &[DeviceCommandEntry<C>] {
        &self.commands
    }

    pub const fn timing_mode(&self) -> DeviceTimingMode {
        self.timing_mode
    }

    pub const fn compute_path_requirement(&self) -> DeviceComputePathRequirement {
        self.compute_path_requirement
    }

    pub fn declared_eager_compute_node_indices(&self) -> &[u32] {
        &self.declared_eager_compute_node_indices
    }

    pub const fn attribution_requirement(&self) -> DeviceSubmissionAttributionRequirement {
        self.attribution_requirement
    }

    pub(crate) fn set_terminal_readback(&mut self, command: C) -> Result<(), VNextError> {
        if self.terminal_readback.is_some() {
            return Err(VNextError::InvalidExecutionPlan {
                reason: "submission already has a terminal readback tail".to_owned(),
            });
        }
        self.terminal_readback = Some(command);
        Ok(())
    }

    /// Supporting backends take this separately from captured/model commands.
    pub fn take_terminal_readback(&mut self) -> Option<C> {
        self.terminal_readback.take()
    }

    pub fn into_commands(self) -> Vec<C> {
        self.commands
            .into_iter()
            .map(|entry| entry.command)
            .collect()
    }

    pub fn into_entries(self) -> Vec<DeviceCommandEntry<C>> {
        self.commands
    }
}

/// Cold-path transaction for backends that can bind immutable weight
/// components directly instead of allocating and uploading one contiguous
/// physical arena.
///
/// The session must not publish a partially imported arena. [`Self::seal`]
/// consumes the complete transaction and is the only point at which imported
/// regions may become visible to device execution.
pub trait StaticWeightImportSession<B, E> {
    fn import_component(
        &mut self,
        payload: &WeightComponentPayload<'_>,
        destination: &B,
        destination_offset_bytes: u64,
    ) -> Result<(), E>;

    fn seal(self: Box<Self>) -> Result<(), E>;
}

/// One final execution-component destination for a required static transform.
pub struct StaticWeightTransformDestination<'request, B> {
    component: &'request WeightComponentSpec,
    buffer: &'request B,
    destination_offset_bytes: u64,
}

impl<'request, B> StaticWeightTransformDestination<'request, B> {
    pub(crate) const fn new(
        component: &'request WeightComponentSpec,
        buffer: &'request B,
        destination_offset_bytes: u64,
    ) -> Self {
        Self {
            component,
            buffer,
            destination_offset_bytes,
        }
    }

    pub fn component(&self) -> &WeightComponentSpec {
        self.component
    }

    pub const fn buffer(&self) -> &B {
        self.buffer
    }

    pub const fn destination_offset_bytes(&self) -> u64 {
        self.destination_offset_bytes
    }
}

/// Fully validated input for one required cold-path device transform.
///
/// Source segment order and output order are part of the trusted plan. The
/// scratch buffer is a single plan-admitted allocation sized from the largest
/// matrix transform and reused serially across the model.
pub struct StaticWeightTransformRequest<'request, 'source, B> {
    plan: &'request StaticWeightTransformPlan,
    sources: &'request [WeightComponentSegments<'source>],
    destinations: &'request [StaticWeightTransformDestination<'request, B>],
    scratch: &'request B,
}

impl<'request, 'source, B> StaticWeightTransformRequest<'request, 'source, B> {
    pub(crate) const fn new(
        plan: &'request StaticWeightTransformPlan,
        sources: &'request [WeightComponentSegments<'source>],
        destinations: &'request [StaticWeightTransformDestination<'request, B>],
        scratch: &'request B,
    ) -> Self {
        Self {
            plan,
            sources,
            destinations,
            scratch,
        }
    }

    pub const fn plan(&self) -> &StaticWeightTransformPlan {
        self.plan
    }

    pub fn sources(&self) -> &[WeightComponentSegments<'source>] {
        self.sources
    }

    pub fn destinations(&self) -> &[StaticWeightTransformDestination<'request, B>] {
        self.destinations
    }

    pub const fn scratch(&self) -> &B {
        self.scratch
    }
}

/// Stable primitive boundary implemented by a concrete device runtime.
///
/// Associated buffer, stream, command, and error types preserve compile-time
/// type safety. Every operation is required; unsupported work cannot inherit a
/// success-returning default implementation.
pub trait DeviceRuntime: Send + Sync + 'static {
    type Buffer: Send + Sync + 'static;
    type Stream: Send + 'static;
    type Command: Send + 'static;
    type Fence: Send + 'static;
    type Error: Error + Send + Sync + 'static;

    fn descriptor(&self) -> &DeviceDescriptor;

    /// A native component runtime can share the parent device's live capacity
    /// account while retaining its own numerical and command ABI fingerprint.
    fn device_capacity_owner(&self) -> Option<&crate::DeviceCapacityOwner> {
        None
    }

    /// Optional lifetime-stable metadata bound to this exact runtime owner.
    /// This is not resource admission or permission to reuse a prior wave.
    fn immutable_runtime_metadata(&self) -> Option<ImmutableRuntimeMetadata<'_, Self>>
    where
        Self: Sized,
    {
        None
    }

    /// Optional lifetime-stable metadata for this exact buffer facade and
    /// runtime. Current pool ownership and each wave's windows remain checked.
    fn immutable_buffer_metadata<'a>(
        &'a self,
        _buffer: &'a Self::Buffer,
    ) -> Option<ImmutableBufferMetadata<'a, Self>>
    where
        Self: Sized,
    {
        None
    }

    /// Identifies an exact resident entry, including replacement at the same
    /// logical program ID. Unsupported runtimes use the complete encoder.
    fn reusable_execution_entry_identity(
        &self,
        _stream: &Self::Stream,
        _program_id: &DeviceReusableExecutionProgramId,
    ) -> Result<Option<DeviceReusableExecutionEntryIdentity>, Self::Error> {
        Ok(None)
    }

    /// Encodes all declared binding boundaries of one resident segment from
    /// freshly checked, retained physical facts. This runs after the core's
    /// resource permit has been consumed; no pool guards cross this call.
    fn encode_segment_bindings(
        &self,
        _patch: super::PreparedSegmentBindingPatch<'_, Self::Buffer>,
    ) -> Result<Option<Vec<super::EncodedSegmentBindingNode<Self::Command>>>, Self::Error> {
        Ok(None)
    }

    /// Cold compilation of a closed, ordered binding write program. The
    /// returned state contains immutable rules, never current-wave authority.
    /// Unsupported declarations are rejected here before any dependency is taken.
    fn compile_segment_binding_program(
        &self,
        _declarations: &[(u32, &super::SegmentBindingDeclaration)],
    ) -> Result<Option<Arc<dyn std::any::Any + Send + Sync>>, Self::Error> {
        Ok(None)
    }

    /// Execute the cold write program against this wave's freshly checked
    /// frame after pool guards have been released. None after successful cold
    /// compilation is a contract failure, never permission to consume twice.
    fn encode_compiled_segment_bindings(
        &self,
        _program: &(dyn std::any::Any + Send + Sync),
        _frame: &mut super::PreparedSegmentBindingFrame<'_, Self::Buffer>,
    ) -> Result<Option<super::EncodedSegmentBindingProgram<Self::Command>>, Self::Error> {
        Ok(None)
    }

    /// Supports borrowed Sequence physical tables plus current-wave authority.
    /// The default preserves the ordinary compiled-frame path.
    fn supports_physical_segment_bindings(&self) -> bool {
        false
    }

    /// Seal an exact, already checked physical program without consuming the
    /// cold wave's authorities. The result owns physical facts, not that wave.
    fn compile_resident_decode_program(
        &self,
        _program: &(dyn std::any::Any + Send + Sync),
        _wave: &super::PreparedPhysicalSegmentWave<'_, Self::Buffer>,
    ) -> Result<Option<Arc<dyn std::any::Any + Send + Sync>>, Self::Error> {
        Ok(None)
    }

    /// Refresh physical facts after Core proves an append-only transition.
    /// The returned version must not mutate any version retained by in-flight work.
    fn refresh_resident_decode_program(
        &self,
        _previous: &(dyn std::any::Any + Send + Sync),
        _refresh: &DeviceResidentDecodeRefresh<'_, Self::Buffer>,
    ) -> Result<Option<Arc<dyn std::any::Any + Send + Sync>>, Self::Error> {
        Ok(None)
    }

    /// Patch a sealed program using one current-use capability. Returning
    /// None is legal only before consuming the dependency batch or enqueuing.
    fn encode_resident_decode_program(
        &self,
        _program: &(dyn std::any::Any + Send + Sync),
        _request: &mut DeviceResidentDecodeRequest<'_>,
    ) -> Result<Option<DeviceEncodedResidentDecode<Self::Command>>, Self::Error> {
        Ok(None)
    }

    /// Cold provider-owned physical representation. It must independently keep
    /// `table.lifetime_keeper()` and physical retentions alive, without retaining
    /// the table itself (which owns this payload). No current Step lease belongs
    /// in this cache.
    fn compile_sequence_physical_bindings(
        &self,
        _table: &super::SequencePhysicalBindingTable<Self::Buffer>,
    ) -> Result<Option<Arc<dyn std::any::Any + Send + Sync>>, Self::Error> {
        Ok(None)
    }

    /// Encode from fresh logical windows and linear dependencies. Returning None
    /// permits fallback only before consuming any dependency or producing work.
    fn encode_physical_segment_bindings(
        &self,
        _program: &(dyn std::any::Any + Send + Sync),
        _wave: &mut super::PreparedPhysicalSegmentWave<'_, Self::Buffer>,
    ) -> Result<Option<super::EncodedSegmentBindingProgram<Self::Command>>, Self::Error> {
        Ok(None)
    }

    /// Selects only the representation of this wave's freshly checked facts.
    /// Neither representation permits reusing authority from another wave.
    fn segment_binding_owner_view_mode(&self) -> super::SegmentBindingOwnerViewMode {
        super::SegmentBindingOwnerViewMode::Legacy
    }

    /// Explicit diagnostic selection, immutable after runtime construction.
    fn segment_binding_oracle_mode(&self) -> super::SegmentBindingOracleMode {
        super::SegmentBindingOracleMode::Disabled
    }

    /// Compare encoded bytes and metadata without enqueuing either view.
    /// None means unsupported and is an error when the diagnostic is enabled.
    fn compare_segment_binding_reference(
        &self,
        _actual: super::SegmentBindingOracleCommands<'_, Self::Command>,
        _reference: super::SegmentBindingOracleCommands<'_, Self::Command>,
    ) -> Result<Option<()>, Self::Error> {
        Ok(None)
    }

    /// Whole-program encoding oracle. References are encoded in the same wave
    /// for this explicit diagnostic only and are never enqueued.
    fn compare_segment_binding_program_reference(
        &self,
        _program_bindings: &[Self::Command],
        _program_binding_nodes: &[u32],
        _nodes: &[(
            u32,
            super::SegmentBindingOracleCommands<'_, Self::Command>,
            super::SegmentBindingOracleCommands<'_, Self::Command>,
        )],
    ) -> Result<Option<()>, Self::Error> {
        Ok(None)
    }

    /// Resolved attention provider-family policy installed by this runtime
    /// composition. `Auto` is never valid after composition.
    fn attention_execution_policy(&self) -> AttentionExecutionPolicy;

    /// Allocates only after the resource transaction has authorized the exact
    /// request. `DeviceAllocationPermit` has no public constructor and borrows
    /// the live transaction context, so raw device allocation cannot bypass
    /// admission or outlive the transaction action that authorized it.
    fn allocate(&self, permit: DeviceAllocationPermit<'_>) -> Result<Self::Buffer, Self::Error>;

    fn allocation_failure_kind(&self, _error: &Self::Error) -> DeviceAllocationFailureKind {
        DeviceAllocationFailureKind::Unrecoverable
    }

    fn buffer_descriptor(&self, buffer: &Self::Buffer) -> BufferDescriptor;

    /// Begins an optional all-or-nothing static-weight import transaction.
    /// Returning `None` selects the portable zero-and-upload path. The default
    /// preserves existing CUDA, CPU, and test runtime behavior.
    fn begin_static_weight_import(
        &self,
    ) -> Option<
        Result<Box<dyn StaticWeightImportSession<Self::Buffer, Self::Error> + '_>, Self::Error>,
    > {
        None
    }

    /// Optional static import for callers which require managed transfers.
    ///
    /// An implementation must not allocate hidden temporary host staging. It
    /// may retain source backing or fill the exact admitted destination; all
    /// native owners must obey the static import transaction's lifetime and
    /// quiescence contract. Source/materializer backing remains outside the
    /// transfer-staging budget, just as for bounded managed uploads.
    /// `None` selects bounded managed upload, never raw-byte upload. The
    /// ordinary import hook is deliberately not used as an implicit fallback.
    fn begin_managed_static_weight_import(
        &self,
    ) -> Option<
        Result<Box<dyn StaticWeightImportSession<Self::Buffer, Self::Error> + '_>, Self::Error>,
    > {
        None
    }

    /// Source lifetime on a static copy route. This is not allocation or reuse
    /// authority: core overrides it for actual imports, and the source must
    /// still prove unique ownership before modifying any bytes.
    fn static_weight_source_retention(&self) -> crate::StaticWeightSourceRetention {
        crate::StaticWeightSourceRetention::UnknownOrPlanRetained
    }

    /// Whether managed static initialization needs TransferStaging quota.
    /// This side-effect-free query allows preparation to reserve upload credit
    /// before submitting device work. Returning false promises that managed
    /// static import is supported without temporary Host staging; an import
    /// failure must still fail closed rather than fall back to an upload.
    fn requires_managed_static_staging(&self) -> bool {
        true
    }

    /// Encode a required source-to-execution static weight transform.
    ///
    /// `None` means this runtime does not implement the exact transform. Core
    /// treats that as a contract failure; it never uploads source bytes into a
    /// final execution layout and never falls back to a host transform hidden
    /// from the plan.
    fn encode_static_weight_transform(
        &self,
        _request: StaticWeightTransformRequest<'_, '_, Self::Buffer>,
    ) -> Option<Result<Self::Command, Self::Error>> {
        None
    }

    fn create_stream(&self) -> Result<Self::Stream, Self::Error>;

    fn stream_state(&self, stream: &Self::Stream) -> StreamState;

    /// Opens the bounded cold-path preparation window for one stream.
    /// Backends without reusable executable support retain the no-op receipt.
    fn configure_reusable_executables(
        &self,
        _stream: &mut Self::Stream,
        _plan: DeviceReusableExecutionPlan,
    ) -> Result<DeviceReusableExecutionPreparation, Self::Error> {
        Ok(DeviceReusableExecutionPreparation::unsupported())
    }

    /// Completes the before-readiness preparation scope. StartupSealed plans
    /// permanently close capture; bounded plans retain their declared live
    /// admission policy. Readiness does not relax warmup or resource authority.
    fn seal_reusable_executables(
        &self,
        _stream: &mut Self::Stream,
    ) -> Result<DeviceReusableExecutionPreparation, Self::Error> {
        Ok(DeviceReusableExecutionPreparation::unsupported())
    }

    /// Returns the current preparation receipt without changing lifecycle
    /// state. Product startup uses two snapshots to prove that its validation
    /// pass replayed stable executables instead of compiling more work.
    fn reusable_executable_preparation(
        &self,
        _stream: &Self::Stream,
    ) -> Result<DeviceReusableExecutionPreparation, Self::Error> {
        Ok(DeviceReusableExecutionPreparation::unsupported())
    }

    /// Returns a quiescent immutable direct-submit catalog snapshot. A bounded
    /// catalog may publish during before-readiness preparation as well as live
    /// operation; a startup-sealed catalog publishes after preparation ends.
    ///
    /// Backends without direct reusable execution return an empty catalog.
    fn reusable_execution_catalog(
        &self,
        _stream: &Self::Stream,
    ) -> Result<Vec<DeviceReusableExecutionProgram>, Self::Error> {
        Ok(Vec::new())
    }

    /// Encodes one lightweight reference to a resident reusable segment.
    ///
    /// Returning `None` selects the normal provider encoding path. The
    /// reference itself owns no request resources; every dynamic target must be
    /// retained by explicit per-wave binding commands and the completion fence.
    fn encode_reusable_execution(
        &self,
        _invocation: DeviceReusableExecutionInvocation,
    ) -> Result<Option<Self::Command>, Self::Error> {
        Ok(None)
    }

    /// Releases reusable executable cache entries on a proven-quiescent
    /// stream. Backends without such a cache retain the no-op default.
    fn trim_reusable_executables(
        &self,
        _stream: &mut Self::Stream,
    ) -> Result<DeviceReusableExecutionTrim, Self::Error> {
        Ok(DeviceReusableExecutionTrim::default())
    }

    fn encode_copy(
        &self,
        source: &Self::Buffer,
        destination: &Self::Buffer,
        region: CopyRegion,
    ) -> Result<Self::Command, Self::Error>;

    /// Encodes an admitted fixed Request-state initialization in the producer
    /// wave's ResultBinding phase. The core retains both owners through that
    /// wave; eager backends may additionally retain them in their typed command.
    fn encode_tensor_state_copy(
        &self,
        request: DeviceTensorStateCopy<'_, Self::Buffer>,
    ) -> Result<Self::Command, Self::Error> {
        self.encode_copy(request.source(), request.destination(), request.region())
    }

    fn encode_upload(
        &self,
        source: &[u8],
        source_layout: HostTransferLayout,
        destination: &Self::Buffer,
        destination_offset_bytes: u64,
    ) -> Result<Self::Command, Self::Error>;

    /// Whether this backend implements both owner-retaining managed uploads
    /// and synchronous managed readback without unaccounted staging copies.
    fn supports_managed_tensor_io(&self) -> bool {
        false
    }

    /// Whether managed uploads also accept WeightBacking into static Weights.
    /// The backend retains the same immutable allocation through completion,
    /// including indeterminate submission recovery, without a private copy.
    /// Core drains each materialization group before preparing the next, so
    /// retaining a chunk cannot extend one group's source peak into another.
    fn supports_managed_static_weight_sources(&self) -> bool {
        false
    }

    /// Accepts an explicitly proven immutable file mapping for static Weights.
    /// This is independent of accounted Managed uploads: an arbitrary stable
    /// owner, unaccounted Vec or claimed Host class does not provide this proof.
    /// Original chunk/batch bounds and source-group quiescence still apply.
    fn supports_readonly_mapped_static_weight_sources(&self) -> bool {
        false
    }

    /// Retains the exact mapping through the original completion/recovery
    /// owner. This does not imply pinned DMA, no driver staging or bounded RSS.
    /// `None` declines before submission; unsupported backends use core's
    /// existing accounted staging path without invoking this hook.
    fn encode_readonly_mapped_static_weight_upload(
        &self,
        _source: crate::ReadOnlyMappedHostMemoryRegion,
        _source_layout: HostTransferLayout,
        _destination: &Self::Buffer,
        _destination_offset_bytes: u64,
    ) -> Result<Option<Self::Command>, Self::Error> {
        Ok(None)
    }

    /// Retains the immutable, accounted backing through the completion fence.
    /// `None` declines before submission; no unaccounted staging copy is allowed.
    fn encode_managed_upload(
        &self,
        _source: crate::ManagedHostBytes,
        _source_layout: HostTransferLayout,
        _destination: &Self::Buffer,
        _destination_offset_bytes: u64,
    ) -> Result<Option<Self::Command>, Self::Error> {
        Ok(None)
    }

    fn encode_zero(
        &self,
        destination: &Self::Buffer,
        destination_offset_bytes: u64,
        length_bytes: u64,
    ) -> Result<Self::Command, Self::Error>;

    /// Coalesces independent provider binding writes into a wave prelude.
    ///
    /// The default preserves one command per provider. Backends may return a
    /// smaller ordered set, but must retain every command-owned resource and
    /// preserve the exact enqueue order and failure semantics.
    fn coalesce_program_bindings(
        &self,
        commands: Vec<Self::Command>,
    ) -> Result<Vec<Self::Command>, Self::Error> {
        Ok(commands)
    }

    /// Cumulative typed binding-prelude upload observations for this runtime.
    /// Successful copies mean the host CUDA API returned success, not that a
    /// GPU fence completed. Unsupported backends retain the default `None`.
    fn program_binding_upload_snapshot(&self) -> Option<DeviceProgramBindingUploadSnapshot> {
        None
    }

    /// Samples native resource allocation without synchronizing device work,
    /// reserving capacity, or granting resource-release authority. Backends
    /// must identify the metric and scope and keep observed peaks distinct
    /// from plan budgets, process RSS and physical device residency.
    fn native_memory_snapshot(&self) -> Option<DeviceNativeMemorySnapshot> {
        None
    }

    /// Whether concurrent native operations benefit from keeping their maximum
    /// contiguous scratch view available before the first scheduled wave.
    fn prefers_prepared_contiguous_scratch(&self) -> bool {
        false
    }

    /// Observe physical capacity before starting a new idle-stage allocation.
    /// Backends may drain their allocation/free stream, but must not release
    /// live owners. Unsupported backends leave planning to the managed ledger.
    fn memory_availability(&self) -> Result<Option<DeviceMemoryAvailability>, Self::Error> {
        Ok(None)
    }

    /// Submits one non-empty ordered command batch and returns its exact
    /// completion fence. A backend must preserve command order and must not
    /// manufacture intermediate host-visible completion boundaries.
    ///
    /// The error type is intentionally closed over `DefinitelyNotSubmitted`:
    /// an ordinary backend error is not sufficient evidence that invocation
    /// resources may be released or retried. Backends that cannot prove that
    /// no work was enqueued must panic or retain/return a fence through their
    /// implementation boundary; core treats an unwind as possibly submitted.
    fn submit(
        &self,
        stream: &mut Self::Stream,
        commands: DeviceCommandBatch<Self::Command>,
    ) -> Result<Self::Fence, DefinitelyNotSubmitted<Self::Error>>;

    /// Profile-attached submission entrypoint. Backends override this only
    /// when they can expose typed internal boundaries without changing
    /// submission ownership or error semantics.
    fn submit_with_timing<S>(
        &self,
        stream: &mut Self::Stream,
        commands: DeviceCommandBatch<Self::Command>,
        timing_sink: &S,
    ) -> Result<Self::Fence, DefinitelyNotSubmitted<Self::Error>>
    where
        Self: Sized,
        S: DeviceSubmissionTimingSink,
    {
        let _ = timing_sink;
        self.submit(stream, commands)
    }

    /// Returns backend-observed native work for an already submitted fence.
    /// Attribution may be requested explicitly for correctness evidence or by
    /// a diagnostic timing mode. The returned rows never grant completion or
    /// resource-release authority.
    fn submission_attribution(&self, _fence: &Self::Fence) -> Option<DeviceSubmissionAttribution> {
        None
    }

    /// Facts attached to this exact submitted fence. Core calls this only for
    /// an enabled capture and arms the fence even if inspection fails or panics.
    /// Missing coverage is not an execution failure and must not change replay
    /// qualification, enqueue behavior or cached executable identity.
    fn submission_execution_facts(
        &self,
        _fence: &Self::Fence,
    ) -> Result<Option<crate::DeviceSubmissionExecutionFacts>, Self::Error> {
        Ok(None)
    }

    /// Observes a fence without blocking. `Indeterminate` is not terminal and
    /// therefore cannot release command-owned resources.
    fn query_fence(&self, fence: &Self::Fence) -> FenceQuery<Self::Error>;

    /// Waits for a quiescent terminal. Failure to prove quiescence retains the
    /// fence and every resource reachable from the submitted invocation.
    fn wait_fence(
        &self,
        fence: &Self::Fence,
    ) -> Result<DeviceTerminalReceipt<Self::Error>, FenceIndeterminate<Self::Error>>;

    fn synchronize(&self, stream: &mut Self::Stream) -> Result<(), Self::Error>;

    fn readback(
        &self,
        stream: &mut Self::Stream,
        source: &Self::Buffer,
        region: CopyRegion,
        output_layout: HostTransferLayout,
    ) -> Result<Vec<u8>, Self::Error>;

    /// Synchronous readback into accounted caller-owned storage. Every return,
    /// including errors and unwind, must leave no backend access to destination.
    /// Async DMA implementations must decline until they can satisfy that
    /// contract; they must never retain a borrowed destination past this call.
    /// An Output allocation receives an ordinary result. An InputPreprocess
    /// allocation receives explicit caller-selected ranges for subsequent use.
    /// `output_layout` describes this region's piece, not the entire destination.
    /// `region.destination_offset_bytes` selects its position in that allocation.
    /// `false` declines without enqueuing or modifying the destination.
    fn readback_managed_into(
        &self,
        _stream: &mut Self::Stream,
        _source: &Self::Buffer,
        _region: CopyRegion,
        _output_layout: HostTransferLayout,
        _destination: &mut crate::ManagedHostBuffer,
    ) -> Result<bool, Self::Error> {
        Ok(false)
    }

    /// Prepare without enqueuing anything. None declines the entire packet
    /// before submission and preserves ordinary readback. A supporting runtime
    /// must take the batch's separate terminal tail, enqueue it after all model
    /// work and before the original fence, and retain it on indeterminate work.
    fn prepare_terminal_u32_readbacks(
        &self,
        _stream: &mut Self::Stream,
        _request: DeviceScalarU32ReadbackBatch<'_, Self::Buffer>,
    ) -> Result<Option<DevicePreparedTerminalReadback<Self::Command>>, Self::Error> {
        Ok(None)
    }

    /// Core calls this only after a successful original fence and after dropping
    /// that fence's commands. Consume this wave's payload, extract exactly the
    /// declared scalar count, then reclaim storage only with exclusive ownership.
    /// No GPU work or scalar fallback is permitted here. None after a successful
    /// prepare is a contract failure. Other terminal paths simply discard state.
    fn finish_terminal_u32_readbacks(
        &self,
        _payload: Arc<dyn std::any::Any + Send + Sync>,
    ) -> Option<Result<Vec<u32>, Self::Error>> {
        None
    }

    fn describe_error(&self, error: &Self::Error) -> Result<DeviceErrorReport, VNextError>;
}

/// Closes a backend error over the exact runtime instance and a core-owned
/// device failure domain.
pub fn classify_device_error<R: DeviceRuntime + ?Sized>(
    runtime: &R,
    identity: ExecutionIdentityEnvelope,
    error: &R::Error,
) -> Result<IdentifiedFailure, VNextError> {
    runtime.descriptor().validate()?;
    if identity.parts().device_id.as_ref() != Some(&runtime.descriptor().id)
        || identity
            .parts()
            .runtime_implementation_fingerprint
            .as_deref()
            != Some(
                runtime
                    .descriptor()
                    .runtime_implementation_fingerprint
                    .as_str(),
            )
    {
        return Err(VNextError::InvalidExecutionPlan {
            reason: "device error identity differs from the concrete runtime device implementation"
                .to_owned(),
        });
    }
    IdentifiedFailure::new(identity, runtime.describe_error(error)?.into_failure())
}

#[cfg(test)]
mod execution_timing_tests {
    use super::*;
    use crate::{ReusableExecutionBucketSpec, ReusableExecutionCapacity, ReusableExecutionClassId};

    #[test]
    fn native_operation_identity_is_portable_and_bounded() {
        let identity = DeviceNativeOperationId::new("cuda.op_1:variant/path-name").unwrap();
        assert_eq!(identity.as_str(), "cuda.op_1:variant/path-name");
        assert!(DeviceNativeOperationId::new("").is_none());
        assert!(DeviceNativeOperationId::new("device zero").is_none());
        assert!(DeviceNativeOperationId::new("native.操作").is_none());
        let oversized = Box::leak(
            "x".repeat(DeviceNativeOperationId::MAX_BYTES + 1)
                .into_boxed_str(),
        );
        assert!(DeviceNativeOperationId::new(oversized).is_none());
        assert_eq!(DEVICE_COPY_NATIVE_OPERATION_ID.as_str(), "device.copy");
        assert_eq!(HOST_UPLOAD_NATIVE_OPERATION_ID.as_str(), "host.upload");
        assert_eq!(DEVICE_ZERO_NATIVE_OPERATION_ID.as_str(), "device.zero");
    }

    #[test]
    fn timing_capabilities_are_independent_from_compute_path_requirement() {
        assert!(DeviceTimingMode::Replay.completion_enabled());
        assert!(DeviceTimingMode::Replay.physical_span_attribution_enabled());
        assert!(!DeviceTimingMode::Replay.kernel_attribution_enabled());
        assert!(DeviceTimingMode::Kernel.physical_span_attribution_enabled());
        assert!(DeviceTimingMode::Kernel.kernel_attribution_enabled());
        assert!(!DeviceTimingMode::Kernel.direct_reusable_execution_allowed());
        assert!(DeviceTimingMode::Verification.completion_enabled());
        assert!(DeviceTimingMode::Verification.physical_span_attribution_enabled());
        assert!(DeviceTimingMode::Verification.kernel_attribution_enabled());
        assert!(!DeviceTimingMode::Verification.direct_reusable_execution_allowed());
        assert!(!DeviceTimingMode::Completion.physical_span_attribution_enabled());
        assert!(!DeviceTimingMode::Off.completion_enabled());

        let mut batch = DeviceCommandBatch::<()>::with_capacity_timing_and_compute_path(
            1,
            DeviceTimingMode::Replay,
            DeviceComputePathRequirement::EagerOnly,
        );
        assert_eq!(
            batch.compute_path_requirement(),
            DeviceComputePathRequirement::EagerOnly
        );
        assert_eq!(
            batch.attribution_requirement(),
            DeviceSubmissionAttributionRequirement::None
        );
        batch.require_logical_execution_path_attribution();
        assert_eq!(
            batch.attribution_requirement(),
            DeviceSubmissionAttributionRequirement::LogicalExecutionPath
        );
        assert_eq!(batch.timing_mode(), DeviceTimingMode::Replay);
    }

    #[test]
    fn mixed_replay_boundaries_are_explicit_canonical_batch_metadata() {
        let mut batch = DeviceCommandBatch::<()>::with_capacity_timing_and_compute_path(
            2,
            DeviceTimingMode::Replay,
            DeviceComputePathRequirement::ReplayedWithDeclaredEagerBoundaries,
        );
        batch
            .set_declared_eager_compute_node_indices(vec![0, 3])
            .unwrap();
        assert_eq!(batch.declared_eager_compute_node_indices(), &[0, 3]);
        assert_eq!(
            serde_json::to_value(batch.compute_path_requirement()).unwrap(),
            "replayed_with_declared_eager_boundaries"
        );

        let mut duplicate = DeviceCommandBatch::<()>::with_capacity_timing_and_compute_path(
            2,
            DeviceTimingMode::Replay,
            DeviceComputePathRequirement::ReplayedWithDeclaredEagerBoundaries,
        );
        assert!(duplicate
            .set_declared_eager_compute_node_indices(vec![1, 1])
            .is_err());
        let mut wrong_mode = DeviceCommandBatch::<()>::with_capacity(1);
        assert!(wrong_mode
            .set_declared_eager_compute_node_indices(vec![0])
            .is_err());
    }

    #[test]
    fn command_timing_requires_positive_ordered_nonoverlapping_intervals() {
        assert!(
            DeviceExecutionInterval::new(DeviceExecutionIntervalKind::Compute, 10, 10).is_none()
        );
        assert!(
            DeviceExecutionInterval::new(DeviceExecutionIntervalKind::Compute, 11, 10).is_none()
        );

        let first =
            DeviceExecutionInterval::new(DeviceExecutionIntervalKind::Compute, 10, 20).unwrap();
        let adjacent =
            DeviceExecutionInterval::new(DeviceExecutionIntervalKind::Transfer, 20, 30).unwrap();
        let overlapping =
            DeviceExecutionInterval::new(DeviceExecutionIntervalKind::Transfer, 19, 30).unwrap();
        assert!(DeviceCommandExecutionTiming::new(0, vec![first, adjacent]).is_some());
        assert!(DeviceCommandExecutionTiming::new(0, vec![first, overlapping]).is_none());
        let labeled = DeviceExecutionInterval::new_labeled(
            DeviceExecutionIntervalKind::Compute,
            30,
            40,
            "projection.qkv",
        )
        .unwrap();
        assert_eq!(labeled.subwork_id(), Some("projection.qkv"));
        assert!(DeviceExecutionInterval::new_labeled(
            DeviceExecutionIntervalKind::Compute,
            30,
            40,
            "",
        )
        .is_none());
    }

    #[test]
    fn submission_timing_requires_complete_nonoverlapping_command_coverage() {
        let command = |command_index| {
            DeviceCommandExecutionTiming::new(
                command_index,
                vec![
                    DeviceExecutionInterval::new(DeviceExecutionIntervalKind::Compute, 0, 1)
                        .unwrap(),
                ],
            )
            .unwrap()
        };
        let commands = DeviceSubmissionExecutionTiming::new(vec![command(0), command(1)]).unwrap();
        assert_eq!(commands.command_count(), 2);
        assert_eq!(commands.spans().len(), 2);
        assert!(commands
            .spans()
            .iter()
            .all(|span| span.kind() == DeviceExecutionSpanKind::EagerCommand));
        assert!(DeviceSubmissionExecutionTiming::new(vec![command(0), command(2)]).is_none());
        assert!(DeviceSubmissionExecutionTiming::new(vec![command(1), command(1)]).is_none());
        assert!(DeviceSubmissionExecutionTiming::new(vec![command(2), command(1)]).is_none());
    }

    #[test]
    fn submission_timing_preserves_measured_and_unavailable_physical_spans() {
        let eager = DeviceSubmissionExecutionSpan::measured(
            0,
            1,
            DeviceExecutionSpanKind::EagerCommand,
            vec![
                DeviceExecutionInterval::new(DeviceExecutionIntervalKind::Transfer, 0, 10).unwrap(),
            ],
        )
        .unwrap();
        let replay = DeviceSubmissionExecutionSpan::measured(
            1,
            4,
            DeviceExecutionSpanKind::ReusableExecutable,
            vec![DeviceExecutionInterval::new_labeled(
                DeviceExecutionIntervalKind::Compute,
                10,
                40,
                "cuda reusable executable",
            )
            .unwrap()],
        )
        .unwrap()
        .with_reusable_executable_fingerprint("a".repeat(64))
        .unwrap();
        let unavailable = DeviceSubmissionExecutionSpan::unavailable(
            4,
            5,
            DeviceExecutionSpanKind::EagerCommand,
            DeviceTimingUnavailableReason::BackendMeasurementFailed,
        )
        .unwrap();

        let timing =
            DeviceSubmissionExecutionTiming::from_spans(5, vec![eager, replay, unavailable])
                .unwrap();
        assert_eq!(timing.command_count(), 5);
        assert_eq!(
            timing.span_for_command(2).unwrap().kind(),
            DeviceExecutionSpanKind::ReusableExecutable
        );
        assert_eq!(
            timing
                .span_for_command(2)
                .unwrap()
                .reusable_executable_fingerprint(),
            Some("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
        );
        assert_eq!(
            serde_json::to_value(timing.span_for_command(2).unwrap())
                .unwrap()
                .get("reusable_executable_fingerprint"),
            Some(&serde_json::json!(
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
            ))
        );
        assert_eq!(
            timing
                .span_for_command(4)
                .unwrap()
                .measurement()
                .unavailable_reason(),
            Some(DeviceTimingUnavailableReason::BackendMeasurementFailed)
        );
        assert!(timing.span_for_command(5).is_none());
    }

    #[test]
    fn physical_spans_reject_gaps_overlaps_and_invalid_eager_ranges() {
        let interval = || {
            vec![DeviceExecutionInterval::new(DeviceExecutionIntervalKind::Compute, 0, 1).unwrap()]
        };
        assert!(DeviceSubmissionExecutionSpan::measured(
            0,
            2,
            DeviceExecutionSpanKind::EagerCommand,
            interval(),
        )
        .is_none());
        assert!(DeviceSubmissionExecutionSpan::measured(
            0,
            1,
            DeviceExecutionSpanKind::EagerCommand,
            interval(),
        )
        .unwrap()
        .with_reusable_executable_fingerprint("a".repeat(64))
        .is_none());
        assert!(DeviceSubmissionExecutionSpan::measured(
            0,
            2,
            DeviceExecutionSpanKind::ReusableExecutable,
            interval(),
        )
        .unwrap()
        .with_reusable_executable_fingerprint("A".repeat(64))
        .is_none());
        let first = DeviceSubmissionExecutionSpan::measured(
            0,
            1,
            DeviceExecutionSpanKind::EagerCommand,
            interval(),
        )
        .unwrap();
        assert!(serde_json::to_value(&first)
            .unwrap()
            .get("reusable_executable_fingerprint")
            .is_none());
        let gap = DeviceSubmissionExecutionSpan::measured(
            2,
            3,
            DeviceExecutionSpanKind::EagerCommand,
            interval(),
        )
        .unwrap();
        assert!(DeviceSubmissionExecutionTiming::from_spans(3, vec![first.clone(), gap]).is_none());
        let overlap = DeviceSubmissionExecutionSpan::measured(
            0,
            2,
            DeviceExecutionSpanKind::ReusableExecutable,
            interval(),
        )
        .unwrap();
        assert!(DeviceSubmissionExecutionTiming::from_spans(2, vec![first, overlap]).is_none());
    }

    #[test]
    fn native_graph_node_observation_belongs_only_to_replayed_work() {
        let row = |execution_path, graph_nodes| {
            DeviceNativeWorkAttribution::new(
                0,
                Some(0),
                DeviceCommandPhase::Compute,
                DeviceNativeOperationId::new("test.compute").unwrap(),
                execution_path,
                DeviceBatchingForm::Scalar,
                1,
                1,
                1,
                0,
                graph_nodes,
            )
        };

        assert!(row(DeviceExecutionPath::Eager, Some(2)).is_none());
        let replayed = row(DeviceExecutionPath::Replayed, Some(2)).unwrap();
        assert_eq!(replayed.reusable_graph_node_count(), Some(2));
        assert_eq!(
            serde_json::to_value(replayed).unwrap()["reusable_graph_node_count"],
            serde_json::json!(2)
        );
    }

    #[test]
    fn native_work_attribution_preserves_bounded_participant_range() {
        let row = DeviceNativeWorkAttribution::with_participant_range(
            3,
            Some(7),
            DeviceCommandPhase::Initialization,
            DeviceNativeOperationId::new("test.restore").unwrap(),
            DeviceExecutionPath::Eager,
            DeviceBatchingForm::Scalar,
            2,
            1,
            4,
            0,
            1,
            None,
        )
        .unwrap();
        assert_eq!(row.participant_start(), 2);
        assert_eq!(row.participant_count(), 1);
        assert_eq!(row.participant_end(), 3);
        assert!(DeviceNativeWorkAttribution::with_participant_range(
            3,
            Some(7),
            DeviceCommandPhase::Initialization,
            DeviceNativeOperationId::new("test.restore").unwrap(),
            DeviceExecutionPath::Eager,
            DeviceBatchingForm::Scalar,
            u32::MAX,
            2,
            4,
            0,
            1,
            None,
        )
        .is_none());
    }

    #[test]
    fn native_dependency_wait_attribution_requires_eager_dynamic_binding() {
        let row = |phase, node, start, participants, tokens, path, compute, transfers, waits| {
            DeviceNativeWorkAttribution::with_participant_range_and_dependencies(
                0,
                node,
                phase,
                DeviceNativeOperationId::new("test.retained_validation").unwrap(),
                path,
                DeviceBatchingForm::Scalar,
                start,
                participants,
                tokens,
                compute,
                transfers,
                None,
                waits,
            )
        };
        for (compute, transfers) in [(1, 1), (0, 0)] {
            let work = row(
                DeviceCommandPhase::DynamicBinding,
                None,
                0,
                0,
                0,
                DeviceExecutionPath::Eager,
                compute,
                transfers,
                1,
            )
            .unwrap();
            assert_eq!(work.compute_dispatch_count(), compute);
            assert_eq!(work.transfer_command_count(), transfers);
            assert_eq!(work.dependency_wait_count(), 1);
            assert_eq!(
                serde_json::to_value(work).unwrap()["dependency_wait_count"],
                1
            );
        }
        for (phase, node, start, participants, tokens, path) in [
            (
                DeviceCommandPhase::Compute,
                None,
                0,
                0,
                0,
                DeviceExecutionPath::Eager,
            ),
            (
                DeviceCommandPhase::Initialization,
                None,
                0,
                0,
                0,
                DeviceExecutionPath::Eager,
            ),
            (
                DeviceCommandPhase::ResultBinding,
                None,
                0,
                0,
                0,
                DeviceExecutionPath::Eager,
            ),
            (
                DeviceCommandPhase::DynamicBinding,
                Some(0),
                0,
                1,
                1,
                DeviceExecutionPath::Eager,
            ),
            (
                DeviceCommandPhase::DynamicBinding,
                None,
                1,
                0,
                0,
                DeviceExecutionPath::Eager,
            ),
            (
                DeviceCommandPhase::DynamicBinding,
                None,
                0,
                1,
                0,
                DeviceExecutionPath::Eager,
            ),
            (
                DeviceCommandPhase::DynamicBinding,
                None,
                0,
                0,
                1,
                DeviceExecutionPath::Eager,
            ),
            (
                DeviceCommandPhase::DynamicBinding,
                None,
                0,
                0,
                0,
                DeviceExecutionPath::Replayed,
            ),
        ] {
            assert!(row(phase, node, start, participants, tokens, path, 0, 0, 1).is_none());
        }
        for form in [
            DeviceBatchingForm::Packed,
            DeviceBatchingForm::ParticipantLoop,
        ] {
            assert!(
                DeviceNativeWorkAttribution::with_participant_range_and_dependencies(
                    0,
                    None,
                    DeviceCommandPhase::DynamicBinding,
                    DeviceNativeOperationId::new("test.retained_validation").unwrap(),
                    DeviceExecutionPath::Eager,
                    form,
                    0,
                    0,
                    0,
                    0,
                    0,
                    None,
                    1,
                )
                .is_none()
            );
        }
        assert!(row(
            DeviceCommandPhase::DynamicBinding,
            None,
            0,
            0,
            0,
            DeviceExecutionPath::Eager,
            0,
            0,
            0,
        )
        .is_none());
        assert!(DeviceNativeWorkAttribution::new(
            0,
            None,
            DeviceCommandPhase::DynamicBinding,
            DeviceNativeOperationId::new("test.retained_validation").unwrap(),
            DeviceExecutionPath::Eager,
            DeviceBatchingForm::Scalar,
            0,
            0,
            0,
            0,
            None,
        )
        .is_none());
    }

    #[test]
    fn dependency_interval_remains_distinct_from_compute_and_transfer() {
        let interval =
            DeviceExecutionInterval::new(DeviceExecutionIntervalKind::Dependency, 10, 25).unwrap();
        assert_eq!(interval.kind().as_str(), "dependency");
        assert_eq!(
            serde_json::to_value(interval).unwrap()["kind"],
            "dependency"
        );
    }

    fn replay_test_program_id() -> DeviceReusableExecutionProgramId {
        let plan_hash: PlanHash =
            serde_json::from_value(serde_json::json!("a".repeat(64))).unwrap();
        let bucket = ReusableExecutionBucketSpec::new(
            ReusableExecutionClassId::new("device-attribution-test").unwrap(),
            ReusableExecutionCapacity::new(2, 3, 1).unwrap(),
        )
        .unwrap();
        DeviceReusableExecutionProgramId::new(
            plan_hash,
            "b".repeat(64),
            ExecutionLaneId::mint().unwrap(),
            bucket.bucket_id().clone(),
            "c".repeat(64),
            "d".repeat(64),
            7,
            2,
            3,
            1,
        )
        .unwrap()
    }

    fn replay_test_physical(
        execution_path: DeviceExecutionPath,
        node_index: u32,
        graph_node_count: Option<u64>,
    ) -> DeviceNativeWorkAttribution {
        DeviceNativeWorkAttribution::new(
            0,
            Some(node_index),
            DeviceCommandPhase::Compute,
            DeviceNativeOperationId::new("vnext_reusable_execution").unwrap(),
            execution_path,
            DeviceBatchingForm::ParticipantLoop,
            2,
            3,
            1,
            0,
            graph_node_count,
        )
        .unwrap()
    }

    fn replay_test_logical(
        ordinal: u32,
        node_index: u32,
        graph_node_count: u64,
    ) -> DeviceReplayedLogicalCommandAttribution {
        replay_test_logical_with_tokens(ordinal, node_index, 3, graph_node_count)
    }

    fn replay_test_logical_with_tokens(
        ordinal: u32,
        node_index: u32,
        token_count: u64,
        graph_node_count: u64,
    ) -> DeviceReplayedLogicalCommandAttribution {
        DeviceReplayedLogicalCommandAttribution::new(
            ordinal,
            node_index,
            DeviceNativeOperationId::new("test.logical.compute").unwrap(),
            DeviceBatchingForm::ParticipantLoop,
            2,
            token_count,
            1,
            0,
            graph_node_count,
        )
        .unwrap()
    }

    #[test]
    fn replayed_segment_separates_one_physical_launch_from_logical_plan_nodes() {
        let attribution = DeviceSubmissionAttribution::with_replayed_segments(
            vec![replay_test_physical(
                DeviceExecutionPath::Replayed,
                4,
                Some(5),
            )],
            vec![DeviceReplayedSegmentAttribution::new(
                0,
                replay_test_program_id(),
                DeviceReusableExecutionSegment::new(0, 4, 6, 2).unwrap(),
                "e".repeat(64),
                vec![
                    replay_test_logical_with_tokens(0, 4, 3, 2),
                    replay_test_logical_with_tokens(1, 5, 1, 3),
                ],
            )
            .unwrap()],
        )
        .unwrap();

        assert_eq!(attribution.commands().len(), 1);
        assert_eq!(attribution.replayed_segments().len(), 1);
        assert_eq!(
            attribution.replayed_segments()[0].logical_commands().len(),
            2
        );
    }

    #[test]
    fn replayed_segment_rejects_incomplete_or_mismatched_logical_attribution() {
        assert!(DeviceReplayedLogicalCommandAttribution::new(
            0,
            4,
            DeviceNativeOperationId::new("test.logical.compute").unwrap(),
            DeviceBatchingForm::ParticipantLoop,
            2,
            3,
            1,
            0,
            0,
        )
        .is_none());

        let segment = DeviceReusableExecutionSegment::new(0, 4, 6, 2).unwrap();
        assert!(DeviceReplayedSegmentAttribution::new(
            0,
            replay_test_program_id(),
            segment.clone(),
            "e".repeat(64),
            vec![replay_test_logical(0, 4, 2), replay_test_logical(1, 6, 3)],
        )
        .is_none());

        let replayed = || {
            DeviceReplayedSegmentAttribution::new(
                0,
                replay_test_program_id(),
                segment.clone(),
                "e".repeat(64),
                vec![replay_test_logical(0, 4, 2), replay_test_logical(1, 5, 3)],
            )
            .unwrap()
        };
        assert!(DeviceSubmissionAttribution::with_replayed_segments(
            vec![replay_test_physical(
                DeviceExecutionPath::Replayed,
                4,
                Some(4),
            )],
            vec![replayed()],
        )
        .is_none());
        assert!(DeviceSubmissionAttribution::with_replayed_segments(
            vec![replay_test_physical(DeviceExecutionPath::Eager, 4, None)],
            vec![replayed()],
        )
        .is_none());
        assert!(DeviceSubmissionAttribution::with_replayed_segments(
            vec![replay_test_physical(
                DeviceExecutionPath::Replayed,
                5,
                Some(5),
            )],
            vec![replayed()],
        )
        .is_none());
    }
}

#[cfg(test)]
mod deferred_cleanup_tests {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, AtomicUsize};
    use std::sync::{Arc, Barrier};

    struct ScriptedCleanup {
        outcomes: VecDeque<DeferredDeviceCleanupDisposition>,
        attempts: Arc<AtomicUsize>,
        dropped: Arc<AtomicBool>,
    }

    impl DeferredDeviceCleanupTask for ScriptedCleanup {
        fn try_cleanup(&mut self) -> DeferredDeviceCleanupDisposition {
            self.attempts.fetch_add(1, Ordering::AcqRel);
            self.outcomes
                .pop_front()
                .unwrap_or(DeferredDeviceCleanupDisposition::Completed)
        }
    }

    impl Drop for ScriptedCleanup {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::Release);
        }
    }

    struct PanicOnceCleanup {
        first: bool,
        attempts: Arc<AtomicUsize>,
    }

    impl DeferredDeviceCleanupTask for PanicOnceCleanup {
        fn try_cleanup(&mut self) -> DeferredDeviceCleanupDisposition {
            self.attempts.fetch_add(1, Ordering::AcqRel);
            if self.first {
                self.first = false;
                panic!("injected deferred cleanup panic");
            }
            DeferredDeviceCleanupDisposition::Completed
        }
    }

    struct BlockingCleanup {
        entered: Arc<Barrier>,
        release: Arc<Barrier>,
    }

    impl DeferredDeviceCleanupTask for BlockingCleanup {
        fn try_cleanup(&mut self) -> DeferredDeviceCleanupDisposition {
            self.entered.wait();
            self.release.wait();
            DeferredDeviceCleanupDisposition::Completed
        }
    }

    fn scripted(
        outcomes: impl IntoIterator<Item = DeferredDeviceCleanupDisposition>,
    ) -> (ScriptedCleanup, Arc<AtomicUsize>, Arc<AtomicBool>) {
        let attempts = Arc::new(AtomicUsize::new(0));
        let dropped = Arc::new(AtomicBool::new(false));
        (
            ScriptedCleanup {
                outcomes: outcomes.into_iter().collect(),
                attempts: Arc::clone(&attempts),
                dropped: Arc::clone(&dropped),
            },
            attempts,
            dropped,
        )
    }

    #[test]
    fn encoded_operation_preserves_program_dynamic_compute_and_result_boundaries() {
        let operation = EncodedDeviceOperation::compute("compute")
            .with_program_binding("program-bind")
            .with_dynamic_binding("bind-a")
            .with_dynamic_binding("bind-b")
            .with_result_binding("writeback");
        let mut batch = DeviceCommandBatch::with_capacity(5);
        batch.push_operation(0, operation);

        let entries = batch.into_entries();
        assert_eq!(
            entries
                .iter()
                .map(DeviceCommandEntry::phase)
                .collect::<Vec<_>>(),
            vec![
                DeviceCommandPhase::DynamicBinding,
                DeviceCommandPhase::DynamicBinding,
                DeviceCommandPhase::DynamicBinding,
                DeviceCommandPhase::Compute,
                DeviceCommandPhase::ResultBinding,
            ]
        );
        assert_eq!(
            entries
                .into_iter()
                .map(DeviceCommandEntry::into_parts)
                .map(|(_, _, _, command)| command)
                .collect::<Vec<_>>(),
            vec!["program-bind", "bind-a", "bind-b", "compute", "writeback",]
        );
    }

    #[test]
    fn node_initialization_carries_core_owned_logical_work() {
        let logical_work =
            DeviceCommandLogicalWork::new(DeviceBatchingForm::Packed, 4, 17).unwrap();
        let mut batch = DeviceCommandBatch::with_capacity(1);
        batch.push_node_initialization(7, logical_work, "workspace-zero");

        let mut entries = batch.into_entries();
        assert_eq!(entries.len(), 1);
        let entry = entries.pop().unwrap();
        assert_eq!(entry.phase(), DeviceCommandPhase::Initialization);
        assert_eq!(entry.node_index(), Some(7));
        assert_eq!(entry.logical_work(), Some(logical_work));
        assert_eq!(entry.command(), &"workspace-zero");
        assert_eq!(logical_work.participant_start(), 0);
        assert_eq!(logical_work.participant_end(), 4);
        let scoped =
            DeviceCommandLogicalWork::for_participant_range(DeviceBatchingForm::Scalar, 3, 1, 5)
                .unwrap();
        assert_eq!(scoped.participant_start(), 3);
        assert_eq!(scoped.participant_count(), 1);
        assert_eq!(scoped.participant_end(), 4);
        assert!(DeviceCommandLogicalWork::new(DeviceBatchingForm::Packed, 0, 17).is_err());
        assert!(DeviceCommandLogicalWork::for_participant_range(
            DeviceBatchingForm::Packed,
            u32::MAX,
            2,
            17,
        )
        .is_err());
    }

    #[test]
    fn reusable_execution_observation_preserves_each_fallback_and_replay_counter() {
        let mut observation = DeviceReusableExecutionObservation::default();
        observation.observe_candidate_segment();
        observation.observe_captured_segment();
        observation.observe_uploaded_segment();
        observation.observe_cache_hit_segment();
        observation.observe_cached_rejected_segment();
        observation.observe_capture_rejection();
        observation.observe_quiescence_deferred_segment();
        observation.observe_capacity_deferred_segment();
        observation.observe_outside_preparation_segment();
        observation.observe_evicted_segment();
        observation.observe_replayed_segment(3);
        observation.observe_eager_command();

        assert_eq!(observation.candidate_segments(), 1);
        assert_eq!(observation.captured_segments(), 1);
        assert_eq!(observation.uploaded_segments(), 1);
        assert_eq!(observation.cache_hit_segments(), 1);
        assert_eq!(observation.cached_rejected_segments(), 1);
        assert_eq!(observation.capture_rejected_segments(), 1);
        assert_eq!(observation.quiescence_deferred_segments(), 1);
        assert_eq!(observation.capacity_deferred_segments(), 1);
        assert_eq!(observation.outside_preparation_segments(), 1);
        assert_eq!(observation.evicted_segments(), 1);
        assert_eq!(observation.replayed_segments(), 1);
        assert_eq!(observation.replayed_commands(), 3);
        assert_eq!(observation.eager_commands(), 1);

        let value = serde_json::to_value(observation).expect("observation serializes");
        for field in [
            "candidate_segments",
            "captured_segments",
            "uploaded_segments",
            "cache_hit_segments",
            "cached_rejected_segments",
            "capture_rejected_segments",
            "quiescence_deferred_segments",
            "capacity_deferred_segments",
            "outside_preparation_segments",
            "evicted_segments",
            "replayed_segments",
            "eager_commands",
        ] {
            assert_eq!(value[field], 1, "counter {field} must remain typed");
        }
        assert_eq!(value["replayed_commands"], 3);
    }

    #[test]
    fn retryable_and_quarantined_cleanup_owners_remain_reachable() {
        for first in [
            DeferredDeviceCleanupDisposition::Retryable,
            DeferredDeviceCleanupDisposition::Quarantined,
        ] {
            let domain = new_deferred_device_cleanup_domain();
            let (task, attempts, dropped) =
                scripted([first, DeferredDeviceCleanupDisposition::Completed]);
            defer_device_cleanup(domain, task);

            let first_receipt = maintain_deferred_device_cleanups(domain, 1);
            assert_eq!(first_receipt.attempted(), 1);
            assert_eq!(first_receipt.completed(), 0);
            assert_eq!(first_receipt.status_after().pending(), 1);
            assert!(!dropped.load(Ordering::Acquire));

            let second_receipt = maintain_deferred_device_cleanups(domain, 1);
            assert_eq!(second_receipt.completed(), 1);
            assert_eq!(second_receipt.status_after().pending(), 0);
            assert_eq!(attempts.load(Ordering::Acquire), 2);
            assert!(dropped.load(Ordering::Acquire));
            assert!(retire_deferred_device_cleanup_domain(domain));
        }
    }

    #[test]
    fn panicking_cleanup_owner_is_retried_in_place() {
        let domain = new_deferred_device_cleanup_domain();
        let attempts = Arc::new(AtomicUsize::new(0));
        defer_device_cleanup(
            domain,
            PanicOnceCleanup {
                first: true,
                attempts: Arc::clone(&attempts),
            },
        );

        let first = maintain_deferred_device_cleanups(domain, 1);
        assert_eq!(first.panicked(), 1);
        assert_eq!(first.status_after().panicked(), 1);
        assert_eq!(first.status_after().pending(), 1);
        let second = maintain_deferred_device_cleanups(domain, 1);
        assert_eq!(second.completed(), 1);
        assert_eq!(second.status_after().pending(), 0);
        assert_eq!(attempts.load(Ordering::Acquire), 2);
        assert!(retire_deferred_device_cleanup_domain(domain));
    }

    #[test]
    fn saturation_keeps_every_owner_and_bounds_each_maintenance_pass() {
        let domain = new_deferred_device_cleanup_domain();
        let task_count = MAX_DEFERRED_DEVICE_CLEANUP_TASKS + 1;
        for _ in 0..task_count {
            let (task, _, _) = scripted([DeferredDeviceCleanupDisposition::Completed]);
            defer_device_cleanup(domain, task);
        }
        let saturated = deferred_device_cleanup_status(domain);
        assert_eq!(saturated.pending(), task_count);
        assert!(saturated.is_saturated());

        let first = maintain_deferred_device_cleanups(
            domain,
            MAX_DEFERRED_DEVICE_CLEANUP_MAINTENANCE_TASKS,
        );
        assert_eq!(first.attempted(), MAX_DEFERRED_DEVICE_CLEANUP_TASKS);
        assert_eq!(first.completed(), MAX_DEFERRED_DEVICE_CLEANUP_TASKS);
        assert_eq!(first.status_after().pending(), 1);
        let second = maintain_deferred_device_cleanups(domain, 1);
        assert_eq!(second.completed(), 1);
        assert_eq!(second.status_after().pending(), 0);
        assert!(retire_deferred_device_cleanup_domain(domain));
    }

    #[test]
    fn blocked_cleanup_does_not_withhold_sibling_task_or_registry() {
        let domain = new_deferred_device_cleanup_domain();
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        defer_device_cleanup(
            domain,
            BlockingCleanup {
                entered: Arc::clone(&entered),
                release: Arc::clone(&release),
            },
        );
        let (ready, _, _) = scripted([DeferredDeviceCleanupDisposition::Completed]);
        defer_device_cleanup(domain, ready);

        let (blocked_receipt, ready_receipt) = std::thread::scope(|scope| {
            let worker = std::thread::Builder::new()
                .name("vnext-cleanup-domain-isolation".to_owned())
                .spawn_scoped(scope, move || maintain_deferred_device_cleanups(domain, 2))
                .expect("the single bounded cleanup isolation worker starts");
            entered.wait();
            let ready_receipt = maintain_deferred_device_cleanups(domain, 1);
            release.wait();
            let blocked_receipt = worker
                .join()
                .expect("the bounded cleanup isolation worker does not panic");
            (blocked_receipt, ready_receipt)
        });

        assert_eq!(ready_receipt.completed(), 1);
        assert_eq!(blocked_receipt.completed(), 1);
        assert_eq!(deferred_device_cleanup_status(domain).pending(), 0);
        assert!(retire_deferred_device_cleanup_domain(domain));
    }
}
