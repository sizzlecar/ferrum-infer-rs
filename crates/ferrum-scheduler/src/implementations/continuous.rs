//! Continuous Batching Scheduler
//!
//! This scheduler implements iteration-level scheduling that allows dynamic
//! addition and removal of requests from running batches. Key features:
//!
//! - Iteration-level granularity: can add/remove requests between decode steps
//! - Separate prefill and decode queues for optimal scheduling
//! - Request state machine: Waiting -> Prefilling -> Decoding -> Completed
//! - Memory-aware scheduling based on KV cache usage
//! - Preemption support for long-running requests

mod admission;
mod backpressure;
mod capacity_wait;
mod capacity_yield;
mod execution_capacity;
mod iteration;
mod prefill_budget;
mod prefix_rendezvous;
mod prefix_restore;
mod pressure;
mod progress;
mod readiness;
mod slo;
mod time_policy;
mod token_admission;
mod trace;

#[cfg(test)]
mod historical_replay_tests;

pub use execution_capacity::{ExecutionCapacityDeferral, ExecutionCapacityReleaseSnapshot};
pub use prefix_rendezvous::{PrefixRendezvousCandidate, PrefixRendezvousHold, PrefixRequestKey};
pub use prefix_restore::PrefixRestoreCapacityStatus;
pub use pressure::{
    LogicalWorkGeneration, PressureEpisodeId, PressureEpisodeState, PressureHoldReleaseReason,
    PressureInvariantViolation, PressureInvariantViolationClass, PressureTransition,
    PressureTransitionKind, PressureTransitionOrdinal, PressureWaitCondition, PressureYieldKind,
    PressureYieldTransaction,
};
pub use slo::SchedulerSloSnapshot;
pub use token_admission::{
    TokenAdmissionAccepted, TokenAdmissionApply, TokenAdmissionCandidate, TokenAdmissionRound,
};

use prefix_restore::PrefixRestoreState;
use pressure::{
    LogicalWorkFrontier, PressureCandidate, PressureCoordinator, PressureDecision,
    PressureHoldStatus, PressureReleaseFenceDisposition,
};

use crate::cost_prediction::{BatchSelection, TimePlanningRound};
use crate::vnext::{
    AdmissionDeferral, AdmissionProbeOutcome, AdmissionQueueEligibility, AdmissionQueueEvent,
    AdmissionTickReceipt, AdmissionWakeEpochs, AdmissionWakeSnapshot, DynamicAdmissionQueue,
    DynamicAdmissionQueuePolicy, WaitingAdmissionTicket,
};
use crate::{
    BatchHint, BatchPlan, BatchResourceRequirements, PreemptionResult, PreemptionState,
    ScheduledRequest, Scheduler,
};
use async_trait::async_trait;
use ferrum_execution::model_executor::{
    ExecutorExecutionMaintenanceRetry, ExecutorPrefillAdmissionReceipt,
};
use ferrum_interfaces::scheduler::{PreparedPrefixRestore, SchedulerMetrics};
use ferrum_runtime::{AdmissionRejected, CapacityAvailabilityEpoch};
use ferrum_types::{
    AllocatorCapacityDomain, BatchId, FerrumError, InferenceRequest, InferenceResponse, Priority,
    RequestId, RequestIngressBoundary, RequestState, Result, SchedulerConfig,
    PROMPT_TOKENS_METADATA_KEY,
};
use indexmap::IndexMap;
use parking_lot::{Mutex, RwLock};
use serde::Serialize;
use std::{
    collections::{BTreeMap, HashMap, HashSet, VecDeque},
    num::NonZeroU64,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};
use time_policy::TimeDecision;
use tracing::{debug, info, warn};

// Keep log filters stable across the scheduler implementation modules.
const SCHEDULER_TRACE_TARGET: &str = module_path!();
const NO_CAPACITY_BACKPRESSURE_LIMIT: usize = usize::MAX;
const CAPACITY_DECODE_FREE_BLOCK_HEADROOM: usize = 1;
const CAPACITY_MIXED_RECOMPUTE_FREE_BLOCK_HEADROOM: usize = 1;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct ContinuousBatchRuntimeConfig {
    prompt_token_estimate: bool,
    prefill_first_until_active: Option<usize>,
    prefill_step_chunk: Option<usize>,
    active_decode_prefill_chunk: Option<usize>,
    active_decode_prefill_token_budget: Option<usize>,
}

impl ContinuousBatchRuntimeConfig {
    fn from_scheduler_config(config: &SchedulerConfig) -> Self {
        Self {
            prompt_token_estimate: config.prompt_token_estimate,
            prefill_first_until_active: config.prefill_first_until_active,
            prefill_step_chunk: config.prefill_step_chunk,
            active_decode_prefill_chunk: config.active_decode_prefill_chunk,
            active_decode_prefill_token_budget: config
                .active_decode_prefill_token_budget
                .filter(|budget| *budget > 0),
        }
    }
}

/// Request phase in continuous batching
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestPhase {
    /// Waiting in queue
    Waiting,
    /// Currently in prefill phase
    Prefilling,
    /// In decode phase (generating tokens)
    Decoding,
    /// Request completed
    Completed,
    /// Request was preempted
    Preempted,
    /// Request was cancelled
    Cancelled,
    /// Typed admission failed before prefill submission.
    AdmissionFailed,
}

/// Scheduler-owned response to an authoritative execution-capacity failure.
///
/// Prefill and decode use the same decision. `YieldPlanned` is not a logical
/// release: the engine must arm and complete the physical release fence before
/// the selected frontier becomes resumable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecutionCapacityAction {
    Deferred {
        count: usize,
    },
    YieldPlanned {
        transaction: PressureYieldTransaction,
    },
    InvariantViolation {
        violation: PressureInvariantViolation,
    },
}

const EXECUTION_READINESS_PENDING: u8 = 0;
const EXECUTION_READINESS_READY: u8 = 1;
const EXECUTION_READINESS_FAILED: u8 = 2;
const EXECUTION_READINESS_CANCELLED: u8 = 3;

/// Output eligibility only: waking this original ticket grants no execution
/// capacity and cannot affect a replacement with the same RequestId.
#[derive(Debug, Clone)]
pub struct OutputReadinessWake(Arc<std::sync::atomic::AtomicBool>);

impl OutputReadinessWake {
    pub fn resume(&self) {
        self.0.store(true, Ordering::Release);
    }
}

#[derive(Debug)]
struct ExecutionReadinessState {
    status: AtomicU8,
}

/// Exact, generation-bearing wake authority for one scheduler readiness
/// deferral. A wake only makes the frontier eligible for an authoritative
/// executor reprobe; it never grants a resource permit.
#[derive(Debug, Clone)]
pub struct ExecutionReadinessWake {
    ticket_id: NonZeroU64,
    state: Arc<ExecutionReadinessState>,
}

impl ExecutionReadinessWake {
    pub const fn ticket_id(&self) -> NonZeroU64 {
        self.ticket_id
    }

    pub fn mark_ready(&self) -> bool {
        self.transition(EXECUTION_READINESS_READY)
    }

    pub fn mark_failed(&self) -> bool {
        self.transition(EXECUTION_READINESS_FAILED)
    }

    pub fn cancel(&self) -> bool {
        self.transition(EXECUTION_READINESS_CANCELLED)
    }

    fn transition(&self, next: u8) -> bool {
        self.state
            .status
            .compare_exchange(
                EXECUTION_READINESS_PENDING,
                next,
                Ordering::Release,
                Ordering::Acquire,
            )
            .is_ok()
    }
}

#[derive(Debug, Clone)]
struct ExecutionReadinessBlock {
    ticket_id: NonZeroU64,
    state: Arc<ExecutionReadinessState>,
}

impl ExecutionReadinessBlock {
    fn status(&self) -> u8 {
        self.state.status.load(Ordering::Acquire)
    }

    fn matches(&self, other: &Self) -> bool {
        self.ticket_id == other.ticket_id && Arc::ptr_eq(&self.state, &other.state)
    }
}

#[derive(Debug, Clone)]
pub struct ExecutionReadinessDeferralReceipt {
    deferred_count: usize,
    wake: ExecutionReadinessWake,
}

impl ExecutionReadinessDeferralReceipt {
    pub const fn deferred_count(&self) -> usize {
        self.deferred_count
    }

    pub const fn wake(&self) -> &ExecutionReadinessWake {
        &self.wake
    }

    pub fn into_wake(self) -> ExecutionReadinessWake {
        self.wake
    }
}

/// Scheduler receipt for a voluntary fairness yield backed by real dynamic
/// pool mutation evidence. This path never opens a capacity-pressure episode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ExecutionMaintenanceRetryReceipt {
    deferred_count: usize,
    not_before_iteration: u64,
    latest_capacity_epoch: u64,
}

impl ExecutionMaintenanceRetryReceipt {
    pub const fn deferred_count(&self) -> usize {
        self.deferred_count
    }

    pub const fn not_before_iteration(&self) -> u64 {
        self.not_before_iteration
    }

    pub const fn latest_capacity_epoch(&self) -> u64 {
        self.latest_capacity_epoch
    }
}

/// Typed terminal disposition of one physical execution-capacity yield.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionCapacityYieldDisposition {
    ProgressOwnerResumable,
    ProgressOwnerAdmissionPending,
    SelfRecomputeQueued,
    OwnerTerminal,
}

impl ExecutionCapacityYieldDisposition {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ProgressOwnerResumable => "progress_owner_resumable",
            Self::ProgressOwnerAdmissionPending => "progress_owner_admission_pending",
            Self::SelfRecomputeQueued => "self_recompute_queued",
            Self::OwnerTerminal => "owner_terminal",
        }
    }
}

/// Exact receipt for a peer victim installed behind a release fence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionCapacityPressureHoldReceipt {
    episode_id: PressureEpisodeId,
    transition_ordinal: PressureTransitionOrdinal,
    request_id: RequestId,
    progress_owner_id: RequestId,
    progress_baseline: LogicalWorkGeneration,
    progress_current: LogicalWorkGeneration,
    waiting_ticket: u64,
}

impl ExecutionCapacityPressureHoldReceipt {
    pub const fn episode_id(&self) -> PressureEpisodeId {
        self.episode_id
    }

    pub const fn transition_ordinal(&self) -> PressureTransitionOrdinal {
        self.transition_ordinal
    }

    pub const fn request_id(&self) -> &RequestId {
        &self.request_id
    }

    pub const fn progress_owner_id(&self) -> &RequestId {
        &self.progress_owner_id
    }

    pub const fn progress_baseline(&self) -> LogicalWorkGeneration {
        self.progress_baseline
    }

    pub const fn progress_current(&self) -> LogicalWorkGeneration {
        self.progress_current
    }

    pub const fn waiting_ticket(&self) -> u64 {
        self.waiting_ticket
    }
}

/// Terminal result of one physical execution-capacity yield transaction.
///
/// A completed release can make a peer progress owner runnable, require typed
/// admission for a held peer promoted by a safe owner rotation, queue the same
/// logical frontier for recompute, or close because the owner became terminal.
/// The engine only directly resubmits a peer owner for
/// `ProgressOwnerResumable`; rotated owners and self recompute progress through
/// normal waiting admission after the release fence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionCapacityYieldCompletion {
    victim_requeued: bool,
    installed_hold: Option<ExecutionCapacityPressureHoldReceipt>,
    release_transition_ordinal: PressureTransitionOrdinal,
    resumable_transition_ordinal: Option<PressureTransitionOrdinal>,
    owner_admission_pending_transition_ordinal: Option<PressureTransitionOrdinal>,
    closed_transition_ordinal: Option<PressureTransitionOrdinal>,
    disposition: ExecutionCapacityYieldDisposition,
}

/// Preserve a completed queue mutation when later fence finalization fails.
/// This is logical feedback, not proof of physical resource release.
#[derive(Debug)]
pub struct ExecutionCapacityYieldFailure {
    victim_requeued: bool,
    error: FerrumError,
}

impl ExecutionCapacityYieldFailure {
    pub fn into_parts(self) -> (bool, FerrumError) {
        (self.victim_requeued, self.error)
    }
}

impl ExecutionCapacityYieldCompletion {
    pub const fn victim_requeued(&self) -> bool {
        self.victim_requeued
    }

    pub const fn installed_hold(&self) -> Option<&ExecutionCapacityPressureHoldReceipt> {
        self.installed_hold.as_ref()
    }

    pub const fn progress_owner_resumable(&self) -> bool {
        matches!(
            self.disposition,
            ExecutionCapacityYieldDisposition::ProgressOwnerResumable
        )
    }

    pub const fn release_transition_ordinal(&self) -> PressureTransitionOrdinal {
        self.release_transition_ordinal
    }

    pub const fn resumable_transition_ordinal(&self) -> Option<PressureTransitionOrdinal> {
        self.resumable_transition_ordinal
    }

    pub const fn owner_admission_pending_transition_ordinal(
        &self,
    ) -> Option<PressureTransitionOrdinal> {
        self.owner_admission_pending_transition_ordinal
    }

    pub const fn closed_transition_ordinal(&self) -> Option<PressureTransitionOrdinal> {
        self.closed_transition_ordinal
    }

    pub const fn closed_reason(&self) -> Option<PressureHoldReleaseReason> {
        match self.disposition {
            ExecutionCapacityYieldDisposition::OwnerTerminal => {
                Some(PressureHoldReleaseReason::OwnerTerminal)
            }
            ExecutionCapacityYieldDisposition::ProgressOwnerResumable
            | ExecutionCapacityYieldDisposition::ProgressOwnerAdmissionPending
            | ExecutionCapacityYieldDisposition::SelfRecomputeQueued => None,
        }
    }

    pub const fn disposition(&self) -> ExecutionCapacityYieldDisposition {
        self.disposition
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ExecutionMaintenanceRetryTicket {
    not_before_iteration: u64,
    latest_capacity_epoch: u64,
}

/// Extended scheduled request with continuous batching metadata
#[derive(Debug, Clone)]
pub struct ContinuousBatchRequest {
    /// Base scheduled request
    pub inner: ScheduledRequest,
    /// Current phase
    pub phase: RequestPhase,
    /// Number of prefill tokens
    pub prefill_tokens: usize,
    /// Number of decode tokens generated
    pub decode_tokens: usize,
    /// Keep recompute after the first output outside the TTFT deadline.
    slo_first_token_emitted: bool,
    /// Phase-independent logical progress and resident-work state.
    logical_work_frontier: LogicalWorkFrontier,
    /// Optional restore state for this admission, separate from compute work.
    prefix_restore: PrefixRestoreState,
    prefix_rendezvous: prefix_rendezvous::PrefixRendezvousRequestState,
    /// KV cache blocks allocated
    pub kv_blocks: Vec<ferrum_types::BlockId>,
    /// Whether prefill is chunked
    pub chunked_prefill: bool,
    /// Current chunk offset for chunked prefill
    pub prefill_chunk_offset: usize,
    /// Request-local upper bound learned from definitely-not-submitted
    /// execution-capacity probes.
    pub prefill_execution_chunk_ceiling: Option<usize>,
    /// Last iteration this request was processed
    pub last_iteration: u64,
    /// Time spent in prefill (ms)
    pub prefill_time_ms: u64,
    /// Time spent in decode (ms)
    pub decode_time_ms: u64,
    /// Capacity-deferred requests wait for real capacity release before re-admission.
    pub capacity_deferred_until_release_epoch: u64,
    /// Capacity evidence epoch in which a mixed recompute attempt made no recorded progress.
    pub capacity_deferred_mixed_attempt_epoch: Option<u64>,
    /// Release epoch in which an otherwise idle scheduler already retried this request.
    pub capacity_deferred_empty_retry_epoch: Option<u64>,
    /// True when a decode request was evicted to waiting and must recompute KV.
    pub capacity_deferred_from_decode: bool,
    /// Stable identity retained across waiting -> active -> waiting cycles.
    pub waiting_admission_ticket: Option<WaitingAdmissionTicket>,
    /// Exact PlanRuntime capacity predicate suppressing blind execution retries.
    pub execution_capacity_deferral: Option<ExecutionCapacityDeferral>,
    /// Exact non-capacity readiness ticket, currently used for Request-state
    /// hazards. It is compare-exact so a stale waiter cannot unblock a newer
    /// frontier generation that reuses the same product request id.
    execution_readiness_block: Option<ExecutionReadinessBlock>,
    output_readiness: Option<OutputReadinessWake>,
    /// Scheduler-owned fairness yield after a proven physical backing mutation.
    execution_maintenance_retry: Option<ExecutionMaintenanceRetryTicket>,
    /// Rejects replay of a previously consumed maintenance mutation receipt.
    last_execution_maintenance_capacity_epoch: Option<u64>,
}

impl ContinuousBatchRequest {
    /// Create from inference request
    pub fn new(request: InferenceRequest) -> Self {
        Self {
            inner: ScheduledRequest::new(request),
            phase: RequestPhase::Waiting,
            prefill_tokens: 0,
            decode_tokens: 0,
            slo_first_token_emitted: false,
            logical_work_frontier: LogicalWorkFrontier::default(),
            prefix_restore: PrefixRestoreState::default(),
            prefix_rendezvous: prefix_rendezvous::PrefixRendezvousRequestState::default(),
            kv_blocks: Vec::new(),
            chunked_prefill: false,
            prefill_chunk_offset: 0,
            prefill_execution_chunk_ceiling: None,
            last_iteration: 0,
            prefill_time_ms: 0,
            decode_time_ms: 0,
            capacity_deferred_until_release_epoch: 0,
            capacity_deferred_mixed_attempt_epoch: None,
            capacity_deferred_empty_retry_epoch: None,
            capacity_deferred_from_decode: false,
            waiting_admission_ticket: None,
            execution_capacity_deferral: None,
            execution_readiness_block: None,
            output_readiness: None,
            execution_maintenance_retry: None,
            last_execution_maintenance_capacity_epoch: None,
        }
    }

    /// Get total tokens processed
    pub fn total_tokens(&self) -> usize {
        self.prefill_tokens + self.decode_tokens
    }

    /// Check if request is active (prefilling or decoding)
    pub fn is_active(&self) -> bool {
        matches!(
            self.phase,
            RequestPhase::Prefilling | RequestPhase::Decoding
        )
    }

    /// Check if request is finished
    pub fn is_finished(&self) -> bool {
        matches!(
            self.phase,
            RequestPhase::Completed | RequestPhase::Cancelled | RequestPhase::AdmissionFailed
        )
    }
}

pub type ExecutorAdmissionProbeOutcome =
    AdmissionProbeOutcome<ExecutorPrefillAdmissionReceipt, AdmissionRejected, FerrumError>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecutorAdmissionQueueObservation {
    AllocatorCapacitySkippedUnchanged {
        request_id: RequestId,
        domain: AllocatorCapacityDomain,
        observed_release_epoch: u64,
        current_release_epoch: u64,
    },
    AllocatorCapacityResumed {
        request_id: RequestId,
        domain: AllocatorCapacityDomain,
        observed_release_epoch: u64,
        current_release_epoch: u64,
    },
    AllocatorCapacityWaitingForOwner {
        request_id: RequestId,
        domain: AllocatorCapacityDomain,
        progress_owner_id: RequestId,
        observed_release_epoch: u64,
        current_release_epoch: u64,
    },
    PressureHoldReleased {
        episode_id: PressureEpisodeId,
        transition_ordinal: PressureTransitionOrdinal,
        request_id: RequestId,
        progress_owner_id: RequestId,
        progress_baseline: LogicalWorkGeneration,
        progress_current: LogicalWorkGeneration,
        reason: PressureHoldReleaseReason,
        previous_wait_condition: Option<PressureWaitCondition>,
        current_wait_condition: Option<PressureWaitCondition>,
        ticket: u64,
    },
    SkippedUnchanged {
        request_id: RequestId,
        ticket: u64,
        deferral: AdmissionDeferral,
        current: AdmissionWakeEpochs,
    },
    DecodeSkippedUnchanged {
        request_id: RequestId,
        deferral: AdmissionDeferral,
        current: AdmissionWakeEpochs,
        current_wait_sources: Vec<CapacityAvailabilityEpoch>,
    },
    DecodeResumed {
        request_id: RequestId,
        deferral: AdmissionDeferral,
        current: AdmissionWakeEpochs,
        current_wait_sources: Vec<CapacityAvailabilityEpoch>,
        exact_source_changed: bool,
        policy_epoch_changed: bool,
    },
    PrefillSkippedUnchanged {
        request_id: RequestId,
        deferral: AdmissionDeferral,
        current: AdmissionWakeEpochs,
        current_wait_sources: Vec<CapacityAvailabilityEpoch>,
    },
    PrefillResumed {
        request_id: RequestId,
        deferral: AdmissionDeferral,
        current: AdmissionWakeEpochs,
        current_wait_sources: Vec<CapacityAvailabilityEpoch>,
        exact_source_changed: bool,
        policy_epoch_changed: bool,
    },
}

#[derive(Debug, Clone, Copy)]
enum ExecutionCapacityQueuePhase {
    Prefill,
    Decode,
}

type ExecutorAdmissionQueueEvent = AdmissionQueueEvent<
    ContinuousBatchRequest,
    ExecutorPrefillAdmissionReceipt,
    AdmissionRejected,
    FerrumError,
>;

/// This iteration's priority, captured before asynchronous general admission.
/// It owns no execution authority or capacity: selection still checks the live
/// queues, readiness, token budget and admission evidence.
pub struct TokenBatchSelectionIntent {
    hint: BatchHint,
    skip_initial_decode: bool,
}

enum WaitingAdmissionMode<'a> {
    Legacy,
    Prepared {
        wake: Option<AdmissionWakeSnapshot<'a>>,
        observer: &'a mut dyn FnMut(ExecutorAdmissionQueueObservation),
        initial_priority: Option<bool>,
    },
    Dynamic {
        wake: Option<AdmissionWakeSnapshot<'a>>,
        probe: &'a mut dyn FnMut(&InferenceRequest) -> ExecutorAdmissionProbeOutcome,
        observer: Option<&'a mut dyn FnMut(ExecutorAdmissionQueueObservation)>,
    },
}

impl<'a> WaitingAdmissionMode<'a> {
    fn initial_priority(&self) -> Option<bool> {
        match self {
            Self::Prepared {
                initial_priority, ..
            } => *initial_priority,
            _ => None,
        }
    }

    fn wake(&self) -> Option<AdmissionWakeSnapshot<'a>> {
        match self {
            Self::Legacy => None,
            Self::Dynamic { wake, .. } | Self::Prepared { wake, .. } => *wake,
        }
    }

    fn observe(&mut self, observation: ExecutorAdmissionQueueObservation) {
        match self {
            Self::Dynamic {
                observer: Some(observer),
                ..
            }
            | Self::Prepared { observer, .. } => observer(observation),
            _ => {}
        }
    }

    fn observes(&self) -> bool {
        matches!(
            self,
            Self::Dynamic {
                observer: Some(_),
                ..
            } | Self::Prepared { .. }
        )
    }
}

#[derive(Debug, Default)]
struct DecodeQueueState {
    requests: IndexMap<RequestId, ContinuousBatchRequest>,
    selection_cursor: Option<RequestId>,
}

impl DecodeQueueState {
    fn remove(&mut self, request_id: &RequestId) -> Option<ContinuousBatchRequest> {
        let removed_index = self.requests.get_index_of(request_id)?;
        let old_len = self.requests.len();
        let cursor_was_removed = self.selection_cursor.as_ref() == Some(request_id);
        let successor = if cursor_was_removed && old_len > 1 {
            Some(
                self.requests
                    .get_index((removed_index + 1) % old_len)
                    .expect("decode successor remains in bounds before removal")
                    .0
                    .clone(),
            )
        } else {
            None
        };

        let removed = self.requests.swap_remove(request_id);
        if self.requests.is_empty() {
            self.selection_cursor = None;
        } else if cursor_was_removed {
            self.selection_cursor = successor;
        } else if self
            .selection_cursor
            .as_ref()
            .is_some_and(|cursor_id| !self.requests.contains_key(cursor_id))
        {
            self.selection_cursor = self.requests.get_index(0).map(|(id, _)| id.clone());
        }
        removed
    }
}

/// Read-only scheduler counters for explicit engine diagnostics.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ContinuousSchedulerTraceSnapshot {
    pub current_iteration: u64,
    pub waiting_queue_len: usize,
    pub prefill_queue_len: usize,
    pub decode_queue_len: usize,
    pub decode_selection_cursor: Option<RequestId>,
    pub preempted_queue_len: usize,
    pub active_len: usize,
    pub completed_total: u64,
    pub failed_total: u64,
    pub cancelled_total: u64,
    pub preempted_total: u64,
    pub admitted_total: u64,
    pub capacity_deferred_total: u64,
    pub capacity_backpressure_admit_limit: Option<usize>,
    pub decode_capacity_backpressure_admit_limit: Option<usize>,
    pub decode_execution_pressure_enforced: bool,
    pub capacity_blocked_waiting_len: usize,
    pub execution_capacity_blocked_prefill_len: usize,
    pub execution_capacity_blocked_decode_len: usize,
    pub execution_readiness_deferred_total: u64,
    pub execution_readiness_blocked_prefill_len: usize,
    pub execution_readiness_blocked_decode_len: usize,
    pub capacity_release_epoch: u64,
    pub capacity_mixed_recompute_epoch: u64,
    pub capacity_mixed_recompute_blocked_until_epoch: u64,
    pub capacity_mixed_recompute_required_blocks_per_slot: Option<usize>,
    pub capacity_mixed_recompute_observed_free_blocks: Option<usize>,
    pub legacy_waiting_admission_ticks: u64,
    pub dynamic_admission_ticks: u64,
    pub dynamic_admission_probes: u64,
    pub dynamic_admission_skipped_unchanged: u64,
    pub dynamic_admission_deferred: u64,
    pub dynamic_backing_growth_requested: u64,
    pub dynamic_admission_failed: u64,
    pub pressure_episodes_created: u64,
    pub pressure_episodes_merged: u64,
    pub pressure_episode_bridges_deferred: u64,
    pub pressure_active_episodes: usize,
    pub pressure_pending_release_fences: usize,
    pub pressure_candidate_scans: u64,
    pub pressure_last_transition_ordinal: u64,
    pub pressure_dropped_journal_entries: u64,
}

/// Admission phases observed from one read of the scheduler request index.
///
/// Queue counters are intentionally excluded: separate queue locks cannot
/// produce a single-generation observation while requests change phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContinuousSchedulerAdmissionCounts {
    pub waiting_requests: usize,
    pub active_prefill_sequences: usize,
    pub active_decode_sequences: usize,
}

/// Continuous batching scheduler
///
/// This scheduler manages requests through their lifecycle in a continuous
/// batching system, allowing for iteration-level scheduling decisions.
pub struct ContinuousBatchScheduler {
    /// Configuration
    config: SchedulerConfig,

    /// Waiting queue (requests waiting to start)
    waiting_queue: RwLock<DynamicAdmissionQueue<ContinuousBatchRequest>>,

    /// Prefill queue (requests in prefill phase)
    prefill_queue: RwLock<VecDeque<ContinuousBatchRequest>>,

    /// Decode queue (requests in decode phase)
    decode_queue: RwLock<DecodeQueueState>,

    /// Preempted requests (can be resumed)
    preempted_requests: RwLock<HashMap<RequestId, ContinuousBatchRequest>>,

    /// Requests removed from waiting by a permanent/faulted typed admission.
    admission_failed_requests: RwLock<HashMap<RequestId, ContinuousBatchRequest>>,
    admission_failures: Mutex<VecDeque<(RequestId, FerrumError)>>,
    dynamic_admission_events: Mutex<Vec<ExecutorAdmissionQueueEvent>>,

    /// Request lookup table
    request_index: RwLock<HashMap<RequestId, RequestPhase>>,

    /// Current iteration number
    current_iteration: AtomicU64,

    /// Fill-first applies only while building the first decode cohort after
    /// the scheduler was completely idle. Once decode starts, later arrivals
    /// must share the steady-state token budget instead of pausing incumbents.
    fill_first_initial_cohort_armed: AtomicBool,

    /// Statistics
    completed_counter: AtomicU64,
    failed_counter: AtomicU64,
    cancelled_counter: AtomicU64,
    preempted_counter: AtomicU64,
    admitted_counter: AtomicU64,
    capacity_deferred_counter: AtomicU64,
    execution_readiness_deferred_counter: AtomicU64,
    next_execution_readiness_ticket: AtomicU64,
    capacity_backpressure_limit: AtomicUsize,
    decode_capacity_backpressure_limit: AtomicUsize,
    decode_execution_pressure_enforced: AtomicBool,
    decode_execution_recovery_release_epoch: AtomicU64,
    decode_capacity_feedback_lock: Mutex<()>,
    capacity_backpressure_iteration: AtomicU64,
    capacity_release_epoch: AtomicU64,
    capacity_mixed_recompute_epoch: AtomicU64,
    capacity_mixed_recompute_blocked_until_epoch: AtomicU64,
    capacity_mixed_recompute_required_blocks_per_slot: AtomicUsize,
    capacity_mixed_recompute_observed_free_blocks: AtomicUsize,
    total_wait_time_us: AtomicU64,
    legacy_waiting_admission_ticks: AtomicU64,
    dynamic_admission_ticks: AtomicU64,
    dynamic_admission_probes: AtomicU64,
    dynamic_admission_skipped_unchanged: AtomicU64,
    dynamic_admission_deferred: AtomicU64,
    dynamic_backing_growth_requested: AtomicU64,
    dynamic_admission_failed: AtomicU64,

    /// Cold-path, phase-independent execution-capacity coordinator.
    pressure_coordinator: Mutex<PressureCoordinator>,
    /// A read-only hot-path guard. False avoids taking the coordinator lock.
    pressure_active: AtomicBool,

    /// Start time
    start_time: Instant,

    /// Metrics tracker
    metrics_tracker: Arc<ContinuousBatchMetrics>,

    /// Continuous batching specific config
    cb_config: ContinuousBatchConfig,

    /// Runtime env-derived switches parsed once at scheduler construction.
    runtime_config: ContinuousBatchRuntimeConfig,

    /// Present only when the typed SLO policy is enabled.
    slo_diagnostics: Mutex<SchedulerSloSnapshot>,
}

/// Continuous batching specific configuration
#[derive(Debug, Clone)]
pub struct ContinuousBatchConfig {
    /// Maximum batch size for prefill
    pub max_prefill_batch: usize,
    /// Maximum batch size for decode
    pub max_decode_batch: usize,
    /// Enable chunked prefill
    pub enable_chunked_prefill: bool,
    /// Chunk size for chunked prefill (tokens)
    pub prefill_chunk_size: usize,
    /// Maximum KV cache blocks per request
    pub max_kv_blocks_per_request: usize,
    /// Enable request swapping (preemption)
    pub enable_swapping: bool,
    /// Swap priority threshold
    pub swap_priority_threshold: Priority,
    /// Target iteration time (ms)
    pub target_iteration_time_ms: u64,
}

impl Default for ContinuousBatchConfig {
    fn default() -> Self {
        Self {
            max_prefill_batch: 8,
            max_decode_batch: 256,
            enable_chunked_prefill: true,
            prefill_chunk_size: 512,
            max_kv_blocks_per_request: 1024,
            enable_swapping: true,
            swap_priority_threshold: Priority::Low,
            target_iteration_time_ms: 50,
        }
    }
}

/// Metrics tracker for continuous batching
struct ContinuousBatchMetrics {
    total_prefill_tokens: AtomicU64,
    total_decode_tokens: AtomicU64,
    total_prefill_time_ms: AtomicU64,
    total_decode_time_ms: AtomicU64,
    request_count: AtomicU64,
    iteration_count: AtomicU64,
}

impl ContinuousBatchMetrics {
    fn new() -> Self {
        Self {
            total_prefill_tokens: AtomicU64::new(0),
            total_decode_tokens: AtomicU64::new(0),
            total_prefill_time_ms: AtomicU64::new(0),
            total_decode_time_ms: AtomicU64::new(0),
            request_count: AtomicU64::new(0),
            iteration_count: AtomicU64::new(0),
        }
    }

    fn record_completion(&self, req: &ContinuousBatchRequest) {
        self.total_prefill_tokens.fetch_add(
            req.prefill_tokens
                .saturating_sub(req.prefix_restore.restored_tokens()) as u64,
            Ordering::Relaxed,
        );
        self.total_decode_tokens
            .fetch_add(req.decode_tokens as u64, Ordering::Relaxed);
        self.total_prefill_time_ms
            .fetch_add(req.prefill_time_ms, Ordering::Relaxed);
        self.total_decode_time_ms
            .fetch_add(req.decode_time_ms, Ordering::Relaxed);
        self.request_count.fetch_add(1, Ordering::Relaxed);
    }

    fn record_iteration(&self) {
        self.iteration_count.fetch_add(1, Ordering::Relaxed);
    }
}

impl ContinuousBatchScheduler {
    /// Publish one request synchronously under the scheduler's existing queue locks.
    pub fn submit_request(&self, mut request: InferenceRequest) -> Result<RequestId> {
        request.ensure_ingress(RequestIngressBoundary::SchedulerApi);
        self.validate_slo()?;
        let request_id = request.id.clone();
        debug!(
            "Submitting request {} to continuous batch scheduler",
            request_id
        );

        // Check queue capacity
        let waiting_count = self.waiting_count();
        if waiting_count >= self.config.max_waiting_requests {
            warn!("Queue is full, rejecting request {}", request_id);
            return Err(FerrumError::scheduler(
                "Queue is full, cannot accept more requests",
            ));
        }

        // Create continuous batch request
        let cb_request = ContinuousBatchRequest::new(request);

        // Add to waiting queue
        let mut waiting_queue = self.waiting_queue.write();
        let mut request_index = self.request_index.write();
        // Selection can now await outside this lock. Enforce the queue bound
        // here as well, so concurrent submissions cannot both consume its last slot.
        if waiting_queue.len() >= self.config.max_waiting_requests {
            return Err(FerrumError::scheduler(
                "Queue is full, cannot accept more requests",
            ));
        }
        if request_index.contains_key(&request_id) {
            return Err(FerrumError::scheduler(format!(
                "Request {request_id} is already tracked by the scheduler"
            )));
        }
        let queue_position = waiting_queue.len();

        let mut req = cb_request;
        req.inner.queue_position = Some(queue_position);

        let ticket = waiting_queue
            .enqueue(req)
            .map_err(|error| FerrumError::scheduler(error.to_string()))?;
        let queued = waiting_queue
            .request_mut(ticket)
            .expect("newly enqueued admission ticket remains present");
        queued.inner.mark_queued_at(Instant::now());
        queued.waiting_admission_ticket = Some(ticket);

        // Update the lifecycle index and arm fill-first only when this request
        // starts a new cohort after every prior request has left. Doing both
        // under the index write lock makes the idle transition exact with
        // respect to concurrent completion and submission.
        if request_index.is_empty() {
            self.fill_first_initial_cohort_armed
                .store(true, Ordering::Release);
        }
        request_index.insert(request_id.clone(), RequestPhase::Waiting);

        info!(
            "Request {} queued at position {}",
            request_id, queue_position
        );
        Ok(request_id)
    }

    /// End logical request tracking without claiming that executor capacity was released.
    pub fn complete_request(
        &self,
        request_id: RequestId,
        response: &InferenceResponse,
    ) -> Result<()> {
        debug!("Completing request {}", request_id);

        // Remove from decode queue
        let mut decode_queue = self.decode_queue.write();
        if let Some(req) = decode_queue.remove(&request_id) {
            // Record metrics
            self.metrics_tracker.record_completion(&req);

            match response.finish_reason {
                ferrum_types::FinishReason::EOS
                | ferrum_types::FinishReason::Stop
                | ferrum_types::FinishReason::Length => {
                    self.completed_counter.fetch_add(1, Ordering::Relaxed);
                    debug!("Request {} completed successfully", request_id);
                }
                _ => {
                    self.failed_counter.fetch_add(1, Ordering::Relaxed);
                    warn!(
                        "Request {} completed with error: {:?}",
                        request_id, response.finish_reason
                    );
                }
            }

            // Remove from index
            self.request_index.write().remove(&request_id);
            self.record_pressure_frontier_terminal(&request_id);

            Ok(())
        } else {
            // Try removing from prefill queue
            drop(decode_queue);
            let mut prefill_queue = self.prefill_queue.write();
            if let Some(pos) = prefill_queue
                .iter()
                .position(|r| r.inner.request.id == request_id)
            {
                prefill_queue.remove(pos);
                self.request_index.write().remove(&request_id);
                self.record_pressure_frontier_terminal(&request_id);
                match response.finish_reason {
                    ferrum_types::FinishReason::EOS
                    | ferrum_types::FinishReason::Stop
                    | ferrum_types::FinishReason::Length => {
                        self.completed_counter.fetch_add(1, Ordering::Relaxed);
                    }
                    _ => {
                        self.failed_counter.fetch_add(1, Ordering::Relaxed);
                        warn!(
                            "Request {} completed with error during prefill: {:?}",
                            request_id, response.finish_reason
                        );
                    }
                }
                return Ok(());
            }
            drop(prefill_queue);

            if response.finish_reason == ferrum_types::FinishReason::Error {
                let mut waiting = self.waiting_queue.write();
                if let Some(position) =
                    waiting.position(|request| request.inner.request.id == request_id)
                {
                    // A recompute recipient can fail while awaiting fresh
                    // admission. This is a logical error completion, not a
                    // cancellation or proof that physical resources ended.
                    waiting.remove(position);
                    self.request_index.write().remove(&request_id);
                    self.record_pressure_frontier_terminal(&request_id);
                    self.failed_counter.fetch_add(1, Ordering::Relaxed);
                    return Ok(());
                }
            }

            if self
                .admission_failed_requests
                .write()
                .remove(&request_id)
                .is_some()
            {
                self.request_index.write().remove(&request_id);
                self.failed_counter.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }

            warn!("Attempted to complete unknown request: {}", request_id);
            Err(FerrumError::scheduler(format!(
                "Request {} not found in active queues",
                request_id
            )))
        }
    }

    /// Remove a logical request synchronously; physical release is reported separately.
    pub fn cancel_request(&self, request_id: RequestId) -> Result<bool> {
        debug!("Cancelling request {}", request_id);

        // Check and remove from waiting queue
        {
            let mut waiting_queue = self.waiting_queue.write();
            let waiting_position =
                waiting_queue.position(|request| request.inner.request.id == request_id);
            if let Some(pos) = waiting_position {
                waiting_queue.remove(pos);
                self.request_index.write().remove(&request_id);
                self.record_pressure_frontier_terminal(&request_id);
                self.cancelled_counter.fetch_add(1, Ordering::Relaxed);
                info!("Request {} cancelled from waiting queue", request_id);
                return Ok(true);
            }
        }

        // Check and remove from prefill queue
        {
            let mut prefill_queue = self.prefill_queue.write();
            if let Some(pos) = prefill_queue
                .iter()
                .position(|r| r.inner.request.id == request_id)
            {
                prefill_queue.remove(pos);
                self.request_index.write().remove(&request_id);
                self.record_pressure_frontier_terminal(&request_id);
                self.cancelled_counter.fetch_add(1, Ordering::Relaxed);
                warn!("Request {} cancelled during prefill", request_id);
                return Ok(true);
            }
        }

        // Check and remove from decode queue
        {
            let mut decode_queue = self.decode_queue.write();
            if decode_queue.remove(&request_id).is_some() {
                self.request_index.write().remove(&request_id);
                self.record_pressure_frontier_terminal(&request_id);
                self.cancelled_counter.fetch_add(1, Ordering::Relaxed);
                warn!("Request {} cancelled during decode", request_id);
                return Ok(true);
            }
            drop(decode_queue);
        }

        if self
            .admission_failed_requests
            .write()
            .remove(&request_id)
            .is_some()
        {
            self.request_index.write().remove(&request_id);
            self.cancelled_counter.fetch_add(1, Ordering::Relaxed);
            return Ok(true);
        }

        warn!("Request {} not found for cancellation", request_id);
        Ok(false)
    }

    /// Create new continuous batch scheduler
    pub fn new(config: SchedulerConfig) -> Self {
        Self::with_cb_config(config, ContinuousBatchConfig::default())
    }

    /// Create with specific continuous batching configuration
    pub fn with_cb_config(config: SchedulerConfig, cb_config: ContinuousBatchConfig) -> Self {
        info!(
            "Creating continuous batch scheduler: max_prefill={}, max_decode={}",
            cb_config.max_prefill_batch, cb_config.max_decode_batch
        );
        let runtime_config = ContinuousBatchRuntimeConfig::from_scheduler_config(&config);

        Self {
            config,
            waiting_queue: RwLock::new(DynamicAdmissionQueue::new(
                DynamicAdmissionQueuePolicy::default(),
            )),
            prefill_queue: RwLock::new(VecDeque::new()),
            decode_queue: RwLock::new(DecodeQueueState::default()),
            preempted_requests: RwLock::new(HashMap::new()),
            admission_failed_requests: RwLock::new(HashMap::new()),
            admission_failures: Mutex::new(VecDeque::new()),
            dynamic_admission_events: Mutex::new(Vec::new()),
            request_index: RwLock::new(HashMap::new()),
            current_iteration: AtomicU64::new(0),
            fill_first_initial_cohort_armed: AtomicBool::new(true),
            completed_counter: AtomicU64::new(0),
            failed_counter: AtomicU64::new(0),
            cancelled_counter: AtomicU64::new(0),
            preempted_counter: AtomicU64::new(0),
            admitted_counter: AtomicU64::new(0),
            capacity_deferred_counter: AtomicU64::new(0),
            execution_readiness_deferred_counter: AtomicU64::new(0),
            next_execution_readiness_ticket: AtomicU64::new(1),
            capacity_backpressure_limit: AtomicUsize::new(NO_CAPACITY_BACKPRESSURE_LIMIT),
            decode_capacity_backpressure_limit: AtomicUsize::new(NO_CAPACITY_BACKPRESSURE_LIMIT),
            decode_execution_pressure_enforced: AtomicBool::new(false),
            decode_execution_recovery_release_epoch: AtomicU64::new(0),
            decode_capacity_feedback_lock: Mutex::new(()),
            capacity_backpressure_iteration: AtomicU64::new(u64::MAX),
            capacity_release_epoch: AtomicU64::new(0),
            capacity_mixed_recompute_epoch: AtomicU64::new(0),
            capacity_mixed_recompute_blocked_until_epoch: AtomicU64::new(0),
            capacity_mixed_recompute_required_blocks_per_slot: AtomicUsize::new(0),
            capacity_mixed_recompute_observed_free_blocks: AtomicUsize::new(usize::MAX),
            total_wait_time_us: AtomicU64::new(0),
            legacy_waiting_admission_ticks: AtomicU64::new(0),
            dynamic_admission_ticks: AtomicU64::new(0),
            dynamic_admission_probes: AtomicU64::new(0),
            dynamic_admission_skipped_unchanged: AtomicU64::new(0),
            dynamic_admission_deferred: AtomicU64::new(0),
            dynamic_backing_growth_requested: AtomicU64::new(0),
            dynamic_admission_failed: AtomicU64::new(0),
            pressure_coordinator: Mutex::new(PressureCoordinator::default()),
            pressure_active: AtomicBool::new(false),
            start_time: Instant::now(),
            metrics_tracker: Arc::new(ContinuousBatchMetrics::new()),
            cb_config,
            runtime_config,
            slo_diagnostics: Mutex::new(SchedulerSloSnapshot::default()),
        }
    }

    pub fn slo_snapshot(&self) -> Option<SchedulerSloSnapshot> {
        self.config.slo.map(|_| {
            let mut snapshot = self.slo_diagnostics.lock().clone();
            snapshot.enabled = true;
            snapshot
        })
    }

    fn validate_slo(&self) -> Result<()> {
        if let Some(targets) = self.config.slo {
            targets.validate().map_err(FerrumError::scheduler)?;
        }
        Ok(())
    }

    /// Get number of active requests (prefilling + decoding)
    pub fn active_count(&self) -> usize {
        self.prefill_queue.read().len() + self.decode_queue.read().requests.len()
    }

    /// Get number of waiting requests
    pub fn waiting_count(&self) -> usize {
        self.waiting_queue.read().len()
    }

    /// Get number of decoding requests
    pub fn decoding_count(&self) -> usize {
        self.decode_queue.read().requests.len()
    }

    /// Get number of prefilling requests
    pub fn prefilling_count(&self) -> usize {
        self.prefill_queue.read().len()
    }

    /// Read the scheduler clock without locking or materializing queue contents.
    pub fn current_iteration(&self) -> u64 {
        self.current_iteration.load(Ordering::Relaxed)
    }
}

#[async_trait]
impl Scheduler for ContinuousBatchScheduler {
    fn prepare_prefix_restore(
        &self,
        request_id: &RequestId,
        expected_offset: usize,
        prompt_tokens: usize,
    ) -> Result<Option<PreparedPrefixRestore>> {
        self.prepare_prefix_restore_inner(request_id, expected_offset, prompt_tokens)
    }

    fn commit_prefix_restored(
        &self,
        prepared: PreparedPrefixRestore,
        restored_boundary: usize,
    ) -> Result<()> {
        self.commit_prefix_restored_inner(prepared, restored_boundary)
    }

    async fn submit(&self, request: InferenceRequest) -> Result<RequestId> {
        self.submit_request(request)
    }

    async fn next_batch(&self, hint: BatchHint) -> Option<BatchPlan> {
        self.create_iteration_batch(hint)
    }

    async fn complete(&self, request_id: RequestId, response: &InferenceResponse) -> Result<()> {
        self.complete_request(request_id, response)
    }

    async fn cancel(&self, request_id: RequestId) -> Result<bool> {
        self.cancel_request(request_id)
    }

    async fn update_priority(&self, request_id: RequestId, priority: Priority) -> Result<()> {
        debug!(
            "Updating priority for request {} to {:?}",
            request_id, priority
        );

        // Update in waiting queue
        {
            let mut waiting_queue = self.waiting_queue.write();
            if let Some(req) =
                waiting_queue.find_mut(|request| request.inner.request.id == request_id)
            {
                req.inner.request.priority = priority;
                return Ok(());
            }
        }

        // Update in prefill queue
        {
            let mut prefill_queue = self.prefill_queue.write();
            if let Some(req) = prefill_queue
                .iter_mut()
                .find(|r| r.inner.request.id == request_id)
            {
                req.inner.request.priority = priority;
                return Ok(());
            }
        }

        // Update in decode queue
        {
            let mut decode_queue = self.decode_queue.write();
            if let Some(req) = decode_queue.requests.get_mut(&request_id) {
                req.inner.request.priority = priority;
                return Ok(());
            }
        }

        Ok(())
    }

    fn metrics(&self) -> SchedulerMetrics {
        let waiting_count = self.waiting_count();
        let prefill_count = self.prefilling_count();
        let decode_count = self.decoding_count();
        let running_count = prefill_count + decode_count;

        let completed_count = self.completed_counter.load(Ordering::Relaxed);
        let failed_count = self.failed_counter.load(Ordering::Relaxed);
        let cancelled_count = self.cancelled_counter.load(Ordering::Relaxed);
        let preempted_count = self.preempted_counter.load(Ordering::Relaxed);
        let admitted_count = self.admitted_counter.load(Ordering::Relaxed);
        let total_wait_time_us = self.total_wait_time_us.load(Ordering::Relaxed);

        let uptime_secs = self.start_time.elapsed().as_secs_f64();
        let throughput = if uptime_secs > 0.0 {
            completed_count as f64 / uptime_secs
        } else {
            0.0
        };

        let queue_utilization = waiting_count as f32 / self.config.max_waiting_requests as f32;
        let avg_wait_time_ms = if admitted_count > 0 {
            total_wait_time_us as f64 / admitted_count as f64 / 1000.0
        } else {
            0.0
        };

        ferrum_types::SchedulerStats {
            waiting_requests: waiting_count,
            running_requests: running_count,
            preempted_requests: preempted_count as usize,
            completed_requests: completed_count,
            failed_requests: failed_count,
            cancelled_requests: cancelled_count,
            avg_wait_time_ms,
            avg_execution_time_ms: 0.0,
            throughput_rps: throughput,
            queue_utilization,
        }
    }

    fn config(&self) -> &SchedulerConfig {
        &self.config
    }

    fn request_state(&self, request_id: &RequestId) -> Option<RequestState> {
        self.request_index
            .read()
            .get(request_id)
            .copied()
            .map(|phase| match phase {
                RequestPhase::Waiting => RequestState::Waiting,
                RequestPhase::Prefilling | RequestPhase::Decoding => RequestState::Running,
                RequestPhase::Completed => RequestState::Completed,
                RequestPhase::Preempted => RequestState::Preempted,
                RequestPhase::Cancelled => RequestState::Cancelled,
                RequestPhase::AdmissionFailed => RequestState::Failed,
            })
    }

    async fn preempt(&self, request_id: RequestId) -> Result<PreemptionResult> {
        if !self.cb_config.enable_swapping {
            return Err(FerrumError::unsupported("Swapping is not enabled"));
        }

        debug!("Preempting request {}", request_id);

        // Remove from decode queue
        let mut decode_queue = self.decode_queue.write();
        if let Some(mut req) = decode_queue.remove(&request_id) {
            req.phase = RequestPhase::Preempted;

            // Save preemption state
            let state = PreemptionState {
                kv_cache_checkpoint: Vec::new(), // TODO: implement actual checkpoint
                tokens_processed: req.total_tokens(),
                generation_state: HashMap::new(),
            };

            // Move to preempted queue
            self.preempted_requests
                .write()
                .insert(request_id.clone(), req);
            self.request_index
                .write()
                .insert(request_id, RequestPhase::Preempted);
            self.preempted_counter.fetch_add(1, Ordering::Relaxed);

            Ok(PreemptionResult {
                success: true,
                saved_state: Some(state),
                // Moving queue ownership does not release executor resources.
                // Keep allocated resources on the retained request for resume.
                freed_resources: Default::default(),
            })
        } else {
            Err(FerrumError::scheduler(format!(
                "Request {} not found in decode queue",
                request_id
            )))
        }
    }

    async fn resume(&self, request_id: RequestId) -> Result<()> {
        debug!("Resuming request {}", request_id);

        let mut preempted = self.preempted_requests.write();
        if let Some(mut req) = preempted.remove(&request_id) {
            req.phase = RequestPhase::Decoding;

            self.decode_queue
                .write()
                .requests
                .insert(request_id.clone(), req);
            self.request_index
                .write()
                .insert(request_id, RequestPhase::Decoding);

            Ok(())
        } else {
            Err(FerrumError::scheduler(format!(
                "Request {} not found in preempted queue",
                request_id
            )))
        }
    }
}

impl std::fmt::Debug for ContinuousBatchScheduler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ContinuousBatchScheduler")
            .field("waiting", &self.waiting_count())
            .field("prefilling", &self.prefilling_count())
            .field("decoding", &self.decoding_count())
            .field("iteration", &self.current_iteration.load(Ordering::Relaxed))
            .finish()
    }
}

#[cfg(test)]
mod tests;
