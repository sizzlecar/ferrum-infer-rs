//! Aggregate executor, submission and device timings and publish the metrics snapshot.

use super::*;

pub(super) const MAX_REUSABLE_EXECUTION_CATALOG_MISS_KEYS: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum VNextReusableExecutionCatalogMissReason {
    ProgramIdentityUnavailable,
    CatalogEmpty,
    ProgramAbsent,
    ProgramNonResident,
    EpochMismatch,
}

impl VNextReusableExecutionCatalogMissReason {
    const fn is_epoch_mismatch(self) -> bool {
        matches!(self, Self::EpochMismatch)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub(super) struct VNextReusableExecutionCatalogMissKey {
    pub(super) immediate_sequences: u32,
    pub(super) immediate_tokens: u64,
    pub(super) immediate_pages: u64,
    pub(super) topology_fingerprint: DeviceReusableExecutionTopologyFingerprint,
    pub(super) reason: VNextReusableExecutionCatalogMissReason,
}

impl VNextReusableExecutionCatalogMissKey {
    pub(super) fn from_program_id(
        program_id: &DeviceReusableExecutionProgramId,
        reason: VNextReusableExecutionCatalogMissReason,
    ) -> Self {
        Self {
            immediate_sequences: program_id.immediate_sequences(),
            immediate_tokens: program_id.immediate_tokens(),
            immediate_pages: program_id.immediate_pages(),
            topology_fingerprint: program_id.topology_fingerprint(),
            reason,
        }
    }

    pub(super) fn without_program_identity(
        work_shape: ferrum_runtime::TokenBatchWorkView<'_>,
        reason: VNextReusableExecutionCatalogMissReason,
    ) -> Self {
        Self {
            immediate_sequences: work_shape.immediate_sequences(),
            immediate_tokens: work_shape.immediate_tokens(),
            immediate_pages: work_shape.immediate_pages(),
            topology_fingerprint: DeviceReusableExecutionTopologyFingerprint::static_program(),
            reason,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct VNextReusableExecutionCatalogMissRow {
    key: VNextReusableExecutionCatalogMissKey,
    pub(super) count: u64,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct VNextReusableExecutionCatalogMissOverflowRow {
    pub(super) reason: VNextReusableExecutionCatalogMissReason,
    pub(super) count: u64,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct VNextReusableExecutionCatalogMissSnapshot {
    pub(super) maximum_distinct_keys: usize,
    pub(super) distinct_keys: usize,
    pub(super) rows: Vec<VNextReusableExecutionCatalogMissRow>,
    pub(super) overflow: Vec<VNextReusableExecutionCatalogMissOverflowRow>,
}

#[derive(Default)]
pub(super) struct VNextReusableExecutionCatalogMissLedger {
    counts: BTreeMap<VNextReusableExecutionCatalogMissKey, u64>,
    overflow: BTreeMap<VNextReusableExecutionCatalogMissReason, u64>,
}

impl VNextReusableExecutionCatalogMissLedger {
    pub(super) fn record(&mut self, key: VNextReusableExecutionCatalogMissKey) {
        if let Some(count) = self.counts.get_mut(&key) {
            *count = count.saturating_add(1);
        } else if self.counts.len() < MAX_REUSABLE_EXECUTION_CATALOG_MISS_KEYS {
            self.counts.insert(key, 1);
        } else {
            let count = self.overflow.entry(key.reason).or_default();
            *count = count.saturating_add(1);
        }
    }

    pub(super) fn snapshot(&self) -> VNextReusableExecutionCatalogMissSnapshot {
        VNextReusableExecutionCatalogMissSnapshot {
            maximum_distinct_keys: MAX_REUSABLE_EXECUTION_CATALOG_MISS_KEYS,
            distinct_keys: self.counts.len(),
            rows: self
                .counts
                .iter()
                .map(|(key, count)| VNextReusableExecutionCatalogMissRow {
                    key: *key,
                    count: *count,
                })
                .collect(),
            overflow: self
                .overflow
                .iter()
                .map(
                    |(reason, count)| VNextReusableExecutionCatalogMissOverflowRow {
                        reason: *reason,
                        count: *count,
                    },
                )
                .collect(),
        }
    }

    pub(super) fn reset(&mut self) {
        self.counts.clear();
        self.overflow.clear();
    }
}

#[derive(Default)]
pub(super) struct VNextExecutorMetrics {
    pub(super) prefix_cache: Arc<prefix_cache::PrefixCacheMetrics>,
    pub(super) invocation_preparation: invocation_preparation::PreparationMetrics,
    pub(super) program_binding_upload: program_binding_upload::ProgramBindingUploadMetrics,
    pub(super) prefill_operations: AtomicU64,
    pub(super) prefill_frontier_narrowings: AtomicU64,
    pub(super) decode_operations: AtomicU64,
    pub(super) prepared_wave_topology: VNextPreparedWaveTopologyMetrics,
    pub(super) submitted_waves: AtomicU64,
    pub(super) completed_waves: AtomicU64,
    failed_waves: AtomicU64,
    pub(super) direct_reusable_waves: AtomicU64,
    pub(super) direct_reusable_segments: AtomicU64,
    pub(super) direct_reusable_logical_nodes: AtomicU64,
    pub(super) direct_reusable_binding_nodes: AtomicU64,
    pub(super) direct_reusable_fallbacks: AtomicU64,
    reusable_catalog_misses: AtomicU64,
    reusable_catalog_epoch_misses: AtomicU64,
    reusable_catalog_miss_ledger: Mutex<VNextReusableExecutionCatalogMissLedger>,
    pub(super) reusable_cold_path: reusable_cold_path::Ledger,
    pub(super) identity_waves: AtomicU64,
    pub(super) identity_logical_nodes: AtomicU64,
    pub(super) identity_nodes_materialized_before_submit: AtomicU64,
    pub(super) identity_full_participant_materializations_before_submit: AtomicU64,
    pub(super) definitely_not_submitted_retries: AtomicU64,
    request_deferrals: AtomicU64,
    pub(super) sequence_deferrals: AtomicU64,
    pub(super) extension_deferrals: AtomicU64,
    pub(super) step_deferrals: AtomicU64,
    pub(super) wave_deferrals: AtomicU64,
    pub(super) backing_deferrals: AtomicU64,
    pub(super) uploaded_bytes: AtomicU64,
    pub(super) readback_bytes: AtomicU64,
    pub(super) full_logits_readback_waves: AtomicU64,
    pub(super) greedy_token_readback_waves: AtomicU64,
    pub(super) hybrid_readback_waves: AtomicU64,
    pub(super) full_logits_readback_participants: AtomicU64,
    pub(super) greedy_token_readback_participants: AtomicU64,
    pub(super) no_selectable_finite_logit_participants: AtomicU64,
    pub(super) product_readback_bytes: AtomicU64,
    pub(super) greedy_policy_fallback_waves: AtomicU64,
    pub(super) token_mask_upload_participants: AtomicU64,
    pub(super) token_mask_cache_hit_participants: AtomicU64,
    pub(super) sparse_repetition_waves: AtomicU64,
    pub(super) sparse_repetition_participants: AtomicU64,
    pub(super) sparse_repetition_token_ids_uploaded: AtomicU64,
    pub(super) total_prefill_us: AtomicU64,
    pub(super) total_decode_us: AtomicU64,
    pub(super) wave_timing: VNextWaveTimingMetrics,
    pub(super) prefill_wave_timing: VNextWaveTimingMetrics,
    pub(super) decode_wave_timing: VNextWaveTimingMetrics,
    mixed_wave_timing: VNextWaveTimingMetrics,
    pub(super) device_timing: VNextDeviceTimingMetrics,
    prefill_device_timing: VNextDeviceTimingMetrics,
    decode_device_timing: VNextDeviceTimingMetrics,
    mixed_device_timing: VNextDeviceTimingMetrics,
    last_failure: Mutex<Option<String>>,
}

#[derive(Default)]
pub(super) struct VNextStepAdmissionTimingMetrics {
    authority_and_policy_validate: AtomicDurationMetrics,
    demand_evaluate: AtomicDurationMetrics,
    backing_claim: AtomicDurationMetrics,
    logical_capacity_claim: AtomicDurationMetrics,
    transaction_validate_and_fingerprint: AtomicDurationMetrics,
    frame_capture_and_lease: AtomicDurationMetrics,
}

impl VNextStepAdmissionTimingMetrics {
    pub(super) fn record(&self, phase: StepResourceAdmissionProfilePhase, duration: Duration) {
        match phase {
            StepResourceAdmissionProfilePhase::AuthorityAndPolicyValidate => {
                &self.authority_and_policy_validate
            }
            StepResourceAdmissionProfilePhase::DemandEvaluate => &self.demand_evaluate,
            StepResourceAdmissionProfilePhase::BackingClaim => &self.backing_claim,
            StepResourceAdmissionProfilePhase::LogicalCapacityClaim => &self.logical_capacity_claim,
            StepResourceAdmissionProfilePhase::TransactionValidateAndFingerprint => {
                &self.transaction_validate_and_fingerprint
            }
            StepResourceAdmissionProfilePhase::FrameCaptureAndLease => {
                &self.frame_capture_and_lease
            }
        }
        .record(duration);
    }

    fn snapshot(&self) -> serde_json::Value {
        serde_json::json!({
            "collection": "profile_attached_only",
            "authority_and_policy_validate": self.authority_and_policy_validate.snapshot(),
            "demand_evaluate": self.demand_evaluate.snapshot(),
            "backing_claim": self.backing_claim.snapshot(),
            "logical_capacity_claim": self.logical_capacity_claim.snapshot(),
            "transaction_validate_and_fingerprint": self.transaction_validate_and_fingerprint.snapshot(),
            "frame_capture_and_lease": self.frame_capture_and_lease.snapshot(),
        })
    }

    fn reset(&self) {
        for metrics in [
            &self.authority_and_policy_validate,
            &self.demand_evaluate,
            &self.backing_claim,
            &self.logical_capacity_claim,
            &self.transaction_validate_and_fingerprint,
            &self.frame_capture_and_lease,
        ] {
            metrics.reset();
        }
    }
}

#[derive(Default)]
struct VNextEnqueueCallMetrics {
    wall: AtomicDurationMetrics,
    thread_cpu: AtomicDurationMetrics,
    thread_cpu_paired_wall: AtomicDurationMetrics,
    thread_cpu_unavailable_samples: AtomicU64,
}

impl VNextEnqueueCallMetrics {
    fn record(&self, wall: Duration, thread_cpu: Option<Duration>) {
        self.wall.record(wall);
        if let Some(cpu) = thread_cpu {
            self.thread_cpu.record(cpu);
            self.thread_cpu_paired_wall.record(wall);
        } else {
            self.thread_cpu_unavailable_samples
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    fn snapshot(&self) -> serde_json::Value {
        let thread_cpu = self.thread_cpu.snapshot();
        let has_cpu_samples = thread_cpu["samples"].as_u64().is_some_and(|n| n > 0);
        serde_json::json!({
            "wall": self.wall.snapshot(),
            "thread_cpu": has_cpu_samples.then_some(thread_cpu),
            "thread_cpu_paired_wall": has_cpu_samples.then(|| self.thread_cpu_paired_wall.snapshot()),
            "thread_cpu_unavailable_samples": self.thread_cpu_unavailable_samples.load(Ordering::Relaxed),
        })
    }

    fn reset(&self) {
        self.wall.reset();
        self.thread_cpu.reset();
        self.thread_cpu_paired_wall.reset();
        self.thread_cpu_unavailable_samples
            .store(0, Ordering::Relaxed);
    }
}

#[derive(Default)]
pub(super) struct VNextWaveTimingMetrics {
    pub(super) resource_prepare_attempt: AtomicDurationMetrics,
    pub(super) resource_step_request_prepare: AtomicDurationMetrics,
    pub(super) resource_step_admission: AtomicDurationMetrics,
    pub(super) resource_step_admission_breakdown: VNextStepAdmissionTimingMetrics,
    pub(super) resource_submission_wave_prepare: AtomicDurationMetrics,
    pub(super) host_encode_submit: AtomicDurationMetrics,
    pub(super) token_upload_prepare: AtomicDurationMetrics,
    pub(super) wave_identity_bind: AtomicDurationMetrics,
    pub(super) provider_encode_submit: AtomicDurationMetrics,
    contract_validate_reserve: AtomicDurationMetrics,
    backing_input_encode: AtomicDurationMetrics,
    pub(super) provider_node_encode: AtomicDurationMetrics,
    segment_hit_provider_node_encode: AtomicDurationMetrics,
    segment_binding_prepare_encode: AtomicDurationMetrics,
    segment_fresh_authority_windows: AtomicDurationMetrics,
    segment_backing_permit_metadata: AtomicDurationMetrics,
    segment_backing_snapshot_lookup: AtomicDurationMetrics,
    segment_backing_dedup_reserve_pool_resolution: AtomicDurationMetrics,
    segment_backing_lock_acquisition: AtomicDurationMetrics,
    segment_backing_locked_validation: AtomicDurationMetrics,
    segment_backing_window_intersections: AtomicDurationMetrics,
    segment_backing_immutable_metadata_validation: AtomicDurationMetrics,
    segment_node_dependencies_regions: AtomicDurationMetrics,
    segment_backend_encode_validate: AtomicDurationMetrics,
    node_identity_materialize: AtomicDurationMetrics,
    node_invocation_construct: AtomicDurationMetrics,
    provider_dynamic_binding_encode: AtomicDurationMetrics,
    binding_validate_coalesce: AtomicDurationMetrics,
    lane_reserve_submit_arm: AtomicDurationMetrics,
    lane_reserve: AtomicDurationMetrics,
    device_runtime_submit: AtomicDurationMetrics,
    device_submit_validate_prepare: AtomicDurationMetrics,
    device_prepare_breakdown: DevicePreparationTimingMetrics,
    device_submit_begin_timing: AtomicDurationMetrics,
    device_submit_enqueue_commands: AtomicDurationMetrics,
    device_enqueue_graph_launch: VNextEnqueueCallMetrics,
    device_enqueue_eager_command: VNextEnqueueCallMetrics,
    device_enqueue_deferred_snapshot_readback: VNextEnqueueCallMetrics,
    device_submit_record_fence_account: AtomicDurationMetrics,
    pub(super) reusable_execution: VNextReusableExecutionMetrics,
    completion_arm: AtomicDurationMetrics,
    pub(super) completion_round_trip: AtomicDurationMetrics,
    pub(super) host_postprocess: AtomicDurationMetrics,
    pub(super) submitted_wave_total: AtomicDurationMetrics,
}

#[derive(Default)]
pub(super) struct VNextPreparedWaveTopologyMetrics {
    wave_authorities: AtomicU64,
    covered_nodes: AtomicU64,
    participant_flights: AtomicU64,
    node_participant_projections: AtomicU64,
    physical_ledger_entries: AtomicU64,
}

impl VNextPreparedWaveTopologyMetrics {
    pub(super) fn record<R: DeviceRuntime>(&self, wave: &PreparedStepSubmissionWave<R>) {
        self.record_counts(
            wave.node_count(),
            wave.prepared_participant_flight_count(),
            wave.node_participant_projection_count(),
            wave.physical_invocation_ledger_entry_count(),
        );
    }

    pub(super) fn record_counts(
        &self,
        covered_nodes: usize,
        participant_flights: usize,
        node_participant_projections: usize,
        physical_ledger_entries: usize,
    ) {
        self.wave_authorities.fetch_add(1, Ordering::Relaxed);
        self.covered_nodes.fetch_add(
            u64::try_from(covered_nodes).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        self.participant_flights.fetch_add(
            u64::try_from(participant_flights).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        self.node_participant_projections.fetch_add(
            u64::try_from(node_participant_projections).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        self.physical_ledger_entries.fetch_add(
            u64::try_from(physical_ledger_entries).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
    }

    pub(super) fn snapshot(&self) -> serde_json::Value {
        serde_json::json!({
            "wave_authorities": self.wave_authorities.load(Ordering::Relaxed),
            "covered_nodes": self.covered_nodes.load(Ordering::Relaxed),
            "participant_flights": self.participant_flights.load(Ordering::Relaxed),
            "node_participant_projections": self.node_participant_projections.load(Ordering::Relaxed),
            "physical_ledger_entries": self.physical_ledger_entries.load(Ordering::Relaxed),
        })
    }

    pub(super) fn reset(&self) {
        for counter in [
            &self.wave_authorities,
            &self.covered_nodes,
            &self.participant_flights,
            &self.node_participant_projections,
            &self.physical_ledger_entries,
        ] {
            counter.store(0, Ordering::Relaxed);
        }
    }
}

impl VNextWaveTimingMetrics {
    pub(super) fn snapshot(&self) -> serde_json::Value {
        serde_json::json!({
            "clock": "host_monotonic",
            "scope": "executor_host_wall_boundaries",
            "resource_prepare_attempt": self.resource_prepare_attempt.snapshot(),
            "resource_prepare_breakdown": {
                "collection": "profile_attached_only",
                "step_request_prepare": self.resource_step_request_prepare.snapshot(),
                "step_admission": self.resource_step_admission.snapshot(),
                "step_admission_breakdown": self.resource_step_admission_breakdown.snapshot(),
                "submission_wave_prepare": self.resource_submission_wave_prepare.snapshot(),
            },
            "host_encode_submit": self.host_encode_submit.snapshot(),
            "host_encode_submit_breakdown": {
                "collection": "profile_attached_only",
                "token_upload_prepare": self.token_upload_prepare.snapshot(),
                "wave_identity_bind": self.wave_identity_bind.snapshot(),
                "provider_encode_submit": self.provider_encode_submit.snapshot(),
                "provider_encode_submit_breakdown": {
                    "contract_validate_reserve": self.contract_validate_reserve.snapshot(),
                    "backing_input_encode": self.backing_input_encode.snapshot(),
                    "provider_node_encode": self.provider_node_encode.snapshot(),
                    "segment_hit_provider_node_encode": self.segment_hit_provider_node_encode.snapshot(),
                    "provider_node_encode_breakdown": {
                        "collection": "profile_attached_only",
                        "identity_materialize": self.node_identity_materialize.snapshot(),
                        "invocation_construct": self.node_invocation_construct.snapshot(),
                        "dynamic_binding_encode": self.provider_dynamic_binding_encode.snapshot(),
                        "binding_validate_coalesce": self.binding_validate_coalesce.snapshot(),
                        "segment_binding_prepare_encode": self.segment_binding_prepare_encode.snapshot(),
                        "segment_binding_prepare_encode_breakdown": self.segment_binding_prepare_encode_breakdown(),
                    },
                    "lane_reserve_submit_arm": self.lane_reserve_submit_arm.snapshot(),
                    "lane_reserve_submit_arm_breakdown": {
                        "lane_reserve": self.lane_reserve.snapshot(),
                        "device_runtime_submit": self.device_runtime_submit.snapshot(),
                        "device_runtime_submit_breakdown": {
                            "validate_and_prepare": self.device_submit_validate_prepare.snapshot(),
                            "validate_and_prepare_breakdown": self.device_prepare_breakdown.snapshot(),
                            "begin_timing": self.device_submit_begin_timing.snapshot(),
                            "enqueue_commands": self.device_submit_enqueue_commands.snapshot(),
                            "enqueue_commands_breakdown": self.enqueue_commands_breakdown(),
                            "record_fence_and_account": self.device_submit_record_fence_account.snapshot(),
                            "reusable_execution": self.reusable_execution.snapshot(),
                        },
                        "completion_arm": self.completion_arm.snapshot(),
                    },
                },
            },
            "completion_round_trip": self.completion_round_trip.snapshot(),
            "host_postprocess": self.host_postprocess.snapshot(),
            "submitted_wave_total": self.submitted_wave_total.snapshot(),
            "limitations": [
                "resource_prepare_attempt includes capacity-deferred attempts and is outside submitted_wave_total",
                "resource_prepare breakdown is collected only while a typed profile sink is attached",
                "resource_prepare breakdown samples low-level admission attempts; retries may produce more breakdown samples than outer resource_prepare_attempt samples",
                "step_admission breakdown records completed admission phases; an error returned inside a phase remains in the outer step_admission interval",
                "resource_prepare residual includes caller-side participant construction and orchestration not attributed to the three child intervals",
                "host_encode_submit breakdown is collected only while a typed profile sink is attached",
                "provider_encode_submit breakdown covers contract validation and completion reservation, backing/input encoding, provider node encoding, and lane reserve/submit/arm",
                "provider_node_encode children sample node or patch operations, not waves; compare total_ns over parent wave samples rather than adding child averages",
                "segment_hit_provider_node_encode is the overlapping subset of fully encoded hit waves, not an additive stage; segment_binding_prepare_encode measures hot-path attempts, including unsupported or failed attempts",
                "segment_binding_prepare_encode children are mutually exclusive host intervals within that parent, not additional work; early returns record only entered stages and panic skips the active stage; compare child totals and sample counts before calculating shares",
                "segment preparation includes pool lock waits, allocations and backend host calls, not pure CPU; errors may include local cleanup in the active child; successful parent residual includes timer transitions, sink recording, final local cleanup and dispatch result map/accounting; snapshots are not atomic",
                "backing_permit_and_metadata children are nested, mutually exclusive host intervals, not additional work; only entered stages have samples and pool-stage observations are recorded after releasing pool guards, so compare counts and totals before calculating shares",
                "identity_materialize includes one bulk identity materialization on eager waves; dynamic_binding_encode covers reusable binding payloads only; eager provider compute encoding and command assembly remain in the parent residual",
                "binding_validate_coalesce includes per-node binding validation and the final exact-layout coverage and backend coalescing pass; child timers include elapsed work before an error but skip unwinding",
                "lane_reserve_submit_arm breakdown isolates lane acquisition, DeviceRuntime::submit, and successful completion arming; failed submissions do not emit completion_arm",
                "device_runtime_submit breakdown isolates backend validation/preparation, timing start, ordered command enqueue, and fence/accounting for runtimes that implement typed attribution",
                "validate_and_prepare children are per-call nested host intervals, not GPU execution or additional wave time; allocation synchronization can include prior allocation-stream work; graph recording, topology attribution, instantiation and upload are separate entered stages and may have different sample counts",
                "enqueue_commands children are nested per-call host intervals, not additional wave time; optional thread_cpu and its paired wall use only calls with valid CPU samples; unavailable includes clocks not collected; these clocks are not additive, and their difference cannot identify driver waits or GPU idle; snapshots are not atomic",
                "completion_round_trip includes async queue wait, device fence wait, and readback",
                "these host intervals are not kernel or device-busy time"
            ],
        })
    }

    pub(super) fn enqueue_commands_breakdown(&self) -> serde_json::Value {
        serde_json::json!({
            "collection": "profile_attached_only",
            "scope": "per_call_nested_in_enqueue_commands",
            "wall_clock": "host_monotonic",
            "thread_cpu_clock": "calling_thread_cpu_time_when_available",
            "graph_launch": self.device_enqueue_graph_launch.snapshot(),
            "eager_command": self.device_enqueue_eager_command.snapshot(),
            "deferred_snapshot_readback": self.device_enqueue_deferred_snapshot_readback.snapshot(),
        })
    }

    pub(super) fn segment_binding_prepare_encode_breakdown(&self) -> serde_json::Value {
        serde_json::json!({
            "collection": "profile_attached_only",
            "fresh_authority_and_windows": self.segment_fresh_authority_windows.snapshot(),
            "backing_permit_and_metadata": self.segment_backing_permit_metadata.snapshot(),
            "backing_permit_and_metadata_breakdown": self.segment_backing_permit_metadata_breakdown(),
            "node_dependencies_and_regions": self.segment_node_dependencies_regions.snapshot(),
            "backend_encode_and_validate": self.segment_backend_encode_validate.snapshot(),
        })
    }

    fn segment_backing_permit_metadata_breakdown(&self) -> serde_json::Value {
        serde_json::json!({
            "collection": "profile_attached_only",
            "snapshot_lookup": self.segment_backing_snapshot_lookup.snapshot(),
            "dedup_reserve_and_pool_resolution": self.segment_backing_dedup_reserve_pool_resolution.snapshot(),
            "lock_acquisition": self.segment_backing_lock_acquisition.snapshot(),
            "locked_validation": self.segment_backing_locked_validation.snapshot(),
            "window_intersections": self.segment_backing_window_intersections.snapshot(),
            "immutable_metadata_validation": self.segment_backing_immutable_metadata_validation.snapshot(),
        })
    }

    pub(super) fn reset(&self) {
        for metrics in [
            &self.resource_prepare_attempt,
            &self.resource_step_request_prepare,
            &self.resource_step_admission,
            &self.resource_submission_wave_prepare,
            &self.host_encode_submit,
            &self.token_upload_prepare,
            &self.wave_identity_bind,
            &self.provider_encode_submit,
            &self.contract_validate_reserve,
            &self.backing_input_encode,
            &self.provider_node_encode,
            &self.segment_hit_provider_node_encode,
            &self.segment_binding_prepare_encode,
            &self.segment_fresh_authority_windows,
            &self.segment_backing_permit_metadata,
            &self.segment_backing_snapshot_lookup,
            &self.segment_backing_dedup_reserve_pool_resolution,
            &self.segment_backing_lock_acquisition,
            &self.segment_backing_locked_validation,
            &self.segment_backing_window_intersections,
            &self.segment_backing_immutable_metadata_validation,
            &self.segment_node_dependencies_regions,
            &self.segment_backend_encode_validate,
            &self.node_identity_materialize,
            &self.node_invocation_construct,
            &self.provider_dynamic_binding_encode,
            &self.binding_validate_coalesce,
            &self.lane_reserve_submit_arm,
            &self.lane_reserve,
            &self.device_runtime_submit,
            &self.device_submit_validate_prepare,
            &self.device_submit_begin_timing,
            &self.device_submit_enqueue_commands,
            &self.device_submit_record_fence_account,
            &self.completion_arm,
            &self.completion_round_trip,
            &self.host_postprocess,
            &self.submitted_wave_total,
        ] {
            metrics.reset();
        }
        self.resource_step_admission_breakdown.reset();
        self.device_prepare_breakdown.reset();
        self.device_enqueue_graph_launch.reset();
        self.device_enqueue_eager_command.reset();
        self.device_enqueue_deferred_snapshot_readback.reset();
        self.reusable_execution.reset();
    }
}

#[derive(Default)]
pub(super) struct VNextReusableExecutionMetrics {
    candidate_segments: AtomicU64,
    captured_segments: AtomicU64,
    uploaded_segments: AtomicU64,
    cache_hit_segments: AtomicU64,
    cached_rejected_segments: AtomicU64,
    capture_rejected_segments: AtomicU64,
    quiescence_deferred_segments: AtomicU64,
    warmup_required_segments: AtomicU64,
    amortization_deferred_segments: AtomicU64,
    capacity_deferred_segments: AtomicU64,
    outside_preparation_segments: AtomicU64,
    evicted_segments: AtomicU64,
    pub(super) replayed_segments: AtomicU64,
    pub(super) replayed_commands: AtomicU64,
    eager_commands: AtomicU64,
}

impl VNextReusableExecutionMetrics {
    pub(super) fn record(&self, observation: DeviceReusableExecutionObservation) {
        self.candidate_segments
            .fetch_add(observation.candidate_segments(), Ordering::Relaxed);
        self.captured_segments
            .fetch_add(observation.captured_segments(), Ordering::Relaxed);
        self.uploaded_segments
            .fetch_add(observation.uploaded_segments(), Ordering::Relaxed);
        self.cache_hit_segments
            .fetch_add(observation.cache_hit_segments(), Ordering::Relaxed);
        self.cached_rejected_segments
            .fetch_add(observation.cached_rejected_segments(), Ordering::Relaxed);
        self.capture_rejected_segments
            .fetch_add(observation.capture_rejected_segments(), Ordering::Relaxed);
        self.quiescence_deferred_segments.fetch_add(
            observation.quiescence_deferred_segments(),
            Ordering::Relaxed,
        );
        self.warmup_required_segments
            .fetch_add(observation.warmup_required_segments(), Ordering::Relaxed);
        self.amortization_deferred_segments.fetch_add(
            observation.amortization_deferred_segments(),
            Ordering::Relaxed,
        );
        self.capacity_deferred_segments
            .fetch_add(observation.capacity_deferred_segments(), Ordering::Relaxed);
        self.outside_preparation_segments.fetch_add(
            observation.outside_preparation_segments(),
            Ordering::Relaxed,
        );
        self.evicted_segments
            .fetch_add(observation.evicted_segments(), Ordering::Relaxed);
        self.replayed_segments
            .fetch_add(observation.replayed_segments(), Ordering::Relaxed);
        self.replayed_commands
            .fetch_add(observation.replayed_commands(), Ordering::Relaxed);
        self.eager_commands
            .fetch_add(observation.eager_commands(), Ordering::Relaxed);
    }

    pub(super) fn snapshot(&self) -> serde_json::Value {
        serde_json::json!({
            "candidate_segments": self.candidate_segments.load(Ordering::Relaxed),
            "captured_segments": self.captured_segments.load(Ordering::Relaxed),
            "uploaded_segments": self.uploaded_segments.load(Ordering::Relaxed),
            "cache_hit_segments": self.cache_hit_segments.load(Ordering::Relaxed),
            "cached_rejected_segments": self.cached_rejected_segments.load(Ordering::Relaxed),
            "capture_rejected_segments": self.capture_rejected_segments.load(Ordering::Relaxed),
            "quiescence_deferred_segments": self.quiescence_deferred_segments.load(Ordering::Relaxed),
            "warmup_required_segments": self.warmup_required_segments.load(Ordering::Relaxed),
            "amortization_deferred_segments": self.amortization_deferred_segments.load(Ordering::Relaxed),
            "capacity_deferred_segments": self.capacity_deferred_segments.load(Ordering::Relaxed),
            "outside_preparation_segments": self.outside_preparation_segments.load(Ordering::Relaxed),
            "evicted_segments": self.evicted_segments.load(Ordering::Relaxed),
            "replayed_segments": self.replayed_segments.load(Ordering::Relaxed),
            "replayed_commands": self.replayed_commands.load(Ordering::Relaxed),
            "eager_commands": self.eager_commands.load(Ordering::Relaxed),
        })
    }

    pub(super) fn reset(&self) {
        for counter in [
            &self.candidate_segments,
            &self.captured_segments,
            &self.uploaded_segments,
            &self.cache_hit_segments,
            &self.cached_rejected_segments,
            &self.capture_rejected_segments,
            &self.quiescence_deferred_segments,
            &self.warmup_required_segments,
            &self.amortization_deferred_segments,
            &self.capacity_deferred_segments,
            &self.outside_preparation_segments,
            &self.evicted_segments,
            &self.replayed_segments,
            &self.replayed_commands,
            &self.eager_commands,
        ] {
            counter.store(0, Ordering::Relaxed);
        }
    }
}

impl DeviceSubmissionTimingSink for VNextWaveTimingMetrics {
    const ENABLED: bool = true;

    fn record_device_enqueue(
        &self,
        stage: DeviceEnqueueStage,
        wall: Duration,
        thread_cpu: Option<Duration>,
    ) {
        match stage {
            DeviceEnqueueStage::GraphLaunch => &self.device_enqueue_graph_launch,
            DeviceEnqueueStage::EagerCommand => &self.device_enqueue_eager_command,
            DeviceEnqueueStage::DeferredSnapshotReadback => {
                &self.device_enqueue_deferred_snapshot_readback
            }
        }
        .record(wall, thread_cpu);
    }

    fn record_device_submission(&self, stage: DeviceSubmissionStage, elapsed: Duration) {
        match stage {
            DeviceSubmissionStage::ValidateAndPrepare => {
                self.device_submit_validate_prepare.record(elapsed)
            }
            DeviceSubmissionStage::InputPacketAllocate
            | DeviceSubmissionStage::InputPacketAllocationSync
            | DeviceSubmissionStage::ReusableCaptureRecord
            | DeviceSubmissionStage::ReusableCaptureTopology
            | DeviceSubmissionStage::ReusableGraphInstantiate
            | DeviceSubmissionStage::ReusableGraphUpload => {
                self.device_prepare_breakdown.record(stage, elapsed)
            }
            DeviceSubmissionStage::BeginTiming => self.device_submit_begin_timing.record(elapsed),
            DeviceSubmissionStage::EnqueueCommands => {
                self.device_submit_enqueue_commands.record(elapsed)
            }
            DeviceSubmissionStage::RecordFenceAndAccount => {
                self.device_submit_record_fence_account.record(elapsed)
            }
        }
    }

    fn record_reusable_execution(&self, observation: DeviceReusableExecutionObservation) {
        self.reusable_execution.record(observation);
    }
}

impl SubmissionWaveDispatchTimingSink for VNextWaveTimingMetrics {
    fn record(&self, stage: SubmissionWaveDispatchStage, elapsed: Duration) {
        match stage {
            SubmissionWaveDispatchStage::ContractValidateAndReserve => {
                self.contract_validate_reserve.record(elapsed)
            }
            SubmissionWaveDispatchStage::BackingAndInputEncode => {
                self.backing_input_encode.record(elapsed)
            }
            SubmissionWaveDispatchStage::ProviderNodeEncode => {
                self.provider_node_encode.record(elapsed)
            }
            SubmissionWaveDispatchStage::SegmentHitProviderNodeEncode => {
                self.segment_hit_provider_node_encode.record(elapsed)
            }
            SubmissionWaveDispatchStage::SegmentBindingPrepareAndEncode => {
                self.segment_binding_prepare_encode.record(elapsed)
            }
            SubmissionWaveDispatchStage::SegmentFreshAuthorityAndWindows => {
                self.segment_fresh_authority_windows.record(elapsed)
            }
            SubmissionWaveDispatchStage::SegmentBackingPermitAndMetadata => {
                self.segment_backing_permit_metadata.record(elapsed)
            }
            SubmissionWaveDispatchStage::SegmentBackingSnapshotLookup => {
                self.segment_backing_snapshot_lookup.record(elapsed)
            }
            SubmissionWaveDispatchStage::SegmentBackingDedupReserveAndPoolResolution => self
                .segment_backing_dedup_reserve_pool_resolution
                .record(elapsed),
            SubmissionWaveDispatchStage::SegmentBackingLockAcquisition => {
                self.segment_backing_lock_acquisition.record(elapsed)
            }
            SubmissionWaveDispatchStage::SegmentBackingLockedValidation => {
                self.segment_backing_locked_validation.record(elapsed)
            }
            SubmissionWaveDispatchStage::SegmentBackingWindowIntersections => {
                self.segment_backing_window_intersections.record(elapsed)
            }
            SubmissionWaveDispatchStage::SegmentBackingImmutableMetadataValidation => self
                .segment_backing_immutable_metadata_validation
                .record(elapsed),
            SubmissionWaveDispatchStage::SegmentNodeDependenciesAndRegions => {
                self.segment_node_dependencies_regions.record(elapsed)
            }
            SubmissionWaveDispatchStage::SegmentBackendEncodeAndValidate => {
                self.segment_backend_encode_validate.record(elapsed)
            }
            SubmissionWaveDispatchStage::NodeIdentityMaterialize => {
                self.node_identity_materialize.record(elapsed)
            }
            SubmissionWaveDispatchStage::NodeInvocationConstruct => {
                self.node_invocation_construct.record(elapsed)
            }
            SubmissionWaveDispatchStage::ProviderDynamicBindingEncode => {
                self.provider_dynamic_binding_encode.record(elapsed)
            }
            SubmissionWaveDispatchStage::BindingValidateAndCoalesce => {
                self.binding_validate_coalesce.record(elapsed)
            }
            SubmissionWaveDispatchStage::LaneReserve => self.lane_reserve.record(elapsed),
            SubmissionWaveDispatchStage::DeviceRuntimeSubmit => {
                self.device_runtime_submit.record(elapsed)
            }
            SubmissionWaveDispatchStage::CompletionArm => self.completion_arm.record(elapsed),
            SubmissionWaveDispatchStage::LaneReserveSubmitAndArm => {
                self.lane_reserve_submit_arm.record(elapsed)
            }
        }
    }
}

pub(super) struct VNextWaveTimingSink<'metrics> {
    pub(super) aggregate: &'metrics VNextWaveTimingMetrics,
    pub(super) phase: &'metrics VNextWaveTimingMetrics,
}

impl DeviceSubmissionTimingSink for VNextWaveTimingSink<'_> {
    const ENABLED: bool = true;

    fn record_device_enqueue(
        &self,
        stage: DeviceEnqueueStage,
        wall: Duration,
        thread_cpu: Option<Duration>,
    ) {
        self.aggregate
            .record_device_enqueue(stage, wall, thread_cpu);
        self.phase.record_device_enqueue(stage, wall, thread_cpu);
    }

    fn record_device_submission(&self, stage: DeviceSubmissionStage, elapsed: Duration) {
        self.aggregate.record_device_submission(stage, elapsed);
        self.phase.record_device_submission(stage, elapsed);
    }

    fn record_reusable_execution(&self, observation: DeviceReusableExecutionObservation) {
        self.aggregate.record_reusable_execution(observation);
        self.phase.record_reusable_execution(observation);
    }
}

impl SubmissionWaveDispatchTimingSink for VNextWaveTimingSink<'_> {
    fn record(&self, stage: SubmissionWaveDispatchStage, elapsed: Duration) {
        SubmissionWaveDispatchTimingSink::record(self.aggregate, stage, elapsed);
        SubmissionWaveDispatchTimingSink::record(self.phase, stage, elapsed);
    }
}

#[derive(Default)]
struct VNextPhysicalSpanDurationSummary {
    samples: u64,
    total_ns: u64,
    max_ns: u64,
}

impl VNextPhysicalSpanDurationSummary {
    fn record(&mut self, elapsed_ns: u64) {
        self.samples = self.samples.saturating_add(1);
        self.total_ns = self.total_ns.saturating_add(elapsed_ns);
        self.max_ns = self.max_ns.max(elapsed_ns);
    }

    fn snapshot(&self) -> serde_json::Value {
        serde_json::json!({
            "samples": self.samples,
            "total_ns": self.total_ns,
            "average_us": if self.samples == 0 {
                0.0
            } else {
                self.total_ns as f64 / self.samples as f64 / 1_000.0
            },
            "max_us": self.max_ns as f64 / 1_000.0,
        })
    }
}

#[derive(Default)]
pub(super) struct VNextPhysicalSpanTimingMetrics {
    measured_submissions: AtomicU64,
    unavailable_submissions: AtomicU64,
    eager_commands: AtomicDurationMetrics,
    reusable_executables: AtomicDurationMetrics,
    unavailable_spans: AtomicU64,
    reusable_without_fingerprint: AtomicU64,
    fingerprint_capacity_exhausted: AtomicU64,
    reusable_by_fingerprint: Mutex<BTreeMap<String, VNextPhysicalSpanDurationSummary>>,
}

impl VNextPhysicalSpanTimingMetrics {
    pub(super) fn record(
        &self,
        measurement: &DeviceTimingMeasurement<DeviceSubmissionExecutionTiming>,
    ) {
        let timing = match measurement {
            DeviceTimingMeasurement::Measured(timing) => {
                self.measured_submissions.fetch_add(1, Ordering::Relaxed);
                timing
            }
            DeviceTimingMeasurement::Unavailable(_) => {
                self.unavailable_submissions.fetch_add(1, Ordering::Relaxed);
                return;
            }
            DeviceTimingMeasurement::NotRequested => return,
        };
        for span in timing.spans() {
            let Some(elapsed_ns) = span.measurement().elapsed_ns() else {
                self.unavailable_spans.fetch_add(1, Ordering::Relaxed);
                continue;
            };
            match span.kind() {
                DeviceExecutionSpanKind::EagerCommand => {
                    self.eager_commands.record(Duration::from_nanos(elapsed_ns));
                }
                DeviceExecutionSpanKind::ReusableExecutable => {
                    self.reusable_executables
                        .record(Duration::from_nanos(elapsed_ns));
                    let Some(fingerprint) = span.reusable_executable_fingerprint() else {
                        self.reusable_without_fingerprint
                            .fetch_add(1, Ordering::Relaxed);
                        continue;
                    };
                    let mut summaries = self.reusable_by_fingerprint.lock();
                    if let Some(summary) = summaries.get_mut(fingerprint) {
                        summary.record(elapsed_ns);
                    } else if summaries.len() < MAX_PROFILED_REUSABLE_EXECUTABLES {
                        let mut summary = VNextPhysicalSpanDurationSummary::default();
                        summary.record(elapsed_ns);
                        summaries.insert(fingerprint.to_owned(), summary);
                    } else {
                        self.fingerprint_capacity_exhausted
                            .fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }
    }

    pub(super) fn snapshot(&self) -> serde_json::Value {
        let reusable_by_fingerprint = self
            .reusable_by_fingerprint
            .lock()
            .iter()
            .map(|(fingerprint, summary)| {
                serde_json::json!({
                    "reusable_executable_fingerprint": fingerprint,
                    "timing": summary.snapshot(),
                })
            })
            .collect::<Vec<_>>();
        serde_json::json!({
            "scope": "physical_execution_span",
            "measured_submissions": self.measured_submissions.load(Ordering::Relaxed),
            "unavailable_submissions": self.unavailable_submissions.load(Ordering::Relaxed),
            "eager_commands": self.eager_commands.snapshot(),
            "reusable_executables": self.reusable_executables.snapshot(),
            "unavailable_spans": self.unavailable_spans.load(Ordering::Relaxed),
            "reusable_without_fingerprint": self.reusable_without_fingerprint.load(Ordering::Relaxed),
            "fingerprint_capacity": MAX_PROFILED_REUSABLE_EXECUTABLES,
            "fingerprint_capacity_exhausted": self.fingerprint_capacity_exhausted.load(Ordering::Relaxed),
            "reusable_by_fingerprint": reusable_by_fingerprint,
        })
    }

    pub(super) fn reset(&self) {
        self.measured_submissions.store(0, Ordering::Relaxed);
        self.unavailable_submissions.store(0, Ordering::Relaxed);
        self.eager_commands.reset();
        self.reusable_executables.reset();
        self.unavailable_spans.store(0, Ordering::Relaxed);
        self.reusable_without_fingerprint
            .store(0, Ordering::Relaxed);
        self.fingerprint_capacity_exhausted
            .store(0, Ordering::Relaxed);
        self.reusable_by_fingerprint.lock().clear();
    }
}

#[derive(Default)]
pub(super) struct VNextDeviceTimingMetrics {
    device_execution: AtomicDurationMetrics,
    fence_wait_host: AtomicDurationMetrics,
    readback_host: AtomicDurationMetrics,
    physical_spans: VNextPhysicalSpanTimingMetrics,
    readback_calls: AtomicU64,
    readback_bytes: AtomicU64,
    device_unavailable: AtomicU64,
    fence_wait_unavailable: AtomicU64,
    readback_unavailable: AtomicU64,
}

impl VNextDeviceTimingMetrics {
    pub(super) fn record(&self, receipt: &CompletionReadbackBatchReceipt) {
        self.record_completion(receipt.completion());
        if let Some(readbacks) = receipt.readback_timings() {
            for readback in readbacks {
                match readback {
                    DeviceTimingMeasurement::Measured(timing) => {
                        self.readback_host
                            .record(Duration::from_nanos(timing.host_elapsed_ns()));
                        self.readback_calls
                            .fetch_add(u64::from(timing.calls()), Ordering::Relaxed);
                        self.readback_bytes
                            .fetch_add(timing.bytes(), Ordering::Relaxed);
                    }
                    DeviceTimingMeasurement::Unavailable(_) => {
                        self.readback_unavailable.fetch_add(1, Ordering::Relaxed);
                    }
                    DeviceTimingMeasurement::NotRequested => {}
                }
            }
        }
    }

    pub(super) fn record_completion(&self, receipt: &OperationCompletionReceipt) {
        let fence = receipt.fence_timing();
        self.physical_spans.record(receipt.submission_timing());
        match fence.device_execution() {
            DeviceTimingMeasurement::Measured(timing) => self
                .device_execution
                .record(Duration::from_nanos(timing.elapsed_ns())),
            DeviceTimingMeasurement::Unavailable(_) => {
                self.device_unavailable.fetch_add(1, Ordering::Relaxed);
            }
            DeviceTimingMeasurement::NotRequested => {}
        }
        match fence.blocking_wait_host_ns() {
            DeviceTimingMeasurement::Measured(nanoseconds) => self
                .fence_wait_host
                .record(Duration::from_nanos(nanoseconds)),
            DeviceTimingMeasurement::Unavailable(_) => {
                self.fence_wait_unavailable.fetch_add(1, Ordering::Relaxed);
            }
            DeviceTimingMeasurement::NotRequested => {}
        }
    }

    pub(super) fn snapshot(&self) -> serde_json::Value {
        serde_json::json!({
            "scope": "exact_submission_completion",
            "device_execution": self.device_execution.snapshot(),
            "fence_wait_host": self.fence_wait_host.snapshot(),
            "readback_host": self.readback_host.snapshot(),
            "physical_submission_spans": self.physical_spans.snapshot(),
            "readback_calls": self.readback_calls.load(Ordering::Relaxed),
            "readback_bytes": self.readback_bytes.load(Ordering::Relaxed),
            "unavailable": {
                "device_execution": self.device_unavailable.load(Ordering::Relaxed),
                "fence_wait_host": self.fence_wait_unavailable.load(Ordering::Relaxed),
                "readback_host": self.readback_unavailable.load(Ordering::Relaxed),
            },
            "clocks": {
                "device_execution": "backend_device_event_elapsed",
                "fence_wait_host": "host_monotonic",
                "readback_host": "host_monotonic",
            },
            "limitations": [
                "device execution and fence host wait may overlap and must not be added",
                "readback host time includes backend synchronization, host allocation, and transfer",
                "device event elapsed has no cross-clock anchor and is diagnostic-only"
            ],
        })
    }

    pub(super) fn reset(&self) {
        self.device_execution.reset();
        self.fence_wait_host.reset();
        self.readback_host.reset();
        self.physical_spans.reset();
        for counter in [
            &self.readback_calls,
            &self.readback_bytes,
            &self.device_unavailable,
            &self.fence_wait_unavailable,
            &self.readback_unavailable,
        ] {
            counter.store(0, Ordering::Relaxed);
        }
    }
}

impl VNextExecutorMetrics {
    pub(super) fn wave_timing_for(&self, kind: VNextExecutionWaveKind) -> &VNextWaveTimingMetrics {
        match kind {
            VNextExecutionWaveKind::Prefill => &self.prefill_wave_timing,
            VNextExecutionWaveKind::Decode => &self.decode_wave_timing,
            VNextExecutionWaveKind::Mixed => &self.mixed_wave_timing,
        }
    }

    pub(super) fn device_timing_for(
        &self,
        kind: VNextExecutionWaveKind,
    ) -> &VNextDeviceTimingMetrics {
        match kind {
            VNextExecutionWaveKind::Prefill => &self.prefill_device_timing,
            VNextExecutionWaveKind::Decode => &self.decode_device_timing,
            VNextExecutionWaveKind::Mixed => &self.mixed_device_timing,
        }
    }

    pub(super) fn record_failure(&self, message: impl Into<String>) {
        self.failed_waves.fetch_add(1, Ordering::Relaxed);
        *self.last_failure.lock() = Some(message.into());
    }

    pub(super) fn record_reusable_catalog_miss(&self, key: VNextReusableExecutionCatalogMissKey) {
        if key.reason.is_epoch_mismatch() {
            self.reusable_catalog_epoch_misses
                .fetch_add(1, Ordering::Relaxed);
        } else {
            self.reusable_catalog_misses.fetch_add(1, Ordering::Relaxed);
        }
        self.reusable_catalog_miss_ledger.lock().record(key);
    }

    pub(super) fn average_ms(total_us: u64, operations: u64) -> f64 {
        if operations == 0 {
            0.0
        } else {
            total_us as f64 / operations as f64 / 1000.0
        }
    }

    pub(super) fn reset_after_startup(&self) {
        self.prefix_cache.reset();
        self.invocation_preparation.reset();
        for counter in [
            &self.prefill_operations,
            &self.prefill_frontier_narrowings,
            &self.decode_operations,
            &self.submitted_waves,
            &self.completed_waves,
            &self.failed_waves,
            &self.direct_reusable_waves,
            &self.direct_reusable_segments,
            &self.direct_reusable_logical_nodes,
            &self.direct_reusable_binding_nodes,
            &self.direct_reusable_fallbacks,
            &self.reusable_catalog_misses,
            &self.reusable_catalog_epoch_misses,
            &self.identity_waves,
            &self.identity_logical_nodes,
            &self.identity_nodes_materialized_before_submit,
            &self.identity_full_participant_materializations_before_submit,
            &self.definitely_not_submitted_retries,
            &self.request_deferrals,
            &self.sequence_deferrals,
            &self.extension_deferrals,
            &self.step_deferrals,
            &self.wave_deferrals,
            &self.backing_deferrals,
            &self.uploaded_bytes,
            &self.readback_bytes,
            &self.full_logits_readback_waves,
            &self.greedy_token_readback_waves,
            &self.hybrid_readback_waves,
            &self.full_logits_readback_participants,
            &self.greedy_token_readback_participants,
            &self.no_selectable_finite_logit_participants,
            &self.product_readback_bytes,
            &self.greedy_policy_fallback_waves,
            &self.token_mask_upload_participants,
            &self.token_mask_cache_hit_participants,
            &self.sparse_repetition_waves,
            &self.sparse_repetition_participants,
            &self.sparse_repetition_token_ids_uploaded,
            &self.total_prefill_us,
            &self.total_decode_us,
        ] {
            counter.store(0, Ordering::Relaxed);
        }
        self.wave_timing.reset();
        self.prepared_wave_topology.reset();
        self.reusable_catalog_miss_ledger.lock().reset();
        self.reusable_cold_path.reset();
        self.prefill_wave_timing.reset();
        self.decode_wave_timing.reset();
        self.mixed_wave_timing.reset();
        self.device_timing.reset();
        self.prefill_device_timing.reset();
        self.decode_device_timing.reset();
        self.mixed_device_timing.reset();
        *self.last_failure.lock() = None;
    }
}

impl<R: DeviceRuntime> ProgramExecutor<R> {
    pub(super) fn device_timing_mode(&self) -> DeviceTimingMode {
        match self.device_timing_mode.load(Ordering::Acquire) {
            value if value == DeviceTimingMode::Verification as u8 => {
                DeviceTimingMode::Verification
            }
            value if value == DeviceTimingMode::Kernel as u8 => DeviceTimingMode::Kernel,
            value if value == DeviceTimingMode::Replay as u8 => DeviceTimingMode::Replay,
            value if value == DeviceTimingMode::Completion as u8 => DeviceTimingMode::Completion,
            _ => DeviceTimingMode::Off,
        }
    }

    pub(super) fn host_dispatch_timing_enabled(&self) -> bool {
        self.device_timing_mode() != DeviceTimingMode::Off
    }

    pub(super) fn metrics_snapshot(&self) -> serde_json::Value {
        let pool_status = self
            .plan_resources
            .dynamic_pool_status()
            .ok()
            .and_then(|status| serde_json::to_value(status).ok());
        let cleanup = serde_json::to_value(self.plan_resources.deferred_cleanup_status()).ok();
        let (pending_sequences, active_sequences, pending_prefill_maintenance, executing_prefills) = {
            let sequences = self.sequences.lock();
            let mut ready = 0;
            let mut maintenance = 0;
            let mut executing = 0;
            for slot in sequences.prefills.values() {
                match &*slot.state.lock() {
                    VNextPrefillSlotState::Deferred {
                        maintenance: pending,
                        maintaining,
                    } => {
                        if pending.is_some() || *maintaining {
                            maintenance += 1;
                        }
                    }
                    VNextPrefillSlotState::Ready(_) => ready += 1,
                    VNextPrefillSlotState::Executing(_) => executing += 1,
                    VNextPrefillSlotState::Probing | VNextPrefillSlotState::Terminal => {}
                }
            }
            (ready, sequences.active.len(), maintenance, executing)
        };
        let product_readback = serde_json::json!({
            "mode": self.sampling_readback_mode,
            "full_logits_waves": self.metrics.full_logits_readback_waves.load(Ordering::Relaxed),
            "greedy_token_waves": self.metrics.greedy_token_readback_waves.load(Ordering::Relaxed),
            "hybrid_waves": self.metrics.hybrid_readback_waves.load(Ordering::Relaxed),
            "full_logits_participants": self.metrics.full_logits_readback_participants.load(Ordering::Relaxed),
            "greedy_token_participants": self.metrics.greedy_token_readback_participants.load(Ordering::Relaxed),
            "no_selectable_finite_logit_participants": self.metrics.no_selectable_finite_logit_participants.load(Ordering::Relaxed),
            "product_bytes": self.metrics.product_readback_bytes.load(Ordering::Relaxed),
            "greedy_policy_fallback_waves": self.metrics.greedy_policy_fallback_waves.load(Ordering::Relaxed),
            "token_mask_residency_eligible": self.io.token_mask_residency_eligible,
            "token_mask_upload_participants": self.metrics.token_mask_upload_participants.load(Ordering::Relaxed),
            "token_mask_cache_hit_participants": self.metrics.token_mask_cache_hit_participants.load(Ordering::Relaxed),
            "sparse_repetition_waves": self.metrics.sparse_repetition_waves.load(Ordering::Relaxed),
            "sparse_repetition_participants": self.metrics.sparse_repetition_participants.load(Ordering::Relaxed),
            "sparse_repetition_token_ids_uploaded": self.metrics.sparse_repetition_token_ids_uploaded.load(Ordering::Relaxed),
        });
        let mut snapshot = serde_json::json!({
            "schema": "ferrum.runtime-vnext.executor-trace.v1",
            "model_id": self.info.model_id.to_string(),
            "family_fingerprint": self.family_fingerprint,
            "program_fingerprint": self.program_fingerprint,
            "resolved_plan_fingerprint": self.resolved_plan.fingerprint(),
            "plan_id": self.resolved_plan.execution_plan().payload().plan_id().to_string(),
            "plan_hash": self.resolved_plan.execution_plan().plan_hash().to_string(),
            "policy_id": self.policy.policy_id(),
            "policy_fingerprint": self.policy.fingerprint_str(),
            "device_id": self.runtime.descriptor().id.to_string(),
            "runtime_fingerprint": self.runtime.descriptor().runtime_implementation_fingerprint,
            "maximum_model_tokens": self.maximum_model_tokens,
            "runtime_memory_policy": self.policy.memory(),
            "runtime_admission_policy": self.policy.admission(),
            "pending_sequences": pending_sequences,
            "active_sequences": active_sequences,
            "staged_prefill_requests": 0,
            "staged_prefill_sequences": 0,
            "pending_prefill_maintenance": pending_prefill_maintenance,
            "executing_prefills": executing_prefills,
            "static_bytes": self.static_bytes,
            "counters": {
                "prefill_operations": self.metrics.prefill_operations.load(Ordering::Relaxed),
                "prefill_frontier_narrowings": self.metrics.prefill_frontier_narrowings.load(Ordering::Relaxed),
                "decode_operations": self.metrics.decode_operations.load(Ordering::Relaxed),
                "prepared_wave_topology": self.metrics.prepared_wave_topology.snapshot(),
                "submitted_waves": self.metrics.submitted_waves.load(Ordering::Relaxed),
                "completed_waves": self.metrics.completed_waves.load(Ordering::Relaxed),
                "failed_waves": self.metrics.failed_waves.load(Ordering::Relaxed),
                "reusable_execution": {
                    "direct_waves": self.metrics.direct_reusable_waves.load(Ordering::Relaxed),
                    "catalog": self.reusable_execution_catalog_snapshot(),
                    "direct_segments": self.metrics.direct_reusable_segments.load(Ordering::Relaxed),
                    "direct_logical_nodes": self.metrics.direct_reusable_logical_nodes.load(Ordering::Relaxed),
                    "direct_binding_nodes": self.metrics.direct_reusable_binding_nodes.load(Ordering::Relaxed),
                    "direct_fallbacks": self.metrics.direct_reusable_fallbacks.load(Ordering::Relaxed),
                    "catalog_misses": self.metrics.reusable_catalog_misses.load(Ordering::Relaxed),
                    "catalog_epoch_misses": self.metrics.reusable_catalog_epoch_misses.load(Ordering::Relaxed),
                    "catalog_miss_ledger": self.metrics.reusable_catalog_miss_ledger.lock().snapshot(),
                    "cold_path": self.metrics.reusable_cold_path.snapshot(),
                },
                "identity_materialization": {
                    "waves": self.metrics.identity_waves.load(Ordering::Relaxed),
                    "logical_nodes": self.metrics.identity_logical_nodes.load(Ordering::Relaxed),
                    "nodes_materialized_before_submit": self.metrics.identity_nodes_materialized_before_submit.load(Ordering::Relaxed),
                    "full_participant_materializations_before_submit": self.metrics.identity_full_participant_materializations_before_submit.load(Ordering::Relaxed),
                },
                "definitely_not_submitted_retries": self.metrics.definitely_not_submitted_retries.load(Ordering::Relaxed),
                "request_deferrals": self.metrics.request_deferrals.load(Ordering::Relaxed),
                "sequence_deferrals": self.metrics.sequence_deferrals.load(Ordering::Relaxed),
                "extension_deferrals": self.metrics.extension_deferrals.load(Ordering::Relaxed),
                "step_deferrals": self.metrics.step_deferrals.load(Ordering::Relaxed),
                "wave_deferrals": self.metrics.wave_deferrals.load(Ordering::Relaxed),
                "backing_deferrals": self.metrics.backing_deferrals.load(Ordering::Relaxed),
                "uploaded_bytes": self.metrics.uploaded_bytes.load(Ordering::Relaxed),
                "readback_bytes": self.metrics.readback_bytes.load(Ordering::Relaxed),
                "product_readback": product_readback,
            },
            "wave_timing": self.metrics.wave_timing.snapshot(),
            "wave_timing_by_phase": {
                VNextExecutionWaveKind::Prefill.as_str(): self.metrics.prefill_wave_timing.snapshot(),
                VNextExecutionWaveKind::Decode.as_str(): self.metrics.decode_wave_timing.snapshot(),
                VNextExecutionWaveKind::Mixed.as_str(): self.metrics.mixed_wave_timing.snapshot(),
            },
            "device_timing": self.metrics.device_timing.snapshot(),
            "device_timing_by_phase": {
                VNextExecutionWaveKind::Prefill.as_str(): self.metrics.prefill_device_timing.snapshot(),
                VNextExecutionWaveKind::Decode.as_str(): self.metrics.decode_device_timing.snapshot(),
                VNextExecutionWaveKind::Mixed.as_str(): self.metrics.mixed_device_timing.snapshot(),
            },
            "completion_worker": self.completion_worker.metrics_snapshot(),
            "checkpoint_timings": self.reaper.checkpoint_timing_snapshot(),
            "dynamic_pools": pool_status,
            "deferred_cleanup": cleanup,
            "startup_preparation": serde_json::to_value(&*self.startup_preparation.lock())
                .unwrap_or_else(|error| serde_json::json!({"state": "serialization_failed", "message": error.to_string()})),
            "last_failure": self.metrics.last_failure.lock().clone(),
        });
        let fields = snapshot
            .as_object_mut()
            .expect("vNext executor snapshot is an object");
        // Cache health consumes these top-level fields. Always publish native
        // values, including disabled/zero, so text-LCP fallback cannot stand in
        // for sequence checkpoint reuse on this executor.
        fields.extend(self.prefix_cache_metrics_snapshot());
        fields.insert(
            "program_binding_upload".to_owned(),
            self.metrics
                .program_binding_upload
                .snapshot(self.runtime.program_binding_upload_snapshot()),
        );
        fields.insert(
            "invocation_preparation".to_owned(),
            self.metrics.invocation_preparation.snapshot(),
        );
        fields.insert(
            "invocation_preparation_strategy".to_owned(),
            serde_json::json!(self.invocation_preparation_strategy),
        );
        fields.insert(
            "resident_decode".to_owned(),
            serde_json::json!({
                "submitted": self.resident_metrics.submitted.load(Ordering::Relaxed),
                "bootstraps": self.resident_metrics.bootstraps.load(Ordering::Relaxed),
                "installations": self.resident_metrics.installations.load(Ordering::Relaxed),
                "unavailable": self.resident_metrics.unavailable.load(Ordering::Relaxed),
            }),
        );
        fields.insert(
            "completion_readback_policy".to_owned(),
            serde_json::json!(self.completion_readback_policy),
        );
        fields.insert(
            "sampling_readback_mode".to_owned(),
            serde_json::json!(self.sampling_readback_mode),
        );
        fields.insert(
            "attention_execution_policy".to_owned(),
            serde_json::json!(self.policy.attention_execution()),
        );
        fields.insert(
            "numerical_execution".to_owned(),
            serde_json::json!(self.resolved_plan.parts().numerical_execution),
        );
        let numerical = &self.resolved_plan.parts().numerical_execution;
        fields.insert(
            "kv_storage".to_owned(),
            serde_json::json!({
                "source": "resolved_model_plan",
                "requested": numerical.requested_kv_storage(),
                "selected": numerical.selected_kv_storage(),
                "numerical_profile": numerical.selected_profile(),
                "logical_sequence_state": self.sequence_state_memory,
                "logical_bytes_scope": "complete_model_excluding_alignment_workspace_and_checkpoint_copies",
                "resident_usage_source": "dynamic_pools",
            }),
        );
        snapshot
    }
}
