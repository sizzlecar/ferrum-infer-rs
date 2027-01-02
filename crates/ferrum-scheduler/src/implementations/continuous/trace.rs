//! Read-only snapshots of scheduler queues, pressure and admission state.

use super::*;

impl ContinuousBatchScheduler {
    /// Snapshot queue lengths and counters for explicit scheduler trace artifacts.
    pub fn trace_snapshot(&self) -> ContinuousSchedulerTraceSnapshot {
        self.trace_snapshot_with_prefill_read_observer(|| {})
    }

    pub(super) fn trace_snapshot_with_prefill_read_observer(
        &self,
        prefill_read_observer: impl FnOnce(),
    ) -> ContinuousSchedulerTraceSnapshot {
        let waiting_queue_len = self.waiting_queue.read().len();
        // Keep exactly one fair read guard per queue. Reacquiring one of these
        // locks while its first guard is alive can self-deadlock when a writer
        // queues between the two reads: parking_lot then blocks the recursive
        // read behind the writer, while the writer waits for the first guard.
        let (
            prefill_queue_len,
            execution_capacity_blocked_prefill_len,
            execution_readiness_blocked_prefill_len,
        ) = {
            let prefill_queue = self.prefill_queue.read();
            let counts = (
                prefill_queue.len(),
                prefill_queue
                    .iter()
                    .filter(|request| request.execution_capacity_deferral.is_some())
                    .count(),
                prefill_queue
                    .iter()
                    .filter(|request| request.execution_readiness_block.is_some())
                    .count(),
            );
            prefill_read_observer();
            counts
        };
        let (
            decode_queue_len,
            decode_selection_cursor,
            execution_capacity_blocked_decode_len,
            execution_readiness_blocked_decode_len,
        ) = {
            let decode_queue = self.decode_queue.read();
            (
                decode_queue.requests.len(),
                decode_queue.selection_cursor.clone(),
                decode_queue
                    .requests
                    .values()
                    .filter(|request| request.execution_capacity_deferral.is_some())
                    .count(),
                decode_queue
                    .requests
                    .values()
                    .filter(|request| request.execution_readiness_block.is_some())
                    .count(),
            )
        };
        let preempted_queue_len = self.preempted_requests.read().len();
        let pressure = self.pressure_coordinator.lock().stats();
        let (decode_capacity_backpressure_admit_limit, decode_execution_pressure_enforced) = {
            let _feedback = self.decode_capacity_feedback_lock.lock();
            (
                self.decode_capacity_backpressure_limit(),
                self.decode_execution_pressure_enforced
                    .load(Ordering::Acquire),
            )
        };

        ContinuousSchedulerTraceSnapshot {
            current_iteration: self.current_iteration.load(Ordering::Relaxed),
            waiting_queue_len,
            prefill_queue_len,
            decode_queue_len,
            decode_selection_cursor,
            preempted_queue_len,
            active_len: prefill_queue_len + decode_queue_len,
            completed_total: self.completed_counter.load(Ordering::Relaxed),
            failed_total: self.failed_counter.load(Ordering::Relaxed),
            cancelled_total: self.cancelled_counter.load(Ordering::Relaxed),
            preempted_total: self.preempted_counter.load(Ordering::Relaxed),
            admitted_total: self.admitted_counter.load(Ordering::Relaxed),
            capacity_deferred_total: self.capacity_deferred_counter.load(Ordering::Relaxed),
            capacity_backpressure_admit_limit: self.capacity_backpressure_admit_limit(),
            decode_capacity_backpressure_admit_limit,
            decode_execution_pressure_enforced,
            capacity_blocked_waiting_len: self.capacity_blocked_waiting_len(),
            execution_capacity_blocked_prefill_len,
            execution_capacity_blocked_decode_len,
            execution_readiness_deferred_total: self
                .execution_readiness_deferred_counter
                .load(Ordering::Relaxed),
            execution_readiness_blocked_prefill_len,
            execution_readiness_blocked_decode_len,
            capacity_release_epoch: self.capacity_release_epoch.load(Ordering::Relaxed),
            capacity_mixed_recompute_epoch: self
                .capacity_mixed_recompute_epoch
                .load(Ordering::Relaxed),
            capacity_mixed_recompute_blocked_until_epoch: self
                .capacity_mixed_recompute_blocked_until_epoch
                .load(Ordering::Relaxed),
            capacity_mixed_recompute_required_blocks_per_slot: match self
                .capacity_mixed_recompute_required_blocks_per_slot
                .load(Ordering::Relaxed)
            {
                0 => None,
                value => Some(value),
            },
            capacity_mixed_recompute_observed_free_blocks: match self
                .capacity_mixed_recompute_observed_free_blocks
                .load(Ordering::Relaxed)
            {
                usize::MAX => None,
                value => Some(value),
            },
            legacy_waiting_admission_ticks: self
                .legacy_waiting_admission_ticks
                .load(Ordering::Relaxed),
            dynamic_admission_ticks: self.dynamic_admission_ticks.load(Ordering::Relaxed),
            dynamic_admission_probes: self.dynamic_admission_probes.load(Ordering::Relaxed),
            dynamic_admission_skipped_unchanged: self
                .dynamic_admission_skipped_unchanged
                .load(Ordering::Relaxed),
            dynamic_admission_deferred: self.dynamic_admission_deferred.load(Ordering::Relaxed),
            dynamic_backing_growth_requested: self
                .dynamic_backing_growth_requested
                .load(Ordering::Relaxed),
            dynamic_admission_failed: self.dynamic_admission_failed.load(Ordering::Relaxed),
            pressure_episodes_created: pressure.episodes_created,
            pressure_episodes_merged: pressure.episodes_merged,
            pressure_episode_bridges_deferred: pressure.episode_bridges_deferred,
            pressure_active_episodes: pressure.active_episodes,
            pressure_pending_release_fences: pressure.pending_release_fences,
            pressure_candidate_scans: pressure.candidate_scans,
            pressure_last_transition_ordinal: pressure.last_transition_ordinal,
            pressure_dropped_journal_entries: pressure.dropped_journal_entries,
        }
    }

    /// Returns mutually exclusive admission phases from one authoritative map.
    pub fn admission_phase_counts(&self) -> ContinuousSchedulerAdmissionCounts {
        let request_index = self.request_index.read();
        let mut counts = ContinuousSchedulerAdmissionCounts {
            waiting_requests: 0,
            active_prefill_sequences: 0,
            active_decode_sequences: 0,
        };
        for phase in request_index.values() {
            match phase {
                RequestPhase::Waiting => counts.waiting_requests += 1,
                RequestPhase::Prefilling => counts.active_prefill_sequences += 1,
                RequestPhase::Decoding => counts.active_decode_sequences += 1,
                RequestPhase::Completed
                | RequestPhase::Preempted
                | RequestPhase::Cancelled
                | RequestPhase::AdmissionFailed => {}
            }
        }
        counts
    }

    /// Return the scheduler phase for trace-only plan classification.
    pub fn trace_phase(&self, request_id: &RequestId) -> Option<RequestPhase> {
        self.request_index.read().get(request_id).copied()
    }

    /// Bounded, ordinal scheduler journal used by replay and release artifacts.
    pub fn pressure_transition_journal(&self) -> Vec<PressureTransition> {
        self.pressure_coordinator.lock().journal()
    }
}
