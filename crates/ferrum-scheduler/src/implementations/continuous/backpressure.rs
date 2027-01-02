//! Adjust admission width and requeue work for recomputation as capacity changes.

use super::*;

impl ContinuousBatchScheduler {
    pub(super) fn capacity_backpressure_admit_limit(&self) -> Option<usize> {
        Self::read_backpressure_limit(&self.capacity_backpressure_limit)
    }

    pub(super) fn decode_capacity_backpressure_limit(&self) -> Option<usize> {
        Self::read_backpressure_limit(&self.decode_capacity_backpressure_limit)
    }

    fn read_backpressure_limit(limit: &AtomicUsize) -> Option<usize> {
        let limit = limit.load(Ordering::Relaxed);
        if limit == NO_CAPACITY_BACKPRESSURE_LIMIT {
            None
        } else {
            Some(limit.max(1))
        }
    }

    pub(super) fn capacity_blocked_waiting_len(&self) -> usize {
        let has_active_requests = self.active_count() > 0;
        let release_epoch = self.capacity_release_epoch.load(Ordering::Relaxed);
        self.waiting_queue
            .read()
            .iter()
            .filter(|req| {
                req.capacity_deferred_until_release_epoch > release_epoch
                    && (has_active_requests
                        || req.capacity_deferred_empty_retry_epoch == Some(release_epoch))
            })
            .count()
    }

    pub(super) fn decode_capacity_deferred_backlog_len(&self) -> usize {
        let waiting = self
            .waiting_queue
            .read()
            .iter()
            .filter(|req| req.capacity_deferred_from_decode)
            .count();
        let prefilling = self
            .prefill_queue
            .read()
            .iter()
            .filter(|req| req.capacity_deferred_from_decode)
            .count();
        waiting + prefilling
    }

    pub(super) fn record_capacity_defer_feedback(&self, attempted_prefill_width: usize) {
        self.capacity_deferred_counter
            .fetch_add(1, Ordering::Relaxed);

        let iteration = self.current_iteration.load(Ordering::Relaxed);
        let previous_iteration = self
            .capacity_backpressure_iteration
            .swap(iteration, Ordering::Relaxed);
        if previous_iteration == iteration {
            return;
        }

        let max_running = self.config.max_running_requests.max(1);
        let proposed = attempted_prefill_width
            .max(1)
            .div_ceil(2)
            .max(1)
            .min(max_running);
        let _ = self.capacity_backpressure_limit.fetch_update(
            Ordering::Relaxed,
            Ordering::Relaxed,
            |current| {
                let current = if current == NO_CAPACITY_BACKPRESSURE_LIMIT {
                    max_running
                } else {
                    current.max(1).min(max_running)
                };
                let next = proposed.min(current).max(1);
                if next >= max_running {
                    Some(NO_CAPACITY_BACKPRESSURE_LIMIT)
                } else {
                    Some(next)
                }
            },
        );
    }

    fn decode_capacity_pressure_limit(
        attempted_decode_width: usize,
        observed_free_blocks: Option<usize>,
        max_running: usize,
    ) -> usize {
        let attempted = attempted_decode_width.max(1).min(max_running);
        let half_width = attempted.div_ceil(2).max(1);
        let near_fit_width = observed_free_blocks
            .filter(|free_blocks| *free_blocks > 0)
            .map(|free_blocks| {
                let usable_free_blocks =
                    free_blocks.saturating_sub(CAPACITY_DECODE_FREE_BLOCK_HEADROOM);
                usable_free_blocks
                    .max(1)
                    .min(attempted.saturating_sub(1).max(1))
            });
        near_fit_width
            .unwrap_or(half_width)
            .max(half_width)
            .min(max_running)
    }

    pub fn record_decode_capacity_pressure(
        &self,
        attempted_decode_width: usize,
        observed_free_blocks: Option<usize>,
    ) {
        let _feedback = self.decode_capacity_feedback_lock.lock();
        self.record_decode_capacity_pressure_inner(attempted_decode_width, observed_free_blocks);
    }

    fn record_decode_capacity_pressure_inner(
        &self,
        attempted_decode_width: usize,
        observed_free_blocks: Option<usize>,
    ) {
        let max_running = self.config.max_running_requests.max(1);
        let proposed = Self::decode_capacity_pressure_limit(
            attempted_decode_width,
            observed_free_blocks,
            max_running,
        );
        let _ = self.decode_capacity_backpressure_limit.fetch_update(
            Ordering::Relaxed,
            Ordering::Relaxed,
            |current| {
                let current = if current == NO_CAPACITY_BACKPRESSURE_LIMIT {
                    max_running
                } else {
                    current.max(1).min(max_running)
                };
                let next = proposed.min(current).max(1);
                if next >= max_running {
                    Some(NO_CAPACITY_BACKPRESSURE_LIMIT)
                } else {
                    Some(next)
                }
            },
        );
    }

    pub fn record_decode_execution_capacity_pressure(&self, attempted_decode_width: usize) {
        let _feedback = self.decode_capacity_feedback_lock.lock();
        self.record_decode_capacity_pressure_inner(attempted_decode_width, None);
        self.decode_execution_recovery_release_epoch.store(
            self.capacity_release_epoch.load(Ordering::Relaxed),
            Ordering::Relaxed,
        );
        self.decode_execution_pressure_enforced
            .store(true, Ordering::Release);
    }

    /// Recover an execution-scoped decode limit only from an authoritative
    /// root-cohort success. Capacity failures use multiplicative decrease;
    /// successful saturated cohorts recover additively after physical capacity
    /// has been released. Token progress alone cannot recreate the oversized
    /// submission wave that just failed.
    pub fn record_decode_execution_capacity_success(&self, successful_decode_width: usize) -> bool {
        if successful_decode_width == 0 {
            return false;
        }
        let _feedback = self.decode_capacity_feedback_lock.lock();
        if !self
            .decode_execution_pressure_enforced
            .load(Ordering::Acquire)
        {
            return false;
        }

        let max_running = self.config.max_running_requests.max(1);
        let successful_decode_width = successful_decode_width.max(1).min(max_running);
        let release_epoch = self.capacity_release_epoch.load(Ordering::Relaxed);
        if release_epoch
            <= self
                .decode_execution_recovery_release_epoch
                .load(Ordering::Relaxed)
        {
            return false;
        }
        let relaxed = self
            .decode_capacity_backpressure_limit
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |current| {
                if current == NO_CAPACITY_BACKPRESSURE_LIMIT {
                    return Some(NO_CAPACITY_BACKPRESSURE_LIMIT);
                }
                let current = current.max(1).min(max_running);
                if successful_decode_width < current {
                    return None;
                }
                let next = current.saturating_add(1).min(max_running);
                Some(if next >= max_running {
                    NO_CAPACITY_BACKPRESSURE_LIMIT
                } else {
                    next
                })
            })
            .is_ok();

        if relaxed {
            self.decode_execution_recovery_release_epoch
                .store(release_epoch, Ordering::Relaxed);
        }
        if relaxed && self.decode_capacity_backpressure_limit().is_none() {
            self.decode_execution_pressure_enforced
                .store(false, Ordering::Release);
        }
        relaxed
    }

    fn relax_backpressure_limit(limit: &AtomicUsize, max_running: usize) {
        let current = limit.load(Ordering::Relaxed);
        if current == NO_CAPACITY_BACKPRESSURE_LIMIT {
            return;
        }

        let current = current.max(1).min(max_running);
        let grown = current.saturating_mul(2).min(max_running);
        let next = if grown >= max_running {
            NO_CAPACITY_BACKPRESSURE_LIMIT
        } else {
            grown.max(1)
        };
        limit.store(next, Ordering::Relaxed);
    }

    pub(super) fn record_resource_progress(&self) {
        let max_running = self.config.max_running_requests.max(1);
        Self::relax_backpressure_limit(&self.capacity_backpressure_limit, max_running);
        let _feedback = self.decode_capacity_feedback_lock.lock();
        if !self
            .decode_execution_pressure_enforced
            .load(Ordering::Acquire)
        {
            Self::relax_backpressure_limit(&self.decode_capacity_backpressure_limit, max_running);
        }
    }

    fn record_capacity_release_progress(&self) {
        self.advance_capacity_release_epoch();
        self.record_resource_progress();
    }

    fn advance_capacity_release_epoch(&self) {
        self.capacity_release_epoch.fetch_add(1, Ordering::Relaxed);
        self.capacity_mixed_recompute_epoch
            .fetch_add(1, Ordering::Relaxed);
        self.capacity_mixed_recompute_required_blocks_per_slot
            .store(0, Ordering::Relaxed);
        self.capacity_mixed_recompute_observed_free_blocks
            .store(usize::MAX, Ordering::Relaxed);
    }

    /// Record a physical release confirmed by the execution owner.
    ///
    /// Logical completion, cancellation, preemption, and a pending release do
    /// not establish this fact. The engine calls this once after an `Ended`
    /// outcome, including when a previously held release reaches that outcome.
    /// For recompute, requeue the released request before this notification so
    /// its release-epoch predicate observes the same release. Actual dynamic
    /// admission still requires the execution owner's capacity snapshot.
    pub fn record_external_capacity_release(&self) {
        self.record_capacity_release_progress();
    }

    /// Record an actual release after its capacity victim was requeued.
    /// The requeue has just installed pressure from the failed root cohort;
    /// the same release must wake its epoch predicate without relaxing that
    /// fresh admission feedback. An unrelated later release still recovers
    /// ordinary pressure through `record_external_capacity_release`.
    pub fn record_external_capacity_release_after_recompute(&self) {
        self.advance_capacity_release_epoch();
    }

    fn record_capacity_recompute_progress(&self) {
        self.capacity_mixed_recompute_epoch
            .fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn capacity_mixed_recompute_usable_free_blocks(
        observed_free_blocks: usize,
        required_blocks_per_slot: usize,
    ) -> usize {
        if required_blocks_per_slot == 0 || observed_free_blocks == usize::MAX {
            return observed_free_blocks;
        }
        observed_free_blocks.saturating_sub(CAPACITY_MIXED_RECOMPUTE_FREE_BLOCK_HEADROOM)
    }

    pub fn record_capacity_deferred_mixed_recompute_release_evidence(&self) {
        self.capacity_mixed_recompute_required_blocks_per_slot
            .store(0, Ordering::Relaxed);
        self.capacity_mixed_recompute_observed_free_blocks
            .store(usize::MAX, Ordering::Relaxed);
        self.record_capacity_recompute_progress();
    }

    pub fn record_capacity_deferred_mixed_recompute_kv_capacity_snapshot(
        &self,
        free_blocks: usize,
    ) {
        self.capacity_mixed_recompute_observed_free_blocks
            .store(free_blocks, Ordering::Relaxed);
        let required_blocks_per_slot = self
            .capacity_mixed_recompute_required_blocks_per_slot
            .load(Ordering::Relaxed);
        let usable_free_blocks = Self::capacity_mixed_recompute_usable_free_blocks(
            free_blocks,
            required_blocks_per_slot,
        );
        if required_blocks_per_slot > 0 && usable_free_blocks >= required_blocks_per_slot {
            self.record_capacity_recompute_progress();
        }
    }

    /// Suppress release-blocked mixed recompute until fresh capacity evidence.
    ///
    /// The engine calls this after a mixed decode+recompute KV admission
    /// failure. Trying a different blocked recompute candidate in the same
    /// capacity evidence epoch cannot create free KV blocks; it only repeats
    /// the failed unified admission overhead.
    pub fn defer_capacity_deferred_mixed_recompute_until_release(&self) {
        self.capacity_mixed_recompute_required_blocks_per_slot
            .store(0, Ordering::Relaxed);
        self.capacity_mixed_recompute_observed_free_blocks
            .store(usize::MAX, Ordering::Relaxed);
        self.defer_capacity_deferred_mixed_recompute_until_kv_capacity(None, None, None);
    }

    /// Suppress release-blocked mixed recompute until enough KV capacity exists.
    ///
    /// When paged-KV admission returns structured pressure, the engine passes
    /// the failed batch's admission blocks, attempted prefill width, and
    /// observed free-block count here. Decode recompute reopens once a later
    /// capacity snapshot can fit at least one bounded recompute, and its
    /// per-iteration width is paced by the same per-slot estimate. This avoids
    /// both blind same-pressure retries and waiting for enough free blocks to
    /// replay the entire failed mixed batch at once.
    pub fn defer_capacity_deferred_mixed_recompute_until_kv_capacity(
        &self,
        required_admission_blocks: Option<usize>,
        observed_free_blocks: Option<usize>,
        attempted_prefill_width: Option<usize>,
    ) {
        let mixed_epoch = self.capacity_mixed_recompute_epoch.load(Ordering::Relaxed);
        let blocked_until = mixed_epoch.saturating_add(1);
        let mut required_blocks_per_slot_for_feedback = None;
        if let Some(required) = required_admission_blocks.filter(|required| *required > 0) {
            let width = attempted_prefill_width.unwrap_or(1).max(1);
            let required_blocks_per_slot = required.div_ceil(width).max(1);
            required_blocks_per_slot_for_feedback = Some(required_blocks_per_slot);
            self.capacity_mixed_recompute_required_blocks_per_slot
                .store(required_blocks_per_slot, Ordering::Relaxed);
        }
        if let Some(observed) = observed_free_blocks {
            self.capacity_mixed_recompute_observed_free_blocks
                .store(observed, Ordering::Relaxed);
            if let Some(required_blocks_per_slot) = required_blocks_per_slot_for_feedback {
                let usable_free_blocks = Self::capacity_mixed_recompute_usable_free_blocks(
                    observed,
                    required_blocks_per_slot,
                );
                if usable_free_blocks >= required_blocks_per_slot {
                    self.record_capacity_recompute_progress();
                }
            }
        }
        let _ = self
            .capacity_mixed_recompute_blocked_until_epoch
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
                Some(current.max(blocked_until))
            });
    }

    /// Move a capacity-deferred prefill back to the waiting queue.
    ///
    /// The engine uses this when it could not allocate physical KV or
    /// recurrent state for a prefill. Leaving the request in `prefill_queue`
    /// would make `next_batch` schedule the same un-runnable work every
    /// iteration, which can starve decode and spin the scheduler.
    pub fn defer_prefill_to_waiting(&self, request_id: &RequestId) -> bool {
        let mut waiting_queue = self.waiting_queue.write();
        let mut prefill_queue = self.prefill_queue.write();
        let has_decode = !self.decode_queue.read().requests.is_empty();
        let mut request_index = self.request_index.write();
        let attempted_prefill_width = prefill_queue.len();

        if let Some(pos) = prefill_queue
            .iter()
            .position(|r| r.inner.request.id == *request_id)
        {
            let mut req = prefill_queue.remove(pos).unwrap();
            req.phase = RequestPhase::Waiting;
            req.inner.state = RequestState::Waiting;
            req.prefill_tokens = 0;
            req.kv_blocks.clear();
            req.chunked_prefill = false;
            req.prefill_chunk_offset = 0;
            req.prefill_execution_chunk_ceiling = None;
            req.logical_work_frontier.yield_for_recompute();
            req.capacity_deferred_until_release_epoch = self
                .capacity_release_epoch
                .load(Ordering::Relaxed)
                .saturating_add(1);
            if has_decode {
                req.capacity_deferred_mixed_attempt_epoch =
                    Some(self.capacity_mixed_recompute_epoch.load(Ordering::Relaxed));
            }
            req.last_iteration = self.current_iteration.load(Ordering::Relaxed);
            if !self.requeue_waiting_request(&mut waiting_queue, &mut request_index, req) {
                return false;
            }
            self.record_capacity_defer_feedback(attempted_prefill_width);
            debug!(
                target: SCHEDULER_TRACE_TARGET,
                "Deferred prefill request {} back to waiting", request_id
            );
            true
        } else {
            false
        }
    }

    /// Move a capacity-deferred decode request back to waiting for KV recompute.
    ///
    /// The engine calls this after releasing the request's physical KV/cache
    /// state. Logical output lives in the engine sequence state; scheduler
    /// token counters are reset so the next prefill rebuilds from that logical
    /// context instead of resuming the stale physical decode phase.
    /// If requeued, notify `record_external_capacity_release_after_recompute`
    /// after this attempt; otherwise use `record_external_capacity_release`.
    /// This method itself does not publish physical release progress.
    pub fn defer_decode_to_waiting_for_capacity(
        &self,
        request_id: &RequestId,
        attempted_decode_width: usize,
    ) -> bool {
        self.defer_decode_to_waiting_for_capacity_with_pressure(
            request_id,
            attempted_decode_width,
            None,
        )
    }

    pub fn defer_decode_to_waiting_for_capacity_with_pressure(
        &self,
        request_id: &RequestId,
        attempted_decode_width: usize,
        observed_free_blocks: Option<usize>,
    ) -> bool {
        self.defer_decode_to_waiting_for_capacity_inner(
            request_id,
            attempted_decode_width,
            observed_free_blocks,
        )
    }

    fn defer_decode_to_waiting_for_capacity_inner(
        &self,
        request_id: &RequestId,
        attempted_decode_width: usize,
        observed_free_blocks: Option<usize>,
    ) -> bool {
        let mut waiting_queue = self.waiting_queue.write();
        let mut decode_queue = self.decode_queue.write();
        let mut request_index = self.request_index.write();

        if let Some(mut req) = decode_queue.remove(request_id) {
            req.phase = RequestPhase::Waiting;
            req.inner.state = RequestState::Waiting;
            req.prefill_tokens = 0;
            req.decode_tokens = 0;
            req.kv_blocks.clear();
            req.chunked_prefill = false;
            req.prefill_chunk_offset = 0;
            req.prefill_execution_chunk_ceiling = None;
            req.capacity_deferred_until_release_epoch = self
                .capacity_release_epoch
                .load(Ordering::Relaxed)
                .saturating_add(1);
            req.capacity_deferred_mixed_attempt_epoch = None;
            req.capacity_deferred_empty_retry_epoch = None;
            req.capacity_deferred_from_decode = true;
            req.execution_capacity_deferral = None;
            req.logical_work_frontier.yield_for_recompute();
            req.last_iteration = self.current_iteration.load(Ordering::Relaxed);
            if !self.requeue_waiting_request(&mut waiting_queue, &mut request_index, req) {
                return false;
            }
            self.record_capacity_defer_feedback(attempted_decode_width.max(1));
            self.record_decode_capacity_pressure(
                attempted_decode_width.max(1),
                observed_free_blocks,
            );
            debug!(
                target: SCHEDULER_TRACE_TARGET,
                "Deferred decode request {} back to waiting", request_id
            );
            true
        } else {
            false
        }
    }
}
