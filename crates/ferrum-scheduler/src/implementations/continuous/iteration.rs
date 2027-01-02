//! Select prefill and decode work for one scheduler iteration.

use super::*;

impl ContinuousBatchScheduler {
    fn add_prefill_requests_to_batch(
        &self,
        iteration: u64,
        now: Instant,
        hint: &BatchHint,
        batch_requests: &mut Vec<ScheduledRequest>,
        total_tokens: &mut usize,
        scheduled_request_ids: &mut HashSet<RequestId>,
        active_decode_prefill_tokens_remaining: &mut Option<usize>,
        planning: &mut Option<&mut TimePlanningRound>,
        active_decode_prefill_chunks_remaining: &mut Option<usize>,
        capacity_deferred_mixed_recompute_slots_remaining: &mut Option<usize>,
        active_decode_prefill_chunk: Option<usize>,
        prefill_step_chunk: Option<usize>,
        waiting_admission: &mut WaitingAdmissionMode<'_>,
        _capacity_release_epoch: u64,
        capacity_mixed_recompute_epoch: u64,
    ) -> Result<()> {
        if batch_requests.len() >= hint.max_batch_size || *total_tokens >= hint.max_tokens {
            return Ok(());
        }

        let mut prefill_queue = self.prefill_queue.write();
        self.prioritize_ttft(&mut prefill_queue, now, planning.as_deref_mut());
        let mut rejected = Vec::new();
        for req in prefill_queue.iter_mut() {
            if batch_requests.len() >= hint.max_batch_size {
                break;
            }
            if scheduled_request_ids.contains(&req.inner.request.id) {
                continue;
            }
            prefix_restore::release_orphaned_capacity_hold(req);
            if req.prefix_restore.is_pending() {
                continue;
            }
            if Self::execution_readiness_is_blocked(req) {
                continue;
            }
            if Self::execution_maintenance_retry_is_blocked(req, iteration)? {
                continue;
            }
            if self.execution_capacity_is_blocked(
                req,
                waiting_admission,
                ExecutionCapacityQueuePhase::Prefill,
            )? {
                continue;
            }
            let budgeted_capacity_deferred = Self::should_budget_capacity_deferred_mixed_recompute(
                req,
                active_decode_prefill_chunk,
            );
            if budgeted_capacity_deferred
                && req.capacity_deferred_mixed_attempt_epoch == Some(capacity_mixed_recompute_epoch)
            {
                continue;
            }
            if budgeted_capacity_deferred
                && capacity_deferred_mixed_recompute_slots_remaining
                    .as_ref()
                    .copied()
                    .unwrap_or(0)
                    == 0
            {
                continue;
            }
            if active_decode_prefill_chunks_remaining
                .as_ref()
                .is_some_and(|remaining| *remaining == 0)
            {
                break;
            }

            let mut step_tokens_remaining = hint.max_tokens.saturating_sub(*total_tokens);
            if let Some(remaining) = active_decode_prefill_tokens_remaining.as_ref() {
                step_tokens_remaining = step_tokens_remaining.min(*remaining);
            }
            let mut prefill_chunk_tokens = self.prefill_budget_tokens(
                req,
                active_decode_prefill_chunk,
                prefill_step_chunk,
                step_tokens_remaining,
            );
            // Skip fully-prefilled requests that are still in the queue
            // (they'll be promoted by mark_prefill_chunk_processed on the
            // next iteration boundary).
            if prefill_chunk_tokens == 0 {
                continue;
            }
            if let Some(remaining) = active_decode_prefill_tokens_remaining.as_mut() {
                if *remaining == 0 {
                    break;
                }
            }

            if let Some(round) = planning.as_deref_mut() {
                match self.prefill_time_decision(req, prefill_chunk_tokens, round, now) {
                    TimeDecision::Allow(tokens) => prefill_chunk_tokens = tokens,
                    TimeDecision::Hold => continue,
                    TimeDecision::Reject(error) => {
                        rejected.push((req.inner.request.id.clone(), error));
                        continue;
                    }
                }
            }

            if *total_tokens + prefill_chunk_tokens <= hint.max_tokens {
                if let Some(round) = planning.as_deref_mut() {
                    round.selected_work(self.cost_work(
                        req,
                        prefill_chunk_tokens,
                        false,
                        round.prefill_shape_policy,
                    ));
                }
                let mut scheduled = req.inner.clone();
                scheduled.tokens_processed = req.prefill_chunk_offset;
                scheduled.tokens_to_process = Some(prefill_chunk_tokens);
                req.logical_work_frontier
                    .mark_scheduled(prefill_chunk_tokens);
                scheduled_request_ids.insert(scheduled.request.id.clone());
                batch_requests.push(scheduled);
                *total_tokens += prefill_chunk_tokens;
                if let Some(remaining) = active_decode_prefill_tokens_remaining.as_mut() {
                    *remaining = remaining.saturating_sub(prefill_chunk_tokens);
                }
                if let Some(remaining) = active_decode_prefill_chunks_remaining.as_mut() {
                    *remaining = remaining.saturating_sub(1);
                }
                if budgeted_capacity_deferred {
                    req.capacity_deferred_mixed_attempt_epoch =
                        Some(capacity_mixed_recompute_epoch);
                    if let Some(remaining) =
                        capacity_deferred_mixed_recompute_slots_remaining.as_mut()
                    {
                        *remaining = remaining.saturating_sub(1);
                    }
                }
            }
        }
        for (id, error) in rejected {
            if let Some(index) = prefill_queue
                .iter()
                .position(|request| request.inner.request.id == id)
            {
                let request = prefill_queue
                    .remove(index)
                    .expect("rejected original prefill is still queued");
                self.fail_typed_admission(request, error);
            }
        }
        Ok(())
    }

    /// Create batch plan for current iteration
    pub(super) fn create_iteration_batch(&self, hint: BatchHint) -> Option<BatchPlan> {
        match self.create_iteration_batch_with_admission(hint, WaitingAdmissionMode::Legacy) {
            Ok(batch) => batch,
            Err(error) => {
                warn!(
                    target: SCHEDULER_TRACE_TARGET,
                    "Legacy waiting admission failed: {}", error
                );
                None
            }
        }
    }

    fn add_decode_requests_to_batch(
        &self,
        iteration: u64,
        hint: &BatchHint,
        batch_requests: &mut Vec<ScheduledRequest>,
        total_tokens: &mut usize,
        scheduled_request_ids: &mut HashSet<RequestId>,
        waiting_admission: &mut WaitingAdmissionMode<'_>,
        planning: &mut Option<&mut TimePlanningRound>,
    ) -> Result<()> {
        let has_deferred_recompute_backlog = self.decode_capacity_deferred_backlog_len() > 0;
        let (enforce_execution_backpressure, decode_capacity_backpressure_limit) = {
            let _feedback = self.decode_capacity_feedback_lock.lock();
            (
                self.decode_execution_pressure_enforced
                    .load(Ordering::Acquire),
                self.decode_capacity_backpressure_limit(),
            )
        };
        let decode_batch_limit =
            if has_deferred_recompute_backlog && !enforce_execution_backpressure {
                hint.max_batch_size
            } else {
                decode_capacity_backpressure_limit
                    .map(|limit| hint.max_batch_size.min(limit.max(1)))
                    .unwrap_or(hint.max_batch_size)
            };
        let mut decode_queue = self.decode_queue.write();
        let decode_len = decode_queue.requests.len();
        if decode_len == 0 {
            decode_queue.selection_cursor = None;
        } else if decode_queue
            .selection_cursor
            .as_ref()
            .is_none_or(|cursor_id| !decode_queue.requests.contains_key(cursor_id))
        {
            decode_queue.selection_cursor =
                decode_queue.requests.get_index(0).map(|(id, _)| id.clone());
        }
        let start = decode_queue
            .selection_cursor
            .as_ref()
            .and_then(|cursor_id| decode_queue.requests.get_index_of(cursor_id))
            .unwrap_or(0);
        let mut next_cursor_index = start;
        let mut scheduled_count = 0usize;
        for offset in 0..decode_len {
            if batch_requests.len() >= decode_batch_limit || *total_tokens >= hint.max_tokens {
                break;
            }
            let index = (start + offset) % decode_len;
            let (_, req) = decode_queue
                .requests
                .get_index_mut(index)
                .expect("decode round-robin index remains in bounds");
            if scheduled_request_ids.contains(&req.inner.request.id) {
                continue;
            }
            if Self::execution_readiness_is_blocked(req) {
                continue;
            }
            if Self::execution_maintenance_retry_is_blocked(req, iteration)? {
                continue;
            }
            if self.execution_capacity_is_blocked(
                req,
                waiting_admission,
                ExecutionCapacityQueuePhase::Decode,
            )? {
                continue;
            }

            let mut scheduled = req.inner.clone();
            if let Some(round) = planning.as_deref_mut() {
                round.selected_work(self.cost_work(req, 1, true, round.prefill_shape_policy));
            }
            scheduled.tokens_processed = req.total_tokens();
            scheduled.tokens_to_process = Some(1);
            req.logical_work_frontier.mark_scheduled(1);
            scheduled_request_ids.insert(scheduled.request.id.clone());
            batch_requests.push(scheduled);
            *total_tokens += 1;
            scheduled_count += 1;
            next_cursor_index = (index + 1) % decode_len;
        }
        if scheduled_count > 0 {
            decode_queue.selection_cursor = decode_queue
                .requests
                .get_index(next_cursor_index)
                .map(|(id, _)| id.clone());
        }
        Ok(())
    }

    pub(super) fn create_iteration_batch_with_admission(
        &self,
        hint: BatchHint,
        waiting_admission: WaitingAdmissionMode<'_>,
    ) -> Result<Option<BatchPlan>> {
        self.create_iteration_batch_with_admission_at(hint, waiting_admission, Instant::now())
    }

    fn create_iteration_batch_with_admission_at(
        &self,
        hint: BatchHint,
        waiting_admission: WaitingAdmissionMode<'_>,
        now: Instant,
    ) -> Result<Option<BatchPlan>> {
        self.create_iteration_batch_with_time(hint, waiting_admission, now, None)
    }

    pub(super) fn skip_decode_for_prefill_first(&self, hint: &BatchHint) -> bool {
        let prefill_first_target = self
            .runtime_config
            .prefill_first_until_active
            .map(|target| {
                target
                    .min(hint.max_batch_size)
                    .min(self.cb_config.max_decode_batch)
            })
            .unwrap_or(0);
        let decoding_count = self.decoding_count();
        let active_count = self.active_count();
        let capacity_backpressure_active = self.capacity_backpressure_admit_limit().is_some();
        let fill_first_initial_cohort_armed =
            self.fill_first_initial_cohort_armed.load(Ordering::Acquire);
        fill_first_initial_cohort_armed
            && !(self.config.slo.is_some() && decoding_count > 0)
            && !(self
                .runtime_config
                .active_decode_prefill_token_budget
                .is_some()
                && decoding_count > 0)
            && (self.config.prefix_rendezvous_max_wait_ms.is_none()
                || self.prefix_held_waiting_count() == 0)
            && prefill_first_target > 0
            && decoding_count < prefill_first_target
            && active_count < prefill_first_target
            && !(capacity_backpressure_active && decoding_count > 0)
            && (self.prefilling_count() > 0 || self.waiting_count() > 0)
    }

    pub(super) fn create_iteration_batch_with_time(
        &self,
        hint: BatchHint,
        mut waiting_admission: WaitingAdmissionMode<'_>,
        now: Instant,
        mut planning: Option<&mut TimePlanningRound>,
    ) -> Result<Option<BatchPlan>> {
        self.validate_slo()?;
        if let Some(round) = planning.as_deref_mut() {
            round.reset_selection();
        }
        let iteration = self.current_iteration.fetch_add(1, Ordering::Relaxed);
        self.metrics_tracker.record_iteration();

        let mut batch_requests = Vec::new();
        let mut scheduled_request_ids = HashSet::new();
        let mut total_tokens = 0;
        let fill_first_initial_cohort_armed =
            self.fill_first_initial_cohort_armed.load(Ordering::Acquire);
        let skip_decode_for_prefill_first = waiting_admission
            .initial_priority()
            .unwrap_or_else(|| self.skip_decode_for_prefill_first(&hint));
        // First, collect decode requests (they have priority). The opt-in
        // fill-first experiment skips decodes until the active decode cohort
        // reaches the requested target, reducing early mixed prefill+decode
        // spikes in c=32 closed-loop runs.
        if !skip_decode_for_prefill_first {
            self.add_decode_requests_to_batch(
                iteration,
                &hint,
                &mut batch_requests,
                &mut total_tokens,
                &mut scheduled_request_ids,
                &mut waiting_admission,
                &mut planning,
            )?;
        }
        let mut scheduled_decode_count = batch_requests.len();
        let active_decode_prefill_chunk =
            self.active_decode_prefill_chunk_for_iteration(&hint, scheduled_decode_count);
        let prefill_step_chunk = self.runtime_config.prefill_step_chunk;
        let mut active_decode_prefill_tokens_remaining = self.active_decode_prefill_budget_tokens(
            &hint,
            scheduled_decode_count,
            active_decode_prefill_chunk,
            prefill_step_chunk,
        );
        let mut active_decode_prefill_chunks_remaining = self.active_decode_prefill_budget_chunks(
            &hint,
            scheduled_decode_count,
            active_decode_prefill_chunk,
        );
        let capacity_release_epoch = self.capacity_release_epoch.load(Ordering::Relaxed);
        let capacity_mixed_recompute_epoch =
            self.capacity_mixed_recompute_epoch.load(Ordering::Relaxed);
        let mixed_recompute_release_ready = self
            .capacity_mixed_recompute_blocked_until_epoch
            .load(Ordering::Relaxed)
            <= capacity_mixed_recompute_epoch;
        let mixed_recompute_required_blocks_per_slot = self
            .capacity_mixed_recompute_required_blocks_per_slot
            .load(Ordering::Relaxed);
        let mixed_recompute_observed_free_blocks = self
            .capacity_mixed_recompute_observed_free_blocks
            .load(Ordering::Relaxed);
        let mixed_recompute_kv_capacity_ready = mixed_recompute_required_blocks_per_slot == 0
            || Self::capacity_mixed_recompute_usable_free_blocks(
                mixed_recompute_observed_free_blocks,
                mixed_recompute_required_blocks_per_slot,
            ) >= mixed_recompute_required_blocks_per_slot;
        let allow_capacity_deferred_mixed_recompute = scheduled_decode_count > 0
            && active_decode_prefill_chunk.is_some()
            && active_decode_prefill_tokens_remaining.unwrap_or(0) > 0
            && mixed_recompute_release_ready
            && mixed_recompute_kv_capacity_ready;
        let mut capacity_deferred_mixed_recompute_slots_remaining =
            allow_capacity_deferred_mixed_recompute.then(|| {
                self.capacity_deferred_mixed_recompute_slot_budget(
                    active_decode_prefill_chunk,
                    prefill_step_chunk,
                    active_decode_prefill_tokens_remaining,
                    mixed_recompute_required_blocks_per_slot,
                    mixed_recompute_observed_free_blocks,
                )
            });

        // Then, add prefill requests up to the per-iter token budget.
        // Phase 3: `max_prefill_batch=8` no longer caps the count —
        // the only budget is `hint.max_tokens` (= EngineConfig's
        // `max_num_batched_tokens`, default 4096). Decodes contribute
        // 1 token each; prefill chunks contribute their chunk size.
        // This is what lets the Qwen3MoE `unified_forward` path
        // activate for cohort prefills (m_total must stay ≤ scratch
        // max_tokens, which is pre-allocated to the same budget).
        self.add_prefill_requests_to_batch(
            iteration,
            now,
            &hint,
            &mut batch_requests,
            &mut total_tokens,
            &mut scheduled_request_ids,
            &mut active_decode_prefill_tokens_remaining,
            &mut planning,
            &mut active_decode_prefill_chunks_remaining,
            &mut capacity_deferred_mixed_recompute_slots_remaining,
            active_decode_prefill_chunk,
            prefill_step_chunk,
            &mut waiting_admission,
            capacity_release_epoch,
            capacity_mixed_recompute_epoch,
        )?;

        // Check if we should admit new requests from waiting queue.
        let active_capacity = self
            .config
            .max_running_requests
            .saturating_sub(self.active_count());
        let decode_capacity = self
            .cb_config
            .max_decode_batch
            .saturating_sub(self.decoding_count());
        let available_slots = active_capacity.min(decode_capacity);
        let available_slots = self
            .capacity_backpressure_admit_limit()
            .map(|limit| available_slots.min(limit))
            .unwrap_or(available_slots);
        if matches!(&waiting_admission, WaitingAdmissionMode::Legacy) {
            self.legacy_waiting_admission_ticks
                .fetch_add(1, Ordering::Relaxed);
            let active_count_for_capacity_wait = self.active_count();
            let waiting_queue = self.waiting_queue.read();
            let mut requests_to_admit = Vec::new();
            let mut release_blocked_capacity_deferred_admissions = 0usize;
            for req in waiting_queue.iter() {
                if requests_to_admit.len() >= available_slots {
                    break;
                }
                if self.pressure_active.load(Ordering::Acquire)
                    && matches!(
                        self.pressure_coordinator
                            .lock()
                            .hold_status(&req.inner.request.id),
                        PressureHoldStatus::Held { .. }
                    )
                {
                    continue;
                }
                let budgeted_capacity_deferred =
                    Self::should_budget_capacity_deferred_mixed_recompute(
                        req,
                        active_decode_prefill_chunk,
                    );
                let release_ready =
                    req.capacity_deferred_until_release_epoch <= capacity_release_epoch;
                let empty_scheduler_retry = active_count_for_capacity_wait == 0
                    && !release_ready
                    && req.capacity_deferred_empty_retry_epoch != Some(capacity_release_epoch);
                if release_ready && !budgeted_capacity_deferred {
                    requests_to_admit.push((req.inner.request.id.clone(), None));
                } else if empty_scheduler_retry && !budgeted_capacity_deferred {
                    requests_to_admit
                        .push((req.inner.request.id.clone(), Some(capacity_release_epoch)));
                } else if req.capacity_deferred_mixed_attempt_epoch
                    == Some(capacity_mixed_recompute_epoch)
                {
                    continue;
                } else if allow_capacity_deferred_mixed_recompute
                    && release_blocked_capacity_deferred_admissions
                        < capacity_deferred_mixed_recompute_slots_remaining.unwrap_or(0)
                {
                    requests_to_admit.push((req.inner.request.id.clone(), None));
                    release_blocked_capacity_deferred_admissions += 1;
                }
            }
            drop(waiting_queue);
            for (req_id, empty_retry_epoch) in requests_to_admit {
                self.promote_to_prefill_with_empty_retry(&req_id, empty_retry_epoch);
            }
        } else if matches!(&waiting_admission, WaitingAdmissionMode::Dynamic { .. }) {
            self.admit_waiting_dynamically(usize::MAX, available_slots, &mut waiting_admission)?;
        }

        // vLLM's scheduler spends the remaining per-step token budget on
        // waiting requests after running requests. Mirror that behavior so
        // newly admitted prefills do not wait an extra iteration just because
        // the current batch already contains decode work.
        self.add_prefill_requests_to_batch(
            iteration,
            now,
            &hint,
            &mut batch_requests,
            &mut total_tokens,
            &mut scheduled_request_ids,
            &mut active_decode_prefill_tokens_remaining,
            &mut planning,
            &mut active_decode_prefill_chunks_remaining,
            &mut capacity_deferred_mixed_recompute_slots_remaining,
            active_decode_prefill_chunk,
            prefill_step_chunk,
            &mut waiting_admission,
            capacity_release_epoch,
            capacity_mixed_recompute_epoch,
        )?;

        // Fill-first is a throughput policy, not permission to deadlock. A
        // typed WaitForRelease request may need active decodes to retire before
        // its epoch can advance. If admission produced no runnable prefill,
        // restore decode work so the release condition can become true.
        if skip_decode_for_prefill_first && batch_requests.is_empty() {
            let batch_len_before_decode_fallback = batch_requests.len();
            self.add_decode_requests_to_batch(
                iteration,
                &hint,
                &mut batch_requests,
                &mut total_tokens,
                &mut scheduled_request_ids,
                &mut waiting_admission,
                &mut planning,
            )?;
            scheduled_decode_count += batch_requests.len() - batch_len_before_decode_fallback;
        }

        // Whichever path scheduled the first decode (the normal decode-first
        // path or the WaitForRelease deadlock fallback) ends cold-cohort
        // fill-first for this busy period.
        if fill_first_initial_cohort_armed && scheduled_decode_count > 0 {
            self.fill_first_initial_cohort_armed
                .store(false, Ordering::Release);
        }

        if batch_requests.is_empty() {
            return Ok(None);
        }

        let batch_id = BatchId::new();
        let max_seq_len = batch_requests
            .iter()
            .map(|r| r.request.sampling_params.max_tokens)
            .max()
            .unwrap_or(2048);

        debug!(
            target: SCHEDULER_TRACE_TARGET,
            "Created iteration {} batch: {} requests, {} tokens",
            iteration,
            batch_requests.len(),
            total_tokens
        );

        Ok(Some(BatchPlan {
            batch_id,
            requests: batch_requests,
            max_sequence_length: max_seq_len,
            estimated_time_ms: Some(self.cb_config.target_iteration_time_ms),
            resource_requirements: BatchResourceRequirements {
                gpu_memory: (total_tokens * 16) as u64,
                cpu_memory: (total_tokens * 4) as u64,
                kv_cache_blocks: total_tokens / 16,
                recurrent_state_bytes: 0,
                recurrent_state_slots: 0,
                compute_units: 1,
            },
            created_at: chrono::Utc::now(),
        }))
    }
}
