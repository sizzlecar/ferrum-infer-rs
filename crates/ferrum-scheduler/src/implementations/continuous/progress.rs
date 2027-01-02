//! Advance the logical token frontier and promote finished prefills to decode.

use super::*;

impl ContinuousBatchScheduler {
    /// Move request from prefill to decode queue
    fn promote_to_decode(&self, request_id: &RequestId) -> bool {
        let mut prefill_queue = self.prefill_queue.write();
        let mut decode_queue = self.decode_queue.write();
        let mut request_index = self.request_index.write();

        if let Some(pos) = prefill_queue
            .iter()
            .position(|r| r.inner.request.id == *request_id)
        {
            let mut req = prefill_queue.remove(pos).unwrap();
            req.phase = RequestPhase::Decoding;
            req.capacity_deferred_until_release_epoch = 0;
            req.capacity_deferred_mixed_attempt_epoch = None;
            req.capacity_deferred_empty_retry_epoch = None;
            req.capacity_deferred_from_decode = false;
            req.execution_capacity_deferral = None;
            req.logical_work_frontier.begin_decode();

            request_index.insert(request_id.clone(), RequestPhase::Decoding);
            decode_queue.requests.insert(request_id.clone(), req);

            debug!(
                target: SCHEDULER_TRACE_TARGET,
                "Promoted request {} to decode queue", request_id
            );
            true
        } else {
            false
        }
    }

    /// Mark a request as having completed prefill
    pub fn mark_prefill_complete(&self, request_id: &RequestId, tokens: usize) {
        let mut prefill_queue = self.prefill_queue.write();
        let mut found = false;
        let mut progress = None;
        if let Some(pos) = prefill_queue
            .iter()
            .position(|r| r.inner.request.id == *request_id)
        {
            let req = &mut prefill_queue[pos];
            let delta = tokens.saturating_sub(req.prefill_chunk_offset);
            req.prefill_tokens = tokens;
            req.prefill_chunk_offset = tokens;
            req.chunked_prefill = false;
            req.logical_work_frontier.commit_prefill(tokens, delta);
            progress = Some(req.logical_work_frontier.progress_generation());
            found = true;
        }
        drop(prefill_queue);

        // Promote to decode
        self.promote_to_decode(request_id);
        self.mark_first_token_emitted(request_id);
        if found {
            if let Some(progress) = progress {
                self.record_pressure_frontier_progress(request_id, progress);
            }
            self.record_resource_progress();
        }
    }

    /// Record a successfully committed output token after scheduler progress
    /// publication. Final prefill work alone does not prove sampling succeeded.
    /// The marker survives requeue and distinguishes original prompt replay
    /// from a causal context that includes generated output.
    pub fn mark_first_token_emitted(&self, request_id: &RequestId) {
        if self.config.slo.is_none() {
            return;
        }
        if let Some(request) = self.decode_queue.write().requests.get_mut(request_id) {
            request.slo_first_token_emitted = true;
        }
    }

    /// Mark a chunk of prefill as processed. Used by engines that split a
    /// long prompt across multiple iterations to reduce TTFT under load.
    ///
    /// `total_prompt_tokens` should be the full prompt length — pass it
    /// every call (idempotent: the scheduler uses the last value it sees).
    /// `chunk_tokens` is how many tokens were processed *this iteration*.
    ///
    /// Returns `true` if the request is now fully prefilled and has been
    /// promoted to the decode queue.
    pub fn mark_prefill_chunk_processed(
        &self,
        request_id: &RequestId,
        total_prompt_tokens: usize,
        chunk_tokens: usize,
    ) -> bool {
        self.mark_prefill_chunk_processed_inner(request_id, total_prompt_tokens, chunk_tokens, None)
    }

    /// Commit an executor-selected prefix of the scheduler's maximum prefill
    /// frontier and retain the observed fit as a request-local scheduling cap.
    pub fn mark_prefill_chunk_processed_with_capacity_feedback(
        &self,
        request_id: &RequestId,
        total_prompt_tokens: usize,
        planned_chunk_tokens: usize,
        completed_chunk_tokens: usize,
    ) -> Result<bool> {
        if completed_chunk_tokens == 0 || completed_chunk_tokens > planned_chunk_tokens {
            return Err(FerrumError::scheduler(
                "completed prefill prefix must be non-empty and no wider than its planned frontier",
            ));
        }
        Ok(self.mark_prefill_chunk_processed_inner(
            request_id,
            total_prompt_tokens,
            completed_chunk_tokens,
            Some((planned_chunk_tokens, completed_chunk_tokens)),
        ))
    }

    fn mark_prefill_chunk_processed_inner(
        &self,
        request_id: &RequestId,
        total_prompt_tokens: usize,
        chunk_tokens: usize,
        execution_frontier_feedback: Option<(usize, usize)>,
    ) -> bool {
        let mut prefill_queue = self.prefill_queue.write();
        let mut fully_done = false;
        let mut made_progress = false;
        let mut progress = None;
        if let Some(pos) = prefill_queue
            .iter()
            .position(|r| r.inner.request.id == *request_id)
        {
            let req = &mut prefill_queue[pos];
            req.prefill_tokens = total_prompt_tokens;
            req.chunked_prefill = true;
            let previous_offset = req.prefill_chunk_offset;
            req.prefill_chunk_offset = req
                .prefill_chunk_offset
                .saturating_add(chunk_tokens)
                .min(total_prompt_tokens);
            let committed_tokens = req.prefill_chunk_offset.saturating_sub(previous_offset);
            req.logical_work_frontier
                .commit_prefill(req.prefill_chunk_offset, committed_tokens);
            if let Some((planned, completed)) = execution_frontier_feedback {
                if completed < planned {
                    req.prefill_execution_chunk_ceiling = Some(
                        req.prefill_execution_chunk_ceiling
                            .map(|current| current.min(completed))
                            .unwrap_or(completed),
                    );
                } else if let Some(current) = req.prefill_execution_chunk_ceiling {
                    req.prefill_execution_chunk_ceiling = Some(current.saturating_mul(2));
                }
            }
            progress = Some(req.logical_work_frontier.progress_generation());
            if committed_tokens > 0 {
                req.capacity_deferred_mixed_attempt_epoch = None;
                req.capacity_deferred_empty_retry_epoch = None;
            }
            fully_done = req.prefill_chunk_offset >= total_prompt_tokens;
            made_progress = committed_tokens > 0;
        }
        drop(prefill_queue);

        if fully_done {
            self.promote_to_decode(request_id);
        }
        if made_progress {
            if let Some(progress) = progress {
                self.record_pressure_frontier_progress(request_id, progress);
            }
        }
        if made_progress && fully_done {
            self.record_resource_progress();
        }
        fully_done
    }

    /// Update decode progress for a request
    pub fn update_decode_progress(&self, request_id: &RequestId, tokens_generated: usize) {
        let mut decode_queue = self.decode_queue.write();
        let mut progress = None;
        if let Some(req) = decode_queue.requests.get_mut(request_id) {
            req.decode_tokens = tokens_generated;
            req.logical_work_frontier.commit_decode(tokens_generated);
            progress = Some(req.logical_work_frontier.progress_generation());
            req.last_iteration = self.current_iteration.load(Ordering::Relaxed);
        }
        drop(decode_queue);
        if let Some(progress) = progress {
            self.record_pressure_frontier_progress(request_id, progress);
        }
        // Decode progress consumes KV capacity; only actual prefill progress or
        // completion should relax capacity backpressure.
    }

    fn record_pressure_frontier_progress(
        &self,
        request_id: &RequestId,
        progress: LogicalWorkGeneration,
    ) {
        if !self.pressure_active.load(Ordering::Acquire) {
            return;
        }
        let mut coordinator = self.pressure_coordinator.lock();
        if let Err(error) = coordinator.record_progress(request_id, progress) {
            warn!(
                target: SCHEDULER_TRACE_TARGET,
                request_id = %request_id,
                error = %error,
                "Pressure coordinator rejected logical frontier progress"
            );
        }
        self.pressure_active
            .store(coordinator.has_records(), Ordering::Release);
    }

    pub(super) fn record_pressure_frontier_terminal(&self, request_id: &RequestId) {
        if !self.pressure_active.load(Ordering::Acquire) {
            return;
        }
        let mut coordinator = self.pressure_coordinator.lock();
        if let Err(error) = coordinator.record_terminal(request_id) {
            warn!(
                target: SCHEDULER_TRACE_TARGET,
                request_id = %request_id,
                error = %error,
                "Pressure coordinator rejected logical frontier terminal state"
            );
        }
        self.pressure_active
            .store(coordinator.has_records(), Ordering::Release);
    }

    pub(super) fn consume_pressure_hold(&self, request_id: &RequestId) {
        if !self.pressure_active.load(Ordering::Acquire) {
            return;
        }
        let mut coordinator = self.pressure_coordinator.lock();
        if let Err(error) = coordinator.consume_released_hold(request_id) {
            warn!(
                target: SCHEDULER_TRACE_TARGET,
                request_id = %request_id,
                error = %error,
                "Pressure coordinator rejected admitted owner transition"
            );
        }
        self.pressure_active
            .store(coordinator.has_records(), Ordering::Release);
    }
}
