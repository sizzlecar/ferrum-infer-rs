//! Compute chunk and token budgets for prefill alongside running decodes.

use super::*;

impl ContinuousBatchScheduler {
    pub(super) fn initial_prefill_token_estimate(&self, req: &ContinuousBatchRequest) -> usize {
        if !self.runtime_config.prompt_token_estimate {
            return self.cb_config.prefill_chunk_size;
        }

        self.prompt_token_estimate(req)
            .unwrap_or(self.cb_config.prefill_chunk_size)
    }

    pub(super) fn prompt_token_estimate(&self, req: &ContinuousBatchRequest) -> Option<usize> {
        req.inner
            .request
            .metadata
            .get(PROMPT_TOKENS_METADATA_KEY)
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .filter(|&v| v > 0)
    }

    fn default_active_decode_prefill_chunk(&self) -> usize {
        self.cb_config.prefill_chunk_size.div_ceil(8).max(1)
    }

    pub(super) fn decode_pressure_prefill_cap_threshold(&self, hint: &BatchHint) -> usize {
        hint.max_batch_size
            .min(self.cb_config.max_decode_batch)
            .min(self.config.max_running_requests)
            .max(1)
            .div_ceil(2)
            .max(1)
    }

    pub(super) fn active_decode_prefill_chunk_for_iteration(
        &self,
        hint: &BatchHint,
        scheduled_decode_count: usize,
    ) -> Option<usize> {
        if scheduled_decode_count == 0 {
            return None;
        }
        if let Some(chunk) = self.runtime_config.active_decode_prefill_chunk {
            return Some(chunk);
        }
        let capacity_deferred_decode_backpressure = self.decode_capacity_deferred_backlog_len() > 0;
        if scheduled_decode_count < self.decode_pressure_prefill_cap_threshold(hint)
            && !capacity_deferred_decode_backpressure
        {
            // An explicit iteration budget protects even one decoder. It also
            // provides a bounded request frontier for the existing capacity-
            // deferred recompute path when no narrower chunk policy applies.
            return self.runtime_config.active_decode_prefill_token_budget;
        }
        Some(self.default_active_decode_prefill_chunk())
    }

    fn effective_active_decode_prefill_chunk(
        &self,
        active_decode_prefill_chunk: Option<usize>,
        prefill_step_chunk: Option<usize>,
    ) -> Option<usize> {
        let chunk = active_decode_prefill_chunk?;
        Some(
            prefill_step_chunk
                .map(|step_chunk| step_chunk.min(chunk))
                .unwrap_or(chunk)
                .max(1),
        )
    }

    fn active_decode_prefill_target_chunks(
        &self,
        hint: &BatchHint,
        scheduled_decode_count: usize,
        prefill_backlog: usize,
    ) -> usize {
        if scheduled_decode_count == 0 || prefill_backlog == 0 {
            return 0;
        }

        let free_batch_slots = hint.max_batch_size.saturating_sub(scheduled_decode_count);
        if free_batch_slots == 0 {
            return 0;
        }

        // `BatchHint` already carries the executor's sequence and token
        // capacity for this iteration. Spend that live headroom instead of
        // imposing a second, unrelated cap derived from the cold-prefill
        // batch default. The old `max_prefill_batch / 2` ceiling limited the
        // default mixed lane to four requests even when the executor had room
        // for a much larger cohort.
        free_batch_slots.min(prefill_backlog)
    }

    fn maybe_active_decode_prefill_chunk(
        &self,
        req: &ContinuousBatchRequest,
        active_decode_prefill_chunk: Option<usize>,
    ) -> Option<usize> {
        let chunk = active_decode_prefill_chunk?;
        if !req.chunked_prefill && self.decoding_count() == 0 {
            return None;
        }
        Some(chunk)
    }

    pub(super) fn remaining_prefill_tokens(&self, req: &ContinuousBatchRequest) -> usize {
        if req.prefill_tokens == 0 {
            self.initial_prefill_token_estimate(req)
        } else {
            req.prefill_tokens.saturating_sub(req.prefill_chunk_offset)
        }
    }

    fn chunked_prefill_budget_tokens(&self, req: &ContinuousBatchRequest, chunk: usize) -> usize {
        let remaining = if req.prefill_tokens == 0 {
            self.prompt_token_estimate(req)
                .unwrap_or(self.cb_config.prefill_chunk_size)
        } else {
            req.prefill_tokens.saturating_sub(req.prefill_chunk_offset)
        };
        chunk.min(remaining).max(1)
    }

    fn apply_prefill_execution_chunk_ceiling(req: &ContinuousBatchRequest, tokens: usize) -> usize {
        let tokens = req
            .prefill_execution_chunk_ceiling
            .map(|ceiling| tokens.min(ceiling))
            .unwrap_or(tokens)
            .max(1);
        req.prefix_rendezvous.cap(req.prefill_chunk_offset, tokens)
    }

    pub(super) fn prefill_budget_tokens(
        &self,
        req: &ContinuousBatchRequest,
        active_decode_prefill_chunk: Option<usize>,
        prefill_step_chunk: Option<usize>,
        step_tokens_remaining: usize,
    ) -> usize {
        if step_tokens_remaining == 0 {
            return 0;
        }
        if let Some(chunk) =
            self.maybe_active_decode_prefill_chunk(req, active_decode_prefill_chunk)
        {
            let chunk = self
                .effective_active_decode_prefill_chunk(Some(chunk), prefill_step_chunk)
                .unwrap_or(chunk.max(1));
            let tokens = self
                .chunked_prefill_budget_tokens(req, chunk)
                .min(step_tokens_remaining)
                .max(1);
            return Self::apply_prefill_execution_chunk_ceiling(req, tokens);
        }

        let remaining = self.remaining_prefill_tokens(req);
        if let Some(chunk) = prefill_step_chunk {
            let tokens = self
                .chunked_prefill_budget_tokens(req, chunk)
                .min(step_tokens_remaining)
                .max(1);
            return Self::apply_prefill_execution_chunk_ceiling(req, tokens);
        }
        // An enabled latency policy must be able to enforce its aggregate
        // budget even if a caller disabled the optional static chunk policy.
        let tokens = if self.cb_config.enable_chunked_prefill || self.config.slo.is_some() {
            remaining.min(step_tokens_remaining).max(1)
        } else {
            remaining.max(1)
        };
        Self::apply_prefill_execution_chunk_ceiling(req, tokens)
    }

    pub(super) fn active_decode_prefill_budget_tokens(
        &self,
        hint: &BatchHint,
        scheduled_decode_count: usize,
        active_decode_prefill_chunk: Option<usize>,
        prefill_step_chunk: Option<usize>,
    ) -> Option<usize> {
        let chunk = self.effective_active_decode_prefill_chunk(
            active_decode_prefill_chunk,
            prefill_step_chunk,
        )?;
        if scheduled_decode_count == 0 {
            return None;
        }

        let remaining_step_tokens = hint.max_tokens.saturating_sub(scheduled_decode_count);
        let free_batch_slots = hint.max_batch_size.saturating_sub(scheduled_decode_count);
        if remaining_step_tokens == 0 || free_batch_slots == 0 {
            return Some(0);
        }

        let prefill_backlog = self.prefilling_count().saturating_add(self.waiting_count());
        if prefill_backlog == 0 {
            return Some(0);
        }

        let target_chunks =
            self.active_decode_prefill_target_chunks(hint, scheduled_decode_count, prefill_backlog);

        let existing_budget = chunk
            .saturating_mul(target_chunks)
            .min(remaining_step_tokens);
        Some(
            self.runtime_config
                .active_decode_prefill_token_budget
                .map(|budget| budget.min(existing_budget))
                .unwrap_or(existing_budget),
        )
    }

    pub(super) fn active_decode_prefill_budget_chunks(
        &self,
        hint: &BatchHint,
        scheduled_decode_count: usize,
        active_decode_prefill_chunk: Option<usize>,
    ) -> Option<usize> {
        active_decode_prefill_chunk?;
        if scheduled_decode_count == 0 {
            return None;
        }

        let remaining_step_tokens = hint.max_tokens.saturating_sub(scheduled_decode_count);
        let free_batch_slots = hint.max_batch_size.saturating_sub(scheduled_decode_count);
        if remaining_step_tokens == 0 || free_batch_slots == 0 {
            return Some(0);
        }

        let prefill_backlog = self.prefilling_count().saturating_add(self.waiting_count());
        if prefill_backlog == 0 {
            return Some(0);
        }

        Some(
            self.active_decode_prefill_target_chunks(hint, scheduled_decode_count, prefill_backlog)
                .min(remaining_step_tokens),
        )
    }

    pub(super) fn capacity_deferred_mixed_recompute_slot_budget(
        &self,
        active_decode_prefill_chunk: Option<usize>,
        prefill_step_chunk: Option<usize>,
        active_decode_prefill_tokens_remaining: Option<usize>,
        required_blocks_per_slot: usize,
        observed_free_blocks: usize,
    ) -> usize {
        let Some(tokens_remaining) = active_decode_prefill_tokens_remaining else {
            return 0;
        };
        if tokens_remaining == 0 {
            return 0;
        }
        let Some(chunk) = self
            .effective_active_decode_prefill_chunk(active_decode_prefill_chunk, prefill_step_chunk)
        else {
            return 0;
        };
        let token_budget_slots = tokens_remaining.div_ceil(chunk).max(1);
        if required_blocks_per_slot == 0 || observed_free_blocks == usize::MAX {
            return token_budget_slots;
        }
        let usable_free_blocks = Self::capacity_mixed_recompute_usable_free_blocks(
            observed_free_blocks,
            required_blocks_per_slot,
        );
        token_budget_slots.min(usable_free_blocks / required_blocks_per_slot)
    }

    pub(super) fn should_budget_capacity_deferred_mixed_recompute(
        req: &ContinuousBatchRequest,
        active_decode_prefill_chunk: Option<usize>,
    ) -> bool {
        req.capacity_deferred_until_release_epoch > 0 && active_decode_prefill_chunk.is_some()
    }
}
