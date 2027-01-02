//! Plan execution pressure and settle the transfer of a victim's resources.

use super::*;

impl ContinuousBatchScheduler {
    /// Route an active prefill failure through the phase-independent pressure
    /// coordinator.
    pub fn defer_prefill_for_execution_capacity(
        &self,
        request_id: &RequestId,
        deferral: AdmissionDeferral,
        release_snapshot: &ExecutionCapacityReleaseSnapshot,
    ) -> Result<ExecutionCapacityAction> {
        self.plan_execution_capacity_pressure(
            std::slice::from_ref(request_id),
            deferral.into(),
            release_snapshot,
        )
    }

    /// Route active decode failures through the same logical work frontier as
    /// prefill/recompute failures.
    pub fn defer_decode_for_execution_capacity(
        &self,
        request_ids: &[RequestId],
        deferral: AdmissionDeferral,
        release_snapshot: &ExecutionCapacityReleaseSnapshot,
    ) -> Result<ExecutionCapacityAction> {
        self.plan_execution_capacity_pressure(request_ids, deferral.into(), release_snapshot)
    }

    /// Preserve the exact unsubmitted frontier after an allocator fit
    /// rejection. Capture `observed_release_epoch` before executor dispatch so
    /// a release concurrent with the failed attempt is not lost.
    pub fn defer_for_allocator_capacity(
        &self,
        request_id: &RequestId,
        domain: AllocatorCapacityDomain,
        observed_release_epoch: u64,
        release_snapshot: &ExecutionCapacityReleaseSnapshot,
    ) -> Result<ExecutionCapacityAction> {
        if observed_release_epoch > self.capacity_release_epoch.load(Ordering::Acquire) {
            return Err(FerrumError::scheduler(
                "allocator capacity wait uses a future release epoch",
            ));
        }
        self.plan_execution_capacity_pressure(
            std::slice::from_ref(request_id),
            ExecutionCapacityDeferral::Allocator {
                domain,
                release_epoch: observed_release_epoch,
            },
            release_snapshot,
        )
    }

    fn plan_execution_capacity_pressure(
        &self,
        request_ids: &[RequestId],
        deferral: ExecutionCapacityDeferral,
        release_snapshot: &ExecutionCapacityReleaseSnapshot,
    ) -> Result<ExecutionCapacityAction> {
        if deferral.as_native().is_some_and(|deferral| {
            deferral.action() != ferrum_runtime::DeferredAction::WaitForRelease
        }) {
            return Err(FerrumError::scheduler(
                "active execution-capacity deferral must wait for release",
            ));
        }
        let active_ids = {
            let request_index = self.request_index.read();
            request_ids
                .iter()
                .filter(|request_id| {
                    matches!(
                        request_index.get(*request_id),
                        Some(RequestPhase::Prefilling | RequestPhase::Decoding)
                    )
                })
                .cloned()
                .collect::<Vec<_>>()
        };
        if active_ids.is_empty() {
            return Ok(ExecutionCapacityAction::Deferred { count: 0 });
        }

        let condition = deferral.wait_condition();
        let candidates = self.execution_capacity_candidates(release_snapshot, &condition);
        let pending_release = match &deferral {
            ExecutionCapacityDeferral::Native(_) => false,
            ExecutionCapacityDeferral::Allocator { domain, .. } => {
                if active_ids.len() != 1 {
                    return Err(FerrumError::scheduler(
                        "allocator pressure requires the retried singleton frontier",
                    ));
                }
                let pending = release_snapshot.allocator_pending_release(&active_ids[0], domain)?;
                if !pending
                    && !candidates.iter().any(|candidate| {
                        candidate.request_id != active_ids[0] && candidate.advances_wait_source
                    })
                {
                    return Err(FerrumError::resource_exhausted(
                        "allocator capacity has no live external release contributor",
                    ));
                }
                pending
            }
        };
        let decision = {
            let mut coordinator = self.pressure_coordinator.lock();
            let decision = if pending_release {
                coordinator.plan_failure_with_pending_release(&active_ids, &condition, &candidates)
            } else {
                coordinator.plan_failure(&active_ids, &condition, &candidates)
            }
            .map_err(|error| FerrumError::scheduler(error.to_string()))?;
            self.pressure_active
                .store(coordinator.has_records(), Ordering::Release);
            decision
        };

        match decision {
            PressureDecision::Deferred { count, .. } => {
                let installed =
                    self.install_execution_capacity_deferral(&active_ids, &deferral, None);
                self.capacity_deferred_counter
                    .fetch_add(installed as u64, Ordering::Relaxed);
                if installed != count {
                    return Err(FerrumError::scheduler(format!(
                        "execution-capacity deferral retained {installed} of {count} active frontiers"
                    )));
                }
                Ok(ExecutionCapacityAction::Deferred { count: installed })
            }
            PressureDecision::YieldPlanned(transaction) => {
                let installed = self.install_execution_capacity_deferral(
                    &active_ids,
                    &deferral,
                    Some(transaction.victim_request_id()),
                );
                self.capacity_deferred_counter
                    .fetch_add(installed as u64, Ordering::Relaxed);
                Ok(ExecutionCapacityAction::YieldPlanned { transaction })
            }
            PressureDecision::InvariantViolation(violation) => {
                Ok(ExecutionCapacityAction::InvariantViolation { violation })
            }
        }
    }

    fn execution_capacity_candidates(
        &self,
        release_snapshot: &ExecutionCapacityReleaseSnapshot,
        condition: &PressureWaitCondition,
    ) -> Vec<PressureCandidate> {
        let mut candidates = Vec::new();
        {
            let prefill = self.prefill_queue.read();
            candidates.extend(prefill.iter().map(|request| {
                PressureCandidate {
                    request_id: request.inner.request.id.clone(),
                    work_kind: request.logical_work_frontier.work_kind(),
                    priority: request.inner.request.priority,
                    progress: request.logical_work_frontier.progress_generation(),
                    recompute_cost: request.logical_work_frontier.recompute_cost(),
                    advances_wait_source: release_snapshot
                        .can_advance_pressure(&request.inner.request.id, condition),
                    blocked_on: request
                        .execution_capacity_deferral
                        .as_ref()
                        .map(ExecutionCapacityDeferral::wait_condition),
                }
            }));
        }
        {
            let decode = self.decode_queue.read();
            candidates.extend(decode.requests.values().map(|request| {
                PressureCandidate {
                    request_id: request.inner.request.id.clone(),
                    work_kind: request.logical_work_frontier.work_kind(),
                    priority: request.inner.request.priority,
                    progress: request.logical_work_frontier.progress_generation(),
                    recompute_cost: request.logical_work_frontier.recompute_cost(),
                    advances_wait_source: release_snapshot
                        .can_advance_pressure(&request.inner.request.id, condition),
                    blocked_on: request
                        .execution_capacity_deferral
                        .as_ref()
                        .map(ExecutionCapacityDeferral::wait_condition),
                }
            }));
        }
        if self.pressure_active.load(Ordering::Acquire) {
            let waiting = self.waiting_queue.read();
            candidates.extend(waiting.iter().map(|request| {
                PressureCandidate {
                    request_id: request.inner.request.id.clone(),
                    work_kind: request.logical_work_frontier.work_kind(),
                    priority: request.inner.request.priority,
                    progress: request.logical_work_frontier.progress_generation(),
                    recompute_cost: request.logical_work_frontier.recompute_cost(),
                    advances_wait_source: false,
                    blocked_on: request
                        .execution_capacity_deferral
                        .as_ref()
                        .map(ExecutionCapacityDeferral::wait_condition),
                }
            }));
        }
        candidates
    }

    fn install_execution_capacity_deferral(
        &self,
        request_ids: &[RequestId],
        deferral: &ExecutionCapacityDeferral,
        yielding: Option<&RequestId>,
    ) -> usize {
        let requested = request_ids.iter().collect::<HashSet<_>>();
        let mut installed = 0usize;
        {
            let mut prefill = self.prefill_queue.write();
            for request in prefill.iter_mut() {
                let request_id = &request.inner.request.id;
                if requested.contains(request_id) && yielding != Some(request_id) {
                    request.execution_capacity_deferral = Some(deferral.clone());
                    installed += 1;
                }
            }
        }
        {
            let mut decode = self.decode_queue.write();
            for request in decode.requests.values_mut() {
                let request_id = &request.inner.request.id;
                if requested.contains(request_id) && yielding != Some(request_id) {
                    request.execution_capacity_deferral = Some(deferral.clone());
                    installed += 1;
                }
            }
        }
        installed
    }

    /// Mark the planned yield as owning the physical release obligation.
    pub fn arm_execution_capacity_yield(
        &self,
        transaction: &PressureYieldTransaction,
    ) -> Result<PressureTransitionOrdinal> {
        let ordinal = self
            .pressure_coordinator
            .lock()
            .arm_release_fence(transaction)
            .map_err(|error| FerrumError::scheduler(error.to_string()))?;
        self.pressure_active.store(true, Ordering::Release);
        Ok(ordinal)
    }

    /// Snapshot only the original episode's live product requests. These
    /// queue keys remain exact across admission/recompute, but not ID reuse.
    pub fn execution_capacity_yield_requests(
        &self,
        transaction: &PressureYieldTransaction,
    ) -> Result<Vec<PrefixRequestKey>> {
        let waiting = self.waiting_queue.read();
        let prefill = self.prefill_queue.read();
        let decode = self.decode_queue.read();
        let requests = self
            .pressure_coordinator
            .lock()
            .release_transaction_requests(transaction)
            .map_err(|error| FerrumError::scheduler(error.to_string()))?
            .into_iter()
            .collect::<HashSet<_>>();
        let mut keys = waiting
            .iter()
            .chain(prefill.iter())
            .chain(decode.requests.values())
            .filter(|request| requests.contains(&request.inner.request.id))
            .filter_map(PrefixRequestKey::from_request)
            .collect::<Vec<_>>();
        keys.sort_by_key(PrefixRequestKey::ordinal);
        Ok(keys)
    }

    pub fn execution_capacity_request_is_current(&self, key: &PrefixRequestKey) -> bool {
        let waiting = self.waiting_queue.read();
        let prefill = self.prefill_queue.read();
        let decode = self.decode_queue.read();
        let matches = waiting
            .iter()
            .chain(prefill.iter())
            .chain(decode.requests.values())
            .any(|request| key.matches(request));
        matches
    }

    /// Retain the original fence/holds, but cease promising a release wake.
    /// Subsequent pressure queries fail explicitly until its real terminal
    /// observation settles the original transaction.
    pub fn mark_execution_capacity_yield_unproved(
        &self,
        transaction: &PressureYieldTransaction,
    ) -> Result<bool> {
        self.pressure_coordinator
            .lock()
            .mark_release_observation_failed(transaction)
            .map_err(|error| FerrumError::scheduler(error.to_string()))
    }

    /// Complete a phase-independent yield after the engine has released all
    /// physical resources and its release fence reached terminal state.
    /// The caller then records the confirmed physical release with
    /// `record_external_capacity_release_after_recompute` if a victim was
    /// requeued, otherwise `record_external_capacity_release`. The failure
    /// also preserves this fact if a later fence transition rejects.
    pub fn complete_execution_capacity_yield(
        &self,
        transaction: &PressureYieldTransaction,
        attempted_decode_width: usize,
        observed_free_blocks: Option<usize>,
    ) -> std::result::Result<ExecutionCapacityYieldCompletion, ExecutionCapacityYieldFailure> {
        let request_id = transaction.victim_request_id();
        let victim_waiting_ticket = self.requeue_execution_capacity_victim(
            request_id,
            attempted_decode_width,
            observed_free_blocks,
        );
        let requeued = victim_waiting_ticket.is_some();
        let progress_owner_wait_condition =
            self.execution_capacity_wait_condition(transaction.progress_owner_id());

        let (release_ordinal, disposition, installed_hold) = {
            let mut coordinator = self.pressure_coordinator.lock();
            if !requeued && transaction.kind() == PressureYieldKind::SelfRecompute {
                let _ = coordinator.record_terminal(request_id).map_err(|error| {
                    ExecutionCapacityYieldFailure {
                        victim_requeued: requeued,
                        error: FerrumError::scheduler(error.to_string()),
                    }
                })?;
            }
            let completion = coordinator
                .complete_release_fence(transaction, progress_owner_wait_condition.as_ref())
                .map_err(|error| ExecutionCapacityYieldFailure {
                    victim_requeued: requeued,
                    error: FerrumError::scheduler(error.to_string()),
                })?;
            if !requeued && transaction.kind() == PressureYieldKind::PeerHandoff {
                let _ = coordinator.record_terminal(request_id).map_err(|error| {
                    ExecutionCapacityYieldFailure {
                        victim_requeued: requeued,
                        error: FerrumError::scheduler(error.to_string()),
                    }
                })?;
            }
            self.pressure_active
                .store(coordinator.has_records(), Ordering::Release);
            let installed_hold = match (coordinator.hold_status(request_id), victim_waiting_ticket)
            {
                (
                    PressureHoldStatus::Held {
                        episode_id,
                        progress_owner_id,
                        progress_baseline,
                        progress_current,
                    },
                    Some(waiting_ticket),
                ) => Some(ExecutionCapacityPressureHoldReceipt {
                    episode_id,
                    transition_ordinal: completion.0,
                    request_id: request_id.clone(),
                    progress_owner_id,
                    progress_baseline,
                    progress_current,
                    waiting_ticket,
                }),
                _ => None,
            };
            (completion.0, completion.1, installed_hold)
        };
        let (
            resumable_transition_ordinal,
            owner_admission_pending_transition_ordinal,
            closed_transition_ordinal,
            disposition,
        ) = match disposition {
            PressureReleaseFenceDisposition::Resumable(ordinal) => (
                Some(ordinal),
                None,
                None,
                ExecutionCapacityYieldDisposition::ProgressOwnerResumable,
            ),
            PressureReleaseFenceDisposition::OwnerAdmissionPending(ordinal) => (
                None,
                Some(ordinal),
                None,
                ExecutionCapacityYieldDisposition::ProgressOwnerAdmissionPending,
            ),
            PressureReleaseFenceDisposition::SelfRecomputeQueued(ordinal) => (
                None,
                None,
                Some(ordinal),
                ExecutionCapacityYieldDisposition::SelfRecomputeQueued,
            ),
            PressureReleaseFenceDisposition::Closed { ordinal, reason } => {
                let disposition = match reason {
                    PressureHoldReleaseReason::OwnerTerminal => {
                        ExecutionCapacityYieldDisposition::OwnerTerminal
                    }
                };
                (None, None, Some(ordinal), disposition)
            }
        };
        Ok(ExecutionCapacityYieldCompletion {
            victim_requeued: requeued,
            installed_hold,
            release_transition_ordinal: release_ordinal,
            resumable_transition_ordinal,
            owner_admission_pending_transition_ordinal,
            closed_transition_ordinal,
            disposition,
        })
    }

    fn execution_capacity_wait_condition(
        &self,
        request_id: &RequestId,
    ) -> Option<PressureWaitCondition> {
        if let Some(condition) = self
            .prefill_queue
            .read()
            .iter()
            .find(|request| request.inner.request.id == *request_id)
            .and_then(|request| request.execution_capacity_deferral.as_ref())
            .map(ExecutionCapacityDeferral::wait_condition)
        {
            return Some(condition);
        }
        if let Some(condition) = self
            .decode_queue
            .read()
            .requests
            .get(request_id)
            .and_then(|request| request.execution_capacity_deferral.as_ref())
            .map(ExecutionCapacityDeferral::wait_condition)
        {
            return Some(condition);
        }
        self.waiting_queue
            .read()
            .iter()
            .find(|request| request.inner.request.id == *request_id)
            .and_then(|request| request.execution_capacity_deferral.as_ref())
            .map(ExecutionCapacityDeferral::wait_condition)
    }

    /// Resolve every planned-yield error path so a failed physical release
    /// cannot leave the scheduler claiming a pending fence forever.
    /// `victim_released` must reflect a confirmed execution-owner release, not
    /// a pending close. If true, notify physical release after this attempt,
    /// using `record_external_capacity_release_after_recompute` only when the
    /// returned requeue fact is true. An error before requeue uses the generic
    /// `record_external_capacity_release` notification.
    pub fn abort_execution_capacity_yield(
        &self,
        transaction: &PressureYieldTransaction,
        victim_released: bool,
        attempted_decode_width: usize,
        observed_free_blocks: Option<usize>,
    ) -> Result<(bool, PressureTransitionOrdinal, PressureTransitionOrdinal)> {
        let (aborted_ordinal, closed_ordinal, participants) = {
            let mut coordinator = self.pressure_coordinator.lock();
            let (aborted, closed, participants) = coordinator
                .abort_yield(transaction)
                .map_err(|error| FerrumError::scheduler(error.to_string()))?;
            self.pressure_active
                .store(coordinator.has_records(), Ordering::Release);
            (aborted, closed, participants)
        };
        let participants = participants.into_iter().collect::<HashSet<_>>();
        for request in self.prefill_queue.write().iter_mut() {
            if participants.contains(&request.inner.request.id) {
                request.execution_capacity_deferral = None;
            }
        }
        for request in self.decode_queue.write().requests.values_mut() {
            if participants.contains(&request.inner.request.id) {
                request.execution_capacity_deferral = None;
            }
        }
        let requeued = victim_released
            && self
                .requeue_execution_capacity_victim(
                    transaction.victim_request_id(),
                    attempted_decode_width,
                    observed_free_blocks,
                )
                .is_some();
        Ok((requeued, aborted_ordinal, closed_ordinal))
    }

    fn requeue_execution_capacity_victim(
        &self,
        request_id: &RequestId,
        attempted_decode_width: usize,
        observed_free_blocks: Option<usize>,
    ) -> Option<u64> {
        let request = {
            let mut prefill = self.prefill_queue.write();
            prefill
                .iter()
                .position(|request| request.inner.request.id == *request_id)
                .and_then(|position| prefill.remove(position))
        }
        .or_else(|| {
            let mut decode = self.decode_queue.write();
            decode.remove(request_id)
        });

        let mut requeued_ticket = None;
        if let Some(mut request) = request {
            let waiting_ticket = request.waiting_admission_ticket;
            request.phase = RequestPhase::Waiting;
            request.inner.state = RequestState::Waiting;
            request.prefill_tokens = 0;
            request.decode_tokens = 0;
            request.kv_blocks.clear();
            request.chunked_prefill = false;
            request.prefill_chunk_offset = 0;
            request.prefill_execution_chunk_ceiling = None;
            request.capacity_deferred_until_release_epoch = self
                .capacity_release_epoch
                .load(Ordering::Relaxed)
                .saturating_add(1);
            request.capacity_deferred_mixed_attempt_epoch = None;
            request.capacity_deferred_empty_retry_epoch = None;
            request.capacity_deferred_from_decode = true;
            request.execution_capacity_deferral = None;
            request.logical_work_frontier.yield_for_recompute();
            request.last_iteration = self.current_iteration.load(Ordering::Relaxed);

            let mut waiting = self.waiting_queue.write();
            let mut request_index = self.request_index.write();
            if self.requeue_waiting_request(&mut waiting, &mut request_index, request) {
                requeued_ticket = waiting_ticket.map(|ticket| ticket.get());
                self.record_capacity_defer_feedback(attempted_decode_width.max(1));
                self.record_decode_capacity_pressure(
                    attempted_decode_width.max(1),
                    observed_free_blocks,
                );
            }
        }

        requeued_ticket
    }
}
