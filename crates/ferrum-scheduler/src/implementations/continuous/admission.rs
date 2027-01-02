//! Waiting queue promotion, admission outcomes and the public admission paths.

use super::*;

impl ContinuousBatchScheduler {
    pub(super) fn requeue_waiting_request(
        &self,
        waiting_queue: &mut DynamicAdmissionQueue<ContinuousBatchRequest>,
        request_index: &mut HashMap<RequestId, RequestPhase>,
        mut request: ContinuousBatchRequest,
    ) -> bool {
        let request_id = request.inner.request.id.clone();
        let Some(ticket) = request.waiting_admission_ticket else {
            let error = FerrumError::scheduler(format!(
                "request {request_id} lost its waiting admission identity"
            ));
            request.phase = RequestPhase::AdmissionFailed;
            request.inner.state = RequestState::Failed;
            request_index.insert(request_id.clone(), RequestPhase::AdmissionFailed);
            self.admission_failed_requests
                .write()
                .insert(request_id.clone(), request);
            self.admission_failures
                .lock()
                .push_back((request_id, error));
            self.dynamic_admission_failed
                .fetch_add(1, Ordering::Relaxed);
            return false;
        };
        let result = waiting_queue.requeue(ticket, request);
        match result {
            Ok(()) => {
                waiting_queue
                    .request_mut(ticket)
                    .expect("successfully requeued admission ticket remains present")
                    .inner
                    .requeue_at(Instant::now());
                request_index.insert(request_id, RequestPhase::Waiting);
                true
            }
            Err((error, mut request)) => {
                let error = FerrumError::scheduler(error.to_string());
                request.phase = RequestPhase::AdmissionFailed;
                request.inner.state = RequestState::Failed;
                request_index.insert(request_id.clone(), RequestPhase::AdmissionFailed);
                self.admission_failed_requests
                    .write()
                    .insert(request_id.clone(), request);
                self.admission_failures
                    .lock()
                    .push_back((request_id, error));
                self.dynamic_admission_failed
                    .fetch_add(1, Ordering::Relaxed);
                false
            }
        }
    }

    pub(super) fn promote_to_prefill_with_empty_retry(
        &self,
        request_id: &RequestId,
        empty_retry_epoch: Option<u64>,
    ) -> bool {
        let mut waiting_queue = self.waiting_queue.write();
        if waiting_queue.scan_active() {
            return false;
        }
        let mut prefill_queue = self.prefill_queue.write();
        let mut request_index = self.request_index.write();

        let waiting_position =
            waiting_queue.position(|request| request.inner.request.id == *request_id);
        if let Some(pos) = waiting_position {
            let mut req = waiting_queue.remove(pos).unwrap();
            if let Some(epoch) = empty_retry_epoch {
                req.capacity_deferred_empty_retry_epoch = Some(epoch);
            }
            req.logical_work_frontier
                .begin_prefill(req.capacity_deferred_from_decode);
            req.prefix_restore.begin_admission();
            req.phase = RequestPhase::Prefilling;
            req.inner.state = RequestState::Running;
            let wait_us = req
                .inner
                .mark_started_at(Instant::now())
                .as_micros()
                .min(u64::MAX as u128) as u64;
            self.total_wait_time_us
                .fetch_add(wait_us, Ordering::Relaxed);
            self.admitted_counter.fetch_add(1, Ordering::Relaxed);

            request_index.insert(request_id.clone(), RequestPhase::Prefilling);
            prefill_queue.push_back(req);
            self.consume_pressure_hold(request_id);

            debug!(
                target: SCHEDULER_TRACE_TARGET,
                "Promoted request {} to prefill queue", request_id
            );
            true
        } else {
            false
        }
    }

    pub(super) fn promote_admitted_request(
        &self,
        mut request: ContinuousBatchRequest,
        receipt: &ExecutorPrefillAdmissionReceipt,
    ) {
        let request_id = request.inner.request.id.clone();
        if receipt.request_id != request_id {
            self.fail_typed_admission(
                request,
                FerrumError::scheduler(format!(
                    "executor admission receipt belongs to {}, expected {}",
                    receipt.request_id, request_id
                )),
            );
            return;
        }
        request
            .logical_work_frontier
            .begin_prefill(request.capacity_deferred_from_decode);
        request.prefix_restore.begin_admission();
        request.phase = RequestPhase::Prefilling;
        request.inner.state = RequestState::Running;
        let wait_us = request
            .inner
            .mark_started_at(Instant::now())
            .as_micros()
            .min(u64::MAX as u128) as u64;
        self.total_wait_time_us
            .fetch_add(wait_us, Ordering::Relaxed);
        self.admitted_counter.fetch_add(1, Ordering::Relaxed);
        let mut prefill = self.prefill_queue.write();
        self.request_index
            .write()
            .insert(request_id.clone(), RequestPhase::Prefilling);
        prefill.push_back(request);
        drop(prefill);
        self.consume_pressure_hold(&request_id);
        debug!(
            target: SCHEDULER_TRACE_TARGET,
            "Typed admission promoted request {} to prefill", request_id
        );
    }

    pub(super) fn fail_typed_admission(
        &self,
        mut request: ContinuousBatchRequest,
        error: FerrumError,
    ) {
        let request_id = request.inner.request.id.clone();
        request.logical_work_frontier.finish();
        self.record_pressure_frontier_terminal(&request_id);
        request.phase = RequestPhase::AdmissionFailed;
        request.inner.state = RequestState::Failed;
        self.request_index
            .write()
            .insert(request_id.clone(), RequestPhase::AdmissionFailed);
        self.admission_failed_requests
            .write()
            .insert(request_id.clone(), request);
        self.admission_failures
            .lock()
            .push_back((request_id, error));
        self.dynamic_admission_failed
            .fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn admit_waiting_dynamically(
        &self,
        maximum_probes: usize,
        maximum_admissions: usize,
        waiting_admission: &mut WaitingAdmissionMode<'_>,
    ) -> Result<AdmissionTickReceipt> {
        let WaitingAdmissionMode::Dynamic {
            wake,
            probe,
            observer,
        } = waiting_admission
        else {
            return Err(FerrumError::scheduler(
                "dynamic admission requires a typed wake/probe mode",
            ));
        };
        let round = self.begin_admission_round(maximum_probes, maximum_admissions, *wake)?;
        let mut ignore_observation = |_| {};
        let observer = observer.as_deref_mut().unwrap_or(&mut ignore_observation);
        round.run_sync(*probe, observer)
    }

    pub fn take_admission_failures(&self) -> Vec<(RequestId, FerrumError)> {
        self.admission_failures.lock().drain(..).collect()
    }

    /// Transfer one failure so interrupted completion leaves later notices queued.
    pub fn take_next_admission_failure(&self) -> Option<(RequestId, FerrumError)> {
        self.admission_failures.lock().pop_front()
    }

    /// Fail one still-waiting typed admission after executor maintenance
    /// returned a terminal error. The queue entry is removed before any
    /// completion or backend work can run.
    pub fn fail_waiting_admission(&self, request_id: &RequestId, error: FerrumError) -> bool {
        let request = {
            let mut waiting = self.waiting_queue.write();
            waiting
                .position(|request| request.inner.request.id == *request_id)
                .and_then(|position| waiting.remove(position))
        };
        let Some(request) = request else {
            return false;
        };
        self.fail_typed_admission(request, error);
        true
    }

    /// Preserve one waiting request after backing growth hit live device
    /// pressure. The original queue ticket and fairness age remain unchanged.
    pub fn wait_for_release_after_backing_pressure(
        &self,
        request_id: &RequestId,
        observed: AdmissionWakeEpochs,
        wait_condition: ferrum_runtime::CapacityWaitCondition,
    ) -> Result<bool> {
        self.waiting_queue
            .write()
            .wait_for_release_after_backing_pressure(
                |request| request.inner.request.id == *request_id,
                observed,
                wait_condition,
            )
            .map_err(|error| FerrumError::scheduler(error.to_string()))
    }

    pub fn retry_after_backing_recheck(
        &self,
        request_id: &RequestId,
        observed: AdmissionWakeEpochs,
    ) -> Result<bool> {
        self.waiting_queue
            .write()
            .retry_after_backing_recheck(
                |request| request.inner.request.id == *request_id,
                observed,
            )
            .map_err(|error| FerrumError::scheduler(error.to_string()))
    }

    pub fn next_batch_with_dynamic_admission(
        &self,
        hint: BatchHint,
        wake: AdmissionWakeSnapshot<'_>,
        probe: &mut dyn FnMut(&InferenceRequest) -> ExecutorAdmissionProbeOutcome,
    ) -> Result<Option<BatchPlan>> {
        self.create_iteration_batch_with_admission(
            hint,
            WaitingAdmissionMode::Dynamic {
                wake: Some(wake),
                probe,
                observer: None,
            },
        )
    }

    pub fn next_batch_with_dynamic_admission_observed(
        &self,
        hint: BatchHint,
        wake: AdmissionWakeSnapshot<'_>,
        probe: &mut dyn FnMut(&InferenceRequest) -> ExecutorAdmissionProbeOutcome,
        observer: &mut dyn FnMut(ExecutorAdmissionQueueObservation),
    ) -> Result<Option<BatchPlan>> {
        self.create_iteration_batch_with_admission(
            hint,
            WaitingAdmissionMode::Dynamic {
                wake: Some(wake),
                probe,
                observer: Some(observer),
            },
        )
    }

    /// Construct work only from retained admissions after an asynchronous
    /// prefix-restore stage. Existing deferred work still observes current
    /// capacity epochs, but waiting requests cannot bypass that stage here.
    pub fn next_batch_with_prepared_admission_observed(
        &self,
        hint: BatchHint,
        wake: AdmissionWakeSnapshot<'_>,
        observer: &mut dyn FnMut(ExecutorAdmissionQueueObservation),
    ) -> Result<Option<BatchPlan>> {
        self.create_iteration_batch_with_admission(
            hint,
            WaitingAdmissionMode::Prepared {
                wake: Some(wake),
                observer,
                initial_priority: None,
            },
        )
    }

    /// Decide cold-cohort priority before general admission changes the active
    /// population. This preserves the priority order of synchronous admission
    /// without retaining scheduler locks across executor preparation.
    pub fn prepare_token_batch_selection(&self, hint: BatchHint) -> TokenBatchSelectionIntent {
        let skip_initial_decode = self.skip_decode_for_prefill_first(&hint);
        TokenBatchSelectionIntent {
            hint,
            skip_initial_decode,
        }
    }

    /// Select only work already admitted by the common token executor protocol.
    /// Native snapshots remain optional evidence, never manufactured for an executor.
    pub fn next_batch_with_token_admissions(
        &self,
        intent: TokenBatchSelectionIntent,
        wake: Option<AdmissionWakeSnapshot<'_>>,
        observer: &mut dyn FnMut(ExecutorAdmissionQueueObservation),
        mut planning: Option<&mut TimePlanningRound>,
    ) -> Result<BatchSelection> {
        let batch = self.create_iteration_batch_with_time(
            intent.hint,
            WaitingAdmissionMode::Prepared {
                wake,
                observer,
                initial_priority: Some(intent.skip_initial_decode),
            },
            Instant::now(),
            planning.as_deref_mut(),
        )?;
        if let Some(round) = planning.as_ref() {
            self.slo_diagnostics.lock().record(round);
        }
        Ok(BatchSelection {
            batch,
            retry_at: planning.as_ref().and_then(|round| round.retry_at()),
            time_blocked: planning.as_ref().is_some_and(|round| round.time_blocked()),
        })
    }

    pub fn waiting_for_confirmed_capacity_release(&self) -> bool {
        self.waiting_queue
            .read()
            .waits_for_external_release(self.capacity_release_epoch.load(Ordering::Acquire))
    }

    pub fn confirmed_capacity_release_epoch(&self) -> u64 {
        self.capacity_release_epoch.load(Ordering::Acquire)
    }

    /// Retain dynamically admitted work without constructing an execution
    /// batch. The engine uses this bounded phase to converge backing growth
    /// for a fill-first cohort before any participant is submitted. Capacity
    /// and pressure limits remain scheduler-owned, so preparing a cohort can
    /// never reserve more request authorities than a normal admission tick.
    pub fn prepare_dynamic_admission_observed(
        &self,
        maximum_admissions: usize,
        wake: AdmissionWakeSnapshot<'_>,
        probe: &mut dyn FnMut(&InferenceRequest) -> ExecutorAdmissionProbeOutcome,
        observer: &mut dyn FnMut(ExecutorAdmissionQueueObservation),
    ) -> Result<AdmissionTickReceipt> {
        self.prepare_token_admission_observed(maximum_admissions, Some(wake), probe, observer)
    }

    pub fn prepare_token_admission_observed(
        &self,
        maximum_admissions: usize,
        wake: Option<AdmissionWakeSnapshot<'_>>,
        probe: &mut dyn FnMut(&InferenceRequest) -> ExecutorAdmissionProbeOutcome,
        observer: &mut dyn FnMut(ExecutorAdmissionQueueObservation),
    ) -> Result<AdmissionTickReceipt> {
        self.begin_token_admission(maximum_admissions, wake)?
            .run_sync(probe, observer)
    }

    /// Maximum waiting-prefix width that can join the next fill-first prefill
    /// batch without exceeding its typed request or token budget. Existing
    /// admitted prefills consume the budget first; a waiting request that does
    /// not fit seals the fair prefix instead of reserving unused authority.
    pub fn fill_first_dynamic_admission_limit(&self, hint: &BatchHint, target: usize) -> usize {
        if !self.fill_first_initial_cohort_armed.load(Ordering::Acquire)
            || (self
                .runtime_config
                .active_decode_prefill_token_budget
                .is_some()
                && self.decoding_count() > 0)
        {
            return 0;
        }
        let mut remaining_tokens = hint.max_tokens;
        let prefill_step_chunk = self.runtime_config.prefill_step_chunk;
        let prefill_queue = self.prefill_queue.read();
        for request in prefill_queue.iter().take(hint.max_batch_size) {
            let tokens =
                self.prefill_budget_tokens(request, None, prefill_step_chunk, remaining_tokens);
            if tokens == 0 || tokens > remaining_tokens {
                return 0;
            }
            remaining_tokens -= tokens;
        }
        drop(prefill_queue);

        let mut limit = target
            .saturating_sub(self.active_count())
            .min(hint.max_batch_size);
        if limit == 0 || remaining_tokens == 0 {
            return 0;
        }
        let waiting = self.waiting_queue.read();
        let mut admitted_tokens = 0usize;
        let mut admitted = 0usize;
        for request in waiting.iter() {
            if request.prefix_rendezvous.held() {
                continue;
            }
            if admitted >= limit {
                break;
            }
            let available = remaining_tokens.saturating_sub(admitted_tokens);
            let tokens = self.prefill_budget_tokens(request, None, prefill_step_chunk, available);
            if tokens == 0 || tokens > available {
                break;
            }
            admitted_tokens += tokens;
            admitted += 1;
        }
        limit = limit.min(admitted);
        limit
    }
}
