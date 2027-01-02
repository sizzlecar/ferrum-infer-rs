//! Pause and resume active requests on execution, maintenance and output readiness.

use super::*;

impl ContinuousBatchScheduler {
    /// Suspend only the exact active frontiers blocked by a non-capacity
    /// execution dependency. The caller must already own a live waiter before
    /// installing this ticket and must drive the returned wake to one terminal
    /// state. Installation is all-or-nothing across the cohort.
    pub fn defer_for_execution_readiness(
        &self,
        request_ids: &[RequestId],
    ) -> Result<ExecutionReadinessDeferralReceipt> {
        let requested = request_ids.iter().collect::<HashSet<_>>();
        if request_ids.is_empty() || requested.len() != request_ids.len() {
            return Err(FerrumError::scheduler(
                "execution readiness deferral requires a non-empty unique cohort",
            ));
        }
        let ticket_value = self
            .next_execution_readiness_ticket
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |current| {
                current.checked_add(1)
            })
            .map_err(|_| FerrumError::scheduler("execution readiness ticket space exhausted"))?;
        let ticket_id = NonZeroU64::new(ticket_value)
            .ok_or_else(|| FerrumError::scheduler("execution readiness issued a zero ticket id"))?;
        let state = Arc::new(ExecutionReadinessState {
            status: AtomicU8::new(EXECUTION_READINESS_PENDING),
        });
        let block = ExecutionReadinessBlock {
            ticket_id,
            state: Arc::clone(&state),
        };

        let mut prefill = self.prefill_queue.write();
        let mut decode = self.decode_queue.write();
        let existing = prefill
            .iter()
            .chain(decode.requests.values())
            .find(|request| {
                requested.contains(&request.inner.request.id)
                    && request.execution_readiness_block.is_some()
            });
        if let Some(request) = existing {
            return Err(FerrumError::scheduler(format!(
                "request {} already owns an execution readiness ticket",
                request.inner.request.id
            )));
        }
        let mut installed = 0usize;
        for request in prefill.iter_mut().chain(decode.requests.values_mut()) {
            if requested.contains(&request.inner.request.id) {
                request.execution_readiness_block = Some(block.clone());
                installed += 1;
            }
        }
        if installed != request_ids.len() {
            Self::rollback_execution_readiness_install(&mut prefill, &mut decode, &block);
            return Err(FerrumError::scheduler(format!(
                "execution readiness retained {installed} of {} active frontiers",
                request_ids.len()
            )));
        }
        drop(decode);
        drop(prefill);
        self.execution_readiness_deferred_counter
            .fetch_add(installed as u64, Ordering::Relaxed);
        Ok(ExecutionReadinessDeferralReceipt {
            deferred_count: installed,
            wake: ExecutionReadinessWake { ticket_id, state },
        })
    }

    /// The engine serializes this installation with exact outer publication.
    /// The returned capability belongs to this queue entry, not its string id.
    pub fn pause_for_output(&self, request_id: &RequestId) -> Result<OutputReadinessWake> {
        let mut prefill = self.prefill_queue.write();
        let mut decode = self.decode_queue.write();
        let request = prefill
            .iter_mut()
            .chain(decode.requests.values_mut())
            .find(|request| &request.inner.request.id == request_id)
            .ok_or_else(|| FerrumError::scheduler("output pause has no active request"))?;
        if let Some(wake) = request.output_readiness.as_ref() {
            if !wake.0.load(Ordering::Acquire) {
                return Ok(wake.clone());
            }
        }
        let wake = OutputReadinessWake(Arc::new(std::sync::atomic::AtomicBool::new(false)));
        request.output_readiness = Some(wake.clone());
        Ok(wake)
    }

    pub(super) fn output_is_blocked(request: &ContinuousBatchRequest) -> bool {
        request
            .output_readiness
            .as_ref()
            .is_some_and(|wake| !wake.0.load(Ordering::Acquire))
    }

    fn rollback_execution_readiness_install(
        prefill: &mut VecDeque<ContinuousBatchRequest>,
        decode: &mut DecodeQueueState,
        block: &ExecutionReadinessBlock,
    ) {
        for request in prefill.iter_mut() {
            if request
                .execution_readiness_block
                .as_ref()
                .is_some_and(|installed| installed.matches(block))
            {
                request.execution_readiness_block = None;
            }
        }
        for request in decode.requests.values_mut() {
            if request
                .execution_readiness_block
                .as_ref()
                .is_some_and(|installed| installed.matches(block))
            {
                request.execution_readiness_block = None;
            }
        }
    }

    /// Yield active frontiers after the executor has committed its bounded
    /// backing-maintenance budget. One complete scheduler iteration must pass
    /// before these frontiers are eligible again, so peers retain fairness and
    /// a lone request cannot turn maintenance into a tight retry loop.
    pub fn defer_retry_after_execution_maintenance(
        &self,
        retry: &ExecutorExecutionMaintenanceRetry,
    ) -> Result<ExecutionMaintenanceRetryReceipt> {
        let progress = retry.progress();
        if progress.mutations().is_empty() {
            return Err(FerrumError::scheduler(
                "execution maintenance retry requires physical mutations",
            ));
        }
        self.defer_retry_after_execution_maintenance_epoch(
            retry.affected_request_ids(),
            progress.latest_capacity_epoch(),
        )
    }

    pub(super) fn defer_retry_after_execution_maintenance_epoch(
        &self,
        request_ids: &[RequestId],
        latest_capacity_epoch: u64,
    ) -> Result<ExecutionMaintenanceRetryReceipt> {
        if request_ids.is_empty() || latest_capacity_epoch == 0 {
            return Err(FerrumError::scheduler(
                "execution maintenance retry requires active requests and a physical mutation epoch",
            ));
        }
        let requested = request_ids.iter().cloned().collect::<HashSet<_>>();
        if requested.len() != request_ids.len() {
            return Err(FerrumError::scheduler(
                "execution maintenance retry contains duplicate request identities",
            ));
        }

        // Hold both active queues across validation and mutation. This makes
        // ticket installation all-or-nothing even if an index/queue invariant
        // has already been violated by another lifecycle transition.
        let mut prefill = self.prefill_queue.write();
        let mut decode = self.decode_queue.write();
        let request_index = self.request_index.read();
        let validate = |request: &ContinuousBatchRequest| -> Result<()> {
            if request.execution_capacity_deferral.is_some()
                || request.execution_maintenance_retry.is_some()
                || request
                    .last_execution_maintenance_capacity_epoch
                    .is_some_and(|epoch| epoch >= latest_capacity_epoch)
            {
                return Err(FerrumError::scheduler(
                    "execution maintenance retry reuses stale or concurrently blocked evidence",
                ));
            }
            Ok(())
        };
        for request_id in &requested {
            let prefill_matches = prefill
                .iter()
                .filter(|request| request.inner.request.id == *request_id)
                .count();
            let decode_request = decode.requests.get(request_id);
            let request = match request_index.get(request_id) {
                Some(RequestPhase::Prefilling)
                    if prefill_matches == 1 && decode_request.is_none() =>
                {
                    prefill
                        .iter()
                        .find(|request| request.inner.request.id == *request_id)
                        .expect("validated prefill frontier remains locked")
                }
                Some(RequestPhase::Decoding)
                    if prefill_matches == 0 && decode_request.is_some() =>
                {
                    decode_request.expect("validated decode frontier remains locked")
                }
                _ => {
                    return Err(FerrumError::scheduler(
                        "execution maintenance retry lost an exact active logical frontier",
                    ));
                }
            };
            validate(request)?;
        }

        // `current_iteration` points at the next scheduler iteration after the
        // batch that just yielded. Advancing once more skips exactly that next
        // iteration and makes the frontier eligible in the following one.
        let not_before_iteration = self
            .current_iteration
            .load(Ordering::Relaxed)
            .saturating_add(1);
        let ticket = ExecutionMaintenanceRetryTicket {
            not_before_iteration,
            latest_capacity_epoch,
        };
        let mut deferred_count = 0;
        for request in prefill.iter_mut() {
            if requested.contains(&request.inner.request.id) {
                request.execution_maintenance_retry = Some(ticket);
                request.last_execution_maintenance_capacity_epoch = Some(latest_capacity_epoch);
                deferred_count += 1;
            }
        }
        for request in decode.requests.values_mut() {
            if requested.contains(&request.inner.request.id) {
                request.execution_maintenance_retry = Some(ticket);
                request.last_execution_maintenance_capacity_epoch = Some(latest_capacity_epoch);
                deferred_count += 1;
            }
        }
        if deferred_count != request_ids.len() {
            return Err(FerrumError::scheduler(format!(
                "execution maintenance retry retained {deferred_count} of {} active frontiers",
                request_ids.len()
            )));
        }

        Ok(ExecutionMaintenanceRetryReceipt {
            deferred_count,
            not_before_iteration,
            latest_capacity_epoch,
        })
    }

    pub(super) fn execution_readiness_is_blocked(req: &mut ContinuousBatchRequest) -> bool {
        if Self::output_is_blocked(req) {
            return true;
        }
        req.output_readiness = None;
        let Some(block) = req.execution_readiness_block.as_ref() else {
            return false;
        };
        match block.status() {
            EXECUTION_READINESS_PENDING | EXECUTION_READINESS_FAILED => true,
            EXECUTION_READINESS_READY | EXECUTION_READINESS_CANCELLED => {
                req.execution_readiness_block = None;
                false
            }
            _ => true,
        }
    }

    pub(super) fn execution_maintenance_retry_is_blocked(
        req: &mut ContinuousBatchRequest,
        iteration: u64,
    ) -> Result<bool> {
        let Some(ticket) = req.execution_maintenance_retry else {
            return Ok(false);
        };
        if req.last_execution_maintenance_capacity_epoch != Some(ticket.latest_capacity_epoch) {
            return Err(FerrumError::scheduler(
                "execution maintenance retry ticket lost its mutation generation",
            ));
        }
        if iteration < ticket.not_before_iteration {
            return Ok(true);
        }
        req.execution_maintenance_retry = None;
        Ok(false)
    }
}
