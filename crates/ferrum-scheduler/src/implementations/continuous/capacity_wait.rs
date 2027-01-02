//! Evaluate active and passive waits against the observed capacity epochs.

use super::*;

impl ContinuousBatchScheduler {
    /// Returns an aggregate exact wait predicate only when every queued item is
    /// passively blocked. Runnable prefill/decode work and first-probe waiting
    /// work deliberately return `None` so the engine keeps driving iterations.
    pub fn passive_capacity_wait_condition(
        &self,
    ) -> Result<Option<ferrum_runtime::CapacityWaitCondition>> {
        let mut conditions = Vec::new();
        {
            let prefill = self.prefill_queue.read();
            for request in prefill.iter() {
                if Self::output_is_blocked(request) {
                    continue;
                }
                if request
                    .execution_readiness_block
                    .as_ref()
                    .is_some_and(|block| block.status() != EXECUTION_READINESS_CANCELLED)
                {
                    continue;
                }
                let Some(deferral) = request.execution_capacity_deferral.as_ref() else {
                    return Ok(None);
                };
                let Some(native) = deferral.as_native() else {
                    return Ok(None);
                };
                conditions.push(native.wait_condition().clone());
            }
        }
        {
            let decode = self.decode_queue.read();
            for request in decode.requests.values() {
                if Self::output_is_blocked(request) {
                    continue;
                }
                if request
                    .execution_readiness_block
                    .as_ref()
                    .is_some_and(|block| block.status() != EXECUTION_READINESS_CANCELLED)
                {
                    continue;
                }
                let Some(deferral) = request.execution_capacity_deferral.as_ref() else {
                    return Ok(None);
                };
                let Some(native) = deferral.as_native() else {
                    return Ok(None);
                };
                conditions.push(native.wait_condition().clone());
            }
        }
        let waiting_queue = self.waiting_queue.read();
        let pressure_hold_is_active = |request: &ContinuousBatchRequest| {
            self.pressure_active.load(Ordering::Acquire)
                && matches!(
                    self.pressure_coordinator
                        .lock()
                        .hold_status(&request.inner.request.id),
                    PressureHoldStatus::Held { .. }
                )
        };
        let waiting_count = waiting_queue
            .iter()
            .filter(|request| !pressure_hold_is_active(request))
            .count();
        let waiting = waiting_queue
            .passive_wait_condition_for(|request| !pressure_hold_is_active(request))
            .map_err(|error| FerrumError::scheduler(error.to_string()))?;
        drop(waiting_queue);
        if waiting_count > 0 && waiting.is_none() {
            return Ok(None);
        }
        if let Some(waiting) = waiting {
            conditions.push(waiting);
        }
        if conditions.is_empty() {
            return Ok(None);
        }

        let coordinator = conditions[0].coordinator_id();
        let mut observed_by_source = BTreeMap::new();
        for condition in conditions {
            if condition.coordinator_id() != coordinator {
                return Err(FerrumError::scheduler(
                    "passive capacity waits belong to different coordinators",
                ));
            }
            for observed in condition.observed() {
                observed_by_source
                    .entry(observed.source())
                    .and_modify(|epoch: &mut u64| *epoch = (*epoch).min(observed.epoch()))
                    .or_insert(observed.epoch());
            }
        }
        let observed = observed_by_source
            .into_iter()
            .map(|(source, epoch)| {
                ferrum_runtime::CapacityAvailabilityEpoch::new(source, epoch)
                    .map_err(|error| FerrumError::scheduler(error.to_string()))
            })
            .collect::<Result<Vec<_>>>()?;
        let condition = ferrum_runtime::CapacityWaitCondition::new(coordinator, observed)
            .map_err(|error| FerrumError::scheduler(error.to_string()))?;
        let pressure = self.pressure_coordinator.lock();
        let pressure_condition = condition.clone().into();
        if pressure.has_pending_release_for(&pressure_condition) {
            return Ok(None);
        }
        if pressure.all_blocked_without_release_for(&pressure_condition) {
            return Err(FerrumError::scheduler(
                "capacity pressure contract reached all blocked frontiers without a pending release",
            ));
        }
        Ok(Some(condition))
    }

    /// True only when every active frontier is parked behind an exact
    /// non-capacity readiness ticket. The engine may sleep on `work_notify` in
    /// this state because each pending ticket has a separately owned waiter.
    pub fn all_active_execution_readiness_blocked(&self) -> bool {
        let prefill = self.prefill_queue.read();
        let decode = self.decode_queue.read();
        let active = prefill.len() + decode.requests.len();
        active != 0
            && prefill
                .iter()
                .chain(decode.requests.values())
                .all(|request| {
                    Self::output_is_blocked(request)
                        || request
                            .execution_readiness_block
                            .as_ref()
                            .is_some_and(|block| {
                                matches!(
                                    block.status(),
                                    EXECUTION_READINESS_PENDING | EXECUTION_READINESS_FAILED
                                )
                            })
                })
    }

    /// All active work is parked on a confirmed-release notification or an
    /// independently observed readiness hold. The engine may wait on its work
    /// notification; an advanced release epoch makes this false until re-probe.
    pub fn all_active_allocator_capacity_blocked(&self) -> bool {
        let epoch = self.capacity_release_epoch.load(Ordering::Acquire);
        let prefill = self.prefill_queue.read();
        let decode = self.decode_queue.read();
        let pressure = self.pressure_coordinator.lock();
        let mut saw_allocator = false;
        let all_blocked = prefill
            .iter()
            .chain(decode.requests.values())
            .all(|request| {
                if Self::output_is_blocked(request) {
                    return true;
                }
                if let Some(ExecutionCapacityDeferral::Allocator {
                    domain,
                    release_epoch,
                }) = request.execution_capacity_deferral.as_ref()
                {
                    saw_allocator = true;
                    return *release_epoch == epoch
                        || pressure
                            .allocator_retry_owner(&request.inner.request.id, domain)
                            .is_some();
                }
                request
                    .execution_readiness_block
                    .as_ref()
                    .is_some_and(|block| {
                        matches!(
                            block.status(),
                            EXECUTION_READINESS_PENDING | EXECUTION_READINESS_FAILED
                        )
                    })
            });
        saw_allocator && all_blocked
    }

    /// Re-probe allocator waits when an external close can no longer prove a
    /// future release. Invalidating an observation neither releases capacity
    /// nor completes a pressure transaction. Exact pending release fences and
    /// held participants remain blocked until their existing owner settles.
    /// Returns whether an active wait was cleared and work should be notified.
    pub fn invalidate_allocator_capacity_waits(&self) -> bool {
        let mut prefill = self.prefill_queue.write();
        let mut decode = self.decode_queue.write();
        let pressure = self.pressure_coordinator.lock();
        let mut invalidated = false;
        for request in prefill.iter_mut().chain(decode.requests.values_mut()) {
            let Some(deferral @ ExecutionCapacityDeferral::Allocator { .. }) =
                request.execution_capacity_deferral.as_ref()
            else {
                continue;
            };
            if pressure.has_pending_release_for(&deferral.wait_condition())
                || deferral
                    .wait_condition()
                    .as_allocator()
                    .is_some_and(|(domain, _)| {
                        pressure
                            .allocator_retry_owner(&request.inner.request.id, domain)
                            .is_some()
                    })
                || matches!(
                    pressure.hold_status(&request.inner.request.id),
                    PressureHoldStatus::Held { .. }
                )
            {
                continue;
            }
            request.execution_capacity_deferral = None;
            invalidated = true;
        }
        invalidated
    }

    pub(super) fn execution_capacity_is_blocked(
        &self,
        req: &mut ContinuousBatchRequest,
        waiting_admission: &mut WaitingAdmissionMode<'_>,
        phase: ExecutionCapacityQueuePhase,
    ) -> Result<bool> {
        let Some(deferral) = req.execution_capacity_deferral.clone() else {
            return Ok(false);
        };
        let deferral = match deferral {
            ExecutionCapacityDeferral::Native(deferral) => deferral,
            ExecutionCapacityDeferral::Allocator {
                domain,
                release_epoch,
            } => {
                let current = self.capacity_release_epoch.load(Ordering::Acquire);
                if current < release_epoch {
                    return Err(FerrumError::scheduler(
                        "allocator release notification epoch regressed",
                    ));
                }
                if current != release_epoch {
                    let owner = self
                        .pressure_coordinator
                        .lock()
                        .allocator_retry_owner(&req.inner.request.id, &domain)
                        .cloned();
                    if let Some(owner) = owner {
                        waiting_admission.observe(
                            ExecutorAdmissionQueueObservation::AllocatorCapacityWaitingForOwner {
                                request_id: req.inner.request.id.clone(),
                                domain,
                                progress_owner_id: owner,
                                observed_release_epoch: release_epoch,
                                current_release_epoch: current,
                            },
                        );
                        // Keep the actual old observation. Owner progress can
                        // reopen this probe without another physical release.
                        return Ok(true);
                    }
                }
                let blocked = current == release_epoch;
                waiting_admission.observe(if blocked {
                    ExecutorAdmissionQueueObservation::AllocatorCapacitySkippedUnchanged {
                        request_id: req.inner.request.id.clone(),
                        domain,
                        observed_release_epoch: release_epoch,
                        current_release_epoch: current,
                    }
                } else {
                    ExecutorAdmissionQueueObservation::AllocatorCapacityResumed {
                        request_id: req.inner.request.id.clone(),
                        domain,
                        observed_release_epoch: release_epoch,
                        current_release_epoch: current,
                    }
                });
                if !blocked {
                    req.execution_capacity_deferral = None;
                }
                return Ok(blocked);
            }
        };
        let wake = waiting_admission.wake().ok_or_else(|| {
            FerrumError::scheduler(
                "typed execution capacity deferral reached a legacy scheduler tick",
            )
        })?;
        if deferral.observed().coordinator_id() != wake.epochs().coordinator_id()
            || deferral.wait_condition().coordinator_id().get()
                != wake.epochs().coordinator_id().get()
        {
            return Err(FerrumError::scheduler(
                "typed execution capacity deferral belongs to another coordinator",
            ));
        }
        let observed = deferral.observed();
        let current = wake.epochs();
        if current.release_epoch() < observed.release_epoch()
            || current.capacity_epoch() < observed.capacity_epoch()
            || current.policy_epoch() < observed.policy_epoch()
        {
            return Err(FerrumError::scheduler(
                "typed execution capacity audit epoch regressed",
            ));
        }
        let exact_source_changed = deferral
            .wait_condition()
            .changed_since(wake.availability())
            .map_err(|error| FerrumError::scheduler(error.to_string()))?;
        let policy_epoch_changed = current.policy_epoch() != observed.policy_epoch();
        let current_wait_sources = waiting_admission.observes().then(|| {
            deferral
                .wait_condition()
                .observed()
                .iter()
                .map(|observed| {
                    let index = wake
                        .availability()
                        .binary_search_by_key(&observed.source(), |entry| entry.source())
                        .expect("validated wait source remains available");
                    wake.availability()[index]
                })
                .collect::<Vec<_>>()
        });
        if !exact_source_changed && !policy_epoch_changed {
            if let Some(current_wait_sources) = current_wait_sources {
                let observation = match phase {
                    ExecutionCapacityQueuePhase::Prefill => {
                        ExecutorAdmissionQueueObservation::PrefillSkippedUnchanged {
                            request_id: req.inner.request.id.clone(),
                            deferral,
                            current,
                            current_wait_sources,
                        }
                    }
                    ExecutionCapacityQueuePhase::Decode => {
                        ExecutorAdmissionQueueObservation::DecodeSkippedUnchanged {
                            request_id: req.inner.request.id.clone(),
                            deferral,
                            current,
                            current_wait_sources,
                        }
                    }
                };
                waiting_admission.observe(observation);
            }
            return Ok(true);
        }
        if let Some(current_wait_sources) = current_wait_sources {
            let observation = match phase {
                ExecutionCapacityQueuePhase::Prefill => {
                    ExecutorAdmissionQueueObservation::PrefillResumed {
                        request_id: req.inner.request.id.clone(),
                        deferral,
                        current,
                        current_wait_sources,
                        exact_source_changed,
                        policy_epoch_changed,
                    }
                }
                ExecutionCapacityQueuePhase::Decode => {
                    ExecutorAdmissionQueueObservation::DecodeResumed {
                        request_id: req.inner.request.id.clone(),
                        deferral,
                        current,
                        current_wait_sources,
                        exact_source_changed,
                        policy_epoch_changed,
                    }
                }
            };
            waiting_admission.observe(observation);
        }
        req.execution_capacity_deferral = None;
        Ok(false)
    }
}
