//! Owned fixed-request lifecycle. Only explicit state initialization permits
//! execution; each step has fresh Host input evidence and ordinary retirement.
use super::*;

#[must_use = "fixed request state must be explicitly closed after its final step"]
pub struct TensorRequestSession<R: DeviceRuntime> {
    executor: PreparedTensorExecutor<R>,
    inputs: TensorRequestInputBinding<R>,
    target: TensorRequestStateTarget<R>,
    session: Option<Arc<SequenceSession<R>>>,
    run_id: RunId,
    request_id: RequestIdentity,
    failed: bool,
    executed: bool,
}

/// One independently admitted consumer of a producer's completed output.
/// The mutable borrow prevents reuse until its producer call has terminated.
pub struct TensorRequestInitialization<'a, R: DeviceRuntime> {
    pub request: &'a mut TensorRequestSession<R>,
    pub mappings: &'a [TensorRequestStateMapping],
}

impl<R: DeviceRuntime> fmt::Debug for TensorRequestSession<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TensorRequestSession")
            .field("request_id", &self.request_id)
            .field("failed", &self.failed)
            .field(
                "initialization_in_flight",
                &self.target.initialization_in_flight(),
            )
            .finish_non_exhaustive()
    }
}

impl<R: DeviceRuntime> PreparedTensorExecutor<R> {
    pub fn begin_request(
        &self,
        run_id: RunId,
        request_id: RequestIdentity,
        initial_inputs: Vec<ManagedHostTensor>,
    ) -> Result<TensorRequestSession<R>, TensorExecutionError<R>> {
        self.begin_fixed_request(run_id, request_id, Some(initial_inputs), false)
    }

    /// Admit the fixed compiled shape before any stream input has been read.
    pub fn begin_request_from_compiled_shape(
        &self,
        run_id: RunId,
        request_id: RequestIdentity,
    ) -> Result<TensorRequestSession<R>, TensorExecutionError<R>> {
        self.begin_fixed_request(run_id, request_id, None, false)
    }

    pub fn begin_partitioned_request(
        &self,
        run_id: RunId,
        request_id: RequestIdentity,
        initial_inputs: Vec<ManagedHostTensor>,
    ) -> Result<TensorRequestSession<R>, TensorExecutionError<R>> {
        self.begin_fixed_request(run_id, request_id, Some(initial_inputs), true)
    }

    pub fn begin_partitioned_request_from_compiled_shape(
        &self,
        run_id: RunId,
        request_id: RequestIdentity,
    ) -> Result<TensorRequestSession<R>, TensorExecutionError<R>> {
        self.begin_fixed_request(run_id, request_id, None, true)
    }

    fn begin_fixed_request(
        &self,
        run_id: RunId,
        request_id: RequestIdentity,
        initial_inputs: Option<Vec<ManagedHostTensor>>,
        partitioned: bool,
    ) -> Result<TensorRequestSession<R>, TensorExecutionError<R>> {
        let mut executor = Self::new(
            self.executable.clone(),
            self.providers.clone(),
            self.resources.clone(),
            self.host_account().clone(),
            self.config,
        )?;
        // A fixed request owns its executor clone. Preserve the admitted
        // output view even when the component is rebound for a later request.
        executor.set_output_host_account(self.output_host.clone())?;
        let inputs = executor.binding.request_input_binding()?;
        let work = match initial_inputs {
            Some(values) => inputs.admission_work(values)?,
            None => inputs.admission_from_compiled_shape()?,
        };
        let sequence = executor.admit_sequence(&work, run_id.clone(), request_id.clone())?;
        let session = sequence.open_session()?;
        let plan = executor.executable.execution_plan();
        let target = if partitioned {
            TensorRequestStateTarget::new_partitioned(plan, session.clone())?
        } else {
            TensorRequestStateTarget::new(plan, session.clone())?
        };
        Ok(TensorRequestSession {
            executor,
            inputs,
            target,
            session: Some(session),
            run_id,
            request_id,
            failed: false,
            executed: false,
        })
    }

    pub fn execute_initializing_request(
        &mut self,
        run_id: RunId,
        request_id: RequestIdentity,
        inputs: Vec<ManagedHostTensor>,
        destination: &mut TensorRequestSession<R>,
        mappings: &[TensorRequestStateMapping],
    ) -> Result<Vec<TensorExecutionOutput>, TensorExecutionError<R>> {
        self.execute_initializing_request_with_lane(
            run_id,
            request_id,
            inputs,
            destination,
            mappings,
            None,
        )
    }

    pub fn execute_initializing_request_on_actor(
        &mut self,
        actor: &mut TensorSerialActor<R>,
        run_id: RunId,
        request_id: RequestIdentity,
        inputs: Vec<ManagedHostTensor>,
        destination: &mut TensorRequestSession<R>,
        mappings: &[TensorRequestStateMapping],
    ) -> Result<Vec<TensorExecutionOutput>, TensorExecutionError<R>> {
        actor.execute(|lane| {
            self.execute_initializing_request_with_lane(
                run_id,
                request_id,
                inputs,
                destination,
                mappings,
                Some(lane),
            )
        })
    }

    fn execute_initializing_request_with_lane(
        &mut self,
        run_id: RunId,
        request_id: RequestIdentity,
        inputs: Vec<ManagedHostTensor>,
        destination: &mut TensorRequestSession<R>,
        mappings: &[TensorRequestStateMapping],
        lane: Option<&Arc<ExecutionLane<R>>>,
    ) -> Result<Vec<TensorExecutionOutput>, TensorExecutionError<R>> {
        self.execute_initializing_requests_with_lane(
            run_id,
            request_id,
            inputs,
            &mut [TensorRequestInitialization {
                request: destination,
                mappings,
            }],
            lane,
            None,
        )
    }

    pub fn execute_initializing_requests_on_actor(
        &mut self,
        actor: &mut TensorSerialActor<R>,
        run_id: RunId,
        request_id: RequestIdentity,
        inputs: Vec<ManagedHostTensor>,
        destinations: &mut [TensorRequestInitialization<'_, R>],
    ) -> Result<Vec<TensorExecutionOutput>, TensorExecutionError<R>> {
        actor.execute(|lane| {
            self.execute_initializing_requests_with_lane(
                run_id,
                request_id,
                inputs,
                destinations,
                Some(lane),
                None,
            )
        })
    }

    /// Write selected outputs into one existing Host allocation while publishing
    /// any device successors on the very same fence.
    pub fn execute_with_readback_target_on_actor(
        &mut self,
        actor: &mut TensorSerialActor<R>,
        run_id: RunId,
        request_id: RequestIdentity,
        inputs: Vec<ManagedHostTensor>,
        destinations: &mut [TensorRequestInitialization<'_, R>],
        target: TensorHostReadbackTarget<'_>,
    ) -> Result<Vec<TensorExecutionOutput>, TensorExecutionError<R>> {
        actor.execute(|lane| {
            self.execute_initializing_requests_with_lane(
                run_id,
                request_id,
                inputs,
                destinations,
                Some(lane),
                Some(target),
            )
        })
    }

    fn execute_initializing_requests_with_lane(
        &mut self,
        run_id: RunId,
        request_id: RequestIdentity,
        inputs: Vec<ManagedHostTensor>,
        destinations: &mut [TensorRequestInitialization<'_, R>],
        lane: Option<&Arc<ExecutionLane<R>>>,
        readback_target: Option<TensorHostReadbackTarget<'_>>,
    ) -> Result<Vec<TensorExecutionOutput>, TensorExecutionError<R>> {
        if (destinations.is_empty() && readback_target.is_none())
            || destinations
                .iter()
                .any(|d| d.request.failed || d.request.session.is_none())
        {
            return Err(invalid("cannot initialize a failed or closed tensor request").into());
        }
        let work = self.binding.bind_inputs(inputs)?;
        let targets = destinations
            .iter()
            .map(|d| (&d.request.target, d.mappings))
            .collect::<Vec<_>>();
        let result = self.execute_bound(
            run_id,
            request_id,
            work,
            None,
            (!targets.is_empty()).then_some(StatePublication::Initialize(&targets)),
            lane,
            readback_target,
        );
        if result.is_err() {
            for destination in destinations {
                destination.request.failed = true;
            }
        }
        result
    }
}

enum FrameOutput<'a, R: DeviceRuntime> {
    Host,
    Recurrent(&'a [TensorRequestStateMapping]),
    Successors(
        &'a [(
            &'a TensorRequestStateTarget<R>,
            &'a [TensorRequestStateMapping],
        )],
    ),
}

impl<R: DeviceRuntime> TensorRequestSession<R> {
    /// Consume diagnostics for the last completed step of this fixed request.
    pub fn take_execution_profile(&mut self) -> Option<TensorExecutionProfile> {
        self.executor.take_execution_profile()
    }

    pub fn set_output_host_account(
        &mut self,
        account: HostMemoryAccount,
    ) -> Result<(), TensorExecutionError<R>> {
        self.executor.set_output_host_account(account)
    }

    pub fn execute(
        &mut self,
        inputs: Vec<ManagedHostTensor>,
    ) -> Result<Vec<TensorExecutionOutput>, TensorExecutionError<R>> {
        self.execute_with_lane(inputs, None, FrameOutput::Host, None)
    }

    pub fn execute_on_actor(
        &mut self,
        actor: &mut TensorSerialActor<R>,
        inputs: Vec<ManagedHostTensor>,
    ) -> Result<Vec<TensorExecutionOutput>, TensorExecutionError<R>> {
        actor.execute(|lane| self.execute_with_lane(inputs, Some(lane), FrameOutput::Host, None))
    }

    /// Feed the complete set of recurrent outputs back into this request's
    /// device state. Only the remaining declared outputs cross to the Host.
    pub fn execute_recurrent_on_actor(
        &mut self,
        actor: &mut TensorSerialActor<R>,
        inputs: Vec<ManagedHostTensor>,
        mappings: &[TensorRequestStateMapping],
    ) -> Result<Vec<TensorExecutionOutput>, TensorExecutionError<R>> {
        actor.execute(|lane| {
            self.execute_with_lane(inputs, Some(lane), FrameOutput::Recurrent(mappings), None)
        })
    }

    /// Consume this request's ready state and publish its terminal tensors
    /// directly to a different fresh fixed request under the same actor fence.
    pub fn execute_initializing_request_on_actor(
        &mut self,
        actor: &mut TensorSerialActor<R>,
        inputs: Vec<ManagedHostTensor>,
        destination: &mut Self,
        mappings: &[TensorRequestStateMapping],
    ) -> Result<Vec<TensorExecutionOutput>, TensorExecutionError<R>> {
        if destination.failed || destination.session.is_none() {
            return Err(invalid("cannot initialize a failed or closed tensor request").into());
        }
        let result = actor.execute(|lane| {
            self.execute_with_lane(
                inputs,
                Some(lane),
                FrameOutput::Successors(&[(&destination.target, mappings)]),
                None,
            )
        });
        if result.is_err() {
            destination.failed = true;
        }
        result
    }

    /// Publish disjoint outputs of a stateful producer to multiple successors
    /// using one submission and completion fence.
    pub fn execute_initializing_requests_on_actor(
        &mut self,
        actor: &mut TensorSerialActor<R>,
        inputs: Vec<ManagedHostTensor>,
        destinations: &mut [TensorRequestInitialization<'_, R>],
    ) -> Result<Vec<TensorExecutionOutput>, TensorExecutionError<R>> {
        self.execute_destinations_on_actor(actor, inputs, destinations, None)
    }

    /// Write selected outputs of this fixed request into the caller's existing
    /// allocation and return only ordinary Host outputs. Device mappings retain
    /// their normal initialization and failure rules.
    pub fn execute_with_readback_target_on_actor(
        &mut self,
        actor: &mut TensorSerialActor<R>,
        inputs: Vec<ManagedHostTensor>,
        destinations: &mut [TensorRequestInitialization<'_, R>],
        target: TensorHostReadbackTarget<'_>,
    ) -> Result<Vec<TensorExecutionOutput>, TensorExecutionError<R>> {
        self.execute_destinations_on_actor(actor, inputs, destinations, Some(target))
    }

    fn execute_destinations_on_actor(
        &mut self,
        actor: &mut TensorSerialActor<R>,
        inputs: Vec<ManagedHostTensor>,
        destinations: &mut [TensorRequestInitialization<'_, R>],
        readback_target: Option<TensorHostReadbackTarget<'_>>,
    ) -> Result<Vec<TensorExecutionOutput>, TensorExecutionError<R>> {
        if (destinations.is_empty() && readback_target.is_none())
            || destinations
                .iter()
                .any(|d| d.request.failed || d.request.session.is_none())
        {
            return Err(invalid("expected live tensor request destinations").into());
        }
        let targets: Vec<_> = destinations
            .iter()
            .map(|d| (&d.request.target, d.mappings))
            .collect();
        let result = actor.execute(|lane| {
            let output = if targets.is_empty() {
                FrameOutput::Host
            } else {
                FrameOutput::Successors(&targets)
            };
            self.execute_with_lane(inputs, Some(lane), output, readback_target)
        });
        if result.is_err() {
            for dest in destinations {
                dest.request.failed = true;
            }
        }
        result
    }

    fn execute_with_lane(
        &mut self,
        inputs: Vec<ManagedHostTensor>,
        lane: Option<&Arc<ExecutionLane<R>>>,
        output: FrameOutput<'_, R>,
        readback_target: Option<TensorHostReadbackTarget<'_>>,
    ) -> Result<Vec<TensorExecutionOutput>, TensorExecutionError<R>> {
        if self.failed {
            return Err(invalid("failed fixed request cannot execute again").into());
        }
        self.target.ensure_ready()?;
        let work = self.inputs.bind_inputs(inputs)?;
        let session = self
            .session
            .as_ref()
            .ok_or_else(|| invalid("fixed request is closed"))?
            .clone();
        let publication = match output {
            FrameOutput::Host => None,
            FrameOutput::Recurrent(mappings) => {
                Some(StatePublication::Advance(&self.target, mappings))
            }
            FrameOutput::Successors(targets) => Some(StatePublication::Initialize(targets)),
        };
        let result = self.executor.execute_bound(
            self.run_id.clone(),
            self.request_id.clone(),
            work,
            Some(session),
            publication,
            lane,
            readback_target,
        );
        if result.is_err() {
            self.failed = true;
        } else {
            self.executed = true;
        }
        result
    }

    pub fn completion_reaper(&self) -> &Arc<CompletionReaper<R>> {
        self.executor.completion_reaper()
    }

    /// Require this call to perform the terminal transition.
    pub fn close(self) -> Result<(), TensorRequestCloseFailure<R>> {
        self.close_with_receipt(false).map(|_| ())
    }

    /// Return Core's exact terminal receipt, including an abort already made
    /// by this request's failing execution scope. Foreign or stale terminal
    /// evidence cannot retire the owner.
    pub fn close_or_confirm_abort(
        self,
    ) -> Result<SequenceSessionTerminalReceipt, TensorRequestCloseFailure<R>> {
        self.close_with_receipt(true)
    }

    /// Retire an interrupted request as aborted even if its last submitted
    /// frame finished successfully before the consumer cancelled publication.
    pub fn abort_or_confirm(
        mut self,
    ) -> Result<SequenceSessionTerminalReceipt, TensorRequestCloseFailure<R>> {
        self.failed = true;
        self.close_with_receipt(true)
    }

    fn close_with_receipt(
        mut self,
        allow_prior_abort: bool,
    ) -> Result<SequenceSessionTerminalReceipt, TensorRequestCloseFailure<R>> {
        let result = if self.target.initialization_in_flight() {
            Err(invalid(
                "fixed request initialization still owns a producer fence",
            ))
        } else if let Some(session) = &self.session {
            if self.failed || !self.executed || self.target.ensure_ready().is_err() {
                session.try_abort_if_quiescent().or_else(|error| {
                    if !allow_prior_abort {
                        return Err(error);
                    }
                    session
                        .confirmed_terminal_receipt()?
                        .filter(|receipt| {
                            receipt.disposition() == SequenceSessionTerminalDisposition::Aborted
                        })
                        .ok_or(error)
                })
            } else {
                session.try_complete()
            }
        } else {
            Err(invalid("fixed request has no live session to retire"))
        };
        match result {
            Ok(receipt) => {
                self.session.take();
                Ok(receipt)
            }
            Err(error) => Err(TensorRequestCloseFailure {
                error,
                request: self,
            }),
        }
    }
}

impl<R: DeviceRuntime> Drop for TensorRequestSession<R> {
    fn drop(&mut self) {
        if let Some(session) = self.session.take() {
            // Existing session/reaper ownership retains unknown device work.
            // A failed abort never grants an initialized-state success seal.
            let _ = session.request_cancel();
            let _ = session.try_abort_if_quiescent();
        }
    }
}

#[must_use = "failed close retains the exact request for recovery and retry"]
pub struct TensorRequestCloseFailure<R: DeviceRuntime> {
    error: VNextError,
    request: TensorRequestSession<R>,
}

impl<R: DeviceRuntime> TensorRequestCloseFailure<R> {
    pub fn error(&self) -> &VNextError {
        &self.error
    }
    pub fn request(&self) -> &TensorRequestSession<R> {
        &self.request
    }
    pub fn into_parts(self) -> (VNextError, TensorRequestSession<R>) {
        (self.error, self.request)
    }
}
impl<R: DeviceRuntime> fmt::Debug for TensorRequestCloseFailure<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TensorRequestCloseFailure")
            .field("error", &self.error)
            .field("request", &self.request)
            .finish()
    }
}
impl<R: DeviceRuntime> fmt::Display for TensorRequestCloseFailure<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "fixed request close failed: {}", self.error)
    }
}
impl<R: DeviceRuntime> std::error::Error for TensorRequestCloseFailure<R> {}
