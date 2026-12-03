//! Exact-shape tensor execution over the shared runtime authority.
//!
//! This synchronous first slice has one job per call, owned Host inputs and
//! outputs, and ordinary submission. It is not a token-generation driver or a
//! diffusion scheduler. Capacity deferrals return to the caller without waiting.

use std::{fmt, sync::Arc, time::Instant};

use ferrum_runtime::*;

mod admission;
mod dynamic_preparation;
pub use dynamic_preparation::TensorDynamicPreparationOutcome;
mod profile;
mod request;
mod serial_actor;
mod wave_identity;
pub use ferrum_runtime::TensorRequestStateMapping;
pub use profile::{TensorExecutionProfile, TensorHostWallTimings};
pub use request::{TensorRequestCloseFailure, TensorRequestInitialization, TensorRequestSession};
pub use serial_actor::{TensorSerialActor, TensorSerialActorStreamRequirements};
#[cfg(test)]
mod output_slices;

/// Issued on exactly one producer fence. An existing request advances its own
/// ready state, or initializes previously unexecuted independent consumers.
enum StatePublication<'a, R: DeviceRuntime> {
    Initialize(
        &'a [(
            &'a TensorRequestStateTarget<R>,
            &'a [TensorRequestStateMapping],
        )],
    ),
    Advance(
        &'a TensorRequestStateTarget<R>,
        &'a [TensorRequestStateMapping],
    ),
}
impl<R: DeviceRuntime> StatePublication<'_, R> {
    fn captures(&self, output: &ProgramValueId) -> bool {
        let mapped = |mappings: &[TensorRequestStateMapping]| {
            mappings.iter().any(|m| &m.source_output == output)
        };
        match self {
            Self::Initialize(targets) => targets.iter().any(|(_, mappings)| mapped(mappings)),
            Self::Advance(_, mappings) => mapped(mappings),
        }
    }
}

/// Bounds physical-backing maintenance, not logical capacity waiting.
#[derive(Debug, Clone, Copy)]
pub struct TensorExecutorConfig {
    pub maximum_backing_maintenance_passes: usize,
    /// Explicit diagnostic observation; default execution allocates no events.
    pub device_timing_mode: DeviceTimingMode,
}

impl TensorExecutorConfig {
    /// A serial actor retains its existing lane between blocking executions.
    pub const fn serial_actor_stream_requirements(self) -> TensorSerialActorStreamRequirements {
        TensorSerialActorStreamRequirements::new()
    }

    /// One lane spans submission, readback and retirement of a blocking call.
    /// Tensor batch dimensions do not create one lane per sample.
    pub const fn execution_stream_requirement(self) -> BlockingStreamRequirement {
        BlockingStreamRequirement::new(1)
    }

    /// Fixed request admission holds state backing, not a lane. Initialization
    /// copies run on the producing execution's lane; later steps each use the
    /// ordinary blocking execution requirement above.
    pub const fn request_state_stream_requirement(self) -> BlockingStreamRequirement {
        BlockingStreamRequirement::new(0)
    }
}

impl Default for TensorExecutorConfig {
    fn default() -> Self {
        Self {
            maximum_backing_maintenance_passes: 8,
            device_timing_mode: DeviceTimingMode::Off,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorAdmissionStage {
    Request,
    Step,
    Wave,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorAdmissionFailure {
    Deferred,
    Rejected,
    MaintenanceLimit,
    RequestState,
}

/// Indeterminate outcomes retain both their exact handle and reaper. Callers
/// may use the existing runtime recovery APIs; dropping an error never grants
/// permission to reuse memory that has not been proved quiescent.
#[derive(thiserror::Error)]
pub enum TensorExecutionError<R: DeviceRuntime> {
    #[error(transparent)]
    Runtime(#[from] VNextError),
    #[error(transparent)]
    Host(#[from] HostMemoryError),
    #[error("tensor lane creation failed: {0}")]
    Lane(ExecutionLaneCreationError<R::Error>),
    #[error("tensor {stage:?} admission {kind:?}: {reason}")]
    Admission {
        stage: TensorAdmissionStage,
        kind: TensorAdmissionFailure,
        reason: String,
    },
    #[error("tensor dispatch failed: {source}")]
    Dispatch {
        source: SubmissionWaveDispatchError<R>,
        retirement: TensorExecutionRetirement<R>,
        reaper: Arc<CompletionReaper<R>>,
    },
    #[error("tensor completion observation failed: {source}")]
    Completion {
        source: VNextError,
        completion: CompletionHandle<R>,
        retirement: TensorExecutionRetirement<R>,
        reaper: Arc<CompletionReaper<R>>,
    },
    #[error("tensor completion is not terminal: {observation:?}")]
    NonTerminal {
        observation: CompletionObservation,
        completion: CompletionHandle<R>,
        retirement: TensorExecutionRetirement<R>,
        reaper: Arc<CompletionReaper<R>>,
    },
    #[error("tensor operation failed after quiescence: {receipt:?}")]
    ExecutionFailed {
        receipt: OperationCompletionReceipt,
        retirement: TensorExecutionRetirement<R>,
    },
    #[error("tensor output readback failed after quiescent compute: {source}")]
    Readback {
        source: VNextError,
        receipt: OperationCompletionReceipt,
        retirement: TensorExecutionRetirement<R>,
    },
    #[error("tensor retirement failed: {source}")]
    Retirement {
        source: VNextError,
        retirement: TensorExecutionRetirement<R>,
    },
}

impl<R: DeviceRuntime> fmt::Debug for TensorExecutionError<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

/// One whole compiled Host output and its byte offset in an existing allocation.
pub struct TensorHostReadbackMapping {
    pub source_output: ProgramValueId,
    pub destination_offset_bytes: u64,
}

/// The exclusive request-owned allocation remains with its caller across a
/// blocking execution. Only a successful return authorizes using the new bytes.
pub struct TensorHostReadbackTarget<'a> {
    pub buffer: &'a mut ManagedHostBuffer,
    pub mappings: &'a [TensorHostReadbackMapping],
}

impl<'a> TensorHostReadbackTarget<'a> {
    fn bind(
        self,
        host: &HostMemoryAccount,
        outputs: &mut Vec<(CompiledTensorPort, CompletionReadbackRequest)>,
    ) -> Result<ManagedCompletionReadbackTarget<'a>, VNextError> {
        // The caller lends already charged storage. No reservation, charge
        // transfer or refund occurs here; a sibling request-phase grant keeps
        // its own physical charge, exactly as for a managed tensor input.
        if !host.owns_buffer(self.buffer) {
            return Err(invalid("readback target belongs to another Host account"));
        }
        let mut regions = Vec::with_capacity(self.mappings.len());
        for mapping in self.mappings {
            // Device-published ports were already removed; removing a mapped
            // port here also rejects duplicate sources before any submission.
            let index = outputs
                .iter()
                .position(|(port, _)| port.value_id() == &mapping.source_output)
                .ok_or_else(|| {
                    invalid("direct readback requires a distinct, unmapped compiled Host output")
                })?;
            let (_, request) = outputs.remove(index);
            regions.push((request, mapping.destination_offset_bytes));
        }
        ManagedCompletionReadbackTarget::new(self.buffer, regions)
    }
}

/// Compiled output (or an explicitly selected batch item) with an immutable,
/// accounted Host owner.
#[derive(Debug, Clone)]
pub struct TensorExecutionOutput {
    value_id: ProgramValueId,
    tensor: ResolvedTensorSpec,
    bytes: ManagedHostBytes,
}

impl TensorExecutionOutput {
    /// Consume this output and transfer its exact managed backing to the caller.
    pub fn into_bytes(self) -> ManagedHostBytes {
        self.bytes
    }
    pub fn value_id(&self) -> &ProgramValueId {
        &self.value_id
    }
    pub fn tensor(&self) -> &ResolvedTensorSpec {
        &self.tensor
    }
    pub fn bytes(&self) -> &ManagedHostBytes {
        &self.bytes
    }

    /// Select one item of a contiguous leading batch axis, retaining that axis
    /// with extent one. Every slice keeps the entire physical backing charged
    /// until its last owner drops; this neither copies nor reclassifies bytes.
    pub fn batch_item(&self, index: usize) -> Result<Self, VNextError> {
        if self.tensor.layout() != &ResolvedTensorLayout::Contiguous {
            return Err(invalid("batch slicing requires a contiguous output"));
        }
        let mut dimensions = self.tensor.dimensions().to_vec();
        let batch = dimensions
            .first_mut()
            .ok_or_else(|| invalid("output has no batch axis"))?;
        let count = usize::try_from(*batch).map_err(|_| invalid("batch exceeds address space"))?;
        if index >= count || self.bytes.len() % count != 0 {
            return Err(invalid(
                "batch item is out of bounds or has an invalid byte extent",
            ));
        }
        *batch = 1;
        let stride = self.bytes.len() / count;
        let start = index
            .checked_mul(stride)
            .ok_or_else(|| invalid("batch offset overflow"))?;
        let tensor = ResolvedTensorSpec::new(
            dimensions,
            self.tensor.element_type(),
            ResolvedTensorLayout::Contiguous,
        )?;
        let bytes = self
            .bytes
            .slice(start..start + stride)
            .map_err(|e| invalid(e.to_string()))?;
        Ok(Self {
            value_id: self.value_id.clone(),
            tensor,
            bytes,
        })
    }
}

pub struct PreparedTensorExecutor<R: DeviceRuntime> {
    executable: ExecutablePlan,
    providers: BoundOperationProviderSet<R>,
    resources: Arc<PlanRuntimeResources<R>>,
    binding: TensorExecutionBinding<R>,
    output_host: HostMemoryAccount,
    outputs: Vec<(CompiledTensorPort, CompletionReadbackRequest)>,
    reaper: Arc<CompletionReaper<R>>,
    config: TensorExecutorConfig,
    wave_identity: wave_identity::TensorWaveIdentityCache<R>,
    last_profile: Option<TensorExecutionProfile>,
}

impl<R: DeviceRuntime> PreparedTensorExecutor<R> {
    pub fn new(
        executable: ExecutablePlan,
        providers: BoundOperationProviderSet<R>,
        resources: Arc<PlanRuntimeResources<R>>,
        host: HostMemoryAccount,
        config: TensorExecutorConfig,
    ) -> Result<Self, TensorExecutionError<R>> {
        let plan = executable.execution_plan();
        let output_host = host.clone();
        let binding = resources.bind_tensor_execution(plan, host)?;
        if !binding.supports_managed_io() {
            return Err(invalid("backend does not support managed tensor transfers").into());
        }
        if plan.payload().nodes().is_empty()
            || providers.len() != plan.payload().nodes().len()
            || binding.ports().outputs().is_empty()
        {
            return Err(
                invalid("tensor executor needs complete providers and output ports").into(),
            );
        }
        let outputs = binding
            .ports()
            .outputs()
            .iter()
            .map(|port| {
                let node = plan
                    .payload()
                    .nodes()
                    .iter()
                    .find(|node| node.id() == port.node_id())
                    .ok_or_else(|| invalid("compiled tensor output node is missing"))?;
                let value = node
                    .values()
                    .iter()
                    .find(|value| {
                        value.value_id() == port.value_id()
                            && value.role() == ResolvedValueRole::Output
                            && value.ordinal() == port.ordinal()
                    })
                    .ok_or_else(|| invalid("compiled tensor output binding is missing"))?;
                let [component] = value.storage().components() else {
                    return Err(invalid(
                        "tensor output requires one contiguous physical component",
                    ));
                };
                if !plan
                    .payload()
                    .terminal_output_resources()
                    .contains(component.resource_id())
                    || value.tensor() != port.tensor()
                    || component.length_bytes() != port.tensor().minimum_storage_bytes()?
                {
                    return Err(invalid(
                        "tensor output must retain its exact storage through completion",
                    ));
                }
                let layout = HostTransferLayout::new(
                    port.tensor().element_type(),
                    port.tensor().minimum_storage_bytes()?
                        / port.tensor().element_type().size_bytes(),
                )?;
                Ok((
                    port.clone(),
                    CompletionReadbackRequest::new(
                        port.node_id().clone(),
                        0,
                        component.resource_id().clone(),
                        component.offset_bytes(),
                        layout,
                    )?,
                ))
            })
            .collect::<Result<Vec<_>, VNextError>>()?;
        Ok(Self {
            executable,
            providers,
            resources,
            binding,
            output_host,
            outputs,
            reaper: CompletionReaper::new(),
            config,
            wave_identity: wave_identity::TensorWaveIdentityCache::default(),
            last_profile: None,
        })
    }

    pub fn host_account(&self) -> &HostMemoryAccount {
        self.binding.host_account()
    }

    /// Select the Host view used to reserve completion readbacks. A scoped
    /// view may consume an already admitted output grant, but must belong to
    /// the original parent account. Input bindings retain their original
    /// account and provenance. Rebind the parent after an execution scope ends
    /// before reusing a resident executor for an independently admitted job.
    pub fn set_output_host_account(
        &mut self,
        account: HostMemoryAccount,
    ) -> Result<(), TensorExecutionError<R>> {
        if !self.host_account().same_parent(&account) {
            return Err(invalid("output Host account has a different parent").into());
        }
        self.output_host = account;
        Ok(())
    }

    /// The same runtime reaper remains available for pending/indeterminate work.
    pub fn completion_reaper(&self) -> &Arc<CompletionReaper<R>> {
        &self.reaper
    }

    pub fn take_execution_profile(&mut self) -> Option<TensorExecutionProfile> {
        self.last_profile.take()
    }

    pub fn execute(
        &mut self,
        run_id: RunId,
        request_id: RequestIdentity,
        inputs: Vec<ManagedHostTensor>,
    ) -> Result<Vec<TensorExecutionOutput>, TensorExecutionError<R>> {
        let work = self.binding.bind_inputs(inputs)?;
        self.execute_bound(run_id, request_id, work, None, None, None, None)
    }

    /// Execute through a scheduler-owned serial lane. Admission and completion
    /// retain the same exact plan, request, step and resource authorities.
    pub fn execute_on_actor(
        &mut self,
        actor: &mut TensorSerialActor<R>,
        run_id: RunId,
        request_id: RequestIdentity,
        inputs: Vec<ManagedHostTensor>,
    ) -> Result<Vec<TensorExecutionOutput>, TensorExecutionError<R>> {
        actor.execute(|lane| {
            let work = self.binding.bind_inputs(inputs)?;
            self.execute_bound(run_id, request_id, work, None, None, Some(lane), None)
        })
    }

    fn execute_bound(
        &mut self,
        run_id: RunId,
        request_id: RequestIdentity,
        work: ResourceWorkShape,
        request_session: Option<Arc<SequenceSession<R>>>,
        publication: Option<StatePublication<'_, R>>,
        execution_lane: Option<&Arc<ExecutionLane<R>>>,
        readback_target: Option<TensorHostReadbackTarget<'_>>,
    ) -> Result<Vec<TensorExecutionOutput>, TensorExecutionError<R>> {
        // Device timing is explicit and defaults to Off. Host tracing alone
        // does not enable events or alter the admission/retirement sequence.
        self.last_profile = None;
        let profile_enabled = self.config.device_timing_mode != DeviceTimingMode::Off;
        let trace_enabled = profile_enabled || tracing::enabled!(tracing::Level::DEBUG);
        let trace = tracing::debug_span!(
            "tensor_execution",
            run_id = %run_id,
            request_id = %request_id,
        );
        let _entered = trace.enter();
        let total_started = trace_enabled.then(Instant::now);
        let persistent_request = request_session.is_some();
        let mut outputs = self
            .outputs
            .iter()
            .filter(|(port, _)| {
                !publication
                    .as_ref()
                    .is_some_and(|p| p.captures(port.value_id()))
            })
            .cloned()
            .collect::<Vec<_>>();
        let direct = readback_target
            .map(|target| target.bind(self.host_account(), &mut outputs))
            .transpose()?;
        if outputs.is_empty() && direct.is_none() && publication.is_none() {
            return Err(
                invalid("tensor execution requires at least one Host completion output").into(),
            );
        }
        // Reserve every output atomically, before device admission or transfer
        // slots. Real buffers remain charged through returned clones/slices.
        let demand = outputs
            .iter()
            .map(|(_, request)| {
                let bytes = usize::try_from(request.output_layout().byte_len()?)
                    .map_err(|_| invalid("tensor output exceeds Host address space"))?;
                Ok((HostMemoryClass::Output, bytes))
            })
            .collect::<Result<Vec<_>, VNextError>>()?;
        let claims = if demand.is_empty() {
            Vec::new()
        } else {
            self.output_host.reserve_many(&demand)?
        };
        let readbacks = outputs
            .iter()
            .zip(claims)
            .map(|((_, request), claim)| Ok((request.clone(), claim.allocate_zeroed()?)))
            .collect::<Result<Vec<_>, HostMemoryError>>()?;
        let readback_prepare_us = host_wall_us(total_started);

        let sequence_started = trace_enabled.then(Instant::now);
        let session = match request_session {
            Some(session) => session,
            None => self
                .admit_sequence(&work, run_id, request_id)?
                .open_session()?,
        };
        let mut scope = TensorExecutionRetirement {
            step: None,
            session: Some(session),
        };
        let batch = ExecutionBatchParticipants::new(vec![scope.session()?.clone()])?;
        let sequence_admission_us = host_wall_us(sequence_started);
        let initial_admission_us = host_wall_us(total_started);
        let lane_started = trace_enabled.then(Instant::now);
        let lane = match execution_lane {
            Some(lane) => Arc::clone(lane),
            None => self
                .resources
                .create_execution_lane()
                .map_err(TensorExecutionError::Lane)?,
        };
        let lane_create_us = host_wall_us(lane_started);
        let admission_started = trace_enabled.then(Instant::now);
        let step = self.admit_step(&batch, &lane, &work)?;
        scope.step = Some(step.clone());
        let step_admission_us = host_wall_us(admission_started);
        let wave_started = trace_enabled.then(Instant::now);
        let mut wave = self.prepare_wave(&step)?;
        match publication {
            Some(StatePublication::Initialize(targets)) => {
                wave.initialize_tensor_request_states(self.executable.execution_plan(), targets)?
            }
            Some(StatePublication::Advance(target, mappings)) => wave
                .advance_tensor_request_state(self.executable.execution_plan(), target, mappings)?,
            None => {}
        }
        drop(step);
        let wave_prepare_us = host_wall_us(wave_started);
        let identity_started = trace_enabled.then(Instant::now);
        let active = TrustedActiveSequenceBinding::from_session(scope.session()?)?;
        // Admission above still proves the lane's exact runtime and physical
        // owners. Only the immutable node/provider identity is reused here;
        // each bind checks this wave's live request, work and frame authority.
        let topology = self.wave_identity.get_or_compile(&self.executable, &lane)?;
        let identity = OperationDispatch::bind_compiled_submission_wave_identity(
            topology,
            std::iter::once(&active),
            &wave,
            &lane,
        )?;
        let identity_bind_us = host_wall_us(identity_started);
        let uploads_started = trace_enabled.then(Instant::now);
        let uploads = self.binding.input_uploads(&work)?;
        let uploads_prepare_us = host_wall_us(uploads_started);
        let admission_wave_us =
            initial_admission_us.saturating_add(host_wall_us(admission_started));
        let encode_started = trace_enabled.then(Instant::now);
        let host_dispatch = profile::HostDispatchTiming::default();
        let dispatch = if tracing::enabled!(tracing::Level::DEBUG) {
            OperationDispatch::encode_and_submit_wave_with_inputs_and_timing(
                self.providers.providers(),
                &self.executable,
                &identity,
                std::iter::once(&active),
                self.config.device_timing_mode,
                &uploads,
                SubmissionExecutionPolicy::adaptive(),
                &host_dispatch,
                wave,
                &lane,
                &self.reaper,
            )
        } else {
            OperationDispatch::encode_and_submit_wave_with_inputs_and_timing(
                self.providers.providers(),
                &self.executable,
                &identity,
                std::iter::once(&active),
                self.config.device_timing_mode,
                &uploads,
                SubmissionExecutionPolicy::adaptive(),
                &profile::NoHostDispatchTiming,
                wave,
                &lane,
                &self.reaper,
            )
        };
        let encode_submit_us = host_wall_us(encode_started);
        if tracing::enabled!(tracing::Level::DEBUG) {
            host_dispatch.trace(dispatch.is_ok());
        }
        let handle = match dispatch {
            Ok(handle) => handle,
            Err(source) => {
                return Err(TensorExecutionError::Dispatch {
                    source,
                    retirement: scope,
                    reaper: self.reaper.clone(),
                })
            }
        };
        let (handle, submission_observation) = handle.into_parts();
        let wait_started = trace_enabled.then(Instant::now);
        let completion = if readbacks.is_empty() && direct.is_none() {
            // All outputs have explicit admitted Device destinations. The
            // ordinary terminal transition still publishes their states and
            // retires the producer; no dummy Host output or readback is needed.
            handle
                .wait()
                .map(|observation| (observation, Some(Ok(Vec::new()))))
        } else {
            handle
                .wait_with_managed_readback_target(readbacks, direct)
                .map(|observed| observed.into_parts())
        };
        let (observation, output) = match completion {
            Ok(observed) => observed,
            Err(source) => {
                return Err(TensorExecutionError::Completion {
                    source,
                    completion: handle,
                    retirement: scope,
                    reaper: self.reaper.clone(),
                })
            }
        };
        let receipt = match observation {
            CompletionObservation::Terminal(receipt) => receipt,
            observation => {
                return Err(TensorExecutionError::NonTerminal {
                    observation,
                    completion: handle,
                    retirement: scope,
                    reaper: self.reaper.clone(),
                })
            }
        };
        if !matches!(
            receipt.disposition(),
            OperationCompletionDisposition::Succeeded
        ) {
            return Err(TensorExecutionError::ExecutionFailed {
                receipt,
                retirement: scope,
            });
        }
        let bytes = match output
            .unwrap_or_else(|| Err(invalid("terminal tensor completion omitted readback")))
        {
            Ok(bytes) => bytes,
            Err(source) => {
                return Err(TensorExecutionError::Readback {
                    source,
                    receipt,
                    retirement: scope,
                })
            }
        };
        if bytes.len() != outputs.len() {
            return Err(TensorExecutionError::Readback {
                source: invalid("tensor output count differs from compiled ports"),
                receipt,
                retirement: scope,
            });
        }
        let wait_readback_us = host_wall_us(wait_started);
        let drop_started = trace_enabled.then(Instant::now);
        drop((handle, active, identity, uploads, batch, lane));
        // This drops execution owners, not a promise that all native owners
        // disappear here: the step may retain them until normal retirement.
        let drop_lane_us = host_wall_us(drop_started);
        let retire_started = trace_enabled.then(Instant::now);
        if let Err(source) = scope.finish_with_request(persistent_request) {
            return Err(TensorExecutionError::Retirement {
                source,
                retirement: scope,
            });
        }
        let retire_us = host_wall_us(retire_started);
        if profile_enabled {
            self.last_profile = Some(TensorExecutionProfile {
                attribution: submission_observation
                    .into_parts()
                    .1
                    .map(|attribution| {
                        attribution.bind_terminal_timing(receipt.submission_timing().clone())
                    })
                    .transpose()?,
                completion: receipt,
                host_wall_us: TensorHostWallTimings {
                    readback_prepare: readback_prepare_us,
                    sequence_admission: sequence_admission_us,
                    step_admission: step_admission_us,
                    wave_prepare: wave_prepare_us,
                    identity_bind: identity_bind_us,
                    uploads_prepare: uploads_prepare_us,
                    lane_create: lane_create_us,
                    encode_submit: encode_submit_us,
                    wait_readback: wait_readback_us,
                    drop_lane: drop_lane_us,
                    retire: retire_us,
                    total: host_wall_us(total_started),
                },
            });
        }
        if trace_enabled {
            tracing::debug!(
                admission_wave_us,
                readback_prepare_us,
                sequence_admission_us,
                step_admission_us,
                wave_prepare_us,
                identity_bind_us,
                uploads_prepare_us,
                lane_create_us,
                encode_submit_us,
                wait_readback_us,
                drop_lane_us,
                retire_us,
                total_host_us = host_wall_us(total_started),
                "tensor execution host timing through retirement"
            );
        }
        outputs
            .iter()
            .zip(bytes)
            .map(|((port, _), bytes)| {
                if bytes.len() as u64 != port.tensor().minimum_storage_bytes()?
                    || bytes.class() != HostMemoryClass::Output
                    || !self.host_account().owns(&bytes)
                {
                    return Err(
                        invalid("readback owner differs from admitted tensor output").into(),
                    );
                }
                Ok(TensorExecutionOutput {
                    value_id: port.value_id().clone(),
                    tensor: port.tensor().clone(),
                    bytes,
                })
            })
            .collect()
    }
}

fn host_wall_us(started: Option<Instant>) -> u64 {
    started.map_or(0, |started| {
        u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX)
    })
}

/// The exact step/session ownership of a failed or nonterminal job. After
/// recovering its completion through the runtime, call try_abort to retire it.
/// This supports safe cleanup, not resuming a failed job's output production.
pub struct TensorExecutionRetirement<R: DeviceRuntime> {
    step: Option<Arc<StepResourceLease<R>>>,
    session: Option<Arc<SequenceSession<R>>>,
}

impl<R: DeviceRuntime> TensorExecutionRetirement<R> {
    /// Failure retains the exact step and session so recovery can be retried.
    /// Success releases this owner's session and input evidence, even when the
    /// caller keeps the retirement value for diagnostics. Other owners, if
    /// any, continue to retain their own resource claims.
    /// No device wait or drain is performed by this method.
    pub fn try_abort(&mut self) -> Result<(), VNextError> {
        let Some(session) = self.session.as_ref() else {
            return Ok(());
        };
        if self.step.is_none() && session.try_abort_if_quiescent().is_ok() {
            self.session.take();
            return Ok(());
        }
        // A poisoned session rejects another cancellation request but can
        // still be terminally aborted after its flights become quiescent.
        // The guarded step/session transitions below decide whether cleanup
        // is legal; cancellation failure alone is not a quiescence failure.
        let _ = session.request_cancel();
        if let Some(step) = self.step.take() {
            if let Err(failure) = step.try_abort() {
                let error = invalid(format!(
                    "tensor abort cannot retire step: {}",
                    failure.error()
                ));
                self.step = Some(failure.into_step());
                return Err(error);
            }
        }
        session.try_abort()?;
        self.session.take();
        Ok(())
    }

    fn session(&self) -> Result<&Arc<SequenceSession<R>>, VNextError> {
        self.session
            .as_ref()
            .ok_or_else(|| invalid("tensor execution session has already retired"))
    }

    fn finish_with_request(&mut self, keep_request: bool) -> Result<(), VNextError> {
        let step = self
            .step
            .take()
            .ok_or_else(|| invalid("tensor execution has no step"))?;
        if let Err(failure) = step.try_retire_normal() {
            let error = invalid(format!(
                "tensor step retirement failed: {}",
                failure.error()
            ));
            self.step = Some(failure.into_step());
            return Err(error);
        }
        if !keep_request {
            self.session()?.try_complete()?;
        }
        self.session.take();
        Ok(())
    }
}

impl<R: DeviceRuntime> fmt::Debug for TensorExecutionRetirement<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TensorExecutionRetirement")
            .field("retains_step", &self.step.is_some())
            .field("finished", &self.session.is_none())
            .finish_non_exhaustive()
    }
}

impl<R: DeviceRuntime> Drop for TensorExecutionRetirement<R> {
    fn drop(&mut self) {
        // Runtime-owned references/fences retain any non-quiescent memory.
        // Dropping this owner can fail-close a job, never fabricate completion.
        let _ = self.try_abort();
    }
}

fn invalid(reason: impl Into<String>) -> VNextError {
    VNextError::InvalidExecutionPlan {
        reason: reason.into(),
    }
}
