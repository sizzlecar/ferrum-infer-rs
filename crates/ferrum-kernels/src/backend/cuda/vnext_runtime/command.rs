//! Keep command dependencies separate from the executable retained by graph replay.

use super::*;

pub(super) type EnqueueAction = Box<
    dyn Fn(
            &CudaStream,
            &CudaBlas,
            &[CudaBufferRegion],
            &[Box<[u8]>],
        ) -> Result<(), CudaDeviceRuntimeError>
        + Send
        + 'static,
>;

/// Actual work returned only after a conditional dependency has been queued.
/// The cold scan consists of a flag memset and a kernel; every consumer queues
/// one stream wait, including the first consumer that publishes the event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CudaDependencyWork {
    ScanAndWait,
    Wait,
    Batch {
        compute: u64,
        transfer: u64,
        waits: u64,
    },
}

impl CudaDependencyWork {
    pub(super) fn counts(self) -> (u64, u64, u64) {
        match self {
            Self::ScanAndWait => (1, 1, 1),
            Self::Wait => (0, 0, 1),
            Self::Batch {
                compute,
                transfer,
                waits,
            } => (compute, transfer, waits),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CudaEnqueuedWork {
    Static,
    Dependency(CudaDependencyWork),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CudaWorkDeclaration {
    Static,
    ConditionalDependency,
}

pub(super) type ObservedEnqueueAction = Box<
    dyn Fn(
            &CudaStream,
            &CudaBlas,
            &[CudaBufferRegion],
            &[Box<[u8]>],
        ) -> Result<CudaEnqueuedWork, CudaDeviceRuntimeError>
        + Send
        + 'static,
>;

pub(super) enum CudaEnqueueAction {
    Static(EnqueueAction),
    ConditionalDependency(ObservedEnqueueAction),
}

/// CUDA work captured by a reusable executable. Submission-scoped resource
/// dependencies must stay on `CudaDeviceCommand` so a cached executable never
/// retains request- or sequence-owned allocations.
pub(crate) struct CudaCommandExecutable {
    pub(super) regions: Vec<CudaBufferRegion>,
    pub(super) host_storage: Vec<Box<[u8]>>,
    // Only encode_upload grants this marker, after validating the typed copy.
    pub(super) host_upload_layout: Option<HostTransferLayout>,
    pub(super) work_declaration: CudaWorkDeclaration,
    pub(super) enqueue: Mutex<CudaEnqueueAction>,
    // Functions in enqueue drop before their separately admitted module quota.
    pub(super) _causal_modules: Option<Arc<CudaCausalProviderRetention>>,
}

impl CudaCommandExecutable {
    pub(super) fn static_work(
        regions: Vec<CudaBufferRegion>,
        host_storage: Vec<Box<[u8]>>,
        enqueue: EnqueueAction,
    ) -> Self {
        let causal_modules = causal_retention_for_regions(&regions);
        Self {
            regions,
            host_storage,
            host_upload_layout: None,
            work_declaration: CudaWorkDeclaration::Static,
            enqueue: Mutex::new(CudaEnqueueAction::Static(enqueue)),
            _causal_modules: causal_modules,
        }
    }
}

fn causal_retention_for_regions(
    regions: &[CudaBufferRegion],
) -> Option<Arc<CudaCausalProviderRetention>> {
    regions.iter().find_map(|region| {
        region
            ._allocation
            ._tensor_owner
            .as_ref()
            .and_then(|owner| owner.causal_retention())
    })
}

/// Encoded CUDA work. Buffer and host-transfer storage stays alive until the
/// returned fence reaches a terminal state.
pub struct CudaDeviceCommand {
    pub(super) completion_checks: Vec<Arc<CudaCompletionReadback>>,
    pub(super) runtime_instance: u64,
    pub(super) operation: &'static str,
    pub(super) batching_form: DeviceBatchingForm,
    pub(super) participant_start: u32,
    pub(super) participant_count: u32,
    pub(super) token_count: u64,
    pub(super) compute_dispatch_count: u64,
    pub(super) transfer_command_count: u64,
    pub(super) executable: Option<Arc<CudaCommandExecutable>>,
    pub(super) fence_dependencies: Vec<CudaBufferRegion>,
    // Submission-specific ownership must never enter a cached executable.
    pub(super) binding_owner_tables: Vec<Arc<CudaSegmentOwnerTable>>,
    pub(super) replay_key: Option<CudaCommandReplayKey>,
    pub(super) reusable_address_scope: Option<DeviceReusableAddressScope>,
    pub(super) replay_gap_reason: Option<DeviceReusableExecutionProgramGapReason>,
    pub(super) program_binding_patch: Option<CudaProgramBindingPatch>,
    pub(super) binding_program: Option<Arc<CudaBindingProgramProjection>>,
    pub(super) reusable_execution: Option<DeviceReusableExecutionInvocation>,
    pub(super) tensor_work: Option<DeviceCommandLogicalWork>,
    // Never copied into a cached executable. The original accounted owner is
    // retained by this submission, its fence, or its quarantine record.
    pub(super) tensor_transfer: Option<tensor_io::TensorTransfer>,
    // Pure provider descriptions, independent of replay keys and resource owners.
    pub(super) execution_facts: Option<Arc<[ProjectionInvocationTemplate]>>,
    pub(super) tensor_flight: Option<Arc<tensor_eager::TensorFlightRetention>>,
}

impl fmt::Debug for CudaDeviceCommand {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CudaDeviceCommand")
            .field("runtime_instance", &self.runtime_instance)
            .field("operation", &self.operation)
            .field("batching_form", &self.batching_form)
            .field("participant_start", &self.participant_start)
            .field("participant_count", &self.participant_count)
            .field("token_count", &self.token_count)
            .field("compute_dispatch_count", &self.compute_dispatch_count)
            .field("transfer_command_count", &self.transfer_command_count)
            .field(
                "captured_region_count",
                &self
                    .executable
                    .as_ref()
                    .map_or(0, |executable| executable.regions.len()),
            )
            .field(
                "captured_host_storage_count",
                &self
                    .executable
                    .as_ref()
                    .map_or(0, |executable| executable.host_storage.len()),
            )
            .field("fence_dependency_count", &self.fence_dependencies.len())
            .field("replayable", &self.replay_key.is_some())
            .field(
                "typed_program_binding_patch",
                &self.program_binding_patch.is_some(),
            )
            .field(
                "direct_reusable_execution",
                &self.reusable_execution.is_some(),
            )
            .finish_non_exhaustive()
    }
}

impl CudaDeviceCommand {
    pub(crate) fn with_execution_facts(
        mut self,
        facts: Arc<[ProjectionInvocationTemplate]>,
    ) -> Self {
        self.execution_facts = Some(facts);
        self
    }

    pub(crate) fn execution_facts(&self) -> Option<Arc<[ProjectionInvocationTemplate]>> {
        self.execution_facts.as_ref().map(Arc::clone)
    }

    pub(crate) fn with_numerical_status(
        mut self,
        source: CudaBufferRegion,
        offsets: Vec<u64>,
        failure_mask: u32,
        deferred: bool,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        if source.runtime_instance != self.runtime_instance
            || offsets.is_empty()
            || failure_mask == 0
            || offsets.iter().any(|offset| {
                offset % 4 != 0
                    || offset
                        .checked_add(4)
                        .is_none_or(|end| end > source.length_bytes)
            })
            || (deferred
                && self.program_binding_patch.as_ref().is_none_or(|patch| {
                    patch.destination.device_ptr != source.device_ptr
                        || patch.destination.length_bytes != source.length_bytes
                }))
        {
            return Err(CudaDeviceRuntimeError::contract(
                "numerical status differs from its owned CUDA binding",
            ));
        }
        let mut host =
            unsafe { source.context().alloc_pinned::<u32>(offsets.len()) }.map_err(|error| {
                CudaDeviceRuntimeError::driver("numerical status host allocation", error)
            })?;
        host.as_mut_slice()
            .map_err(|error| {
                CudaDeviceRuntimeError::driver("numerical status initialization", error)
            })?
            .fill(0);
        self.completion_checks
            .push(Arc::new(CudaCompletionReadback {
                source,
                offsets,
                failure_mask,
                deferred,
                host: Mutex::new(host),
            }));
        if !deferred {
            // The submission-specific host destination must not enter a cached
            // CUDA graph. Typed, non-aliasing binding checks keep replay enabled.
            self.replay_key = None;
            self.reusable_address_scope = None;
        }
        Ok(self)
    }

    /// Backend-local operation providers use this constructor after translating
    /// every logical invocation view into owned physical regions.
    pub(crate) fn operation(
        operation: &'static str,
        regions: Vec<CudaBufferRegion>,
        enqueue: impl Fn(&CudaStream, &[CudaBufferRegion]) -> Result<(), CudaDeviceRuntimeError>
            + Send
            + 'static,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::operation_inner(
            operation,
            regions,
            Vec::new(),
            None,
            move |stream, _blas, regions, _host_storage| enqueue(stream, regions),
        )
    }

    /// An eager retained-plan dependency whose cold scan is conditional on
    /// shared event publication. Its enqueue receipt, never the declaration,
    /// determines the physical work attributed to this submission.
    pub(crate) fn conditional_dependency(
        operation: DeviceNativeOperationId,
        regions: Vec<CudaBufferRegion>,
        enqueue: impl Fn(
                &CudaStream,
                &[CudaBufferRegion],
            ) -> Result<CudaDependencyWork, CudaDeviceRuntimeError>
            + Send
            + 'static,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        let runtime_instance = common_runtime_instance(&regions)?;
        let causal_modules = causal_retention_for_regions(&regions);
        Ok(Self {
            runtime_instance,
            operation: operation.as_str(),
            batching_form: DeviceBatchingForm::Scalar,
            participant_start: 0,
            participant_count: 0,
            token_count: 0,
            compute_dispatch_count: 0,
            transfer_command_count: 0,
            executable: Some(Arc::new(CudaCommandExecutable {
                regions,
                host_storage: Vec::new(),
                host_upload_layout: None,
                work_declaration: CudaWorkDeclaration::ConditionalDependency,
                enqueue: Mutex::new(CudaEnqueueAction::ConditionalDependency(Box::new(
                    move |stream, _blas, regions, _storage| {
                        enqueue(stream, regions).map(CudaEnqueuedWork::Dependency)
                    },
                ))),
                _causal_modules: causal_modules,
            })),
            fence_dependencies: Vec::new(),
            binding_owner_tables: Vec::new(),
            replay_key: None,
            reusable_address_scope: None,
            replay_gap_reason: None,
            binding_program: None,
            program_binding_patch: None,
            reusable_execution: None,
            tensor_work: None,
            tensor_transfer: None,
            tensor_flight: None,
            execution_facts: None,
            completion_checks: Vec::new(),
        })
    }

    pub(crate) fn replayable_operation(
        operation: &'static str,
        regions: Vec<CudaBufferRegion>,
        replay_key: CudaCommandReplayKey,
        enqueue: impl Fn(&CudaStream, &[CudaBufferRegion]) -> Result<(), CudaDeviceRuntimeError>
            + Send
            + 'static,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::operation_inner(
            operation,
            regions,
            Vec::new(),
            Some(replay_key),
            move |stream, _blas, regions, _host_storage| enqueue(stream, regions),
        )
    }

    pub(crate) fn operation_with_blas(
        operation: &'static str,
        regions: Vec<CudaBufferRegion>,
        enqueue: impl Fn(&CudaStream, &CudaBlas, &[CudaBufferRegion]) -> Result<(), CudaDeviceRuntimeError>
            + Send
            + 'static,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::operation_inner(
            operation,
            regions,
            Vec::new(),
            None,
            move |stream, blas, regions, _host_storage| enqueue(stream, blas, regions),
        )
    }

    /// Encodes eager work while retaining additional submission-scoped
    /// allocations through the completion fence. Fence dependencies are not
    /// executable inputs and never make the command replayable.
    pub(crate) fn operation_with_blas_and_fence_dependencies(
        operation: &'static str,
        regions: Vec<CudaBufferRegion>,
        fence_dependencies: Vec<CudaBufferRegion>,
        enqueue: impl Fn(&CudaStream, &CudaBlas, &[CudaBufferRegion]) -> Result<(), CudaDeviceRuntimeError>
            + Send
            + 'static,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::operation_inner(
            operation,
            regions,
            fence_dependencies,
            None,
            move |stream, blas, regions, _host_storage| enqueue(stream, blas, regions),
        )
    }

    pub(crate) fn replayable_operation_with_blas(
        operation: &'static str,
        regions: Vec<CudaBufferRegion>,
        replay_key: CudaCommandReplayKey,
        enqueue: impl Fn(&CudaStream, &CudaBlas, &[CudaBufferRegion]) -> Result<(), CudaDeviceRuntimeError>
            + Send
            + 'static,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::operation_inner(
            operation,
            regions,
            Vec::new(),
            Some(replay_key),
            move |stream, blas, regions, _host_storage| enqueue(stream, blas, regions),
        )
    }

    /// Encodes replayable work whose launch addresses are stable while keeping
    /// additional submission-scoped allocations alive through the completion
    /// fence. Fence dependencies do not participate in graph identity or scope.
    pub(crate) fn replayable_operation_with_blas_and_fence_dependencies(
        operation: &'static str,
        regions: Vec<CudaBufferRegion>,
        fence_dependencies: Vec<CudaBufferRegion>,
        replay_key: CudaCommandReplayKey,
        enqueue: impl Fn(&CudaStream, &CudaBlas, &[CudaBufferRegion]) -> Result<(), CudaDeviceRuntimeError>
            + Send
            + 'static,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::operation_inner(
            operation,
            regions,
            fence_dependencies,
            Some(replay_key),
            move |stream, blas, regions, _host_storage| enqueue(stream, blas, regions),
        )
    }

    pub(crate) fn operation_with_host_storage_and_blas(
        operation: &'static str,
        regions: Vec<CudaBufferRegion>,
        host_storage: Vec<Box<[u8]>>,
        enqueue: impl Fn(
                &CudaStream,
                &CudaBlas,
                &[CudaBufferRegion],
                &[Box<[u8]>],
            ) -> Result<(), CudaDeviceRuntimeError>
            + Send
            + 'static,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::operation_with_host_storage_and_blas_inner(
            operation,
            regions,
            host_storage,
            Vec::new(),
            None,
            enqueue,
        )
    }

    pub(crate) fn replayable_operation_with_host_storage_and_blas(
        operation: &'static str,
        regions: Vec<CudaBufferRegion>,
        host_storage: Vec<Box<[u8]>>,
        replay_key: CudaCommandReplayKey,
        enqueue: impl Fn(
                &CudaStream,
                &CudaBlas,
                &[CudaBufferRegion],
                &[Box<[u8]>],
            ) -> Result<(), CudaDeviceRuntimeError>
            + Send
            + 'static,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::operation_with_host_storage_and_blas_inner(
            operation,
            regions,
            host_storage,
            Vec::new(),
            Some(replay_key),
            enqueue,
        )
    }

    pub(crate) fn replayable_operation_with_host_storage_blas_and_fence_dependencies(
        operation: &'static str,
        regions: Vec<CudaBufferRegion>,
        host_storage: Vec<Box<[u8]>>,
        fence_dependencies: Vec<CudaBufferRegion>,
        replay_key: CudaCommandReplayKey,
        enqueue: impl Fn(
                &CudaStream,
                &CudaBlas,
                &[CudaBufferRegion],
                &[Box<[u8]>],
            ) -> Result<(), CudaDeviceRuntimeError>
            + Send
            + 'static,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::operation_with_host_storage_and_blas_inner(
            operation,
            regions,
            host_storage,
            fence_dependencies,
            Some(replay_key),
            enqueue,
        )
    }

    fn operation_with_host_storage_and_blas_inner(
        operation: &'static str,
        regions: Vec<CudaBufferRegion>,
        host_storage: Vec<Box<[u8]>>,
        fence_dependencies: Vec<CudaBufferRegion>,
        replay_key: Option<CudaCommandReplayKey>,
        enqueue: impl Fn(
                &CudaStream,
                &CudaBlas,
                &[CudaBufferRegion],
                &[Box<[u8]>],
            ) -> Result<(), CudaDeviceRuntimeError>
            + Send
            + 'static,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        let runtime_instance = common_runtime_instance(&regions)?;
        validate_fence_dependencies(runtime_instance, &fence_dependencies)?;
        if host_storage.iter().any(|storage| storage.is_empty()) {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA operation host storage contains an empty region",
            ));
        }
        let (replay_key, reusable_address_scope, replay_gap_reason) =
            bind_replay_contract(replay_key, operation, &regions, &host_storage);
        Ok(Self {
            runtime_instance,
            operation,
            batching_form: DeviceBatchingForm::Scalar,
            participant_start: 0,
            participant_count: 0,
            token_count: 0,
            compute_dispatch_count: 0,
            transfer_command_count: 0,
            executable: Some(Arc::new(CudaCommandExecutable::static_work(
                regions,
                host_storage,
                Box::new(enqueue),
            ))),
            fence_dependencies,
            binding_owner_tables: Vec::new(),
            replay_key,
            reusable_address_scope,
            replay_gap_reason,
            binding_program: None,
            program_binding_patch: None,
            reusable_execution: None,
            tensor_work: None,
            tensor_transfer: None,
            tensor_flight: None,
            execution_facts: None,
            completion_checks: Vec::new(),
        })
    }

    fn operation_inner(
        operation: &'static str,
        regions: Vec<CudaBufferRegion>,
        fence_dependencies: Vec<CudaBufferRegion>,
        replay_key: Option<CudaCommandReplayKey>,
        enqueue: impl Fn(
                &CudaStream,
                &CudaBlas,
                &[CudaBufferRegion],
                &[Box<[u8]>],
            ) -> Result<(), CudaDeviceRuntimeError>
            + Send
            + 'static,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        let runtime_instance = common_runtime_instance(&regions)?;
        validate_fence_dependencies(runtime_instance, &fence_dependencies)?;
        let host_storage = Vec::new();
        let (replay_key, reusable_address_scope, replay_gap_reason) =
            bind_replay_contract(replay_key, operation, &regions, &host_storage);
        Ok(Self {
            runtime_instance,
            operation,
            batching_form: DeviceBatchingForm::Scalar,
            participant_start: 0,
            participant_count: 0,
            token_count: 0,
            compute_dispatch_count: 0,
            transfer_command_count: 0,
            executable: Some(Arc::new(CudaCommandExecutable::static_work(
                regions,
                host_storage,
                Box::new(enqueue),
            ))),
            fence_dependencies,
            binding_owner_tables: Vec::new(),
            replay_key,
            reusable_address_scope,
            replay_gap_reason,
            binding_program: None,
            program_binding_patch: None,
            reusable_execution: None,
            tensor_work: None,
            tensor_transfer: None,
            tensor_flight: None,
            execution_facts: None,
            completion_checks: Vec::new(),
        })
    }

    pub(super) fn transfer(
        runtime_instance: u64,
        operation: &'static str,
        regions: Vec<CudaBufferRegion>,
        host_storage: Vec<Box<[u8]>>,
        enqueue: EnqueueAction,
    ) -> Self {
        let executable = Arc::new(CudaCommandExecutable::static_work(
            regions,
            host_storage,
            enqueue,
        ));
        Self {
            runtime_instance,
            operation,
            batching_form: DeviceBatchingForm::Scalar,
            participant_start: 0,
            participant_count: 0,
            token_count: 0,
            compute_dispatch_count: 0,
            transfer_command_count: 1,
            executable: Some(executable),
            fence_dependencies: Vec::new(),
            binding_owner_tables: Vec::new(),
            replay_key: None,
            reusable_address_scope: None,
            replay_gap_reason: None,
            binding_program: None,
            program_binding_patch: None,
            reusable_execution: None,
            tensor_work: None,
            tensor_transfer: None,
            tensor_flight: None,
            execution_facts: None,
            completion_checks: Vec::new(),
        }
    }

    pub(crate) fn with_work_attribution(
        mut self,
        batching_form: DeviceBatchingForm,
        participant_count: u32,
        token_count: u64,
        compute_dispatch_count: u64,
        transfer_command_count: u64,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        if self.tensor_work.is_some()
            || participant_count == 0
            || (compute_dispatch_count == 0 && transfer_command_count == 0)
        {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA operation attribution has no participants or native work",
            ));
        }
        self.batching_form = batching_form;
        self.participant_start = 0;
        self.participant_count = participant_count;
        self.token_count = token_count;
        self.compute_dispatch_count = compute_dispatch_count;
        self.transfer_command_count = transfer_command_count;
        Ok(self)
    }

    /// Eager fixed-tensor work; these counts are observations, not resource authority.
    pub(crate) fn with_tensor_work(
        mut self,
        element_count: u64,
        arithmetic_operations: u64,
        compute_dispatch_count: u64,
        transfer_command_count: u64,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        if self.participant_count != 0
            || self.token_count != 0
            || self.tensor_work.is_some()
            || self.replay_key.is_some()
            || self.reusable_address_scope.is_some()
            || self.reusable_execution.is_some()
            || self.work_declaration() != CudaWorkDeclaration::Static
            || (compute_dispatch_count == 0 && transfer_command_count == 0)
        {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA tensor work requires an unattributed eager command",
            ));
        }
        let work = DeviceCommandLogicalWork::tensor(element_count, arithmetic_operations)
            .map_err(|error| CudaDeviceRuntimeError::contract(error.to_string()))?;
        self.batching_form = work.batching_form();
        self.participant_start = work.participant_start();
        self.participant_count = work.participant_count();
        self.tensor_work = Some(work);
        self.compute_dispatch_count = compute_dispatch_count;
        self.transfer_command_count = transfer_command_count;
        Ok(self)
    }

    pub(super) fn with_initialization_native_work(
        mut self,
        compute_dispatch_count: u64,
        transfer_command_count: u64,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        if compute_dispatch_count == 0 || transfer_command_count == 0 {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA static transform attribution requires compute and transfer work",
            ));
        }
        self.compute_dispatch_count = compute_dispatch_count;
        self.transfer_command_count = transfer_command_count;
        Ok(self)
    }

    pub(super) fn bind_core_logical_work(
        mut self,
        logical_work: DeviceCommandLogicalWork,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        if self.participant_count != 0 || self.token_count != 0 || self.tensor_work.is_some() {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA core logical work cannot replace provider command attribution",
            ));
        }
        self.batching_form = logical_work.batching_form();
        self.participant_start = logical_work.participant_start();
        self.participant_count = logical_work.participant_count();
        match logical_work.token_count() {
            Some(tokens) => self.token_count = tokens,
            None => self.tensor_work = Some(logical_work),
        }
        Ok(self)
    }

    pub(super) fn reusable_execution(
        runtime_instance: u64,
        invocation: DeviceReusableExecutionInvocation,
    ) -> Self {
        let participant_count = invocation.participant_count();
        let token_count = invocation.token_count();
        let executable = Arc::new(CudaCommandExecutable::static_work(
            Vec::new(),
            Vec::new(),
            Box::new(|_, _, _, _| {
                Err(CudaDeviceRuntimeError::contract(
                    "direct reusable execution must be resolved by the owning stream cache",
                ))
            }),
        ));
        Self {
            runtime_instance,
            operation: "vnext_reusable_execution",
            batching_form: DeviceBatchingForm::ParticipantLoop,
            participant_start: 0,
            participant_count,
            token_count,
            compute_dispatch_count: 1,
            transfer_command_count: 0,
            executable: Some(executable),
            fence_dependencies: Vec::new(),
            binding_owner_tables: Vec::new(),
            replay_key: None,
            reusable_address_scope: None,
            replay_gap_reason: None,
            binding_program: None,
            program_binding_patch: None,
            reusable_execution: Some(invocation),
            tensor_work: None,
            tensor_transfer: None,
            tensor_flight: None,
            execution_facts: None,
            completion_checks: Vec::new(),
        }
    }

    pub(crate) fn enqueue(
        &self,
        stream: &CudaStream,
        blas: &CudaBlas,
    ) -> Result<CudaEnqueuedWork, CudaDeviceRuntimeError> {
        if let Some(upload) = &self.tensor_transfer {
            upload.enqueue(stream)?;
            return Ok(CudaEnqueuedWork::Static);
        }
        let executable = self.executable.as_ref().ok_or_else(|| {
            CudaDeviceRuntimeError::contract(
                "uncoalesced CUDA program binding patch cannot enqueue",
            )
        })?;
        let enqueue = executable
            .enqueue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let work = match &*enqueue {
            CudaEnqueueAction::Static(enqueue) => {
                enqueue(stream, blas, &executable.regions, &executable.host_storage)?;
                CudaEnqueuedWork::Static
            }
            CudaEnqueueAction::ConditionalDependency(enqueue) => {
                enqueue(stream, blas, &executable.regions, &executable.host_storage)?
            }
        };
        for check in self
            .completion_checks
            .iter()
            .filter(|check| !check.deferred)
        {
            check.enqueue(stream)?;
        }
        Ok(work)
    }

    pub(crate) const fn replay_key(&self) -> Option<CudaCommandReplayKey> {
        self.replay_key
    }

    pub(super) fn work_declaration(&self) -> CudaWorkDeclaration {
        self.executable
            .as_ref()
            .map_or(CudaWorkDeclaration::Static, |executable| {
                executable.work_declaration
            })
    }

    pub(super) fn interval_kind(&self, work: CudaEnqueuedWork) -> DeviceExecutionIntervalKind {
        match work {
            CudaEnqueuedWork::Dependency(CudaDependencyWork::ScanAndWait) => {
                DeviceExecutionIntervalKind::Compute
            }
            CudaEnqueuedWork::Dependency(CudaDependencyWork::Wait) => {
                DeviceExecutionIntervalKind::Dependency
            }
            CudaEnqueuedWork::Dependency(CudaDependencyWork::Batch { compute, .. }) => {
                if compute > 0 {
                    DeviceExecutionIntervalKind::Compute
                } else {
                    DeviceExecutionIntervalKind::Dependency
                }
            }
            CudaEnqueuedWork::Static if self.compute_dispatch_count > 0 => {
                DeviceExecutionIntervalKind::Compute
            }
            CudaEnqueuedWork::Static => DeviceExecutionIntervalKind::Transfer,
        }
    }

    pub(crate) fn reusable_execution_invocation(
        &self,
    ) -> Option<&DeviceReusableExecutionInvocation> {
        self.reusable_execution.as_ref()
    }

    pub(crate) fn replayed_logical_attribution(
        &self,
        logical_command_ordinal: u32,
        node_index: u32,
        reusable_graph_node_count: u32,
    ) -> Option<DeviceReplayedLogicalCommandAttribution> {
        DeviceReplayedLogicalCommandAttribution::new(
            logical_command_ordinal,
            node_index,
            DeviceNativeOperationId::new(self.operation)?,
            self.batching_form,
            self.participant_count,
            self.token_count,
            self.compute_dispatch_count,
            self.transfer_command_count,
            u64::from(reusable_graph_node_count),
        )
    }

    pub(crate) const fn reusable_address_scope(&self) -> Option<DeviceReusableAddressScope> {
        self.reusable_address_scope
    }

    pub(crate) const fn replay_gap_reason(
        &self,
    ) -> Option<DeviceReusableExecutionProgramGapReason> {
        self.replay_gap_reason
    }

    pub(crate) fn executable(&self) -> Arc<CudaCommandExecutable> {
        Arc::clone(
            self.executable
                .as_ref()
                .expect("replayable CUDA command owns an executable"),
        )
    }
}

fn bind_replay_contract(
    replay_key: Option<CudaCommandReplayKey>,
    operation: &'static str,
    regions: &[CudaBufferRegion],
    host_storage: &[Box<[u8]>],
) -> (
    Option<CudaCommandReplayKey>,
    Option<DeviceReusableAddressScope>,
    Option<DeviceReusableExecutionProgramGapReason>,
) {
    let Some(key) = replay_key else {
        return (
            None,
            None,
            Some(DeviceReusableExecutionProgramGapReason::ProviderReplayKeyMissing),
        );
    };
    let mut scope = DeviceReusableAddressScope::Plan;
    for region in regions {
        let Some(region_scope) = region.reusable_address_scope else {
            return (
                None,
                None,
                Some(DeviceReusableExecutionProgramGapReason::ReusableAddressScopeMissing),
            );
        };
        match region_scope {
            DeviceReusableAddressScope::Plan => {}
            DeviceReusableAddressScope::ExecutionLane(lane_id) => {
                match scope {
                    DeviceReusableAddressScope::Plan => {
                        scope = DeviceReusableAddressScope::ExecutionLane(lane_id);
                    }
                    DeviceReusableAddressScope::ExecutionLane(current) if current == lane_id => {}
                    DeviceReusableAddressScope::ExecutionLane(_) => return (
                        None,
                        None,
                        Some(DeviceReusableExecutionProgramGapReason::ReusableAddressScopeConflict),
                    ),
                }
            }
        }
    }
    (
        Some(
            key.bind_runtime_payload(
                operation,
                regions
                    .iter()
                    .map(|region| (region.device_ptr, region.length_bytes, region.element_type)),
                host_storage,
            ),
        ),
        Some(scope),
        None,
    )
}

fn common_runtime_instance(regions: &[CudaBufferRegion]) -> Result<u64, CudaDeviceRuntimeError> {
    let runtime_instance = regions
        .first()
        .map(|region| region.runtime_instance)
        .ok_or_else(|| CudaDeviceRuntimeError::contract("CUDA operation has no buffer regions"))?;
    if regions
        .iter()
        .any(|region| region.runtime_instance != runtime_instance)
    {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA operation mixes buffers from different runtime instances",
        ));
    }
    Ok(runtime_instance)
}

pub(super) fn validate_fence_dependencies(
    runtime_instance: u64,
    dependencies: &[CudaBufferRegion],
) -> Result<(), CudaDeviceRuntimeError> {
    if dependencies
        .iter()
        .any(|region| region.runtime_instance != runtime_instance)
    {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA operation retains fence dependencies from another runtime instance",
        ));
    }
    Ok(())
}
