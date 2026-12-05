//! Fixed request state initialized by a successful producer wave. Copies use
//! already admitted source/destination backing and the producer's one fence.
use super::*;
use crate::{
    CopyRegion, ProgramValueId, ResolvedStorageComponent, ResolvedTensorLayout, ResolvedTensorSpec,
    ResolvedValueRole, StateInitialization,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorRequestStateMapping {
    pub source_output: ProgramValueId,
    pub destination_state: ProgramValueId,
    pub selection: TensorOutputSelection,
}

/// A semantic selection from a contiguous completion output. It cannot name
/// native storage or extend the admitted producer's logical extent.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum TensorOutputSelection {
    #[default]
    Whole,
    LeadingAxis {
        start: u64,
        length: u64,
    },
}

impl TensorOutputSelection {
    fn resolve(
        self,
        tensor: &ResolvedTensorSpec,
        source: &ResolvedStorageComponent,
    ) -> Result<(ResolvedTensorSpec, ResolvedStorageComponent), VNextError> {
        if tensor.layout() != &ResolvedTensorLayout::Contiguous
            || source.length_bytes() != tensor.minimum_storage_bytes()?
            || source.element_type() != tensor.element_type()
        {
            return Err(invalid_resource(
                "state source is not an exact contiguous tensor",
            ));
        }
        let Self::LeadingAxis { start, length } = self else {
            return Ok((tensor.clone(), source.clone()));
        };
        let mut dimensions = tensor.dimensions().to_vec();
        let first = dimensions
            .first_mut()
            .ok_or_else(|| invalid_resource("state source has no leading axis"))?;
        if length == 0 || start.checked_add(length).is_none_or(|end| end > *first) {
            return Err(invalid_resource(
                "state source selection exceeds its leading axis",
            ));
        }
        let stride = source.length_bytes() / *first;
        *first = length;
        let offset = start
            .checked_mul(stride)
            .and_then(|offset| source.offset_bytes().checked_add(offset))
            .ok_or_else(|| invalid_resource("state source selection offset overflows"))?;
        let selected = ResolvedTensorSpec::new(
            dimensions,
            tensor.element_type(),
            ResolvedTensorLayout::Contiguous,
        )?;
        let storage = ResolvedStorageComponent::new(
            source.component_id().cloned(),
            source.resource_id().clone(),
            offset,
            selected.minimum_storage_bytes()?,
            source.element_type(),
        )?;
        Ok((selected, storage))
    }
}

#[derive(Clone)]
struct StatePort {
    index: usize,
    tensor: ResolvedTensorSpec,
    component: ResolvedStorageComponent,
}

const FRESH: u8 = 0;
const COPYING: u8 = 1;
const READY: u8 = 2;
const FAILED: u8 = 3;
const PARTIAL: u8 = 4;

struct Target<R: DeviceRuntime> {
    status: AtomicU8,
    published_ports: Option<Box<[AtomicBool]>>,
    ports: BTreeMap<ProgramValueId, StatePort>,
    session: Arc<SequenceSession<R>>,
}

/// No native addresses are exposed. This owns exactly one admitted request's
/// readonly fixed state; cloning physical storage or importing another plan's
/// allocation catalog is deliberately unsupported.
pub struct TensorRequestStateTarget<R: DeviceRuntime> {
    inner: Arc<Target<R>>,
}

impl<R: DeviceRuntime> TensorRequestStateTarget<R> {
    pub fn new(plan: &ExecutionPlan, session: Arc<SequenceSession<R>>) -> Result<Self, VNextError> {
        Self::create(plan, session, false)
    }

    /// Each declared port is written once by one admitted producer. Execution
    /// stays closed until a successful producer fence has covered every port.
    pub fn new_partitioned(
        plan: &ExecutionPlan,
        session: Arc<SequenceSession<R>>,
    ) -> Result<Self, VNextError> {
        Self::create(plan, session, true)
    }
    fn create(
        plan: &ExecutionPlan,
        session: Arc<SequenceSession<R>>,
        partitioned: bool,
    ) -> Result<Self, VNextError> {
        if !plan.payload().work_limits().is_tensor()
            || plan.payload().memory().maximum_active_sequences() != 1
            || session.resources().plan_evidence().plan_hash() != plan.plan_hash()
        {
            return Err(invalid_resource(
                "fixed request state differs from its admitted plan",
            ));
        }
        let mut ports = BTreeMap::<ProgramValueId, StatePort>::new();
        for node in plan.payload().nodes() {
            for binding in node
                .values()
                .iter()
                .filter(|v| v.usage() == BufferUsage::State)
            {
                let [component] = binding.storage().components() else {
                    return Err(invalid_resource(
                        "fixed request state requires one dense component",
                    ));
                };
                let descriptor = plan
                    .payload()
                    .memory()
                    .dynamic_descriptors()
                    .iter()
                    .find(|d| d.base_resource_id() == component.resource_id())
                    .ok_or_else(|| invalid_resource("request state descriptor is missing"))?;
                if binding.role() != ResolvedValueRole::Input
                    || binding.access() != TensorAccess::Read
                    || binding.tensor().layout() != &ResolvedTensorLayout::Contiguous
                    || descriptor.lifetime() != AllocationLifetime::Request
                    || descriptor.initialization() != StateInitialization::None
                    || !matches!(
                        descriptor.demand(),
                        crate::DynamicResourceDemand::Fixed { .. }
                    )
                    || component.offset_bytes() != 0
                    || component.length_bytes() != binding.tensor().minimum_storage_bytes()?
                {
                    return Err(invalid_resource("request initialization requires readonly contiguous fixed Request state with no implicit initializer"));
                }
                let port = StatePort {
                    index: 0,
                    tensor: binding.tensor().clone(),
                    component: component.clone(),
                };
                if let Some(prior) = ports.insert(binding.value_id().clone(), port.clone()) {
                    if prior.tensor != port.tensor || prior.component != port.component {
                        return Err(invalid_resource("request state has inconsistent bindings"));
                    }
                }
            }
        }
        if ports.is_empty() {
            return Err(invalid_resource(
                "persistent tensor request requires declared readonly state",
            ));
        }
        let published_ports = partitioned.then(|| {
            ports
                .values_mut()
                .enumerate()
                .map(|(index, port)| {
                    port.index = index;
                    AtomicBool::new(false)
                })
                .collect()
        });
        session
            .resources()
            .request_resources()
            .tensor_state_initialization_claimed
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| invalid_resource("request state already has an initialization owner"))?;
        Ok(Self {
            inner: Arc::new(Target {
                status: AtomicU8::new(FRESH),
                published_ports,
                ports,
                session,
            }),
        })
    }

    pub fn ensure_ready(&self) -> Result<(), VNextError> {
        if self.inner.status.load(Ordering::Acquire) != READY {
            return Err(invalid_resource(
                "fixed request state has not completed successful initialization",
            ));
        }
        Ok(())
    }

    pub fn initialization_in_flight(&self) -> bool {
        self.inner.status.load(Ordering::Acquire) == COPYING
    }
}

struct StateCopy {
    node_index: usize,
    source: ResolvedStorageComponent,
    destination: StatePort,
}

enum StatePublication<R: DeviceRuntime> {
    /// Cold handoff into a distinct idle request.
    Initialize(PreparedSequenceStateTransfer<R>),
    /// The current request's exclusive step already holds its frame and backing.
    AdvanceOwnFrame,
}

struct PreparedTargetInitialization<R: DeviceRuntime> {
    copies: Vec<StateCopy>,
    // Physical segment retentions defend against a backend forgetting to retain
    // its borrowed views; the wave itself holds this through fence retirement.
    retentions: Mutex<Vec<DeviceBufferRetention>>,
    publication: Option<StatePublication<R>>,
    target: Arc<Target<R>>,
    settled: AtomicBool,
}

impl<R: DeviceRuntime> Drop for PreparedTargetInitialization<R> {
    fn drop(&mut self) {
        if !self.settled.load(Ordering::Acquire) {
            self.target.status.store(FAILED, Ordering::Release);
        }
    }
}

pub(super) struct PreparedTensorRequestStateInitialization<R: DeviceRuntime> {
    targets: Vec<PreparedTargetInitialization<R>>,
}

impl<R: DeviceRuntime> PreparedStepSubmissionWave<R> {
    pub fn initialize_tensor_request_state(
        &mut self,
        source_plan: &ExecutionPlan,
        destination: &TensorRequestStateTarget<R>,
        mappings: &[TensorRequestStateMapping],
    ) -> Result<(), VNextError> {
        self.initialize_tensor_request_states(source_plan, &[(destination, mappings)])
    }

    /// One producer fence publishes every destination, including independent
    /// request slices of a joint result. Each destination retains its original
    /// request capacity and transfer hazard; no allocation authority is shared.
    pub fn initialize_tensor_request_states(
        &mut self,
        source_plan: &ExecutionPlan,
        destinations: &[(&TensorRequestStateTarget<R>, &[TensorRequestStateMapping])],
    ) -> Result<(), VNextError> {
        if self.tensor_state_initialization.is_some() || destinations.is_empty() {
            return Err(invalid_resource(
                "state initialization is empty or already prepared",
            ));
        }
        for (index, (destination, _)) in destinations.iter().enumerate() {
            if destinations[..index]
                .iter()
                .any(|(prior, _)| Arc::ptr_eq(&prior.inner, &destination.inner))
            {
                return Err(invalid_resource(
                    "state initialization repeats a destination",
                ));
            }
        }
        let targets = destinations
            .iter()
            .map(|(destination, mappings)| {
                self.prepare_tensor_request_state(source_plan, destination, mappings, false)
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.tensor_state_initialization =
            Some(PreparedTensorRequestStateInitialization { targets });
        Ok(())
    }

    /// Publish a recurrent step's terminal outputs into its own fixed request
    /// after the final graph command. That step's single fence governs both.
    pub fn advance_tensor_request_state(
        &mut self,
        source_plan: &ExecutionPlan,
        destination: &TensorRequestStateTarget<R>,
        mappings: &[TensorRequestStateMapping],
    ) -> Result<(), VNextError> {
        let owner = &destination.inner.session;
        let node = self
            .nodes()
            .first()
            .ok_or_else(|| invalid_resource("empty recurrent wave"))?;
        if node.participant_count() != 1
            || !node
                .participants()
                .any(|p| Arc::ptr_eq(p, owner.resources()))
            || node.participant_session_identities().next()
                != Some((owner.epoch(), owner.fingerprint()))
        {
            return Err(invalid_resource(
                "recurrent state requires the owning request's exclusive frame",
            ));
        }
        let target = self.prepare_tensor_request_state(source_plan, destination, mappings, true)?;
        self.tensor_state_initialization = Some(PreparedTensorRequestStateInitialization {
            targets: vec![target],
        });
        Ok(())
    }

    fn prepare_tensor_request_state(
        &self,
        source_plan: &ExecutionPlan,
        destination: &TensorRequestStateTarget<R>,
        mappings: &[TensorRequestStateMapping],
        advance: bool,
    ) -> Result<PreparedTargetInitialization<R>, VNextError> {
        let target = &destination.inner;
        let destination_runtime = &target
            .session
            .resources()
            .request_resources()
            .plan
            .resources
            .runtime;
        if self.tensor_state_initialization.is_some()
            || self.purpose() != SubmissionWavePurpose::FullPlan
            || !Arc::ptr_eq(self.runtime(), destination_runtime)
            || self.step_resources().plan_evidence().plan_hash() != source_plan.plan_hash()
            || ((advance || target.published_ports.is_none())
                && mappings.len() != target.ports.len())
            || mappings.is_empty()
        {
            return Err(invalid_resource(
                "request state copy requires complete ports, one source wave and the same runtime",
            ));
        }
        let ports = source_plan
            .payload()
            .tensor_ports()
            .ok_or_else(|| invalid_resource("producer has no tensor ports"))?;
        let mut destination_ids = BTreeSet::new();
        let mut copies = Vec::with_capacity(mappings.len());
        for mapping in mappings {
            if !destination_ids.insert(&mapping.destination_state) {
                return Err(invalid_resource(
                    "request state copy mappings are duplicated",
                ));
            }
            let output = ports
                .outputs()
                .iter()
                .find(|p| p.value_id() == &mapping.source_output)
                .ok_or_else(|| {
                    invalid_resource("state source is not a declared completion output")
                })?;
            let destination = target
                .ports
                .get(&mapping.destination_state)
                .ok_or_else(|| {
                    invalid_resource("state destination is not declared readonly Request state")
                })?;
            let node_index = self
                .nodes()
                .iter()
                .position(|n| n.node_id() == output.node_id())
                .ok_or_else(|| invalid_resource("state source producer is absent from wave"))?;
            let node = source_plan
                .payload()
                .nodes()
                .iter()
                .find(|n| n.id() == output.node_id())
                .ok_or_else(|| invalid_resource("state source producer is absent from plan"))?;
            let value = node
                .values()
                .iter()
                .find(|v| {
                    v.value_id() == output.value_id()
                        && v.role() == ResolvedValueRole::Output
                        && v.ordinal() == output.ordinal()
                })
                .ok_or_else(|| invalid_resource("state source output binding is missing"))?;
            let [source] = value.storage().components() else {
                return Err(invalid_resource(
                    "state source requires one dense physical component",
                ));
            };
            let (selected, source) = mapping.selection.resolve(output.tensor(), source)?;
            if selected != destination.tensor
                || source.length_bytes() != destination.component.length_bytes()
                || !source_plan
                    .payload()
                    .terminal_output_resources()
                    .contains(source.resource_id())
            {
                return Err(invalid_resource(
                    "state copy shape/dtype/layout or completion retention differs",
                ));
            }
            copies.push(StateCopy {
                node_index,
                source,
                destination: destination.clone(),
            });
        }
        let expected = match (advance, target.status.load(Ordering::Acquire)) {
            (true, READY) => READY,
            (false, FRESH) => FRESH,
            (false, PARTIAL) if target.published_ports.is_some() => PARTIAL,
            _ => {
                return Err(invalid_resource(
                    "request state is unavailable for this handoff",
                ))
            }
        };
        target
            .status
            .compare_exchange(expected, COPYING, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| invalid_resource("request state is unavailable for this handoff"))?;
        // COPYING excludes a second writer. Validate after claiming it so that
        // a concurrent producer cannot re-enter a later PARTIAL generation.
        if !advance
            && target.published_ports.as_ref().is_some_and(|published| {
                copies
                    .iter()
                    .any(|copy| published[copy.destination.index].load(Ordering::Acquire))
            })
        {
            target.status.store(expected, Ordering::Release);
            return Err(invalid_resource(
                "request state port was already initialized",
            ));
        }
        let publication = if advance {
            StatePublication::AdvanceOwnFrame
        } else {
            let reservation =
                target
                    .session
                    .resources()
                    .backing_generation()
                    .and_then(|generation| {
                        target.session.try_prepare_state_transfer(
                            SequenceStateTransferKind::RestoreWrite,
                            generation,
                        )
                    });
            match reservation {
                Ok(SequenceStateTransferPreparation::Prepared(guard)) => {
                    StatePublication::Initialize(guard)
                }
                _ => {
                    target.status.store(FAILED, Ordering::Release);
                    return Err(invalid_resource(
                        "request state initialization target is busy or stale",
                    ));
                }
            }
        };
        Ok(PreparedTargetInitialization {
            copies,
            retentions: Mutex::new(Vec::new()),
            publication: Some(publication),
            target: target.clone(),
            settled: AtomicBool::new(false),
        })
    }

    pub(crate) fn encode_tensor_state_initialization(
        &self,
        runtime: &R,
        commands: &mut DeviceCommandBatch<R::Command>,
    ) -> Result<(), VNextError> {
        let Some(init) = &self.tensor_state_initialization else {
            return Ok(());
        };
        for target in &init.targets {
            self.encode_tensor_state_target(runtime, commands, target)?;
        }
        Ok(())
    }

    fn encode_tensor_state_target(
        &self,
        runtime: &R,
        commands: &mut DeviceCommandBatch<R::Command>,
        init: &PreparedTargetInitialization<R>,
    ) -> Result<(), VNextError> {
        let mut retained = init
            .retentions
            .lock()
            .map_err(|_| invalid_resource("state copy retention lock poisoned"))?;
        for copy in &init.copies {
            let source = self.backing_view(copy.node_index, copy.source.resource_id())?;
            let destination = init
                .target
                .session
                .resources()
                .request_resources()
                .backing_view(copy.destination.component.resource_id())?;
            let [src] = source.segment_bindings() else {
                return Err(invalid_resource(
                    "fixed state copy source must be a contiguous admitted extent",
                ));
            };
            let [dst] = destination.segment_bindings() else {
                return Err(invalid_resource(
                    "fixed state copy destination must be a contiguous admitted extent",
                ));
            };
            let bytes = copy.source.length_bytes();
            let src_offset = src
                .segment()
                .offset_bytes()
                .checked_add(copy.source.offset_bytes())
                .ok_or_else(|| invalid_resource("state copy source offset overflow"))?;
            let dst_offset = dst
                .segment()
                .offset_bytes()
                .checked_add(copy.destination.component.offset_bytes())
                .ok_or_else(|| invalid_resource("state copy destination offset overflow"))?;
            if copy
                .source
                .offset_bytes()
                .checked_add(bytes)
                .is_none_or(|n| n > source.size_bytes())
                || copy
                    .destination
                    .component
                    .offset_bytes()
                    .checked_add(bytes)
                    .is_none_or(|n| n > destination.size_bytes())
                || runtime.buffer_descriptor(src.buffer()) != *src.descriptor()
                || runtime.buffer_descriptor(dst.buffer()) != *dst.descriptor()
                || source.element_type() != copy.destination.tensor.element_type()
                || destination.element_type() != copy.destination.tensor.element_type()
            {
                return Err(invalid_resource(
                    "state copy exceeds exact backing or descriptor changed",
                ));
            }
            let region = CopyRegion::new(src_offset, dst_offset, bytes)?;
            region.validate_bounds(src.descriptor(), dst.descriptor())?;
            retained.push(src.retention().clone());
            retained.push(dst.retention().clone());
            let command = runtime
                .encode_tensor_state_copy(crate::DeviceTensorStateCopy::new(
                    src.buffer(),
                    dst.buffer(),
                    region,
                    src.retention(),
                    dst.retention(),
                ))
                .map_err(|e| invalid_resource(format!("fixed state copy encode failed: {e}")))?;
            commands.push_result_binding(command);
        }
        Ok(())
    }

    pub(crate) fn finish_tensor_state_initialization(
        &mut self,
        success: bool,
    ) -> Result<(), VNextError> {
        let Some(init) = &mut self.tensor_state_initialization else {
            return Ok(());
        };
        for target in &mut init.targets {
            Self::finish_tensor_state_target(target, success)?;
        }
        Ok(())
    }

    fn finish_tensor_state_target(
        init: &mut PreparedTargetInitialization<R>,
        success: bool,
    ) -> Result<(), VNextError> {
        let publication = init
            .publication
            .take()
            .ok_or_else(|| invalid_resource("state initialization already settled"))?;
        if success {
            if let StatePublication::Initialize(guard) = publication {
                guard.finish_fixed_tensor_initialization()?;
            }
            let status = if let Some(published) = &init.target.published_ports {
                for copy in &init.copies {
                    published[copy.destination.index].store(true, Ordering::Relaxed);
                }
                if published.iter().all(|done| done.load(Ordering::Relaxed)) {
                    READY
                } else {
                    PARTIAL
                }
            } else {
                READY
            };
            init.target.status.store(status, Ordering::Release);
        } else {
            init.target.status.store(FAILED, Ordering::Release);
            drop(publication);
        }
        init.settled.store(true, Ordering::Release);
        Ok(())
    }
}
