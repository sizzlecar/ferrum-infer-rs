use super::*;
use crate::{
    BoundExecutionResourceMaintenance, CapacityAvailabilitySource, CopyRegion, DeferredAction,
    DefinitelyNotSubmitted, DeviceCapacityPressureScope, DeviceClass, DeviceCommandBatch,
    DeviceErrorReport, DeviceExecutionTiming, DeviceReusableExecutionPlan,
    DeviceReusableExecutionPreparation, DeviceReusableExecutionTrim, DeviceTerminal,
    DeviceTerminalReceipt, DeviceTimingMeasurement, DeviceTimingMode, DynamicResourceDemand,
    ExecutionResourceMaintenanceStage, FenceIndeterminate, FenceQuery, HostTransferLayout,
    ProgramValueId, ResolvedReusableExecutionBucket, ReusableExecutionBucketSpec,
    ReusableExecutionCapacity, ReusableExecutionCatalogLifetime, ReusableExecutionClassId,
    ReusableExecutionMemoryPlan, ReusablePoolWorkspaceBudget, StateId,
    TrustedActiveSequenceBinding, EXECUTION_RESOURCE_MAINTENANCE_EVENT_SCHEMA_VERSION,
};
use serde_json::{json, Value};
use std::error::Error;

#[path = "checkpoint/maintenance_tests.rs"]
mod checkpoint_maintenance_tests;

#[path = "capacity_pressure_tests.rs"]
mod capacity_pressure_tests;

#[path = "pool_resident_reclaim_tests.rs"]
mod pool_resident_reclaim_tests;

#[path = "reusable_pressure_tests.rs"]
mod reusable_pressure_tests;

#[path = "plan_fit_tests.rs"]
mod plan_fit_tests;

#[path = "submission_wave_projection_tests.rs"]
mod submission_wave_projection_tests;

#[path = "idle_dynamic_footprint_tests.rs"]
mod idle_dynamic_footprint_tests;

#[path = "operation_view_coverage_tests.rs"]
mod operation_view_coverage_tests;

#[path = "checkpoint/tests.rs"]
mod checkpoint_backing_tests;

#[path = "checkpoint/native_tests.rs"]
mod native_checkpoint_tests;

#[path = "backing_initialization/tests.rs"]
mod restore_initialization_tests;

#[path = "sequence/state_transfer/resource_tests.rs"]
mod sequence_state_transfer_tests;

#[path = "sequence/completed_boundary/tests.rs"]
mod completed_boundary_tests;

#[path = "segment_permit_tests.rs"]
mod segment_permit_tests;

#[path = "physical_binding_table_tests.rs"]
mod physical_binding_table_tests;

#[path = "resident_decode/tests.rs"]
mod resident_decode_tests;

#[path = "sequence/growth_tests.rs"]
mod sequence_growth_tests;

static NEXT_TEST_DEVICE: AtomicU64 = AtomicU64::new(1);
const DYNAMIC_POOL_CONCURRENT_WORKERS: usize = 1;
const MAX_DYNAMIC_POOL_TEST_WORKERS: usize = 2;
const _: () = assert!(
    DYNAMIC_POOL_CONCURRENT_WORKERS == 1
        && DYNAMIC_POOL_CONCURRENT_WORKERS <= MAX_DYNAMIC_POOL_TEST_WORKERS
);

#[derive(Debug)]
struct TestRuntimeError;

impl fmt::Display for TestRuntimeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("injected dynamic-pool allocation failure")
    }
}

impl Error for TestRuntimeError {}

struct TestBuffer {
    descriptor: BufferDescriptor,
    backend_alive: Weak<AtomicBool>,
    dropped_after_backend: Arc<AtomicBool>,
}

impl Drop for TestBuffer {
    fn drop(&mut self) {
        if self
            .backend_alive
            .upgrade()
            .is_none_or(|alive| !alive.load(Ordering::Acquire))
        {
            self.dropped_after_backend.store(true, Ordering::Release);
        }
    }
}

struct TestStream {
    drops: Arc<AtomicU64>,
}

impl Drop for TestStream {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::AcqRel);
    }
}

struct TestRuntime {
    descriptor: DeviceDescriptor,
    descriptor_queries: AtomicU64,
    descriptor_mismatch_buffer: std::sync::atomic::AtomicUsize,
    allocate_calls: AtomicU64,
    fail_on_call: AtomicU64,
    allocation_capacity_failure: AtomicBool,
    panic_on_call: AtomicU64,
    mismatch_on_call: AtomicU64,
    backend_alive: Arc<AtomicBool>,
    dropped_after_backend: Arc<AtomicBool>,
    synchronize_calls: AtomicU64,
    synchronize_failures: AtomicU64,
    stream_drops: Arc<AtomicU64>,
    allocation_rendezvous: Mutex<Option<(Arc<std::sync::Barrier>, Arc<std::sync::Barrier>)>>,
    close_returned_probe: Mutex<Option<Arc<AtomicBool>>>,
    observed_close_return_during_allocation: AtomicBool,
    reusable_resident_executables: AtomicU64,
    reusable_trim_calls: AtomicU64,
    reusable_catalog_lifetime: Mutex<ReusableExecutionCatalogLifetime>,
    reusable_trim_fails: AtomicBool,
    fence_behavior: AtomicU8,
    submit_behavior: AtomicU8,
    device_timing: Mutex<DeviceTimingMeasurement<DeviceExecutionTiming>>,
    timing_queries: AtomicU64,
    submitted_timing_modes: Mutex<Vec<DeviceTimingMode>>,
    encoded_copy_regions: Mutex<Vec<CopyRegion>>,
    physical_binding_tables_enabled: AtomicBool,
}

struct TestFence {
    timing_mode: DeviceTimingMode,
}

#[derive(Clone, Copy)]
enum TestSubmitBehavior {
    Submitted = 0,
    DefinitelyNotSubmitted = 1,
    PossiblySubmittedPanic = 2,
}

#[derive(Clone, Copy)]
enum TestFenceBehavior {
    Succeeded = 0,
    FailedButQuiescent = 1,
    Indeterminate = 2,
    Pending = 3,
}

impl Drop for TestRuntime {
    fn drop(&mut self) {
        self.backend_alive.store(false, Ordering::Release);
    }
}

impl TestRuntime {
    fn new(
        device_id: DeviceId,
        total_memory_bytes: u64,
        profiles: BTreeSet<DynamicStorageProfile>,
    ) -> Self {
        Self {
            descriptor: DeviceDescriptor {
                id: device_id,
                class: DeviceClass::Reference,
                ordinal: 0,
                total_memory_bytes,
                runtime_implementation_fingerprint: "d".repeat(64),
                capabilities: BTreeSet::new(),
                dynamic_storage_profiles: profiles,
            },
            descriptor_queries: AtomicU64::new(0),
            descriptor_mismatch_buffer: std::sync::atomic::AtomicUsize::new(0),
            allocate_calls: AtomicU64::new(0),
            fail_on_call: AtomicU64::new(0),
            allocation_capacity_failure: AtomicBool::new(false),
            panic_on_call: AtomicU64::new(0),
            mismatch_on_call: AtomicU64::new(0),
            backend_alive: Arc::new(AtomicBool::new(true)),
            dropped_after_backend: Arc::new(AtomicBool::new(false)),
            synchronize_calls: AtomicU64::new(0),
            synchronize_failures: AtomicU64::new(0),
            stream_drops: Arc::new(AtomicU64::new(0)),
            allocation_rendezvous: Mutex::new(None),
            close_returned_probe: Mutex::new(None),
            observed_close_return_during_allocation: AtomicBool::new(false),
            reusable_resident_executables: AtomicU64::new(0),
            reusable_trim_calls: AtomicU64::new(0),
            reusable_catalog_lifetime: Mutex::new(ReusableExecutionCatalogLifetime::StartupSealed),
            reusable_trim_fails: AtomicBool::new(false),
            fence_behavior: AtomicU8::new(TestFenceBehavior::Succeeded as u8),
            submit_behavior: AtomicU8::new(TestSubmitBehavior::Submitted as u8),
            device_timing: Mutex::new(DeviceTimingMeasurement::NotRequested),
            timing_queries: AtomicU64::new(0),
            submitted_timing_modes: Mutex::new(Vec::new()),
            encoded_copy_regions: Mutex::new(Vec::new()),
            physical_binding_tables_enabled: AtomicBool::new(false),
        }
    }

    fn set_fence_behavior(&self, behavior: TestFenceBehavior) {
        self.fence_behavior.store(behavior as u8, Ordering::Release);
    }

    fn terminal_receipt(
        &self,
        fence: &TestFence,
        terminal: DeviceTerminal<TestRuntimeError>,
    ) -> DeviceTerminalReceipt<TestRuntimeError> {
        if !fence.timing_mode.completion_enabled() {
            return DeviceTerminalReceipt::unprofiled(terminal);
        }
        self.timing_queries.fetch_add(1, Ordering::Relaxed);
        DeviceTerminalReceipt::profiled(terminal, *self.device_timing.lock().unwrap())
    }

    fn set_submit_behavior(&self, behavior: TestSubmitBehavior) {
        self.submit_behavior
            .store(behavior as u8, Ordering::Release);
    }

    fn fence_behavior(&self) -> TestFenceBehavior {
        match self.fence_behavior.load(Ordering::Acquire) {
            0 => TestFenceBehavior::Succeeded,
            1 => TestFenceBehavior::FailedButQuiescent,
            2 => TestFenceBehavior::Indeterminate,
            3 => TestFenceBehavior::Pending,
            _ => unreachable!("test fence behavior is set through its typed setter"),
        }
    }

    fn allocate_calls(&self) -> u64 {
        self.allocate_calls.load(Ordering::Acquire)
    }

    fn fail_on_call(&self, call: u64) {
        self.fail_on_call.store(call, Ordering::Release);
    }

    fn panic_on_call(&self, call: u64) {
        self.panic_on_call.store(call, Ordering::Release);
    }

    fn mismatch_on_call(&self, call: u64) {
        self.mismatch_on_call.store(call, Ordering::Release);
    }

    fn dropped_after_backend_probe(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.dropped_after_backend)
    }

    fn fail_synchronize(&self, failures: u64) {
        self.synchronize_failures.store(failures, Ordering::Release);
    }

    fn synchronize_calls(&self) -> u64 {
        self.synchronize_calls.load(Ordering::Acquire)
    }

    fn stream_drops(&self) -> u64 {
        self.stream_drops.load(Ordering::Acquire)
    }

    fn set_allocation_rendezvous(
        &self,
        entered: Arc<std::sync::Barrier>,
        close_attempting: Arc<std::sync::Barrier>,
    ) {
        *self.allocation_rendezvous.lock().unwrap() = Some((entered, close_attempting));
    }

    fn set_close_returned_probe(&self, probe: Arc<AtomicBool>) {
        *self.close_returned_probe.lock().unwrap() = Some(probe);
    }

    fn observed_close_return_during_allocation(&self) -> bool {
        self.observed_close_return_during_allocation
            .load(Ordering::Acquire)
    }

    fn set_reusable_resident_executables(&self, resident_executables: u64) {
        self.reusable_resident_executables
            .store(resident_executables, Ordering::Release);
    }

    fn reusable_trim_calls(&self) -> u64 {
        self.reusable_trim_calls.load(Ordering::Acquire)
    }

    fn set_reusable_catalog_lifetime(&self, lifetime: ReusableExecutionCatalogLifetime) {
        *self.reusable_catalog_lifetime.lock().unwrap() = lifetime;
    }
}

impl DeviceRuntime for TestRuntime {
    type Buffer = TestBuffer;
    type Stream = TestStream;
    type Command = ();
    type Fence = TestFence;
    type Error = TestRuntimeError;

    fn descriptor(&self) -> &DeviceDescriptor {
        &self.descriptor
    }

    fn attention_execution_policy(&self) -> ferrum_types::AttentionExecutionPolicy {
        ferrum_types::AttentionExecutionPolicy::Portable
    }

    fn allocate(&self, permit: DeviceAllocationPermit<'_>) -> Result<Self::Buffer, Self::Error> {
        let rendezvous = self.allocation_rendezvous.lock().unwrap().clone();
        if let Some((entered, close_attempting)) = rendezvous {
            entered.wait();
            close_attempting.wait();
            let probe = self.close_returned_probe.lock().unwrap().clone();
            for _ in 0..256 {
                std::thread::yield_now();
            }
            if probe.is_some_and(|probe| probe.load(Ordering::Acquire)) {
                self.observed_close_return_during_allocation
                    .store(true, Ordering::Release);
            }
        }
        let call = self.allocate_calls.fetch_add(1, Ordering::AcqRel) + 1;
        assert_ne!(
            self.panic_on_call.load(Ordering::Acquire),
            call,
            "injected dynamic-pool allocation panic"
        );
        if self.fail_on_call.load(Ordering::Acquire) == call {
            return Err(TestRuntimeError);
        }
        let request = permit.into_request();
        let mut descriptor = BufferDescriptor {
            resource_id: request.resource_id().clone(),
            size_bytes: request.size_bytes(),
            alignment_bytes: request.alignment_bytes(),
            usage: request.usage(),
            element_type: request.element_type(),
        };
        if self.mismatch_on_call.load(Ordering::Acquire) == call {
            descriptor.size_bytes += 1;
        }
        Ok(TestBuffer {
            descriptor,
            backend_alive: Arc::downgrade(&self.backend_alive),
            dropped_after_backend: Arc::clone(&self.dropped_after_backend),
        })
    }

    fn allocation_failure_kind(&self, _error: &Self::Error) -> crate::DeviceAllocationFailureKind {
        if self.allocation_capacity_failure.load(Ordering::Acquire) {
            crate::DeviceAllocationFailureKind::Capacity
        } else {
            crate::DeviceAllocationFailureKind::Unrecoverable
        }
    }

    fn buffer_descriptor(&self, buffer: &Self::Buffer) -> BufferDescriptor {
        self.descriptor_queries.fetch_add(1, Ordering::Relaxed);
        let mut descriptor = buffer.descriptor.clone();
        if self.descriptor_mismatch_buffer.load(Ordering::Relaxed)
            == buffer as *const TestBuffer as usize
        {
            descriptor.size_bytes += 1;
        }
        descriptor
    }

    fn immutable_buffer_metadata<'a>(
        &'a self,
        buffer: &'a Self::Buffer,
    ) -> Option<crate::ImmutableBufferMetadata<'a, Self>> {
        self.physical_binding_tables_enabled
            .load(Ordering::Relaxed)
            .then(|| crate::ImmutableBufferMetadata::declare(self, buffer, &buffer.descriptor))
    }

    fn compile_sequence_physical_bindings(
        &self,
        table: &crate::SequencePhysicalBindingTable<Self::Buffer>,
    ) -> Result<Option<Arc<dyn std::any::Any + Send + Sync>>, Self::Error> {
        if !self.physical_binding_tables_enabled.load(Ordering::Relaxed) {
            return Ok(None);
        }
        Ok(Some(Arc::new(
            physical_binding_table_tests::TestPhysicalBackend::new(table),
        )))
    }

    fn create_stream(&self) -> Result<Self::Stream, Self::Error> {
        Ok(TestStream {
            drops: Arc::clone(&self.stream_drops),
        })
    }

    fn stream_state(&self, _stream: &Self::Stream) -> StreamState {
        StreamState::Ready
    }

    fn encode_copy(
        &self,
        _source: &Self::Buffer,
        _destination: &Self::Buffer,
        region: CopyRegion,
    ) -> Result<Self::Command, Self::Error> {
        self.encoded_copy_regions.lock().unwrap().push(region);
        Ok(())
    }

    fn encode_upload(
        &self,
        _source: &[u8],
        _source_layout: HostTransferLayout,
        _destination: &Self::Buffer,
        _destination_offset_bytes: u64,
    ) -> Result<Self::Command, Self::Error> {
        Ok(())
    }

    fn encode_zero(
        &self,
        _destination: &Self::Buffer,
        _destination_offset_bytes: u64,
        _length_bytes: u64,
    ) -> Result<Self::Command, Self::Error> {
        Ok(())
    }

    fn submit(
        &self,
        _stream: &mut Self::Stream,
        commands: DeviceCommandBatch<Self::Command>,
    ) -> Result<Self::Fence, DefinitelyNotSubmitted<Self::Error>> {
        self.submitted_timing_modes
            .lock()
            .unwrap()
            .push(commands.timing_mode());
        match self.submit_behavior.load(Ordering::Acquire) {
            0 => Ok(TestFence {
                timing_mode: commands.timing_mode(),
            }),
            1 => Err(DefinitelyNotSubmitted::new(TestRuntimeError)),
            2 => panic!("injected native submit panic with unknown device visibility"),
            _ => unreachable!("test submit behavior is set through its typed setter"),
        }
    }

    fn query_fence(&self, fence: &Self::Fence) -> FenceQuery<Self::Error> {
        match self.fence_behavior() {
            TestFenceBehavior::Succeeded => {
                FenceQuery::Terminal(self.terminal_receipt(fence, DeviceTerminal::Succeeded))
            }
            TestFenceBehavior::FailedButQuiescent => FenceQuery::Terminal(
                self.terminal_receipt(fence, DeviceTerminal::FailedButQuiescent(TestRuntimeError)),
            ),
            TestFenceBehavior::Indeterminate => FenceQuery::Indeterminate(TestRuntimeError),
            TestFenceBehavior::Pending => FenceQuery::Pending,
        }
    }

    fn wait_fence(
        &self,
        fence: &Self::Fence,
    ) -> Result<DeviceTerminalReceipt<Self::Error>, FenceIndeterminate<Self::Error>> {
        match self.fence_behavior() {
            TestFenceBehavior::Succeeded => {
                Ok(self.terminal_receipt(fence, DeviceTerminal::Succeeded))
            }
            TestFenceBehavior::FailedButQuiescent => {
                Ok(self
                    .terminal_receipt(fence, DeviceTerminal::FailedButQuiescent(TestRuntimeError)))
            }
            TestFenceBehavior::Indeterminate | TestFenceBehavior::Pending => {
                Err(FenceIndeterminate::new(TestRuntimeError))
            }
        }
    }

    fn synchronize(&self, _stream: &mut Self::Stream) -> Result<(), Self::Error> {
        self.synchronize_calls.fetch_add(1, Ordering::AcqRel);
        if self
            .synchronize_failures
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |remaining| {
                remaining.checked_sub(1)
            })
            .is_ok()
        {
            Err(TestRuntimeError)
        } else {
            Ok(())
        }
    }

    fn reusable_executable_preparation(
        &self,
        _stream: &Self::Stream,
    ) -> Result<DeviceReusableExecutionPreparation, Self::Error> {
        let resident_executables = self.reusable_resident_executables.load(Ordering::Acquire);
        if resident_executables == 0 {
            return Ok(DeviceReusableExecutionPreparation::unsupported());
        }
        let resident_executables = usize::try_from(resident_executables).unwrap();
        let plan = match *self.reusable_catalog_lifetime.lock().unwrap() {
            ReusableExecutionCatalogLifetime::StartupSealed => {
                DeviceReusableExecutionPlan::new(resident_executables)
            }
            ReusableExecutionCatalogLifetime::OnDemandBounded => {
                DeviceReusableExecutionPlan::on_demand(resident_executables)
            }
        }
        .unwrap();
        Ok(DeviceReusableExecutionPreparation::ready(
            plan,
            resident_executables,
            0,
            resident_executables as u64,
            resident_executables as u64,
            0,
        )
        .unwrap())
    }

    fn trim_reusable_executables(
        &self,
        _stream: &mut Self::Stream,
    ) -> Result<DeviceReusableExecutionTrim, Self::Error> {
        self.reusable_trim_calls.fetch_add(1, Ordering::AcqRel);
        if self.reusable_trim_fails.load(Ordering::Acquire) {
            return Err(TestRuntimeError);
        }
        let released_executables = self.reusable_resident_executables.swap(0, Ordering::AcqRel);
        Ok(DeviceReusableExecutionTrim::new(
            usize::try_from(released_executables).unwrap(),
            0,
        ))
    }

    fn readback(
        &self,
        _stream: &mut Self::Stream,
        _source: &Self::Buffer,
        _region: CopyRegion,
        _output_layout: HostTransferLayout,
    ) -> Result<Vec<u8>, Self::Error> {
        Ok(Vec::new())
    }

    fn describe_error(&self, _error: &Self::Error) -> Result<DeviceErrorReport, VNextError> {
        DeviceErrorReport::new("dynamic_pool_test", "injected failure", true)
    }
}

#[derive(Clone, Copy)]
enum TestDemand {
    Fixed,
    Tokens,
}

#[derive(Clone)]
struct PoolCatalog {
    pools: Vec<DynamicBackingPoolSpec>,
    descriptors: Vec<DynamicResourceDescriptor>,
    pool_id: DynamicBackingPoolId,
    profile: DynamicStorageProfile,
}

fn canonical_json(value: Value) -> Value {
    match value {
        Value::Array(values) => Value::Array(values.into_iter().map(canonical_json).collect()),
        Value::Object(values) => Value::Object(
            values
                .into_iter()
                .map(|(key, value)| (key, canonical_json(value)))
                .collect::<BTreeMap<_, _>>()
                .into_iter()
                .collect(),
        ),
        scalar => scalar,
    }
}

fn pool_catalog(
    profile: DynamicStorageProfile,
    lifetime: AllocationLifetime,
    layout_digit: char,
    resource_count: usize,
    maximum_resident_bytes: u64,
    demand: TestDemand,
) -> PoolCatalog {
    pool_catalog_with_options(
        profile,
        lifetime,
        layout_digit,
        resource_count,
        maximum_resident_bytes,
        demand,
        "state",
        false,
        StateInitialization::None,
    )
}

#[allow(clippy::too_many_arguments)]
fn pool_catalog_with_options(
    profile: DynamicStorageProfile,
    lifetime: AllocationLifetime,
    layout_digit: char,
    resource_count: usize,
    maximum_resident_bytes: u64,
    demand: TestDemand,
    usage: &str,
    share_step_slot: bool,
    initialization: StateInitialization,
) -> PoolCatalog {
    assert!(!share_step_slot || lifetime == AllocationLifetime::Step && resource_count > 1);
    let layout_fingerprint = layout_digit.to_string().repeat(64);
    let compatibility = json!({
        "version": {"major": 1, "minor": 0},
        "profile": profile,
        "usage": usage,
        "element_type": "u8",
        "logical_layout_fingerprint": layout_fingerprint,
        "alignment_bytes": 16
    });
    let compatibility_bytes = serde_json::to_vec(&canonical_json(compatibility.clone())).unwrap();
    let pool_id_text = format!(
        "dynamic-pool/sha256/{:x}",
        Sha256::digest(compatibility_bytes)
    );
    let pool_id: DynamicBackingPoolId = serde_json::from_value(json!(pool_id_text)).unwrap();
    let mut descriptors = Vec::new();
    let mut resource_ids = Vec::new();
    for index in 0..resource_count {
        let resource_id = format!("resource/dynamic-{layout_digit}-{index:02}");
        resource_ids.push(ResourceId::new(resource_id.clone()).unwrap());
        let demand = match demand {
            TestDemand::Fixed => json!({"fixed": {"bytes": 64}}),
            TestDemand::Tokens => {
                json!({"tokens": {"bytes_per_token": 64, "maximum_tokens": 4}})
            }
        };
        descriptors.push(
            serde_json::from_value(json!({
                "base_resource_id": resource_id,
                "demand": demand,
                "alignment_bytes": 16,
                "usage": usage,
                "element_type": "u8",
                "lifetime": match lifetime {
                    AllocationLifetime::Request => "request",
                    AllocationLifetime::Sequence => "sequence",
                    AllocationLifetime::Step => "step",
                    _ => panic!("test pool supports request/sequence/step lifetimes"),
                },
                "kind": "value",
                "storage": {
                    "profile": profile,
                    "logical_layout_fingerprint": layout_fingerprint
                },
                "pool_id": pool_id_text,
                "initialization": initialization,
                "theoretical_maximum_instances": 64
            }))
            .unwrap(),
        );
    }
    resource_ids.sort();
    descriptors.sort_by(|left: &DynamicResourceDescriptor, right| {
        left.base_resource_id().cmp(right.base_resource_id())
    });
    let minimum = if share_step_slot {
        64
    } else {
        64 * u64::try_from(resource_count).unwrap()
    };
    let theoretical_per_descriptor = match demand {
        TestDemand::Fixed => 64_u128,
        TestDemand::Tokens => 256_u128,
    };
    let theoretical_ceiling =
        theoretical_per_descriptor * 64 * u128::try_from(resource_count).unwrap();
    let step_resource_slots = if lifetime == AllocationLifetime::Step {
        if share_step_slot {
            vec![serde_json::json!({
                "kind": "ordered_single_fence_step_wave",
                "resource_ids": resource_ids
            })]
        } else {
            resource_ids
                .iter()
                .map(|resource_id| {
                    serde_json::json!({
                        "kind": "dedicated",
                        "resource_ids": [resource_id]
                    })
                })
                .collect::<Vec<_>>()
        }
    } else {
        Vec::new()
    };
    let pool: DynamicBackingPoolSpec = serde_json::from_value(json!({
            "pool_id": pool_id_text,
            "compatibility": compatibility,
            "resource_ids": resource_ids,
            "minimum_request_bytes": if lifetime == AllocationLifetime::Request { minimum } else { 0 },
            "minimum_sequence_bytes": if lifetime == AllocationLifetime::Sequence { minimum } else { 0 },
            "minimum_step_bytes": if lifetime == AllocationLifetime::Step { minimum } else { 0 },
            "minimum_invocation_peak_bytes": 0,
            "step_resource_slots": step_resource_slots,
            "theoretical_ceiling_bytes": theoretical_ceiling.to_string(),
            "reusable_workspace_ceiling_bytes": 0,
            "provisioning": {
                "mode": "demand_driven_elastic",
                "minimum_resident_bytes": minimum,
                "maximum_resident_bytes": maximum_resident_bytes
            },
            "invocation_liveness_mode": "no_invocation_resources",
            "invocation_liveness": []
        }))
        .unwrap();
    PoolCatalog {
        pools: vec![pool],
        descriptors,
        pool_id,
        profile,
    }
}

fn shared_step_activation_catalog(profile: DynamicStorageProfile) -> PoolCatalog {
    pool_catalog_with_options(
        profile,
        AllocationLifetime::Step,
        'c',
        2,
        256,
        TestDemand::Tokens,
        "activations",
        true,
        StateInitialization::None,
    )
}

fn combine_catalogs(catalogs: &[PoolCatalog]) -> PoolCatalog {
    let mut pools = catalogs
        .iter()
        .flat_map(|catalog| catalog.pools.clone())
        .collect::<Vec<_>>();
    pools.sort_by(|left, right| left.pool_id().cmp(right.pool_id()));
    let mut descriptors = catalogs
        .iter()
        .flat_map(|catalog| catalog.descriptors.clone())
        .collect::<Vec<_>>();
    descriptors.sort_by(|left, right| left.base_resource_id().cmp(right.base_resource_id()));
    PoolCatalog {
        pools,
        descriptors,
        pool_id: catalogs[0].pool_id.clone(),
        profile: catalogs[0].profile,
    }
}

struct Harness {
    root: Arc<PlanRuntimeResources<TestRuntime>>,
    runtime: Arc<TestRuntime>,
    pool_ids: Vec<DynamicBackingPoolId>,
}

fn new_runtime(catalog: &PoolCatalog, total_memory_bytes: u64) -> Arc<TestRuntime> {
    let ordinal = NEXT_TEST_DEVICE.fetch_add(1, Ordering::Relaxed);
    Arc::new(TestRuntime::new(
        DeviceId::new(format!("device.dynamic-pool-test-{ordinal}")).unwrap(),
        total_memory_bytes,
        catalog
            .pools
            .iter()
            .map(|pool| pool.compatibility().profile())
            .collect(),
    ))
}

fn harness(
    runtime: Arc<TestRuntime>,
    catalog: PoolCatalog,
    usable_capacity_bytes: u64,
    mismatched_coordinator: bool,
) -> Harness {
    harness_with_nodes(
        runtime,
        catalog,
        usable_capacity_bytes,
        mismatched_coordinator,
        Arc::from(Vec::<PlanNode>::new()),
    )
}

fn harness_with_nodes(
    runtime: Arc<TestRuntime>,
    catalog: PoolCatalog,
    usable_capacity_bytes: u64,
    mismatched_coordinator: bool,
    nodes: Arc<[PlanNode]>,
) -> Harness {
    harness_with_nodes_and_reusable(
        runtime,
        catalog,
        usable_capacity_bytes,
        mismatched_coordinator,
        nodes,
        None,
    )
}

fn harness_with_reusable(
    runtime: Arc<TestRuntime>,
    catalog: PoolCatalog,
    usable_capacity_bytes: u64,
    reusable_execution: ReusableExecutionMemoryPlan,
) -> Harness {
    harness_with_nodes_and_reusable(
        runtime,
        catalog,
        usable_capacity_bytes,
        false,
        Arc::from(Vec::<PlanNode>::new()),
        Some(reusable_execution),
    )
}

fn harness_with_nodes_and_reusable(
    runtime: Arc<TestRuntime>,
    catalog: PoolCatalog,
    usable_capacity_bytes: u64,
    mismatched_coordinator: bool,
    nodes: Arc<[PlanNode]>,
    reusable_execution: Option<ReusableExecutionMemoryPlan>,
) -> Harness {
    harness_with_checkpoint_policy(
        runtime,
        catalog,
        usable_capacity_bytes,
        mismatched_coordinator,
        nodes,
        reusable_execution,
        None,
    )
}

fn harness_with_checkpoint_policy(
    runtime: Arc<TestRuntime>,
    catalog: PoolCatalog,
    usable_capacity_bytes: u64,
    mismatched_coordinator: bool,
    nodes: Arc<[PlanNode]>,
    reusable_execution: Option<ReusableExecutionMemoryPlan>,
    checkpoint_capacity: Option<crate::CheckpointCapacityPolicy>,
) -> Harness {
    let generation = issue_generation().unwrap();
    let plan_id = PlanId::new(format!("plan/dynamic-pool-test/{generation}")).unwrap();
    let plan_hash: PlanHash = serde_json::from_value(json!("1".repeat(64))).unwrap();
    let request_id =
        RequestIdentity::new(format!("request/dynamic-pool-test/{generation}")).unwrap();
    let pool_identity = ResourcePoolIdentity {
        pool_id: ResourcePoolId::issue(generation).unwrap(),
        plan_id: plan_id.clone(),
        plan_hash: plan_hash.clone(),
        device_id: runtime.descriptor.id.clone(),
        device_runtime_implementation_fingerprint: runtime
            .descriptor
            .runtime_implementation_fingerprint
            .clone(),
        admission_generation: generation,
    };
    let binding = StaticProvisioningBinding {
        work_limits: crate::RuntimeWorkLimits::Tokens {
            maximum_scheduled_tokens: 4096,
        },
        pool_identity,
        plan_id,
        plan_hash,
        request_id,
        device_id: runtime.descriptor.id.clone(),
        device_runtime_implementation_fingerprint: runtime
            .descriptor
            .runtime_implementation_fingerprint
            .clone(),
        device_capacity_bytes: runtime.descriptor.total_memory_bytes,
        usable_capacity_bytes,
        plan_static_bytes: 0,
        admitted_bytes: 0,
        maximum_active_sequences: 8,
        admission_generation: generation,
    };
    let account = device_capacity_account(
        binding.device_id(),
        binding.device_runtime_implementation_fingerprint(),
        binding.device_capacity_bytes(),
    )
    .unwrap();
    let (planned_coordinator, domains) = plan_dynamic_pool_admission(
        binding.maximum_active_sequences(),
        &catalog.pools,
        &catalog.descriptors,
        checkpoint_capacity,
    )
    .unwrap();
    let logical_admission = if mismatched_coordinator {
        LogicalAdmissionCoordinator::new(
            vec![(
                CapacityDomainId::new(99).unwrap(),
                CapacityDomainSpec::new(
                    CapacityUnits::ZERO,
                    CapacityUnits::new(usable_capacity_bytes),
                )
                .unwrap(),
            )],
            binding.maximum_active_sequences(),
        )
        .unwrap()
    } else {
        planned_coordinator
    };
    let budget = account.register_budget(usable_capacity_bytes).unwrap();
    let dynamic_pools = Arc::new(
        DynamicPoolSet::new(
            Arc::clone(&runtime),
            binding.clone(),
            budget,
            logical_admission,
            domains,
            nodes,
            None,
            reusable_execution,
        )
        .unwrap(),
    );
    let pool_ids = catalog
        .pools
        .iter()
        .map(|pool| pool.pool_id().clone())
        .collect();
    let provisioned = ProvisionedPlanResources::new(StaticProvisioning::NoStatic(NoStatic {
        maintenance_controller: DynamicPoolMaintenanceController::new(Arc::clone(&dynamic_pools)),
        dynamic_pools: Arc::clone(&dynamic_pools),
        binding,
        runtime: Arc::clone(&runtime),
    }));
    let provisioning = provisioned.into_provisioning();
    let StaticProvisioning::NoStatic(no_static) = provisioning else {
        unreachable!()
    };
    let root = no_static.into_plan_runtime();
    Harness {
        root,
        runtime,
        pool_ids,
    }
}

fn linear_profile() -> DynamicStorageProfile {
    DynamicStorageProfile::new(
        DynamicStorageAllocator::LinearArena,
        DynamicStorageView::Contiguous,
    )
    .unwrap()
}

fn paged_profile() -> DynamicStorageProfile {
    DynamicStorageProfile::new(
        DynamicStorageAllocator::FixedBlockArena { block_bytes: 64 },
        DynamicStorageView::PagedRegions { block_bytes: 64 },
    )
    .unwrap()
}

fn shape(tokens: u64) -> DynamicResourceShape {
    DynamicResourceShape::new(1, tokens, 1).unwrap()
}

fn work(tokens: usize) -> ResourceWorkShape {
    ResourceWorkShape::single(token_span(tokens)).unwrap()
}

fn work_with_ceiling(tokens: usize, maximum_tokens: usize) -> ResourceWorkShape {
    let token_ids = (0..tokens)
        .map(|token| u32::try_from(token).unwrap())
        .collect::<Vec<_>>();
    ResourceWorkShape::single(
        TokenSpanWork::from_token_ids_with_fit(&token_ids, 0..token_ids.len(), maximum_tokens)
            .unwrap(),
    )
    .unwrap()
}

fn token_span(tokens: usize) -> TokenSpanWork {
    let token_ids = (0..tokens)
        .map(|token| u32::try_from(token).unwrap())
        .collect::<Vec<_>>();
    TokenSpanWork::from_token_ids(&token_ids, 0..token_ids.len()).unwrap()
}

fn chunked_work(tokens: usize, immediate_range: std::ops::Range<usize>) -> ResourceWorkShape {
    let token_ids = (0..tokens)
        .map(|token| u32::try_from(token).unwrap())
        .collect::<Vec<_>>();
    ResourceWorkShape::single(TokenSpanWork::from_token_ids(&token_ids, immediate_range).unwrap())
        .unwrap()
}

fn request_admission() -> RequestResourceAdmissionRequest {
    RequestResourceAdmissionRequest::new(
        work(1),
        AdmissionFitPolicy::ImmediateOnly,
        AdmissionPressureAction::WaitForRelease,
    )
    .unwrap()
}

fn admitted_request(
    root: &Arc<PlanRuntimeResources<TestRuntime>>,
    suffix: &str,
) -> Arc<AdmittedRequestResources<TestRuntime>> {
    let binding = root.trusted_runtime_binding().unwrap();
    match binding
        .try_admit_request(
            request_admission(),
            RunId::new(format!("run/{suffix}")).unwrap(),
            RequestIdentity::new(format!("request/{suffix}")).unwrap(),
        )
        .unwrap()
    {
        RequestResourceAdmissionDecision::Admitted(request) => request,
        _ => panic!("test request must be admitted from resident backing"),
    }
}

fn admitted_sequence(
    root: &Arc<PlanRuntimeResources<TestRuntime>>,
    suffix: &str,
) -> Arc<AdmittedSequenceResources<TestRuntime>> {
    admitted_sequence_with_ceiling(root, suffix, 1)
}

fn admitted_sequence_with_ceiling(
    root: &Arc<PlanRuntimeResources<TestRuntime>>,
    suffix: &str,
    maximum_tokens: usize,
) -> Arc<AdmittedSequenceResources<TestRuntime>> {
    let work = work_with_ceiling(1, maximum_tokens);
    let binding = root.trusted_runtime_binding().unwrap();
    let request = match binding
        .try_admit_request(
            RequestResourceAdmissionRequest::new(
                work.clone(),
                AdmissionFitPolicy::FullInputMustFit,
                AdmissionPressureAction::WaitForRelease,
            )
            .unwrap(),
            RunId::new(format!("run/{suffix}")).unwrap(),
            RequestIdentity::new(format!("request/{suffix}")).unwrap(),
        )
        .unwrap()
    {
        RequestResourceAdmissionDecision::Admitted(request) => request,
        _ => panic!("test request must be admitted from resident backing"),
    };
    let admission = SequenceResourceAdmissionRequest::new(
        work,
        AdmissionFitPolicy::ImmediateOnly,
        AdmissionPressureAction::WaitForRelease,
    )
    .unwrap();
    match request.try_admit_sequence(admission).unwrap() {
        SequenceResourceAdmissionDecision::Admitted(sequence) => sequence,
        _ => panic!("test sequence must be admitted from resident backing"),
    }
}

fn request_state_hazard_harness(access: TensorAccess) -> Harness {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'e',
        1,
        64,
        TestDemand::Fixed,
    );
    let resource_id = catalog.descriptors[0].base_resource_id().clone();
    let runtime = new_runtime(&catalog, 64);
    harness_with_nodes(
        runtime,
        catalog,
        64,
        false,
        Arc::from(vec![PlanNode::resource_test_node_with_state_effect(
            NodeId::new("node/request-state-hazard").unwrap(),
            StateId::new("state/request-state-hazard").unwrap(),
            ProgramValueId::new("value/request-state-hazard").unwrap(),
            AllocationLifetime::Request,
            access,
            vec![resource_id],
        )]),
    )
}

fn admitted_child_sequence(
    request: &Arc<AdmittedRequestResources<TestRuntime>>,
) -> Arc<AdmittedSequenceResources<TestRuntime>> {
    let admission = SequenceResourceAdmissionRequest::new(
        work(1),
        AdmissionFitPolicy::ImmediateOnly,
        AdmissionPressureAction::WaitForRelease,
    )
    .unwrap();
    match request.try_admit_sequence(admission).unwrap() {
        SequenceResourceAdmissionDecision::Admitted(sequence) => sequence,
        _ => panic!("request-state test child sequence must admit"),
    }
}

fn begin_request_state_test_step(
    sessions: Vec<Arc<SequenceSession<TestRuntime>>>,
    lane: &Arc<ExecutionLane<TestRuntime>>,
) -> (
    ExecutionBatchParticipants<TestRuntime>,
    Arc<StepResourceLease<TestRuntime>>,
) {
    let batch = ExecutionBatchParticipants::new(sessions).unwrap();
    let request = StepResourceAdmissionRequest::new(
        batch
            .bind_work_shape((0..batch.len()).map(|_| token_span(1)).collect())
            .unwrap(),
        AdmissionFitPolicy::ImmediateOnly,
        AdmissionPressureAction::WaitForRelease,
    )
    .unwrap();
    let step = match batch.try_begin_step(request, lane).unwrap() {
        StepResourceAdmissionDecision::Admitted(step) => step,
        _ => panic!("request-state test step must admit"),
    };
    (batch, step)
}

fn request_state_invocation_request(
    step: &StepResourceLease<TestRuntime>,
) -> InvocationResourceAdmissionRequest {
    InvocationResourceAdmissionRequest::for_all_step_participants(
        NodeId::new("node/request-state-hazard").unwrap(),
        step.work_shape().clone(),
        AdmissionFitPolicy::ImmediateOnly,
        AdmissionPressureAction::WaitForRelease,
    )
    .unwrap()
}

#[test]
fn request_state_read_permits_parallel_sibling_waves() {
    let harness = request_state_hazard_harness(TensorAccess::Read);
    harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();
    let lane = harness.root.create_execution_lane().unwrap();
    let request = admitted_request(&harness.root, "request-state-read-siblings");
    let first = admitted_child_sequence(&request);
    let second = admitted_child_sequence(&request);
    let first_session = first.open_session().unwrap();
    let second_session = second.open_session().unwrap();
    let (first_batch, first_step) =
        begin_request_state_test_step(vec![Arc::clone(&first_session)], &lane);
    let (second_batch, second_step) =
        begin_request_state_test_step(vec![Arc::clone(&second_session)], &lane);

    let first_invocation = match first_step
        .try_admit_invocation(request_state_invocation_request(&first_step))
        .unwrap()
    {
        InvocationResourceAdmissionDecision::Admitted(invocation) => invocation,
        _ => panic!("first read wave must acquire its request-state permit"),
    };
    let second_invocation = match second_step
        .try_admit_invocation(request_state_invocation_request(&second_step))
        .unwrap()
    {
        InvocationResourceAdmissionDecision::Admitted(invocation) => invocation,
        _ => panic!("second read wave must run concurrently with the first"),
    };

    drop(second_invocation);
    drop(first_invocation);
    second_step.try_retire_normal().unwrap();
    first_step.try_retire_normal().unwrap();
    first_session.try_complete().unwrap();
    second_session.try_complete().unwrap();
    drop(first_batch);
    drop(second_batch);
    drop(first_session);
    drop(second_session);
    drop(first);
    drop(second);
    drop(request);
    drop(lane);
    close_dynamic_test_root(harness.root);
}

#[test]
fn request_state_write_defers_sibling_until_prepared_owner_releases() {
    let harness = request_state_hazard_harness(TensorAccess::ReadWrite);
    harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();
    let lane = harness.root.create_execution_lane().unwrap();
    let request = admitted_request(&harness.root, "request-state-write-siblings");
    let first = admitted_child_sequence(&request);
    let second = admitted_child_sequence(&request);
    let first_session = first.open_session().unwrap();
    let second_session = second.open_session().unwrap();
    let (first_batch, first_step) =
        begin_request_state_test_step(vec![Arc::clone(&first_session)], &lane);
    let (second_batch, second_step) =
        begin_request_state_test_step(vec![Arc::clone(&second_session)], &lane);

    let first_invocation = match first_step
        .try_admit_invocation(request_state_invocation_request(&first_step))
        .unwrap()
    {
        InvocationResourceAdmissionDecision::Admitted(invocation) => invocation,
        _ => panic!("first write wave must acquire its request-state permit"),
    };
    let deferred = match second_step
        .try_admit_invocation(request_state_invocation_request(&second_step))
        .unwrap()
    {
        InvocationResourceAdmissionDecision::RequestStateDeferred(deferred) => deferred,
        _ => panic!("second write wave must defer behind the first"),
    };
    assert_eq!(deferred.blockers().len(), 1);
    assert!(deferred.blockers()[0].active_writer());
    let waiter = deferred.register_waiter().unwrap();
    drop(first_invocation);
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(waiter.wait_for_change())
        .unwrap();
    let second_invocation = match second_step
        .try_admit_invocation(request_state_invocation_request(&second_step))
        .unwrap()
    {
        InvocationResourceAdmissionDecision::Admitted(invocation) => invocation,
        _ => panic!("released prepared permit must make the sibling retry eligible"),
    };

    drop(second_invocation);
    second_step.try_retire_normal().unwrap();
    first_step.try_retire_normal().unwrap();
    first_session.try_complete().unwrap();
    second_session.try_complete().unwrap();
    drop(first_batch);
    drop(second_batch);
    drop(first_session);
    drop(second_session);
    drop(first);
    drop(second);
    drop(request);
    drop(lane);
    close_dynamic_test_root(harness.root);
}

#[test]
fn request_state_write_requires_sibling_split_within_one_wave() {
    let harness = request_state_hazard_harness(TensorAccess::Write);
    harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();
    let lane = harness.root.create_execution_lane().unwrap();
    let request = admitted_request(&harness.root, "request-state-write-split");
    let first = admitted_child_sequence(&request);
    let second = admitted_child_sequence(&request);
    let first_session = first.open_session().unwrap();
    let second_session = second.open_session().unwrap();
    let (batch, step) = begin_request_state_test_step(
        vec![Arc::clone(&first_session), Arc::clone(&second_session)],
        &lane,
    );

    let split = match step
        .try_admit_invocation(request_state_invocation_request(&step))
        .unwrap()
    {
        InvocationResourceAdmissionDecision::RequestStateSplitRequired(split) => split,
        _ => panic!("mutable sibling participants must require a physical wave split"),
    };
    assert_eq!(split.request(), request.request_authority());
    assert_eq!(split.sibling_count(), 2);
    assert_eq!(split.resource_ids().len(), 1);

    step.try_rollback_unsubmitted().unwrap();
    first_session.try_abort_if_quiescent().unwrap();
    second_session.try_abort_if_quiescent().unwrap();
    drop(batch);
    drop(first_session);
    drop(second_session);
    drop(first);
    drop(second);
    drop(request);
    drop(lane);
    close_dynamic_test_root(harness.root);
}

#[test]
fn request_state_failed_write_poison_is_generation_aware() {
    let harness = request_state_hazard_harness(TensorAccess::Write);
    harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();
    let request = admitted_request(&harness.root, "request-state-write-poison");
    let coordinator = &harness.root.dynamic_pools.request_state_hazards;
    let participant = RequestStateHazardParticipant::new(
        Arc::clone(coordinator),
        request.request_authority(),
        Arc::clone(&request),
    );

    let mut succeeded = match coordinator
        .try_acquire(std::slice::from_ref(&participant), &[0])
        .unwrap()
    {
        RequestStateHazardAcquireDecision::Acquired(Some(permit)) => permit,
        _ => panic!("healthy request state must acquire"),
    };
    succeeded.mark_submission_fence_installed().unwrap();
    succeeded
        .finish(RequestStateHazardTerminalDisposition::Succeeded)
        .unwrap();

    let mut failed = match coordinator
        .try_acquire(std::slice::from_ref(&participant), &[0])
        .unwrap()
    {
        RequestStateHazardAcquireDecision::Acquired(Some(permit)) => permit,
        _ => panic!("successful write release must allow the next write"),
    };
    failed.mark_submission_fence_installed().unwrap();
    failed
        .finish(RequestStateHazardTerminalDisposition::FailedButQuiescent)
        .unwrap();
    let poison = match coordinator
        .try_acquire(std::slice::from_ref(&participant), &[0])
        .unwrap()
    {
        RequestStateHazardAcquireDecision::Poisoned(poison) => poison,
        _ => panic!("failed mutable state must reject every later sibling"),
    };
    assert_eq!(
        poison.cause(),
        RequestStateHazardPoisonCause::FailedButQuiescent
    );
    assert_eq!(poison.value_generation(), 1);

    drop(participant);
    drop(request);
    close_dynamic_test_root(harness.root);
}

fn expect_authority_source_rejection<T>(result: Result<T, VNextError>, selected: &str) {
    match result {
        Err(error) => assert!(
            error
                .to_string()
                .contains(&format!("permanently selected for {selected}")),
            "unexpected authority-source error: {error}"
        ),
        Ok(_) => panic!("cross-source sequence authority was unexpectedly admitted"),
    }
}

fn close_dynamic_test_root(root: Arc<PlanRuntimeResources<TestRuntime>>) {
    match PlanRuntimeResources::close(root) {
        Ok(PlanRuntimeCloseOutcome::Closed(_)) => {}
        Ok(PlanRuntimeCloseOutcome::Referenced { strong_count, .. }) => {
            panic!("dynamic test root retained {strong_count} references")
        }
        Err(failure) => panic!("dynamic test root close failed: {:?}", failure.failure()),
    }
}

fn claim_size(
    pools: &DynamicPoolSet<TestRuntime>,
    pool: &Arc<DynamicBackingPool<TestRuntime>>,
    size_bytes: u64,
) -> LogicalBackingSliceAuthority {
    let request = evaluated_request(pool, size_bytes);
    let BackingPrepareDecision::Prepared(prepared) =
        pools.prepare_claim(std::slice::from_ref(&request)).unwrap()
    else {
        panic!("resident test pool must prepare its exact physical claim")
    };
    prepared.commit().pop().unwrap()
}

fn evaluated_request<'a>(
    pool: &'a Arc<DynamicBackingPool<TestRuntime>>,
    size_bytes: u64,
) -> EvaluatedBackingRequest<'a> {
    evaluated_descriptor_request(pool, 0, size_bytes)
}

fn evaluated_descriptor_request<'a>(
    pool: &'a Arc<DynamicBackingPool<TestRuntime>>,
    descriptor_index: usize,
    size_bytes: u64,
) -> EvaluatedBackingRequest<'a> {
    let descriptor = &pool.domain.descriptors[descriptor_index];
    EvaluatedBackingRequest {
        domain: &pool.domain,
        step_resource_slot_index: pool
            .domain
            .pool
            .step_resource_slots()
            .iter()
            .position(|slot| {
                slot.resource_ids() == std::slice::from_ref(descriptor.base_resource_id())
            }),
        claim_identity: PhysicalBackingClaimIdentity::new(
            pool.domain.pool_id().clone(),
            vec![descriptor.base_resource_id().clone()],
        )
        .unwrap(),
        capacity_size_bytes: size_bytes,
        reusable_execution_bucket_id: None,
        projections: vec![EvaluatedBackingProjection {
            descriptor_index,
            descriptor,
            physical_offset_bytes: 0,
            logical_size_bytes: size_bytes,
            capacity_size_bytes: size_bytes,
        }],
    }
}

fn reusable_step_memory_plan(
    pool_id: DynamicBackingPoolId,
) -> (ReusableExecutionMemoryPlan, ReusableExecutionBucketSpec) {
    let bucket = ReusableExecutionBucketSpec::new(
        ReusableExecutionClassId::new("test.single-sequence-packed-token").unwrap(),
        ReusableExecutionCapacity::new(1, 4, 1).unwrap(),
    )
    .unwrap();
    let resolved = ResolvedReusableExecutionBucket::new(
        bucket.clone(),
        vec![ReusablePoolWorkspaceBudget::new(pool_id, 256, 0).unwrap()],
    )
    .unwrap();
    (
        ReusableExecutionMemoryPlan::new(1, 1, vec![resolved]).unwrap(),
        bucket,
    )
}

fn idle_reusable_step_slot_harness() -> (Harness, Arc<ExecutionLane<TestRuntime>>) {
    let (harness, lane, slices) = idle_reusable_step_slot_harness_with_pin();
    drop(slices);
    (harness, lane)
}

fn idle_reusable_step_slot_harness_with_pin() -> (
    Harness,
    Arc<ExecutionLane<TestRuntime>>,
    Vec<LogicalBackingSliceAuthority>,
) {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Step,
        'a',
        1,
        256,
        TestDemand::Tokens,
    );
    let (memory_plan, bucket) = reusable_step_memory_plan(catalog.pool_id.clone());
    let runtime = new_runtime(&catalog, 256);
    let harness = harness_with_reusable(runtime, catalog, 256, memory_plan);
    let lane = harness.root.create_execution_lane().unwrap();
    harness
        .root
        .maintenance_controller
        .grow_pool(&harness.pool_ids[0], 256)
        .unwrap();
    let binding = harness.root.trusted_runtime_binding().unwrap();
    let (_, requests) = binding
        .scoped_demand(
            AllocationLifetime::Step,
            None,
            shape(1),
            shape(1),
            Some(&bucket),
            AdmissionFitPolicy::ImmediateOnly,
            AdmissionPressureAction::WaitForRelease,
        )
        .unwrap();
    let LaneBackingPrepareDecision::Prepared(prepared) = harness
        .root
        .dynamic_pools
        .prepare_lane_stable_claim(&lane, &requests)
        .unwrap()
    else {
        panic!("resident reusable capacity bucket must prepare")
    };
    let (slices, slot) = prepared.commit().into_parts();
    drop(slot);
    drop(binding);

    let status = harness.root.maintenance_controller.status().unwrap();
    let occupancy = status.pools()[0].live_occupancy();
    assert_eq!(occupancy.lane_stable().total().claim_count(), 1);
    assert_eq!(occupancy.lane_stable().total().physical_bytes(), 256);
    (harness, lane, slices)
}

#[test]
fn idle_lane_slot_reclaim_preserves_sealed_resident_reusable_executables() {
    let (harness, lane) = idle_reusable_step_slot_harness();
    harness.runtime.set_reusable_resident_executables(1);
    let epoch_before = lane.reusable_execution_epoch();
    let status_before = harness.root.maintenance_controller.status().unwrap();

    assert!(!harness
        .root
        .dynamic_pools
        .try_reclaim_one_idle_lane_slot()
        .unwrap());
    assert_eq!(harness.runtime.reusable_trim_calls(), 0);
    assert_eq!(lane.reusable_execution_epoch(), epoch_before);
    assert_eq!(
        harness.root.maintenance_controller.status().unwrap(),
        status_before
    );

    drop(lane);
    close_dynamic_test_root(harness.root);
}

#[test]
fn idle_lane_slot_reclaim_keeps_empty_reusable_trim_path() {
    let (harness, lane) = idle_reusable_step_slot_harness();
    let epoch_before = lane.reusable_execution_epoch();

    assert!(harness
        .root
        .dynamic_pools
        .try_reclaim_one_idle_lane_slot()
        .unwrap());
    assert_eq!(harness.runtime.reusable_trim_calls(), 1);
    assert_eq!(lane.reusable_execution_epoch(), epoch_before);
    let status = harness.root.maintenance_controller.status().unwrap();
    let occupancy = status.pools()[0].live_occupancy();
    assert_eq!(occupancy.lane_stable().total().claim_count(), 0);
    assert_eq!(occupancy.lane_stable().total().physical_bytes(), 0);

    drop(lane);
    close_dynamic_test_root(harness.root);
}

#[test]
fn reused_extent_receives_a_fresh_pending_initialization_authority() {
    let catalog = pool_catalog_with_options(
        linear_profile(),
        AllocationLifetime::Sequence,
        'a',
        1,
        64,
        TestDemand::Fixed,
        "state",
        false,
        StateInitialization::Zero,
    );
    let runtime = new_runtime(&catalog, 64);
    let harness = harness(runtime, catalog, 64, false);
    harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();
    let pool = Arc::clone(&harness.root.dynamic_pools.pools[&harness.pool_ids[0]]);

    let first = claim_size(&harness.root.dynamic_pools, &pool, 64);
    let first_segment = first.evidence().segments()[0].clone();
    let first_generation = first.evidence().segment_generation();
    let first_cell = Arc::clone(first.initialization_cell().unwrap());
    assert_eq!(
        first.initialization_status().unwrap(),
        Some(BackingInitializationStatus::Pending)
    );
    assert!(first_cell.prepare("wave/a").unwrap());
    first_cell.mark_in_flight("wave/a").unwrap();
    first_cell.finish("wave/a", true).unwrap();
    assert_eq!(
        first.initialization_status().unwrap(),
        Some(BackingInitializationStatus::Initialized)
    );
    let retained = first.retained();
    assert!(Arc::ptr_eq(
        retained.initialization_cell().unwrap(),
        &first_cell
    ));
    drop(first);
    assert_eq!(
        retained.initialization_status().unwrap(),
        Some(BackingInitializationStatus::Initialized)
    );
    drop(retained);

    let second = claim_size(&harness.root.dynamic_pools, &pool, 64);
    let second_segment = &second.evidence().segments()[0];
    assert_eq!(second_segment.chunk(), first_segment.chunk());
    assert_eq!(second_segment.offset_bytes(), first_segment.offset_bytes());
    assert_ne!(second.evidence().segment_generation(), first_generation);
    assert!(!Arc::ptr_eq(
        second.initialization_cell().unwrap(),
        &first_cell
    ));
    assert_eq!(
        second.initialization_status().unwrap(),
        Some(BackingInitializationStatus::Pending)
    );
}

#[test]
fn failed_initialization_poison_is_scoped_to_one_extent_generation() {
    let catalog = pool_catalog_with_options(
        linear_profile(),
        AllocationLifetime::Sequence,
        'a',
        1,
        64,
        TestDemand::Fixed,
        "state",
        false,
        StateInitialization::Zero,
    );
    let runtime = new_runtime(&catalog, 64);
    let harness = harness(runtime, catalog, 64, false);
    harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();
    let pool = Arc::clone(&harness.root.dynamic_pools.pools[&harness.pool_ids[0]]);

    let failed = claim_size(&harness.root.dynamic_pools, &pool, 64);
    let failed_generation = failed.evidence().segment_generation();
    let failed_segment = failed.evidence().segments()[0].clone();
    let failed_cell = Arc::clone(failed.initialization_cell().unwrap());
    assert!(failed_cell.prepare("wave/failed").unwrap());
    failed_cell.mark_in_flight("wave/failed").unwrap();
    failed_cell.finish("wave/failed", false).unwrap();
    assert_eq!(
        failed.initialization_status().unwrap(),
        Some(BackingInitializationStatus::Poisoned)
    );
    drop(failed);

    let recovered = claim_size(&harness.root.dynamic_pools, &pool, 64);
    let recovered_segment = &recovered.evidence().segments()[0];
    assert_eq!(recovered_segment.chunk(), failed_segment.chunk());
    assert_eq!(
        recovered_segment.offset_bytes(),
        failed_segment.offset_bytes()
    );
    assert_ne!(recovered.evidence().segment_generation(), failed_generation);
    assert!(!Arc::ptr_eq(
        recovered.initialization_cell().unwrap(),
        &failed_cell
    ));
    assert_eq!(
        recovered.initialization_status().unwrap(),
        Some(BackingInitializationStatus::Pending)
    );
}

#[test]
fn logical_projection_range_crosses_physical_chunks_without_prefix_aliasing() {
    let catalog = pool_catalog(
        paged_profile(),
        AllocationLifetime::Request,
        'd',
        1,
        256,
        TestDemand::Tokens,
    );
    let segments = vec![
        BackingSegment::from_chunk(&catalog.pool_id, 1, 7, 0, 64).unwrap(),
        BackingSegment::from_chunk(&catalog.pool_id, 2, 8, 0, 64).unwrap(),
    ];

    let projection = backing_segment_range(&segments, 32, 80).unwrap();

    assert_eq!(projection.len(), 2);
    assert_eq!(projection[0].chunk_ordinal(), 1);
    assert_eq!(projection[0].offset_bytes(), 32);
    assert_eq!(projection[0].length_bytes(), 32);
    assert_eq!(projection[1].chunk_ordinal(), 2);
    assert_eq!(projection[1].offset_bytes(), 0);
    assert_eq!(projection[1].length_bytes(), 48);
    assert!(backing_segment_range(&segments, 96, 64).is_err());
}

struct CleanupPressureTask {
    ready: Arc<AtomicBool>,
}

impl DeferredDeviceCleanupTask for CleanupPressureTask {
    fn try_cleanup(&mut self) -> DeferredDeviceCleanupDisposition {
        if self.ready.load(Ordering::Acquire) {
            DeferredDeviceCleanupDisposition::Completed
        } else {
            DeferredDeviceCleanupDisposition::Retryable
        }
    }
}

#[test]
fn saturated_cleanup_backlog_blocks_new_authority_until_maintenance() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'a',
        1,
        256,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 512);
    let harness = harness(runtime, catalog, 512, false);
    assert!(harness.root.maintain_deferred_cleanups(0).is_err());
    assert!(harness
        .root
        .maintain_deferred_cleanups(crate::MAX_DEFERRED_DEVICE_CLEANUP_MAINTENANCE_TASKS + 1,)
        .is_err());
    let ready = Arc::new(AtomicBool::new(false));
    for _ in 0..crate::MAX_DEFERRED_DEVICE_CLEANUP_TASKS {
        defer_device_cleanup(
            harness.root.deferred_cleanup_domain,
            CleanupPressureTask {
                ready: Arc::clone(&ready),
            },
        );
    }

    assert!(harness.root.deferred_cleanup_status().is_saturated());
    assert!(harness.root.trusted_runtime_binding().is_err());
    ready.store(true, Ordering::Release);
    let receipt = harness
        .root
        .maintain_deferred_cleanups(crate::MAX_DEFERRED_DEVICE_CLEANUP_TASKS)
        .unwrap();
    assert_eq!(
        receipt.completed(),
        crate::MAX_DEFERRED_DEVICE_CLEANUP_TASKS
    );
    assert_eq!(receipt.status_after().pending(), 0);
    drop(harness.root.trusted_runtime_binding().unwrap());
    close_dynamic_test_root(harness.root);
}

#[test]
fn zero_initial_capacity_defers_until_typed_initialization() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'a',
        1,
        256,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 512);
    let harness = harness(runtime, catalog, 512, false);
    let binding = harness.root.trusted_runtime_binding().unwrap();
    let decision = binding
        .try_admit_request(
            request_admission(),
            RunId::new("run/zero-initial").unwrap(),
            RequestIdentity::new("request/zero-initial").unwrap(),
        )
        .unwrap();
    let RequestResourceAdmissionDecision::BackingDeferred(deferred) = decision else {
        panic!("zero-resident pool must defer")
    };
    assert_eq!(deferred.evidence().blockers().len(), 1);
    assert_eq!(
        deferred.evidence().blockers()[0].reason(),
        DynamicBackingDeferralReason::GrowthRequired
    );
    assert_eq!(harness.runtime.allocate_calls(), 0);

    let maintenance = &harness.root.maintenance_controller;
    let receipt = maintenance
        .initialize_pool(&harness.pool_ids[0])
        .unwrap()
        .expect("first initialization grows");
    assert_eq!(receipt.published_capacity_bytes(), 64);
    assert!(maintenance
        .initialize_pool(&harness.pool_ids[0])
        .unwrap()
        .is_none());
    assert_eq!(harness.runtime.allocate_calls(), 1);
}

#[test]
fn backing_deferral_reports_the_whole_pool_shortfall() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'a',
        3,
        192,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 192);
    let harness = harness(runtime, catalog, 192, false);
    let binding = harness.root.trusted_runtime_binding().unwrap();
    let admission = || {
        binding
            .try_admit_request(
                request_admission(),
                RunId::new("run/batch-shortfall").unwrap(),
                RequestIdentity::new("request/batch-shortfall").unwrap(),
            )
            .unwrap()
    };
    let RequestResourceAdmissionDecision::BackingDeferred(deferred) = admission() else {
        panic!("zero-resident pool must expose its complete batch shortfall")
    };
    assert_eq!(deferred.evidence().blockers().len(), 1);
    assert_eq!(deferred.evidence().blockers()[0].requested_bytes(), 192);
    assert_eq!(deferred.evidence().blockers()[0].free_bytes(), 0);

    let DynamicDeferredMaintenanceOutcome::Maintained(receipt) = deferred.maintain().unwrap()
    else {
        panic!("current batch shortfall must grow its pool")
    };
    assert_eq!(receipt.growths().len(), 1);
    assert_eq!(receipt.growths()[0].chunk_bytes(), 192);
    assert_eq!(harness.runtime.allocate_calls(), 1);
    assert!(matches!(
        admission(),
        RequestResourceAdmissionDecision::Admitted(_)
    ));
}

#[test]
fn logical_fit_deferral_grows_unclaimed_backing_capacity() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Sequence,
        'a',
        1,
        256,
        TestDemand::Tokens,
    );
    let runtime = new_runtime(&catalog, 256);
    let harness = harness(runtime, catalog, 256, false);
    harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();
    let binding = harness.root.trusted_runtime_binding().unwrap();
    let request = match binding
        .try_admit_request(
            RequestResourceAdmissionRequest::new(
                work_with_ceiling(1, 4),
                AdmissionFitPolicy::ImmediateOnly,
                AdmissionPressureAction::WaitForRelease,
            )
            .unwrap(),
            RunId::new("run/logical-fit-growth").unwrap(),
            RequestIdentity::new("request/logical-fit-growth").unwrap(),
        )
        .unwrap()
    {
        RequestResourceAdmissionDecision::Admitted(request) => request,
        _ => panic!("test request must be admitted from resident backing"),
    };
    let admission = SequenceResourceAdmissionRequest::new(
        chunked_work(4, 0..1),
        AdmissionFitPolicy::FullInputMustFit,
        AdmissionPressureAction::WaitForRelease,
    )
    .unwrap();
    let SequenceResourceAdmissionDecision::Deferred(deferred) =
        request.try_admit_sequence(admission.clone()).unwrap()
    else {
        panic!("full-fit capacity above current residency must request logical growth")
    };
    assert_eq!(deferred.action(), DeferredAction::AwaitBackingGrowth);
    assert_eq!(deferred.blockers().len(), 1);
    assert_eq!(deferred.blockers()[0].requested().get(), 256);
    assert_eq!(deferred.blockers()[0].current_total().get(), 64);

    let DynamicDeferredMaintenanceOutcome::Maintained(receipt) = harness
        .root
        .maintain_for_admission_deferred(&deferred)
        .unwrap()
    else {
        panic!("current logical growth deferral must materialize fit capacity")
    };
    assert_eq!(receipt.growths().len(), 1);
    assert_eq!(receipt.growths()[0].chunk_bytes(), 192);
    assert_eq!(receipt.growths()[0].published_capacity_bytes(), 256);
    assert!(matches!(
        request.try_admit_sequence(admission).unwrap(),
        SequenceResourceAdmissionDecision::Admitted(_)
    ));
}

#[test]
fn logical_fit_growth_reclaims_unrelated_backing_without_shrinking_sibling_fit() {
    let target = pool_catalog(
        paged_profile(),
        AllocationLifetime::Sequence,
        'a',
        1,
        256,
        TestDemand::Tokens,
    );
    let sibling = pool_catalog(
        paged_profile(),
        AllocationLifetime::Sequence,
        'b',
        1,
        256,
        TestDemand::Tokens,
    );
    let donor = pool_catalog(
        linear_profile(),
        AllocationLifetime::Step,
        'c',
        1,
        256,
        TestDemand::Fixed,
    );
    let target_id = target.pool_id.clone();
    let sibling_id = sibling.pool_id.clone();
    let donor_id = donor.pool_id.clone();
    let catalog = combine_catalogs(&[target, sibling, donor]);
    let runtime = new_runtime(&catalog, 512);
    let harness = harness(runtime, catalog, 512, false);
    let maintenance = &harness.root.maintenance_controller;
    for pool_id in [&target_id, &sibling_id, &donor_id] {
        maintenance.initialize_pool(pool_id).unwrap();
    }
    maintenance.grow_pool(&sibling_id, 128).unwrap();
    maintenance.grow_pool(&donor_id, 192).unwrap();
    let binding = harness.root.trusted_runtime_binding().unwrap();
    let admit = || {
        binding
            .try_admit_initial_sequence(
                RequestResourceAdmissionRequest::new(
                    work_with_ceiling(1, 3),
                    AdmissionFitPolicy::FullInputMustFit,
                    AdmissionPressureAction::WaitForRelease,
                )
                .unwrap(),
                SequenceResourceAdmissionRequest::new(
                    chunked_work(3, 0..1),
                    AdmissionFitPolicy::FullInputMustFit,
                    AdmissionPressureAction::WaitForRelease,
                )
                .unwrap(),
                RunId::new("run/full-fit-reclaim").unwrap(),
                RequestIdentity::new("request/full-fit-reclaim").unwrap(),
            )
            .unwrap()
    };
    let InitialSequenceResourceAdmissionDecision::Deferred(deferred) = admit() else {
        panic!("the target must grow from one token to the full three-token fit")
    };
    let DynamicDeferredMaintenanceOutcome::Maintained(receipt) = maintenance
        .maintain_for_admission_deferred(&deferred)
        .unwrap()
    else {
        panic!("unrelated idle backing must satisfy the fit growth")
    };
    let rebalance = receipt.rebalance().unwrap();
    assert_eq!(rebalance.pools().len(), 1);
    assert_eq!(rebalance.pools()[0].pool_id(), &donor_id);
    // The sibling's smaller idle chunk would be preferred without full-fit
    // protection, invalidating that domain as soon as this one grows.
    let status = maintenance.status().unwrap();
    let sibling = status
        .pools()
        .iter()
        .find(|pool| pool.pool_id() == &sibling_id)
        .unwrap();
    assert_eq!(sibling.resident_bytes(), 192);
    assert_eq!(sibling.free_bytes(), 192);
    let InitialSequenceResourceAdmissionDecision::Admitted(sequence) = admit() else {
        panic!("one maintenance pass must make the entire full-fit bundle eligible")
    };
    // Full fit remains an availability check, not a three-token reservation.
    assert!(maintenance.status().unwrap().pools().iter().all(|pool| {
        pool.live_occupancy().total().physical_bytes()
            == if pool.pool_id() == &donor_id { 0 } else { 64 }
    }));
    drop(sequence);
    drop(binding);
    close_dynamic_test_root(harness.root);
}

#[test]
fn logical_fit_growth_waits_without_reclaiming_a_required_sibling() {
    let target = pool_catalog(
        paged_profile(),
        AllocationLifetime::Sequence,
        'a',
        1,
        256,
        TestDemand::Tokens,
    );
    let sibling = pool_catalog(
        paged_profile(),
        AllocationLifetime::Sequence,
        'b',
        1,
        256,
        TestDemand::Tokens,
    );
    let target_id = target.pool_id.clone();
    let sibling_id = sibling.pool_id.clone();
    let catalog = combine_catalogs(&[target, sibling]);
    let runtime = new_runtime(&catalog, 384);
    let harness = harness(Arc::clone(&runtime), catalog, 384, false);
    let maintenance = &harness.root.maintenance_controller;
    maintenance.initialize_pool(&target_id).unwrap();
    maintenance.initialize_pool(&sibling_id).unwrap();
    maintenance.grow_pool(&sibling_id, 128).unwrap();
    // The complete fit is possible under this budget. A temporary reservation
    // is the release source that currently prevents the remaining growth.
    let competing =
        DeviceCapacityReservation::reserve(&harness.root.dynamic_pools.budget, 128).unwrap();
    let binding = harness.root.trusted_runtime_binding().unwrap();
    let admit = || {
        binding
            .try_admit_initial_sequence(
                RequestResourceAdmissionRequest::new(
                    work_with_ceiling(1, 3),
                    AdmissionFitPolicy::FullInputMustFit,
                    AdmissionPressureAction::WaitForRelease,
                )
                .unwrap(),
                SequenceResourceAdmissionRequest::new(
                    chunked_work(3, 0..1),
                    AdmissionFitPolicy::FullInputMustFit,
                    AdmissionPressureAction::WaitForRelease,
                )
                .unwrap(),
                RunId::new("run/full-fit-wait").unwrap(),
                RequestIdentity::new("request/full-fit-wait").unwrap(),
            )
            .unwrap()
    };
    let InitialSequenceResourceAdmissionDecision::Deferred(deferred) = admit() else {
        panic!("the target's full fit must require backing growth")
    };
    let before = maintenance.status().unwrap();
    let allocations_before = runtime.allocate_calls();
    let DynamicDeferredMaintenanceOutcome::WaitForRelease {
        wait_condition,
        maintenance_boundary: Some(boundary),
        ..
    } = maintenance
        .maintain_for_admission_deferred(&deferred)
        .unwrap()
    else {
        panic!("temporary budget pressure must wait without stealing sibling fit capacity")
    };
    assert!(!boundary.reclaim_sufficient());
    assert_eq!(boundary.reclaim_candidate_chunks(), 0);
    assert_eq!(maintenance.status().unwrap(), before);
    assert_eq!(runtime.allocate_calls(), allocations_before);
    let waiter = harness
        .root
        .register_capacity_waiter(&wait_condition)
        .unwrap();
    assert!(!waiter.recheck().unwrap().should_retry());
    // Re-observing unchanged pressure must not manufacture an epoch change
    // that wakes the scheduler and repeats the same allocation/reclaim cycle.
    assert!(matches!(
        maintenance
            .maintain_for_admission_deferred(&deferred)
            .unwrap(),
        DynamicDeferredMaintenanceOutcome::WaitForRelease { .. }
    ));
    assert!(!waiter.recheck().unwrap().should_retry());
    assert_eq!(maintenance.status().unwrap(), before);
    assert_eq!(runtime.allocate_calls(), allocations_before);
    drop(competing);
    assert!(waiter.recheck().unwrap().should_retry());
    assert!(matches!(
        maintenance
            .maintain_for_admission_deferred(&deferred)
            .unwrap(),
        DynamicDeferredMaintenanceOutcome::Maintained(_)
    ));
    let InitialSequenceResourceAdmissionDecision::Admitted(sequence) = admit() else {
        panic!("releasing the real competing reservation must unblock full-fit admission")
    };
    drop(sequence);
    drop(waiter);
    drop(binding);
    close_dynamic_test_root(harness.root);
}

#[test]
fn full_plan_budget_returns_typed_wait_and_reuses_backing_after_availability_change() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'a',
        1,
        64,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 64);
    let harness = harness(Arc::clone(&runtime), catalog, 64, false);
    let binding = harness.root.trusted_runtime_binding().unwrap();
    harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();
    let pool = Arc::clone(&harness.root.dynamic_pools.pools[&harness.pool_ids[0]]);
    let held_backing = claim_size(&harness.root.dynamic_pools, &pool, 64);
    let deferred = match binding
        .try_admit_request(
            request_admission(),
            RunId::new("run/capacity-wait-second").unwrap(),
            RequestIdentity::new("request/capacity-wait-second").unwrap(),
        )
        .unwrap()
    {
        RequestResourceAdmissionDecision::BackingDeferred(deferred) => deferred,
        _ => panic!("occupied resident backing must ask for physical growth"),
    };
    let before = harness
        .root
        .dynamic_pools
        .logical_admission
        .epochs()
        .unwrap();
    let churned = harness
        .root
        .dynamic_pools
        .logical_admission
        .notify_domain_availability_changed(pool.domain.domain_id)
        .unwrap();
    assert_ne!(churned, before);
    let allocations_before = runtime.allocate_calls();

    let DynamicDeferredMaintenanceOutcome::WaitForRelease {
        current_epochs,
        pressure,
        ..
    } = deferred.maintain().unwrap()
    else {
        panic!("unrelated epoch churn must preserve typed request backing pressure")
    };
    assert_eq!(current_epochs, churned);
    assert_eq!(
        pressure.device_capacity().unwrap().scope(),
        &DeviceCapacityPressureScope::PlanBudget
    );
    assert_eq!(pressure.requested_bytes(), 64);
    assert_eq!(pressure.available_bytes(), 0);
    assert_eq!(runtime.allocate_calls(), allocations_before);
    let status = harness.root.maintenance_controller.status().unwrap();
    assert_eq!(status.process_claimed_bytes(), 64);
    assert_eq!(status.budget_claimed_bytes(), 64);
    assert_eq!(status.pools()[0].pending_growth_bytes(), 0);

    drop(held_backing);
    let after_release = harness
        .root
        .dynamic_pools
        .logical_admission
        .epochs()
        .unwrap();
    assert!(after_release.capacity_epoch() > before.capacity_epoch());
    assert!(matches!(
        binding
            .try_admit_request(
                request_admission(),
                RunId::new("run/capacity-wait-second-retry").unwrap(),
                RequestIdentity::new("request/capacity-wait-second-retry").unwrap(),
            )
            .unwrap(),
        RequestResourceAdmissionDecision::Admitted(_)
    ));
    assert_eq!(runtime.allocate_calls(), allocations_before);
}

#[test]
fn theoretical_pool_ceiling_remains_terminal_after_device_budget_accepts_growth() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'b',
        1,
        64,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 128);
    let harness = harness(Arc::clone(&runtime), catalog, 128, false);
    let maintenance = &harness.root.maintenance_controller;
    maintenance.initialize_pool(&harness.pool_ids[0]).unwrap();
    let allocations_before = runtime.allocate_calls();

    let error = maintenance
        .grow_pool(&harness.pool_ids[0], 64)
        .expect_err("theoretical pool ceiling must remain fail-closed");
    let VNextError::DynamicPoolResidentUnavailable(pressure) = error else {
        panic!("explicit pool growth must preserve typed resident pressure")
    };
    assert_eq!(pressure.pool_id(), &harness.pool_ids[0]);
    assert_eq!(pressure.requested_bytes(), 64);
    assert_eq!(pressure.resident_bytes(), 64);
    assert_eq!(pressure.maximum_resident_bytes(), 64);
    assert_eq!(pressure.available_bytes(), 0);
    let status = maintenance.status().unwrap();
    assert_eq!(status.budget_claimed_bytes(), 64);
    assert_eq!(status.process_claimed_bytes(), 64);
    assert_eq!(status.pools()[0].resident_bytes(), 64);
    assert_eq!(status.pools()[0].pending_growth_bytes(), 0);
    assert_eq!(runtime.allocate_calls(), allocations_before);
}

#[test]
fn maintenance_status_exposes_typed_pool_contract() {
    let catalog = pool_catalog(
        paged_profile(),
        AllocationLifetime::Sequence,
        'c',
        1,
        256,
        TestDemand::Tokens,
    );
    let expected_resource_id = catalog.descriptors[0].base_resource_id().clone();
    let runtime = new_runtime(&catalog, 256);
    let harness = harness(runtime, catalog, 256, false);
    harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();

    let status = harness.root.dynamic_pool_status().unwrap();
    assert_eq!(status.maximum_active_sequences(), 8);
    let pool = &status.pools()[0];
    let contract = pool.contract();
    let occupancy = pool.live_occupancy();
    assert_eq!(occupancy.total(), &DynamicPoolOccupancyCounter::default());
    assert_eq!(
        occupancy.transient().total(),
        &DynamicPoolOccupancyCounter::default()
    );
    assert_eq!(
        occupancy.lane_stable().total(),
        &DynamicPoolOccupancyCounter::default()
    );
    assert_eq!(contract.compatibility().profile(), paged_profile());
    assert_eq!(contract.minimum_request_bytes(), 0);
    assert_eq!(contract.minimum_sequence_bytes(), 64);
    assert_eq!(contract.minimum_step_bytes(), 0);
    assert_eq!(contract.minimum_invocation_peak_bytes(), 0);
    assert_eq!(contract.provisioning().minimum_resident_bytes(), 64);
    assert_eq!(contract.provisioning().maximum_resident_bytes(), 256);
    assert_eq!(contract.resources().len(), 1);
    let resource = &contract.resources()[0];
    assert_eq!(resource.resource_id(), &expected_resource_id);
    assert_eq!(resource.lifetime(), AllocationLifetime::Sequence);
    assert!(matches!(
        resource.demand(),
        DynamicResourceDemand::Tokens {
            bytes_per_token: 64,
            maximum_tokens: 4
        }
    ));
    assert_eq!(resource.physical_allocation_quantum_bytes(), 64);

    let wire = serde_json::to_value(&status).unwrap();
    assert_eq!(wire["maximum_active_sequences"], json!(8));
    assert_eq!(
        wire["pools"][0]["contract"]["resources"][0]["resource_id"],
        serde_json::to_value(&expected_resource_id).unwrap()
    );
    assert_eq!(
        wire["pools"][0]["contract"]["resources"][0]["lifetime"],
        json!("sequence")
    );
    assert_eq!(
        wire["pools"][0]["contract"]["resources"][0]["demand"]["tokens"]["bytes_per_token"],
        json!(64)
    );
    let live_wire = &wire["pools"][0]["live_occupancy"];
    let zero_counter = json!({
        "claim_count": 0,
        "segment_count": 0,
        "physical_bytes": 0
    });
    assert_eq!(live_wire["total"], zero_counter);
    let mut live_occupancy_keys = live_wire.as_object().unwrap().keys().collect::<Vec<_>>();
    live_occupancy_keys.sort_unstable();
    assert_eq!(
        live_occupancy_keys,
        vec!["lane_stable", "total", "transient"]
    );
    for residency in ["transient", "lane_stable"] {
        let residency_wire = live_wire[residency].as_object().unwrap();
        assert_eq!(residency_wire.len(), 8);
        for field in [
            "total",
            "plan",
            "request",
            "sequence",
            "checkpoint",
            "step",
            "invocation",
            "initial_sequence_bundle",
        ] {
            assert_eq!(residency_wire[field], zero_counter);
        }
    }
}

#[test]
fn prepared_claim_rollback_clears_typed_live_occupancy() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'd',
        1,
        64,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 64);
    let harness = harness(runtime, catalog, 64, false);
    harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();
    let pool = Arc::clone(&harness.root.dynamic_pools.pools[&harness.pool_ids[0]]);
    let request = evaluated_request(&pool, 64);
    let BackingPrepareDecision::Prepared(prepared) = harness
        .root
        .dynamic_pools
        .prepare_claim(std::slice::from_ref(&request))
        .unwrap()
    else {
        panic!("resident request backing must prepare")
    };

    let prepared_status = harness.root.maintenance_controller.status().unwrap();
    let prepared_occupancy = prepared_status.pools()[0].live_occupancy();
    assert_eq!(prepared_occupancy.total().claim_count(), 1);
    assert_eq!(prepared_occupancy.total().physical_bytes(), 64);
    assert_eq!(
        prepared_occupancy.transient().total(),
        prepared_occupancy.total()
    );
    assert_eq!(
        prepared_occupancy.transient().request(),
        prepared_occupancy.total()
    );

    drop(prepared);
    let rolled_back = harness.root.maintenance_controller.status().unwrap();
    assert_eq!(rolled_back.pools()[0].free_bytes(), 64);
    assert_eq!(rolled_back.pools()[0].live_segments(), 0);
    assert_eq!(
        rolled_back.pools()[0].live_occupancy().total(),
        &DynamicPoolOccupancyCounter::default()
    );
    close_dynamic_test_root(harness.root);
}

#[test]
fn eager_step_backing_releases_when_the_step_retires_while_lane_remains_live() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Step,
        '9',
        1,
        128,
        TestDemand::Tokens,
    );
    let runtime = new_runtime(&catalog, 256);
    let harness = harness(Arc::clone(&runtime), catalog, 256, false);
    let lane = harness.root.create_execution_lane().unwrap();
    harness
        .root
        .maintenance_controller
        .grow_pool(&harness.pool_ids[0], 128)
        .unwrap();

    let sequence = admitted_sequence(&harness.root, "eager-step-release");
    let session = sequence.open_session().unwrap();
    let batch = ExecutionBatchParticipants::new(vec![Arc::clone(&session)]).unwrap();
    let request = StepResourceAdmissionRequest::new(
        batch.bind_work_shape(vec![token_span(1)]).unwrap(),
        AdmissionFitPolicy::ImmediateOnly,
        AdmissionPressureAction::WaitForRelease,
    )
    .unwrap();
    let step = match batch.try_begin_step(request, &lane).unwrap() {
        StepResourceAdmissionDecision::Admitted(step) => step,
        _ => panic!("resident eager step backing must admit"),
    };
    assert_eq!(
        harness
            .root
            .maintenance_controller
            .status()
            .unwrap()
            .pools()[0]
            .live_segments(),
        1
    );

    step.try_retire_normal().unwrap();
    assert_eq!(
        harness
            .root
            .maintenance_controller
            .status()
            .unwrap()
            .pools()[0]
            .live_segments(),
        0,
        "ordinary eager backing must not become a lane-lifetime cache"
    );

    session.try_complete().unwrap();
    drop(batch);
    drop(session);
    drop(sequence);
    drop(lane);
    close_dynamic_test_root(harness.root);
}

#[test]
fn eager_alternate_layout_reuses_released_pool_without_maintenance() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Step,
        'c',
        1,
        128,
        TestDemand::Tokens,
    );
    let runtime = new_runtime(&catalog, 256);
    let harness = harness(Arc::clone(&runtime), catalog, 256, false);
    let lane = harness.root.create_execution_lane().unwrap();
    harness
        .root
        .maintenance_controller
        .grow_pool(&harness.pool_ids[0], 128)
        .unwrap();
    let allocations_before = runtime.allocate_calls();

    let first_sequence = admitted_sequence_with_ceiling(&harness.root, "idle-cache-first", 2);
    let first_session = first_sequence.open_session().unwrap();
    let first_batch = ExecutionBatchParticipants::new(vec![Arc::clone(&first_session)]).unwrap();
    let first_request = StepResourceAdmissionRequest::new(
        first_batch.bind_work_shape(vec![token_span(2)]).unwrap(),
        AdmissionFitPolicy::ImmediateOnly,
        AdmissionPressureAction::WaitForRelease,
    )
    .unwrap();
    let first_step = match first_batch.try_begin_step(first_request, &lane).unwrap() {
        StepResourceAdmissionDecision::Admitted(step) => step,
        _ => panic!("resident two-token eager layout must admit"),
    };
    first_step.try_retire_normal().unwrap();
    first_session.try_complete().unwrap();
    drop(first_batch);
    drop(first_session);
    drop(first_sequence);

    let second_sequence = admitted_sequence(&harness.root, "idle-cache-second");
    let second_session = second_sequence.open_session().unwrap();
    let second_batch = ExecutionBatchParticipants::new(vec![Arc::clone(&second_session)]).unwrap();
    let second_request = StepResourceAdmissionRequest::new(
        second_batch.bind_work_shape(vec![token_span(1)]).unwrap(),
        AdmissionFitPolicy::ImmediateOnly,
        AdmissionPressureAction::WaitForRelease,
    )
    .unwrap();
    let second_step = match second_batch.try_begin_step(second_request, &lane).unwrap() {
        StepResourceAdmissionDecision::Admitted(step) => step,
        _ => panic!("alternate eager layout must reuse backing immediately after release"),
    };
    assert_eq!(second_step.backing_slices()[0].size_bytes(), 64);
    assert_eq!(runtime.allocate_calls(), allocations_before);
    second_step.try_retire_normal().unwrap();
    second_session.try_complete().unwrap();
    drop(second_batch);
    drop(second_session);
    drop(second_sequence);
    drop(lane);
    close_dynamic_test_root(harness.root);
}

#[test]
fn reusable_bucket_reuses_capacity_layout_without_widening_logical_view() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Step,
        'e',
        1,
        256,
        TestDemand::Tokens,
    );
    let (memory_plan, bucket) = reusable_step_memory_plan(catalog.pool_id.clone());
    let runtime = new_runtime(&catalog, 256);
    let harness = harness_with_reusable(Arc::clone(&runtime), catalog, 256, memory_plan);
    let lane = harness.root.create_execution_lane().unwrap();
    harness
        .root
        .maintenance_controller
        .grow_pool(&harness.pool_ids[0], 256)
        .unwrap();
    let allocations_before = runtime.allocate_calls();
    let binding = harness.root.trusted_runtime_binding().unwrap();

    let (first_demand, first_requests) = binding
        .scoped_demand(
            AllocationLifetime::Step,
            None,
            shape(1),
            shape(1),
            Some(&bucket),
            AdmissionFitPolicy::ImmediateOnly,
            AdmissionPressureAction::WaitForRelease,
        )
        .unwrap();
    assert_eq!(
        first_demand.immediate_claim().entries()[0].units().get(),
        64
    );
    assert_eq!(first_requests[0].capacity_size_bytes, 256);
    let LaneBackingPrepareDecision::Prepared(first_prepared) = harness
        .root
        .dynamic_pools
        .prepare_lane_stable_claim(&lane, &first_requests)
        .unwrap()
    else {
        panic!("resident reusable capacity bucket must prepare")
    };
    let first_committed = first_prepared.commit();
    let first_certificate = Arc::clone(first_committed.certificate());
    let (first_slices, first_slot) = first_committed.into_parts();
    let first_evidence = first_slices[0].evidence().clone();
    assert_eq!(first_evidence.size_bytes(), 64);
    assert_eq!(first_evidence.capacity_size_bytes(), 256);
    assert_eq!(first_evidence.physical_size_bytes(), 256);
    assert_eq!(
        first_evidence
            .segments()
            .iter()
            .map(BackingSegment::length_bytes)
            .sum::<u64>(),
        256
    );
    drop(first_slices);
    drop(first_slot);
    let retained_status = harness.root.maintenance_controller.status().unwrap();
    let retained_occupancy = retained_status.pools()[0].live_occupancy();
    assert_eq!(retained_occupancy.total().claim_count(), 1);
    assert_eq!(retained_occupancy.total().physical_bytes(), 256);
    assert_eq!(retained_occupancy.total().segment_count(), 1);
    assert_eq!(retained_occupancy.transient().total().physical_bytes(), 0);
    assert_eq!(
        retained_occupancy.lane_stable().total().physical_bytes(),
        256
    );
    assert_eq!(
        retained_occupancy.lane_stable().step().physical_bytes(),
        256
    );

    let (second_demand, second_requests) = binding
        .scoped_demand(
            AllocationLifetime::Step,
            None,
            shape(2),
            shape(2),
            Some(&bucket),
            AdmissionFitPolicy::ImmediateOnly,
            AdmissionPressureAction::WaitForRelease,
        )
        .unwrap();
    assert_eq!(
        second_demand.immediate_claim().entries()[0].units().get(),
        128
    );
    assert_eq!(second_requests[0].capacity_size_bytes, 256);
    // These requests keep the already-cached ID/capacity layout. A warm hit
    // must still reject invalid immutable index hints without consuming the
    // idle slot, changing backing occupancy, or allocating a replacement.
    let reject_warm = |request: EvaluatedBackingRequest<'_>| {
        assert!(harness
            .root
            .dynamic_pools
            .prepare_lane_stable_claim(&lane, std::slice::from_ref(&request))
            .is_err());
        assert_eq!(
            harness.root.maintenance_controller.status().unwrap(),
            retained_status
        );
        assert_eq!(runtime.allocate_calls(), allocations_before);
    };
    let mut bad = second_requests[0].clone();
    bad.projections[0].descriptor_index = usize::MAX;
    reject_warm(bad);
    let mut bad = second_requests[0].clone();
    bad.step_resource_slot_index = Some(usize::MAX);
    reject_warm(bad);
    let mut bad = second_requests[0].clone();
    bad.step_resource_slot_index = None;
    reject_warm(bad);
    let mut wrong_domain = second_requests[0].domain.clone();
    wrong_domain.domain_id = CapacityDomainId::new(99).unwrap();
    let mut bad = second_requests[0].clone();
    bad.domain = &wrong_domain;
    reject_warm(bad);
    let mut wrong_descriptor = second_requests[0].domain.clone();
    let descriptor_index = second_requests[0].projections[0].descriptor_index;
    let mut wire = serde_json::to_value(&wrong_descriptor.descriptors[descriptor_index]).unwrap();
    wire["demand"] = serde_json::json!({"tokens": {"bytes_per_token": 128, "maximum_tokens": 4}});
    wrong_descriptor.descriptors[descriptor_index] = serde_json::from_value(wire).unwrap();
    let mut bad = second_requests[0].clone();
    bad.domain = &wrong_descriptor;
    bad.projections[0].descriptor = &wrong_descriptor.descriptors[descriptor_index];
    reject_warm(bad);
    let LaneBackingPrepareDecision::Prepared(second_prepared) = harness
        .root
        .dynamic_pools
        .prepare_lane_stable_claim(&lane, &second_requests)
        .unwrap()
    else {
        panic!("same reusable bucket must reclaim its idle stable slot")
    };
    let second_committed = second_prepared.commit();
    assert!(
        Arc::ptr_eq(&first_certificate, second_committed.certificate()),
        "an idle lane slot must reuse its cold physical backing certificate"
    );
    let (second_slices, second_slot) = second_committed.into_parts();
    let second_evidence = second_slices[0].evidence();
    assert_eq!(second_evidence.size_bytes(), 128);
    assert_eq!(second_evidence.capacity_size_bytes(), 256);
    assert_eq!(second_evidence.segments(), first_evidence.segments());
    assert_eq!(
        second_evidence.pool_instance_id(),
        first_evidence.pool_instance_id()
    );
    let second_view = harness.root.dynamic_pools.view(&second_slices[0]).unwrap();
    assert_eq!(second_view.size_bytes(), 128);
    assert_eq!(second_view.capacity_size_bytes(), 256);
    assert_eq!(runtime.allocate_calls(), allocations_before);
    drop(second_view);
    drop(second_slices);
    drop(second_slot);
    drop(binding);
    drop(lane);
    close_dynamic_test_root(harness.root);
}

#[test]
fn reusable_bucket_outside_immutable_plan_is_rejected_before_allocation() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Step,
        'f',
        1,
        256,
        TestDemand::Tokens,
    );
    let (memory_plan, bucket) = reusable_step_memory_plan(catalog.pool_id.clone());
    let runtime = new_runtime(&catalog, 256);
    let harness = harness_with_reusable(Arc::clone(&runtime), catalog, 256, memory_plan);
    let lane = harness.root.create_execution_lane().unwrap();
    let binding = harness.root.trusted_runtime_binding().unwrap();
    let (_, mut requests) = binding
        .scoped_demand(
            AllocationLifetime::Step,
            None,
            shape(1),
            shape(1),
            Some(&bucket),
            AdmissionFitPolicy::ImmediateOnly,
            AdmissionPressureAction::WaitForRelease,
        )
        .unwrap();
    let foreign = ReusableExecutionBucketSpec::new(
        ReusableExecutionClassId::new("test.foreign-packed-token").unwrap(),
        bucket.capacity(),
    )
    .unwrap();
    requests[0].reusable_execution_bucket_id = Some(foreign.bucket_id().clone());
    let allocations_before = runtime.allocate_calls();
    let error = match harness
        .root
        .dynamic_pools
        .prepare_lane_stable_claim(&lane, &requests)
    {
        Err(error) => error,
        Ok(_) => panic!("foreign reusable bucket must fail closed"),
    };
    assert!(error.to_string().contains("outside its immutable plan"));
    assert_eq!(runtime.allocate_calls(), allocations_before);
    drop(binding);
    drop(lane);
    close_dynamic_test_root(harness.root);
}

#[test]
fn reusable_bucket_step_admission_keeps_logical_claim_exact() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Step,
        '7',
        1,
        256,
        TestDemand::Tokens,
    );
    let (memory_plan, bucket) = reusable_step_memory_plan(catalog.pool_id.clone());
    let runtime = new_runtime(&catalog, 256);
    let harness = harness_with_reusable(Arc::clone(&runtime), catalog, 256, memory_plan);
    harness
        .root
        .maintenance_controller
        .grow_pool(&harness.pool_ids[0], 256)
        .unwrap();
    let lane = harness.root.create_execution_lane().unwrap();
    let sequence = admitted_sequence(&harness.root, "bucket-step-admission");
    let session = sequence.open_session().unwrap();
    let batch = ExecutionBatchParticipants::new(vec![Arc::clone(&session)]).unwrap();
    let request = StepResourceAdmissionRequest::new(
        batch.bind_work_shape(vec![token_span(1)]).unwrap(),
        AdmissionFitPolicy::ImmediateOnly,
        AdmissionPressureAction::WaitForRelease,
    )
    .unwrap()
    .with_reusable_execution_bucket(bucket.bucket_id().clone());
    let step = match batch.try_begin_step(request, &lane).unwrap() {
        StepResourceAdmissionDecision::Admitted(step) => step,
        _ => panic!("plan-owned reusable bucket must admit its exact logical work"),
    };
    assert_eq!(
        step.reusable_execution_bucket()
            .map(ReusableExecutionBucketSpec::bucket_id),
        Some(bucket.bucket_id())
    );
    assert_eq!(step.backing_slices()[0].size_bytes(), 64);
    assert_eq!(step.backing_slices()[0].capacity_size_bytes(), 256);
    step.try_retire_normal().unwrap();
    session.try_complete().unwrap();
    drop(batch);
    drop(session);
    drop(sequence);
    drop(lane);
    close_dynamic_test_root(harness.root);
}

#[test]
fn busy_eager_backing_returns_pool_wait_then_retries_after_release() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Step,
        'd',
        1,
        128,
        TestDemand::Tokens,
    );
    let runtime = new_runtime(&catalog, 256);
    let harness = harness(Arc::clone(&runtime), catalog, 256, false);
    let lane = harness.root.create_execution_lane().unwrap();
    harness
        .root
        .maintenance_controller
        .grow_pool(&harness.pool_ids[0], 128)
        .unwrap();
    let allocations_before = runtime.allocate_calls();

    let first_sequence = admitted_sequence_with_ceiling(&harness.root, "busy-cache-first", 2);
    let first_session = first_sequence.open_session().unwrap();
    let first_batch = ExecutionBatchParticipants::new(vec![Arc::clone(&first_session)]).unwrap();
    let first_step = match first_batch
        .try_begin_step(
            StepResourceAdmissionRequest::new(
                first_batch.bind_work_shape(vec![token_span(2)]).unwrap(),
                AdmissionFitPolicy::ImmediateOnly,
                AdmissionPressureAction::WaitForRelease,
            )
            .unwrap(),
            &lane,
        )
        .unwrap()
    {
        StepResourceAdmissionDecision::Admitted(step) => step,
        _ => panic!("resident busy eager layout must admit"),
    };

    let second_sequence = admitted_sequence(&harness.root, "busy-cache-second");
    let second_session = second_sequence.open_session().unwrap();
    let second_batch = ExecutionBatchParticipants::new(vec![Arc::clone(&second_session)]).unwrap();
    let second_request = StepResourceAdmissionRequest::new(
        second_batch.bind_work_shape(vec![token_span(1)]).unwrap(),
        AdmissionFitPolicy::ImmediateOnly,
        AdmissionPressureAction::WaitForRelease,
    )
    .unwrap();
    let deferred = match second_batch
        .try_begin_step(second_request.clone(), &lane)
        .unwrap()
    {
        StepResourceAdmissionDecision::BackingDeferred(deferred) => deferred,
        _ => panic!("busy alternate eager layout must defer physical backing"),
    };
    let DynamicDeferredMaintenanceOutcome::WaitForRelease {
        current_epochs: _,
        wait_condition,
        pressure,
        maintenance_boundary: _,
    } = deferred.maintain().unwrap()
    else {
        panic!("busy eager backing must become typed pool pressure")
    };
    let pool_pressure = pressure
        .pool_resident()
        .expect("busy cache pressure must identify its resident pool");
    assert_eq!(pool_pressure.pool_id(), &harness.pool_ids[0]);
    assert_eq!(pool_pressure.requested_bytes(), 64);
    assert_eq!(pool_pressure.resident_bytes(), 128);
    assert_eq!(pool_pressure.maximum_resident_bytes(), 128);
    let waiter = harness
        .root
        .register_capacity_waiter(&wait_condition)
        .unwrap();
    assert!(!waiter.recheck().unwrap().should_retry());
    assert_eq!(runtime.allocate_calls(), allocations_before);

    first_step.try_retire_normal().unwrap();
    assert!(waiter.recheck().unwrap().should_retry());
    assert!(matches!(
        deferred.maintain().unwrap(),
        DynamicDeferredMaintenanceOutcome::RetryAdmission { .. }
    ));
    drop(deferred);
    let second_step = match second_batch.try_begin_step(second_request, &lane).unwrap() {
        StepResourceAdmissionDecision::Admitted(step) => step,
        _ => panic!("released eager backing must admit the waiting alternate layout"),
    };
    assert_eq!(runtime.allocate_calls(), allocations_before);

    second_step.try_retire_normal().unwrap();
    first_session.try_complete().unwrap();
    second_session.try_complete().unwrap();
    drop(waiter);
    drop(first_batch);
    drop(second_batch);
    drop(first_session);
    drop(second_session);
    drop(first_sequence);
    drop(second_sequence);
    drop(lane);
    close_dynamic_test_root(harness.root);
}

#[test]
fn plan_budget_pressure_rebalances_idle_chunks_across_pools() {
    let donor_catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        '2',
        1,
        128,
        TestDemand::Fixed,
    );
    let target_catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        '3',
        1,
        128,
        TestDemand::Fixed,
    );
    let donor_pool_id = donor_catalog.pool_id.clone();
    let target_pool_id = target_catalog.pool_id.clone();
    let catalog = combine_catalogs(&[donor_catalog, target_catalog]);
    let runtime = new_runtime(&catalog, 192);
    let harness = harness(Arc::clone(&runtime), catalog, 192, false);
    let maintenance = &harness.root.maintenance_controller;
    maintenance.initialize_pool(&donor_pool_id).unwrap();
    let prepared = harness
        .root
        .ensure_pool_residency(BTreeMap::from([(donor_pool_id.clone(), 128)]))
        .unwrap();
    let donor_growth = &prepared.growths()[0];
    maintenance.initialize_pool(&target_pool_id).unwrap();
    let target_pool = Arc::clone(&harness.root.dynamic_pools.pools[&target_pool_id]);
    let held_target = claim_size(&harness.root.dynamic_pools, &target_pool, 64);
    let request = evaluated_request(&target_pool, 64);
    let BackingPrepareDecision::Deferred(deferred) = harness
        .root
        .dynamic_pools
        .prepare_claim(std::slice::from_ref(&request))
        .unwrap()
    else {
        panic!("occupied target backing must defer under the exact plan budget")
    };
    let device_epochs_before = harness
        .root
        .dynamic_pools
        .budget
        .availability_snapshot()
        .unwrap();

    let DynamicDeferredMaintenanceOutcome::Maintained(growth) =
        maintenance.maintain_for_live_deferred(&deferred).unwrap()
    else {
        panic!("idle donor residency must be rebalanced into the blocked target pool")
    };
    assert_eq!(growth.growths().len(), 1);
    assert_eq!(growth.growths()[0].pool_id(), &target_pool_id);
    assert_eq!(growth.growths()[0].chunk_bytes(), 64);
    let rebalance = growth
        .rebalance()
        .expect("cross-pool maintenance must expose its reclaim receipt");
    assert_eq!(rebalance.reclaimed_chunks(), 1);
    assert_eq!(rebalance.reclaimed_bytes(), 64);
    assert_eq!(rebalance.pools().len(), 1);
    assert_eq!(rebalance.pools()[0].pool_id(), &donor_pool_id);
    assert_eq!(
        rebalance.pools()[0].chunks(),
        std::slice::from_ref(donor_growth.chunk())
    );
    assert_eq!(rebalance.pools()[0].published_capacity_bytes(), 64);
    let boundary = growth
        .maintenance_boundary()
        .expect("pressure-driven growth must retain its pre-mutation boundary");
    assert_eq!(
        boundary.schema_version(),
        DYNAMIC_POOL_MAINTENANCE_BOUNDARY_SCHEMA_VERSION
    );
    assert!(boundary.reclaim_attempted());
    assert!(boundary.pressure().device_capacity().is_some());
    assert!(boundary.reclaim_sufficient());
    assert_eq!(boundary.selected_bytes(), rebalance.reclaimed_bytes());
    assert_eq!(boundary.selected_chunks(), rebalance.pools()[0].chunks());
    assert_eq!(boundary.pressure().requested_bytes(), 64);
    assert_eq!(boundary.pressure().available_bytes(), 0);
    assert_eq!(boundary.reclaim_candidate_chunks(), 2);
    assert_eq!(boundary.reclaim_candidate_bytes(), 128);
    let donor_boundary = boundary
        .pools()
        .iter()
        .find(|pool| pool.pool_id() == &donor_pool_id)
        .unwrap();
    assert!(!donor_boundary.excluded_from_reclaim());
    assert_eq!(donor_boundary.logical_used_bytes(), 0);
    assert_eq!(donor_boundary.reclaimable_bytes(), 64);
    let donor_chunk = donor_boundary
        .chunks()
        .iter()
        .find(|chunk| chunk.identity() == donor_growth.chunk())
        .unwrap();
    assert!(donor_chunk.reclaim_candidate());
    assert_eq!(donor_chunk.external_references(), 0);
    assert!(donor_chunk.full_extent_available());
    assert!(donor_chunk.resident_floor_allows_reclaim());
    let serialized_rebalance = serde_json::to_value(rebalance).unwrap();
    assert_eq!(
        serialized_rebalance["pools"][0]["pool_id"],
        json!(donor_pool_id.as_str())
    );
    assert_eq!(
        serialized_rebalance["pools"][0]["chunks"][0]["ordinal"],
        json!(donor_growth.chunk().ordinal())
    );
    assert_eq!(
        serialized_rebalance["pools"][0]["chunks"][0]["generation"],
        json!(donor_growth.chunk().generation())
    );
    assert!(rebalance.plan_device_capacity_epoch() > device_epochs_before.plan_epoch());
    assert!(rebalance.process_device_capacity_epoch() > device_epochs_before.process_epoch());

    let status = maintenance.status().unwrap();
    let donor = status
        .pools()
        .iter()
        .find(|pool| pool.pool_id() == &donor_pool_id)
        .unwrap();
    let target = status
        .pools()
        .iter()
        .find(|pool| pool.pool_id() == &target_pool_id)
        .unwrap();
    assert_eq!(donor.resident_bytes(), 64);
    assert_eq!(donor.resident_chunks(), 1);
    assert_eq!(target.resident_bytes(), 128);
    assert_eq!(target.resident_chunks(), 2);
    assert_eq!(status.budget_claimed_bytes(), 192);
    assert_eq!(status.process_claimed_bytes(), 192);
    assert_eq!(runtime.allocate_calls(), 4);

    drop(held_target);
    let BackingPrepareDecision::Prepared(prepared) = harness
        .root
        .dynamic_pools
        .prepare_claim(std::slice::from_ref(&request))
        .unwrap()
    else {
        panic!("rebalanced target pool must satisfy the original claim")
    };
    drop(prepared.commit());
}

fn idle_target_replacement_harness(
    chunks: &[u64],
    capacity: u64,
    resource_count: usize,
) -> Harness {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'e',
        resource_count,
        capacity,
        TestDemand::Tokens,
    );
    let runtime = new_runtime(&catalog, capacity);
    let h = harness(runtime, catalog, capacity, false);
    for &bytes in chunks {
        h.root
            .maintenance_controller
            .grow_pool(&h.pool_ids[0], bytes)
            .unwrap();
    }
    h
}

#[test]
fn idle_target_replacement_admits_larger_frontier_and_keeps_previous_extent() {
    // Reduced analogue of progressively larger scratch buckets: the total
    // free space is sufficient, but no old extent can hold the new wave.
    let h = idle_target_replacement_harness(&[128, 160, 192, 192], 800, 2);
    let pool = Arc::clone(&h.root.dynamic_pools.pools[&h.pool_ids[0]]);
    let request = evaluated_request(&pool, 320);
    let BackingPrepareDecision::Deferred(deferred) =
        h.root.dynamic_pools.prepare_claim(&[request]).unwrap()
    else {
        panic!("separate idle chunks cannot hold a larger contiguous wave")
    };
    let DynamicDeferredMaintenanceOutcome::Maintained(growth) = h
        .root
        .maintenance_controller
        .maintain_for_live_deferred(&deferred)
        .unwrap()
    else {
        panic!("redundant target chunks must release the exact growth deficit")
    };
    let rebalance = growth.rebalance().unwrap();
    assert_eq!(rebalance.reclaimed_bytes(), 192);
    assert_eq!(rebalance.reclaimed_chunks(), 1);
    let boundary = &growth.maintenance_boundary().unwrap().pools()[0];
    assert!(!boundary.protected_packing_satisfied());
    let keeper = boundary.idle_target_replacement_kept_chunk().unwrap();
    assert!(!rebalance.pools()[0].chunks().contains(keeper));
    assert!(pool
        .state
        .lock()
        .unwrap()
        .chunks
        .contains_key(&keeper.ordinal()));
    // Fresh physical admission, not the maintenance receipt, grants both
    // the requested larger frontier and the previously available extent.
    let larger = claim_size(&h.root.dynamic_pools, &pool, 320);
    let previous = claim_size(&h.root.dynamic_pools, &pool, 192);
    drop((larger, previous));
    let state = pool.state.lock().unwrap();
    assert_eq!(state.resident_bytes, 800);
    assert_eq!(state.allocator.free_bytes, 800);
}

#[test]
fn idle_target_replacement_preserves_live_partial_referenced_and_multi_claim_pools() {
    for blocked in ["live", "partial", "reference", "multiple claims"] {
        let h = idle_target_replacement_harness(&[128, 160, 192, 192], 800, 2);
        let pool = Arc::clone(&h.root.dynamic_pools.pools[&h.pool_ids[0]]);
        let held = match blocked {
            "live" => Some(claim_size(&h.root.dynamic_pools, &pool, 128)),
            "partial" => Some(claim_size(&h.root.dynamic_pools, &pool, 16)),
            _ => None,
        };
        let referenced = (blocked == "reference").then(|| {
            Arc::clone(
                &pool
                    .state
                    .lock()
                    .unwrap()
                    .chunks
                    .values()
                    .next()
                    .unwrap()
                    .backing,
            )
        });
        let mut requests = vec![evaluated_request(&pool, 320)];
        if blocked == "multiple claims" {
            requests.push(evaluated_descriptor_request(&pool, 1, 16));
        }
        let BackingPrepareDecision::Deferred(deferred) =
            h.root.dynamic_pools.prepare_claim(&requests).unwrap()
        else {
            panic!("{blocked}: the larger contiguous wave must defer")
        };
        let before = h.root.maintenance_controller.status().unwrap();
        assert!(
            matches!(
                h.root
                    .maintenance_controller
                    .maintain_for_live_deferred(&deferred)
                    .unwrap(),
                DynamicDeferredMaintenanceOutcome::WaitForRelease { .. }
            ),
            "{blocked}"
        );
        assert_eq!(
            h.root.maintenance_controller.status().unwrap(),
            before,
            "{blocked}"
        );
        drop((held, referenced));
    }
}

#[test]
fn idle_target_replacement_keeps_minimum_and_never_reclaims_insufficient_subset() {
    for (chunks, capacity, resources, request_bytes) in [
        // No single old extent preserves the compiled runnable minimum.
        (vec![128, 128, 128], 512, 3, 256),
        // All redundant chunks together still cannot pay for the new claim.
        (vec![128, 160, 192], 512, 2, 512),
    ] {
        let h = idle_target_replacement_harness(&chunks, capacity, resources);
        let pool = Arc::clone(&h.root.dynamic_pools.pools[&h.pool_ids[0]]);
        let request = evaluated_request(&pool, request_bytes);
        let BackingPrepareDecision::Deferred(deferred) =
            h.root.dynamic_pools.prepare_claim(&[request]).unwrap()
        else {
            panic!("larger frontier must defer")
        };
        let before = h.root.maintenance_controller.status().unwrap();
        assert!(matches!(
            h.root
                .maintenance_controller
                .maintain_for_live_deferred(&deferred)
                .unwrap(),
            DynamicDeferredMaintenanceOutcome::WaitForRelease { .. }
        ));
        assert_eq!(h.root.maintenance_controller.status().unwrap(), before);
    }
}

#[test]
fn idle_target_replacement_allocation_failure_keeps_old_frontier_and_releases_grant() {
    let h = idle_target_replacement_harness(&[128, 160, 192, 192], 800, 2);
    let pool = Arc::clone(&h.root.dynamic_pools.pools[&h.pool_ids[0]]);
    let request = evaluated_request(&pool, 320);
    let BackingPrepareDecision::Deferred(deferred) =
        h.root.dynamic_pools.prepare_claim(&[request]).unwrap()
    else {
        panic!("larger frontier must defer")
    };
    let runtime = &h.runtime;
    runtime.fail_on_call(runtime.allocate_calls() + 1);
    assert!(h
        .root
        .maintenance_controller
        .maintain_for_live_deferred(&deferred)
        .is_err());
    let previous = claim_size(&h.root.dynamic_pools, &pool, 192);
    drop(previous);
    let state = pool.state.lock().unwrap();
    assert_eq!(state.resident_bytes, 480);
    assert_eq!(state.pending_growth_bytes, 0);
    assert_eq!(
        h.root
            .dynamic_pools
            .budget
            .account
            .state
            .lock()
            .unwrap()
            .usage
            .claimed_bytes,
        state.resident_bytes
    );
    drop(state);
    runtime.fail_on_call(0);
    assert!(matches!(
        h.root
            .maintenance_controller
            .maintain_for_live_deferred(&deferred)
            .unwrap(),
        DynamicDeferredMaintenanceOutcome::Maintained(_)
    ));
    drop(claim_size(&h.root.dynamic_pools, &pool, 320));
}

#[test]
fn idle_target_replacement_rechecks_budget_after_a_competing_reservation() {
    let h = idle_target_replacement_harness(&[128, 160, 192, 192], 800, 2);
    let pools = &h.root.dynamic_pools;
    let pool = Arc::clone(&pools.pools[&h.pool_ids[0]]);
    let request = evaluated_request(&pool, 320);
    let BackingPrepareDecision::Deferred(deferred) = pools.prepare_claim(&[request]).unwrap()
    else {
        panic!("larger frontier must defer")
    };
    let pressure = match DeviceCapacityReservation::reserve(&pools.budget, 320) {
        Err(VNextError::DeviceCapacityUnavailable(pressure)) => pressure,
        _ => panic!("the original growth must exceed available device budget"),
    };
    let rebalanced = pools
        .reclaim_idle_chunks_for_pressure(
            &pressure,
            pools.budget.availability_snapshot().unwrap(),
            &[pool.domain.domain_id],
            deferred.protected_immediate(),
            deferred.protected_packing_envelopes(),
        )
        .unwrap();
    assert!(rebalanced.rebalance.is_some());
    // Interleave another real reservation after reclaim and before the
    // maintenance retry. Reclaim is not a permit for the pending allocation.
    let competing = DeviceCapacityReservation::reserve(&pools.budget, 320).unwrap();
    let before = h.root.maintenance_controller.status().unwrap();
    assert!(matches!(
        h.root
            .maintenance_controller
            .maintain_for_live_deferred(&deferred)
            .unwrap(),
        DynamicDeferredMaintenanceOutcome::WaitForRelease { .. }
    ));
    assert_eq!(h.root.maintenance_controller.status().unwrap(), before);
    drop(claim_size(pools, &pool, 192));
    drop(competing);
    assert!(matches!(
        h.root
            .maintenance_controller
            .maintain_for_live_deferred(&deferred)
            .unwrap(),
        DynamicDeferredMaintenanceOutcome::Maintained(_)
    ));
    drop(claim_size(pools, &pool, 320));
}

#[test]
fn rebalance_preserves_physical_occupancy_plus_pending_bundle_demand() {
    let first_catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'a',
        1,
        128,
        TestDemand::Fixed,
    );
    let second_catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'b',
        1,
        128,
        TestDemand::Fixed,
    );
    let first_pool_id = first_catalog.pool_id.clone();
    let second_pool_id = second_catalog.pool_id.clone();
    let catalog = combine_catalogs(&[first_catalog, second_catalog]);
    let runtime = new_runtime(&catalog, 192);
    let harness = harness(runtime, catalog, 192, false);
    let maintenance = &harness.root.maintenance_controller;
    maintenance.initialize_pool(&first_pool_id).unwrap();
    maintenance.initialize_pool(&second_pool_id).unwrap();
    maintenance.grow_pool(&second_pool_id, 64).unwrap();

    let first_pool = Arc::clone(&harness.root.dynamic_pools.pools[&first_pool_id]);
    let second_pool = Arc::clone(&harness.root.dynamic_pools.pools[&second_pool_id]);
    let held_first = claim_size(&harness.root.dynamic_pools, &first_pool, 64);
    let held_second = claim_size(&harness.root.dynamic_pools, &second_pool, 64);
    let requests = vec![
        evaluated_request(&first_pool, 64),
        evaluated_request(&second_pool, 64),
    ];

    let BackingPrepareDecision::Deferred(deferred) =
        harness.root.dynamic_pools.prepare_claim(&requests).unwrap()
    else {
        panic!("the occupied first pool must defer the two-pool bundle")
    };
    assert_eq!(deferred.blockers().len(), 1);
    assert_eq!(deferred.blockers()[0].pool_id(), &first_pool_id);
    assert_eq!(
        deferred
            .protected_immediate()
            .units_for(first_pool.domain.domain_id)
            .unwrap()
            .get(),
        64
    );
    assert_eq!(
        deferred
            .protected_immediate()
            .units_for(second_pool.domain.domain_id)
            .unwrap()
            .get(),
        64
    );
    let before = maintenance.status().unwrap();

    let DynamicDeferredMaintenanceOutcome::WaitForRelease {
        maintenance_boundary: Some(blocked_boundary),
        ..
    } = maintenance.maintain_for_live_deferred(&deferred).unwrap()
    else {
        panic!("live donor must expose the exact blocked maintenance boundary")
    };
    assert!(!blocked_boundary.reclaim_sufficient());
    assert_eq!(blocked_boundary.selected_bytes(), 0);
    assert_eq!(blocked_boundary.reclaim_candidate_chunks(), 0);
    let live_excess = blocked_boundary
        .pools()
        .iter()
        .find(|pool| pool.pool_id() == &second_pool_id)
        .unwrap()
        .chunks()
        .iter()
        .find(|chunk| chunk.live_segments() != 0 && chunk.bytes() == 64)
        .unwrap();
    assert!(!live_excess.reclaim_candidate());
    assert!(live_excess.live_segments() > 0);
    assert_eq!(maintenance.status().unwrap(), before);

    drop(held_second);
    let DynamicDeferredMaintenanceOutcome::Maintained(growth) =
        maintenance.maintain_for_live_deferred(&deferred).unwrap()
    else {
        panic!("the exact physical release must make the protected bundle maintainable")
    };
    assert_eq!(growth.growths().len(), 1);
    assert_eq!(growth.growths()[0].pool_id(), &first_pool_id);
    let rebalance = growth
        .rebalance()
        .expect("released donor capacity must be rebalanced into the blocked pool");
    assert_eq!(rebalance.pools().len(), 1);
    assert_eq!(rebalance.pools()[0].pool_id(), &second_pool_id);
    let BackingPrepareDecision::Prepared(prepared) =
        harness.root.dynamic_pools.prepare_claim(&requests).unwrap()
    else {
        panic!("maintained capacity must prepare the complete protected bundle")
    };
    drop(prepared.commit());

    drop(held_first);
}

#[test]
fn rebalance_preserves_contiguous_packability_for_pending_bundle() {
    let donor_catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'c',
        1,
        192,
        TestDemand::Fixed,
    );
    let target_catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'd',
        1,
        128,
        TestDemand::Fixed,
    );
    let donor_pool_id = donor_catalog.pool_id.clone();
    let target_pool_id = target_catalog.pool_id.clone();
    let catalog = combine_catalogs(&[donor_catalog, target_catalog]);
    let runtime = new_runtime(&catalog, 256);
    let harness = harness(runtime, catalog, 256, false);
    let maintenance = &harness.root.maintenance_controller;
    maintenance.initialize_pool(&donor_pool_id).unwrap();
    maintenance.grow_pool(&donor_pool_id, 64).unwrap();
    maintenance.grow_pool(&donor_pool_id, 64).unwrap();
    maintenance.initialize_pool(&target_pool_id).unwrap();

    let donor_pool = Arc::clone(&harness.root.dynamic_pools.pools[&donor_pool_id]);
    let target_pool = Arc::clone(&harness.root.dynamic_pools.pools[&target_pool_id]);

    // Retain two half-chunk claims around one completely idle chunk. The donor
    // has 64 bytes free in aggregate outside that idle chunk, but no remaining
    // contiguous 64-byte extent if maintenance reclaims the idle chunk.
    let donor_first_half = claim_size(&harness.root.dynamic_pools, &donor_pool, 32);
    let donor_released_half = claim_size(&harness.root.dynamic_pools, &donor_pool, 32);
    let donor_middle = claim_size(&harness.root.dynamic_pools, &donor_pool, 64);
    let donor_last_half = claim_size(&harness.root.dynamic_pools, &donor_pool, 32);
    let donor_other_released_half = claim_size(&harness.root.dynamic_pools, &donor_pool, 32);
    drop(donor_released_half);
    drop(donor_middle);
    drop(donor_other_released_half);

    let held_target = claim_size(&harness.root.dynamic_pools, &target_pool, 64);
    let requests = vec![
        evaluated_request(&donor_pool, 64),
        evaluated_request(&target_pool, 64),
    ];
    let BackingPrepareDecision::Deferred(deferred) =
        harness.root.dynamic_pools.prepare_claim(&requests).unwrap()
    else {
        panic!("the occupied target pool must defer the two-pool bundle")
    };
    assert_eq!(deferred.blockers().len(), 1);
    assert_eq!(deferred.blockers()[0].pool_id(), &target_pool_id);
    let before = maintenance.status().unwrap();

    let DynamicDeferredMaintenanceOutcome::WaitForRelease {
        maintenance_boundary: Some(blocked_boundary),
        ..
    } = maintenance.maintain_for_live_deferred(&deferred).unwrap()
    else {
        panic!("live donor must expose the exact blocked maintenance boundary")
    };
    assert!(!blocked_boundary.reclaim_sufficient());
    assert_eq!(blocked_boundary.selected_bytes(), 0);
    assert_eq!(blocked_boundary.reclaim_candidate_chunks(), 0);
    let live_excess = blocked_boundary
        .pools()
        .iter()
        .find(|pool| pool.pool_id() == &donor_pool_id)
        .unwrap()
        .chunks()
        .iter()
        .find(|chunk| chunk.live_segments() != 0 && chunk.bytes() == 64)
        .unwrap();
    assert!(!live_excess.reclaim_candidate());
    assert!(live_excess.live_segments() > 0);
    assert_eq!(maintenance.status().unwrap(), before);

    drop(held_target);
    drop(donor_first_half);
    drop(donor_last_half);
}

#[test]
fn plan_backing_deferral_preserves_lane_stable_bundle_packability() {
    let donor_catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Step,
        'e',
        1,
        192,
        TestDemand::Fixed,
    );
    let target_catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Step,
        'f',
        1,
        128,
        TestDemand::Fixed,
    );
    let donor_pool_id = donor_catalog.pool_id.clone();
    let target_pool_id = target_catalog.pool_id.clone();
    let catalog = combine_catalogs(&[donor_catalog, target_catalog]);
    let bucket = ReusableExecutionBucketSpec::new(
        ReusableExecutionClassId::new("test.two-pool-packing-envelope").unwrap(),
        ReusableExecutionCapacity::new(1, 1, 1).unwrap(),
    )
    .unwrap();
    let mut pool_budgets = vec![
        ReusablePoolWorkspaceBudget::new(donor_pool_id.clone(), 64, 0).unwrap(),
        ReusablePoolWorkspaceBudget::new(target_pool_id.clone(), 64, 0).unwrap(),
    ];
    pool_budgets.sort_by(|left, right| left.pool_id().cmp(right.pool_id()));
    let resolved = ResolvedReusableExecutionBucket::new(bucket.clone(), pool_budgets).unwrap();
    let memory_plan = ReusableExecutionMemoryPlan::new(1, 1, vec![resolved]).unwrap();
    let runtime = new_runtime(&catalog, 256);
    let harness = harness_with_reusable(runtime, catalog, 256, memory_plan);
    let lane = harness.root.create_execution_lane().unwrap();
    let maintenance = &harness.root.maintenance_controller;
    maintenance.initialize_pool(&donor_pool_id).unwrap();
    maintenance.grow_pool(&donor_pool_id, 64).unwrap();
    maintenance.grow_pool(&donor_pool_id, 64).unwrap();
    maintenance.initialize_pool(&target_pool_id).unwrap();

    let donor_pool = Arc::clone(&harness.root.dynamic_pools.pools[&donor_pool_id]);
    let target_pool = Arc::clone(&harness.root.dynamic_pools.pools[&target_pool_id]);
    let donor_first_half = claim_size(&harness.root.dynamic_pools, &donor_pool, 32);
    let donor_released_half = claim_size(&harness.root.dynamic_pools, &donor_pool, 32);
    let donor_middle = claim_size(&harness.root.dynamic_pools, &donor_pool, 64);
    let donor_last_half = claim_size(&harness.root.dynamic_pools, &donor_pool, 32);
    let donor_other_released_half = claim_size(&harness.root.dynamic_pools, &donor_pool, 32);
    drop(donor_released_half);
    drop(donor_middle);
    drop(donor_other_released_half);
    let held_target = claim_size(&harness.root.dynamic_pools, &target_pool, 64);

    let mut donor_request = evaluated_request(&donor_pool, 64);
    donor_request.reusable_execution_bucket_id = Some(bucket.bucket_id().clone());
    let mut target_request = evaluated_request(&target_pool, 64);
    target_request.reusable_execution_bucket_id = Some(bucket.bucket_id().clone());
    let requests = vec![donor_request, target_request];
    let LaneBackingPrepareDecision::Deferred(deferred) = harness
        .root
        .dynamic_pools
        .prepare_lane_stable_claim(&lane, &requests)
        .unwrap()
    else {
        panic!("the occupied target pool must defer the lane-stable bundle")
    };
    let deferral = PlanBackingDeferral::new(Arc::clone(&harness.root), deferred).unwrap();
    let before = maintenance.status().unwrap();
    assert!(matches!(
        deferral.maintain().unwrap(),
        DynamicDeferredMaintenanceOutcome::WaitForRelease { .. }
    ));
    assert_eq!(maintenance.status().unwrap(), before);

    drop(held_target);
    assert!(matches!(
        deferral.maintain().unwrap(),
        DynamicDeferredMaintenanceOutcome::RetryAdmission { .. }
    ));
    drop(deferral);
    let LaneBackingPrepareDecision::Prepared(prepared) = harness
        .root
        .dynamic_pools
        .prepare_lane_stable_claim(&lane, &requests)
        .unwrap()
    else {
        panic!("the exact release must make the lane-stable bundle prepare")
    };
    drop(prepared.commit());

    drop(donor_first_half);
    drop(donor_last_half);
    drop(lane);
    close_dynamic_test_root(harness.root);
}

#[test]
fn live_idle_donor_boundary_waits_then_rebalances_after_exact_release() {
    let donor_catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        '4',
        1,
        128,
        TestDemand::Fixed,
    );
    let target_catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        '5',
        1,
        128,
        TestDemand::Fixed,
    );
    let donor_pool_id = donor_catalog.pool_id.clone();
    let target_pool_id = target_catalog.pool_id.clone();
    let catalog = combine_catalogs(&[donor_catalog, target_catalog]);
    let runtime = new_runtime(&catalog, 192);
    let harness = harness(runtime, catalog, 192, false);
    let maintenance = &harness.root.maintenance_controller;
    maintenance.initialize_pool(&donor_pool_id).unwrap();
    maintenance.grow_pool(&donor_pool_id, 64).unwrap();
    maintenance.initialize_pool(&target_pool_id).unwrap();
    let donor_pool = Arc::clone(&harness.root.dynamic_pools.pools[&donor_pool_id]);
    let target_pool = Arc::clone(&harness.root.dynamic_pools.pools[&target_pool_id]);
    let donor_minimum = claim_size(&harness.root.dynamic_pools, &donor_pool, 64);
    let donor_excess = claim_size(&harness.root.dynamic_pools, &donor_pool, 64);
    let held_target = claim_size(&harness.root.dynamic_pools, &target_pool, 64);
    let request = evaluated_request(&target_pool, 64);
    let BackingPrepareDecision::Deferred(deferred) = harness
        .root
        .dynamic_pools
        .prepare_claim(std::slice::from_ref(&request))
        .unwrap()
    else {
        panic!("full target pool must defer")
    };

    let DynamicDeferredMaintenanceOutcome::WaitForRelease {
        maintenance_boundary: Some(blocked_boundary),
        ..
    } = maintenance.maintain_for_live_deferred(&deferred).unwrap()
    else {
        panic!("live donor must expose the exact blocked maintenance boundary")
    };
    assert!(!blocked_boundary.reclaim_sufficient());
    assert_eq!(blocked_boundary.selected_bytes(), 0);
    assert_eq!(blocked_boundary.reclaim_candidate_chunks(), 0);
    let live_excess = blocked_boundary
        .pools()
        .iter()
        .find(|pool| pool.pool_id() == &donor_pool_id)
        .unwrap()
        .chunks()
        .iter()
        .find(|chunk| chunk.live_segments() != 0 && chunk.bytes() == 64)
        .unwrap();
    assert!(!live_excess.reclaim_candidate());
    assert!(live_excess.live_segments() > 0);
    let blocked = maintenance.status().unwrap();
    assert_eq!(blocked.budget_claimed_bytes(), 192);
    assert_eq!(
        blocked
            .pools()
            .iter()
            .find(|pool| pool.pool_id() == &donor_pool_id)
            .unwrap()
            .resident_chunks(),
        2
    );

    drop(donor_excess);
    let DynamicDeferredMaintenanceOutcome::Maintained(growth) =
        maintenance.maintain_for_live_deferred(&deferred).unwrap()
    else {
        panic!("the exact donor release must make one whole chunk reclaimable")
    };
    assert_eq!(growth.rebalance().unwrap().reclaimed_chunks(), 1);
    assert_eq!(growth.rebalance().unwrap().reclaimed_bytes(), 64);
    let released_boundary = growth.maintenance_boundary().unwrap();
    assert!(released_boundary.reclaim_sufficient());
    assert_eq!(released_boundary.selected_bytes(), 64);
    assert_eq!(released_boundary.reclaim_candidate_chunks(), 1);
    assert_eq!(maintenance.status().unwrap().budget_claimed_bytes(), 192);

    drop(donor_minimum);
    drop(held_target);
}

#[test]
fn insufficient_idle_reclaim_keeps_all_residency_and_returns_typed_wait() {
    let donor_catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        '6',
        1,
        96,
        TestDemand::Fixed,
    );
    let target_catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        '7',
        1,
        128,
        TestDemand::Fixed,
    );
    let donor_pool_id = donor_catalog.pool_id.clone();
    let target_pool_id = target_catalog.pool_id.clone();
    let catalog = combine_catalogs(&[donor_catalog, target_catalog]);
    let runtime = new_runtime(&catalog, 160);
    let harness = harness(runtime, catalog, 160, false);
    let maintenance = &harness.root.maintenance_controller;
    maintenance.initialize_pool(&donor_pool_id).unwrap();
    maintenance.grow_pool(&donor_pool_id, 32).unwrap();
    maintenance.initialize_pool(&target_pool_id).unwrap();
    let target_pool = Arc::clone(&harness.root.dynamic_pools.pools[&target_pool_id]);
    let held_target = claim_size(&harness.root.dynamic_pools, &target_pool, 64);
    let request = evaluated_request(&target_pool, 64);
    let BackingPrepareDecision::Deferred(deferred) = harness
        .root
        .dynamic_pools
        .prepare_claim(std::slice::from_ref(&request))
        .unwrap()
    else {
        panic!("full target pool must defer")
    };
    let before = maintenance.status().unwrap();
    let device_epochs_before = harness
        .root
        .dynamic_pools
        .budget
        .availability_snapshot()
        .unwrap();

    let DynamicDeferredMaintenanceOutcome::WaitForRelease {
        current_epochs: _,
        wait_condition: _,
        pressure,
        maintenance_boundary: Some(boundary),
    } = maintenance.maintain_for_live_deferred(&deferred).unwrap()
    else {
        panic!("a partial donor chunk must not be reclaimed without satisfying the deficit")
    };
    assert_eq!(pressure.requested_bytes(), 64);
    assert_eq!(pressure.available_bytes(), 0);
    assert_eq!(boundary.pressure().requested_bytes(), 64);
    assert_eq!(boundary.reclaim_candidate_chunks(), 1);
    assert_eq!(boundary.reclaim_candidate_bytes(), 32);
    assert_eq!(boundary.selected_bytes(), 32);
    assert_eq!(boundary.selected_chunks().len(), 1);
    assert!(!boundary.reclaim_sufficient());
    let after = maintenance.status().unwrap();
    assert_eq!(after.pools(), before.pools());
    assert_eq!(after.budget_claimed_bytes(), before.budget_claimed_bytes());
    assert_eq!(
        after.process_claimed_bytes(),
        before.process_claimed_bytes()
    );
    let device_epochs_after = harness
        .root
        .dynamic_pools
        .budget
        .availability_snapshot()
        .unwrap();
    assert_eq!(device_epochs_after, device_epochs_before);

    drop(held_target);
}

#[test]
fn initial_bundle_waits_without_partial_request_and_allows_smaller_bypass() {
    let request_catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        '8',
        1,
        256,
        TestDemand::Tokens,
    );
    let sequence_catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Sequence,
        '9',
        1,
        256,
        TestDemand::Tokens,
    );
    let request_pool_id = request_catalog.pool_id.clone();
    let sequence_pool_id = sequence_catalog.pool_id.clone();
    let catalog = combine_catalogs(&[request_catalog, sequence_catalog]);
    let runtime = new_runtime(&catalog, 320);
    let harness = harness(runtime, catalog, 320, false);
    let maintenance = &harness.root.maintenance_controller;
    maintenance.initialize_pool(&request_pool_id).unwrap();
    maintenance.grow_pool(&request_pool_id, 128).unwrap();
    maintenance.initialize_pool(&sequence_pool_id).unwrap();
    maintenance.grow_pool(&sequence_pool_id, 64).unwrap();
    let binding = harness.root.trusted_runtime_binding().unwrap();

    let work_a = work_with_ceiling(1, 1);
    let active = match binding
        .try_admit_initial_sequence(
            RequestResourceAdmissionRequest::new(
                work_a.clone(),
                AdmissionFitPolicy::FullInputMustFit,
                AdmissionPressureAction::WaitForRelease,
            )
            .unwrap(),
            SequenceResourceAdmissionRequest::new(
                work_a,
                AdmissionFitPolicy::FullInputMustFit,
                AdmissionPressureAction::WaitForRelease,
            )
            .unwrap(),
            RunId::new("run/initial-bundle-a").unwrap(),
            RequestIdentity::new("request/initial-bundle-a").unwrap(),
        )
        .unwrap()
    {
        InitialSequenceResourceAdmissionDecision::Admitted(sequence) => sequence,
        _ => panic!("A must occupy one request and sequence slice"),
    };
    let active_status = maintenance.status().unwrap();
    assert!(active_status.pools().iter().all(|pool| {
        let occupancy = pool.live_occupancy();
        occupancy.total().claim_count() == 1
            && occupancy.total().physical_bytes() == pool.resident_bytes() - pool.free_bytes()
            && occupancy.transient().total() == occupancy.total()
            && occupancy.lane_stable().total().claim_count() == 0
            && occupancy.transient().initial_sequence_bundle() == occupancy.total()
    }));
    let before_b = maintenance.status().unwrap();
    let logical_before_b = harness
        .root
        .dynamic_pools
        .logical_admission
        .snapshot()
        .unwrap();

    let work_b = work_with_ceiling(2, 2);
    let deferred = match binding
        .try_admit_initial_sequence(
            RequestResourceAdmissionRequest::new(
                work_b.clone(),
                AdmissionFitPolicy::FullInputMustFit,
                AdmissionPressureAction::WaitForRelease,
            )
            .unwrap(),
            SequenceResourceAdmissionRequest::new(
                work_b,
                AdmissionFitPolicy::FullInputMustFit,
                AdmissionPressureAction::WaitForRelease,
            )
            .unwrap(),
            RunId::new("run/initial-bundle-b").unwrap(),
            RequestIdentity::new("request/initial-bundle-b").unwrap(),
        )
        .unwrap()
    {
        InitialSequenceResourceAdmissionDecision::BackingDeferred(deferred) => deferred,
        _ => panic!("B must wait for its larger sequence backing"),
    };
    assert_eq!(
        deferred.evidence().scope(),
        DynamicBackingClaimScope::InitialSequenceBundle
    );
    let request_domain = harness.root.dynamic_pools.pools[&request_pool_id]
        .domain
        .domain_id;
    let sequence_domain = harness.root.dynamic_pools.pools[&sequence_pool_id]
        .domain
        .domain_id;
    assert_eq!(
        deferred
            .evidence()
            .protected_immediate()
            .units_for(request_domain)
            .unwrap()
            .get(),
        128
    );
    assert_eq!(
        deferred
            .evidence()
            .protected_immediate()
            .units_for(sequence_domain)
            .unwrap()
            .get(),
        128
    );
    let after_b = maintenance.status().unwrap();
    let logical_after_b = harness
        .root
        .dynamic_pools
        .logical_admission
        .snapshot()
        .unwrap();
    assert_eq!(after_b.pools(), before_b.pools());
    assert_eq!(logical_after_b.domains(), logical_before_b.domains());
    assert_eq!(logical_after_b.active_requests(), 1);
    assert_eq!(logical_after_b.active_sequences(), 1);
    assert!(matches!(
        deferred.maintain().unwrap(),
        DynamicDeferredMaintenanceOutcome::WaitForRelease { .. }
    ));

    let work_c = work_with_ceiling(1, 1);
    let bypass = match binding
        .try_admit_initial_sequence(
            RequestResourceAdmissionRequest::new(
                work_c.clone(),
                AdmissionFitPolicy::FullInputMustFit,
                AdmissionPressureAction::WaitForRelease,
            )
            .unwrap(),
            SequenceResourceAdmissionRequest::new(
                work_c,
                AdmissionFitPolicy::FullInputMustFit,
                AdmissionPressureAction::WaitForRelease,
            )
            .unwrap(),
            RunId::new("run/initial-bundle-c").unwrap(),
            RequestIdentity::new("request/initial-bundle-c").unwrap(),
        )
        .unwrap()
    {
        InitialSequenceResourceAdmissionDecision::Admitted(sequence) => sequence,
        _ => panic!("C must bypass B while A remains active"),
    };
    let with_c = harness
        .root
        .dynamic_pools
        .logical_admission
        .snapshot()
        .unwrap();
    assert_eq!(with_c.active_requests(), 2);
    assert_eq!(with_c.active_sequences(), 2);

    drop(deferred);
    drop(bypass);
    drop(active);
    let released_status = maintenance.status().unwrap();
    assert!(released_status
        .pools()
        .iter()
        .all(|pool| pool.live_occupancy().total().claim_count() == 0));
    drop(binding);
    close_dynamic_test_root(harness.root);
}

#[test]
fn plan_budget_wait_retains_staged_parent_and_reuses_released_sequence_backing() {
    let request_catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        '2',
        1,
        128,
        TestDemand::Fixed,
    );
    let sequence_catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Sequence,
        '3',
        1,
        128,
        TestDemand::Fixed,
    );
    let request_pool_id = request_catalog.pool_id.clone();
    let sequence_pool_id = sequence_catalog.pool_id.clone();
    let catalog = combine_catalogs(&[request_catalog, sequence_catalog]);
    let runtime = new_runtime(&catalog, 192);
    let harness = harness(Arc::clone(&runtime), catalog, 192, false);
    harness
        .root
        .maintenance_controller
        .initialize_pool(&request_pool_id)
        .unwrap();
    harness
        .root
        .maintenance_controller
        .initialize_pool(&sequence_pool_id)
        .unwrap();
    harness
        .root
        .maintenance_controller
        .grow_pool(&request_pool_id, 64)
        .unwrap();

    let active = admitted_sequence(&harness.root, "capacity-wait-active");
    let staged = admitted_request(&harness.root, "capacity-wait-staged");
    let admission = SequenceResourceAdmissionRequest::new(
        work(1),
        AdmissionFitPolicy::FullInputMustFit,
        AdmissionPressureAction::WaitForRelease,
    )
    .unwrap();
    let SequenceResourceAdmissionDecision::BackingDeferred(deferred) =
        staged.try_admit_sequence(admission.clone()).unwrap()
    else {
        panic!("active sequence must occupy the staged request's sequence backing")
    };
    assert!(harness
        .root
        .trusted_runtime_binding()
        .unwrap()
        .maintain_request_backing_for_deferred(deferred.evidence())
        .is_err());
    let churned = harness
        .root
        .dynamic_pools
        .logical_admission
        .notify_domain_availability_changed(
            harness.root.dynamic_pools.pools[&request_pool_id]
                .domain
                .domain_id,
        )
        .unwrap();
    assert_ne!(churned, deferred.evidence().epochs());
    let allocations_before = runtime.allocate_calls();
    let DynamicDeferredMaintenanceOutcome::WaitForRelease {
        current_epochs,
        pressure,
        ..
    } = deferred.maintain().unwrap()
    else {
        panic!("retained parent must tolerate unrelated epoch churn")
    };
    assert_eq!(current_epochs, churned);
    assert_eq!(
        pressure.device_capacity().unwrap().scope(),
        &DeviceCapacityPressureScope::PlanBudget
    );
    assert_eq!(runtime.allocate_calls(), allocations_before);

    let retained = deferred.into_parent();
    assert!(Arc::ptr_eq(&retained, &staged));
    drop(active);
    let released_epochs = harness
        .root
        .dynamic_pools
        .logical_admission
        .epochs()
        .unwrap();
    assert!(released_epochs.capacity_epoch() > current_epochs.capacity_epoch());
    let admitted = match retained.try_admit_sequence(admission).unwrap() {
        SequenceResourceAdmissionDecision::Admitted(sequence) => sequence,
        _ => panic!("retained staged parent must reuse released sequence backing"),
    };
    assert_eq!(runtime.allocate_calls(), allocations_before);

    drop(admitted);
    drop(retained);
    drop(staged);
    close_dynamic_test_root(harness.root);
}

#[test]
fn capacity_waiter_retains_root_and_close_rejects_new_work() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'a',
        1,
        256,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 512);
    let harness = harness(runtime, catalog, 512, false);
    let binding = harness.root.trusted_runtime_binding().unwrap();
    let deferred = match binding
        .try_admit_request(
            request_admission(),
            RunId::new("run/close-waiter").unwrap(),
            RequestIdentity::new("request/close-waiter").unwrap(),
        )
        .unwrap()
    {
        RequestResourceAdmissionDecision::BackingDeferred(deferred) => deferred,
        _ => panic!("zero-resident pool must defer before waiter registration"),
    };
    let waiter = deferred.register_waiter().unwrap();
    drop(binding);

    let first_close = match PlanRuntimeResources::close(harness.root) {
        Ok(outcome) => outcome,
        Err(failure) => panic!("no-static root close failed: {:?}", failure.failure()),
    };
    let root = match first_close {
        PlanRuntimeCloseOutcome::Referenced {
            resources,
            strong_count,
            ..
        } => {
            assert_eq!(strong_count, 3);
            resources
        }
        PlanRuntimeCloseOutcome::Closed(_) => {
            panic!("capacity waiter must retain the owning root")
        }
    };
    assert!(root.is_closing());
    assert!(root.trusted_runtime_binding().is_err());
    assert!(deferred.maintain().is_err());
    assert!(matches!(
        waiter.recheck(),
        Err(VNextError::InvalidExecutionPlan { reason })
            if reason == "closing plan runtime cannot recheck a capacity waiter"
    ));
    drop(waiter);
    drop(deferred);

    let final_close = match PlanRuntimeResources::close(root) {
        Ok(outcome) => outcome,
        Err(failure) => panic!("no-static root close retry failed: {:?}", failure.failure()),
    };
    match final_close {
        PlanRuntimeCloseOutcome::Closed(receipt) => {
            assert_eq!(receipt.released_static_resources(), 0)
        }
        PlanRuntimeCloseOutcome::Referenced { .. } => {
            panic!("released waiter must allow the owning root to close")
        }
    }
}

#[test]
fn device_buffer_retention_keeps_plan_root_referenced_until_release() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Sequence,
        'e',
        1,
        64,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 128);
    let harness = harness(runtime, catalog, 128, false);
    harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();
    let sequence = admitted_sequence(&harness.root, "plan-root-retention");
    let retention = sequence.device_buffer_retention();
    drop(sequence);

    let root = match PlanRuntimeResources::close(harness.root) {
        Ok(PlanRuntimeCloseOutcome::Referenced {
            resources,
            strong_count,
            ..
        }) => {
            assert_eq!(strong_count, 2);
            resources
        }
        Ok(PlanRuntimeCloseOutcome::Closed(_)) => {
            panic!("live device buffer retention unexpectedly allowed root close")
        }
        Err(failure) => panic!("retained root close failed: {:?}", failure.failure()),
    };

    drop(retention);
    close_dynamic_test_root(root);
}

#[tokio::test(flavor = "current_thread")]
async fn closing_root_wakes_capacity_waiter_without_lost_notification() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'b',
        1,
        256,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 512);
    let harness = harness(runtime, catalog, 512, false);
    let binding = harness.root.trusted_runtime_binding().unwrap();
    let deferred = match binding
        .try_admit_request(
            request_admission(),
            RunId::new("run/async-close-waiter").unwrap(),
            RequestIdentity::new("request/async-close-waiter").unwrap(),
        )
        .unwrap()
    {
        RequestResourceAdmissionDecision::BackingDeferred(deferred) => deferred,
        _ => panic!("zero-resident pool must defer before async waiter registration"),
    };
    let waiter = deferred.register_waiter().unwrap();
    drop(binding);
    let task = tokio::spawn(waiter.wait_for_change());

    let root = match PlanRuntimeResources::close(harness.root) {
        Ok(PlanRuntimeCloseOutcome::Referenced { resources, .. }) => resources,
        Ok(PlanRuntimeCloseOutcome::Closed(_)) => {
            panic!("live async waiter unexpectedly allowed root close")
        }
        Err(failure) => panic!("no-static root close failed: {:?}", failure.failure()),
    };
    let result = tokio::time::timeout(std::time::Duration::from_secs(1), task)
        .await
        .expect("close must wake the capacity waiter within the bounded timeout")
        .expect("capacity waiter task must not panic");
    assert!(matches!(
        result,
        Err(VNextError::InvalidExecutionPlan { reason })
            if reason == "closing plan runtime cancelled its capacity waiter"
    ));
    drop(deferred);

    let final_close = match PlanRuntimeResources::close(root) {
        Ok(outcome) => outcome,
        Err(failure) => panic!("final waiter close failed: {:?}", failure.failure()),
    };
    match final_close {
        PlanRuntimeCloseOutcome::Closed(receipt) => {
            assert_eq!(receipt.released_static_resources(), 0)
        }
        PlanRuntimeCloseOutcome::Referenced { .. } => {
            panic!("woken waiter retained the root after its future completed")
        }
    }
}

#[test]
fn last_sequence_owner_sync_failure_retains_exact_resources_for_retry() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Sequence,
        'f',
        1,
        64,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 128);
    let harness = harness(Arc::clone(&runtime), catalog, 128, false);
    harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();
    let sequence = admitted_sequence(&harness.root, "last-owner-sync-failure");
    let mut stream = sequence.create_execution_stream().unwrap();
    let permit = sequence.activate(&mut stream).unwrap();
    drop(permit);
    runtime.fail_synchronize(1);

    drop(sequence);
    drop(stream);
    assert_eq!(runtime.synchronize_calls(), 0);
    assert_eq!(runtime.stream_drops(), 0);
    assert_eq!(harness.root.deferred_cleanup_status().pending(), 1);
    let first_cleanup = harness.root.maintain_deferred_cleanups(1).unwrap();
    assert_eq!(first_cleanup.retryable(), 1);
    assert_eq!(first_cleanup.status_after().pending(), 1);
    assert_eq!(runtime.synchronize_calls(), 1);
    assert_eq!(runtime.stream_drops(), 0);
    let status = harness.root.maintenance_controller.status().unwrap();
    assert_eq!(status.pools()[0].live_segments(), 1);
    assert_eq!(status.budget_claimed_bytes(), 64);
    assert_eq!(
        harness
            .root
            .dynamic_pools
            .logical_admission
            .snapshot()
            .unwrap()
            .active_sequences(),
        1
    );

    let resources = match PlanRuntimeResources::close(harness.root) {
        Ok(PlanRuntimeCloseOutcome::Referenced {
            resources,
            strong_count,
            deferred_cleanup,
        }) => {
            assert!(strong_count >= 2);
            assert!(resources.is_closing());
            assert_eq!(deferred_cleanup.pending(), 1);
            resources
        }
        Ok(PlanRuntimeCloseOutcome::Closed(_)) => {
            panic!("failed last-owner recovery released its leaked backing/root")
        }
        Err(failure) => panic!("referenced close failed: {:?}", failure.failure()),
    };
    let second_cleanup = resources.maintain_deferred_cleanups(1).unwrap();
    assert_eq!(second_cleanup.completed(), 1);
    assert_eq!(second_cleanup.status_after().pending(), 0);
    assert_eq!(runtime.synchronize_calls(), 2);
    assert_eq!(runtime.stream_drops(), 1);
    assert_eq!(
        resources
            .dynamic_pools
            .logical_admission
            .snapshot()
            .unwrap()
            .active_sequences(),
        0
    );
    close_dynamic_test_root(resources);
}

#[test]
fn lifecycle_gate_linearizes_maintenance_before_close() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'c',
        1,
        256,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 512);
    let harness = harness(Arc::clone(&runtime), catalog, 512, false);
    let binding = harness.root.trusted_runtime_binding().unwrap();
    let deferred = match binding
        .try_admit_request(
            request_admission(),
            RunId::new("run/lifecycle-race").unwrap(),
            RequestIdentity::new("request/lifecycle-race").unwrap(),
        )
        .unwrap()
    {
        RequestResourceAdmissionDecision::BackingDeferred(deferred) => deferred,
        _ => panic!("zero-resident pool must defer before lifecycle race"),
    };
    drop(binding);

    let entered = Arc::new(std::sync::Barrier::new(DYNAMIC_POOL_CONCURRENT_WORKERS + 1));
    let close_attempting = Arc::new(std::sync::Barrier::new(DYNAMIC_POOL_CONCURRENT_WORKERS + 1));
    let close_returned = Arc::new(AtomicBool::new(false));
    runtime.set_allocation_rendezvous(Arc::clone(&entered), Arc::clone(&close_attempting));
    runtime.set_close_returned_probe(Arc::clone(&close_returned));

    let root = harness.root;
    let (maintenance, close) = std::thread::scope(|scope| {
        let close_root = Arc::clone(&root);
        let close_returned = Arc::clone(&close_returned);
        let worker = std::thread::Builder::new()
            .name("vnext-plan-runtime-close-racer".to_owned())
            .spawn_scoped(scope, move || {
                entered.wait();
                close_attempting.wait();
                let close = PlanRuntimeResources::close(close_root);
                close_returned.store(true, Ordering::Release);
                close
            })
            .expect("the single bounded close-race worker starts");
        let maintenance = deferred.maintain();
        let close = worker
            .join()
            .expect("the bounded close-race worker does not panic");
        (maintenance, close)
    });
    assert!(matches!(
        maintenance.unwrap(),
        DynamicDeferredMaintenanceOutcome::Maintained(_)
    ));
    assert!(!runtime.observed_close_return_during_allocation());
    let closing_root = match close {
        Ok(PlanRuntimeCloseOutcome::Referenced { resources, .. }) => resources,
        Ok(PlanRuntimeCloseOutcome::Closed(_)) => {
            panic!("caller root must retain the plan after the racing close")
        }
        Err(failure) => panic!("racing close failed: {:?}", failure.failure()),
    };
    assert!(closing_root.is_closing());
    assert!(closing_root.trusted_runtime_binding().is_err());
    assert!(deferred.maintain().is_err());
    drop(deferred);
    drop(root);
    match PlanRuntimeResources::close(closing_root) {
        Ok(PlanRuntimeCloseOutcome::Closed(_)) => {}
        Ok(PlanRuntimeCloseOutcome::Referenced { .. }) => {
            panic!("completed maintenance retained an unexpected root reference")
        }
        Err(failure) => panic!("final close failed: {:?}", failure.failure()),
    }
}

#[test]
fn quiescent_sequence_abort_is_one_terminal_transition() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Sequence,
        'f',
        1,
        64,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 128);
    let harness = harness(runtime, catalog, 128, false);
    let _initialization = harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();
    let sequence = admitted_sequence(&harness.root, "quiescent-atomic-abort");
    let session = sequence.open_session().unwrap();

    let terminal = session.try_abort_if_quiescent().unwrap();

    assert_eq!(
        terminal.disposition(),
        SequenceSessionTerminalDisposition::Aborted
    );
    assert!(session.request_cancel().is_err());
    drop(terminal);
    drop(session);
    drop(sequence);
    close_dynamic_test_root(harness.root);
}

#[test]
fn sequence_session_source_permanently_rejects_legacy_activation() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Sequence,
        'd',
        1,
        64,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 128);
    let harness = harness(runtime, catalog, 128, false);
    let _initialization = harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();
    let sequence = admitted_sequence(&harness.root, "session-source-seal");
    let mut stream = sequence.create_execution_stream().unwrap();
    let session = sequence.open_session().unwrap();

    expect_authority_source_rejection(sequence.activate(&mut stream), "sequence sessions");
    session.request_cancel().unwrap();
    let terminal = session.try_abort().unwrap();
    assert_eq!(
        terminal.disposition(),
        SequenceSessionTerminalDisposition::Aborted
    );
    expect_authority_source_rejection(sequence.activate(&mut stream), "sequence sessions");

    drop(terminal);
    drop(session);
    drop(stream);
    drop(sequence);
    close_dynamic_test_root(harness.root);
}

#[test]
fn legacy_source_permanently_rejects_sessions_after_every_terminal_path() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Sequence,
        'e',
        1,
        64,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 128);
    let harness = harness(runtime, catalog, 128, false);
    let _initialization = harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();

    let completed_sequence = admitted_sequence(&harness.root, "legacy-completed-source-seal");
    let mut completed_stream = completed_sequence.create_execution_stream().unwrap();
    let permit = completed_sequence.activate(&mut completed_stream).unwrap();
    expect_authority_source_rejection(completed_sequence.open_session(), "legacy streams");
    let completion = permit.synchronize().unwrap().complete().unwrap();
    expect_authority_source_rejection(completed_sequence.open_session(), "legacy streams");
    drop(completion);
    drop(completed_stream);
    drop(completed_sequence);

    let abandoned_sequence = admitted_sequence(&harness.root, "legacy-abandoned-source-seal");
    let mut abandoned_stream = abandoned_sequence.create_execution_stream().unwrap();
    let permit = abandoned_sequence.activate(&mut abandoned_stream).unwrap();
    drop(permit);
    expect_authority_source_rejection(abandoned_sequence.open_session(), "legacy streams");
    drop(abandoned_stream);
    let recovery = abandoned_sequence.recover_abandoned_sequence().unwrap();
    assert_eq!(
        recovery.disposition(),
        ActiveSequenceAbortDisposition::SynchronizedAndPoisoned
    );
    drop(recovery);
    drop(abandoned_sequence);
    close_dynamic_test_root(harness.root);
}

#[test]
fn sequence_authority_source_race_admits_exactly_one_source() {
    assert_eq!(DYNAMIC_POOL_CONCURRENT_WORKERS, 1);
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Sequence,
        'f',
        1,
        64,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 128);
    let harness = harness(runtime, catalog, 128, false);
    let _initialization = harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();
    let sequence = admitted_sequence(&harness.root, "authority-source-race");
    let mut stream = sequence.create_execution_stream().unwrap();
    let start = Arc::new((Mutex::new(false), std::sync::Condvar::new()));

    std::thread::scope(|scope| {
        let worker_sequence = Arc::clone(&sequence);
        let worker_start = Arc::clone(&start);
        let worker = std::thread::Builder::new()
            .name("vnext-sequence-authority-source-racer".to_owned())
            .spawn_scoped(scope, move || {
                let (lock, wake) = &*worker_start;
                let mut started = lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                while !*started {
                    started = wake
                        .wait(started)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                drop(started);
                worker_sequence.open_session()
            })
            .expect("the single bounded authority-source worker starts");
        let (lock, wake) = &*start;
        let mut started = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *started = true;
        wake.notify_one();
        drop(started);

        let activation = sequence.activate(&mut stream);
        let session = worker
            .join()
            .expect("the bounded authority-source worker does not panic");
        match (activation, session) {
            (Ok(permit), Err(error)) => {
                assert!(error.to_string().contains("legacy streams"));
                let completion = permit.synchronize().unwrap().complete().unwrap();
                drop(completion);
            }
            (Err(error), Ok(session)) => {
                assert!(error.to_string().contains("sequence sessions"));
                session.request_cancel().unwrap();
                let terminal = session.try_abort().unwrap();
                drop(terminal);
                drop(session);
            }
            (Ok(_), Ok(_)) => panic!("both sequence authority sources won one race"),
            (Err(legacy), Err(session)) => panic!(
                "both sequence authority sources lost one race: legacy={legacy}; session={session}"
            ),
        }
    });

    drop(stream);
    drop(sequence);
    close_dynamic_test_root(harness.root);
}

#[test]
fn poisoned_authority_source_selector_is_fail_closed() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Sequence,
        'a',
        1,
        64,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 128);
    let harness = harness(runtime, catalog, 128, false);
    let _initialization = harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();
    let sequence = admitted_sequence(&harness.root, "authority-source-poison");
    let mut stream = sequence.create_execution_stream().unwrap();
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _selector = sequence.authority_source.lock().unwrap();
        panic!("injected authority-source selector panic");
    }));
    assert!(panic.is_err());
    assert!(sequence.is_poisoned());
    let source = match sequence.authority_source.lock() {
        Ok(source) => *source,
        Err(poisoned) => *poisoned.into_inner(),
    };
    assert_eq!(source, SequenceExecutionAuthoritySource::FailClosed);
    assert!(sequence.open_session().is_err());
    assert!(sequence.activate(&mut stream).is_err());

    drop(stream);
    drop(sequence);
    close_dynamic_test_root(harness.root);
}

#[test]
fn sequence_session_live_witness_accepts_only_the_exact_open_identity() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Sequence,
        'b',
        1,
        64,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 128);
    let harness = harness(runtime, catalog, 128, false);
    let _initialization = harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();
    let sequence = admitted_sequence(&harness.root, "live-witness-open");
    let session = sequence.open_session().unwrap();
    let slot_strong_count = Arc::strong_count(&session.slot);
    let witness = session.live_witness().unwrap();

    assert_eq!(Arc::strong_count(&session.slot), slot_strong_count);
    witness.ensure_open().unwrap();
    witness.ensure_live().unwrap();
    witness
        .ensure_identity(session.epoch(), session.fingerprint())
        .unwrap();
    witness
        .ensure_live_identity(session.epoch(), session.fingerprint())
        .unwrap();
    let other_epoch = SequenceSessionEpoch(
        NonZeroU64::new(session.epoch().get() + 1).expect("the next test epoch is non-zero"),
    );
    assert!(witness
        .ensure_identity(other_epoch, session.fingerprint())
        .is_err());
    assert!(witness
        .ensure_identity(
            session.epoch(),
            &SequenceSessionFingerprint("different-session".to_owned()),
        )
        .is_err());

    session.request_cancel().unwrap();
    assert!(witness.ensure_open().is_err());
    assert!(witness
        .ensure_identity(session.epoch(), session.fingerprint())
        .is_err());
    witness.ensure_live().unwrap();
    witness
        .ensure_live_identity(session.epoch(), session.fingerprint())
        .unwrap();
    assert!(witness
        .ensure_live_identity(other_epoch, session.fingerprint())
        .is_err());
    let terminal = session.try_abort().unwrap();
    assert!(witness.ensure_live().is_err());
    drop(terminal);
    drop(witness);
    drop(session);
    drop(sequence);
    close_dynamic_test_root(harness.root);
}

#[test]
fn sequence_session_live_witness_rejects_terminal_and_dropped_sessions() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Sequence,
        'c',
        1,
        64,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 128);
    let harness = harness(runtime, catalog, 128, false);
    let _initialization = harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();

    let completed_sequence = admitted_sequence(&harness.root, "live-witness-completed");
    let completed_session = completed_sequence.open_session().unwrap();
    let completed_witness = completed_session.live_witness().unwrap();
    {
        let mut state = completed_session.slot.state.lock().unwrap();
        let SequenceSessionSlotState::Active(active) = &mut *state else {
            panic!("newly opened test session must be active");
        };
        active.retired_frames = 1;
    }
    let completed = completed_session.try_complete().unwrap();
    assert_eq!(
        completed.disposition(),
        SequenceSessionTerminalDisposition::Completed
    );
    assert!(completed_witness.ensure_open().is_err());
    drop(completed);
    drop(completed_witness);
    drop(completed_session);
    drop(completed_sequence);

    let aborted_sequence = admitted_sequence(&harness.root, "live-witness-aborted");
    let aborted_session = aborted_sequence.open_session().unwrap();
    let aborted_witness = aborted_session.live_witness().unwrap();
    aborted_session.request_cancel().unwrap();
    let aborted = aborted_session.try_abort().unwrap();
    assert_eq!(
        aborted.disposition(),
        SequenceSessionTerminalDisposition::Aborted
    );
    assert!(aborted_witness.ensure_open().is_err());
    drop(aborted);
    drop(aborted_witness);
    drop(aborted_session);
    drop(aborted_sequence);

    let dropped_sequence = admitted_sequence(&harness.root, "live-witness-dropped");
    let dropped_session = dropped_sequence.open_session().unwrap();
    let dropped_witness = dropped_session.live_witness().unwrap();
    drop(dropped_session);
    assert!(dropped_sequence.is_poisoned());
    assert!(dropped_witness.ensure_open().is_err());
    drop(dropped_sequence);
    assert!(dropped_witness.slot.upgrade().is_none());
    assert!(dropped_witness.ensure_open().is_err());
    drop(dropped_witness);

    close_dynamic_test_root(harness.root);
}

#[test]
fn resident_target_is_absolute_idempotent_and_does_not_claim_or_pin_capacity() {
    for profile in [linear_profile(), paged_profile()] {
        let catalog = pool_catalog(
            profile,
            AllocationLifetime::Request,
            'a',
            1,
            256,
            TestDemand::Fixed,
        );
        let runtime = new_runtime(&catalog, 256);
        let h = harness(runtime, catalog, 256, false);
        let maintenance = &h.root.maintenance_controller;
        maintenance.initialize_pool(&h.pool_ids[0]).unwrap();
        let before = maintenance.status().unwrap();
        let targets = BTreeMap::from([(h.pool_ids[0].clone(), 128)]);
        let growth = h.root.ensure_pool_residency(targets.clone()).unwrap();
        assert_eq!(growth.growths()[0].chunk_bytes(), 64);
        let after = maintenance.status().unwrap();
        assert_eq!(after.pools()[0].resident_bytes(), 128);
        assert_eq!(after.pools()[0].contract(), before.pools()[0].contract());
        assert_eq!(
            after.pools()[0].live_occupancy(),
            before.pools()[0].live_occupancy()
        );
        assert_eq!(
            after.maximum_active_sequences(),
            before.maximum_active_sequences()
        );
        let calls = h.runtime.allocate_calls();
        assert!(h
            .root
            .ensure_pool_residency(targets)
            .unwrap()
            .growths()
            .is_empty());
        assert!(h
            .root
            .ensure_pool_residency(BTreeMap::from([(h.pool_ids[0].clone(), 64)]))
            .unwrap()
            .growths()
            .is_empty());
        assert_eq!(h.runtime.allocate_calls(), calls);
        assert_eq!(maintenance.status().unwrap(), after);
        close_dynamic_test_root(h.root);
    }
}

#[test]
fn resident_target_batch_denials_do_not_partially_allocate_or_publish() {
    let combined = combine_catalogs(&[
        pool_catalog(
            linear_profile(),
            AllocationLifetime::Request,
            'a',
            1,
            256,
            TestDemand::Fixed,
        ),
        pool_catalog(
            linear_profile(),
            AllocationLifetime::Request,
            'b',
            1,
            256,
            TestDemand::Fixed,
        ),
    ]);
    for budget in [192, 1024] {
        let runtime = new_runtime(&combined, budget);
        let h = harness(runtime, combined.clone(), budget, false);
        let before = h.root.maintenance_controller.status().unwrap();
        let targets = |bytes| h.pool_ids.iter().cloned().map(|id| (id, bytes)).collect();
        if budget == 192 {
            assert!(matches!(
                h.root.ensure_pool_residency(targets(128)),
                Err(VNextError::DeviceCapacityUnavailable(_))
            ));
        } else {
            // Enough aggregate budget isolates the pool's resident ceiling.
            assert!(matches!(
                h.root.ensure_pool_residency(targets(320)),
                Err(VNextError::DynamicPoolResidentUnavailable(_))
            ));
        }
        assert_eq!(h.runtime.allocate_calls(), 0);
        let denied = h.root.maintenance_controller.status().unwrap();
        assert_eq!(denied.budget_claimed_bytes(), before.budget_claimed_bytes());
        assert_eq!(denied.pools(), before.pools());
        h.runtime.fail_on_call(2);
        assert!(h.root.ensure_pool_residency(targets(64)).is_err());
        let failed = h.root.maintenance_controller.status().unwrap();
        assert_eq!(failed.budget_claimed_bytes(), 0);
        assert!(failed.pools().iter().all(|pool| pool.resident_bytes() == 0));
        h.runtime.fail_on_call(0);
        assert_eq!(
            h.root
                .ensure_pool_residency(targets(64))
                .unwrap()
                .growths()
                .len(),
            2
        );
        close_dynamic_test_root(h.root);
    }
}

#[test]
fn multi_pool_batch_publishes_one_capacity_epoch() {
    let combined = combine_catalogs(&[
        pool_catalog(
            linear_profile(),
            AllocationLifetime::Request,
            'a',
            1,
            256,
            TestDemand::Fixed,
        ),
        pool_catalog(
            linear_profile(),
            AllocationLifetime::Request,
            'b',
            1,
            256,
            TestDemand::Fixed,
        ),
    ]);
    let runtime = new_runtime(&combined, 512);
    let harness = harness(runtime, combined, 512, false);
    let before = harness
        .root
        .dynamic_pools
        .logical_admission
        .snapshot()
        .unwrap();
    let receipt = harness
        .root
        .maintenance_controller
        .grow_pools(
            harness
                .pool_ids
                .iter()
                .rev()
                .cloned()
                .map(|pool_id| DynamicPoolGrowthRequest::new(pool_id, 64).unwrap())
                .collect(),
        )
        .unwrap();
    assert_eq!(receipt.growths().len(), 2);
    assert_eq!(receipt.capacity_epoch(), before.capacity_epoch() + 1);
    assert!(receipt
        .growths()
        .iter()
        .all(|growth| growth.capacity_epoch() == receipt.capacity_epoch()));
    let after = harness
        .root
        .dynamic_pools
        .logical_admission
        .snapshot()
        .unwrap();
    assert!(after
        .domains()
        .iter()
        .all(|domain| domain.total().get() == 64));
    assert_eq!(harness.runtime.allocate_calls(), 2);
}

#[test]
fn multi_pool_nth_allocation_failure_has_zero_partial_publication() {
    for capacity in [false, true] {
        let combined = combine_catalogs(&[
            pool_catalog(
                linear_profile(),
                AllocationLifetime::Request,
                'a',
                1,
                256,
                TestDemand::Fixed,
            ),
            pool_catalog(
                linear_profile(),
                AllocationLifetime::Request,
                'b',
                1,
                256,
                TestDemand::Fixed,
            ),
        ]);
        let runtime = new_runtime(&combined, 512);
        runtime.fail_on_call(2);
        runtime
            .allocation_capacity_failure
            .store(capacity, Ordering::Release);
        let harness = harness(Arc::clone(&runtime), combined, 512, false);
        let requests = harness
            .pool_ids
            .iter()
            .cloned()
            .map(|pool_id| DynamicPoolGrowthRequest::new(pool_id, 64).unwrap())
            .collect::<Vec<_>>();
        let before = harness
            .root
            .dynamic_pools
            .logical_admission
            .snapshot()
            .unwrap();
        let error = harness
            .root
            .maintenance_controller
            .grow_pools(requests.clone())
            .unwrap_err();
        match error {
            VNextError::DeviceAllocationUnavailable(pressure) if capacity => {
                assert_eq!(pressure.requested_bytes(), 64);
                assert_eq!(pressure.report().code(), "dynamic_pool_test");
                assert_eq!(pressure.report().message(), "injected failure");
                assert!(!pressure.resource_id().as_str().is_empty());
            }
            VNextError::InvalidExecutionPlan { .. } if !capacity => (),
            other => panic!("allocation failure classification changed: {other:?}"),
        }
        let after = harness
            .root
            .dynamic_pools
            .logical_admission
            .snapshot()
            .unwrap();
        assert_eq!(after.capacity_epoch(), before.capacity_epoch());
        assert!(after
            .domains()
            .iter()
            .all(|domain| domain.total() == CapacityUnits::ZERO));
        for pool in harness.root.dynamic_pools.pools.values() {
            let state = pool.state.lock().unwrap();
            assert_eq!(state.pending_growth_bytes, 0);
            assert!(state.chunks.is_empty());
        }
        assert_eq!(
            harness
                .root
                .dynamic_pools
                .budget
                .account
                .state
                .lock()
                .unwrap()
                .usage
                .claimed_bytes,
            0
        );
        runtime.fail_on_call(0);
        assert_eq!(
            harness
                .root
                .maintenance_controller
                .grow_pools(requests)
                .unwrap()
                .growths()
                .len(),
            2
        );
    }
}

#[test]
fn publication_failure_withdraws_chunks_to_typed_quarantine() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'a',
        1,
        256,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 256);
    let harness = harness(runtime, catalog, 256, true);
    let before = harness
        .root
        .dynamic_pools
        .logical_admission
        .snapshot()
        .unwrap();
    assert!(harness
        .root
        .maintenance_controller
        .grow_pool(&harness.pool_ids[0], 64)
        .is_err());
    let after = harness
        .root
        .dynamic_pools
        .logical_admission
        .snapshot()
        .unwrap();
    assert_eq!(after.capacity_epoch(), before.capacity_epoch());
    assert_eq!(after.domains()[0].total(), before.domains()[0].total());
    let pool = &harness.root.dynamic_pools.pools[&harness.pool_ids[0]];
    let state = pool.state.lock().unwrap();
    assert!(state.chunks.is_empty());
    assert_eq!(state.quarantined.len(), 1);
    assert_eq!(
        state.quarantined[0].reason,
        DynamicChunkQuarantineReason::PublicationRejected
    );
    assert_eq!(state.quarantined[0].backing.descriptor.size_bytes, 64);
    assert_eq!(
        harness
            .root
            .dynamic_pools
            .budget
            .account
            .state
            .lock()
            .unwrap()
            .usage
            .claimed_bytes,
        64
    );
}

#[test]
fn scoped_demand_merges_per_pool_and_release_coalesces_extents() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'a',
        2,
        256,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 256);
    let harness = harness(runtime, catalog, 256, false);
    let binding = harness.root.trusted_runtime_binding().unwrap();
    harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();
    let (demand, requested) = binding
        .scoped_demand(
            AllocationLifetime::Request,
            None,
            shape(1),
            shape(1),
            None,
            AdmissionFitPolicy::ImmediateOnly,
            AdmissionPressureAction::WaitForRelease,
        )
        .unwrap();
    assert_eq!(demand.immediate_claim().entries().len(), 1);
    assert_eq!(demand.immediate_claim().entries()[0].units().get(), 128);
    assert_eq!(requested.len(), 2);
    let admitted = match binding
        .try_admit_request(
            request_admission(),
            RunId::new("run/pool-merge").unwrap(),
            RequestIdentity::new("request/pool-merge").unwrap(),
        )
        .unwrap()
    {
        RequestResourceAdmissionDecision::Admitted(admitted) => admitted,
        _ => panic!("initialized merged pool must admit"),
    };
    assert_eq!(admitted.backing_slices().len(), 2);
    drop(admitted);
    let pool = &harness.root.dynamic_pools.pools[&harness.pool_ids[0]];
    let state = pool.state.lock().unwrap();
    let chunk = state.chunks.values().next().unwrap();
    assert_eq!(state.allocator.free_bytes, 128);
    assert_eq!(state.allocator.largest_contiguous_bytes(), 128);
    assert_eq!(state.allocator.by_offset.len(), 1);
    assert_eq!(
        state
            .allocator
            .by_offset
            .values()
            .next()
            .unwrap()
            .length_bytes,
        128
    );
    assert_eq!(chunk.live_segments, 0);
}

#[test]
fn physical_region_retention_prevents_dynamic_extent_reuse() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'e',
        1,
        256,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 256);
    let harness = harness(runtime, catalog, 256, false);
    harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();
    let admitted = admitted_request(&harness.root, "retained-physical-region");
    let retained_bytes = admitted.backing_slices()[0]
        .evidence()
        .physical_size_bytes();
    let retention = {
        let view = harness
            .root
            .dynamic_pools
            .view(&admitted.backing_slices()[0])
            .unwrap();
        view.segment_bindings()[0].retention()
    };

    drop(admitted);
    let retained_status = harness.root.maintenance_controller.status().unwrap();
    assert_eq!(retained_status.pools()[0].live_segments(), 1);
    assert_eq!(retained_status.pools()[0].free_bytes(), 0);
    let retained_occupancy = retained_status.pools()[0].live_occupancy();
    assert_eq!(retained_occupancy.total().claim_count(), 1);
    assert_eq!(retained_occupancy.total().physical_bytes(), retained_bytes);
    assert_eq!(retained_occupancy.total().segment_count(), 1);
    assert_eq!(
        retained_occupancy.transient().total(),
        retained_occupancy.total()
    );
    assert_eq!(
        retained_occupancy.transient().request(),
        retained_occupancy.total()
    );
    assert_eq!(retained_occupancy.lane_stable().total().claim_count(), 0);

    drop(retention);
    let released_status = harness.root.maintenance_controller.status().unwrap();
    assert_eq!(released_status.pools()[0].live_segments(), 0);
    assert_eq!(released_status.pools()[0].free_bytes(), retained_bytes);
    assert_eq!(
        released_status.pools()[0].live_occupancy().total(),
        &DynamicPoolOccupancyCounter::default()
    );
    close_dynamic_test_root(harness.root);
}

#[test]
fn request_token_backing_covers_nonzero_chunk_source_range() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'a',
        1,
        256,
        TestDemand::Tokens,
    );
    let runtime = new_runtime(&catalog, 256);
    let harness = harness(runtime, catalog, 256, false);
    harness
        .root
        .maintenance_controller
        .grow_pool(&harness.pool_ids[0], 256)
        .unwrap();
    let binding = harness.root.trusted_runtime_binding().unwrap();
    let request = RequestResourceAdmissionRequest::new(
        chunked_work(4, 2..3),
        AdmissionFitPolicy::FullInputMustFit,
        AdmissionPressureAction::WaitForRelease,
    )
    .unwrap();
    let admitted = match binding
        .try_admit_request(
            request,
            RunId::new("run/chunked-request-backing").unwrap(),
            RequestIdentity::new("request/chunked-request-backing").unwrap(),
        )
        .unwrap()
    {
        RequestResourceAdmissionDecision::Admitted(admitted) => admitted,
        _ => panic!("resident full-input request backing must admit"),
    };

    assert_eq!(admitted.work_shape().immediate_tokens().unwrap(), 1);
    assert_eq!(admitted.work_shape().fit_tokens().unwrap(), 4);
    assert_eq!(admitted.backing_slices().len(), 1);
    assert_eq!(admitted.backing_slices()[0].size_bytes(), 256);
    let snapshot = harness
        .root
        .dynamic_pools
        .logical_admission
        .snapshot()
        .unwrap();
    assert_eq!(snapshot.domains()[0].used().get(), 256);

    drop(admitted);
    drop(binding);
    close_dynamic_test_root(harness.root);
}

#[test]
fn step_captures_the_exact_sequence_backing_snapshot() {
    let catalog = pool_catalog(
        paged_profile(),
        AllocationLifetime::Sequence,
        'a',
        1,
        256,
        TestDemand::Tokens,
    );
    let runtime = new_runtime(&catalog, 256);
    let harness = harness(runtime, catalog, 256, false);
    let lane = harness.root.create_execution_lane().unwrap();
    harness
        .root
        .maintenance_controller
        .grow_pool(&harness.pool_ids[0], 256)
        .unwrap();
    let sequence = admitted_sequence(&harness.root, "sequence-backing-snapshot");
    let admitted_snapshot = sequence.backing_snapshot().unwrap();
    assert_eq!(admitted_snapshot.generation().get(), 1);
    assert_eq!(admitted_snapshot.backing_slices().len(), 1);
    assert_eq!(admitted_snapshot.backing_slices()[0].size_bytes(), 64);

    let session = sequence.open_session().unwrap();
    let batch = ExecutionBatchParticipants::new(vec![Arc::clone(&session)]).unwrap();
    let request = StepResourceAdmissionRequest::new(
        batch.bind_work_shape(vec![token_span(1)]).unwrap(),
        AdmissionFitPolicy::ImmediateOnly,
        AdmissionPressureAction::WaitForRelease,
    )
    .unwrap();
    let step = match batch.try_begin_step(request, &lane).unwrap() {
        StepResourceAdmissionDecision::Admitted(step) => step,
        _ => panic!("resident sequence snapshot step must admit"),
    };
    assert!(Arc::ptr_eq(
        step.participant_backing_snapshot(BatchParticipantAuthority::new(
            sequence.sequence_authority(),
            sequence.request_authority(),
        ))
        .unwrap(),
        &admitted_snapshot
    ));

    step.try_retire_normal().unwrap();
    session.try_complete().unwrap();
    drop(batch);
    drop(session);
    drop(sequence);
    drop(admitted_snapshot);
    close_dynamic_test_root(harness.root);
}

#[test]
fn step_backing_deferral_retains_exact_participant_session_until_retry() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Step,
        'b',
        1,
        128,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 128);
    let harness = harness(runtime, catalog, 128, false);
    let lane = harness.root.create_execution_lane().unwrap();
    let sequence = admitted_sequence(&harness.root, "step-deferral-parent");
    let session = sequence.open_session().unwrap();
    let session_weak = Arc::downgrade(&session);
    let batch = ExecutionBatchParticipants::new(vec![Arc::clone(&session)]).unwrap();
    let request = StepResourceAdmissionRequest::new(
        batch.bind_work_shape(vec![token_span(1)]).unwrap(),
        AdmissionFitPolicy::ImmediateOnly,
        AdmissionPressureAction::WaitForRelease,
    )
    .unwrap();

    let deferred = match batch.try_begin_step(request.clone(), &lane).unwrap() {
        StepResourceAdmissionDecision::BackingDeferred(deferred) => deferred,
        _ => panic!("zero-resident step backing must defer"),
    };
    let active = TrustedActiveSequenceBinding::from_session(&session).unwrap();
    assert_eq!(deferred.participant_count(), 1);
    assert_eq!(
        deferred.work_fingerprint(),
        request.work_shape().fingerprint()
    );
    drop(batch);
    drop(session);
    assert!(session_weak.upgrade().is_some());

    let maintenance_receipt = match deferred.maintain().unwrap() {
        DynamicDeferredMaintenanceOutcome::Maintained(receipt) => receipt,
        other => panic!("step backing maintenance must install its deferred growth: {other:?}"),
    };
    let duplicate_error = BoundExecutionResourceMaintenance::bind(
        ExecutionResourceMaintenanceStage::StepAdmission,
        [&active, &active],
        maintenance_receipt.clone(),
    )
    .unwrap_err();
    assert!(duplicate_error
        .to_string()
        .contains("duplicate participants"));
    let maintenance = BoundExecutionResourceMaintenance::bind(
        ExecutionResourceMaintenanceStage::StepAdmission,
        std::iter::once(&active),
        maintenance_receipt,
    )
    .unwrap();
    assert_eq!(
        maintenance.schema_version(),
        EXECUTION_RESOURCE_MAINTENANCE_EVENT_SCHEMA_VERSION
    );
    assert_eq!(
        maintenance.stage(),
        ExecutionResourceMaintenanceStage::StepAdmission
    );
    assert_eq!(maintenance.plan(), active.plan());
    assert_eq!(
        maintenance.receipt().coordinator_id(),
        active.coordinator_id()
    );
    assert!(!maintenance.receipt().growths().is_empty());
    assert_eq!(maintenance.participants().len(), 1);
    let participant = &maintenance.participants()[0];
    assert_eq!(participant.run_id(), active.run_id());
    assert_eq!(participant.request_id(), active.request_id());
    assert_eq!(
        participant.sequence_authority(),
        active.sequence_authority()
    );
    assert_eq!(
        participant.active_sequence_fingerprint(),
        active.fingerprint()
    );
    assert_eq!(maintenance.fingerprint().len(), 64);
    let serialized = serde_json::to_value(&maintenance).unwrap();
    assert_eq!(
        serialized["schema_version"],
        EXECUTION_RESOURCE_MAINTENANCE_EVENT_SCHEMA_VERSION
    );
    assert_eq!(serialized["stage"], "step_admission");
    assert_eq!(serialized["participants"].as_array().unwrap().len(), 1);
    assert_eq!(
        serialized["receipt"]["coordinator_id"],
        active.coordinator_id().get()
    );
    let retained_session = session_weak
        .upgrade()
        .expect("step backing authority retains its exact participant session");
    drop(deferred);
    let retry_batch = ExecutionBatchParticipants::new(vec![Arc::clone(&retained_session)]).unwrap();
    let step = match retry_batch.try_begin_step(request, &lane).unwrap() {
        StepResourceAdmissionDecision::Admitted(step) => step,
        _ => panic!("maintained step backing must admit for the retained participant"),
    };
    step.try_retire_normal().unwrap();
    retained_session.try_complete().unwrap();
    drop(retry_batch);
    drop(retained_session);
    assert!(session_weak.upgrade().is_none());
    drop(sequence);
    close_dynamic_test_root(harness.root);
}

#[test]
fn sequence_physical_catalog_shares_without_extent_growth_and_retains_logical_owner() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Sequence,
        'a',
        1,
        256,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 256);
    let harness = harness(runtime, catalog, 256, false);
    harness
        .root
        .maintenance_controller
        .grow_pool(&harness.pool_ids[0], 256)
        .unwrap();
    let sequence = admitted_sequence_with_ceiling(&harness.root, "physical-catalog", 2);
    let initial = sequence.backing_snapshot().unwrap();
    let session = sequence.open_session().unwrap();
    let advanced = match session
        .try_ensure_backing_covers(
            SequenceResourceExtensionRequest::new(work(2), AdmissionPressureAction::WaitForRelease)
                .unwrap(),
        )
        .unwrap()
    {
        SequenceResourceExtensionDecision::Extended(snapshot) => snapshot,
        _ => panic!("logical token progress must publish a new snapshot"),
    };
    assert_ne!(initial.generation(), advanced.generation());
    assert_eq!(initial.committed_tokens().unwrap(), 1);
    assert_eq!(advanced.committed_tokens().unwrap(), 2);
    assert!(std::ptr::eq(
        initial.backing_slices(),
        advanced.backing_slices()
    ));
    let resource = initial.backing_slices()[0].resource_id();
    assert!(initial.segment_group(0, resource).is_ok());
    assert!(advanced.segment_group(0, resource).is_ok());
    assert!(advanced.segment_group(1, resource).is_err());
    let foreign = ResourceId::new("foreign/catalog-resource").unwrap();
    assert!(advanced.segment_group(0, &foreign).is_err());
    session.request_cancel().unwrap();
    session.try_abort().unwrap();
    drop(session);
    drop(sequence);
    drop(advanced);
    assert_eq!(
        harness
            .root
            .dynamic_pools
            .logical_admission
            .snapshot()
            .unwrap()
            .active_sequences(),
        1
    );
    drop(initial);
    let released = harness
        .root
        .dynamic_pools
        .logical_admission
        .snapshot()
        .unwrap();
    assert_eq!(released.active_sequences(), 0);
    assert_eq!(released.active_requests(), 0);
    assert!(released
        .domains()
        .iter()
        .all(|domain| domain.used().get() == 0));
    close_dynamic_test_root(harness.root);
}

#[test]
fn sequence_backing_extension_publishes_atomically_between_frames() {
    let catalog = pool_catalog_with_options(
        paged_profile(),
        AllocationLifetime::Sequence,
        'a',
        1,
        256,
        TestDemand::Tokens,
        "state",
        false,
        StateInitialization::Zero,
    );
    let runtime = new_runtime(&catalog, 256);
    let harness = harness(runtime, catalog, 256, false);
    let lane = harness.root.create_execution_lane().unwrap();
    harness
        .root
        .maintenance_controller
        .grow_pool(&harness.pool_ids[0], 256)
        .unwrap();
    let sequence = admitted_sequence_with_ceiling(&harness.root, "sequence-backing-extension", 2);
    let initial = sequence.backing_snapshot().unwrap();
    let initial_cell = Arc::clone(initial.backing_slices()[0].initialization_cell().unwrap());
    assert!(initial_cell.prepare("wave/initial").unwrap());
    initial_cell.mark_in_flight("wave/initial").unwrap();
    initial_cell.finish("wave/initial", true).unwrap();
    let session = sequence.open_session().unwrap();
    let active_before = TrustedActiveSequenceBinding::from_session(&session).unwrap();
    let batch = ExecutionBatchParticipants::new(vec![Arc::clone(&session)]).unwrap();
    let participant =
        BatchParticipantAuthority::new(sequence.sequence_authority(), sequence.request_authority());

    let first_step = match batch
        .try_begin_step(
            StepResourceAdmissionRequest::new(
                batch.bind_work_shape(vec![token_span(1)]).unwrap(),
                AdmissionFitPolicy::ImmediateOnly,
                AdmissionPressureAction::WaitForRelease,
            )
            .unwrap(),
            &lane,
        )
        .unwrap()
    {
        StepResourceAdmissionDecision::Admitted(step) => step,
        _ => panic!("resident first frame must admit"),
    };
    let first_captured = Arc::clone(
        first_step
            .participant_backing_snapshot(participant)
            .unwrap(),
    );
    match session
        .try_ensure_backing_covers(
            SequenceResourceExtensionRequest::new(work(2), AdmissionPressureAction::WaitForRelease)
                .unwrap(),
        )
        .unwrap()
    {
        SequenceResourceExtensionDecision::RetryRequired(current) => {
            assert!(Arc::ptr_eq(&current, &initial));
        }
        _ => panic!("an active frame must defer sequence backing publication"),
    }
    first_step.try_retire_normal().unwrap();

    let extended = match session
        .try_ensure_backing_covers(
            SequenceResourceExtensionRequest::new(work(2), AdmissionPressureAction::WaitForRelease)
                .unwrap(),
        )
        .unwrap()
    {
        SequenceResourceExtensionDecision::Extended(snapshot) => snapshot,
        _ => panic!("resident paged capacity must extend after frame retirement"),
    };
    assert_eq!(initial.generation().get(), 1);
    assert_eq!(first_captured.generation().get(), 1);
    assert_eq!(extended.generation().get(), 2);
    assert_eq!(extended.committed_tokens().unwrap(), 2);
    assert_eq!(extended.backing_slices().len(), 2);
    assert_ne!(
        initial.backing_slices().as_ptr(),
        extended.backing_slices().as_ptr()
    );
    assert!(Arc::ptr_eq(
        extended.backing_slices()[0].initialization_cell().unwrap(),
        &initial_cell
    ));
    assert_eq!(
        extended.backing_slices()[0]
            .initialization_status()
            .unwrap(),
        Some(BackingInitializationStatus::Initialized)
    );
    assert!(!Arc::ptr_eq(
        extended.backing_slices()[1].initialization_cell().unwrap(),
        &initial_cell
    ));
    assert_eq!(
        extended.backing_slices()[1]
            .initialization_status()
            .unwrap(),
        Some(BackingInitializationStatus::Pending)
    );
    assert_eq!(
        extended
            .backing_slices()
            .iter()
            .map(LogicalBackingSliceAuthority::size_bytes)
            .sum::<u64>(),
        128
    );
    let active_after = TrustedActiveSequenceBinding::from_session(&session).unwrap();
    assert_eq!(active_before.fingerprint(), active_after.fingerprint());

    let second_step = match batch
        .try_begin_step(
            StepResourceAdmissionRequest::new(
                batch.bind_work_shape(vec![token_span(1)]).unwrap(),
                AdmissionFitPolicy::ImmediateOnly,
                AdmissionPressureAction::WaitForRelease,
            )
            .unwrap(),
            &lane,
        )
        .unwrap()
    {
        StepResourceAdmissionDecision::Admitted(step) => step,
        _ => panic!("resident second frame must admit"),
    };
    assert!(Arc::ptr_eq(
        second_step
            .participant_backing_snapshot(participant)
            .unwrap(),
        &extended
    ));
    let resource_id = extended.backing_slices()[0].resource_id().clone();
    let view = second_step
        .participant_backing_view(participant, &resource_id)
        .unwrap();
    assert_eq!(view.size_bytes(), 128);
    assert_eq!(view.segment_bindings().len(), 2);

    second_step.try_retire_normal().unwrap();
    let covered_prefix = match session
        .try_ensure_backing_covers(
            SequenceResourceExtensionRequest::new(work(1), AdmissionPressureAction::WaitForRelease)
                .unwrap(),
        )
        .unwrap()
    {
        SequenceResourceExtensionDecision::Current(snapshot) => snapshot,
        _ => panic!("a committed backing frontier must cover a narrower execution prefix"),
    };
    assert!(Arc::ptr_eq(&covered_prefix, &extended));

    let over_ceiling = match session.try_ensure_backing_covers(
        SequenceResourceExtensionRequest::new(work(3), AdmissionPressureAction::WaitForRelease)
            .unwrap(),
    ) {
        Err(error) => error,
        Ok(_) => panic!("sequence extension above the request ceiling must fail"),
    };
    assert!(over_ceiling
        .to_string()
        .contains("parent request token ceiling"));
    session.try_complete().unwrap();
    drop(active_after);
    drop(active_before);
    drop(batch);
    drop(session);
    drop(sequence);
    drop(first_captured);
    drop(initial);
    drop(covered_prefix);
    drop(extended);
    let released = harness
        .root
        .dynamic_pools
        .logical_admission
        .snapshot()
        .unwrap();
    assert!(!released.poisoned());
    assert_eq!(released.active_child_claims(), 0);
    assert_eq!(released.active_sequences(), 0);
    assert_eq!(released.active_requests(), 0);
    assert!(released
        .domains()
        .iter()
        .all(|domain| domain.used().get() == 0));
    close_dynamic_test_root(harness.root);
}

#[test]
fn sequence_backing_extension_waits_for_released_capacity_then_retries() {
    let catalog = pool_catalog(
        paged_profile(),
        AllocationLifetime::Sequence,
        'a',
        1,
        128,
        TestDemand::Tokens,
    );
    let runtime = new_runtime(&catalog, 128);
    let harness = harness(runtime, catalog, 128, false);
    harness
        .root
        .maintenance_controller
        .grow_pool(&harness.pool_ids[0], 128)
        .unwrap();
    let first = admitted_sequence_with_ceiling(&harness.root, "extension-wait-first", 2);
    let second = admitted_sequence_with_ceiling(&harness.root, "extension-wait-second", 2);
    let session = first.open_session().unwrap();

    let deferred = match session
        .try_ensure_backing_covers(
            SequenceResourceExtensionRequest::new(work(2), AdmissionPressureAction::WaitForRelease)
                .unwrap(),
        )
        .unwrap()
    {
        SequenceResourceExtensionDecision::BackingDeferred(deferred) => deferred,
        _ => panic!("resident sequence backing pressure must wait for release"),
    };
    let waiter = deferred.register_waiter().unwrap();
    assert!(!waiter.recheck().unwrap().should_retry());

    drop(second);
    assert!(waiter.recheck().unwrap().should_retry());
    drop(waiter);
    drop(deferred);

    let extended = match session
        .try_ensure_backing_covers(
            SequenceResourceExtensionRequest::new(work(2), AdmissionPressureAction::WaitForRelease)
                .unwrap(),
        )
        .unwrap()
    {
        SequenceResourceExtensionDecision::Extended(snapshot) => snapshot,
        _ => panic!("released backing capacity must admit the pending extension"),
    };
    assert_eq!(extended.generation().get(), 2);
    assert_eq!(extended.committed_tokens().unwrap(), 2);
    assert_eq!(extended.backing_slices().len(), 2);

    session.request_cancel().unwrap();
    session.try_abort().unwrap();
    drop(session);
    drop(first);
    drop(extended);
    let released = harness
        .root
        .dynamic_pools
        .logical_admission
        .snapshot()
        .unwrap();
    assert!(!released.poisoned());
    assert_eq!(released.active_child_claims(), 0);
    assert_eq!(released.active_sequences(), 0);
    assert_eq!(released.active_requests(), 0);
    assert!(released
        .domains()
        .iter()
        .all(|domain| domain.used().get() == 0));
    close_dynamic_test_root(harness.root);
}

#[test]
fn three_initial_sequence_bundles_precede_typed_token_extension_deferral() {
    let fixed = pool_catalog(
        linear_profile(),
        AllocationLifetime::Sequence,
        'd',
        1,
        192,
        TestDemand::Fixed,
    );
    let token_scaled = pool_catalog(
        paged_profile(),
        AllocationLifetime::Sequence,
        'e',
        1,
        192,
        TestDemand::Tokens,
    );
    let token_pool_id = token_scaled.pool_id.clone();
    let catalog = combine_catalogs(&[fixed, token_scaled]);
    let runtime = new_runtime(&catalog, 384);
    let harness = harness(runtime, catalog, 384, false);
    for pool_id in &harness.pool_ids {
        harness
            .root
            .maintenance_controller
            .grow_pool(pool_id, 192)
            .unwrap();
    }

    let first = admitted_sequence_with_ceiling(&harness.root, "typed-pressure-first", 2);
    let second = admitted_sequence_with_ceiling(&harness.root, "typed-pressure-second", 2);
    let third = admitted_sequence_with_ceiling(&harness.root, "typed-pressure-third", 2);
    let session = first.open_session().unwrap();
    let deferred = match session
        .try_ensure_backing_covers(
            SequenceResourceExtensionRequest::new(work(2), AdmissionPressureAction::WaitForRelease)
                .unwrap(),
        )
        .unwrap()
    {
        SequenceResourceExtensionDecision::BackingDeferred(deferred) => deferred,
        _ => panic!("token-scaled extension must defer after three initial bundles"),
    };
    assert_eq!(
        deferred.evidence().scope(),
        DynamicBackingClaimScope::Sequence
    );
    assert_eq!(deferred.evidence().blockers().len(), 1);
    assert_eq!(deferred.evidence().blockers()[0].pool_id(), &token_pool_id);

    drop(third);
    let extended = match session
        .try_ensure_backing_covers(
            SequenceResourceExtensionRequest::new(work(2), AdmissionPressureAction::WaitForRelease)
                .unwrap(),
        )
        .unwrap()
    {
        SequenceResourceExtensionDecision::Extended(snapshot) => snapshot,
        _ => panic!("released token-scaled backing must resume the deferred extension"),
    };
    assert_eq!(extended.committed_tokens().unwrap(), 2);

    session.request_cancel().unwrap();
    session.try_abort().unwrap();
    drop(deferred);
    drop(extended);
    drop(session);
    drop(second);
    drop(first);
    close_dynamic_test_root(harness.root);
}

#[test]
fn sequence_extension_deferral_retains_exact_session_and_rejects_stale_generation() {
    let catalog = pool_catalog(
        paged_profile(),
        AllocationLifetime::Sequence,
        'b',
        1,
        128,
        TestDemand::Tokens,
    );
    let runtime = new_runtime(&catalog, 128);
    let harness = harness(runtime, catalog, 128, false);
    harness
        .root
        .maintenance_controller
        .grow_pool(&harness.pool_ids[0], 128)
        .unwrap();
    let first = admitted_sequence_with_ceiling(&harness.root, "extension-owner-first", 2);
    let second = admitted_sequence_with_ceiling(&harness.root, "extension-owner-second", 2);
    let session = first.open_session().unwrap();
    let target = work(2);

    let deferred = match session
        .try_ensure_backing_covers(
            SequenceResourceExtensionRequest::new(
                target.clone(),
                AdmissionPressureAction::WaitForRelease,
            )
            .unwrap(),
        )
        .unwrap()
    {
        SequenceResourceExtensionDecision::BackingDeferred(deferred) => deferred,
        _ => panic!("occupied backing must defer the exact sequence extension"),
    };
    assert_eq!(deferred.expected_generation().get(), 1);
    assert_eq!(deferred.target_fingerprint(), target.fingerprint());

    let session_weak = Arc::downgrade(&session);
    drop(session);
    assert!(session_weak.upgrade().is_some());
    drop(second);

    let retained_session = session_weak
        .upgrade()
        .expect("the deferred authority retains its exact session");
    let extended = match retained_session
        .try_ensure_backing_covers(
            SequenceResourceExtensionRequest::new(target, AdmissionPressureAction::WaitForRelease)
                .unwrap(),
        )
        .unwrap()
    {
        SequenceResourceExtensionDecision::Extended(snapshot) => snapshot,
        _ => panic!("released backing must extend through the retained session"),
    };
    assert_eq!(extended.generation().get(), 2);
    assert!(matches!(
        deferred.maintain().unwrap(),
        DynamicDeferredMaintenanceOutcome::RetryAdmission { .. }
    ));

    retained_session.request_cancel().unwrap();
    let terminal = retained_session.try_abort().unwrap();
    assert!(deferred.maintain().is_err());
    drop(terminal);
    drop(deferred);
    drop(retained_session);
    assert!(session_weak.upgrade().is_none());
    drop(first);
    drop(extended);
    close_dynamic_test_root(harness.root);
}

#[test]
fn invocation_subset_maps_its_local_participant_to_the_step_snapshot() {
    let catalog = pool_catalog(
        paged_profile(),
        AllocationLifetime::Sequence,
        'a',
        1,
        256,
        TestDemand::Tokens,
    );
    let runtime = new_runtime(&catalog, 256);
    let harness = harness_with_nodes(
        runtime,
        catalog,
        256,
        false,
        Arc::from(vec![PlanNode::resource_test_node(
            NodeId::new("node/dynamic-pool-test").unwrap(),
        )]),
    );
    let lane = harness.root.create_execution_lane().unwrap();
    harness
        .root
        .maintenance_controller
        .grow_pool(&harness.pool_ids[0], 256)
        .unwrap();
    let first = admitted_sequence(&harness.root, "snapshot-subset-first");
    let second = admitted_sequence(&harness.root, "snapshot-subset-second");
    let first_session = first.open_session().unwrap();
    let second_session = second.open_session().unwrap();
    let batch = ExecutionBatchParticipants::new(vec![
        Arc::clone(&second_session),
        Arc::clone(&first_session),
    ])
    .unwrap();
    let step_request = StepResourceAdmissionRequest::new(
        batch
            .bind_work_shape(vec![token_span(1), token_span(1)])
            .unwrap(),
        AdmissionFitPolicy::ImmediateOnly,
        AdmissionPressureAction::WaitForRelease,
    )
    .unwrap();
    let step = match batch.try_begin_step(step_request, &lane).unwrap() {
        StepResourceAdmissionDecision::Admitted(step) => step,
        _ => panic!("resident two-participant step must admit"),
    };

    let selected = batch.sessions()[1].resources();
    let selected_snapshot = selected.backing_snapshot().unwrap();
    let unselected_snapshot = batch.sessions()[0].resources().backing_snapshot().unwrap();
    let selected_authority =
        BatchParticipantAuthority::new(selected.sequence_authority(), selected.request_authority());
    let invocation_request = InvocationResourceAdmissionRequest::new(
        NodeId::new("node/dynamic-pool-test").unwrap(),
        step.bind_invocation_work_shape(vec![(selected_authority, token_span(1))])
            .unwrap(),
        AdmissionFitPolicy::ImmediateOnly,
        AdmissionPressureAction::WaitForRelease,
    )
    .unwrap();
    let invocation = match step.try_admit_invocation(invocation_request).unwrap() {
        InvocationResourceAdmissionDecision::Admitted(invocation) => invocation,
        _ => panic!("resident invocation subset must admit"),
    };
    let captured = invocation.participant_backing_snapshot(0).unwrap();
    assert!(Arc::ptr_eq(captured, &selected_snapshot));
    assert!(!Arc::ptr_eq(captured, &unselected_snapshot));

    drop(invocation);
    step.try_retire_normal().unwrap();
    first_session.try_complete().unwrap();
    second_session.try_complete().unwrap();
    drop(batch);
    drop(first_session);
    drop(second_session);
    drop(first);
    drop(second);
    drop(selected_snapshot);
    drop(unselected_snapshot);
    close_dynamic_test_root(harness.root);
}

#[test]
fn step_slot_projects_two_logical_activations_from_one_physical_extent() {
    let catalog = shared_step_activation_catalog(linear_profile());
    let runtime = new_runtime(&catalog, 256);
    let harness = harness(runtime, catalog, 256, false);
    let lane = harness.root.create_execution_lane().unwrap();
    harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();
    let sequence = admitted_sequence(&harness.root, "shared-step-slot");
    let session = sequence.open_session().unwrap();
    let batch = ExecutionBatchParticipants::new(vec![Arc::clone(&session)]).unwrap();
    let request = StepResourceAdmissionRequest::new(
        batch.bind_work_shape(vec![token_span(1)]).unwrap(),
        AdmissionFitPolicy::ImmediateOnly,
        AdmissionPressureAction::WaitForRelease,
    )
    .unwrap();
    let step = match batch.try_begin_step(request, &lane).unwrap() {
        StepResourceAdmissionDecision::Admitted(step) => step,
        _ => panic!("resident shared Step slot must admit"),
    };

    assert_eq!(
        step.claimed_backing().demand().immediate_claim().entries()[0]
            .units()
            .get(),
        64
    );
    assert_eq!(step.backing_slices().len(), 2);
    assert_eq!(step.claimed_backing().physical_claim_count(), 1);
    assert!(step.claimed_backing().has_shared_physical_claims());
    let first = step.backing_slices()[0].evidence();
    let second = step.backing_slices()[1].evidence();
    assert_eq!(
        first.physical_claim_identity(),
        second.physical_claim_identity()
    );
    assert_eq!(first.physical_size_bytes(), 64);
    assert_eq!(second.physical_size_bytes(), 64);
    assert_eq!(first.segments(), second.segments());
    assert_eq!(
        harness
            .root
            .maintenance_controller
            .status()
            .unwrap()
            .pools()[0]
            .live_segments(),
        1
    );
    let invocation = InvocationResourceAdmissionRequest::for_all_step_participants(
        NodeId::new("node/shared-step-slot").unwrap(),
        step.bind_all_invocation_work_shape(vec![token_span(1)])
            .unwrap(),
        AdmissionFitPolicy::ImmediateOnly,
        AdmissionPressureAction::WaitForRelease,
    )
    .unwrap();
    let error = match step.try_admit_invocation(invocation) {
        Err(error) => error,
        Ok(_) => panic!("single-node dispatch consumed a wave-only Step slot"),
    };
    assert!(error.to_string().contains("single-fence submission wave"));

    step.try_retire_normal().unwrap();
    let status = harness.root.maintenance_controller.status().unwrap();
    assert_eq!(status.pools()[0].live_segments(), 0);
    assert_eq!(status.pools()[0].free_bytes(), 64);
}

#[test]
fn contiguous_profile_rejects_fragmented_cross_chunk_claim() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'a',
        1,
        256,
        TestDemand::Tokens,
    );
    let runtime = new_runtime(&catalog, 256);
    let harness = harness(runtime, catalog, 256, false);
    let binding = harness.root.trusted_runtime_binding().unwrap();
    let maintenance = &harness.root.maintenance_controller;
    maintenance.initialize_pool(&harness.pool_ids[0]).unwrap();
    maintenance.grow_pool(&harness.pool_ids[0], 128).unwrap();
    let pool = Arc::clone(&harness.root.dynamic_pools.pools[&harness.pool_ids[0]]);
    let first = claim_size(&harness.root.dynamic_pools, &pool, 64);
    let middle = claim_size(&harness.root.dynamic_pools, &pool, 64);
    let last = claim_size(&harness.root.dynamic_pools, &pool, 64);
    drop(first);
    drop(last);
    let request = evaluated_request(
        &pool,
        pool.domain.descriptors[0]
            .evaluate_request_bytes(&work(2))
            .unwrap(),
    );
    let BackingPrepareDecision::Deferred(deferred) = harness
        .root
        .dynamic_pools
        .prepare_claim(std::slice::from_ref(&request))
        .unwrap()
    else {
        panic!("contiguous claim across fragmented chunks must defer")
    };
    assert_eq!(deferred.blockers().len(), 1);
    assert_eq!(
        deferred.blockers()[0].reason(),
        DynamicBackingDeferralReason::FragmentedContiguous
    );
    assert_eq!(deferred.blockers()[0].free_bytes(), 128);
    assert_eq!(deferred.blockers()[0].largest_contiguous_bytes(), 64);
    let registration = binding.register_backing_waiter(&deferred).unwrap();
    assert!(!registration.recheck().unwrap().should_retry());
    drop(middle);
    assert!(registration.recheck().unwrap().should_retry());
    let BackingPrepareDecision::Prepared(prepared) = harness
        .root
        .dynamic_pools
        .prepare_claim(std::slice::from_ref(&request))
        .unwrap()
    else {
        panic!("coalesced contiguous claim must prepare")
    };
    let authority = prepared.commit().pop().unwrap();
    assert_eq!(authority.evidence().segments().len(), 1);
    assert_eq!(authority.evidence().segments()[0].length_bytes(), 128);
}

#[test]
fn contiguous_pool_headroom_is_shared_and_capacity_denial_precedes_allocation() {
    for (device_bytes, pool_bytes, expected_resident) in
        [(2048, 2048, 512), (320, 2048, 320), (2048, 330, 320)]
    {
        let catalog = pool_catalog(
            linear_profile(),
            AllocationLifetime::Step,
            'e',
            1,
            pool_bytes,
            TestDemand::Tokens,
        );
        let h = harness(
            new_runtime(&catalog, device_bytes),
            catalog,
            device_bytes,
            false,
        );
        let maintenance = &h.root.maintenance_controller;
        maintenance.grow_pool(&h.pool_ids[0], 256).unwrap();
        let pool = Arc::clone(&h.root.dynamic_pools.pools[&h.pool_ids[0]]);
        let first = claim_size(&h.root.dynamic_pools, &pool, 256);
        let request = evaluated_request(&pool, 64);
        let BackingPrepareDecision::Deferred(deferred) = h
            .root
            .dynamic_pools
            .prepare_claim(std::slice::from_ref(&request))
            .unwrap()
        else {
            panic!("occupied backing must require growth")
        };
        let before = h.runtime.allocate_calls();
        assert!(matches!(
            maintenance.maintain_for_live_deferred(&deferred).unwrap(),
            DynamicDeferredMaintenanceOutcome::Maintained(_)
        ));
        assert_eq!(h.runtime.allocate_calls(), before + 1);
        let second = claim_size(&h.root.dynamic_pools, &pool, 64);
        assert_eq!(second.evidence().size_bytes(), 64);
        let status = maintenance.status().unwrap();
        assert_eq!(status.pools()[0].resident_bytes(), expected_resident);
        assert_eq!(status.pools()[0].free_bytes(), expected_resident - 320);
        assert_eq!(status.pools()[0].pending_growth_bytes(), 0);
        // Releasing a peer's live claim makes its contiguous extent reusable;
        // the larger physical pool never enlarges another claim's authority.
        drop(first);
        let third = claim_size(&h.root.dynamic_pools, &pool, 256);
        assert_eq!(h.runtime.allocate_calls(), before + 1);
        drop((second, third));
        drop(request);
        drop(pool);
        close_dynamic_test_root(h.root);
    }
}

#[test]
fn pool_headroom_does_not_retry_native_allocation_failure() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Step,
        'e',
        1,
        2048,
        TestDemand::Tokens,
    );
    let h = harness(new_runtime(&catalog, 2048), catalog, 2048, false);
    let maintenance = &h.root.maintenance_controller;
    maintenance.grow_pool(&h.pool_ids[0], 256).unwrap();
    let pool = Arc::clone(&h.root.dynamic_pools.pools[&h.pool_ids[0]]);
    let first = claim_size(&h.root.dynamic_pools, &pool, 256);
    let request = evaluated_request(&pool, 64);
    let BackingPrepareDecision::Deferred(deferred) = h
        .root
        .dynamic_pools
        .prepare_claim(std::slice::from_ref(&request))
        .unwrap()
    else {
        panic!("occupied backing must require growth")
    };
    let before = h.runtime.allocate_calls();
    h.runtime.fail_on_call(before + 1);
    assert!(maintenance.maintain_for_live_deferred(&deferred).is_err());
    assert_eq!(h.runtime.allocate_calls(), before + 1);
    let status = maintenance.status().unwrap();
    assert_eq!(status.pools()[0].resident_bytes(), 256);
    assert_eq!(status.pools()[0].pending_growth_bytes(), 0);
    assert_eq!(status.budget_claimed_bytes(), 256);
    drop(first);
    drop(request);
    drop(pool);
    close_dynamic_test_root(h.root);
}

#[test]
fn contiguous_batch_deferral_retains_whole_packing_demand_and_grows_to_progress() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'c',
        2,
        2_048,
        TestDemand::Tokens,
    );
    let runtime = new_runtime(&catalog, 2_048);
    let harness = harness(runtime, catalog, 2_048, false);
    let maintenance = &harness.root.maintenance_controller;
    maintenance.grow_pool(&harness.pool_ids[0], 640).unwrap();
    maintenance.grow_pool(&harness.pool_ids[0], 256).unwrap();
    let pool = Arc::clone(&harness.root.dynamic_pools.pools[&harness.pool_ids[0]]);
    let requests = vec![
        evaluated_descriptor_request(&pool, 0, 448),
        evaluated_descriptor_request(&pool, 1, 448),
    ];

    let BackingPrepareDecision::Deferred(deferred) =
        harness.root.dynamic_pools.prepare_claim(&requests).unwrap()
    else {
        panic!("640+256 free bytes cannot initially pack two 448-byte claims")
    };
    let blocker = &deferred.blockers()[0];
    assert_eq!(
        blocker.reason(),
        DynamicBackingDeferralReason::FragmentedContiguous
    );
    assert_eq!(blocker.free_bytes(), 896);
    assert_eq!(blocker.largest_contiguous_bytes(), 640);
    assert_eq!(blocker.requested_bytes(), 448);
    assert_eq!(
        blocker.contiguous_claim_bytes_descending(),
        Some([448, 448].as_slice())
    );
    assert!(blocker
        .free_extent_layout_fingerprint()
        .starts_with("sha256/"));

    let DynamicDeferredMaintenanceOutcome::Maintained(growth) =
        maintenance.maintain_for_live_deferred(&deferred).unwrap()
    else {
        panic!("whole-transaction fragmentation must grow or wait, never retry unchanged")
    };
    assert_eq!(growth.growths().len(), 1);
    assert_eq!(growth.growths()[0].chunk_bytes(), 896);

    let BackingPrepareDecision::Prepared(prepared) =
        harness.root.dynamic_pools.prepare_claim(&requests).unwrap()
    else {
        panic!("the progress-producing growth must make the exact batch packable")
    };
    let authorities = prepared.commit();
    assert_eq!(authorities.len(), 2);
    drop(authorities);
    let status = maintenance.status().unwrap();
    assert_eq!(status.pools()[0].resident_bytes(), 1_792);
    assert_eq!(status.pools()[0].free_bytes(), 1_792);
}

#[test]
fn contiguous_batch_shortfall_grows_for_packability_not_aggregate_bytes() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'd',
        3,
        4_096,
        TestDemand::Tokens,
    );
    let runtime = new_runtime(&catalog, 4_096);
    let harness = harness(runtime, catalog, 4_096, false);
    let maintenance = &harness.root.maintenance_controller;
    maintenance.grow_pool(&harness.pool_ids[0], 368).unwrap();
    let pool = Arc::clone(&harness.root.dynamic_pools.pools[&harness.pool_ids[0]]);
    let requests = vec![
        evaluated_descriptor_request(&pool, 0, 720),
        evaluated_descriptor_request(&pool, 1, 720),
        evaluated_descriptor_request(&pool, 2, 720),
    ];

    let BackingPrepareDecision::Deferred(deferred) =
        harness.root.dynamic_pools.prepare_claim(&requests).unwrap()
    else {
        panic!("one undersized chunk cannot hold three contiguous claims")
    };
    let blocker = &deferred.blockers()[0];
    assert_eq!(
        blocker.reason(),
        DynamicBackingDeferralReason::GrowthRequired
    );
    assert_eq!(blocker.free_bytes(), 368);
    assert_eq!(blocker.largest_contiguous_bytes(), 368);
    assert_eq!(blocker.requested_bytes(), 2_160);
    assert_ne!(blocker.requested_bytes(), 2_160 - 368);

    let DynamicDeferredMaintenanceOutcome::Maintained(growth) =
        maintenance.maintain_for_live_deferred(&deferred).unwrap()
    else {
        panic!("contiguous shortfall must install one transaction-packable chunk")
    };
    assert_eq!(growth.growths()[0].chunk_bytes(), 2_160);
    let BackingPrepareDecision::Prepared(prepared) =
        harness.root.dynamic_pools.prepare_claim(&requests).unwrap()
    else {
        panic!("one transaction-packable growth must satisfy all three claims")
    };
    let authorities = prepared.commit();
    assert_eq!(authorities.len(), 3);
    drop(authorities);
}

#[test]
fn paged_profile_claims_across_resident_chunks() {
    let catalog = pool_catalog(
        paged_profile(),
        AllocationLifetime::Request,
        'a',
        1,
        256,
        TestDemand::Tokens,
    );
    let runtime = new_runtime(&catalog, 256);
    let harness = harness(runtime, catalog, 256, false);
    let maintenance = &harness.root.maintenance_controller;
    maintenance.initialize_pool(&harness.pool_ids[0]).unwrap();
    maintenance.grow_pool(&harness.pool_ids[0], 64).unwrap();
    let pool = Arc::clone(&harness.root.dynamic_pools.pools[&harness.pool_ids[0]]);
    let authority = claim_size(&harness.root.dynamic_pools, &pool, 128);
    assert_eq!(authority.evidence().segments().len(), 2);
    assert_ne!(
        authority.evidence().segments()[0].chunk_ordinal(),
        authority.evidence().segments()[1].chunk_ordinal()
    );
    assert_eq!(
        authority
            .evidence()
            .segments()
            .iter()
            .map(|segment| segment.length_bytes())
            .sum::<u64>(),
        128
    );
}

#[test]
fn two_plans_contend_on_one_process_wide_device_account() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'a',
        1,
        128,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 128);
    let first = harness(Arc::clone(&runtime), catalog.clone(), 128, false);
    let second = harness(Arc::clone(&runtime), catalog, 96, false);
    let foreign = match first
        .root
        .trusted_runtime_binding()
        .unwrap()
        .try_admit_request(
            request_admission(),
            RunId::new("run/foreign-deferred").unwrap(),
            RequestIdentity::new("request/foreign-deferred").unwrap(),
        )
        .unwrap()
    {
        RequestResourceAdmissionDecision::BackingDeferred(deferred) => deferred,
        _ => panic!("zero-resident first plan must defer"),
    };
    assert!(
        PlanBackingDeferral::new(Arc::clone(&second.root), foreign.evidence().clone(),).is_err()
    );
    let first_status = &first.root.maintenance_controller.status().unwrap();
    let second_status = &second.root.maintenance_controller.status().unwrap();
    assert_eq!(first_status.effective_device_usable_ceiling_bytes(), 96);
    assert_eq!(second_status.effective_device_usable_ceiling_bytes(), 96);
    assert_eq!(first_status.budget_device_wide_usable_ceiling_bytes(), 128);
    assert_eq!(second_status.budget_device_wide_usable_ceiling_bytes(), 96);
    first
        .root
        .maintenance_controller
        .grow_pool(&first.pool_ids[0], 96)
        .unwrap();
    let first_status = &first.root.maintenance_controller.status().unwrap();
    let second_status = &second.root.maintenance_controller.status().unwrap();
    assert_eq!(first_status.process_claimed_bytes(), 96);
    assert_eq!(first_status.budget_claimed_bytes(), 96);
    assert_eq!(second_status.budget_claimed_bytes(), 0);
    let second_deferred = match second
        .root
        .trusted_runtime_binding()
        .unwrap()
        .try_admit_request(
            request_admission(),
            RunId::new("run/process-wide-deferred").unwrap(),
            RequestIdentity::new("request/process-wide-deferred").unwrap(),
        )
        .unwrap()
    {
        RequestResourceAdmissionDecision::BackingDeferred(deferred) => deferred,
        _ => panic!("zero-resident second plan must defer its own backing"),
    };
    let DynamicDeferredMaintenanceOutcome::WaitForRelease {
        wait_condition,
        pressure,
        ..
    } = second_deferred.maintain().unwrap()
    else {
        panic!("process-wide pressure must become a typed capacity wait")
    };
    assert_eq!(
        pressure.device_capacity().unwrap().scope(),
        &DeviceCapacityPressureScope::ProcessWide
    );
    assert_eq!(pressure.requested_bytes(), 64);
    assert_eq!(pressure.available_bytes(), 0);
    assert!(wait_condition
        .observed()
        .iter()
        .any(|entry| { entry.source() == CapacityAvailabilitySource::ProcessDeviceCapacity }));
    let registration = second
        .root
        .register_capacity_waiter(&wait_condition)
        .unwrap();
    assert!(!registration.recheck().unwrap().should_retry());
    assert!(matches!(
        second
            .root
            .maintenance_controller
            .grow_pool(&second.pool_ids[0], 64),
        Err(VNextError::DeviceCapacityUnavailable(pressure))
            if pressure.scope() == &DeviceCapacityPressureScope::ProcessWide
                && pressure.requested_bytes() == 64
                && pressure.available_bytes() == 0
    ));
    drop(foreign);
    drop(first);
    assert!(registration.recheck().unwrap().should_retry());
    second
        .root
        .maintenance_controller
        .grow_pool(&second.pool_ids[0], 64)
        .unwrap();
}

#[test]
fn ten_thousand_steady_claim_release_cycles_allocate_zero_device_buffers() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'a',
        1,
        64,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 64);
    let harness = harness(Arc::clone(&runtime), catalog, 64, false);
    harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();
    let baseline_allocations = runtime.allocate_calls();
    let pool = Arc::clone(&harness.root.dynamic_pools.pools[&harness.pool_ids[0]]);
    for _ in 0..10_000 {
        drop(claim_size(&harness.root.dynamic_pools, &pool, 64));
    }
    assert_eq!(runtime.allocate_calls() - baseline_allocations, 0);
    let state = pool.state.lock().unwrap();
    assert_eq!(state.allocator.free_bytes, 64);
    assert_eq!(state.allocator.largest_contiguous_bytes(), 64);
    assert_eq!(state.allocator.by_offset.len(), 1);
    assert_eq!(
        state
            .allocator
            .by_offset
            .values()
            .next()
            .unwrap()
            .length_bytes,
        64
    );
}

#[test]
fn executing_wave_bounds_optional_state_growth_but_admits_the_next_real_request() {
    let fixed = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'a',
        1,
        512,
        TestDemand::Fixed,
    );
    let kv = pool_catalog(
        paged_profile(),
        AllocationLifetime::Sequence,
        'b',
        1,
        512,
        TestDemand::Tokens,
    );
    let step = pool_catalog(
        linear_profile(),
        AllocationLifetime::Step,
        'c',
        1,
        512,
        TestDemand::Fixed,
    );
    let fixed_id = fixed.pool_id.clone();
    let kv_id = kv.pool_id.clone();
    let step_id = step.pool_id.clone();
    let catalog = combine_catalogs(&[fixed, kv, step]);
    let harness = harness(new_runtime(&catalog, 1536), catalog, 1536, false);
    let root = &harness.root;
    let wave = std::num::NonZeroU32::new(2).unwrap();
    root.configure_prefill_pool_growth(wave, 0);
    let status = root.dynamic_pool_status().unwrap();
    let ceiling = |id| {
        status
            .pools()
            .iter()
            .find(|pool| pool.pool_id() == id)
            .unwrap()
            .optional_growth_ceiling_bytes()
    };
    assert_eq!(ceiling(&fixed_id), 128);
    assert_eq!(ceiling(&step_id), 128);
    assert_eq!(ceiling(&kv_id), 512);

    root.maintenance_controller
        .grow_pool(&fixed_id, 128)
        .unwrap();
    let first = admitted_request(root, "wave/first");
    let second = admitted_request(root, "wave/second");
    let binding = root.trusted_runtime_binding().unwrap();
    let third = binding
        .try_admit_request(
            request_admission(),
            RunId::new("run/wave/third").unwrap(),
            RequestIdentity::new("request/wave/third").unwrap(),
        )
        .unwrap();
    let maintenance = match third {
        RequestResourceAdmissionDecision::BackingDeferred(deferred) => deferred.maintain().unwrap(),
        RequestResourceAdmissionDecision::Deferred(deferred) => {
            root.maintain_for_admission_deferred(&deferred).unwrap()
        }
        _ => panic!("the third request must need additional fixed state"),
    };
    let DynamicDeferredMaintenanceOutcome::Maintained(receipt) = maintenance else {
        panic!("the real request must grow backing beyond the wave");
    };
    assert_eq!(receipt.growths()[0].chunk_bytes(), 64);
    assert_eq!(receipt.growths()[0].published_capacity_bytes(), 192);
    let third = admitted_request(root, "wave/third");
    drop((third, second, first, binding));
    close_dynamic_test_root(harness.root);
}

#[test]
fn funded_fixed_prefills_share_the_last_wave_allocation_and_skip_cold_state() {
    for (budget, expected_resident, expected_lookahead) in [(512, 192, 1), (128, 128, 0)] {
        let fixed = pool_catalog(
            linear_profile(),
            AllocationLifetime::Request,
            'a',
            1,
            512,
            TestDemand::Fixed,
        );
        let pool = fixed.pool_id.clone();
        let harness = harness(new_runtime(&fixed, budget), fixed, budget, false);
        let root = &harness.root;
        root.configure_prefill_pool_growth(std::num::NonZeroU32::new(2).unwrap(), 1);
        assert_eq!(root.immediately_backed_fixed_prefills(3), 0);
        root.maintenance_controller.initialize_pool(&pool).unwrap();
        let first = admitted_request(root, "lookahead/first");
        assert_eq!(root.immediately_backed_fixed_prefills(3), 0);
        let binding = root.trusted_runtime_binding().unwrap();
        let second = binding
            .try_admit_request(
                request_admission(),
                RunId::new("run/lookahead/second").unwrap(),
                RequestIdentity::new("request/lookahead/second").unwrap(),
            )
            .unwrap();
        let growth = match second {
            RequestResourceAdmissionDecision::BackingDeferred(d) => d.maintain().unwrap(),
            RequestResourceAdmissionDecision::Deferred(d) => {
                root.maintain_for_admission_deferred(&d).unwrap()
            }
            _ => panic!("the final member of the executing wave requires backing"),
        };
        let DynamicDeferredMaintenanceOutcome::Maintained(receipt) = growth else {
            panic!("the wave must install its physical state");
        };
        assert_eq!(
            receipt.growths()[0].published_capacity_bytes(),
            expected_resident
        );
        let second = admitted_request(root, "lookahead/second");
        assert_eq!(
            root.immediately_backed_fixed_prefills(3),
            expected_lookahead
        );
        let third = (expected_lookahead > 0).then(|| admitted_request(root, "lookahead/third"));
        assert_eq!(root.immediately_backed_fixed_prefills(3), 0);
        assert_eq!(harness.runtime.allocate_calls(), 2);
        drop((third, second, first, binding));
        close_dynamic_test_root(harness.root);
    }
}

#[test]
fn controller_maintains_current_deferral_and_retries_stale_epoch_without_growth() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'a',
        1,
        256,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 256);
    let harness = harness(Arc::clone(&runtime), catalog, 256, false);
    let binding = harness.root.trusted_runtime_binding().unwrap();
    let decision = binding
        .try_admit_request(
            request_admission(),
            RunId::new("run/controller-deferred").unwrap(),
            RequestIdentity::new("request/controller-deferred").unwrap(),
        )
        .unwrap();
    let RequestResourceAdmissionDecision::BackingDeferred(deferred) = decision else {
        panic!("zero-resident pool must expose physical deferral")
    };
    let before = &harness.root.maintenance_controller.status().unwrap();
    assert_eq!(before.pools().len(), 1);
    assert_eq!(before.pools()[0].pool_id(), &harness.pool_ids[0]);
    assert_eq!(
        before.pools()[0].domain_id(),
        harness.root.dynamic_pools.pools[&harness.pool_ids[0]]
            .domain
            .domain_id
    );
    assert_eq!(before.pools()[0].resident_bytes(), 0);
    assert_eq!(before.budget_claimed_bytes(), 0);

    let DynamicDeferredMaintenanceOutcome::Maintained(receipt) = deferred.maintain().unwrap()
    else {
        panic!("current deferral must be maintained")
    };
    assert_eq!(receipt.growths().len(), 1);
    assert_eq!(runtime.allocate_calls(), 1);
    let DynamicDeferredMaintenanceOutcome::RetryAdmission { current_epochs } =
        deferred.maintain().unwrap()
    else {
        panic!("stale deferral must retry without another growth")
    };
    assert_ne!(current_epochs, deferred.evidence().epochs());
    assert_eq!(runtime.allocate_calls(), 1);
}

#[test]
fn sequence_backing_deferral_remains_current_while_parent_request_is_retained() {
    let request_catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'd',
        1,
        64,
        TestDemand::Fixed,
    );
    let sequence_catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Sequence,
        'e',
        1,
        128,
        TestDemand::Fixed,
    );
    let request_pool_id = request_catalog.pool_id.clone();
    let sequence_pool_id = sequence_catalog.pool_id.clone();
    let catalog = combine_catalogs(&[request_catalog, sequence_catalog]);
    let runtime = new_runtime(&catalog, 192);
    let harness = harness(Arc::clone(&runtime), catalog, 192, false);
    harness
        .root
        .maintenance_controller
        .initialize_pool(&request_pool_id)
        .unwrap();
    let request = admitted_request(&harness.root, "retained-parent-deferral");
    let admission = SequenceResourceAdmissionRequest::new(
        work(1),
        AdmissionFitPolicy::FullInputMustFit,
        AdmissionPressureAction::WaitForRelease,
    )
    .unwrap();
    let SequenceResourceAdmissionDecision::BackingDeferred(deferred) =
        request.try_admit_sequence(admission).unwrap()
    else {
        panic!("zero-resident sequence backing must defer")
    };

    let DynamicDeferredMaintenanceOutcome::Maintained(receipt) = deferred.maintain().unwrap()
    else {
        panic!("retained parent must keep the child backing evidence current")
    };
    assert_eq!(receipt.growths().len(), 1);
    assert_eq!(receipt.growths()[0].pool_id(), &sequence_pool_id);
    assert_eq!(runtime.allocate_calls(), 2);

    drop(deferred);
    drop(request);
    close_dynamic_test_root(harness.root);
}

#[test]
fn sequence_backing_deferral_retains_exact_parent_after_external_parent_release() {
    let request_catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'f',
        1,
        64,
        TestDemand::Fixed,
    );
    let sequence_catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Sequence,
        '1',
        1,
        128,
        TestDemand::Fixed,
    );
    let request_pool_id = request_catalog.pool_id.clone();
    let catalog = combine_catalogs(&[request_catalog, sequence_catalog]);
    let runtime = new_runtime(&catalog, 192);
    let harness = harness(Arc::clone(&runtime), catalog, 192, false);
    harness
        .root
        .maintenance_controller
        .initialize_pool(&request_pool_id)
        .unwrap();
    let request = admitted_request(&harness.root, "released-parent-deferral");
    let admission = SequenceResourceAdmissionRequest::new(
        work(1),
        AdmissionFitPolicy::FullInputMustFit,
        AdmissionPressureAction::WaitForRelease,
    )
    .unwrap();
    let SequenceResourceAdmissionDecision::BackingDeferred(deferred) =
        request.try_admit_sequence(admission).unwrap()
    else {
        panic!("zero-resident sequence backing must defer")
    };
    let parent_authority = request.request_authority();
    assert_eq!(deferred.parent().request_authority(), parent_authority);
    drop(request);

    let DynamicDeferredMaintenanceOutcome::Maintained(receipt) = deferred.maintain().unwrap()
    else {
        panic!("typed sequence deferral must retain its exact parent authority")
    };
    assert_eq!(receipt.growths().len(), 1);
    assert_eq!(runtime.allocate_calls(), 2);
    let retained = deferred.into_parent();
    assert_eq!(retained.request_authority(), parent_authority);
    drop(retained);
    close_dynamic_test_root(harness.root);
}

#[test]
fn descriptor_mismatch_is_observable_and_explicit_cleanup_returns_its_grant() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'a',
        1,
        128,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 128);
    runtime.mismatch_on_call(1);
    let harness = harness(Arc::clone(&runtime), catalog, 128, false);
    assert!(harness
        .root
        .maintenance_controller
        .grow_pool(&harness.pool_ids[0], 64)
        .is_err());
    let quarantined = &harness.root.maintenance_controller.status().unwrap();
    assert_eq!(quarantined.process_claimed_bytes(), 64);
    assert_eq!(quarantined.budget_claimed_bytes(), 64);
    assert_eq!(quarantined.pools()[0].resident_bytes(), 0);
    assert_eq!(quarantined.pools()[0].quarantined_chunks(), 1);
    assert_eq!(quarantined.pools()[0].quarantined_bytes(), 64);
    assert_eq!(quarantined.pools()[0].descriptor_mismatch_chunks(), 1);
    assert_eq!(quarantined.pools()[0].publication_rejected_chunks(), 0);
    assert!(matches!(
        harness.root.try_release_idle_dynamic_backing().unwrap(),
        IdleDynamicReleaseOutcome::Busy(IdleDynamicReleaseBusy::Pool {
            quarantined_chunks: 1,
            ..
        })
    ));
    assert!(matches!(
        harness.root.try_retain_idle_dynamic_backing(64).unwrap(),
        IdleDynamicBackingOutcome::Busy(IdleDynamicReleaseBusy::Pool {
            quarantined_chunks: 1,
            ..
        })
    ));
    assert_eq!(&harness.root.dynamic_pool_status().unwrap(), quarantined);
    let before_release = harness
        .root
        .dynamic_pools
        .budget
        .availability_snapshot()
        .unwrap();

    let released = harness
        .root
        .maintenance_controller
        .release_quarantined_chunks()
        .unwrap();
    assert_eq!(released.released_chunks(), 1);
    assert_eq!(released.released_bytes(), 64);
    assert_eq!(released.pools().len(), 1);
    let clean = &harness.root.maintenance_controller.status().unwrap();
    assert_eq!(clean.process_claimed_bytes(), 0);
    assert_eq!(clean.budget_claimed_bytes(), 0);
    assert_eq!(clean.pools()[0].quarantined_chunks(), 0);
    let after_release = harness
        .root
        .dynamic_pools
        .budget
        .availability_snapshot()
        .unwrap();
    assert!(after_release.plan_epoch() > before_release.plan_epoch());
    assert!(after_release.process_epoch() > before_release.process_epoch());
}

#[test]
fn concurrent_initialization_allocates_and_publishes_exactly_once() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'a',
        1,
        128,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 128);
    let harness = harness(Arc::clone(&runtime), catalog, 128, false);
    let barrier = Arc::new(std::sync::Barrier::new(DYNAMIC_POOL_CONCURRENT_WORKERS + 1));
    let outcomes = std::thread::scope(|scope| {
        let worker_barrier = Arc::clone(&barrier);
        let controller = &harness.root.maintenance_controller;
        let worker_pool = harness.pool_ids[0].clone();
        let caller_pool = harness.pool_ids[0].clone();
        let worker = std::thread::Builder::new()
            .name("vnext-dynamic-pool-initializer".to_owned())
            .spawn_scoped(scope, move || {
                worker_barrier.wait();
                controller.initialize_pool(&worker_pool).unwrap().is_some()
            })
            .expect("the single bounded dynamic-pool worker starts");
        barrier.wait();
        let caller = controller.initialize_pool(&caller_pool).unwrap().is_some();
        [caller, worker.join().unwrap()]
    });
    assert_eq!(outcomes.into_iter().filter(|grew| *grew).count(), 1);
    assert_eq!(runtime.allocate_calls(), 1);
    let status = &harness.root.maintenance_controller.status().unwrap();
    assert_eq!(status.pools()[0].resident_bytes(), 64);
    assert_eq!(status.pools()[0].resident_chunks(), 1);
}

#[test]
fn maintenance_panic_cancels_pending_capacity_and_poison_closes_the_controller() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'a',
        1,
        128,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 128);
    runtime.panic_on_call(1);
    let harness = harness(Arc::clone(&runtime), catalog, 128, false);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = harness
            .root
            .maintenance_controller
            .initialize_pool(&harness.pool_ids[0]);
    }));
    assert!(result.is_err());
    let pool = &harness.root.dynamic_pools.pools[&harness.pool_ids[0]];
    let state = pool.state.lock().unwrap();
    assert_eq!(state.pending_growth_bytes, 0);
    assert_eq!(state.resident_bytes, 0);
    assert!(state.chunks.is_empty());
    drop(state);
    let account = harness
        .root
        .dynamic_pools
        .budget
        .account
        .state
        .lock()
        .unwrap();
    assert_eq!(account.usage.claimed_bytes, 0);
    drop(account);
    assert!(harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .is_err());
    assert!(harness.root.try_release_idle_dynamic_backing().is_err());
}

#[test]
fn unsplit_plan_owner_drops_all_buffers_before_backend_context() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'a',
        1,
        128,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 128);
    let dropped_after_backend = runtime.dropped_after_backend_probe();
    let harness = harness(Arc::clone(&runtime), catalog, 128, false);
    harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();
    let Harness {
        root,
        runtime: harness_runtime,
        pool_ids: _,
    } = harness;
    let pools = Arc::downgrade(&root.dynamic_pools);
    drop(harness_runtime);
    drop(runtime);
    drop(root);
    assert!(pools.upgrade().is_none());
    assert!(!dropped_after_backend.load(Ordering::Acquire));
}

#[test]
fn multi_pool_invalid_request_and_prepared_drop_have_zero_partial_claim() {
    let combined = combine_catalogs(&[
        pool_catalog(
            linear_profile(),
            AllocationLifetime::Request,
            'a',
            1,
            128,
            TestDemand::Fixed,
        ),
        pool_catalog(
            linear_profile(),
            AllocationLifetime::Request,
            'b',
            1,
            128,
            TestDemand::Fixed,
        ),
    ]);
    let runtime = new_runtime(&combined, 256);
    let harness = harness(runtime, combined, 256, false);
    harness
        .root
        .maintenance_controller
        .initialize_pools(&harness.pool_ids)
        .unwrap();
    let first = &harness.root.dynamic_pools.pools[&harness.pool_ids[0]];
    let second = &harness.root.dynamic_pools.pools[&harness.pool_ids[1]];
    let valid = evaluated_request(first, 64);
    let invalid = evaluated_request(second, 1);
    assert!(harness
        .root
        .dynamic_pools
        .prepare_claim(&[valid, invalid])
        .is_err());
    for pool in harness.root.dynamic_pools.pools.values() {
        let state = pool.state.lock().unwrap();
        assert_eq!(state.allocator.free_bytes, 64);
        assert_eq!(state.chunks.values().next().unwrap().live_segments, 0);
    }

    let valid_requests = harness
        .pool_ids
        .iter()
        .map(|pool_id| {
            let pool = &harness.root.dynamic_pools.pools[pool_id];
            evaluated_request(pool, 64)
        })
        .collect::<Vec<_>>();
    let BackingPrepareDecision::Prepared(prepared) = harness
        .root
        .dynamic_pools
        .prepare_claim(&valid_requests)
        .unwrap()
    else {
        panic!("both initialized pools must prepare")
    };
    drop(prepared);
    for pool in harness.root.dynamic_pools.pools.values() {
        let state = pool.state.lock().unwrap();
        assert_eq!(state.allocator.free_bytes, 64);
        assert_eq!(state.chunks.values().next().unwrap().live_segments, 0);
    }
}

#[test]
fn nth_pool_allocator_fault_rolls_back_prior_pool_and_poison_closes_faulted_pool() {
    let combined = combine_catalogs(&[
        pool_catalog(
            linear_profile(),
            AllocationLifetime::Request,
            'a',
            1,
            128,
            TestDemand::Fixed,
        ),
        pool_catalog(
            linear_profile(),
            AllocationLifetime::Request,
            'b',
            1,
            128,
            TestDemand::Fixed,
        ),
    ]);
    let runtime = new_runtime(&combined, 256);
    let harness = harness(runtime, combined, 256, false);
    harness
        .root
        .maintenance_controller
        .initialize_pools(&harness.pool_ids)
        .unwrap();
    let faulted = &harness.root.dynamic_pools.pools[&harness.pool_ids[1]];
    faulted.state.lock().unwrap().allocator.by_offset.clear();
    let requests = harness
        .pool_ids
        .iter()
        .map(|pool_id| {
            let pool = &harness.root.dynamic_pools.pools[pool_id];
            evaluated_request(pool, 64)
        })
        .collect::<Vec<_>>();
    assert!(harness.root.dynamic_pools.prepare_claim(&requests).is_err());
    let first = harness.root.dynamic_pools.pools[&harness.pool_ids[0]]
        .state
        .lock()
        .unwrap();
    assert!(!first.poisoned);
    assert_eq!(first.allocator.free_bytes, 64);
    assert_eq!(first.allocator.by_offset.len(), 1);
    assert_eq!(first.chunks.values().next().unwrap().live_segments, 0);
    drop(first);
    let second = faulted.state.lock().unwrap();
    assert!(second.poisoned);
    assert_eq!(second.chunks.values().next().unwrap().live_segments, 0);
}

#[test]
fn contiguous_index_selects_from_ten_thousand_fragmented_holes_in_one_probe() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'a',
        1,
        64,
        TestDemand::Fixed,
    );
    let mut index = FreeExtentIndex::default();
    for hole in 0..10_000_u64 {
        index.insert_extent(1, 1, hole * 128, 64).unwrap();
    }
    assert_eq!(index.by_offset.len(), 10_000);
    let before = index.search_probes;
    let segment = index
        .allocate_contiguous(&catalog.pool_id, 64)
        .unwrap()
        .expect("one indexed hole fits");
    assert_eq!(index.search_probes - before, 1);
    assert_eq!(segment.length_bytes(), 64);
    assert_eq!(index.by_offset.len(), 9_999);
}

#[test]
fn paged_internal_fault_restores_segments_selected_earlier_in_the_same_call() {
    let catalog = pool_catalog(
        paged_profile(),
        AllocationLifetime::Request,
        'a',
        1,
        128,
        TestDemand::Fixed,
    );
    let mut index = FreeExtentIndex::default();
    index.insert_extent(1, 1, 0, 64).unwrap();
    index.insert_extent(2, 2, 0, 64).unwrap();
    index.by_offset.get_mut(&(2, 0)).unwrap().length_bytes = 32;
    assert!(index.allocate_paged(&catalog.pool_id, 128, 64).is_err());
    assert_eq!(index.free_bytes, 128);
    assert_eq!(index.by_offset.len(), 2);
    assert_eq!(index.by_offset[&(1, 0)].length_bytes, 64);
    assert!(index.by_size.contains(&(64, 1, 1, 0)));
}

mod idle_trim_tests {
    use super::*;

    #[test]
    fn partial_idle_retention_keeps_largest_whole_chunks_and_their_original_grants() {
        for (cap, expected_sizes) in [
            (384, vec![64, 128, 192]),
            (256, vec![64, 192]),
            (192, vec![192]),
            (191, vec![128]),
            (63, vec![]),
            (0, vec![]),
        ] {
            let catalog = pool_catalog(
                linear_profile(),
                AllocationLifetime::Request,
                'a',
                1,
                384,
                TestDemand::Fixed,
            );
            let runtime = new_runtime(&catalog, 384);
            let harness = harness(runtime.clone(), catalog, 384, false);
            for bytes in [64, 128, 192] {
                harness
                    .root
                    .maintenance_controller
                    .grow_pool(&harness.pool_ids[0], bytes)
                    .unwrap();
            }
            let budget = Arc::clone(&harness.root.dynamic_pools.budget);
            let originals = {
                let state = harness.root.dynamic_pools.pools[&harness.pool_ids[0]]
                    .state
                    .lock()
                    .unwrap();
                state
                    .chunks
                    .values()
                    .map(|chunk| (chunk.backing._grant.bytes(), Arc::downgrade(&chunk.backing)))
                    .collect::<Vec<_>>()
            };
            let retained_bytes: u64 = expected_sizes.iter().sum();
            let released = match harness
                .root
                .try_retain_largest_idle_dynamic_chunks(cap)
                .unwrap()
            {
                IdleDynamicBackingOutcome::Retained(receipt) => {
                    assert_eq!(receipt.retained_bytes(), retained_bytes);
                    assert_eq!(receipt.retained_chunks(), expected_sizes.len());
                    receipt.released().cloned()
                }
                IdleDynamicBackingOutcome::Released(receipt) => {
                    assert!(expected_sizes.is_empty());
                    Some(receipt)
                }
                IdleDynamicBackingOutcome::Busy(reason) => panic!("idle plan is busy: {reason:?}"),
            };
            if retained_bytes == 384 {
                assert!(released.is_none());
            } else {
                let receipt = released.unwrap();
                assert_eq!(receipt.reclaimed_bytes(), 384 - retained_bytes);
                assert_eq!(receipt.reclaimed_chunks(), 3 - expected_sizes.len());
                assert_eq!(receipt.pools().len(), 1);
                assert_eq!(
                    receipt.pools()[0].published_capacity_bytes(),
                    retained_bytes
                );
            }
            for (bytes, backing) in &originals {
                assert_eq!(backing.upgrade().is_some(), expected_sizes.contains(bytes));
            }
            let status = harness.root.dynamic_pool_status().unwrap();
            assert_eq!(status.budget_claimed_bytes(), retained_bytes);
            assert_eq!(status.process_claimed_bytes(), retained_bytes);
            assert_eq!(status.pools()[0].resident_bytes(), retained_bytes);
            // Only released chunks return capacity; a retained chunk's actual
            // grant continues to exclude competing allocations.
            assert!(matches!(
                DeviceCapacityReservation::reserve(&budget, 385 - retained_bytes),
                Err(VNextError::DeviceCapacityUnavailable(_))
            ));
            if retained_bytes < 384 {
                drop(DeviceCapacityReservation::reserve(&budget, 384 - retained_bytes).unwrap());
            }
            let allocation_calls = runtime.allocate_calls();
            if expected_sizes.is_empty() {
                // A cold pool can grow again through the normal controller.
                harness
                    .root
                    .maintenance_controller
                    .initialize_pools(&harness.pool_ids)
                    .unwrap();
            } else {
                assert!(matches!(
                    harness.root.try_retain_largest_idle_dynamic_chunks(cap).unwrap(),
                    IdleDynamicBackingOutcome::Retained(receipt)
                        if receipt.retained_bytes() == retained_bytes && receipt.released().is_none()
                ));
            }
            // Retention itself supplies no authority. A real request still
            // claims and returns a normal descriptor-backed physical extent.
            let request = admitted_request(&harness.root, "partial-idle-reuse");
            assert_eq!(
                runtime.allocate_calls(),
                allocation_calls + u64::from(expected_sizes.is_empty())
            );
            drop(request);
            close_dynamic_test_root(harness.root);
            assert!(originals
                .iter()
                .all(|(_, backing)| backing.upgrade().is_none()));
            drop(DeviceCapacityReservation::reserve(&budget, 384).unwrap());
        }
    }

    #[test]
    fn partial_idle_retention_ties_follow_pool_order_and_cold_pool_regrows() {
        let catalogs = ['a', 'b'].map(|layout| {
            pool_catalog(
                linear_profile(),
                AllocationLifetime::Request,
                layout,
                1,
                64,
                TestDemand::Fixed,
            )
        });
        let catalog = combine_catalogs(&catalogs);
        let runtime = new_runtime(&catalog, 128);
        let harness = harness(runtime.clone(), catalog, 128, false);
        harness
            .root
            .maintenance_controller
            .initialize_pools(&harness.pool_ids)
            .unwrap();
        let originals = harness
            .root
            .dynamic_pools
            .pools
            .values()
            .map(|pool| {
                let state = pool.state.lock().unwrap();
                Arc::downgrade(&state.chunks.values().next().unwrap().backing)
            })
            .collect::<Vec<_>>();
        let IdleDynamicBackingOutcome::Retained(receipt) = harness
            .root
            .try_retain_largest_idle_dynamic_chunks(64)
            .unwrap()
        else {
            panic!("one of the two equal-sized chunks fits");
        };
        assert_eq!(receipt.retained_bytes(), 64);
        assert_eq!(receipt.retained_chunks(), 1);
        assert_eq!(receipt.released().unwrap().reclaimed_bytes(), 64);
        assert!(originals[0].upgrade().is_some());
        assert!(originals[1].upgrade().is_none());
        let calls = runtime.allocate_calls();
        harness
            .root
            .maintenance_controller
            .initialize_pools(&harness.pool_ids)
            .unwrap();
        assert_eq!(runtime.allocate_calls(), calls + 1);
        assert!(originals[0].upgrade().is_some());
        let request = admitted_request(&harness.root, "partial-idle-mixed-warm-cold");
        drop(request);
        let budget = Arc::clone(&harness.root.dynamic_pools.budget);
        assert_eq!(
            harness
                .root
                .dynamic_pool_status()
                .unwrap()
                .budget_claimed_bytes(),
            128
        );
        close_dynamic_test_root(harness.root);
        assert!(originals[0].upgrade().is_none());
        drop(DeviceCapacityReservation::reserve(&budget, 128).unwrap());
    }

    #[test]
    fn exact_retention_bound_preserves_chunks_and_grants_until_original_root_close() {
        let catalogs = ['a', 'b'].map(|layout| {
            pool_catalog(
                linear_profile(),
                AllocationLifetime::Request,
                layout,
                1,
                64,
                TestDemand::Fixed,
            )
        });
        let catalog = combine_catalogs(&catalogs);
        let runtime = new_runtime(&catalog, 128);
        let harness = harness(runtime.clone(), catalog, 128, false);
        harness
            .root
            .maintenance_controller
            .initialize_pools(&harness.pool_ids)
            .unwrap();
        let budget = Arc::clone(&harness.root.dynamic_pools.budget);
        let original_backing = harness
            .root
            .dynamic_pools
            .pools
            .values()
            .map(|pool| {
                let state = pool.state.lock().unwrap();
                Arc::downgrade(&state.chunks.values().next().unwrap().backing)
            })
            .collect::<Vec<_>>();
        let before = harness.root.dynamic_pool_status().unwrap();
        let allocation_calls = runtime.allocate_calls();
        let IdleDynamicBackingOutcome::Retained(receipt) =
            harness.root.try_retain_idle_dynamic_backing(128).unwrap()
        else {
            panic!("the exact total bound retains both idle pools");
        };
        assert_eq!(receipt.retained_bytes(), 128);
        assert_eq!(receipt.retained_chunks(), 2);
        assert_eq!(harness.root.dynamic_pool_status().unwrap(), before);
        assert!(original_backing
            .iter()
            .all(|backing| backing.upgrade().is_some()));
        assert!(matches!(
            DeviceCapacityReservation::reserve(&budget, 1),
            Err(VNextError::DeviceCapacityUnavailable(_))
        ));

        // Retention is not an admission permit: the next real request claims
        // the existing extents through ordinary authority checks.
        let request = admitted_request(&harness.root, "retained-idle-backing");
        assert_eq!(runtime.allocate_calls(), allocation_calls);
        drop(request);
        assert_eq!(
            harness
                .root
                .dynamic_pool_status()
                .unwrap()
                .budget_claimed_bytes(),
            128
        );

        close_dynamic_test_root(harness.root);
        assert!(original_backing
            .iter()
            .all(|backing| backing.upgrade().is_none()));
        // The receipt and independent budget reference survive close, but
        // neither keeps any native backing or physical capacity grant alive.
        assert_eq!(receipt.retained_bytes(), 128);
        let full_capacity = DeviceCapacityReservation::reserve(&budget, 128).unwrap();
        drop(full_capacity);
    }

    #[test]
    fn retention_below_total_or_zero_releases_all_pools_atomically() {
        for maximum_bytes in [127, 0] {
            let catalogs = ['a', 'b'].map(|layout| {
                pool_catalog(
                    linear_profile(),
                    AllocationLifetime::Request,
                    layout,
                    1,
                    64,
                    TestDemand::Fixed,
                )
            });
            let catalog = combine_catalogs(&catalogs);
            let runtime = new_runtime(&catalog, 128);
            let harness = harness(runtime, catalog, 128, false);
            harness
                .root
                .maintenance_controller
                .initialize_pools(&harness.pool_ids)
                .unwrap();
            let IdleDynamicBackingOutcome::Released(receipt) = harness
                .root
                .try_retain_idle_dynamic_backing(maximum_bytes)
                .unwrap()
            else {
                panic!("an exceeded or zero retention bound releases all idle backing");
            };
            assert_eq!(receipt.reclaimed_bytes(), 128);
            assert_eq!(receipt.reclaimed_chunks(), 2);
            let after = harness.root.dynamic_pool_status().unwrap();
            assert_eq!(after.budget_claimed_bytes(), 0);
            assert_eq!(after.process_claimed_bytes(), 0);
            assert!(after.pools().iter().all(|pool| pool.resident_bytes() == 0));
            assert!(matches!(
                harness.root.try_retain_idle_dynamic_backing(0).unwrap(),
                IdleDynamicBackingOutcome::Released(receipt) if receipt.reclaimed_bytes() == 0
            ));
            close_dynamic_test_root(harness.root);
        }
    }

    #[test]
    fn idle_trim_is_atomic_across_pools_and_rejects_live_authorities_and_backing_aliases() {
        let catalogs = ['a', 'b'].map(|layout| {
            pool_catalog(
                linear_profile(),
                AllocationLifetime::Request,
                layout,
                1,
                128,
                TestDemand::Fixed,
            )
        });
        let catalog = combine_catalogs(&catalogs);
        let runtime = new_runtime(&catalog, 512);
        let harness = harness(runtime, catalog, 512, false);
        harness
            .root
            .maintenance_controller
            .initialize_pools(&harness.pool_ids)
            .unwrap();
        let request = admitted_request(&harness.root, "idle-trim-live");
        let before = harness.root.dynamic_pool_status().unwrap();
        assert!(matches!(
            harness.root.try_release_idle_dynamic_backing().unwrap(),
            IdleDynamicReleaseOutcome::Busy(IdleDynamicReleaseBusy::LogicalAuthorities { .. })
        ));
        assert!(matches!(
            harness.root.try_retain_idle_dynamic_backing(512).unwrap(),
            IdleDynamicBackingOutcome::Busy(IdleDynamicReleaseBusy::LogicalAuthorities { .. })
        ));
        assert_eq!(harness.root.dynamic_pool_status().unwrap(), before);
        drop(request);
        let pool = &harness.root.dynamic_pools.pools[&harness.pool_ids[1]];
        let (alias, old_epoch) = {
            let state = pool.state.lock().unwrap();
            (
                state.chunks.values().next().unwrap().backing.clone(),
                state.chunks.epoch(),
            )
        };
        let before = harness.root.dynamic_pool_status().unwrap();
        assert!(matches!(
            harness.root.try_release_idle_dynamic_backing().unwrap(),
            IdleDynamicReleaseOutcome::Busy(IdleDynamicReleaseBusy::Pool {
                externally_retained_chunks: 1,
                ..
            })
        ));
        assert!(matches!(
            harness.root.try_retain_idle_dynamic_backing(512).unwrap(),
            IdleDynamicBackingOutcome::Busy(IdleDynamicReleaseBusy::Pool {
                externally_retained_chunks: 1,
                ..
            })
        ));
        assert_eq!(harness.root.dynamic_pool_status().unwrap(), before);
        drop(alias);
        let IdleDynamicReleaseOutcome::Released(receipt) =
            harness.root.try_release_idle_dynamic_backing().unwrap()
        else {
            panic!("all actual authorities have been released");
        };
        assert_eq!(receipt.reclaimed_bytes(), before.budget_claimed_bytes());
        assert_eq!(receipt.pools().len(), 2);
        let after = harness.root.dynamic_pool_status().unwrap();
        assert_eq!(after.process_claimed_bytes(), 0);
        assert!(after.pools().iter().all(|pool| pool.resident_bytes() == 0));
        assert!(pool.state.lock().unwrap().chunks.epoch() > old_epoch);
        assert!(!harness.root.is_closing());
        harness
            .root
            .maintenance_controller
            .initialize_pools(&harness.pool_ids)
            .unwrap();
        assert!(pool.state.lock().unwrap().chunks.epoch() > old_epoch);
        let request = admitted_request(&harness.root, "idle-trim-regrown");
        drop(request);
        let root = harness.root.clone();
        drop(harness);
        close_dynamic_test_root(root);
    }

    #[test]
    fn idle_trim_reports_busy_during_real_pending_native_growth_without_waiting_or_freeing() {
        let catalog = pool_catalog(
            linear_profile(),
            AllocationLifetime::Request,
            'a',
            1,
            128,
            TestDemand::Fixed,
        );
        let runtime = new_runtime(&catalog, 512);
        let harness = harness(runtime.clone(), catalog, 512, false);
        let entered = Arc::new(std::sync::Barrier::new(2));
        let resume = Arc::new(std::sync::Barrier::new(2));
        runtime.set_allocation_rendezvous(entered.clone(), resume.clone());
        let (outcome, retention, before, after) = std::thread::scope(|scope| {
            let controller = &harness.root.maintenance_controller;
            let pool = &harness.pool_ids[0];
            let worker = std::thread::Builder::new()
                .name("idle-trim-pending-growth".into())
                .spawn_scoped(scope, move || controller.initialize_pool(pool))
                .unwrap();
            entered.wait();
            let before = harness.root.dynamic_pool_status().unwrap();
            let outcome = harness.root.try_release_idle_dynamic_backing();
            let retention = harness.root.try_retain_idle_dynamic_backing(512);
            let after = harness.root.dynamic_pool_status().unwrap();
            resume.wait();
            worker.join().unwrap().unwrap();
            (outcome, retention, before, after)
        });
        assert!(before.pools()[0].pending_growth_bytes() > 0);
        assert_eq!(before, after);
        assert!(matches!(
            outcome.unwrap(),
            IdleDynamicReleaseOutcome::Busy(IdleDynamicReleaseBusy::PoolMaintenance { .. })
        ));
        assert!(matches!(
            retention.unwrap(),
            IdleDynamicBackingOutcome::Busy(IdleDynamicReleaseBusy::PoolMaintenance { .. })
        ));
        assert!(matches!(
            harness.root.try_release_idle_dynamic_backing().unwrap(),
            IdleDynamicReleaseOutcome::Released(_)
        ));
        assert_eq!(
            harness
                .root
                .dynamic_pool_status()
                .unwrap()
                .process_claimed_bytes(),
            0
        );
        close_dynamic_test_root(harness.root);
    }
}
