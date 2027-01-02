//! Dynamic pool scenarios share the same fault-injecting device and pool fixtures.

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

#[path = "dynamic_pool_tests/fixtures.rs"]
mod fixtures;
use fixtures::*;

#[path = "dynamic_pool_tests/allocation_layout_tests.rs"]
mod allocation_layout_tests;

#[path = "dynamic_pool_tests/deferred_admission_tests.rs"]
mod deferred_admission_tests;

#[path = "dynamic_pool_tests/extent_lifetime_tests.rs"]
mod extent_lifetime_tests;

#[path = "dynamic_pool_tests/idle_replacement_tests.rs"]
mod idle_replacement_tests;

#[path = "dynamic_pool_tests/idle_trim_tests.rs"]
mod idle_trim_tests;

#[path = "dynamic_pool_tests/lifecycle_tests.rs"]
mod lifecycle_tests;

#[path = "dynamic_pool_tests/pool_growth_tests.rs"]
mod pool_growth_tests;

#[path = "dynamic_pool_tests/rebalance_tests.rs"]
mod rebalance_tests;

#[path = "dynamic_pool_tests/request_state_tests.rs"]
mod request_state_tests;

#[path = "dynamic_pool_tests/resident_target_tests.rs"]
mod resident_target_tests;

#[path = "dynamic_pool_tests/reusable_step_tests.rs"]
mod reusable_step_tests;

#[path = "dynamic_pool_tests/rollback_tests.rs"]
mod rollback_tests;

#[path = "dynamic_pool_tests/sequence_backing_tests.rs"]
mod sequence_backing_tests;

#[path = "dynamic_pool_tests/sequence_session_tests.rs"]
mod sequence_session_tests;

#[path = "dynamic_pool_tests/step_backing_tests.rs"]
mod step_backing_tests;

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
