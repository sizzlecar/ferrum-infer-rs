//! Build pool descriptors, runtime resources and admitted work for the pool tests.

use super::*;

#[derive(Clone, Copy)]
pub(super) enum TestDemand {
    Fixed,
    Tokens,
}

#[derive(Clone)]
pub(super) struct PoolCatalog {
    pub(super) pools: Vec<DynamicBackingPoolSpec>,
    pub(super) descriptors: Vec<DynamicResourceDescriptor>,
    pub(super) pool_id: DynamicBackingPoolId,
    pub(super) profile: DynamicStorageProfile,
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

pub(super) fn pool_catalog(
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
pub(super) fn pool_catalog_with_options(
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

pub(super) fn shared_step_activation_catalog(profile: DynamicStorageProfile) -> PoolCatalog {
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

pub(super) fn combine_catalogs(catalogs: &[PoolCatalog]) -> PoolCatalog {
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

pub(super) struct Harness {
    pub(super) root: Arc<PlanRuntimeResources<TestRuntime>>,
    pub(super) runtime: Arc<TestRuntime>,
    pub(super) pool_ids: Vec<DynamicBackingPoolId>,
}

pub(super) fn new_runtime(catalog: &PoolCatalog, total_memory_bytes: u64) -> Arc<TestRuntime> {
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

pub(super) fn harness(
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

pub(super) fn harness_with_nodes(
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

pub(super) fn harness_with_reusable(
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

pub(super) fn harness_with_nodes_and_reusable(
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

pub(super) fn harness_with_checkpoint_policy(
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

pub(super) fn linear_profile() -> DynamicStorageProfile {
    DynamicStorageProfile::new(
        DynamicStorageAllocator::LinearArena,
        DynamicStorageView::Contiguous,
    )
    .unwrap()
}

pub(super) fn paged_profile() -> DynamicStorageProfile {
    DynamicStorageProfile::new(
        DynamicStorageAllocator::FixedBlockArena { block_bytes: 64 },
        DynamicStorageView::PagedRegions { block_bytes: 64 },
    )
    .unwrap()
}

pub(super) fn shape(tokens: u64) -> DynamicResourceShape {
    DynamicResourceShape::new(1, tokens, 1).unwrap()
}

pub(super) fn work(tokens: usize) -> ResourceWorkShape {
    ResourceWorkShape::single(token_span(tokens)).unwrap()
}

pub(super) fn work_with_ceiling(tokens: usize, maximum_tokens: usize) -> ResourceWorkShape {
    let token_ids = (0..tokens)
        .map(|token| u32::try_from(token).unwrap())
        .collect::<Vec<_>>();
    ResourceWorkShape::single(
        TokenSpanWork::from_token_ids_with_fit(&token_ids, 0..token_ids.len(), maximum_tokens)
            .unwrap(),
    )
    .unwrap()
}

pub(super) fn token_span(tokens: usize) -> TokenSpanWork {
    let token_ids = (0..tokens)
        .map(|token| u32::try_from(token).unwrap())
        .collect::<Vec<_>>();
    TokenSpanWork::from_token_ids(&token_ids, 0..token_ids.len()).unwrap()
}

pub(super) fn chunked_work(
    tokens: usize,
    immediate_range: std::ops::Range<usize>,
) -> ResourceWorkShape {
    let token_ids = (0..tokens)
        .map(|token| u32::try_from(token).unwrap())
        .collect::<Vec<_>>();
    ResourceWorkShape::single(TokenSpanWork::from_token_ids(&token_ids, immediate_range).unwrap())
        .unwrap()
}

pub(super) fn request_admission() -> RequestResourceAdmissionRequest {
    RequestResourceAdmissionRequest::new(
        work(1),
        AdmissionFitPolicy::ImmediateOnly,
        AdmissionPressureAction::WaitForRelease,
    )
    .unwrap()
}

pub(super) fn admitted_request(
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

pub(super) fn admitted_sequence(
    root: &Arc<PlanRuntimeResources<TestRuntime>>,
    suffix: &str,
) -> Arc<AdmittedSequenceResources<TestRuntime>> {
    admitted_sequence_with_ceiling(root, suffix, 1)
}

pub(super) fn admitted_sequence_with_ceiling(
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

pub(super) fn begin_request_state_test_step(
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

pub(super) fn close_dynamic_test_root(root: Arc<PlanRuntimeResources<TestRuntime>>) {
    match PlanRuntimeResources::close(root) {
        Ok(PlanRuntimeCloseOutcome::Closed(_)) => {}
        Ok(PlanRuntimeCloseOutcome::Referenced { strong_count, .. }) => {
            panic!("dynamic test root retained {strong_count} references")
        }
        Err(failure) => panic!("dynamic test root close failed: {:?}", failure.failure()),
    }
}

pub(super) fn claim_size(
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

pub(super) fn evaluated_request<'a>(
    pool: &'a Arc<DynamicBackingPool<TestRuntime>>,
    size_bytes: u64,
) -> EvaluatedBackingRequest<'a> {
    evaluated_descriptor_request(pool, 0, size_bytes)
}

pub(super) fn evaluated_descriptor_request<'a>(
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

pub(super) fn reusable_step_memory_plan(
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

pub(super) fn idle_reusable_step_slot_harness_with_pin() -> (
    Harness,
    Arc<ExecutionLane<TestRuntime>>,
    Vec<LogicalBackingSliceAuthority>,
) {
    let (harness, lane, mut pins) = idle_reusable_step_slots_with_pins(1);
    (harness, lane, pins.pop().unwrap())
}

pub(super) fn idle_reusable_step_slots_with_pins(
    count: u64,
) -> (
    Harness,
    Arc<ExecutionLane<TestRuntime>>,
    Vec<Vec<LogicalBackingSliceAuthority>>,
) {
    let capacity = 256 * count;
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Step,
        'a',
        1,
        capacity,
        TestDemand::Tokens,
    );
    let (memory_plan, bucket) = reusable_step_memory_plan(catalog.pool_id.clone());
    let runtime = new_runtime(&catalog, capacity);
    let harness = harness_with_reusable(runtime, catalog, capacity, memory_plan);
    let lane = harness.root.create_execution_lane().unwrap();
    harness
        .root
        .maintenance_controller
        .grow_pool(&harness.pool_ids[0], capacity)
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
    let mut pins = Vec::new();
    let mut leases = Vec::new();
    for _ in 0..count {
        let LaneBackingPrepareDecision::Prepared(prepared) = harness
            .root
            .dynamic_pools
            .prepare_lane_stable_claim(&lane, &requests)
            .unwrap()
        else {
            panic!("resident reusable capacity bucket must prepare")
        };
        let (slices, lease) = prepared.commit().into_parts();
        pins.push(slices);
        leases.push(lease);
    }
    // Make the first slot the oldest idle candidate.
    for lease in leases {
        drop(lease);
    }
    drop(binding);

    let status = harness.root.maintenance_controller.status().unwrap();
    let occupancy = status.pools()[0].live_occupancy();
    assert_eq!(occupancy.lane_stable().total().claim_count(), count);
    assert_eq!(occupancy.lane_stable().total().physical_bytes(), capacity);
    (harness, lane, pins)
}
