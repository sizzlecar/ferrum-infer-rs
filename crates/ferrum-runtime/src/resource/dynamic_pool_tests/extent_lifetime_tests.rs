use super::*;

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
