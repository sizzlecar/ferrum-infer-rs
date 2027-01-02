use super::*;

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
