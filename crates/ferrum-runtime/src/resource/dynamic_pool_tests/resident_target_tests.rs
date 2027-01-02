use super::*;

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
