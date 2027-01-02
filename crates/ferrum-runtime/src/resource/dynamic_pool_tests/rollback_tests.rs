use super::*;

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
