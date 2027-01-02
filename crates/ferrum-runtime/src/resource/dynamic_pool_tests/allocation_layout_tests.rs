use super::*;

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
