use super::*;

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
