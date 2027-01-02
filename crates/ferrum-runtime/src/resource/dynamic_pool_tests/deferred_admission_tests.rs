use super::*;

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
