use super::*;

fn idle_reusable_step_slot_harness() -> (Harness, Arc<ExecutionLane<TestRuntime>>) {
    let (harness, lane, slices) = idle_reusable_step_slot_harness_with_pin();
    drop(slices);
    (harness, lane)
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
