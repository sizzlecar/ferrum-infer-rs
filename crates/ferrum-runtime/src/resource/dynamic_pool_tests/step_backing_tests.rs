use super::*;

#[test]
fn eager_step_backing_releases_when_the_step_retires_while_lane_remains_live() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Step,
        '9',
        1,
        128,
        TestDemand::Tokens,
    );
    let runtime = new_runtime(&catalog, 256);
    let harness = harness(Arc::clone(&runtime), catalog, 256, false);
    let lane = harness.root.create_execution_lane().unwrap();
    harness
        .root
        .maintenance_controller
        .grow_pool(&harness.pool_ids[0], 128)
        .unwrap();

    let sequence = admitted_sequence(&harness.root, "eager-step-release");
    let session = sequence.open_session().unwrap();
    let batch = ExecutionBatchParticipants::new(vec![Arc::clone(&session)]).unwrap();
    let request = StepResourceAdmissionRequest::new(
        batch.bind_work_shape(vec![token_span(1)]).unwrap(),
        AdmissionFitPolicy::ImmediateOnly,
        AdmissionPressureAction::WaitForRelease,
    )
    .unwrap();
    let step = match batch.try_begin_step(request, &lane).unwrap() {
        StepResourceAdmissionDecision::Admitted(step) => step,
        _ => panic!("resident eager step backing must admit"),
    };
    assert_eq!(
        harness
            .root
            .maintenance_controller
            .status()
            .unwrap()
            .pools()[0]
            .live_segments(),
        1
    );

    step.try_retire_normal().unwrap();
    assert_eq!(
        harness
            .root
            .maintenance_controller
            .status()
            .unwrap()
            .pools()[0]
            .live_segments(),
        0,
        "ordinary eager backing must not become a lane-lifetime cache"
    );

    session.try_complete().unwrap();
    drop(batch);
    drop(session);
    drop(sequence);
    drop(lane);
    close_dynamic_test_root(harness.root);
}

#[test]
fn eager_alternate_layout_reuses_released_pool_without_maintenance() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Step,
        'c',
        1,
        128,
        TestDemand::Tokens,
    );
    let runtime = new_runtime(&catalog, 256);
    let harness = harness(Arc::clone(&runtime), catalog, 256, false);
    let lane = harness.root.create_execution_lane().unwrap();
    harness
        .root
        .maintenance_controller
        .grow_pool(&harness.pool_ids[0], 128)
        .unwrap();
    let allocations_before = runtime.allocate_calls();

    let first_sequence = admitted_sequence_with_ceiling(&harness.root, "idle-cache-first", 2);
    let first_session = first_sequence.open_session().unwrap();
    let first_batch = ExecutionBatchParticipants::new(vec![Arc::clone(&first_session)]).unwrap();
    let first_request = StepResourceAdmissionRequest::new(
        first_batch.bind_work_shape(vec![token_span(2)]).unwrap(),
        AdmissionFitPolicy::ImmediateOnly,
        AdmissionPressureAction::WaitForRelease,
    )
    .unwrap();
    let first_step = match first_batch.try_begin_step(first_request, &lane).unwrap() {
        StepResourceAdmissionDecision::Admitted(step) => step,
        _ => panic!("resident two-token eager layout must admit"),
    };
    first_step.try_retire_normal().unwrap();
    first_session.try_complete().unwrap();
    drop(first_batch);
    drop(first_session);
    drop(first_sequence);

    let second_sequence = admitted_sequence(&harness.root, "idle-cache-second");
    let second_session = second_sequence.open_session().unwrap();
    let second_batch = ExecutionBatchParticipants::new(vec![Arc::clone(&second_session)]).unwrap();
    let second_request = StepResourceAdmissionRequest::new(
        second_batch.bind_work_shape(vec![token_span(1)]).unwrap(),
        AdmissionFitPolicy::ImmediateOnly,
        AdmissionPressureAction::WaitForRelease,
    )
    .unwrap();
    let second_step = match second_batch.try_begin_step(second_request, &lane).unwrap() {
        StepResourceAdmissionDecision::Admitted(step) => step,
        _ => panic!("alternate eager layout must reuse backing immediately after release"),
    };
    assert_eq!(second_step.backing_slices()[0].size_bytes(), 64);
    assert_eq!(runtime.allocate_calls(), allocations_before);
    second_step.try_retire_normal().unwrap();
    second_session.try_complete().unwrap();
    drop(second_batch);
    drop(second_session);
    drop(second_sequence);
    drop(lane);
    close_dynamic_test_root(harness.root);
}

#[test]
fn busy_eager_backing_returns_pool_wait_then_retries_after_release() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Step,
        'd',
        1,
        128,
        TestDemand::Tokens,
    );
    let runtime = new_runtime(&catalog, 256);
    let harness = harness(Arc::clone(&runtime), catalog, 256, false);
    let lane = harness.root.create_execution_lane().unwrap();
    harness
        .root
        .maintenance_controller
        .grow_pool(&harness.pool_ids[0], 128)
        .unwrap();
    let allocations_before = runtime.allocate_calls();

    let first_sequence = admitted_sequence_with_ceiling(&harness.root, "busy-cache-first", 2);
    let first_session = first_sequence.open_session().unwrap();
    let first_batch = ExecutionBatchParticipants::new(vec![Arc::clone(&first_session)]).unwrap();
    let first_step = match first_batch
        .try_begin_step(
            StepResourceAdmissionRequest::new(
                first_batch.bind_work_shape(vec![token_span(2)]).unwrap(),
                AdmissionFitPolicy::ImmediateOnly,
                AdmissionPressureAction::WaitForRelease,
            )
            .unwrap(),
            &lane,
        )
        .unwrap()
    {
        StepResourceAdmissionDecision::Admitted(step) => step,
        _ => panic!("resident busy eager layout must admit"),
    };

    let second_sequence = admitted_sequence(&harness.root, "busy-cache-second");
    let second_session = second_sequence.open_session().unwrap();
    let second_batch = ExecutionBatchParticipants::new(vec![Arc::clone(&second_session)]).unwrap();
    let second_request = StepResourceAdmissionRequest::new(
        second_batch.bind_work_shape(vec![token_span(1)]).unwrap(),
        AdmissionFitPolicy::ImmediateOnly,
        AdmissionPressureAction::WaitForRelease,
    )
    .unwrap();
    let deferred = match second_batch
        .try_begin_step(second_request.clone(), &lane)
        .unwrap()
    {
        StepResourceAdmissionDecision::BackingDeferred(deferred) => deferred,
        _ => panic!("busy alternate eager layout must defer physical backing"),
    };
    let DynamicDeferredMaintenanceOutcome::WaitForRelease {
        current_epochs: _,
        wait_condition,
        pressure,
        maintenance_boundary: _,
    } = deferred.maintain().unwrap()
    else {
        panic!("busy eager backing must become typed pool pressure")
    };
    let pool_pressure = pressure
        .pool_resident()
        .expect("busy cache pressure must identify its resident pool");
    assert_eq!(pool_pressure.pool_id(), &harness.pool_ids[0]);
    assert_eq!(pool_pressure.requested_bytes(), 64);
    assert_eq!(pool_pressure.resident_bytes(), 128);
    assert_eq!(pool_pressure.maximum_resident_bytes(), 128);
    let waiter = harness
        .root
        .register_capacity_waiter(&wait_condition)
        .unwrap();
    assert!(!waiter.recheck().unwrap().should_retry());
    assert_eq!(runtime.allocate_calls(), allocations_before);

    first_step.try_retire_normal().unwrap();
    assert!(waiter.recheck().unwrap().should_retry());
    assert!(matches!(
        deferred.maintain().unwrap(),
        DynamicDeferredMaintenanceOutcome::RetryAdmission { .. }
    ));
    drop(deferred);
    let second_step = match second_batch.try_begin_step(second_request, &lane).unwrap() {
        StepResourceAdmissionDecision::Admitted(step) => step,
        _ => panic!("released eager backing must admit the waiting alternate layout"),
    };
    assert_eq!(runtime.allocate_calls(), allocations_before);

    second_step.try_retire_normal().unwrap();
    first_session.try_complete().unwrap();
    second_session.try_complete().unwrap();
    drop(waiter);
    drop(first_batch);
    drop(second_batch);
    drop(first_session);
    drop(second_session);
    drop(first_sequence);
    drop(second_sequence);
    drop(lane);
    close_dynamic_test_root(harness.root);
}

#[test]
fn request_token_backing_covers_nonzero_chunk_source_range() {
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
    harness
        .root
        .maintenance_controller
        .grow_pool(&harness.pool_ids[0], 256)
        .unwrap();
    let binding = harness.root.trusted_runtime_binding().unwrap();
    let request = RequestResourceAdmissionRequest::new(
        chunked_work(4, 2..3),
        AdmissionFitPolicy::FullInputMustFit,
        AdmissionPressureAction::WaitForRelease,
    )
    .unwrap();
    let admitted = match binding
        .try_admit_request(
            request,
            RunId::new("run/chunked-request-backing").unwrap(),
            RequestIdentity::new("request/chunked-request-backing").unwrap(),
        )
        .unwrap()
    {
        RequestResourceAdmissionDecision::Admitted(admitted) => admitted,
        _ => panic!("resident full-input request backing must admit"),
    };

    assert_eq!(admitted.work_shape().immediate_tokens().unwrap(), 1);
    assert_eq!(admitted.work_shape().fit_tokens().unwrap(), 4);
    assert_eq!(admitted.backing_slices().len(), 1);
    assert_eq!(admitted.backing_slices()[0].size_bytes(), 256);
    let snapshot = harness
        .root
        .dynamic_pools
        .logical_admission
        .snapshot()
        .unwrap();
    assert_eq!(snapshot.domains()[0].used().get(), 256);

    drop(admitted);
    drop(binding);
    close_dynamic_test_root(harness.root);
}

#[test]
fn step_captures_the_exact_sequence_backing_snapshot() {
    let catalog = pool_catalog(
        paged_profile(),
        AllocationLifetime::Sequence,
        'a',
        1,
        256,
        TestDemand::Tokens,
    );
    let runtime = new_runtime(&catalog, 256);
    let harness = harness(runtime, catalog, 256, false);
    let lane = harness.root.create_execution_lane().unwrap();
    harness
        .root
        .maintenance_controller
        .grow_pool(&harness.pool_ids[0], 256)
        .unwrap();
    let sequence = admitted_sequence(&harness.root, "sequence-backing-snapshot");
    let admitted_snapshot = sequence.backing_snapshot().unwrap();
    assert_eq!(admitted_snapshot.generation().get(), 1);
    assert_eq!(admitted_snapshot.backing_slices().len(), 1);
    assert_eq!(admitted_snapshot.backing_slices()[0].size_bytes(), 64);

    let session = sequence.open_session().unwrap();
    let batch = ExecutionBatchParticipants::new(vec![Arc::clone(&session)]).unwrap();
    let request = StepResourceAdmissionRequest::new(
        batch.bind_work_shape(vec![token_span(1)]).unwrap(),
        AdmissionFitPolicy::ImmediateOnly,
        AdmissionPressureAction::WaitForRelease,
    )
    .unwrap();
    let step = match batch.try_begin_step(request, &lane).unwrap() {
        StepResourceAdmissionDecision::Admitted(step) => step,
        _ => panic!("resident sequence snapshot step must admit"),
    };
    assert!(Arc::ptr_eq(
        step.participant_backing_snapshot(BatchParticipantAuthority::new(
            sequence.sequence_authority(),
            sequence.request_authority(),
        ))
        .unwrap(),
        &admitted_snapshot
    ));

    step.try_retire_normal().unwrap();
    session.try_complete().unwrap();
    drop(batch);
    drop(session);
    drop(sequence);
    drop(admitted_snapshot);
    close_dynamic_test_root(harness.root);
}

#[test]
fn step_backing_deferral_retains_exact_participant_session_until_retry() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Step,
        'b',
        1,
        128,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 128);
    let harness = harness(runtime, catalog, 128, false);
    let lane = harness.root.create_execution_lane().unwrap();
    let sequence = admitted_sequence(&harness.root, "step-deferral-parent");
    let session = sequence.open_session().unwrap();
    let session_weak = Arc::downgrade(&session);
    let batch = ExecutionBatchParticipants::new(vec![Arc::clone(&session)]).unwrap();
    let request = StepResourceAdmissionRequest::new(
        batch.bind_work_shape(vec![token_span(1)]).unwrap(),
        AdmissionFitPolicy::ImmediateOnly,
        AdmissionPressureAction::WaitForRelease,
    )
    .unwrap();

    let deferred = match batch.try_begin_step(request.clone(), &lane).unwrap() {
        StepResourceAdmissionDecision::BackingDeferred(deferred) => deferred,
        _ => panic!("zero-resident step backing must defer"),
    };
    let active = TrustedActiveSequenceBinding::from_session(&session).unwrap();
    assert_eq!(deferred.participant_count(), 1);
    assert_eq!(
        deferred.work_fingerprint(),
        request.work_shape().fingerprint()
    );
    drop(batch);
    drop(session);
    assert!(session_weak.upgrade().is_some());

    let maintenance_receipt = match deferred.maintain().unwrap() {
        DynamicDeferredMaintenanceOutcome::Maintained(receipt) => receipt,
        other => panic!("step backing maintenance must install its deferred growth: {other:?}"),
    };
    let duplicate_error = BoundExecutionResourceMaintenance::bind(
        ExecutionResourceMaintenanceStage::StepAdmission,
        [&active, &active],
        maintenance_receipt.clone(),
    )
    .unwrap_err();
    assert!(duplicate_error
        .to_string()
        .contains("duplicate participants"));
    let maintenance = BoundExecutionResourceMaintenance::bind(
        ExecutionResourceMaintenanceStage::StepAdmission,
        std::iter::once(&active),
        maintenance_receipt,
    )
    .unwrap();
    assert_eq!(
        maintenance.schema_version(),
        EXECUTION_RESOURCE_MAINTENANCE_EVENT_SCHEMA_VERSION
    );
    assert_eq!(
        maintenance.stage(),
        ExecutionResourceMaintenanceStage::StepAdmission
    );
    assert_eq!(maintenance.plan(), active.plan());
    assert_eq!(
        maintenance.receipt().coordinator_id(),
        active.coordinator_id()
    );
    assert!(!maintenance.receipt().growths().is_empty());
    assert_eq!(maintenance.participants().len(), 1);
    let participant = &maintenance.participants()[0];
    assert_eq!(participant.run_id(), active.run_id());
    assert_eq!(participant.request_id(), active.request_id());
    assert_eq!(
        participant.sequence_authority(),
        active.sequence_authority()
    );
    assert_eq!(
        participant.active_sequence_fingerprint(),
        active.fingerprint()
    );
    assert_eq!(maintenance.fingerprint().len(), 64);
    let serialized = serde_json::to_value(&maintenance).unwrap();
    assert_eq!(
        serialized["schema_version"],
        EXECUTION_RESOURCE_MAINTENANCE_EVENT_SCHEMA_VERSION
    );
    assert_eq!(serialized["stage"], "step_admission");
    assert_eq!(serialized["participants"].as_array().unwrap().len(), 1);
    assert_eq!(
        serialized["receipt"]["coordinator_id"],
        active.coordinator_id().get()
    );
    let retained_session = session_weak
        .upgrade()
        .expect("step backing authority retains its exact participant session");
    drop(deferred);
    let retry_batch = ExecutionBatchParticipants::new(vec![Arc::clone(&retained_session)]).unwrap();
    let step = match retry_batch.try_begin_step(request, &lane).unwrap() {
        StepResourceAdmissionDecision::Admitted(step) => step,
        _ => panic!("maintained step backing must admit for the retained participant"),
    };
    step.try_retire_normal().unwrap();
    retained_session.try_complete().unwrap();
    drop(retry_batch);
    drop(retained_session);
    assert!(session_weak.upgrade().is_none());
    drop(sequence);
    close_dynamic_test_root(harness.root);
}

#[test]
fn invocation_subset_maps_its_local_participant_to_the_step_snapshot() {
    let catalog = pool_catalog(
        paged_profile(),
        AllocationLifetime::Sequence,
        'a',
        1,
        256,
        TestDemand::Tokens,
    );
    let runtime = new_runtime(&catalog, 256);
    let harness = harness_with_nodes(
        runtime,
        catalog,
        256,
        false,
        Arc::from(vec![PlanNode::resource_test_node(
            NodeId::new("node/dynamic-pool-test").unwrap(),
        )]),
    );
    let lane = harness.root.create_execution_lane().unwrap();
    harness
        .root
        .maintenance_controller
        .grow_pool(&harness.pool_ids[0], 256)
        .unwrap();
    let first = admitted_sequence(&harness.root, "snapshot-subset-first");
    let second = admitted_sequence(&harness.root, "snapshot-subset-second");
    let first_session = first.open_session().unwrap();
    let second_session = second.open_session().unwrap();
    let batch = ExecutionBatchParticipants::new(vec![
        Arc::clone(&second_session),
        Arc::clone(&first_session),
    ])
    .unwrap();
    let step_request = StepResourceAdmissionRequest::new(
        batch
            .bind_work_shape(vec![token_span(1), token_span(1)])
            .unwrap(),
        AdmissionFitPolicy::ImmediateOnly,
        AdmissionPressureAction::WaitForRelease,
    )
    .unwrap();
    let step = match batch.try_begin_step(step_request, &lane).unwrap() {
        StepResourceAdmissionDecision::Admitted(step) => step,
        _ => panic!("resident two-participant step must admit"),
    };

    let selected = batch.sessions()[1].resources();
    let selected_snapshot = selected.backing_snapshot().unwrap();
    let unselected_snapshot = batch.sessions()[0].resources().backing_snapshot().unwrap();
    let selected_authority =
        BatchParticipantAuthority::new(selected.sequence_authority(), selected.request_authority());
    let invocation_request = InvocationResourceAdmissionRequest::new(
        NodeId::new("node/dynamic-pool-test").unwrap(),
        step.bind_invocation_work_shape(vec![(selected_authority, token_span(1))])
            .unwrap(),
        AdmissionFitPolicy::ImmediateOnly,
        AdmissionPressureAction::WaitForRelease,
    )
    .unwrap();
    let invocation = match step.try_admit_invocation(invocation_request).unwrap() {
        InvocationResourceAdmissionDecision::Admitted(invocation) => invocation,
        _ => panic!("resident invocation subset must admit"),
    };
    let captured = invocation.participant_backing_snapshot(0).unwrap();
    assert!(Arc::ptr_eq(captured, &selected_snapshot));
    assert!(!Arc::ptr_eq(captured, &unselected_snapshot));

    drop(invocation);
    step.try_retire_normal().unwrap();
    first_session.try_complete().unwrap();
    second_session.try_complete().unwrap();
    drop(batch);
    drop(first_session);
    drop(second_session);
    drop(first);
    drop(second);
    drop(selected_snapshot);
    drop(unselected_snapshot);
    close_dynamic_test_root(harness.root);
}

#[test]
fn step_slot_projects_two_logical_activations_from_one_physical_extent() {
    let catalog = shared_step_activation_catalog(linear_profile());
    let runtime = new_runtime(&catalog, 256);
    let harness = harness(runtime, catalog, 256, false);
    let lane = harness.root.create_execution_lane().unwrap();
    harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();
    let sequence = admitted_sequence(&harness.root, "shared-step-slot");
    let session = sequence.open_session().unwrap();
    let batch = ExecutionBatchParticipants::new(vec![Arc::clone(&session)]).unwrap();
    let request = StepResourceAdmissionRequest::new(
        batch.bind_work_shape(vec![token_span(1)]).unwrap(),
        AdmissionFitPolicy::ImmediateOnly,
        AdmissionPressureAction::WaitForRelease,
    )
    .unwrap();
    let step = match batch.try_begin_step(request, &lane).unwrap() {
        StepResourceAdmissionDecision::Admitted(step) => step,
        _ => panic!("resident shared Step slot must admit"),
    };

    assert_eq!(
        step.claimed_backing().demand().immediate_claim().entries()[0]
            .units()
            .get(),
        64
    );
    assert_eq!(step.backing_slices().len(), 2);
    assert_eq!(step.claimed_backing().physical_claim_count(), 1);
    assert!(step.claimed_backing().has_shared_physical_claims());
    let first = step.backing_slices()[0].evidence();
    let second = step.backing_slices()[1].evidence();
    assert_eq!(
        first.physical_claim_identity(),
        second.physical_claim_identity()
    );
    assert_eq!(first.physical_size_bytes(), 64);
    assert_eq!(second.physical_size_bytes(), 64);
    assert_eq!(first.segments(), second.segments());
    assert_eq!(
        harness
            .root
            .maintenance_controller
            .status()
            .unwrap()
            .pools()[0]
            .live_segments(),
        1
    );
    let invocation = InvocationResourceAdmissionRequest::for_all_step_participants(
        NodeId::new("node/shared-step-slot").unwrap(),
        step.bind_all_invocation_work_shape(vec![token_span(1)])
            .unwrap(),
        AdmissionFitPolicy::ImmediateOnly,
        AdmissionPressureAction::WaitForRelease,
    )
    .unwrap();
    let error = match step.try_admit_invocation(invocation) {
        Err(error) => error,
        Ok(_) => panic!("single-node dispatch consumed a wave-only Step slot"),
    };
    assert!(error.to_string().contains("single-fence submission wave"));

    step.try_retire_normal().unwrap();
    let status = harness.root.maintenance_controller.status().unwrap();
    assert_eq!(status.pools()[0].live_segments(), 0);
    assert_eq!(status.pools()[0].free_bytes(), 64);
}
