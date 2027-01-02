use super::*;

#[test]
fn sequence_physical_catalog_shares_without_extent_growth_and_retains_logical_owner() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Sequence,
        'a',
        1,
        256,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 256);
    let harness = harness(runtime, catalog, 256, false);
    harness
        .root
        .maintenance_controller
        .grow_pool(&harness.pool_ids[0], 256)
        .unwrap();
    let sequence = admitted_sequence_with_ceiling(&harness.root, "physical-catalog", 2);
    let initial = sequence.backing_snapshot().unwrap();
    let session = sequence.open_session().unwrap();
    let advanced = match session
        .try_ensure_backing_covers(
            SequenceResourceExtensionRequest::new(work(2), AdmissionPressureAction::WaitForRelease)
                .unwrap(),
        )
        .unwrap()
    {
        SequenceResourceExtensionDecision::Extended(snapshot) => snapshot,
        _ => panic!("logical token progress must publish a new snapshot"),
    };
    assert_ne!(initial.generation(), advanced.generation());
    assert_eq!(initial.committed_tokens().unwrap(), 1);
    assert_eq!(advanced.committed_tokens().unwrap(), 2);
    assert!(std::ptr::eq(
        initial.backing_slices(),
        advanced.backing_slices()
    ));
    let resource = initial.backing_slices()[0].resource_id();
    assert!(initial.segment_group(0, resource).is_ok());
    assert!(advanced.segment_group(0, resource).is_ok());
    assert!(advanced.segment_group(1, resource).is_err());
    let foreign = ResourceId::new("foreign/catalog-resource").unwrap();
    assert!(advanced.segment_group(0, &foreign).is_err());
    session.request_cancel().unwrap();
    session.try_abort().unwrap();
    drop(session);
    drop(sequence);
    drop(advanced);
    assert_eq!(
        harness
            .root
            .dynamic_pools
            .logical_admission
            .snapshot()
            .unwrap()
            .active_sequences(),
        1
    );
    drop(initial);
    let released = harness
        .root
        .dynamic_pools
        .logical_admission
        .snapshot()
        .unwrap();
    assert_eq!(released.active_sequences(), 0);
    assert_eq!(released.active_requests(), 0);
    assert!(released
        .domains()
        .iter()
        .all(|domain| domain.used().get() == 0));
    close_dynamic_test_root(harness.root);
}

#[test]
fn sequence_backing_extension_publishes_atomically_between_frames() {
    let catalog = pool_catalog_with_options(
        paged_profile(),
        AllocationLifetime::Sequence,
        'a',
        1,
        256,
        TestDemand::Tokens,
        "state",
        false,
        StateInitialization::Zero,
    );
    let runtime = new_runtime(&catalog, 256);
    let harness = harness(runtime, catalog, 256, false);
    let lane = harness.root.create_execution_lane().unwrap();
    harness
        .root
        .maintenance_controller
        .grow_pool(&harness.pool_ids[0], 256)
        .unwrap();
    let sequence = admitted_sequence_with_ceiling(&harness.root, "sequence-backing-extension", 2);
    let initial = sequence.backing_snapshot().unwrap();
    let initial_cell = Arc::clone(initial.backing_slices()[0].initialization_cell().unwrap());
    assert!(initial_cell.prepare("wave/initial").unwrap());
    initial_cell.mark_in_flight("wave/initial").unwrap();
    initial_cell.finish("wave/initial", true).unwrap();
    let session = sequence.open_session().unwrap();
    let active_before = TrustedActiveSequenceBinding::from_session(&session).unwrap();
    let batch = ExecutionBatchParticipants::new(vec![Arc::clone(&session)]).unwrap();
    let participant =
        BatchParticipantAuthority::new(sequence.sequence_authority(), sequence.request_authority());

    let first_step = match batch
        .try_begin_step(
            StepResourceAdmissionRequest::new(
                batch.bind_work_shape(vec![token_span(1)]).unwrap(),
                AdmissionFitPolicy::ImmediateOnly,
                AdmissionPressureAction::WaitForRelease,
            )
            .unwrap(),
            &lane,
        )
        .unwrap()
    {
        StepResourceAdmissionDecision::Admitted(step) => step,
        _ => panic!("resident first frame must admit"),
    };
    let first_captured = Arc::clone(
        first_step
            .participant_backing_snapshot(participant)
            .unwrap(),
    );
    match session
        .try_ensure_backing_covers(
            SequenceResourceExtensionRequest::new(work(2), AdmissionPressureAction::WaitForRelease)
                .unwrap(),
        )
        .unwrap()
    {
        SequenceResourceExtensionDecision::RetryRequired(current) => {
            assert!(Arc::ptr_eq(&current, &initial));
        }
        _ => panic!("an active frame must defer sequence backing publication"),
    }
    first_step.try_retire_normal().unwrap();

    let extended = match session
        .try_ensure_backing_covers(
            SequenceResourceExtensionRequest::new(work(2), AdmissionPressureAction::WaitForRelease)
                .unwrap(),
        )
        .unwrap()
    {
        SequenceResourceExtensionDecision::Extended(snapshot) => snapshot,
        _ => panic!("resident paged capacity must extend after frame retirement"),
    };
    assert_eq!(initial.generation().get(), 1);
    assert_eq!(first_captured.generation().get(), 1);
    assert_eq!(extended.generation().get(), 2);
    assert_eq!(extended.committed_tokens().unwrap(), 2);
    assert_eq!(extended.backing_slices().len(), 2);
    assert_ne!(
        initial.backing_slices().as_ptr(),
        extended.backing_slices().as_ptr()
    );
    assert!(Arc::ptr_eq(
        extended.backing_slices()[0].initialization_cell().unwrap(),
        &initial_cell
    ));
    assert_eq!(
        extended.backing_slices()[0]
            .initialization_status()
            .unwrap(),
        Some(BackingInitializationStatus::Initialized)
    );
    assert!(!Arc::ptr_eq(
        extended.backing_slices()[1].initialization_cell().unwrap(),
        &initial_cell
    ));
    assert_eq!(
        extended.backing_slices()[1]
            .initialization_status()
            .unwrap(),
        Some(BackingInitializationStatus::Pending)
    );
    assert_eq!(
        extended
            .backing_slices()
            .iter()
            .map(LogicalBackingSliceAuthority::size_bytes)
            .sum::<u64>(),
        128
    );
    let active_after = TrustedActiveSequenceBinding::from_session(&session).unwrap();
    assert_eq!(active_before.fingerprint(), active_after.fingerprint());

    let second_step = match batch
        .try_begin_step(
            StepResourceAdmissionRequest::new(
                batch.bind_work_shape(vec![token_span(1)]).unwrap(),
                AdmissionFitPolicy::ImmediateOnly,
                AdmissionPressureAction::WaitForRelease,
            )
            .unwrap(),
            &lane,
        )
        .unwrap()
    {
        StepResourceAdmissionDecision::Admitted(step) => step,
        _ => panic!("resident second frame must admit"),
    };
    assert!(Arc::ptr_eq(
        second_step
            .participant_backing_snapshot(participant)
            .unwrap(),
        &extended
    ));
    let resource_id = extended.backing_slices()[0].resource_id().clone();
    let view = second_step
        .participant_backing_view(participant, &resource_id)
        .unwrap();
    assert_eq!(view.size_bytes(), 128);
    assert_eq!(view.segment_bindings().len(), 2);

    second_step.try_retire_normal().unwrap();
    let covered_prefix = match session
        .try_ensure_backing_covers(
            SequenceResourceExtensionRequest::new(work(1), AdmissionPressureAction::WaitForRelease)
                .unwrap(),
        )
        .unwrap()
    {
        SequenceResourceExtensionDecision::Current(snapshot) => snapshot,
        _ => panic!("a committed backing frontier must cover a narrower execution prefix"),
    };
    assert!(Arc::ptr_eq(&covered_prefix, &extended));

    let over_ceiling = match session.try_ensure_backing_covers(
        SequenceResourceExtensionRequest::new(work(3), AdmissionPressureAction::WaitForRelease)
            .unwrap(),
    ) {
        Err(error) => error,
        Ok(_) => panic!("sequence extension above the request ceiling must fail"),
    };
    assert!(over_ceiling
        .to_string()
        .contains("parent request token ceiling"));
    session.try_complete().unwrap();
    drop(active_after);
    drop(active_before);
    drop(batch);
    drop(session);
    drop(sequence);
    drop(first_captured);
    drop(initial);
    drop(covered_prefix);
    drop(extended);
    let released = harness
        .root
        .dynamic_pools
        .logical_admission
        .snapshot()
        .unwrap();
    assert!(!released.poisoned());
    assert_eq!(released.active_child_claims(), 0);
    assert_eq!(released.active_sequences(), 0);
    assert_eq!(released.active_requests(), 0);
    assert!(released
        .domains()
        .iter()
        .all(|domain| domain.used().get() == 0));
    close_dynamic_test_root(harness.root);
}

#[test]
fn sequence_backing_extension_waits_for_released_capacity_then_retries() {
    let catalog = pool_catalog(
        paged_profile(),
        AllocationLifetime::Sequence,
        'a',
        1,
        128,
        TestDemand::Tokens,
    );
    let runtime = new_runtime(&catalog, 128);
    let harness = harness(runtime, catalog, 128, false);
    harness
        .root
        .maintenance_controller
        .grow_pool(&harness.pool_ids[0], 128)
        .unwrap();
    let first = admitted_sequence_with_ceiling(&harness.root, "extension-wait-first", 2);
    let second = admitted_sequence_with_ceiling(&harness.root, "extension-wait-second", 2);
    let session = first.open_session().unwrap();

    let deferred = match session
        .try_ensure_backing_covers(
            SequenceResourceExtensionRequest::new(work(2), AdmissionPressureAction::WaitForRelease)
                .unwrap(),
        )
        .unwrap()
    {
        SequenceResourceExtensionDecision::BackingDeferred(deferred) => deferred,
        _ => panic!("resident sequence backing pressure must wait for release"),
    };
    let waiter = deferred.register_waiter().unwrap();
    assert!(!waiter.recheck().unwrap().should_retry());

    drop(second);
    assert!(waiter.recheck().unwrap().should_retry());
    drop(waiter);
    drop(deferred);

    let extended = match session
        .try_ensure_backing_covers(
            SequenceResourceExtensionRequest::new(work(2), AdmissionPressureAction::WaitForRelease)
                .unwrap(),
        )
        .unwrap()
    {
        SequenceResourceExtensionDecision::Extended(snapshot) => snapshot,
        _ => panic!("released backing capacity must admit the pending extension"),
    };
    assert_eq!(extended.generation().get(), 2);
    assert_eq!(extended.committed_tokens().unwrap(), 2);
    assert_eq!(extended.backing_slices().len(), 2);

    session.request_cancel().unwrap();
    session.try_abort().unwrap();
    drop(session);
    drop(first);
    drop(extended);
    let released = harness
        .root
        .dynamic_pools
        .logical_admission
        .snapshot()
        .unwrap();
    assert!(!released.poisoned());
    assert_eq!(released.active_child_claims(), 0);
    assert_eq!(released.active_sequences(), 0);
    assert_eq!(released.active_requests(), 0);
    assert!(released
        .domains()
        .iter()
        .all(|domain| domain.used().get() == 0));
    close_dynamic_test_root(harness.root);
}

#[test]
fn three_initial_sequence_bundles_precede_typed_token_extension_deferral() {
    let fixed = pool_catalog(
        linear_profile(),
        AllocationLifetime::Sequence,
        'd',
        1,
        192,
        TestDemand::Fixed,
    );
    let token_scaled = pool_catalog(
        paged_profile(),
        AllocationLifetime::Sequence,
        'e',
        1,
        192,
        TestDemand::Tokens,
    );
    let token_pool_id = token_scaled.pool_id.clone();
    let catalog = combine_catalogs(&[fixed, token_scaled]);
    let runtime = new_runtime(&catalog, 384);
    let harness = harness(runtime, catalog, 384, false);
    for pool_id in &harness.pool_ids {
        harness
            .root
            .maintenance_controller
            .grow_pool(pool_id, 192)
            .unwrap();
    }

    let first = admitted_sequence_with_ceiling(&harness.root, "typed-pressure-first", 2);
    let second = admitted_sequence_with_ceiling(&harness.root, "typed-pressure-second", 2);
    let third = admitted_sequence_with_ceiling(&harness.root, "typed-pressure-third", 2);
    let session = first.open_session().unwrap();
    let deferred = match session
        .try_ensure_backing_covers(
            SequenceResourceExtensionRequest::new(work(2), AdmissionPressureAction::WaitForRelease)
                .unwrap(),
        )
        .unwrap()
    {
        SequenceResourceExtensionDecision::BackingDeferred(deferred) => deferred,
        _ => panic!("token-scaled extension must defer after three initial bundles"),
    };
    assert_eq!(
        deferred.evidence().scope(),
        DynamicBackingClaimScope::Sequence
    );
    assert_eq!(deferred.evidence().blockers().len(), 1);
    assert_eq!(deferred.evidence().blockers()[0].pool_id(), &token_pool_id);

    drop(third);
    let extended = match session
        .try_ensure_backing_covers(
            SequenceResourceExtensionRequest::new(work(2), AdmissionPressureAction::WaitForRelease)
                .unwrap(),
        )
        .unwrap()
    {
        SequenceResourceExtensionDecision::Extended(snapshot) => snapshot,
        _ => panic!("released token-scaled backing must resume the deferred extension"),
    };
    assert_eq!(extended.committed_tokens().unwrap(), 2);

    session.request_cancel().unwrap();
    session.try_abort().unwrap();
    drop(deferred);
    drop(extended);
    drop(session);
    drop(second);
    drop(first);
    close_dynamic_test_root(harness.root);
}

#[test]
fn sequence_extension_deferral_retains_exact_session_and_rejects_stale_generation() {
    let catalog = pool_catalog(
        paged_profile(),
        AllocationLifetime::Sequence,
        'b',
        1,
        128,
        TestDemand::Tokens,
    );
    let runtime = new_runtime(&catalog, 128);
    let harness = harness(runtime, catalog, 128, false);
    harness
        .root
        .maintenance_controller
        .grow_pool(&harness.pool_ids[0], 128)
        .unwrap();
    let first = admitted_sequence_with_ceiling(&harness.root, "extension-owner-first", 2);
    let second = admitted_sequence_with_ceiling(&harness.root, "extension-owner-second", 2);
    let session = first.open_session().unwrap();
    let target = work(2);

    let deferred = match session
        .try_ensure_backing_covers(
            SequenceResourceExtensionRequest::new(
                target.clone(),
                AdmissionPressureAction::WaitForRelease,
            )
            .unwrap(),
        )
        .unwrap()
    {
        SequenceResourceExtensionDecision::BackingDeferred(deferred) => deferred,
        _ => panic!("occupied backing must defer the exact sequence extension"),
    };
    assert_eq!(deferred.expected_generation().get(), 1);
    assert_eq!(deferred.target_fingerprint(), target.fingerprint());

    let session_weak = Arc::downgrade(&session);
    drop(session);
    assert!(session_weak.upgrade().is_some());
    drop(second);

    let retained_session = session_weak
        .upgrade()
        .expect("the deferred authority retains its exact session");
    let extended = match retained_session
        .try_ensure_backing_covers(
            SequenceResourceExtensionRequest::new(target, AdmissionPressureAction::WaitForRelease)
                .unwrap(),
        )
        .unwrap()
    {
        SequenceResourceExtensionDecision::Extended(snapshot) => snapshot,
        _ => panic!("released backing must extend through the retained session"),
    };
    assert_eq!(extended.generation().get(), 2);
    assert!(matches!(
        deferred.maintain().unwrap(),
        DynamicDeferredMaintenanceOutcome::RetryAdmission { .. }
    ));

    retained_session.request_cancel().unwrap();
    let terminal = retained_session.try_abort().unwrap();
    assert!(deferred.maintain().is_err());
    drop(terminal);
    drop(deferred);
    drop(retained_session);
    assert!(session_weak.upgrade().is_none());
    drop(first);
    drop(extended);
    close_dynamic_test_root(harness.root);
}
