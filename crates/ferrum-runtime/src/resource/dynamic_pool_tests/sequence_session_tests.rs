use super::*;

fn expect_authority_source_rejection<T>(result: Result<T, VNextError>, selected: &str) {
    match result {
        Err(error) => assert!(
            error
                .to_string()
                .contains(&format!("permanently selected for {selected}")),
            "unexpected authority-source error: {error}"
        ),
        Ok(_) => panic!("cross-source sequence authority was unexpectedly admitted"),
    }
}

#[test]
fn quiescent_sequence_abort_is_one_terminal_transition() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Sequence,
        'f',
        1,
        64,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 128);
    let harness = harness(runtime, catalog, 128, false);
    let _initialization = harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();
    let sequence = admitted_sequence(&harness.root, "quiescent-atomic-abort");
    let session = sequence.open_session().unwrap();

    let terminal = session.try_abort_if_quiescent().unwrap();

    assert_eq!(
        terminal.disposition(),
        SequenceSessionTerminalDisposition::Aborted
    );
    assert!(session.request_cancel().is_err());
    drop(terminal);
    drop(session);
    drop(sequence);
    close_dynamic_test_root(harness.root);
}

#[test]
fn sequence_session_source_permanently_rejects_legacy_activation() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Sequence,
        'd',
        1,
        64,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 128);
    let harness = harness(runtime, catalog, 128, false);
    let _initialization = harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();
    let sequence = admitted_sequence(&harness.root, "session-source-seal");
    let mut stream = sequence.create_execution_stream().unwrap();
    let session = sequence.open_session().unwrap();

    expect_authority_source_rejection(sequence.activate(&mut stream), "sequence sessions");
    session.request_cancel().unwrap();
    let terminal = session.try_abort().unwrap();
    assert_eq!(
        terminal.disposition(),
        SequenceSessionTerminalDisposition::Aborted
    );
    expect_authority_source_rejection(sequence.activate(&mut stream), "sequence sessions");

    drop(terminal);
    drop(session);
    drop(stream);
    drop(sequence);
    close_dynamic_test_root(harness.root);
}

#[test]
fn legacy_source_permanently_rejects_sessions_after_every_terminal_path() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Sequence,
        'e',
        1,
        64,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 128);
    let harness = harness(runtime, catalog, 128, false);
    let _initialization = harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();

    let completed_sequence = admitted_sequence(&harness.root, "legacy-completed-source-seal");
    let mut completed_stream = completed_sequence.create_execution_stream().unwrap();
    let permit = completed_sequence.activate(&mut completed_stream).unwrap();
    expect_authority_source_rejection(completed_sequence.open_session(), "legacy streams");
    let completion = permit.synchronize().unwrap().complete().unwrap();
    expect_authority_source_rejection(completed_sequence.open_session(), "legacy streams");
    drop(completion);
    drop(completed_stream);
    drop(completed_sequence);

    let abandoned_sequence = admitted_sequence(&harness.root, "legacy-abandoned-source-seal");
    let mut abandoned_stream = abandoned_sequence.create_execution_stream().unwrap();
    let permit = abandoned_sequence.activate(&mut abandoned_stream).unwrap();
    drop(permit);
    expect_authority_source_rejection(abandoned_sequence.open_session(), "legacy streams");
    drop(abandoned_stream);
    let recovery = abandoned_sequence.recover_abandoned_sequence().unwrap();
    assert_eq!(
        recovery.disposition(),
        ActiveSequenceAbortDisposition::SynchronizedAndPoisoned
    );
    drop(recovery);
    drop(abandoned_sequence);
    close_dynamic_test_root(harness.root);
}

#[test]
fn sequence_authority_source_race_admits_exactly_one_source() {
    assert_eq!(DYNAMIC_POOL_CONCURRENT_WORKERS, 1);
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Sequence,
        'f',
        1,
        64,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 128);
    let harness = harness(runtime, catalog, 128, false);
    let _initialization = harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();
    let sequence = admitted_sequence(&harness.root, "authority-source-race");
    let mut stream = sequence.create_execution_stream().unwrap();
    let start = Arc::new((Mutex::new(false), std::sync::Condvar::new()));

    std::thread::scope(|scope| {
        let worker_sequence = Arc::clone(&sequence);
        let worker_start = Arc::clone(&start);
        let worker = std::thread::Builder::new()
            .name("vnext-sequence-authority-source-racer".to_owned())
            .spawn_scoped(scope, move || {
                let (lock, wake) = &*worker_start;
                let mut started = lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                while !*started {
                    started = wake
                        .wait(started)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                drop(started);
                worker_sequence.open_session()
            })
            .expect("the single bounded authority-source worker starts");
        let (lock, wake) = &*start;
        let mut started = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *started = true;
        wake.notify_one();
        drop(started);

        let activation = sequence.activate(&mut stream);
        let session = worker
            .join()
            .expect("the bounded authority-source worker does not panic");
        match (activation, session) {
            (Ok(permit), Err(error)) => {
                assert!(error.to_string().contains("legacy streams"));
                let completion = permit.synchronize().unwrap().complete().unwrap();
                drop(completion);
            }
            (Err(error), Ok(session)) => {
                assert!(error.to_string().contains("sequence sessions"));
                session.request_cancel().unwrap();
                let terminal = session.try_abort().unwrap();
                drop(terminal);
                drop(session);
            }
            (Ok(_), Ok(_)) => panic!("both sequence authority sources won one race"),
            (Err(legacy), Err(session)) => panic!(
                "both sequence authority sources lost one race: legacy={legacy}; session={session}"
            ),
        }
    });

    drop(stream);
    drop(sequence);
    close_dynamic_test_root(harness.root);
}

#[test]
fn poisoned_authority_source_selector_is_fail_closed() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Sequence,
        'a',
        1,
        64,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 128);
    let harness = harness(runtime, catalog, 128, false);
    let _initialization = harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();
    let sequence = admitted_sequence(&harness.root, "authority-source-poison");
    let mut stream = sequence.create_execution_stream().unwrap();
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _selector = sequence.authority_source.lock().unwrap();
        panic!("injected authority-source selector panic");
    }));
    assert!(panic.is_err());
    assert!(sequence.is_poisoned());
    let source = match sequence.authority_source.lock() {
        Ok(source) => *source,
        Err(poisoned) => *poisoned.into_inner(),
    };
    assert_eq!(source, SequenceExecutionAuthoritySource::FailClosed);
    assert!(sequence.open_session().is_err());
    assert!(sequence.activate(&mut stream).is_err());

    drop(stream);
    drop(sequence);
    close_dynamic_test_root(harness.root);
}

#[test]
fn sequence_session_live_witness_accepts_only_the_exact_open_identity() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Sequence,
        'b',
        1,
        64,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 128);
    let harness = harness(runtime, catalog, 128, false);
    let _initialization = harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();
    let sequence = admitted_sequence(&harness.root, "live-witness-open");
    let session = sequence.open_session().unwrap();
    let slot_strong_count = Arc::strong_count(&session.slot);
    let witness = session.live_witness().unwrap();

    assert_eq!(Arc::strong_count(&session.slot), slot_strong_count);
    witness.ensure_open().unwrap();
    witness.ensure_live().unwrap();
    witness
        .ensure_identity(session.epoch(), session.fingerprint())
        .unwrap();
    witness
        .ensure_live_identity(session.epoch(), session.fingerprint())
        .unwrap();
    let other_epoch = SequenceSessionEpoch(
        NonZeroU64::new(session.epoch().get() + 1).expect("the next test epoch is non-zero"),
    );
    assert!(witness
        .ensure_identity(other_epoch, session.fingerprint())
        .is_err());
    assert!(witness
        .ensure_identity(
            session.epoch(),
            &SequenceSessionFingerprint("different-session".to_owned()),
        )
        .is_err());

    session.request_cancel().unwrap();
    assert!(witness.ensure_open().is_err());
    assert!(witness
        .ensure_identity(session.epoch(), session.fingerprint())
        .is_err());
    witness.ensure_live().unwrap();
    witness
        .ensure_live_identity(session.epoch(), session.fingerprint())
        .unwrap();
    assert!(witness
        .ensure_live_identity(other_epoch, session.fingerprint())
        .is_err());
    let terminal = session.try_abort().unwrap();
    assert!(witness.ensure_live().is_err());
    drop(terminal);
    drop(witness);
    drop(session);
    drop(sequence);
    close_dynamic_test_root(harness.root);
}

#[test]
fn sequence_session_live_witness_rejects_terminal_and_dropped_sessions() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Sequence,
        'c',
        1,
        64,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 128);
    let harness = harness(runtime, catalog, 128, false);
    let _initialization = harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();

    let completed_sequence = admitted_sequence(&harness.root, "live-witness-completed");
    let completed_session = completed_sequence.open_session().unwrap();
    let completed_witness = completed_session.live_witness().unwrap();
    {
        let mut state = completed_session.slot.state.lock().unwrap();
        let SequenceSessionSlotState::Active(active) = &mut *state else {
            panic!("newly opened test session must be active");
        };
        active.retired_frames = 1;
    }
    let completed = completed_session.try_complete().unwrap();
    assert_eq!(
        completed.disposition(),
        SequenceSessionTerminalDisposition::Completed
    );
    assert!(completed_witness.ensure_open().is_err());
    drop(completed);
    drop(completed_witness);
    drop(completed_session);
    drop(completed_sequence);

    let aborted_sequence = admitted_sequence(&harness.root, "live-witness-aborted");
    let aborted_session = aborted_sequence.open_session().unwrap();
    let aborted_witness = aborted_session.live_witness().unwrap();
    aborted_session.request_cancel().unwrap();
    let aborted = aborted_session.try_abort().unwrap();
    assert_eq!(
        aborted.disposition(),
        SequenceSessionTerminalDisposition::Aborted
    );
    assert!(aborted_witness.ensure_open().is_err());
    drop(aborted);
    drop(aborted_witness);
    drop(aborted_session);
    drop(aborted_sequence);

    let dropped_sequence = admitted_sequence(&harness.root, "live-witness-dropped");
    let dropped_session = dropped_sequence.open_session().unwrap();
    let dropped_witness = dropped_session.live_witness().unwrap();
    drop(dropped_session);
    assert!(dropped_sequence.is_poisoned());
    assert!(dropped_witness.ensure_open().is_err());
    drop(dropped_sequence);
    assert!(dropped_witness.slot.upgrade().is_none());
    assert!(dropped_witness.ensure_open().is_err());
    drop(dropped_witness);

    close_dynamic_test_root(harness.root);
}
