use super::*;
use ferrum_engine::video_generation::VideoSubmissionIdentity;
use tokio::sync::oneshot;

type Submit = fn() -> Result<VideoJob, ServiceError>;
fn must_not_submit() -> Result<VideoJob, ServiceError> {
    panic!("a cancelled or failed preparation must not enter the engine")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stalled_initial_persistence_allows_two_acceptances_and_status_reads() {
    let directory = Directory::new();
    let jobs = Arc::new(directory.registry(2));
    let timeout = std::time::Duration::from_secs(5);
    let (locked, acquired) = oneshot::channel();
    let (release, wait) = std::sync::mpsc::channel::<()>();
    let writer = jobs.clone();
    let held = tokio::task::spawn_blocking(move || {
        let _guard = writer.persistence();
        locked.send(()).unwrap();
        // Always let the writer proceed, even if both Tokio workers block.
        wait.recv_timeout(timeout * 2)
    });
    tokio::time::timeout(timeout, acquired)
        .await
        .unwrap()
        .unwrap();

    let registry = jobs.clone();
    let root = directory.0.clone();
    let reads = tokio::task::spawn_blocking(move || {
        let mut ids = Vec::new();
        for _ in 0..2 {
            let identity = VideoSubmissionIdentity::new(None);
            let id = identity.request_id();
            let path = root.join(format!("{id}.json"));
            let snapshot = registry
                .accept(
                    identity,
                    registry.reserve().unwrap(),
                    42,
                    sdk_metadata(),
                    None,
                    move |_, _| async move {
                        let record: serde_json::Value =
                            serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
                        assert_eq!(record["snapshot"]["presentation"]["queued"], true);
                        Err::<Submit, _>(PreparationStage::ReferenceDownload.wrap(
                            ServerError::RequestTimeout("test download timed out".into()),
                        ))
                    },
                )
                .unwrap();
            assert_eq!(snapshot.id, id);
            assert_eq!(snapshot.status, Status::Queued);
            ids.push(id);
        }
        let (page, more) = registry.list(None, true, 2).unwrap();
        assert!(!more);
        assert_eq!(page.len(), ids.len());
        for &id in &ids {
            assert!(page
                .iter()
                .any(|snapshot| snapshot.id == id && snapshot.status == Status::Queued));
            assert_eq!(registry.get(id).unwrap().status, Status::Queued);
            assert!(!root.join(format!("{id}.json")).exists());
        }
        assert_eq!(registry.len(), 2);
        assert_eq!(registry.preparing_jobs(), 2);
        assert_eq!(registry.available_slots(), 0);
        assert_eq!(registry.retained_jobs(), 0);
        assert!(!registry.is_closing());
        ids
    });
    let visible = tokio::time::timeout(timeout, reads).await;
    let _ = release.send(());
    held.await
        .unwrap()
        .expect("persistence gate timed out before the test released it");
    let ids = visible
        .expect("admission and reads waited for the disk writer")
        .unwrap();
    let tasks = std::mem::take(&mut jobs.state().tasks);
    for task in tasks {
        tokio::time::timeout(timeout, task).await.unwrap().unwrap();
    }
    assert_eq!(jobs.available_slots(), 2);
    drop(jobs);
    let recovered = directory.registry(2);
    for id in ids {
        let snapshot = recovered.get(id).unwrap();
        assert_eq!(snapshot.status, Status::Failed);
        assert_eq!(
            snapshot.error.as_deref(),
            Some("reference_download: video input preparation timed out")
        );
    }
}

#[tokio::test]
async fn failed_initial_write_leaves_the_accepted_id_failed_and_refunds_its_slot() {
    let directory = Directory::new();
    let jobs = Arc::new(directory.registry(1));
    jobs.store.fail_next_record_write();
    let prepared = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let called = prepared.clone();
    let identity = VideoSubmissionIdentity::new(None);
    let id = identity.request_id();
    let accepted = jobs
        .accept(
            identity,
            jobs.reserve().unwrap(),
            42,
            sdk_metadata(),
            None,
            move |_, _| async move {
                called.store(true, std::sync::atomic::Ordering::SeqCst);
                Ok(must_not_submit as Submit)
            },
        )
        .unwrap();
    assert_eq!(accepted.id, id);
    assert_eq!(accepted.status, Status::Queued);
    let tasks = std::mem::take(&mut jobs.state().tasks);
    for task in tasks {
        tokio::time::timeout(std::time::Duration::from_secs(5), task)
            .await
            .unwrap()
            .unwrap();
    }
    assert!(!prepared.load(std::sync::atomic::Ordering::SeqCst));
    let failed = jobs.get(id).unwrap();
    assert_eq!(failed.status, Status::Failed);
    assert_eq!(
        failed.error.as_deref(),
        Some("job_persistence: video acceptance could not be persisted")
    );
    assert_eq!(jobs.available_slots(), 1);
    assert_eq!(jobs.preparing_jobs(), 0);
    assert!(jobs.drain_error().is_some());
}

#[tokio::test]
async fn accepted_id_is_persisted_while_preparing_then_exposes_terminal_failure() {
    let directory = Directory::new();
    let jobs = Arc::new(directory.registry(1));
    let (began, started) = oneshot::channel();
    let (release, wait) = oneshot::channel();
    let snapshot = jobs
        .accept(
            VideoSubmissionIdentity::new(None),
            jobs.reserve().unwrap(),
            42,
            sdk_metadata(),
            None,
            move |identity, _cancel| async move {
                began.send(identity.request_id()).unwrap();
                wait.await.unwrap();
                Err::<Submit, _>(PreparationStage::ReferenceDownload.wrap(
                    ServerError::RequestTimeout("sensitive transport details".into()),
                ))
            },
        )
        .unwrap();
    let id = snapshot.id;
    assert_eq!(snapshot.status, Status::Queued);
    assert_eq!(jobs.preparing_jobs(), 1);
    assert_eq!(started.await.unwrap(), id);
    let record: serde_json::Value =
        serde_json::from_slice(&std::fs::read(directory.0.join(format!("{id}.json"))).unwrap())
            .unwrap();
    assert_eq!(record["snapshot"]["status"], "in_progress");
    assert_eq!(record["snapshot"]["presentation"]["queued"], true);
    let wire = crate::axum_server::videos::sdk::view(jobs.get(id).unwrap(), true).unwrap();
    assert_eq!(wire["status"], "queued");
    assert!(wire.get("presentation").is_none());
    assert!(jobs.reserve().is_err());
    release.send(()).unwrap();
    let task = jobs.state().tasks.pop().unwrap();
    task.await.unwrap();
    let failed = jobs.get(id).unwrap();
    assert_eq!(failed.status, Status::Failed);
    assert_eq!(jobs.preparing_jobs(), 0);
    assert_eq!(
        failed.error.as_deref(),
        Some("reference_download: video input preparation timed out")
    );
    assert!(jobs.reserve().is_ok());
    drop(jobs);
    assert_eq!(
        directory.registry(1).get(id).unwrap().status,
        Status::Failed
    );
}

#[tokio::test]
async fn delete_while_blocking_probe_runs_holds_admission_until_the_owner_returns() {
    let directory = Directory::new();
    let jobs = Arc::new(directory.registry(1));
    let (began, running) = oneshot::channel();
    let (release, wait) = oneshot::channel();
    let (saw_cancel, observed) = oneshot::channel();
    let host = crate::axum_server::videos::tests::host();
    let allocation = host
        .allocate_zeroed(ferrum_runtime::HostMemoryClass::InputPreprocess, 128)
        .unwrap();
    let snapshot = jobs
        .accept(
            VideoSubmissionIdentity::new(None),
            jobs.reserve().unwrap(),
            42,
            sdk_metadata(),
            None,
            move |_, mut cancelled| async move {
                let probe = tokio::task::spawn_blocking(move || {
                    let _owner = allocation;
                    began.send(()).unwrap();
                    wait.blocking_recv().unwrap();
                });
                cancelled.wait_for(|value| *value).await.unwrap();
                saw_cancel.send(()).unwrap();
                probe.await.unwrap();
                Ok(must_not_submit as Submit)
            },
        )
        .unwrap();
    running.await.unwrap();
    let deleted = jobs.delete(snapshot.id).unwrap().unwrap();
    assert_eq!(deleted.status, Status::Queued);
    assert!(deleted.cancel_requested);
    observed.await.unwrap();
    assert!(jobs.get(snapshot.id).is_some());
    assert!(jobs.reserve().is_err());
    assert_eq!(host.usage().unwrap().allocated_bytes(), 128);
    let tasks = jobs.close();
    assert_eq!(tasks.len(), 1);
    assert!(!tasks[0].is_finished());
    release.send(()).unwrap();
    for task in tasks {
        task.await.unwrap();
    }
    assert_eq!(jobs.available_slots(), 1);
    assert_eq!(host.usage().unwrap().allocated_bytes(), 0);
    assert!(jobs.get(snapshot.id).is_none());
    assert!(jobs.drain_error().is_none());
}

#[test]
fn expired_job_disappears_from_reads_before_its_record_is_reclaimed() {
    let directory = Directory::new();
    let jobs = directory.registry(1);
    let id = Uuid::new_v4();
    install_pending(&jobs, id, jobs.reserve().unwrap());
    jobs.complete(id, Outcome::Finished(Err(VideoJobError::Cancelled)));
    let cutoff = chrono::Utc::now().timestamp() - jobs.retention.ttl.as_secs() as i64;
    jobs.state()
        .entries
        .get_mut(&id)
        .unwrap()
        .snapshot
        .finished_at = Some(cutoff);

    assert!(jobs.get(id).is_none());
    assert!(jobs.artifact(id).is_none());
    assert!(jobs.list(None, true, 2).unwrap().0.is_empty());
    assert!(jobs.list(Some(id), true, 2).is_err());
    let slot = jobs.reserve().unwrap();
    let record = directory.0.join(format!("{id}.json"));
    assert!(record.is_file());

    let next = Uuid::new_v4();
    install_pending(&jobs, next, slot);
    jobs.complete(next, Outcome::Finished(Err(VideoJobError::Cancelled)));
    assert!(!record.exists());
    assert!(jobs.get(next).is_some());
}

#[test]
fn restart_keeps_the_uuid_of_an_interrupted_preparation_and_refunds_admission() {
    let directory = Directory::new();
    let jobs = directory.registry(1);
    let mut snapshot = pending(Uuid::new_v4());
    snapshot.presentation = Some(sdk_metadata());
    snapshot.status = Status::Queued;
    jobs.store.write(&snapshot).unwrap();
    drop(jobs);
    let recovered = directory.registry(1);
    let job = recovered.get(snapshot.id).unwrap();
    assert_eq!(job.status, Status::Failed);
    assert!(job.error.unwrap().contains("interrupted"));
    assert_eq!(recovered.available_slots(), 1);
    assert_eq!(recovered.retained_bytes(), 0);
}

#[tokio::test]
async fn drain_rejects_a_reserved_submission_and_lets_accepted_preparation_reach_the_engine() {
    let directory = Directory::new();
    let jobs = Arc::new(directory.registry(2));
    let late_slot = jobs.reserve().unwrap();
    let (started, preparing) = oneshot::channel();
    let (release, resume) = oneshot::channel();
    let (submitted, observed_submission) = oneshot::channel();
    let snapshot = jobs
        .accept(
            VideoSubmissionIdentity::new(None),
            jobs.reserve().unwrap(),
            7,
            sdk_metadata(),
            None,
            move |_, cancelled| async move {
                started.send(()).unwrap();
                resume.await.unwrap();
                assert!(!*cancelled.borrow());
                Ok(move || {
                    submitted.send(()).unwrap();
                    let mut limits = crate::axum_server::videos::tests::config().references;
                    limits.maximum_total = 0;
                    Err(limits.validate().unwrap_err())
                })
            },
        )
        .unwrap();
    preparing.await.unwrap();
    let waiters = jobs.close();
    assert!(matches!(
        jobs.accept(
            VideoSubmissionIdentity::new(None),
            late_slot,
            8,
            sdk_metadata(),
            None,
            |_, _| async { Ok(must_not_submit as Submit) }
        ),
        Err(ServerError::ServiceUnavailable(_))
    ));
    assert_eq!(jobs.get(snapshot.id).unwrap().status, Status::Queued);
    assert!(!jobs.get(snapshot.id).unwrap().cancel_requested);
    release.send(()).unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        observed_submission.await.unwrap();
        for task in waiters {
            task.await.unwrap();
        }
    })
    .await
    .expect("accepted preparation and original waiter finished");
    assert_eq!(jobs.available_slots(), 2);
    drop(jobs);
    let persisted = directory.registry(2).get(snapshot.id).unwrap();
    assert_eq!(persisted.status, Status::Failed);
    assert!(persisted.error.unwrap().starts_with("engine_admission:"));
    assert!(!persisted.cancel_requested);
}
