use super::*;
use ferrum_engine::video_generation::VideoSubmissionIdentity;
use tokio::sync::oneshot;

type Submit = fn() -> Result<VideoJob, ServiceError>;
fn must_not_submit() -> Result<VideoJob, ServiceError> {
    panic!("a cancelled or failed preparation must not enter the engine")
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
async fn shutdown_joins_a_preparing_job_and_retains_its_queryable_failure() {
    let directory = Directory::new();
    let jobs = Arc::new(directory.registry(1));
    let (began, running) = oneshot::channel();
    let snapshot = jobs
        .accept(
            VideoSubmissionIdentity::new(None),
            jobs.reserve().unwrap(),
            42,
            sdk_metadata(),
            None,
            move |_, mut cancelled| async move {
                began.send(()).unwrap();
                cancelled.wait_for(|value| *value).await.unwrap();
                Err::<Submit, _>(
                    PreparationStage::ReferenceValidation
                        .wrap(ServerError::ServiceUnavailable("service closing".into())),
                )
            },
        )
        .unwrap();
    running.await.unwrap();
    for task in jobs.close() {
        task.await.unwrap();
    }
    assert_eq!(jobs.preparing_jobs(), 0);
    assert_eq!(jobs.available_slots(), 1);
    let failed = jobs.get(snapshot.id).unwrap();
    assert_eq!(failed.status, Status::Failed);
    assert!(failed.error.unwrap().contains("shutdown"));
    drop(jobs);
    assert_eq!(
        directory.registry(1).get(snapshot.id).unwrap().status,
        Status::Failed
    );
}
