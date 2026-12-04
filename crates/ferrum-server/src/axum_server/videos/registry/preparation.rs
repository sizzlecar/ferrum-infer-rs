use super::*;
use ferrum_engine::video_generation::VideoSubmissionIdentity;
use std::future::Future;
use tokio::sync::watch;
use tracing::Instrument;

#[derive(Clone, Copy, Debug)]
pub(in crate::axum_server::videos) enum PreparationStage {
    Persistence,
    ReferenceDownload,
    ReferenceValidation,
    OutputProbe,
    EngineAdmission,
}

impl PreparationStage {
    pub(in crate::axum_server::videos) fn wrap(self, error: ServerError) -> PreparationError {
        PreparationError {
            stage: self,
            reason: public_error(&error),
            error,
        }
    }
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Persistence => "job_persistence",
            Self::ReferenceDownload => "reference_download",
            Self::ReferenceValidation => "reference_validation",
            Self::OutputProbe => "output_probe",
            Self::EngineAdmission => "engine_admission",
        }
    }
}

pub(in crate::axum_server::videos) struct PreparationError {
    stage: PreparationStage,
    error: ServerError,
    pub(in crate::axum_server::videos) reason: &'static str,
}

impl std::fmt::Debug for PreparationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparationError")
            .field("stage", &self.stage)
            .field("reason", &self.reason)
            .finish()
    }
}

impl PreparationError {
    pub(in crate::axum_server::videos) fn invalid_image(reason: &'static str) -> Self {
        Self {
            stage: PreparationStage::ReferenceValidation,
            error: super::super::invalid(reason),
            reason,
        }
    }
    pub(in crate::axum_server::videos) fn into_server_error(self) -> ServerError {
        self.error
    }
    fn into_outcome(self) -> Outcome {
        Outcome::PreparationFailed(self.stage, self.reason)
    }
}

enum Prepared {
    Job(VideoJob, Option<&'static str>),
    Terminal(Outcome),
}

impl Registry {
    /// Install public status and attach the preparation owner before acknowledging this job.
    /// The caller owns and joins any blocking probes before its preparation future returns.
    pub(in crate::axum_server::videos) fn accept<Prepare, F, Submit>(
        self: &Arc<Self>,
        identity: VideoSubmissionIdentity,
        slot: Arc<OwnedSemaphorePermit>,
        seed: u64,
        presentation: super::super::sdk::Presentation,
        storage: Option<crate::storage::S3ObjectStore>,
        prepare: Prepare,
    ) -> Result<Snapshot, ServerError>
    where
        Prepare: FnOnce(VideoSubmissionIdentity, watch::Receiver<bool>) -> F + Send + 'static,
        F: Future<Output = Result<Submit, PreparationError>> + Send + 'static,
        Submit: FnOnce() -> Result<VideoJob, ServiceError> + Send + 'static,
    {
        if let Some(storage) = &storage {
            self.start_publication_recovery(storage.clone());
        }
        let id = identity.request_id();
        let snapshot = Snapshot {
            id,
            status: Status::Queued,
            created_at: chrono::Utc::now().timestamp(),
            finished_at: None,
            seed,
            presentation: Some(presentation),
            cancel_requested: false,
            delete_requested: false,
            error: None,
            encoded_bytes: None,
            url: None,
            object: storage.as_ref().map(|_| ObjectPublication::Pending),
        };
        let (signal, cancelled) = watch::channel(false);
        let start = Instant::now();
        let mut state = self.state();
        store::trace_acceptance_stage(id, "registry_lock", start.elapsed(), true);
        let start = Instant::now();
        let accepting = self.accepting(&state);
        store::trace_acceptance_stage(id, "check_accepting", start.elapsed(), accepting.is_ok());
        accepting?;
        tracing::info!(target: "ferrum_video_jobs", job_id=%id, event="queued", "video job accepted");
        state.entries.insert(
            id,
            Entry {
                publication: Default::default(),
                timing: Default::default(),
                snapshot: snapshot.clone(),
                cancel: Some(CancellationOwner::Preparing(signal)),
                outcome: None,
                _slot: Some(slot),
            },
        );
        let jobs = self.clone();
        let span = tracing::info_span!(target:"ferrum_video_jobs","video_preparation",job_id=%id);
        let task = async move {
            let work = async {
                if let Err(reason) = jobs.persist_initial(id).await {
                    return Outcome::PreparationFailed(PreparationStage::Persistence, reason);
                }
                if *cancelled.borrow() {
                    return Outcome::Finished(Err(VideoJobError::Cancelled));
                }
                let submit = match prepare(identity, cancelled).await {
                    Ok(submit) => submit,
                    Err(error) => return error.into_outcome(),
                };
                let registry = jobs.clone();
                let prepared =
                    tokio::task::spawn_blocking(move || registry.install_prepared(id, submit))
                        .await;
                match prepared {
                    Ok(Prepared::Job(job, rejected)) => {
                        let outcome = Outcome::Finished(job.wait().await);
                        if let Some(reason) = rejected {
                            if !outcome.requires_retention() {
                                return Outcome::PreparationFailed(
                                    PreparationStage::EngineAdmission,
                                    reason,
                                );
                            }
                        }
                        outcome
                    }
                    Ok(Prepared::Terminal(outcome)) => outcome,
                    Err(join) if join.is_panic() => Outcome::Panicked {
                        _payload: join.into_panic(),
                    },
                    Err(_) => Outcome::PreparationFailed(
                        PreparationStage::EngineAdmission,
                        "video preparation interrupted",
                    ),
                }
            };
            let outcome = match AssertUnwindSafe(work).catch_unwind().await {
                Ok(outcome) => outcome,
                Err(_payload) => Outcome::Panicked { _payload },
            };
            jobs.finish_and_publish(id, outcome, storage.as_ref()).await;
        };
        state.tasks.push(tokio::spawn(task.instrument(span)));
        Ok(snapshot)
    }

    fn install_prepared(
        &self,
        id: Uuid,
        submit: impl FnOnce() -> Result<VideoJob, ServiceError>,
    ) -> Prepared {
        let _writer = self.persistence();
        let mut state = self.state();
        let entry = &state.entries[&id];
        if state.closing || entry.snapshot.cancel_requested || entry.snapshot.delete_requested {
            return Prepared::Terminal(Outcome::Finished(Err(VideoJobError::Cancelled)));
        }
        if self.accepting(&state).is_err() {
            return Prepared::Terminal(Outcome::PreparationFailed(
                PreparationStage::EngineAdmission,
                "video service unavailable",
            ));
        }
        let job = match submit() {
            Ok(job) => job,
            Err(error) => {
                return Prepared::Terminal(
                    PreparationStage::EngineAdmission
                        .wrap(service_error(error))
                        .into_outcome(),
                )
            }
        };
        let entry = state
            .entries
            .get_mut(&id)
            .expect("queued job owns its worker");
        entry.cancel = Some(CancellationOwner::Running(job.cancellation_handle()));
        let mut snapshot = entry.snapshot.clone();
        snapshot.status = Status::InProgress;
        drop(state);
        let rejected = if job.correlation().request_id != id {
            self.record_drain_error("engine returned a different video submission identity".into());
            Some("video submission identity mismatch")
        } else if let Err(error) = self.store.write(&snapshot) {
            self.record_drain_error(format!("video job persistence failed: {error}"));
            Some("video submission could not be persisted")
        } else {
            self.state()
                .entries
                .get_mut(&id)
                .expect("prepared video")
                .snapshot
                .status = Status::InProgress;
            None
        };
        if rejected.is_some() {
            job.cancel();
        } else {
            tracing::info!(target:"ferrum_video_jobs",job_id=%id,event="engine_admitted","prepared video entered engine");
        }
        // Even a rejected transition must join the original encoder and retain a failed owner.
        Prepared::Job(job, rejected)
    }
}

// Never persist access URLs, arbitrary decoder messages, or request bodies.
fn public_error(error: &ServerError) -> &'static str {
    match error {
        ServerError::InvalidRequest { .. }
        | ServerError::UnsupportedFeature { .. }
        | ServerError::ContextLengthExceeded(_) => {
            "video input is invalid or could not be prepared"
        }
        ServerError::RequestTimeout(_) => "video input preparation timed out",
        ServerError::CapacityExceeded(_) => "video preparation or generation capacity exhausted",
        ServerError::ServiceUnavailable(_) => "video service unavailable during preparation",
        ServerError::InternalError(_) => "video input preparation failed",
    }
}
