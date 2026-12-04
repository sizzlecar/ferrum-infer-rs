//! One upload per artifact. Completion, recovery reads and explicit deletion
//! share the same per-job lock without holding the registry lock over HTTP.
use super::{internal, registry, ServerError, VideoHttpService};
use crate::storage::S3ObjectStore;
use std::{sync::Arc, time::Duration};
use tokio::{
    sync::{Mutex, OwnedMutexGuard},
    time::Instant,
};
use tracing::Instrument;
use uuid::Uuid;

#[derive(Default)]
enum State {
    #[default]
    Unpublished,
    Unconfirmed,
    RetryAfter {
        at: Instant,
        delay: Duration,
    },
    Uploaded(String),
    Deleted,
}

/// A metadata GET briefly waits for an available link. Listing jobs never waits on an upload.
#[derive(Clone, Copy)]
pub(super) enum UrlRead {
    Retrieve,
    List,
}

const POLL_WAIT: Duration = Duration::from_secs(1);
pub(super) const RETRY_DELAY: Duration = Duration::from_secs(5);

#[derive(Default, Clone)]
pub(super) struct Publication(Arc<Mutex<State>>);

fn object_key(id: Uuid) -> String {
    format!("videos/{id}.mp4")
}

impl Publication {
    pub(super) fn recovered(target: Option<String>) -> Self {
        Self(Arc::new(Mutex::new(
            target.map_or(State::Unconfirmed, State::Uploaded),
        )))
    }
    fn claim(&self, target: &str) -> Option<OwnedMutexGuard<State>> {
        let state = self.0.clone().try_lock_owned().ok()?;
        match *state {
            State::Unpublished | State::Unconfirmed => Some(state),
            State::RetryAfter { at, .. } if at <= Instant::now() => Some(state),
            State::Uploaded(ref previous) if previous != target => Some(state),
            _ => None,
        }
    }
    async fn confirmed(&self, read: UrlRead, target: &str) -> bool {
        if let Ok(state) = self.0.try_lock() {
            return matches!(&*state, State::Uploaded(previous) if previous == target);
        }
        match read {
            UrlRead::List => false,
            UrlRead::Retrieve => tokio::time::timeout(POLL_WAIT, self.0.lock())
                .await
                .is_ok_and(
                    |state| matches!(&*state, State::Uploaded(previous) if previous == target),
                ),
        }
    }
    /// Acquire the per-job claim synchronously, before deciding whether to launch work.
    pub(super) fn attempt(
        &self,
        jobs: &Arc<registry::Registry>,
        storage: &S3ObjectStore,
        id: Uuid,
        artifact: registry::Artifact,
    ) -> Option<impl std::future::Future<Output = ()> + Send + 'static + use<>> {
        let target = storage.object_identity(&object_key(id)).ok()?;
        let state = self.claim(&target)?;
        Some(Self::upload(jobs, storage, id, artifact, target, state))
    }

    pub(super) fn initial_attempt(
        &self,
        jobs: &Arc<registry::Registry>,
        storage: &S3ObjectStore,
        id: Uuid,
        artifact: registry::Artifact,
    ) -> Option<impl std::future::Future<Output = ()> + Send + 'static + use<>> {
        let state = self.0.clone().try_lock_owned().ok()?;
        if !matches!(*state, State::Unpublished) {
            return None;
        }
        let target = storage.object_identity(&object_key(id)).ok()?;
        Some(Self::upload(jobs, storage, id, artifact, target, state))
    }

    fn upload(
        jobs: &Arc<registry::Registry>,
        storage: &S3ObjectStore,
        id: Uuid,
        artifact: registry::Artifact,
        target: String,
        mut state: OwnedMutexGuard<State>,
    ) -> impl std::future::Future<Output = ()> + Send + 'static + use<> {
        let delay = match *state {
            State::RetryAfter { delay, .. } => (delay * 2).min(Duration::from_secs(300)),
            _ => RETRY_DELAY,
        };
        let jobs = jobs.clone();
        let storage = storage.clone();
        let upload = async move {
            // A lost PUT response can leave an object at the deterministic key.
            *state = State::Unconfirmed;
            let started = Instant::now();
            let bytes = artifact.encoded_bytes();
            tracing::info!(target: "ferrum_video_jobs", job_id = %id, event = "publication_started", bytes, "video object upload started");
            let result = storage
                .put_reopenable(&object_key(id), "video/mp4", bytes, move || artifact.open())
                .await;
            let published = match result {
                Ok(()) => {
                    *state = State::Uploaded(target.clone());
                    tracing::info!(target: "ferrum_video_jobs", job_id = %id, event = "publication_confirmed", bytes,
                        elapsed_ms = started.elapsed().as_millis() as u64, "video object publication succeeded");
                    Some(target)
                }
                Err(error) => {
                    *state = State::RetryAfter {
                        at: Instant::now() + delay,
                        delay,
                    };
                    tracing::warn!(target: "ferrum_video_jobs", job_id = %id, event = "publication_pending", %error,
                        elapsed_ms = started.elapsed().as_millis() as u64, retry_in_s = delay.as_secs(),
                        "video object publication pending; retained MP4 available");
                    None
                }
            };
            let retry = published.is_none();
            let store = jobs.clone();
            let recorded =
                tokio::task::spawn_blocking(move || store.record_publication(id, published)).await;
            if !matches!(recorded, Ok(Ok(()))) {
                tracing::warn!("video publication receipt could not be persisted");
            }
            if retry {
                jobs.wake_publication_recovery();
            }
        };
        upload.instrument(tracing::info_span!("video_object_publication", job_id = %id))
    }

    async fn delete(&self, storage: &S3ObjectStore, id: Uuid) -> Result<(), ServerError> {
        let mut state = self.0.lock().await;
        if matches!(
            *state,
            State::Unconfirmed | State::RetryAfter { .. } | State::Uploaded(_)
        ) {
            storage
                .delete(&object_key(id))
                .await
                .map_err(|error| ServerError::ServiceUnavailable(error.to_string()))?;
        }
        *state = State::Deleted;
        Ok(())
    }
}

impl VideoHttpService {
    pub fn with_s3(mut self, storage: S3ObjectStore) -> anyhow::Result<Self> {
        let policy = crate::MediaUrlPolicy::for_storage(&storage)?;
        self = self.with_media_url_policy(policy);
        self.jobs.start_publication_recovery(storage.clone());
        self.storage = Some(storage);
        Ok(self)
    }

    pub(super) async fn delete_output(&self, id: Uuid) -> Result<(), ServerError> {
        if let (Some(storage), Some(publication)) = (&self.storage, self.jobs.publication(id)) {
            publication.delete(storage, id).await?;
        }
        Ok(())
    }
}

impl registry::Registry {
    pub(super) async fn with_output_url(
        self: &Arc<Self>,
        storage: Option<&S3ObjectStore>,
        mut snapshot: registry::Snapshot,
        read: UrlRead,
    ) -> Result<registry::Snapshot, ServerError> {
        let Some(storage) = storage else {
            return Ok(snapshot);
        };
        self.start_publication_recovery(storage.clone());
        if snapshot.status != registry::Status::Completed || snapshot.delete_requested {
            return Ok(snapshot);
        }
        let id = snapshot.id;
        let jobs = self.clone();
        let local = tokio::task::spawn_blocking(move || jobs.publishable(id))
            .await
            .map_err(internal)?;
        if let Some((publication, artifact)) = local {
            self.try_resume_publication(|| publication.attempt(self, storage, id, artifact));
            let target = storage.object_identity(&object_key(id)).map_err(internal)?;
            if publication.confirmed(read, &target).await {
                match storage.download_url(&object_key(id)).await {
                    Ok(url) => snapshot.url = Some(url),
                    Err(error) => {
                        tracing::warn!(job_id=%id, %error, "video object URL unavailable; retained MP4 available")
                    }
                }
            }
        }
        Ok(snapshot)
    }
}
