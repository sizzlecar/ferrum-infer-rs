//! One upload per artifact. Completion, recovery reads and explicit deletion
//! share the same per-job lock without holding the registry lock over HTTP.
use super::{internal, registry, ServerError, VideoHttpService};
use crate::storage::S3ObjectStore;
use std::{io::Read, sync::Arc};
use tokio::sync::Mutex;
use uuid::Uuid;

#[derive(Default)]
enum State {
    #[default]
    Pending,
    Uploaded,
    Deleted,
}

#[derive(Default, Clone)]
pub(super) struct Publication(Arc<Mutex<State>>);

fn object_key(id: Uuid) -> String {
    format!("videos/{id}.mp4")
}

impl Publication {
    pub(super) async fn ensure<R: Read + Send + 'static>(
        &self,
        storage: &S3ObjectStore,
        id: Uuid,
        length: u64,
        open: impl FnOnce() -> Result<R, ServerError> + Send + 'static,
    ) -> Result<bool, ServerError> {
        let mut state = self.0.lock().await;
        match *state {
            State::Uploaded => return Ok(true),
            State::Deleted => return Ok(false),
            State::Pending => {}
        }
        let reader = tokio::task::spawn_blocking(open)
            .await
            .map_err(internal)??;
        storage
            .put_reader(&object_key(id), "video/mp4", length, reader)
            .await
            .map_err(|error| ServerError::ServiceUnavailable(error.to_string()))?;
        *state = State::Uploaded;
        Ok(true)
    }

    async fn delete(&self, storage: &S3ObjectStore, id: Uuid) -> Result<(), ServerError> {
        let mut state = self.0.lock().await;
        if !matches!(*state, State::Deleted) {
            storage
                .delete(&object_key(id))
                .await
                .map_err(|error| ServerError::ServiceUnavailable(error.to_string()))?;
            *state = State::Deleted;
        }
        Ok(())
    }
}

impl VideoHttpService {
    pub fn with_s3(mut self, storage: S3ObjectStore) -> anyhow::Result<Self> {
        let policy = crate::MediaUrlPolicy::for_storage(&storage)?;
        self = self.with_media_url_policy(policy);
        self.storage = Some(storage);
        Ok(self)
    }

    pub(super) async fn with_output_url(
        &self,
        mut snapshot: registry::Snapshot,
    ) -> Result<registry::Snapshot, ServerError> {
        let Some(storage) = &self.storage else {
            return Ok(snapshot);
        };
        if snapshot.status != registry::Status::Completed || snapshot.delete_requested {
            return Ok(snapshot);
        }
        let id = snapshot.id;
        let jobs = self.jobs.clone();
        let local = tokio::task::spawn_blocking(move || {
            let publication = jobs.publication(id)?;
            Some((publication, jobs.artifact(id)?.ok()?))
        })
        .await
        .map_err(internal)?;
        if let Some((publication, artifact)) = local {
            if publication
                .ensure(storage, id, artifact.encoded_bytes(), move || {
                    artifact.open().map_err(internal)
                })
                .await?
            {
                snapshot.url = Some(
                    storage
                        .download_url(&object_key(id))
                        .await
                        .map_err(internal)?,
                );
            }
        }
        Ok(snapshot)
    }

    pub(super) async fn delete_output(&self, id: Uuid) -> Result<(), ServerError> {
        if let (Some(storage), Some(publication)) = (&self.storage, self.jobs.publication(id)) {
            publication.delete(storage, id).await?;
        }
        Ok(())
    }
}
