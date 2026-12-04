use super::*;
use crate::storage::{S3Delivery, S3ObjectStore, S3StorageConfig};
use axum::{
    body::Bytes,
    http::{StatusCode, Uri},
    routing::put,
    Router,
};
use std::{
    io::Read,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
};

#[derive(Default)]
struct BucketState {
    online: AtomicBool,
    hold: AtomicBool,
    release: tokio::sync::Notify,
    attempts: AtomicUsize,
    changed: tokio::sync::Notify,
    accepted: Mutex<Vec<(String, Bytes)>>,
}

pub(super) struct Bucket {
    pub(super) storage: S3ObjectStore,
    base: String,
    state: Arc<BucketState>,
    server: JoinHandle<()>,
}
impl Bucket {
    pub(super) async fn new() -> Self {
        let state = Arc::new(BucketState::default());
        let receiver = state.clone();
        let put = put(move |uri: Uri, body: Bytes| {
            let receiver = receiver.clone();
            async move {
                receiver.attempts.fetch_add(1, Ordering::SeqCst);
                receiver.changed.notify_one();
                while receiver.hold.load(Ordering::SeqCst) {
                    receiver.release.notified().await;
                }
                let status = if receiver.online.load(Ordering::SeqCst) {
                    receiver
                        .accepted
                        .lock()
                        .unwrap()
                        .push((uri.path().to_owned(), body));
                    StatusCode::OK
                } else {
                    StatusCode::SERVICE_UNAVAILABLE
                };
                receiver.changed.notify_one();
                status
            }
        });
        let router = Router::new().fallback_service(put);
        let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}", socket.local_addr().unwrap());
        let base = format!("{endpoint}/rendered");
        let storage = S3ObjectStore::new(&S3StorageConfig {
            endpoint,
            region: "auto".into(),
            bucket: "rendered".into(),
            access_key_id: Uuid::new_v4().simple().to_string(),
            secret_access_key: Uuid::new_v4().simple().to_string(),
            delivery: S3Delivery::Public {
                base_url: base.clone(),
            },
            ..Default::default()
        })
        .unwrap();
        let server = tokio::spawn(async move { axum::serve(socket, router).await.unwrap() });
        Self {
            storage,
            base,
            server,
            state,
        }
    }
    async fn wait_until(&self, ready: impl Fn(&BucketState) -> bool) {
        tokio::time::timeout(std::time::Duration::from_secs(20), async {
            while !ready(&self.state) {
                self.state.changed.notified().await;
            }
        })
        .await
        .expect("bounded object-store progress");
    }
    pub(super) fn attempts(&self) -> usize {
        self.state.attempts.load(Ordering::SeqCst)
    }
    pub(super) async fn wait_for_first_put(&self) {
        self.wait_until(|state| state.attempts.load(Ordering::SeqCst) > 0)
            .await;
    }
    pub(super) fn hold_put(&self) {
        self.state.hold.store(true, Ordering::SeqCst);
    }
    pub(super) fn release_put(&self) {
        self.state.hold.store(false, Ordering::SeqCst);
        self.state.release.notify_one();
    }
}
impl Drop for Bucket {
    fn drop(&mut self) {
        self.server.abort();
    }
}

#[tokio::test]
async fn dropping_an_idle_registry_joins_its_object_recovery_task() {
    let bucket = Bucket::new().await;
    let directory = Directory::new();
    let registry = Arc::new(directory.registry(1));
    registry.start_publication_recovery(bucket.storage.clone());
    let worker = registry.state().tasks.pop().unwrap();
    tokio::task::yield_now().await;
    drop(registry);
    tokio::time::timeout(std::time::Duration::from_secs(2), worker)
        .await
        .unwrap()
        .unwrap();
}

#[tokio::test]
async fn completed_job_replays_without_status_polls_and_restores_its_published_object() {
    let bucket = Bucket::new().await;
    let directory = Directory::new();
    let id = Uuid::new_v4();
    {
        let registry = directory.registry(1);
        install_pending(&registry, id, registry.reserve().unwrap());
        registry
            .state()
            .entries
            .get_mut(&id)
            .unwrap()
            .snapshot
            .presentation = Some(sdk_metadata());
        let artifact = stored(&registry, id);
        registry.record_completion(
            id,
            Outcome::Stored(artifact),
            None,
            Some((42, STORED_BYTES.len() as u64)),
        );
        registry.record_publication(id, None).unwrap();
    }
    let registry = Arc::new(directory.registry(1));
    registry.start_publication_recovery(bucket.storage.clone());
    // No status or content read initiates these failed attempts.
    bucket
        .wait_until(|state| state.attempts.load(Ordering::SeqCst) >= 3)
        .await;
    drop(registry.publication_slot.acquire().await.unwrap());
    let read = || {
        registry.with_output_url(
            Some(&bucket.storage),
            registry.get(id).unwrap(),
            crate::axum_server::videos::publication::UrlRead::Retrieve,
        )
    };
    let offline = read().await.unwrap();
    assert_eq!(offline.status, Status::Completed);
    assert!(offline.url.is_none() && offline.error.is_none());
    let mut local = registry.artifact(id).unwrap().unwrap().open().unwrap();
    let mut downloaded = Vec::new();
    local.read_to_end(&mut downloaded).unwrap();
    assert_eq!(downloaded, STORED_BYTES);
    assert!(bucket.attempts() > 0);

    // Polling through the outage must not queue another PUT behind this one.
    let before = bucket.attempts();
    let _ = read().await.unwrap();
    assert_eq!(bucket.attempts(), before);
    bucket.state.online.store(true, Ordering::SeqCst);
    // Do not poll Ferrum after the bucket recovers. The service's own task must republish.
    bucket
        .wait_until(|state| !state.accepted.lock().unwrap().is_empty())
        .await;
    drop(registry.publication_slot.acquire().await.unwrap());
    let (a, b) = tokio::join!(read(), read());
    let url = format!("{}/videos/{id}.mp4", bucket.base);
    for value in [a, b] {
        let snapshot = value.unwrap();
        assert_eq!(snapshot.id, id);
        assert_eq!(snapshot.url.as_deref(), Some(url.as_str()));
    }
    assert_eq!(
        &*bucket.state.accepted.lock().unwrap(),
        &[(
            format!("/rendered/videos/{id}.mp4"),
            Bytes::from_static(STORED_BYTES)
        )]
    );
    drop(local);
    for task in registry.close() {
        task.await.unwrap();
    }
    registry.clear_retired();
    drop(registry);
    let registry = Arc::new(directory.registry(1));
    let before = bucket.attempts();
    let restored = registry
        .with_output_url(
            Some(&bucket.storage),
            registry.get(id).unwrap(),
            crate::axum_server::videos::publication::UrlRead::Retrieve,
        )
        .await
        .unwrap();
    assert_eq!(restored.url.as_deref(), Some(url.as_str()));
    assert_eq!(
        bucket.attempts(),
        before,
        "a confirmed destination must not be re-uploaded after restart"
    );
    let local = registry.artifact(id).unwrap().unwrap().open().unwrap();
    registry.delete(id).unwrap();
    assert_eq!(registry.retained_bytes(), STORED_BYTES.len() as u64);
    drop(local);
    assert_eq!(registry.retained_bytes(), 0);
}

#[tokio::test]
async fn drain_publishes_an_accepted_artifact_and_leaves_failed_delivery_recoverable() {
    let directory = Directory::new();
    let bucket = Bucket::new().await;
    let history = Uuid::new_v4();
    let install = |registry: &Registry, id| {
        install_pending(registry, id, registry.reserve().unwrap());
        let mut state = registry.state();
        let snapshot = &mut state.entries.get_mut(&id).unwrap().snapshot;
        snapshot.presentation = Some(sdk_metadata());
        snapshot.object = Some(ObjectPublication::Pending);
    };
    let complete = |registry: &Registry, id| {
        let artifact = stored(registry, id);
        registry.record_completion(
            id,
            Outcome::Stored(artifact),
            None,
            Some((7, STORED_BYTES.len() as u64)),
        );
        registry.record_publication(id, None).unwrap();
    };
    {
        let registry = directory.registry(2);
        install(&registry, history);
        complete(&registry, history);
    }
    let registry = Arc::new(directory.registry(2));
    let ids = [Uuid::new_v4(), Uuid::new_v4()];
    for id in ids {
        install(&registry, id);
    }
    assert!(registry.close().is_empty());
    complete(&registry, ids[0]);
    // The current waiter's first transfer finishes even with S3 offline. A
    // subsequent status GET does not start an expired retry for an older job.
    tokio::time::timeout(
        std::time::Duration::from_secs(20),
        registry.drain_first_publications(&bucket.storage),
    )
    .await
    .unwrap();
    let attempts = bucket.attempts();
    assert!(attempts > 0);
    assert_eq!(
        registry.get(ids[0]).unwrap().object,
        Some(ObjectPublication::Pending)
    );
    let snapshot = registry
        .with_output_url(
            Some(&bucket.storage),
            registry.get(history).unwrap(),
            crate::axum_server::videos::publication::UrlRead::Retrieve,
        )
        .await
        .unwrap();
    assert!(snapshot.url.is_none());
    assert_eq!(bucket.attempts(), attempts);
    bucket.state.online.store(true, Ordering::SeqCst);
    complete(&registry, ids[1]);
    registry.drain_first_publications(&bucket.storage).await;
    assert_eq!(bucket.attempts(), attempts + 1);
    assert!(matches!(
        registry.get(ids[1]).unwrap().object,
        Some(ObjectPublication::Uploaded(_))
    ));
    let published = registry.get(ids[1]).unwrap().object;
    drop(registry);
    let recovered = directory.registry(2);
    for id in [history, ids[0]] {
        let snapshot = recovered.get(id).unwrap();
        assert_eq!(snapshot.status, Status::Completed);
        assert_eq!(snapshot.object, Some(ObjectPublication::Pending));
    }
    assert_eq!(recovered.get(ids[1]).unwrap().object, published);
}

#[tokio::test]
async fn shutdown_finishes_the_first_put_deferred_behind_an_occupied_slot() {
    let directory = Directory::new();
    let bucket = Bucket::new().await;
    bucket.state.online.store(true, Ordering::SeqCst);
    bucket.hold_put();
    let registry = Arc::new(directory.registry(2));
    let first = Uuid::new_v4();
    let second = Uuid::new_v4();
    let schedule = |id| {
        install_pending(&registry, id, registry.reserve().unwrap());
        let mut state = registry.state();
        let entry = state.entries.get_mut(&id).unwrap();
        entry.snapshot.presentation = Some(sdk_metadata());
        entry.snapshot.object = Some(ObjectPublication::Pending);
        drop(state);
        let artifact = stored(&registry, id);
        registry.record_completion(
            id,
            Outcome::Stored(artifact),
            None,
            Some((7, STORED_BYTES.len() as u64)),
        );
        let (publication, artifact) = registry.publishable(id).unwrap();
        registry.try_resume_publication(|| {
            publication.attempt(&registry, &bucket.storage, id, artifact)
        });
    };
    schedule(first);
    bucket.wait_for_first_put().await;
    schedule(second);
    assert_eq!(bucket.attempts(), 1);
    assert_eq!(
        registry.available_slots(),
        2,
        "deferred delivery must not hold GPU admission"
    );
    let waiters = registry.close();
    bucket.release_put();
    for task in waiters {
        task.await.unwrap();
    }
    registry.drain_first_publications(&bucket.storage).await;
    registry.drain_first_publications(&bucket.storage).await;
    let accepted = bucket.state.accepted.lock().unwrap();
    assert_eq!(accepted.len(), 2);
    for ((path, bytes), id) in accepted.iter().zip([first, second]) {
        assert_eq!(path, &format!("/rendered/videos/{id}.mp4"));
        assert_eq!(bytes.as_ref(), STORED_BYTES);
        assert!(matches!(
            registry.get(id).unwrap().object,
            Some(ObjectPublication::Uploaded(_))
        ));
    }
}
