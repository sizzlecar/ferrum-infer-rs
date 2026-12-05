use super::*;
use axum::{
    body::{Body, Bytes},
    routing::get,
    Router,
};
use futures::stream;
use std::convert::Infallible;
use tokio::sync::{mpsc, watch, Notify};

async fn prepare(
    router: Router,
    maximum: usize,
) -> (
    Submission,
    HostMemoryAccount,
    watch::Sender<bool>,
    watch::Receiver<bool>,
) {
    let origin = media_url::tests::serve(router).await;
    let mut config = crate::axum_server::videos::tests::config();
    config.references.maximum_videos = 1;
    config.reference_download_concurrency = std::num::NonZeroUsize::new(2).unwrap();
    config.maximum_body_bytes = maximum;
    let host = crate::axum_server::videos::tests::host();
    let (shutdown, closing) = watch::channel(false);
    let mut ingress = admitted_upload(
        &host,
        &Arc::new(tokio::sync::Semaphore::new(1)),
        closing.clone(),
        config,
    );
    ingress.media_urls = media_url::MediaUrlPolicy::default()
        .with_trusted_endpoint(&origin)
        .unwrap();
    let url = |p| origin.join(p).unwrap().to_string();
    let json = serde_json::json!({"model":"video","prompt":"A lake","seed":1,
        "references":[{"type":"image","url":url("image")},{"type":"video","url":url("video?key=private-marker")}]});
    let http = Request::builder()
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_vec(&json).unwrap()))
        .unwrap();
    (ingress.parse(http).await.unwrap(), host, shutdown, closing)
}

fn streamed(bytes: Vec<u8>) -> Body {
    Body::from_stream(stream::iter([Ok::<_, Infallible>(Bytes::from(bytes))]))
}

fn paired_sources(video: Vec<u8>) -> Router {
    let video_started = Arc::new(Notify::new());
    let image_gate = video_started.clone();
    Router::new()
        .route(
            "/image",
            get(move || {
                let started = image_gate.clone();
                async move {
                    started.notified().await;
                    streamed(png())
                }
            }),
        )
        .route(
            "/video",
            get(move || {
                let started = video_started.clone();
                let video = video.clone();
                async move {
                    started.notify_one();
                    streamed(video)
                }
            }),
        )
}

#[tokio::test]
async fn serial_reference_validation_rejects_the_image_before_fetching_the_video() {
    let requested = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let seen = requested.clone();
    let router = Router::new()
        .route("/image", get(|| async { "invalid image" }))
        .route(
            "/video",
            get(move || async move {
                seen.store(true, std::sync::atomic::Ordering::Relaxed);
                "video"
            }),
        );
    let (mut submission, host, _shutdown, cancel) = prepare(router, 4096).await;
    submission.ingress.config.reference_download_concurrency = std::num::NonZeroUsize::MIN;
    let result = tokio::time::timeout(Duration::from_secs(3), submission.resolve(cancel))
        .await
        .unwrap();
    assert!(result.is_err());
    assert!(!requested.load(std::sync::atomic::Ordering::Relaxed));
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[tokio::test]
async fn image_waits_for_driving_get_and_the_original_reference_order_is_preserved() {
    // One 2×2 YUV420 frame in a YUV4MPEG2 container.
    let video = [
        b"YUV4MPEG2 W2 H2 F24:1 Ip A1:1 C420jpeg\nFRAME\n".as_slice(),
        &[16, 32, 48, 64, 128, 128],
    ]
    .concat();
    let (submission, host, _shutdown, cancel) = prepare(paired_sources(video.clone()), 4096).await;
    let (request, _slot) = tokio::time::timeout(Duration::from_secs(3), submission.resolve(cancel))
        .await
        .expect("video GET must start while the image is blocked")
        .unwrap();
    assert_eq!(request.references[0].kind(), VideoReferenceKind::Image);
    assert_eq!(request.references[0].bytes().bytes(), png());
    assert_eq!(request.references[1].kind(), VideoReferenceKind::Video);
    assert_eq!(request.references[1].bytes().bytes(), video);
    drop(request);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[tokio::test]
async fn failed_video_download_retires_an_earlier_waiting_image() {
    let image_started = Arc::new(Notify::new());
    let image = image_started.clone();
    let router = Router::new()
        .route(
            "/image",
            get(move || async move {
                image.notify_one();
                std::future::pending::<&'static str>().await
            }),
        )
        .route(
            "/video",
            get(move || async move {
                image_started.notified().await;
                axum::http::StatusCode::NOT_FOUND
            }),
        );
    let (submission, host, _shutdown, cancel) = prepare(router, 4096).await;
    let error = tokio::time::timeout(Duration::from_secs(3), submission.resolve(cancel))
        .await
        .expect("the failed request must release the sibling waiting for headers")
        .unwrap_err();
    assert!(matches!(
        error.into_server_error(),
        ServerError::InvalidRequest { .. }
    ));
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[tokio::test]
async fn two_chunked_references_cannot_exceed_the_combined_body_budget() {
    let maximum = 1024;
    let video = vec![3; maximum + 1 - png().len()];
    let (submission, host, _shutdown, cancel) = prepare(paired_sources(video), maximum).await;
    let failure = tokio::time::timeout(Duration::from_secs(3), submission.resolve(cancel))
        .await
        .unwrap()
        .unwrap_err();
    assert!(
        matches!(failure.into_server_error(), ServerError::InvalidRequest { message, .. } if message.contains("configured request limit"))
    );
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[tokio::test]
async fn cancellation_drops_both_streaming_downloads_and_their_host_backings() {
    let (started, mut starts) = mpsc::unbounded_channel();
    let (closed, mut closes) = mpsc::unbounded_channel();
    struct Closed(mpsc::UnboundedSender<()>);
    impl Drop for Closed {
        fn drop(&mut self) {
            let _ = self.0.send(());
        }
    }
    let waiting = move || {
        let started = started.clone();
        let guard = Closed(closed.clone());
        async move {
            let first = stream::once(async move {
                let _ = started.send(());
                Ok::<_, Infallible>(Bytes::from_static(b"partial"))
            });
            Body::from_stream(first.chain(stream::pending()).map(move |item| {
                let _ = &guard;
                item
            }))
        }
    };
    let router = Router::new()
        .route("/image", get(waiting.clone()))
        .route("/video", get(waiting));
    let (submission, host, _shutdown, _closing) = prepare(router, 4096).await;
    let (cancel, cancelled) = watch::channel(false);
    let work = tokio::spawn(submission.resolve(cancelled));
    tokio::time::timeout(Duration::from_secs(3), async {
        starts.recv().await.unwrap();
        starts.recv().await.unwrap();
        cancel.send(true).unwrap();
        let err = work.await.unwrap().unwrap_err().into_server_error();
        assert!(matches!(err, ServerError::InvalidRequest { message, .. } if message.contains("cancelled") && !message.contains("private-marker")));
        closes.recv().await.unwrap();
        closes.recv().await.unwrap();
    })
    .await
    .expect("both response bodies must be retired upon cancellation");
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}
