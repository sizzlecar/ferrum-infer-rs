use super::*;
use axum::{extract::State, http::StatusCode, response::IntoResponse, routing::any, Router};
use std::{collections::HashMap, io::Cursor, sync::Mutex};

#[derive(Clone, Default)]
struct TestBucket {
    objects: Arc<Mutex<HashMap<String, Bytes>>>,
    headers: Arc<Mutex<Vec<(Method, http::HeaderMap)>>>,
}

#[tokio::test]
async fn retained_video_retries_when_the_peer_drops_the_connection() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::AsyncReadExt;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let store = S3ObjectStore::new(&config(format!(
        "http://{}",
        listener.local_addr().unwrap()
    )))
    .unwrap();
    let bucket_state = TestBucket::default();
    let app = Router::new()
        .fallback(any(bucket))
        .with_state(bucket_state.clone());
    let server = tokio::spawn(async move {
        let (mut connection, _) = listener.accept().await.unwrap();
        let mut prefix = [0; 3];
        connection.read_exact(&mut prefix).await.unwrap();
        assert_eq!(&prefix, b"PUT");
        drop(connection);
        axum::serve(listener, app).await.unwrap();
    });
    let attempts = Arc::new(AtomicUsize::new(0));
    let opens = attempts.clone();
    store
        .put_reopenable("frame", "video/mp4", 3, move || {
            opens.fetch_add(1, Ordering::SeqCst);
            Ok::<_, io::Error>(Cursor::new(b"mp4"))
        })
        .await
        .unwrap();
    assert_eq!(attempts.load(Ordering::SeqCst), 2);
    assert!(bucket_state
        .objects
        .lock()
        .unwrap()
        .values()
        .any(|body| body.as_ref() == b"mp4"));
    server.abort();
}

#[tokio::test]
async fn retained_video_reopens_after_transient_put_but_not_permission_or_read_errors() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let received = Arc::new(Mutex::new(Vec::new()));
    let requests = received.clone();
    let app = Router::new().fallback(any(move |uri: http::Uri, body: Bytes| {
        let requests = requests.clone();
        async move {
            let mut requests = requests.lock().unwrap();
            requests.push((uri.path().to_owned(), body));
            if uri.path().ends_with("/forbidden") {
                StatusCode::FORBIDDEN
            } else if requests.len() == 1 {
                StatusCode::SERVICE_UNAVAILABLE
            } else {
                StatusCode::OK
            }
        }
    }));
    let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let store =
        S3ObjectStore::new(&config(format!("http://{}", socket.local_addr().unwrap()))).unwrap();
    let server = tokio::spawn(async move { axum::serve(socket, app).await.unwrap() });
    let body = Bytes::from(vec![0x7b; 70_023]);
    let calls = Arc::new(AtomicUsize::new(0));
    let reopen = {
        let body = body.clone();
        let calls = calls.clone();
        move || {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok::<_, io::Error>(Cursor::new(body.clone()))
        }
    };
    store
        .put_reopenable("movie", "video/mp4", body.len() as u64, reopen.clone())
        .await
        .unwrap();
    {
        let observed = received.lock().unwrap();
        assert_eq!(observed.len(), 2);
        assert_eq!(observed[0], observed[1]);
        assert_eq!(observed[1].1, body);
    }
    let denied = store
        .put_reopenable("forbidden", "video/mp4", body.len() as u64, reopen.clone())
        .await;
    assert!(matches!(denied, Err(S3StorageError::Response(403))));
    assert_eq!(calls.load(Ordering::SeqCst), 3);
    let short = store
        .put_reopenable("short", "video/mp4", body.len() as u64 + 1, reopen)
        .await;
    assert!(
        matches!(
            short,
            Err(S3StorageError::SourceRead(io::ErrorKind::UnexpectedEof))
        ),
        "{short:?}"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 4);
    server.abort();
}

async fn bucket(
    State(bucket): State<TestBucket>,
    method: Method,
    uri: http::Uri,
    headers: http::HeaderMap,
    body: Bytes,
) -> impl IntoResponse {
    let path = uri.path().to_owned();
    bucket
        .headers
        .lock()
        .unwrap()
        .push((method.clone(), headers));
    if path.ends_with("/redirect") {
        return (
            StatusCode::TEMPORARY_REDIRECT,
            [(header::LOCATION, "/unintended")],
            Bytes::new(),
        )
            .into_response();
    }
    let mut objects = bucket.objects.lock().unwrap();
    match method {
        Method::PUT => {
            objects.insert(path, body);
            StatusCode::OK.into_response()
        }
        Method::GET => objects.get(&path).cloned().map_or_else(
            || StatusCode::NOT_FOUND.into_response(),
            IntoResponse::into_response,
        ),
        Method::DELETE => {
            objects.remove(&path);
            StatusCode::NO_CONTENT.into_response()
        }
        _ => StatusCode::METHOD_NOT_ALLOWED.into_response(),
    }
}

fn config(endpoint: String) -> S3StorageConfig {
    // Ephemeral test identities for a local receiver.
    let fresh = || uuid::Uuid::new_v4().simple().to_string();
    S3StorageConfig {
        endpoint,
        bucket: "generated-media".into(),
        prefix: "users/two/".into(),
        region: "auto".into(),
        access_key_id: fresh(),
        secret_access_key: fresh(),
        session_token: Some(fresh()),
        presign_ttl_seconds: 72,
        request_timeout_seconds: 30,
        ..Default::default()
    }
}

#[test]
fn a_retained_publication_tracks_the_put_destination_across_signing_and_delivery_changes() {
    let mut cfg = config("https://s3.example.test".to_owned());
    let original = S3ObjectStore::new(&cfg)
        .unwrap()
        .object_identity("videos/clip.mp4")
        .unwrap();
    cfg.secret_access_key = uuid::Uuid::new_v4().to_string();
    cfg.delivery = S3Delivery::Public {
        base_url: "https://cdn.example.test".to_owned(),
    };
    let same = S3ObjectStore::new(&cfg).unwrap();
    assert_eq!(same.object_identity("videos/clip.mp4").unwrap(), original);
    assert_ne!(same.object_identity("videos/other.mp4").unwrap(), original);
    cfg.prefix = "new-prefix".to_owned();
    let different = S3ObjectStore::new(&cfg).unwrap();
    assert_ne!(
        different.object_identity("videos/clip.mp4").unwrap(),
        original
    );
}

#[tokio::test]
async fn uploads_and_deletes_with_signed_requests_and_scoped_download_links() {
    let state = TestBucket::default();
    let router = Router::new()
        .fallback(any(bucket))
        .with_state(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let receiver = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let mut config = config(format!("{origin}/gateway"));
    let store = S3ObjectStore::new(&config).unwrap();
    assert_eq!(store.endpoint_origin(), origin);
    let key = "renders/a b%2f?#雪.mp4";
    let data = (0..160_000_u32)
        .map(|i| (i % 251) as u8)
        .collect::<Vec<_>>();
    let object = store
        .upload_reader(
            key,
            "video/mp4",
            data.len() as u64,
            Cursor::new(data.clone()),
        )
        .await
        .unwrap();
    let url = Url::parse(&object.url).unwrap();
    assert_eq!(object.key, key);
    assert_eq!(
        url.path(),
        "/gateway/generated-media/users/two/renders/a%20b%252f%3F%23%E9%9B%AA.mp4"
    );
    let query: HashMap<_, _> = url.query_pairs().collect();
    assert_eq!(query["X-Amz-Algorithm"], "AWS4-HMAC-SHA256");
    assert_eq!(query["X-Amz-SignedHeaders"], "host");
    assert_eq!(query["X-Amz-Expires"], "72");
    assert_eq!(
        &*query["X-Amz-Security-Token"],
        config.session_token.as_deref().unwrap()
    );
    assert!(query["X-Amz-Credential"].ends_with("/auto/s3/aws4_request"));
    assert!(
        query["X-Amz-Signature"].len() == 64
            && query["X-Amz-Signature"]
                .bytes()
                .all(|b| b.is_ascii_hexdigit())
    );
    assert_eq!(
        reqwest::get(object.url)
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap()
            .as_ref(),
        data
    );
    {
        let requests = state.headers.lock().unwrap();
        let (method, headers) = &requests[0];
        assert_eq!(method, Method::PUT);
        assert!(headers[header::AUTHORIZATION]
            .to_str()
            .unwrap()
            .contains("/auto/s3/aws4_request"));
        assert_eq!(headers["x-amz-content-sha256"], "UNSIGNED-PAYLOAD");
        assert_eq!(headers[header::CONTENT_TYPE], "video/mp4");
        assert_eq!(headers[header::CONTENT_LENGTH], "160000");
    }
    store.delete(key).await.unwrap();
    assert!(state.objects.lock().unwrap().is_empty());
    {
        let headers = state.headers.lock().unwrap();
        let (method, headers) = headers.last().unwrap();
        assert_eq!(method, Method::DELETE);
        assert!(headers.contains_key(header::AUTHORIZATION));
    }
    config.delivery = S3Delivery::Public {
        base_url: "https://media.example.org/bucket-root/".into(),
    };
    let public = S3ObjectStore::new(&config).unwrap();
    assert_eq!(
        public.public_origin().as_deref(),
        Some("https://media.example.org")
    );
    let image = Bytes::from_static(b"test image");
    let object = public
        .upload_bytes("test/a b.png", "image/png", image.clone())
        .await
        .unwrap();
    assert_eq!(
        object.url,
        "https://media.example.org/bucket-root/users/two/test/a%20b.png"
    );
    assert_eq!(
        state.objects.lock().unwrap()["/gateway/generated-media/users/two/test/a%20b.png"],
        image
    );
    assert!(public
        .presign_get("test/a b.png")
        .await
        .unwrap()
        .contains("X-Amz-Signature="));
    assert!(matches!(
        store.put_bytes("redirect", "image/png", image).await,
        Err(S3StorageError::Response(307))
    ));
    receiver.abort();
}

#[tokio::test]
async fn limits_paths_and_reader_lengths_without_exposing_secrets() {
    let config = config("https://example.org".into());
    let rendered = serde_json::to_string(&config).unwrap();
    let debug = format!("{config:?}");
    for private in [
        &config.access_key_id,
        &config.secret_access_key,
        config.session_token.as_ref().unwrap(),
    ] {
        assert!(!rendered.contains(private) && !debug.contains(private));
    }
    let store = S3ObjectStore::new(&config).unwrap();
    for key in [
        "",
        "../another",
        "/",
        "sub//other",
        "a/../b",
        "a\\b",
        "a/.",
        "x\0",
    ] {
        assert!(matches!(
            store.download_url(key).await,
            Err(S3StorageError::InvalidKey)
        ));
    }
    for extent in [0, MAX_PRESIGN_SECONDS + 1] {
        let mut wrong = config.clone();
        wrong.presign_ttl_seconds = extent;
        assert!(S3ObjectStore::new(&wrong).is_err());
    }
    let malformed = S3StorageConfig {
        delivery: S3Delivery::Public {
            base_url: "https://example.org/#fragment".into(),
        },
        ..config
    };
    assert!(S3ObjectStore::new(&malformed).is_err());
    assert!(matches!(
        store
            .put_reader("large", "video/mp4", MAX_PUT_BYTES + 1, std::io::empty())
            .await,
        Err(S3StorageError::TooLarge)
    ));
    use futures::future::poll_fn;
    use http_body::Body as _;
    use std::pin::Pin;
    for (declared, actual) in [(0, 1), (3, 2), (2, 3)] {
        let body = reader::body(Cursor::new(vec![0_u8; actual]), declared).await;
        match body {
            Err(S3StorageError::SourceRead(io::ErrorKind::InvalidData)) if declared == 0 => {}
            Ok(mut body) if declared > 0 => {
                assert!(poll_fn(|cx| Pin::new(&mut body).poll_frame(cx))
                    .await
                    .unwrap()
                    .is_err())
            }
            _ => panic!("invalid source length accepted"),
        }
    }
}
