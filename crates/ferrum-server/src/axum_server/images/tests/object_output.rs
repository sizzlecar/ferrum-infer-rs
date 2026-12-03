use super::*;
use crate::storage::{S3ObjectStore, S3StorageConfig};
use axum::{
    body::{to_bytes, Bytes},
    extract::State,
    http::{HeaderMap, Method, Request, StatusCode, Uri},
    routing::any,
    Router,
};
use ferrum_engine::image_generation::service::ImageServiceConfig;
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    sync::{atomic::AtomicBool, Mutex},
};

#[derive(Clone, Default)]
struct Objects {
    stored: Arc<Mutex<HashMap<String, Bytes>>>,
    writes: Arc<AtomicUsize>,
    fail: Arc<AtomicBool>,
}
async fn object(
    State(store): State<Objects>,
    method: Method,
    path: Uri,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    match method {
        Method::PUT => {
            store.writes.fetch_add(1, Ordering::SeqCst);
            if store.fail.load(Ordering::SeqCst) {
                return StatusCode::SERVICE_UNAVAILABLE.into_response();
            }
            assert_eq!(headers["content-type"], "image/png");
            assert!(headers.contains_key("authorization"));
            store
                .stored
                .lock()
                .unwrap()
                .insert(path.path().to_owned(), body);
            StatusCode::OK.into_response()
        }
        Method::GET => store
            .stored
            .lock()
            .unwrap()
            .get(path.path())
            .cloned()
            .map_or_else(
                || StatusCode::NOT_FOUND.into_response(),
                IntoResponse::into_response,
            ),
        _ => StatusCode::METHOD_NOT_ALLOWED.into_response(),
    }
}
fn generation(format: Option<&str>) -> Request<Body> {
    let mut json = json!({"model":"image","prompt":"cloud","size":"32x32"});
    if let Some(format) = format {
        json["response_format"] = format.into();
    }
    Request::builder()
        .method("POST")
        .uri("/v1/images/generations")
        .header("content-type", "application/json")
        .body(Body::from(json.to_string()))
        .unwrap()
}
fn edit(raw: &[u8], format: Option<&str>) -> Request<Body> {
    let mut bytes = vec![];
    for (key, value) in [
        ("model", Some("image")),
        ("size", Some("32x32")),
        ("prompt", Some("sun")),
        ("response_format", format),
    ] {
        if let Some(value) = value {
            bytes.extend_from_slice(
                format!(
                    "--img\r\nContent-Disposition: form-data; name=\"{key}\"\r\n\r\n{value}\r\n"
                )
                .as_bytes(),
            );
        }
    }
    bytes.extend_from_slice(b"--img\r\nContent-Disposition: form-data; name=\"image\"; filename=\"reference.png\"\r\nContent-Type: image/png\r\n\r\n");
    bytes.extend_from_slice(raw);
    bytes.extend_from_slice(b"\r\n--img--\r\n");
    Request::builder()
        .method("POST")
        .uri("/v1/images/edits")
        .header("content-type", "multipart/form-data; boundary=img")
        .body(Body::from(bytes))
        .unwrap()
}
async fn submit(router: &Router, request: Request<Body>, status: StatusCode) -> Value {
    let response = router.clone().oneshot(request).await.unwrap();
    let actual = response.status();
    let raw = to_bytes(response.into_body(), 128 * 1024).await.unwrap();
    let value: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(actual, status, "{value}");
    value
}
fn check_png(bytes: &[u8]) {
    let mut decoder = png::Decoder::new(Cursor::new(bytes)).read_info().unwrap();
    let mut pixels = vec![0; decoder.output_buffer_size().unwrap()];
    let info = decoder.next_frame(&mut pixels).unwrap();
    assert_eq!(
        (info.width, info.height, info.color_type),
        (32, 32, png::ColorType::Rgba)
    );
}

#[tokio::test]
async fn generations_and_edits_publish_png_and_refund_failed_uploads() {
    let objects = Objects::default();
    let endpoint = crate::axum_server::media_url::tests::serve(
        Router::new()
            .fallback(any(object))
            .with_state(objects.clone()),
    )
    .await;
    let storage = S3ObjectStore::new(&S3StorageConfig {
        endpoint: endpoint.to_string(),
        bucket: "generated".into(),
        prefix: "acceptance".into(),
        access_key_id: "test-client".into(),
        secret_access_key: "test-signing-secret".into(),
        ..Default::default()
    })
    .unwrap();
    let host = HostMemoryAccount::new(
        HostMemoryLimits::new(
            8 << 20,
            HostMemoryClassLimits {
                input_preprocess_bytes: 2 << 20,
                output_bytes: 4 << 20,
                transfer_staging_bytes: 2 << 20,
                weight_backing_bytes: 0,
            },
        )
        .unwrap(),
    );
    let calls = Arc::new(AtomicUsize::new(0));
    let service = ImageService::new(
        decoupled_output::Decoder::new(host.clone(), calls.clone()),
        ImageServiceConfig {
            batching: ferrum_types::ImageBatchPolicy::Auto,
            maximum_pending: 2,
            maximum_pending_bytes: 128 * 1024,
            maximum_prompt_bytes: 256,
            max_num_seqs: 1,
            request_batch_max_wait_ms: 0,
        },
    )
    .unwrap();
    let mut config = config();
    config.default_width = 32;
    config.default_height = 32;
    let images = ImageHttpService::new("image", service, config).unwrap();
    let router = |service| {
        crate::axum_server::AxumServer::from_state(AppState::default().with_images(service))
            .build_router()
            .unwrap()
    };
    let plain = router(images.clone());
    submit(&plain, generation(Some("url")), StatusCode::BAD_REQUEST).await;
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    let enabled = images.clone().with_s3(storage).unwrap();
    let http = router(enabled);
    let cold = host.usage().unwrap().committed_bytes();
    let first = submit(&http, generation(None), StatusCode::OK).await;
    let image = &first["data"][0];
    assert!(image.get("b64_json").is_none());
    let fetched = reqwest::get(image["url"].as_str().unwrap())
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .bytes()
        .await
        .unwrap();
    check_png(&fetched);
    let edited = submit(&http, edit(&fetched, None), StatusCode::OK).await;
    assert!(edited["data"][0].get("b64_json").is_none());
    let edited_png = reqwest::get(edited["data"][0]["url"].as_str().unwrap())
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .bytes()
        .await
        .unwrap();
    check_png(&edited_png);
    assert_eq!(objects.stored.lock().unwrap().len(), 2);
    for request in [
        generation(Some("b64_json")),
        edit(&fetched, Some("b64_json")),
    ] {
        let reply = submit(&http, request, StatusCode::OK).await;
        assert!(reply["data"][0].get("url").is_none());
        let raw = base64::engine::general_purpose::STANDARD
            .decode(reply["data"][0]["b64_json"].as_str().unwrap())
            .unwrap();
        check_png(&raw);
    }
    assert_eq!(objects.writes.load(Ordering::SeqCst), 2);
    submit(&plain, edit(&fetched, Some("url")), StatusCode::BAD_REQUEST).await;
    let baseline = host.usage().unwrap();
    objects.fail.store(true, Ordering::SeqCst);
    for request in [generation(Some("url")), edit(&fetched, None)] {
        let error = submit(&http, request, StatusCode::SERVICE_UNAVAILABLE).await;
        assert!(error.get("error").is_some());
        assert!(error.get("data").is_none());
        let usage = images.output_usage();
        assert_eq!(usage.sessions, 0);
        assert_eq!(usage.encoded_bytes, 0);
        assert_eq!(host.usage().unwrap(), baseline);
    }
    objects.fail.store(false, Ordering::SeqCst);
    assert!(submit(&http, generation(None), StatusCode::OK).await["data"][0]["url"].is_string());
    images.shutdown().await.unwrap();
    assert_eq!(host.usage().unwrap().committed_bytes(), cold);
}
