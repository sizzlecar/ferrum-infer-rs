use super::*;
use ferrum_engine::video_generation::VideoFrameRate;
use std::time::Duration;

fn png() -> Vec<u8> {
    let mut bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut bytes, 2, 2);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().unwrap();
        writer
            .write_image_data(&[255, 0, 0, 0, 255, 0, 0, 0, 255, 127, 128, 129])
            .unwrap();
    }
    bytes
}
fn wire(image: &[u8]) -> serde_json::Value {
    serde_json::json!({"model":"video","prompt":"A quiet lake","seed":42,"width":832,"height":480,"num_frames":124,"fps":24,"image_reference":[{"image_url":format!("data:image/png;base64,{}",STANDARD.encode(image))}]})
}

fn still_image(format: image::ImageFormat) -> Vec<u8> {
    let pixels = image::RgbImage::from_pixel(3, 2, image::Rgb([42, 106, 187]));
    let mut bytes = std::io::Cursor::new(Vec::new());
    pixels.write_to(&mut bytes, format).unwrap();
    bytes.into_inner()
}

#[test]
fn jpeg_and_webp_data_urls_reach_video_preparation_with_original_bytes() {
    let config = super::super::tests::config();
    let host = super::super::tests::host();
    for (format, mime) in [
        (image::ImageFormat::Jpeg, "image/jpeg"),
        (image::ImageFormat::WebP, "image/webp"),
    ] {
        let bytes = still_image(format);
        let mut value = wire(&[]);
        value["image_reference"][0]["image_url"] =
            serde_json::Value::String(format!("data:{mime};base64,{}", STANDARD.encode(&bytes)));
        let request = parse_value(value, &host, &config).unwrap();
        assert_eq!(request.references[0].bytes().bytes(), bytes);
    }
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}
fn parse_value(
    value: serde_json::Value,
    host: &HostMemoryAccount,
    config: &VideoHttpConfig,
) -> Result<VideoGenerationRequest, ServerError> {
    parse_wire_bytes(&serde_json::to_vec(&value).unwrap(), host, config)
}
fn parse_wire_bytes(
    value: &[u8],
    host: &HostMemoryAccount,
    config: &VideoHttpConfig,
) -> Result<VideoGenerationRequest, ServerError> {
    let (signal, closing) = tokio::sync::watch::channel(false);
    let ingress = admitted_upload(
        host,
        &Arc::new(tokio::sync::Semaphore::new(1)),
        closing,
        config.clone(),
    );
    let request = Request::builder()
        .header("content-type", "application/json")
        .body(axum::body::Body::from(value.to_vec()))
        .unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let answer = runtime
        .block_on(ingress.read(request))
        .map(|(input, _)| input);
    drop(signal);
    answer
}

fn wave(samples: &[f32]) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend(b"RIFF");
    b.extend((36 + samples.len() as u32 * 4).to_le_bytes());
    b.extend(b"WAVEfmt ");
    b.extend(16u32.to_le_bytes());
    b.extend(3u16.to_le_bytes());
    b.extend(1u16.to_le_bytes());
    b.extend(32000u32.to_le_bytes());
    b.extend(128000u32.to_le_bytes());
    b.extend(4u16.to_le_bytes());
    b.extend(32u16.to_le_bytes());
    b.extend(b"data");
    b.extend((samples.len() as u32 * 4).to_le_bytes());
    for sample in samples {
        b.extend(sample.to_le_bytes());
    }
    b
}

#[test]
fn motion_control_requires_family_support_and_keeps_the_anchor_separate() {
    let host = super::super::tests::host();
    let mut config = super::super::tests::config();
    let png = png();
    let mut input = wire(&png);
    input["motion_control"] = serde_json::json!({"video_frame_offset": 24,
        "continue_motion": format!("data:image/png;base64,{}", STANDARD.encode(&png))});
    let error = parse_value(input.clone(), &host, &config).unwrap_err();
    assert_eq!(
        axum::response::IntoResponse::into_response(error).status(),
        axum::http::StatusCode::BAD_REQUEST
    );
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    config.supports_motion_control = true;
    let escaped = serde_json::to_string(&input)
        .unwrap()
        .replace("image/png", r"image\/png");
    let request = parse_wire_bytes(escaped.as_bytes(), &host, &config).unwrap();
    assert_eq!(request.references.len(), 1);
    let motion = request.motion_control.unwrap();
    assert_eq!(motion.video_frame_offset, 24);
    assert_eq!(motion.continue_motion.unwrap().bytes(), png);
}

#[test]
fn mixed_media_preserves_order_and_rejects_ambiguous_or_invalid_audio_before_queueing() {
    let host = super::super::tests::host();
    let config = super::super::tests::config();
    let image = png();
    let sound = wave(&[0., -0.25, 0.75]);
    let mut value = wire(&image);
    value.as_object_mut().unwrap().remove("image_reference");
    value["references"] = serde_json::json!([
        {"type":"audio","data_url":format!("data:audio/wav;base64,{}", STANDARD.encode(&sound))},
        {"type":"image","data_url":format!("data:image/png;base64,{}", STANDARD.encode(&image))}
    ]);
    let request = parse_value(value.clone(), &host, &config).unwrap();
    assert_eq!(
        request
            .references
            .iter()
            .map(VideoReference::kind)
            .collect::<Vec<_>>(),
        [VideoReferenceKind::Audio, VideoReferenceKind::Image]
    );
    assert_eq!(request.references[0].bytes().bytes(), sound);
    assert_eq!(request.references[1].bytes().bytes(), image);
    drop(request);
    let mut ambiguous = value.clone();
    ambiguous["image_reference"] = wire(&image)["image_reference"].clone();
    assert!(parse_value(ambiguous, &host, &config).is_err());
    let mut only_audio = value.clone();
    only_audio["references"].as_array_mut().unwrap().pop();
    assert!(parse_value(only_audio, &host, &config).is_err());
    for bad in [wave(&[f32::NAN]), vec![0; 64], image] {
        let mut invalid = value.clone();
        invalid["references"][0]["data_url"] =
            serde_json::json!(format!("data:audio/wav;base64,{}", STANDARD.encode(bad)));
        assert!(parse_value(invalid, &host, &config).is_err());
    }
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}
#[test]
fn png_data_url_keeps_original_admitted_owner_and_exact_video_fields() {
    let host = super::super::tests::host();
    let config = super::super::tests::config();
    let png = png();
    let request = parse_value(wire(&png), &host, &config).unwrap();
    assert_eq!(request.parameters.seed, 42);
    assert_eq!(request.parameters.num_frames, 124);
    assert_eq!(
        request.parameters.frame_rate,
        VideoFrameRate {
            numerator: 24,
            denominator: 1
        }
    );
    assert_eq!(request.references[0].bytes().bytes(), png);
    assert!(host.owns(request.references[0].bytes()));
    assert_eq!(
        host.usage().unwrap().allocated_bytes(),
        request.references[0].bytes().backing_bytes()
    );
    drop(request);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[test]
fn video_transport_preserves_typed_bytes_order_and_declared_capacity() {
    let host = super::super::tests::host();
    let mut config = super::super::tests::config();
    config.references.maximum_videos = 1;
    config.references.maximum_total = 3;
    let image = png();
    // Container validity belongs to the worker's codec. This test exercises the
    // wire boundary and exact original payload ownership, not video decoding.
    let container = b"opaque container bytes for the codec";
    let mut value = wire(&image);
    value.as_object_mut().unwrap().remove("image_reference");
    value["references"] = serde_json::json!([
        {"type":"video","data_url":format!("data:video/mp4;base64,{}", STANDARD.encode(container))},
        {"type":"image","data_url":format!("data:image/png;base64,{}", STANDARD.encode(image))}
    ]);
    let request = parse_value(value.clone(), &host, &config).unwrap();
    assert_eq!(request.references[0].kind(), VideoReferenceKind::Video);
    assert_eq!(request.references[0].bytes().bytes(), container);
    assert!(host.owns(request.references[0].bytes()));
    assert_eq!(request.references[1].kind(), VideoReferenceKind::Image);
    drop(request);
    for invalid in [
        "file:///unavailable/video.mp4".to_owned(),
        format!("data:audio/wav;base64,{}", STANDARD.encode(container)),
        format!("data:video/mp4;base64,{}", STANDARD.encode(vec![0; 4097])),
    ] {
        let mut bad = value.clone();
        bad["references"][0]["data_url"] = invalid.into();
        assert!(parse_value(bad, &host, &config).is_err());
    }
    config.references.maximum_videos = 0;
    assert!(parse_value(value, &host, &config).is_err());
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}
#[test]
fn corrupt_oversized_remote_and_unknown_inputs_fail_without_retained_payload() {
    let host = super::super::tests::host();
    let config = super::super::tests::config();
    let mut corrupt = png();
    let n = corrupt.len();
    corrupt[n - 1] ^= 1;
    assert!(parse_value(wire(&corrupt), &host, &config).is_err());
    let mut value = wire(&png());
    value["image_reference"][0]["image_url"] = serde_json::json!("http://127.0.0.1/image.png");
    assert!(parse_value(value, &host, &config).is_err());
    let mut value = wire(&png());
    value["unimplemented_control"] = serde_json::json!(true);
    assert!(parse_value(value, &host, &config).is_err());
    let mut value = wire(&png());
    value["prompt"] = serde_json::json!("x".repeat(config.maximum_prompt_bytes + 1));
    assert!(parse_value(value, &host, &config).is_err());
    let mut bounded = config;
    bounded.image_limits = ImageInputLimits::new(4096, 1, 1, 1, 16 * 1024).unwrap();
    assert!(parse_value(wire(&png()), &host, &bounded).is_err());
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[tokio::test]
async fn chunked_body_enforces_limit_and_shutdown_releases_partial_ingress() {
    use axum::body::{Body, Bytes};
    let host = super::super::tests::host();
    let (signal, closing) = tokio::sync::watch::channel(false);
    let chunks = futures::stream::iter([
        Ok::<_, std::io::Error>(Bytes::from_static(b"12345")),
        Ok(Bytes::from_static(b"6789")),
    ]);
    let request = Request::builder()
        .header("content-type", "application/json")
        .body(Body::from_stream(chunks))
        .unwrap();
    assert!(read_body(
        request,
        &host,
        8,
        Duration::from_secs(30),
        Duration::from_secs(300),
        closing
    )
    .await
    .is_err());
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(1);
    tx.send(Ok(Bytes::from_static(b"{\"prompt\":")))
        .await
        .unwrap();
    let request = Request::builder()
        .header("content-type", "application/json")
        .body(Body::from_stream(
            tokio_stream::wrappers::ReceiverStream::new(rx),
        ))
        .unwrap();
    let read = read_body(
        request,
        &host,
        1024,
        Duration::from_secs(30),
        Duration::from_secs(300),
        signal.subscribe(),
    );
    tokio::pin!(read);
    assert!(futures::poll!(&mut read).is_pending());
    assert!(host.usage().unwrap().committed_bytes() > 0);
    signal.send_replace(true);
    assert!(read.await.is_err());
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

fn admitted_upload(
    host: &HostMemoryAccount,
    slots: &Arc<tokio::sync::Semaphore>,
    closing: tokio::sync::watch::Receiver<bool>,
    config: VideoHttpConfig,
) -> Ingress {
    Ingress {
        host: host.clone(),
        media_urls: Default::default(),
        config,
        model: Arc::from("video"),
        slot: Arc::new(slots.clone().try_acquire_owned().unwrap()),
        closing,
    }
}

#[tokio::test(start_paused = true)]
async fn stalled_upload_returns_408_and_releases_admission_and_host_memory() {
    use axum::body::{Body, Bytes};
    let host = super::super::tests::host();
    let slots = Arc::new(tokio::sync::Semaphore::new(1));
    let (_signal, closing) = tokio::sync::watch::channel(false);
    let config = super::super::tests::config();
    let idle = config.upload_idle_timeout;
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(1);
    tx.send(Ok(Bytes::from_static(b"{\"prompt\":")))
        .await
        .unwrap();
    let request = Request::builder()
        .header("content-type", "application/json")
        .body(Body::from_stream(
            tokio_stream::wrappers::ReceiverStream::new(rx),
        ))
        .unwrap();
    let ingress = admitted_upload(&host, &slots, closing, config);
    let mut read = Box::pin(ingress.read(request));
    assert!(futures::poll!(&mut read).is_pending());
    assert_eq!(slots.available_permits(), 0);
    assert!(host.usage().unwrap().committed_bytes() > 0);
    tokio::time::advance(idle).await;
    let error = read.await.err().expect("stalled upload must time out");
    assert_eq!(error.into_response().status(), StatusCode::REQUEST_TIMEOUT);
    assert_eq!(slots.available_permits(), 1);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    assert!(tx.is_closed());
}

#[tokio::test(start_paused = true)]
async fn progressing_upload_still_obeys_total_deadline() {
    use axum::body::{Body, Bytes};
    let host = super::super::tests::host();
    let slots = Arc::new(tokio::sync::Semaphore::new(1));
    let (_signal, closing) = tokio::sync::watch::channel(false);
    let mut config = super::super::tests::config();
    config.upload_idle_timeout = Duration::from_secs(3);
    config.upload_timeout = Duration::from_secs(5);
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(1);
    let request = Request::builder()
        .header("content-type", "application/json")
        .body(Body::from_stream(
            tokio_stream::wrappers::ReceiverStream::new(rx),
        ))
        .unwrap();
    let mut read = Box::pin(admitted_upload(&host, &slots, closing, config).read(request));
    assert!(futures::poll!(&mut read).is_pending());
    for _ in 0..2 {
        tokio::time::advance(Duration::from_secs(2)).await;
        tx.send(Ok(Bytes::from_static(b" "))).await.unwrap();
        assert!(futures::poll!(&mut read).is_pending());
    }
    tokio::time::advance(Duration::from_secs(1)).await;
    let error = read
        .await
        .err()
        .expect("active upload must obey total deadline");
    assert_eq!(error.into_response().status(), StatusCode::REQUEST_TIMEOUT);
    assert_eq!(slots.available_permits(), 1);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[tokio::test(start_paused = true)]
async fn cancelling_partial_upload_releases_its_original_reservations() {
    use axum::body::{Body, Bytes};
    let host = super::super::tests::host();
    let slots = Arc::new(tokio::sync::Semaphore::new(1));
    let (_signal, closing) = tokio::sync::watch::channel(false);
    let chunks = futures::stream::once(async { Ok::<_, std::io::Error>(Bytes::from_static(b"{")) })
        .chain(futures::stream::pending());
    let request = Request::builder()
        .header("content-type", "application/json")
        .body(Body::from_stream(chunks))
        .unwrap();
    let mut read = Box::pin(
        admitted_upload(&host, &slots, closing, super::super::tests::config()).read(request),
    );
    assert!(futures::poll!(&mut read).is_pending());
    assert_eq!(slots.available_permits(), 0);
    assert!(host.usage().unwrap().committed_bytes() > 0);
    drop(read);
    assert_eq!(slots.available_permits(), 1);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[tokio::test(start_paused = true)]
async fn only_nonempty_data_extends_the_upload_idle_deadline() {
    use axum::body::{Body, Bytes};
    let host = super::super::tests::host();
    let (_signal, closing) = tokio::sync::watch::channel(false);
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(1);
    let request = Request::builder()
        .header("content-type", "application/json")
        .body(Body::from_stream(
            tokio_stream::wrappers::ReceiverStream::new(rx),
        ))
        .unwrap();
    let mut read = Box::pin(read_body(
        request,
        &host,
        1024,
        Duration::from_secs(3),
        Duration::from_secs(30),
        closing,
    ));
    assert!(futures::poll!(&mut read).is_pending());
    tokio::time::advance(Duration::from_secs(2)).await;
    tx.send(Ok(Bytes::from_static(b"{"))).await.unwrap();
    assert!(futures::poll!(&mut read).is_pending());
    // Past the original deadline, real progress has kept the upload alive.
    tokio::time::advance(Duration::from_secs(2)).await;
    tx.send(Ok(Bytes::new())).await.unwrap();
    assert!(futures::poll!(&mut read).is_pending());
    tokio::time::advance(Duration::from_secs(1)).await;
    let error = read
        .await
        .err()
        .expect("empty chunks must not extend the idle deadline");
    assert_eq!(error.into_response().status(), StatusCode::REQUEST_TIMEOUT);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[tokio::test(start_paused = true)]
async fn complete_upload_preserves_original_slot_until_job_submission() {
    use axum::body::Body;
    let host = super::super::tests::host();
    let slots = Arc::new(tokio::sync::Semaphore::new(1));
    let (_signal, closing) = tokio::sync::watch::channel(false);
    let request = Request::builder()
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_vec(&wire(&png())).unwrap()))
        .unwrap();
    let (input, slot) = admitted_upload(&host, &slots, closing, super::super::tests::config())
        .read(request)
        .await
        .unwrap();
    assert_eq!(slots.available_permits(), 0);
    assert_eq!(input.parameters.seed, 42);
    assert!(host.usage().unwrap().committed_bytes() > 0);
    drop((input, slot));
    assert_eq!(slots.available_permits(), 1);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[test]
fn completed_upload_keeps_blocking_validation_owned_after_timeout_and_cancellation() {
    use axum::body::Body;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .start_paused(true)
        .max_blocking_threads(1)
        .build()
        .unwrap();
    runtime.block_on(async {
        let (release, blocked) = std::sync::mpsc::channel();
        let (started, waiting) = tokio::sync::oneshot::channel();
        let blocker = tokio::task::spawn_blocking(move || {
            started.send(()).unwrap();
            let _ = blocked.recv();
        });
        waiting.await.unwrap();
        let host = super::super::tests::host();
        let slots = Arc::new(tokio::sync::Semaphore::new(1));
        let (_signal, closing) = tokio::sync::watch::channel(false);
        let config = super::super::tests::config();
        let timeout = config.upload_timeout;
        let request = Request::builder()
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(&wire(&png())).unwrap()))
            .unwrap();
        let mut read = Box::pin(admitted_upload(&host, &slots, closing, config).read(request));
        assert!(futures::poll!(&mut read).is_pending());
        assert_eq!(slots.available_permits(), 0);
        assert!(host.usage().unwrap().committed_bytes() > 0);
        tokio::time::advance(timeout + Duration::from_secs(1)).await;
        // The body is complete: its deadline cannot cancel queued validation.
        assert!(futures::poll!(&mut read).is_pending());
        drop(read);
        assert_eq!(slots.available_permits(), 0);
        assert!(host.usage().unwrap().committed_bytes() > 0);
        release.send(()).unwrap();
        blocker.await.unwrap();
        // With one blocking thread, this barrier runs after the queued parser.
        tokio::task::spawn_blocking(|| ()).await.unwrap();
        assert_eq!(slots.available_permits(), 1);
        assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    });
}

#[tokio::test]
async fn remote_image_and_video_follow_order_validate_png_and_release_the_job_slot() {
    use axum::{routing::get, Router};
    let png = png();
    let bytes = png.clone();
    let media = super::super::super::media_url::tests::serve(
        Router::new()
            .route(
                "/refs/img",
                get(move || {
                    let bytes = bytes.clone();
                    async move { bytes }
                }),
            )
            .route(
                "/refs/mp4",
                get(|| async { b"encoded video container".as_slice() }),
            ),
    )
    .await;
    let host = super::super::tests::host();
    let mut config = super::super::tests::config();
    config.references.maximum_videos = 1;
    config.references.maximum_total = 3;
    let (signal, closing) = tokio::sync::watch::channel(false);
    let slots = Arc::new(tokio::sync::Semaphore::new(1));
    let mut ingress = admitted_upload(&host, &slots, closing, config);
    ingress.media_urls = media_url::MediaUrlPolicy::default()
        .with_trusted_endpoint(&media.join("refs").unwrap())
        .unwrap();
    let mut wire = wire(&png);
    wire.as_object_mut().unwrap().remove("image_reference");
    wire["references"] = serde_json::json!([{"type":"video","url":media.join("refs/mp4").unwrap().as_str()},{"type":"image","data_url":media.join("refs/img").unwrap().as_str()}]);
    let read = |ingress: Ingress, v: &serde_json::Value| {
        ingress.read(
            Request::builder()
                .header("content-type", "application/json")
                .body(axum::body::Body::from(v.to_string()))
                .unwrap(),
        )
    };
    let (job, slot) = read(ingress.clone(), &wire).await.unwrap();
    assert_eq!(
        job.references[0].bytes().bytes(),
        b"encoded video container"
    );
    assert_eq!(job.references[1].bytes().bytes(), png);
    assert!(job.references.iter().all(|r| host.owns(r.bytes())));
    drop((job, slot));
    wire["references"][1]["data_url"] = media.join("refs/mp4").unwrap().as_str().into();
    assert!(read(ingress, &wire).await.is_err());
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    assert_eq!(slots.available_permits(), 1);
    drop(signal);
}

#[tokio::test]
async fn shutdown_interrupts_an_inflight_remote_reference_and_refunds_admission() {
    use axum::{routing::get, Router};
    let gate = Arc::new(tokio::sync::Notify::new());
    let reached = gate.clone();
    let endpoint = super::super::super::media_url::tests::serve(Router::new().route(
        "/waiting",
        get(move || {
            let reached = reached.clone();
            async move {
                reached.notify_one();
                std::future::pending::<String>().await
            }
        }),
    ))
    .await;
    let (tx, rx) = tokio::sync::watch::channel(false);
    let host = super::super::tests::host();
    let slots = Arc::new(tokio::sync::Semaphore::new(1));
    let mut ingress = admitted_upload(&host, &slots, rx, super::super::tests::config());
    ingress.media_urls = media_url::MediaUrlPolicy::default()
        .with_trusted_endpoint(&endpoint)
        .unwrap();
    let mut value = wire(&png());
    value["image_reference"][0]["image_url"] = endpoint.join("waiting").unwrap().as_str().into();
    let request = Request::builder()
        .header("content-type", "application/json")
        .body(axum::body::Body::from(value.to_string()))
        .unwrap();
    let pending = tokio::spawn(ingress.read(request));
    tokio::time::timeout(Duration::from_secs(3), gate.notified())
        .await
        .unwrap();
    tx.send(true).unwrap();
    assert!(matches!(
        pending.await.unwrap(),
        Err(ServerError::ServiceUnavailable(_))
    ));
    assert_eq!(slots.available_permits(), 1);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[tokio::test]
async fn cumulative_remote_media_bytes_share_the_ingress_request_limit() {
    use axum::{routing::get, Router};
    let mut endpoint = super::super::super::media_url::tests::serve(
        Router::new().route("/clip", get(|| async { vec![3u8; 900] })),
    )
    .await;
    endpoint.set_host(Some("localhost")).unwrap();
    let host = super::super::tests::host();
    let slots = Arc::new(tokio::sync::Semaphore::new(1));
    let (signal, rx) = tokio::sync::watch::channel(false);
    let mut config = super::super::tests::config();
    config.maximum_body_bytes = 1500;
    config.references.maximum_videos = 2;
    config.references.maximum_total = 2;
    let mut ingress = admitted_upload(&host, &slots, rx, config);
    ingress.media_urls = media_url::MediaUrlPolicy::default()
        .with_trusted_endpoint(&endpoint)
        .unwrap();
    let mut value = wire(&png());
    value.as_object_mut().unwrap().remove("image_reference");
    let url = endpoint.join("clip").unwrap();
    value["references"] = serde_json::json!([{"type":"video","url":url.as_str()},{"type":"video","url":url.as_str()}]);
    let request = Request::builder()
        .header("content-type", "application/json")
        .body(axum::body::Body::from(value.to_string()))
        .unwrap();
    let error = ingress.read(request).await.unwrap_err();
    assert!(
        matches!(error,ServerError::InvalidRequest{message,..} if message.contains("size exceeds"))
    );
    assert_eq!(slots.available_permits(), 1);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    drop(signal);
}

#[path = "multipart_tests.rs"]
mod multipart;
#[tokio::test]
async fn multipart_reference_recovers_after_service_unavailable_and_preserves_input_bytes() {
    use axum::{http::StatusCode, routing::get, Router};
    use std::sync::atomic::{AtomicUsize, Ordering};

    let attempts = Arc::new(AtomicUsize::new(0));
    let origin_attempts = attempts.clone();
    let jpeg = still_image(image::ImageFormat::Jpeg);
    let bytes = jpeg.clone();
    let endpoint = media_url::tests::serve(Router::new().route(
        "/reference",
        get(move || {
            let bytes = bytes.clone();
            let attempt = origin_attempts.fetch_add(1, Ordering::Relaxed);
            async move {
                if attempt == 0 {
                    (StatusCode::SERVICE_UNAVAILABLE, Vec::new())
                } else {
                    (StatusCode::OK, bytes)
                }
            }
        }),
    ))
    .await;
    let (signal, closing) = tokio::sync::watch::channel(false);
    let host = super::super::tests::host();
    let slots = Arc::new(tokio::sync::Semaphore::new(1));
    let mut ingress = admitted_upload(&host, &slots, closing, super::super::tests::config());
    ingress.media_urls = media_url::MediaUrlPolicy::default()
        .with_trusted_endpoint(&endpoint)
        .unwrap();
    let request = sdk_image_form(&endpoint.join("reference").unwrap());
    let (job, slot) = ingress.read(request).await.unwrap();
    assert_eq!(attempts.load(Ordering::Relaxed), 2);
    assert_eq!(job.parameters.seed, 17);
    assert_eq!(job.references[0].bytes().bytes(), jpeg);
    assert!(host.owns(job.references[0].bytes()));
    drop((job, slot, signal));
    assert_eq!(slots.available_permits(), 1);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

fn sdk_image_form(url: &reqwest::Url) -> Request<axum::body::Body> {
    let mut body = Vec::new();
    for (field, value) in [
        ("model", "video"),
        ("prompt", "lake"),
        ("size", "32x24"),
        ("seconds", "1"),
        ("input_reference[image_url]", url.as_str()),
        ("seed", "17"),
    ] {
        body.extend_from_slice(
            format!(
                "--wire-123\r\nContent-Disposition: form-data; name=\"{field}\"\r\n\r\n{value}\r\n"
            )
            .as_bytes(),
        );
    }
    body.extend_from_slice(b"--wire-123--\r\n");
    Request::post("/v1/videos")
        .header("content-type", "multipart/form-data; boundary=\"wire-123\"")
        .body(axum::body::Body::from(body))
        .unwrap()
}

mod parallel_download;
mod queued_download;
