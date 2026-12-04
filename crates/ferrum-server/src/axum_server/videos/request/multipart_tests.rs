use super::*;
use axum::{body::Body, http::Request};
use ferrum_engine::video_generation::{VideoAudioPolicy, VideoDurationGeometry};

fn form(fields: &[(&str, Option<&str>, &[u8])]) -> Request<Body> {
    use std::io::Write;
    let mut body = Vec::new();
    for (key, filename, data) in fields {
        write!(
            body,
            "--video-test\r\nContent-Disposition: form-data; name=\"{key}\""
        )
        .unwrap();
        if let Some(name) = filename {
            write!(body, "; filename=\"{name}\"").unwrap();
        }
        body.extend_from_slice(b"\r\n\r\n");
        body.extend_from_slice(data);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(b"--video-test--\r\n");
    Request::post("/v1/videos")
        .header("content-type", "multipart/form-data; boundary=video-test")
        .body(Body::from(body))
        .unwrap()
}

#[tokio::test]
async fn sdk_files_geometry_and_nested_motion_controls_use_the_admitted_ingress() {
    let host = super::super::super::tests::host();
    let slots = Arc::new(tokio::sync::Semaphore::new(1));
    let (_signals, closed) = tokio::sync::watch::channel(false);
    let mut config = super::super::super::tests::config();
    config.geometry_defaults.duration = VideoDurationGeometry::InclusiveEndpoints;
    config.supports_motion_control = true;
    config.references.minimum_visual = 2;
    config.references.maximum_videos = 1;
    config.references.maximum_images = 1;
    config.references.maximum_total = 2;
    let pose_prompt = "街舞\nRaise both arms.";
    config.maximum_prompt_bytes = pose_prompt.len();
    let image = still_image(image::ImageFormat::WebP);
    let mut anchor = Vec::new();
    let mut encoder = png::Encoder::new(&mut anchor, 1, 1);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder
        .write_header()
        .unwrap()
        .write_image_data(&[87, 128, 27])
        .unwrap();
    let anchor_url = format!("data:image/png;base64,{}", STANDARD.encode(&anchor));
    let input = form(&[
        ("motion_control[pose_end_percent]", None, b"0.75"),
        ("driving_video", Some("drive.mp4"), b"movie\0\x01\r\n"),
        ("seconds", None, b"5"),
        (
            "motion_control[continue_motion]",
            None,
            anchor_url.as_bytes(),
        ),
        ("motion_control[pose_strength]", None, b"0.5"),
        ("prompt", None, b"Move with the dancer"),
        ("motion_control[pose_prompt]", None, pose_prompt.as_bytes()),
        ("model", None, b"video"),
        ("motion_control[video_frame_offset]", None, b"72"),
        ("motion_control[reference_image_strength]", None, b"1.25"),
        ("size", None, b"1024x576"),
        ("seed", None, b"1102"),
        ("input_reference", Some("reference.webp"), &image),
        ("motion_control[audio_policy]", None, b"none"),
        ("motion_control[pose_start_percent]", None, b"0.25"),
    ]);
    let ingress = admitted_upload(&host, &slots, closed, config);
    let (video, slot) = ingress.read(input).await.unwrap();
    assert_eq!(
        (
            video.parameters.width,
            video.parameters.height,
            video.parameters.num_frames,
            video.parameters.seed
        ),
        (1024, 576, 121, 1102)
    );
    assert_eq!(video.parameters.prompt, "Move with the dancer");
    let motion = video.motion_control.as_ref().unwrap();
    assert_eq!(motion.pose_prompt.as_deref(), Some(pose_prompt));
    assert_eq!(motion.pose_strength, Some(0.5));
    assert_eq!(motion.reference_image_strength, Some(1.25));
    assert_eq!(motion.pose_start_percent, Some(0.25));
    assert_eq!(motion.pose_end_percent, Some(0.75));
    assert_eq!(motion.video_frame_offset, 72);
    assert_eq!(motion.audio_policy, Some(VideoAudioPolicy::None));
    let stored_anchor = motion.continue_motion.as_ref().unwrap();
    assert_eq!(stored_anchor.bytes(), anchor);
    assert!(host.owns(stored_anchor));
    assert_eq!(video.references.len(), 2);
    assert_eq!(video.references[0].bytes().bytes(), image.as_slice());
    assert_eq!(video.references[1].bytes().bytes(), b"movie\0\x01\r\n");
    assert!(host.owns(video.references[0].bytes()));
    drop((video, slot));
    assert_eq!(slots.available_permits(), 1);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[tokio::test]
async fn sdk_downloads_continuation_anchor_separately_from_reference_image() {
    use axum::{routing::get, Router};
    let image = png();
    let anchor_bytes = image.clone();
    let endpoint = media_url::tests::serve(Router::new().route(
        "/anchor.png",
        get(move || {
            let bytes = anchor_bytes.clone();
            async move { bytes }
        }),
    ))
    .await;
    let url = endpoint.join("anchor.png").unwrap();
    let (_signal, closing) = tokio::sync::watch::channel(false);
    let host = super::super::super::tests::host();
    let slots = Arc::new(tokio::sync::Semaphore::new(1));
    let mut config = super::super::super::tests::config();
    config.references.maximum_total = 1;
    config.supports_motion_control = true;
    let mut ingress = admitted_upload(&host, &slots, closing, config);
    ingress.media_urls = media_url::MediaUrlPolicy::default()
        .with_trusted_endpoint(&endpoint)
        .unwrap();
    let request = form(&[
        ("motion_control[audio_policy]", None, b"passthrough_driving"),
        ("motion_control[pose_prompt]", None, b" \n"),
        ("prompt", None, b"move"),
        (
            "motion_control[continue_motion]",
            None,
            url.as_str().as_bytes(),
        ),
        ("input_reference", Some("image.png"), &image),
    ]);
    let (video, slot) = ingress.read(request).await.unwrap();
    assert_eq!(video.references.len(), 1);
    let motion = video.motion_control.unwrap();
    assert_eq!(motion.pose_prompt.as_deref(), Some(" \n"));
    assert_eq!(
        motion.audio_policy,
        Some(VideoAudioPolicy::PassthroughDriving)
    );
    let anchor = motion.continue_motion.unwrap();
    assert_eq!(anchor.bytes(), image);
    assert!(host.owns(&anchor));
    drop((anchor, video.references, slot));
    assert_eq!(slots.available_permits(), 1);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[tokio::test]
async fn sdk_rejects_unsupported_duplicate_and_invalid_motion_controls() {
    use axum::response::IntoResponse;

    const POSE: &str = "motion_control[pose_prompt]";
    let host = super::super::super::tests::host();
    let slots = Arc::new(tokio::sync::Semaphore::new(1));
    let (signal, _) = tokio::sync::watch::channel(false);
    let image = png();
    let anchor = format!("data:image/png;base64,{}", STANDARD.encode(&image));
    let valid = (POSE, None, &b"nod"[..]);
    for (supported, controls) in [
        (false, vec![valid]),
        (
            false,
            vec![("motion_control[video_frame_offset]", None, b"1")],
        ),
        (true, vec![valid, valid]),
        (
            true,
            vec![
                ("motion_control[continue_motion]", None, anchor.as_bytes()),
                ("motion_control[continue_motion]", None, anchor.as_bytes()),
            ],
        ),
        (true, vec![(POSE, None, "双手".as_bytes())]),
        (true, vec![(POSE, None, b"\xff")]),
        (true, vec![(POSE, Some("pose.txt"), b"nod")]),
        (true, vec![("motion_control[pose_strength]", None, b"NaN")]),
        (
            true,
            vec![("motion_control[reference_image_strength]", None, b"inf")],
        ),
        (
            true,
            vec![("motion_control[pose_start_percent]", None, b"-0.2")],
        ),
        (
            true,
            vec![
                ("motion_control[pose_end_percent]", None, b"0.1"),
                ("motion_control[pose_start_percent]", None, b"0.8"),
            ],
        ),
        (
            true,
            vec![("motion_control[video_frame_offset]", None, b"-1")],
        ),
        (
            true,
            vec![("motion_control[audio_policy]", None, b"unknown")],
        ),
        (
            true,
            vec![(
                "motion_control[continue_motion]",
                None,
                b"data:image/png;base64,YQ==",
            )],
        ),
        (true, vec![("motion_control[other]", None, b"1")]),
    ] {
        let mut config = super::super::super::tests::config();
        config.supports_motion_control = supported;
        config.maximum_prompt_bytes = 4;
        let mut fields = vec![
            ("prompt", None, &b"main"[..]),
            ("input_reference", Some("image.png"), image.as_slice()),
        ];
        fields.extend(controls);
        let ingress = admitted_upload(&host, &slots, signal.subscribe(), config);
        let error = ingress.read(form(&fields)).await.unwrap_err();
        assert_eq!(
            error.into_response().status(),
            axum::http::StatusCode::BAD_REQUEST
        );
        assert_eq!(slots.available_permits(), 1);
        assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    }
}

#[tokio::test]
async fn malformed_fields_and_unsupported_conditioning_release_admission() {
    let host = super::super::super::tests::host();
    let slots = Arc::new(tokio::sync::Semaphore::new(1));
    let (signals, _) = tokio::sync::watch::channel(false);
    for fields in [
        vec![("prompt", None, &b"a"[..]), ("prompt", None, &b"b"[..])],
        vec![
            ("prompt", None, &b"a"[..]),
            ("seconds", None, &b"4294967295"[..]),
        ],
        vec![
            ("prompt", None, &b"a"[..]),
            ("input_reference", Some("bad.png"), &b"invalid"[..]),
        ],
        vec![
            ("prompt", None, &b"a"[..]),
            ("driving_video", None, &b"https://invalid.invalid/video"[..]),
        ],
    ] {
        let ingress = admitted_upload(
            &host,
            &slots,
            signals.subscribe(),
            super::super::super::tests::config(),
        );
        assert!(ingress.read(form(&fields)).await.is_err());
        assert_eq!(slots.available_permits(), 1);
        assert_eq!(host.usage().unwrap().allocated_bytes(), 0);
    }
}
