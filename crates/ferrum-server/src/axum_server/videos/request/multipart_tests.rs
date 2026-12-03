use super::*;
use axum::{body::Body, http::Request};
use ferrum_engine::video_generation::VideoDurationGeometry;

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
async fn sdk_files_and_geometry_use_the_admitted_ingress() {
    let host = super::super::super::tests::host();
    let slots = Arc::new(tokio::sync::Semaphore::new(1));
    let (_signals, closed) = tokio::sync::watch::channel(false);
    let mut config = super::super::super::tests::config();
    config.geometry_defaults.duration = VideoDurationGeometry::InclusiveEndpoints;
    config.references.minimum_visual = 2;
    config.references.maximum_videos = 1;
    let image = png();
    let input = form(&[
        ("driving_video", Some("drive.mp4"), b"movie\0\x01\r\n"),
        ("seconds", None, b"5"),
        ("prompt", None, b"Move with the dancer"),
        ("model", None, b"video"),
        ("size", None, b"1024x576"),
        ("seed", None, b"1102"),
        ("input_reference", Some("reference.png"), &image),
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
    assert_eq!(video.references[0].bytes().bytes(), image.as_slice());
    assert_eq!(video.references[1].bytes().bytes(), b"movie\0\x01\r\n");
    assert!(host.owns(video.references[0].bytes()));
    drop((video, slot));
    assert_eq!(host.usage().unwrap().allocated_bytes(), 0);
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
