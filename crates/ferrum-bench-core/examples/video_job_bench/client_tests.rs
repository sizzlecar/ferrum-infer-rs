use super::*;
use clap::Parser;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

pub(super) async fn mock(
    replies: Vec<(&'static str, impl Into<String>, Duration)>,
) -> (Client, tokio::task::JoinHandle<Vec<String>>) {
    let replies: Vec<_> = replies
        .into_iter()
        .map(|(status, body, delay)| (status, body.into(), delay))
        .collect();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = Url::parse(&format!(
        "http://{}/v1/videos",
        listener.local_addr().unwrap()
    ))
    .unwrap();
    let server = tokio::spawn(async move {
        let mut paths = Vec::new();
        for (status, body, delay) in replies {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut bytes = Vec::new();
            let header_end = loop {
                let mut chunk = [0u8; 1024];
                let count = socket.read(&mut chunk).await.unwrap();
                assert!(count > 0);
                bytes.extend_from_slice(&chunk[..count]);
                if let Some(offset) = bytes.windows(4).position(|w| w == b"\r\n\r\n") {
                    break offset + 4;
                }
            };
            let headers = String::from_utf8(bytes[..header_end].to_vec()).unwrap();
            paths.push(headers.lines().next().unwrap().to_owned());
            let content_length = headers
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().unwrap())
                })
                .unwrap_or(0);
            while bytes.len() < header_end + content_length {
                let mut chunk = [0u8; 1024];
                let count = socket.read(&mut chunk).await.unwrap();
                assert!(count > 0);
                bytes.extend_from_slice(&chunk[..count]);
            }
            tokio::time::sleep(delay).await;
            let response = format!(
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = socket.write_all(response.as_bytes()).await;
        }
        paths
    });
    let client = Client {
        http: reqwest::Client::new(),
        media_http: reqwest::Client::new(),
        endpoint,
        published_video_origin: None,
        poll_interval: Duration::from_millis(1),
        timeout: Duration::from_secs(2),
        json_limit: 4096,
        artifact_limit: 1024,
        cancel_on_timeout: false,
    };
    (client, server)
}

pub(super) fn request() -> Request {
    Request {
        path: PathBuf::from("fixture"),
        comfy: None,
        sha256: String::new(),
        body: serde_json::json!({"size":"832x480", "num_frames":124, "fps":24}),
        expected: super::super::input::Expected {
            width: 832,
            height: 480,
            frames: 124,
            fps: 24.0,
        },
    }
}

#[tokio::test]
async fn comfy_timing_includes_shared_media_upload_queue_and_complete_artifact_receipt() {
    let (origin, origin_server) = mock(vec![("200 OK", "A", Duration::from_millis(40))]).await;
    let (client, server) = mock(vec![
        ("200 OK", r#"{"name":"image.png","type":"input","subfolder":"ferrum-benchmark"}"#, Duration::ZERO),
        ("200 OK", r#"{"name":"drive.mp4","type":"input","subfolder":"ferrum-benchmark"}"#, Duration::ZERO),
        ("200 OK", r#"{"prompt_id":"p1"}"#, Duration::ZERO),
        ("200 OK", "{}", Duration::ZERO),
        ("200 OK", r#"{"p1":{"status":{"completed":true,"status_str":"success"},"outputs":{"s":{"images":[{"filename":"out.mp4","subfolder":"test","type":"output"}]}}}}"#, Duration::ZERO),
        ("200 OK","video-bytes", Duration::ZERO),
    ]).await;
    let dir = tempfile::tempdir().unwrap();
    let mut request = request();
    request.body["references"] = serde_json::json!([
        {"type":"image","data_url":"data:image/png;base64,QQ=="},
        {"type":"video","data_url":"data:video/mp4;base64,Qg=="}
    ]);
    let path = dir.path().join("workflow.json");
    std::fs::write(
        &path,
        serde_json::to_vec(&serde_json::json!({
            "request_sha256":"source","prompt":{
                "i":{"class_type":"LoadImage","inputs":{"image":"ref.png"}},
                "v":{"class_type":"LoadVideo","inputs":{"file":"drive.mp4"}},
                "s":{"class_type":"SaveVideo","inputs":{}}
            },
            "upload_ports":[{"node":"i","input":"image","source_url": origin.endpoint.join("/character.png").unwrap().as_str()},{"node":"v","input":"file"}],
            "output_node":"s"
        }))
        .unwrap(),
    )
    .unwrap();
    assert!(comfy::Workflow::load(&path, "other", &request.body, 4096).is_err());
    request.comfy = Some(comfy::Workflow::load(&path, "source", &request.body, 4096).unwrap());
    let observed = client
        .request(&request, dir.path().join("movie.mp4"), 0, 0, Instant::now())
        .await;
    assert!(observed.error.is_none(), "{:?}", observed.error);
    assert_eq!(
        origin_server.await.unwrap(),
        ["GET /character.png HTTP/1.1"]
    );
    assert!(observed.submission_seconds.unwrap() >= 0.040);
    assert_eq!(observed.artifact_bytes, Some(11));
    assert!(!observed.remote_terminal_unknown);
    assert_eq!(
        server.await.unwrap(),
        [
            "POST /upload/image HTTP/1.1",
            "POST /upload/image HTTP/1.1",
            "POST /prompt HTTP/1.1",
            "GET /history/p1 HTTP/1.1",
            "GET /history/p1 HTTP/1.1",
            "GET /view?type=output&filename=out.mp4&subfolder=test HTTP/1.1"
        ]
    );
}

#[tokio::test]
async fn follows_one_job_and_times_complete_download_separately() {
    let (client, server) = mock(vec![
        (
            "200 OK",
            r#"{"id":"job_1","status":"queued"}"#,
            Duration::ZERO,
        ),
        (
            "200 OK",
            r#"{"id":"job_1","status":"completed"}"#,
            Duration::ZERO,
        ),
        ("200 OK", "fixture-media", Duration::from_millis(20)),
    ])
    .await;
    let directory = tempfile::tempdir().unwrap();
    let observation = client
        .request(
            &request(),
            directory.path().join("out.mp4"),
            0,
            0,
            Instant::now(),
        )
        .await;
    assert!(observation.error.is_none(), "{:?}", observation.error);
    assert!(!observation.remote_terminal_unknown);
    assert_eq!(observation.artifact_bytes, Some(13));
    assert!(
        observation.artifact_received_seconds.unwrap()
            > observation.terminal_observed_seconds.unwrap()
    );
    assert_eq!(
        server.await.unwrap(),
        vec![
            "POST /v1/videos HTTP/1.1",
            "GET /v1/videos/job_1 HTTP/1.1",
            "GET /v1/videos/job_1/content HTTP/1.1"
        ]
    );
}

#[tokio::test]
async fn published_delivery_polls_the_completed_job_and_downloads_without_api_credentials() {
    use tokio::io::AsyncBufReadExt;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let signed_path = "/out.mp4?signature=test-only";
    let cdn = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut lines = tokio::io::BufReader::new(&mut socket).lines();
        assert_eq!(
            lines.next_line().await.unwrap().unwrap(),
            format!("GET {signed_path} HTTP/1.1")
        );
        while let Some(line) = lines.next_line().await.unwrap() {
            if line.is_empty() {
                break;
            }
            assert!(!line.to_ascii_lowercase().starts_with("authorization:"));
        }
        socket
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nvideo")
            .await
            .unwrap();
    });
    let completed = serde_json::json!({"id": "job_1", "status": "completed"});
    let mut published = completed.clone();
    published["url"] = Value::String(format!("{origin}{signed_path}"));
    let (api, server) = mock(vec![
        ("200 OK", completed.to_string(), Duration::ZERO),
        ("200 OK", published.to_string(), Duration::ZERO),
    ])
    .await;
    let dir = tempfile::tempdir().unwrap();
    let token = dir.path().join("token");
    std::fs::write(&token, "inference-api-only").unwrap();
    let arguments = Arguments::parse_from([
        "video-job-bench",
        "--base-url",
        &api.endpoint.origin().ascii_serialization(),
        "--published-video-origin",
        &origin,
        "--request-json",
        "request",
        "--server-config",
        "config",
        "--provenance",
        "provenance",
        "--output",
        "results",
        "--poll-interval-ms",
        "1",
        "--bearer-token-file",
        token.to_str().unwrap(),
    ]);
    let client = Client::new(&arguments).await.unwrap();
    let out = dir.path().join("video.mp4");
    let observed = client
        .request(&request(), out.clone(), 0, 0, Instant::now())
        .await;
    assert!(observed.error.is_none(), "{:?}", observed.error);
    assert_eq!(std::fs::read(out).unwrap(), b"video");
    let url_ready = observed.published_url_observed_seconds.unwrap();
    assert!(observed.terminal_observed_seconds.unwrap() < url_ready);
    assert!(url_ready <= observed.artifact_received_seconds.unwrap());
    assert!(!observed.last_job.unwrap().to_string().contains("test-only"));
    assert_eq!(
        server.await.unwrap(),
        ["POST /v1/videos HTTP/1.1", "GET /v1/videos/job_1 HTTP/1.1"]
    );
    cdn.await.unwrap();
}

#[tokio::test]
async fn published_delivery_rejects_an_unexpected_origin_without_fetching_it() {
    let (mut client, server) = mock(vec![(
        "200 OK", r#"{"id":"job_1","status":"completed","url":"https://other.example/out?signature=test-only"}"#,
        Duration::ZERO,
    )]).await;
    client.published_video_origin = Some(http_origin("https://delivery.example").unwrap());
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("video.mp4");
    let observed = client
        .request(&request(), out.clone(), 0, 0, Instant::now())
        .await;
    assert!(observed
        .error
        .unwrap()
        .contains("configured delivery origin"));
    assert!(!observed.remote_terminal_unknown);
    assert!(
        !std::fs::read_to_string(out.with_extension("submission.json"))
            .unwrap()
            .contains("signature")
    );
    assert_eq!(server.await.unwrap(), ["POST /v1/videos HTTP/1.1"]);
}

#[tokio::test]
async fn publication_timeout_preserves_the_completed_job() {
    let (mut client, server) = mock(vec![(
        "200 OK",
        r#"{"id":"job_1","status":"completed","url":null}"#,
        Duration::ZERO,
    )])
    .await;
    client.published_video_origin = Some(http_origin("https://delivery.example").unwrap());
    client.cancel_on_timeout = true;
    client.timeout = Duration::from_millis(100);
    client.poll_interval = Duration::from_secs(10);
    let dir = tempfile::tempdir().unwrap();
    let observed = client
        .request(
            &request(),
            dir.path().join("video.mp4"),
            0,
            0,
            Instant::now(),
        )
        .await;
    assert!(observed.error.unwrap().contains("published URL"));
    assert!(observed.terminal_observed_seconds.is_some());
    assert!(observed.cancellation.is_none());
    assert!(!observed.remote_terminal_unknown);
    assert_eq!(server.await.unwrap(), ["POST /v1/videos HTTP/1.1"]);
}

#[tokio::test]
async fn failed_job_is_terminal_error_without_download_or_retry() {
    let (client, server) = mock(vec![(
        "200 OK",
        r#"{"id":"job_1","status":"failed","error":{"message":"allocation"}}"#,
        Duration::ZERO,
    )])
    .await;
    let directory = tempfile::tempdir().unwrap();
    let observation = client
        .request(
            &request(),
            directory.path().join("out.mp4"),
            0,
            0,
            Instant::now(),
        )
        .await;
    assert!(observation.error.is_some());
    assert!(!observation.remote_terminal_unknown);
    assert!(observation.artifact.is_none());
    assert_eq!(server.await.unwrap().len(), 1);
}

#[tokio::test]
async fn timeout_delete_does_not_claim_remote_gpu_is_terminal() {
    let (mut client, server) = mock(vec![
        (
            "200 OK",
            r#"{"id":"job_1","status":"queued"}"#,
            Duration::ZERO,
        ),
        ("200 OK", r#"{"id":"job_1","deleted":true}"#, Duration::ZERO),
    ])
    .await;
    client.timeout = Duration::from_secs(300);
    client.poll_interval = Duration::from_secs(600);
    client.cancel_on_timeout = true;
    let directory = tempfile::tempdir().unwrap();
    let output = directory.path().join("out.mp4");
    let receipt = output.with_extension("submission.json");
    let pending = tokio::spawn(async move {
        client
            .request(&request(), output, 0, 0, Instant::now())
            .await
    });
    // A timeout after the server accepts a job must issue DELETE with its ID.
    // Wait for that receipt before advancing the timer, even under build/test load.
    tokio::time::timeout(Duration::from_secs(10), async {
        while !tokio::fs::try_exists(&receipt).await.unwrap() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .unwrap();
    tokio::time::pause();
    tokio::time::advance(Duration::from_secs(301)).await;
    tokio::time::resume();
    let observation = pending.await.unwrap();
    assert!(observation.error.is_some());
    assert!(observation.remote_terminal_unknown);
    assert_eq!(observation.cancellation.unwrap()["deleted"], true);
    assert_eq!(
        server.await.unwrap().last().unwrap(),
        "DELETE /v1/videos/job_1 HTTP/1.1"
    );
}

#[tokio::test]
async fn mismatched_poll_identity_is_not_success() {
    let (client, server) = mock(vec![
        (
            "200 OK",
            r#"{"id":"job_1","status":"queued"}"#,
            Duration::ZERO,
        ),
        (
            "200 OK",
            r#"{"id":"job_2","status":"completed"}"#,
            Duration::ZERO,
        ),
    ])
    .await;
    let directory = tempfile::tempdir().unwrap();
    let observation = client
        .request(
            &request(),
            directory.path().join("out.mp4"),
            0,
            0,
            Instant::now(),
        )
        .await;
    assert!(observation
        .error
        .as_deref()
        .unwrap()
        .contains("does not match"));
    assert!(observation.remote_terminal_unknown);
    assert_eq!(observation.job_id.as_deref(), Some("job_1"));
    server.await.unwrap();
}

#[tokio::test]
async fn content_length_is_checked_before_artifact_allocation() {
    let (mut client, server) = mock(vec![
        (
            "200 OK",
            r#"{"id":"job_1","status":"completed"}"#,
            Duration::ZERO,
        ),
        ("200 OK", "oversized", Duration::ZERO),
    ])
    .await;
    client.artifact_limit = 1;
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("out.mp4");
    let observation = client
        .request(&request(), path.clone(), 0, 0, Instant::now())
        .await;
    assert!(observation
        .error
        .as_deref()
        .unwrap()
        .contains("Content-Length"));
    assert!(!path.exists());
    assert!(!observation.remote_terminal_unknown);
    server.await.unwrap();
}

#[tokio::test]
async fn failed_submission_receipt_retains_job_identity_for_recovery() {
    let (client, server) = mock(vec![(
        "200 OK",
        r#"{"id":"job_1","status":"queued"}"#,
        Duration::ZERO,
    )])
    .await;
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("out.mp4");
    std::fs::create_dir(path.with_extension("submission.json.tmp")).unwrap();
    let observation = client.request(&request(), path, 0, 0, Instant::now()).await;
    assert_eq!(observation.job_id.as_deref(), Some("job_1"));
    assert!(observation.remote_terminal_unknown);
    assert!(observation.evidence_error.is_some());
    assert_eq!(server.await.unwrap().len(), 1);
}

#[tokio::test]
async fn failed_jobs_still_produce_complete_cell_denominator_and_receipts() {
    let (client, server) = mock(vec![
        (
            "200 OK",
            r#"{"id":"job_1","status":"failed"}"#,
            Duration::ZERO,
        ),
        (
            "200 OK",
            r#"{"id":"job_2","status":"failed"}"#,
            Duration::ZERO,
        ),
    ])
    .await;
    let directory = tempfile::tempdir().unwrap();
    let mut arguments = super::super::Arguments::try_parse_from([
        "test",
        "--base-url",
        "http://localhost:1",
        "--request-json",
        "unused",
        "--provenance",
        "unused",
        "--server-config",
        "unused",
        "--output",
        "unused",
    ])
    .unwrap();
    arguments.output = directory.path().to_owned();
    let cell = run_cell(
        Arc::new(client),
        &arguments,
        &[request()],
        "measurement",
        2,
        2,
        0,
        2,
        None,
    )
    .await
    .unwrap();
    assert_eq!(cell.summary.offered, 2);
    assert_eq!(cell.summary.errors, 2);
    assert!(!cell.summary.observed_slo_met);
    for index in 0..2 {
        let bytes = std::fs::read(directory.path().join(format!(
            "c2-r0-measurement/request-{index}.observation.json"
        )))
        .unwrap();
        let receipt: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(receipt["index"], index);
        assert!(!receipt["error"].is_null());
    }
    server.await.unwrap();
}
