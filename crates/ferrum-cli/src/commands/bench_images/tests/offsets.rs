use super::*;
use clap::Parser;

#[test]
fn offsets_reject_drift_invalid_clocks_and_options() {
    let input = dataset(2);
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("offsets.json");
    let policy =
        |mode: ImageArrivalMode, interval, limit| mode.policy(interval, Some(&path), limit, &input);
    let offsets = ImageArrivalMode::Offsets;
    std::fs::write(
        &path,
        br#"[{"sample_id":"image-1","offset_ms":0},{"sample_id":"image-0","offset_ms":1}]"#,
    )
    .unwrap();
    assert!(policy(offsets, None, 1024).is_err());
    std::fs::write(
        &path,
        br#"[{"sample_id":"image-0","offset_ms":0},{"sample_id":"image-1","offset_ms":1}]"#,
    )
    .unwrap();
    assert!(policy(offsets, None, 1024).is_ok());
    assert!(policy(offsets, None, 10).is_err());
    assert!(policy(offsets, Some(1.0), 1024).is_err());
    assert!(policy(ImageArrivalMode::Burst, None, 1024).is_err());

    for offsets_ms in [
        vec![0.0],
        vec![1.0, 0.5],
        vec![-1.0, 1.0],
        vec![f64::NAN, 1.0],
        vec![0.0, f64::INFINITY],
        vec![0.0, f64::MAX],
    ] {
        assert!(ImageArrivalPolicy::Offsets {
            offsets_ms,
            tasks: vec![]
        }
        .validate(&input)
        .is_err());
    }
}

#[tokio::test]
async fn offsets_follow_round_clock_and_preserve_unsent_ties() {
    // The first request cannot complete before the second arrives. The third
    // shares the second's clock tick and exceeds the two available slots.
    let state = BatchState {
        barrier: Arc::new(Barrier::new(2)),
        active: Arc::new(AtomicUsize::new(0)),
        peak: Arc::new(AtomicUsize::new(0)),
        requests: Arc::new(Mutex::new(Vec::new())),
        body: valid_body(),
    };
    let router = Router::new()
        .route("/v1/images/generations", post(batched))
        .with_state(state.clone());
    let (url, _server) = serve(router).await;
    let directory = tempfile::tempdir().unwrap();
    let input = directory.path().join("samples.json");
    let offsets = directory.path().join("arrivals.json");
    let output = directory.path().join("report.json");
    std::fs::write(&input, serde_json::to_vec(&dataset(3)).unwrap()).unwrap();
    std::fs::write(
        &offsets,
        br#"[
        {"sample_id":"image-0","offset_ms":0},
        {"sample_id":"image-1","offset_ms":12.5},
        {"sample_id":"image-2","offset_ms":12.5}
    ]"#,
    )
    .unwrap();
    let command = TestCli::try_parse_from([
        "bench-images",
        "--endpoint",
        &url,
        "--model",
        "fixture",
        "--server-config",
        "HTTP fixture",
        "--dataset",
        input.to_str().unwrap(),
        "--output",
        output.to_str().unwrap(),
        "--arrival-mode",
        "offsets",
        "--arrival-offsets",
        offsets.to_str().unwrap(),
        "--maximum-in-flight",
        "2",
        "--repetitions",
        "1",
        "--warmup-repetitions",
        "1",
        "--timeout-seconds",
        "2",
    ])
    .unwrap()
    .command;
    // The CLI must preserve the report and return an error for unsent arrivals.
    assert!(execute_inner(command).await.is_err());
    let report: serde_json::Value =
        serde_json::from_slice(&std::fs::read(output).unwrap()).unwrap();
    assert_eq!(
        report["configuration"]["arrival"],
        serde_json::json!({
            "kind": "offsets", "offsets_ms": [0.0, 12.5, 12.5]
        })
    );
    assert_eq!(state.requests.lock().unwrap().len(), 4);
    let endpoint = &report["endpoints"][0];
    assert_eq!(endpoint["measured"]["succeeded"], 2);
    assert_eq!(endpoint["measured"]["client_not_dispatched"], 1);
    for round in endpoint["repetitions"].as_array().unwrap() {
        let delivery = &round["delivery"];
        assert_eq!(delivery["tasks"], 3);
        assert_eq!(delivery["undelivered_tasks"], 1);
        assert_eq!(delivery["samples_without_task_id"], 3);
        assert!(delivery["deadlines"].is_null());
    }
    let arrivals: Vec<ImageArrivalRecord> =
        serde_json::from_value(endpoint["arrivals"].clone()).unwrap();
    assert_eq!(arrivals.len(), 6);
    for round in arrivals.chunks_exact(3) {
        assert_eq!(round[0].scheduled_offset_ms, Some(0.0));
        assert_eq!(round[1].scheduled_offset_ms, Some(12.5));
        assert!(round[1].dispatched_offset_ms.unwrap() >= 12.5);
        assert!(round[1].dispatch_lag_ms.unwrap() >= 0.0);
        assert_eq!(round[2].scheduled_offset_ms, Some(12.5));
        assert!(round[2].dispatched_offset_ms.is_none());
        assert!(round[2].dispatch_lag_ms.is_none());
    }
}

#[tokio::test]
async fn replay_counts_only_the_declared_attempts_and_decoded_responses() {
    let calls = Arc::new(AtomicUsize::new(0));
    let received = calls.clone();
    let (url, _server) = serve(Router::new().route(
        "/v1/images/generations",
        post(move |Json(request): Json<serde_json::Value>| {
            received.fetch_add(1, Ordering::SeqCst);
            async move {
                match request["seed"].as_u64().unwrap() {
                    100 => StatusCode::TOO_MANY_REQUESTS.into_response(),
                    101 => valid_body().into_response(),
                    _ => "incomplete".into_response(),
                }
            }
        }),
    ))
    .await;
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("offsets.json");
    std::fs::write(
        &path,
        br#"[
        {"sample_id":"image-0","offset_ms":0,"task_id":"a","deadline_offset_ms":60000},
        {"sample_id":"image-1","offset_ms":20,"task_id":"a","deadline_offset_ms":60000},
        {"sample_id":"image-2","offset_ms":35,"task_id":"b","deadline_offset_ms":75000}
    ]"#,
    )
    .unwrap();
    let mut input = dataset(3);
    input.samples[1].prompt = input.samples[0].prompt.clone();
    let mut cfg = config(url);
    cfg.repetitions = 1;
    cfg.arrival = ImageArrivalMode::Offsets
        .policy(None, Some(&path), 1024, &input)
        .unwrap();
    let report = run_benchmark(cfg, input).await.unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 3);
    let round = &report.endpoints[0].repetitions[0];
    assert_eq!(round.metrics.errors, 2);
    let diagnostics = round.delivery.as_ref().unwrap();
    assert_eq!(diagnostics.http_429_attempts, 1);
    assert_eq!(diagnostics.invalid_response_attempts, 1);
    assert_eq!(diagnostics.dispatched_retries, 1);
    assert_eq!(diagnostics.tasks, 2);
    assert_eq!(diagnostics.undelivered_tasks, 1);
    assert_eq!(diagnostics.receipts[0].received_sample_index, Some(1));
    assert_eq!(diagnostics.deadlines.as_ref().unwrap().on_time_tasks, 1);
}

#[tokio::test]
async fn stopping_during_idle_gap_keeps_every_planned_arrival() {
    let mut cfg = config("http://127.0.0.1/v1/images/generations".into());
    cfg.arrival = ImageArrivalPolicy::Offsets {
        offsets_ms: vec![60_000.0, 60_010.0],
        tasks: vec![],
    };
    cfg.repetitions = 1;
    let control = protocol::RunControl::new();
    let running = runner::run_benchmark_with_control(cfg, dataset(2), control.clone());
    tokio::spawn(async move { control.stop(BenchmarkStopReason::Cancelled) });
    let report = tokio::time::timeout(Duration::from_secs(2), running)
        .await
        .unwrap()
        .unwrap();
    assert!(!report.complete);
    let endpoint = &report.endpoints[0];
    assert_eq!(endpoint.measured.client_not_dispatched, 2);
    let delivery = endpoint.repetitions[0].delivery.as_ref().unwrap();
    assert_eq!(delivery.stopped_before_dispatch, 2);
    assert_eq!(delivery.client_cancelled_attempts, 0);
    assert!(delivery.deadlines.is_none());
    assert_eq!(endpoint.arrivals[1].scheduled_offset_ms, Some(60_010.0));
    assert!(endpoint.requests.iter().all(
        |r| r.failure == Some(ImageFailureKind::ClientStopped) && r.client_attempt_id.is_none()
    ));
}
