use super::*;

#[test]
fn sanitized_chat_request_body_redacts_user_text_and_secret_metadata() {
    let request = chat_request(json!({
        "messages": [{"role": "user", "content": "private prompt"}],
        "metadata": {"api_key": "should-not-survive"},
        "stream": true
    }));
    let body = sanitized_chat_request_body(&request);
    assert_eq!(body["model"], "stub-model");
    assert_eq!(body["stream"], true);
    assert_eq!(body["messages"][0]["role"], "user");
    assert_eq!(body["messages"][0]["content"], "[redacted]");
    assert_eq!(body["messages"][0]["content_redacted"], true);
    assert_eq!(body["messages"][0]["content_chars"], 14);
    assert_eq!(body["metadata"]["api_key"], "[redacted]");
}

#[tokio::test]
async fn route_chat_generation_failure_writes_replay_diagnostics() {
    let root = unique_request_dump_dir("chat-sync-failure");
    let profile = unique_profile_jsonl("chat-sync-failure");
    let (server, router) =
        router_with_failing_llm_request_dump_and_profile(root.clone(), profile.clone());
    let response = post_json(
        router,
        "/v1/chat/completions",
        json!({
            "model": "failing-model",
            "messages": [{"role": "user", "content": "hello"}]
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::INTERNAL_SERVER_ERROR);
    assert_chat_failure_replay_bundle(
        &root,
        "chat_completions_sync",
        "internal",
        "stub generation failed",
    );
    server
        .lifecycle
        .profile_delivery
        .lock()
        .unwrap()
        .as_ref()
        .unwrap()
        .flush()
        .unwrap();
    let event = read_profile_events(&profile)
        .into_iter()
        .find(|event| event["phase"] == "chat_completions_sync")
        .expect("sync failure profile event");
    assert_eq!(event["event_kind"], "timed_span");
    assert_eq!(event["status"], "failure");
    assert!(event["duration_us"].as_u64().is_some());
    assert_eq!(event["attributes"]["terminal_failure_event"], true);
    assert_eq!(event["error"]["kind"], "internal");
    let _ = fs::remove_dir_all(root);
    let _ = fs::remove_file(profile);
}

#[tokio::test]
async fn route_chat_resource_failure_writes_resource_replay_diagnostics() {
    let root = unique_request_dump_dir("chat-resource-failure");
    let response = post_json(
        router_with_resource_exhausted_llm_and_request_dump_dir(root.clone()),
        "/v1/chat/completions",
        json!({
            "model": "failing-model",
            "messages": [{"role": "user", "content": "hello"}]
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::SERVICE_UNAVAILABLE);
    let bundle = only_replay_bundle(&root);
    let bad_scan = read_json_file(bundle.join("bad_output_scan.json"));
    assert_eq!(bad_scan["failure_kind"], "oom_admission");
    let diagnostics = read_json_file(bundle.join("failure_diagnostics.json"));
    assert_eq!(diagnostics["failure_kind"], "oom_admission");
    assert_eq!(
        diagnostics["first_failure_event"]["error_kind"],
        "resource_exhausted"
    );
    assert_eq!(
        diagnostics["capacity"]["resource_kind"],
        "admission_capacity"
    );
    assert!(diagnostics["capacity"]["reason"]
        .as_str()
        .expect("capacity reason")
        .contains("admission capacity exhausted"));
    assert_eq!(
        diagnostics["nearest_resource_event"]["resource_kind"],
        "admission_capacity"
    );
    assert!(diagnostics["nearest_memory_snapshot"]["current_bytes"].is_number());
    assert!(diagnostics["nearest_memory_snapshot"]["high_water_bytes"].is_number());
    let _ = fs::remove_dir_all(root);
}

#[tokio::test]
async fn route_chat_sync_success_updates_replay_output_tokens() {
    let root = unique_request_dump_dir("chat-sync-success-output");
    let response = post_json(
        router_with_stub_and_request_dump_dir("OK", root.clone()),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "hello"}]
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_json(response).await;
    assert_eq!(body["choices"][0]["message"]["content"], "OK");
    assert_chat_success_replay_bundle(&root, &[11, 12], "stop", "OK");
    let _ = fs::remove_dir_all(root);
}

#[tokio::test]
async fn route_chat_sync_success_writes_product_profile_event() {
    let root = unique_request_dump_dir("chat-sync-profile");
    let profile = unique_profile_jsonl("chat-sync-profile");
    let (server, router) =
        router_with_stub_request_dump_and_profile("OK", root.clone(), profile.clone());
    let response = post_json(
        router,
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "hello"}]
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let response_body = response_json(response).await;

    server
        .lifecycle
        .profile_delivery
        .lock()
        .unwrap()
        .as_ref()
        .unwrap()
        .flush()
        .unwrap();
    let events = read_profile_events(&profile);
    assert_eq!(events.len(), 2, "events: {events:#?}");
    let event = events
        .iter()
        .find(|event| event["phase"] == "chat_completions_sync_complete")
        .expect("sync completion profile event");
    assert!(response_body["id"]
        .as_str()
        .is_some_and(|id| !id.is_empty()));
    assert_eq!(response_body["id"], event["request_id"]);
    assert_eq!(response_body["id"], event["correlation_id"]);
    assert_eq!(
        event["schema_version"],
        OBSERVABILITY_PROFILE_SCHEMA_VERSION
    );
    assert_eq!(event["entrypoint"], "serve");
    assert_eq!(event["event_kind"], "timed_span");
    assert_eq!(event["status"], "ok");
    assert_eq!(event["phase"], "chat_completions_sync_complete");
    assert_eq!(event["attributes"]["actual_model_smoke"], true);
    assert_eq!(event["attributes"]["profile_detail"], "latency");
    assert_eq!(event["attributes"]["diagnostic_only"], false);
    assert_eq!(event["attributes"]["stream"], false);
    assert_eq!(event["attributes"]["output_token_count"], 2);
    assert_eq!(event["attributes"]["prompt_token_count"], 7);
    assert_eq!(event["attributes"]["completion_token_count"], 2);
    assert_eq!(event["attributes"]["total_token_count"], 9);
    assert_eq!(event["attributes"]["token_count_source"], "usage");
    assert_eq!(event["attributes"]["finish_reason"], "stop");
    assert_eq!(
        event["attributes"]["engine_token_clock_source"],
        "rust_std_instant"
    );
    assert_eq!(event["attributes"]["engine_token_commit_count"], 2);
    assert_eq!(event["attributes"]["itl_interval_count"], 1);
    assert_eq!(event["attributes"]["ttft_us"], 1_000);
    assert_eq!(event["attributes"]["itl_us_avg"], 1_000);
    assert!(event["attributes"]["http_first_sse_enqueue_us"].is_null());
    assert!(event["duration_us"].as_u64().unwrap_or_default() > 0);
    assert!(
        event["attributes"]["e2e_duration_us"]
            .as_u64()
            .unwrap_or_default()
            > 0
    );
    assert_eq!(
        event["replay"]["bundle_dir"].as_str(),
        Some(root.to_string_lossy().as_ref())
    );
    assert!(event["replay"]["command"]
        .as_str()
        .unwrap_or_default()
        .contains("replay_body.json"));
    let memory_event = events
        .iter()
        .find(|event| event["phase"] == "actual_serve_first_request_done")
        .expect("first request memory profile event");
    assert_eq!(memory_event["event_kind"], "memory");
    assert_eq!(
        memory_event["attributes"]["memory_stage"],
        "first_request_done"
    );
    assert_eq!(
        memory_event["attributes"]["memory_measurement"],
        "process_rss"
    );
    assert!(memory_event["memory"]["current_bytes"]
        .as_u64()
        .is_some_and(|bytes| bytes > 0));
    let _ = fs::remove_dir_all(root);
    let _ = fs::remove_file(profile);
}

#[tokio::test]
async fn route_chat_profile_events_preserve_benchmark_correlation() {
    let root = unique_request_dump_dir("chat-benchmark-correlation");
    let profile = unique_profile_jsonl("chat-benchmark-correlation");
    let correlation = BenchmarkRequestCorrelation::new(
        "bench-123".to_string(),
        "cell-1-closed-c8".to_string(),
        2,
        ferrum_types::BenchmarkPhase::Measured,
        17,
    )
    .unwrap();
    let (server, router) =
        router_with_stub_request_dump_and_profile("OK", root.clone(), profile.clone());
    let response = post_json_with_benchmark_correlation(
        router,
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "hello"}]
        }),
        &correlation,
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let _ = response_json(response).await;

    server
        .lifecycle
        .profile_delivery
        .lock()
        .unwrap()
        .as_ref()
        .unwrap()
        .flush()
        .unwrap();
    let events = read_profile_events(&profile);
    assert_eq!(events.len(), 2, "events: {events:#?}");
    for event in events {
        assert_eq!(event["attributes"]["benchmark_run_id"], "bench-123");
        assert_eq!(event["attributes"]["cell_id"], "cell-1-closed-c8");
        assert_eq!(event["attributes"]["repeat_index"], 2);
        assert_eq!(event["attributes"]["phase"], "measured");
        assert_eq!(event["attributes"]["request_index"], 17);
    }
    let _ = fs::remove_dir_all(root);
    let _ = fs::remove_file(profile);
}

#[tokio::test]
async fn route_chat_rejects_partial_benchmark_correlation_headers() {
    let response = router_with_stub("OK")
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .header(BENCHMARK_RUN_ID_HEADER, "bench-123")
                .body(Body::from(
                    json!({
                        "model": "stub-model",
                        "messages": [{"role": "user", "content": "hello"}]
                    })
                    .to_string(),
                ))
                .expect("request"),
        )
        .await
        .expect("route response");
    assert_eq!(response.status(), AxumStatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn route_chat_sync_profile_jsonl_is_parseable_under_concurrent_requests() {
    let root = unique_request_dump_dir("chat-sync-profile-concurrent");
    let profile = unique_profile_jsonl("chat-sync-profile-concurrent");
    let server = AxumServer::from_state(
        state_with_stub("OK")
            .with_request_dump_dir(Some(root.clone()))
            .with_profile_jsonl(Some(profile.clone())),
    );
    let app = server.build_router().unwrap();

    let mut handles = Vec::new();
    for request_index in 0..8 {
        let app = app.clone();
        handles.push(tokio::spawn(async move {
            let response = post_json(
                app,
                "/v1/chat/completions",
                json!({
                    "model": "stub-model",
                    "messages": [{"role": "user", "content": format!("hello {request_index}")}]
                }),
            )
            .await;
            assert_eq!(response.status(), AxumStatusCode::OK);
            let body = response_json(response).await;
            assert_eq!(body["choices"][0]["message"]["content"], "OK");
        }));
    }

    for handle in handles {
        handle.await.expect("concurrent request task");
    }

    server
        .lifecycle
        .profile_delivery
        .lock()
        .unwrap()
        .as_ref()
        .unwrap()
        .flush()
        .unwrap();
    let report = server.profile_delivery_report().unwrap();
    let stats = report.journals[0].stats;
    assert_eq!(
        stats.accepted + stats.dropped,
        9,
        "8 completions and 1 first-request memory observation"
    );
    assert_eq!(stats.failed, 0);
    assert_eq!(stats.accepted, stats.flushed);
    let raw = fs::read_to_string(&profile).expect("profile jsonl");
    let mut completion_events = 0usize;
    for (line_index, line) in raw
        .lines()
        .filter(|line| !line.trim().is_empty())
        .enumerate()
    {
        let event: Value = serde_json::from_str(line).unwrap_or_else(|err| {
            panic!(
                "profile line {} invalid JSON: {err}: {line}",
                line_index + 1
            )
        });
        if event["phase"] == "chat_completions_sync_complete" {
            completion_events += 1;
        }
    }
    assert_eq!(
        raw.lines().filter(|line| !line.trim().is_empty()).count() as u64,
        stats.accepted
    );
    assert!(completion_events <= 8);
    if stats.dropped == 0 {
        assert_eq!(completion_events, 8);
    }
    server
        .stop(std::time::Duration::from_secs(2))
        .await
        .unwrap();
    let _ = fs::remove_dir_all(root);
    let _ = fs::remove_file(profile);
}

#[tokio::test]
async fn route_chat_stream_success_updates_replay_output_tokens() {
    let root = unique_request_dump_dir("chat-stream-success-output");
    let response = post_json(
        router_with_stub_stream_chunks_and_request_dump_dir(&["O", "K"], root.clone()),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": true
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert!(body.contains("data: [DONE]"), "body: {body}");
    assert_chat_success_replay_bundle(&root, &[11, 12], "stop", "OK");
    let _ = fs::remove_dir_all(root);
}

#[tokio::test]
async fn route_chat_stream_success_writes_product_profile_event() {
    let root = unique_request_dump_dir("chat-stream-profile");
    let profile = unique_profile_jsonl("chat-stream-profile");
    let (server, router) = router_with_stub_stream_request_dump_and_profile(
        &["O", "K"],
        root.clone(),
        profile.clone(),
    );
    let response = post_json(
        router,
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": true
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert!(body.contains("data: [DONE]"), "body: {body}");

    server
        .lifecycle
        .profile_delivery
        .lock()
        .unwrap()
        .as_ref()
        .unwrap()
        .flush()
        .unwrap();
    let events = read_profile_events(&profile);
    assert_eq!(events.len(), 2, "events: {events:#?}");
    let event = events
        .iter()
        .find(|event| event["phase"] == "chat_completions_stream_complete")
        .expect("stream completion profile event");
    let chunks = responses_sse_json_events(&body);
    assert!(!chunks.is_empty());
    for chunk in chunks {
        assert!(chunk["id"].as_str().is_some_and(|id| !id.is_empty()));
        assert_eq!(chunk["id"], event["request_id"]);
        assert_eq!(chunk["id"], event["correlation_id"]);
    }
    assert_eq!(
        event["schema_version"],
        OBSERVABILITY_PROFILE_SCHEMA_VERSION
    );
    assert_eq!(event["entrypoint"], "serve");
    assert_eq!(event["event_kind"], "timed_span");
    assert_eq!(event["status"], "ok");
    assert_eq!(event["phase"], "chat_completions_stream_complete");
    assert_eq!(event["attributes"]["actual_model_smoke"], true);
    assert_eq!(event["attributes"]["profile_detail"], "latency");
    assert_eq!(event["attributes"]["diagnostic_only"], false);
    assert_eq!(event["attributes"]["stream"], true);
    assert_eq!(event["attributes"]["output_token_count"], 2);
    assert_eq!(event["attributes"]["prompt_token_count"], 5);
    assert_eq!(event["attributes"]["completion_token_count"], 2);
    assert_eq!(event["attributes"]["total_token_count"], 7);
    assert_eq!(event["attributes"]["token_count_source"], "usage");
    assert_eq!(event["attributes"]["finish_reason"], "stop");
    assert!(event["duration_us"].as_u64().unwrap_or_default() > 0);
    assert!(
        event["attributes"]["e2e_duration_us"]
            .as_u64()
            .unwrap_or_default()
            > 0
    );
    assert!(event["attributes"]["ttft_us"].as_u64().is_some());
    assert!(event["attributes"]["itl_us_avg"].as_u64().is_some());
    assert_eq!(
        event["attributes"]["engine_token_commit_nanos_since_request_start"],
        json!([1_000_000, 2_000_000])
    );
    assert_eq!(event["attributes"]["itl_interval_count"], 1);
    assert_eq!(event["attributes"]["itl_source"], "engine_token_commit");
    assert!(event["attributes"]["engine_stream_first_chunk_received_us"]
        .as_u64()
        .is_some());
    assert!(event["attributes"]["http_first_sse_enqueue_us"]
        .as_u64()
        .is_some());
    assert!(event["attributes"]["http_stream_flush_unavailable_reason"]
        .as_str()
        .is_some());
    assert_eq!(
        event["replay"]["bundle_dir"].as_str(),
        Some(root.to_string_lossy().as_ref())
    );
    let memory_event = events
        .iter()
        .find(|event| event["phase"] == "actual_serve_first_request_done")
        .expect("first request memory profile event");
    assert_eq!(memory_event["event_kind"], "memory");
    assert_eq!(
        memory_event["attributes"]["memory_stage"],
        "first_request_done"
    );
    assert_eq!(
        memory_event["attributes"]["memory_measurement"],
        "process_rss"
    );
    assert!(memory_event["memory"]["current_bytes"]
        .as_u64()
        .is_some_and(|bytes| bytes > 0));
    let _ = fs::remove_dir_all(root);
    let _ = fs::remove_file(profile);
}

#[tokio::test]
async fn route_chat_stream_profile_retains_non_visible_terminal_token() {
    let root = unique_request_dump_dir("chat-stream-profile-terminal-token");
    let profile = unique_profile_jsonl("chat-stream-profile-terminal-token");
    let llm = StubLlm {
        stream_usage: Some(TokenUsage::new(5, 2)),
        ..StubLlm::with_stream_chunks(&["Paris"])
    };
    let server = AxumServer::from_state(
        AppState::default()
            .with_llm(Arc::new(llm))
            .with_request_dump_dir(Some(root.clone()))
            .with_profile_detail(ferrum_types::ObservabilityProfileDetail::Latency)
            .with_profile_jsonl(Some(profile.clone())),
    );
    let app = server.build_router().unwrap();

    let response = post_json(
        app,
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": true,
            "stream_options": {"include_usage": true}
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert!(body.contains("\"completion_tokens\":2"), "body: {body}");
    assert!(body.contains("data: [DONE]"), "body: {body}");

    server
        .lifecycle
        .profile_delivery
        .lock()
        .unwrap()
        .as_ref()
        .unwrap()
        .flush()
        .unwrap();
    let events = read_profile_events(&profile);
    let event = events
        .iter()
        .find(|event| event["phase"] == "chat_completions_stream_complete")
        .expect("stream completion profile event");
    assert_eq!(event["attributes"]["output_token_count"], 2);
    assert_eq!(event["attributes"]["completion_token_count"], 2);
    assert_eq!(event["attributes"]["engine_token_commit_count"], 2);
    assert_chat_success_replay_bundle(&root, &[11, 12], "stop", "Paris");

    let _ = fs::remove_dir_all(root);
    let _ = fs::remove_file(profile);
}

#[tokio::test]
async fn route_chat_sync_bad_output_updates_replay_classifier() {
    let root = unique_request_dump_dir("chat-sync-bad-output");
    let response = post_json(
        router_with_stub_and_request_dump_dir("<unk>", root.clone()),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "hello"}]
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let _ = response_json(response).await;
    let bundle = only_replay_bundle(&root);
    let bad_scan = read_json_file(bundle.join("bad_output_scan.json"));
    assert_eq!(bad_scan["bad_output"], true);
    assert_eq!(bad_scan["reasons"], json!(["reserved_token"]));
    assert_eq!(bad_scan["first_bad_text_span"]["reason"], "reserved_token");
    let _ = fs::remove_dir_all(root);
}

#[tokio::test]
async fn route_chat_stream_generation_failure_emits_openai_error_event() {
    let response = post_json(
        router_with_failing_llm(),
        "/v1/chat/completions",
        json!({
            "model": "failing-model",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": true
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::INTERNAL_SERVER_ERROR);
    let body = response_json(response).await;
    assert_eq!(body["error"]["type"], "internal_server_error");
    assert!(body["error"]["message"]
        .as_str()
        .unwrap_or_default()
        .contains("stub stream failed"));
}

#[tokio::test]
async fn route_chat_stream_generation_failure_writes_replay_diagnostics() {
    let root = unique_request_dump_dir("chat-stream-start-failure");
    let response = post_json(
        router_with_failing_llm_and_request_dump_dir(root.clone()),
        "/v1/chat/completions",
        json!({
            "model": "failing-model",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": true
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::INTERNAL_SERVER_ERROR);
    let body = response_json(response).await;
    assert_eq!(body["error"]["type"], "internal_server_error");
    assert!(body["error"]["message"]
        .as_str()
        .unwrap_or_default()
        .contains("stub stream failed"));
    assert_chat_failure_replay_bundle(
        &root,
        "chat_completions_stream_start",
        "internal",
        "stub stream failed",
    );
    let _ = fs::remove_dir_all(root);
}

#[tokio::test]
async fn route_chat_stream_chunk_failure_emits_openai_error_event() {
    let response = post_json(
        router_with_stream_chunk_failing_llm(),
        "/v1/chat/completions",
        json!({
            "model": "failing-model",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": true
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert_openai_stream_error(&body, "stub stream chunk failed");
}

#[tokio::test]
async fn route_chat_stream_chunk_failure_writes_replay_diagnostics() {
    let root = unique_request_dump_dir("chat-stream-chunk-failure");
    let response = post_json(
        router_with_stream_chunk_failing_llm_and_request_dump_dir(root.clone()),
        "/v1/chat/completions",
        json!({
            "model": "failing-model",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": true
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert_openai_stream_error(&body, "stub stream chunk failed");
    assert_chat_failure_replay_bundle(
        &root,
        "chat_completions_stream_next",
        "internal",
        "stub stream chunk failed",
    );
    let _ = fs::remove_dir_all(root);
}
