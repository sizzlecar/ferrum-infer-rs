use super::*;

#[tokio::test]
async fn dropping_buffered_http_response_drops_the_engine_stream() {
    let stream_dropped = Arc::new(Notify::new());
    let response = post_json(
        AxumServer::from_llm(Arc::new(StubLlm::with_pending_stream(Arc::clone(
            &stream_dropped,
        ))))
        .build_router()
        .unwrap(),
        "/v1/chat/completions",
        required_tool_with_strict_response_format_request(true),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);

    drop(response);
    tokio::time::timeout(std::time::Duration::from_secs(1), stream_dropped.notified())
        .await
        .expect("client disconnect must stop a buffered structured stream promptly");
}

#[tokio::test]
async fn route_streaming_chat_include_usage_contract() {
    let response = post_json(
        router_with_stub("ok"),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "Say ok"}],
            "stream": true,
            "stream_options": {"include_usage": true}
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert!(body.contains("data: [DONE]"), "missing DONE: {body}");
    assert!(
        body.contains("\"object\":\"chat.completion.chunk\""),
        "missing chat chunk: {body}"
    );
    assert!(
        body.contains("\"usage\":{\"prompt_tokens\""),
        "missing final usage chunk: {body}"
    );
    assert!(
        body.contains("\"choices\":[],\"usage\""),
        "usage should be emitted as a separate chunk: {body}"
    );
    assert!(
        body.contains("\"prompt_tokens\":5"),
        "stream usage should come from engine token usage: {body}"
    );
}

#[tokio::test]
async fn route_streaming_chat_waits_for_separate_final_usage_at_max_tokens() {
    let response = post_json(
        router_with_stub_separate_final_stream_chunk(&["he", "llo"]),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "Say hello"}],
            "max_tokens": 2,
            "stream": true,
            "stream_options": {"include_usage": true}
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert_eq!(body.matches("data: [DONE]").count(), 1, "body: {body}");
    assert!(
        body.contains("\"content\":\"he\""),
        "missing first chunk: {body}"
    );
    assert!(
        body.contains("\"content\":\"llo\""),
        "missing second chunk: {body}"
    );
    assert!(
        body.contains("\"choices\":[],\"usage\""),
        "missing separate usage chunk from final engine chunk: {body}"
    );
    assert!(
        body.contains("\"prompt_tokens\":5"),
        "stream usage should come from engine final usage: {body}"
    );
}

#[tokio::test]
async fn route_streaming_preserves_tokenless_tail_before_terminal() {
    for (path, chunks, expected_content, expected_reasoning) in [
        ("/v1/chat/completions", ["hello ", "尾"], "hello 尾", ""),
        (
            "/v1/chat/completions",
            ["<think>reason", "</think>"],
            "",
            "reason",
        ),
        ("/v1/completions", ["hello ", "尾"], "hello 尾", ""),
    ] {
        let chat = path == "/v1/chat/completions";
        let mut request = json!({"model": "stub-model", "stream": true});
        if chat {
            request["messages"] = json!([{"role": "user", "content": "hello"}]);
            request["stream_options"] = json!({"include_usage": true});
        } else {
            request["prompt"] = json!("hello");
        }
        let router = AxumServer::from_llm(Arc::new(StubLlm::with_tokenless_tail(&chunks)))
            .build_router()
            .unwrap();
        let response = post_json(router, path, request).await;
        assert_eq!(response.status(), AxumStatusCode::OK);
        let body = response_text(response).await;
        let events = responses_sse_json_events(&body);
        let content: String = events
            .iter()
            .filter_map(|event| {
                if chat {
                    event["choices"][0]["delta"]["content"].as_str()
                } else {
                    event["choices"][0]["text"].as_str()
                }
            })
            .collect();
        let reasoning: String = events
            .iter()
            .filter_map(|event| event["choices"][0]["delta"]["reasoning"].as_str())
            .collect();
        assert_eq!(content, expected_content, "body: {body}");
        assert_eq!(reasoning, expected_reasoning, "body: {body}");
        assert_eq!(body.matches("data: [DONE]").count(), 1, "body: {body}");
        assert_eq!(
            events
                .iter()
                .filter(|event| event["choices"][0]["finish_reason"] == "stop")
                .count(),
            1,
            "body: {body}"
        );
        let usage: Vec<_> = events
            .iter()
            .filter_map(|event| event["usage"].as_object())
            .collect();
        assert_eq!(usage.len(), 1, "body: {body}");
        assert_eq!(usage[0]["prompt_tokens"], 5);
        assert_eq!(usage[0]["completion_tokens"], 2);
    }
}

#[tokio::test]
async fn chat_stream_options_include_usage_controls_stream_usage() {
    let request = chat_request(json!({
        "stream": true,
        "stream_options": {"include_usage": true}
    }));
    let response = chat_completions_handler(
        State(state_with_stub("ok")),
        HeaderMap::new(),
        Ok(Json(request)),
    )
    .await
    .expect("stream response");
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert!(body.contains("data: [DONE]"), "missing DONE: {body}");
    assert!(
        body.contains("\"usage\"") && body.contains("\"completion_tokens\":1"),
        "include_usage=true should emit stream usage: {body}"
    );
    assert!(
        body.contains("\"choices\":[],\"usage\""),
        "include_usage=true should use a separate usage chunk: {body}"
    );
    assert!(
        body.contains("\"prompt_tokens\":5"),
        "stream usage should come from engine token usage: {body}"
    );

    let request = chat_request(json!({"stream": true}));
    let response = chat_completions_handler(
        State(state_with_stub("ok")),
        HeaderMap::new(),
        Ok(Json(request)),
    )
    .await
    .expect("stream response");
    let body = response_text(response).await;
    assert!(
        !body.contains("\"usage\":{\"prompt_tokens\""),
        "stream usage should be omitted unless requested: {body}"
    );
}

#[tokio::test]
async fn streaming_chat_does_not_synthesize_whitespace_usage() {
    let response = post_json(
        router_with_stub_without_stream_usage("ok"),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "one two three four"}],
            "stream": true,
            "stream_options": {"include_usage": true}
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert!(body.contains("data: [DONE]"), "missing DONE: {body}");
    assert!(
        !body.contains("\"usage\":{\"prompt_tokens\""),
        "server must not synthesize whitespace-count usage when engine stream omits usage: {body}"
    );
}

#[test]
fn stream_text_delta_handles_unicode_boundaries() {
    let mut sent_len = 0usize;
    assert_eq!(stream_text_delta("你好", &mut sent_len), "你好");
    assert_eq!(sent_len, "你好".len());
    assert_eq!(stream_text_delta("你好世界", &mut sent_len), "世界");
    assert_eq!(sent_len, "你好世界".len());
}

#[test]
fn stream_text_delta_recovers_from_non_boundary_offset() {
    let mut sent_len = 1usize;
    assert_eq!(stream_text_delta("你好", &mut sent_len), "");
    assert_eq!(sent_len, "你好".len());
}

#[tokio::test]
async fn stream_options_without_stream_is_invalid() {
    let request = chat_request(json!({"stream_options": {"include_usage": true}}));
    let err = chat_completions_handler(
        State(state_with_stub("unused")),
        HeaderMap::new(),
        Ok(Json(request)),
    )
    .await
    .expect_err("stream_options without stream should reject");
    let (status, body) = error_json(err).await;
    assert_eq!(status, AxumStatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["param"], "stream_options");
    assert_eq!(body["error"]["type"], "invalid_request_error");
}

#[tokio::test]
async fn unknown_stream_option_is_rejected_instead_of_ignored() {
    let response = post_json(
        router_with_stub("unused"),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": true,
            "stream_options": {"continuous_usage_stats": true}
        }),
    )
    .await;

    assert_eq!(response.status(), AxumStatusCode::BAD_REQUEST);
    let body = response_json(response).await;
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("invalid chat completions request"),
        "body: {body}"
    );
}
