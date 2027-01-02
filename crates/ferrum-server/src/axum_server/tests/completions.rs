use super::*;

#[tokio::test]
async fn route_completions_engine_unavailable_maps_to_503() {
    let response = post_json(
        router_without_llm(),
        "/v1/completions",
        json!({
            "model": "stub-model",
            "prompt": "complete me"
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::SERVICE_UNAVAILABLE);
    let body = response_json(response).await;
    assert_eq!(body["error"]["type"], "service_unavailable_error");
    assert_eq!(body["error"]["param"], Value::Null);
}

#[tokio::test]
async fn route_completions_generation_failure_maps_to_500() {
    let response = post_json(
        router_with_failing_llm(),
        "/v1/completions",
        json!({
            "model": "failing-model",
            "prompt": "complete me"
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::INTERNAL_SERVER_ERROR);
    let body = response_json(response).await;
    assert_eq!(body["error"]["type"], "internal_server_error");
    assert!(body["error"]["message"]
        .as_str()
        .unwrap()
        .contains("stub generation failed"));
}

#[tokio::test]
async fn route_completions_stream_start_failure_maps_to_500_before_sse() {
    let response = post_json(
        router_with_failing_llm(),
        "/v1/completions",
        json!({
            "model": "failing-model",
            "prompt": "complete me",
            "stream": true
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::INTERNAL_SERVER_ERROR);
    let body = response_json(response).await;
    assert_eq!(body["error"]["type"], "internal_server_error");
    assert!(body["error"]["message"]
        .as_str()
        .unwrap()
        .contains("stub stream failed"));
}

#[tokio::test]
async fn route_completions_known_error_bypasses_full_encoded_pool() {
    use futures::FutureExt;
    let budget = ferrum_output::OutputBudget::new(ferrum_types::OutputConfig {
        encoded_bytes_total: 8,
        max_event_bytes: 8,
        ..Default::default()
    })
    .unwrap();
    let session = budget.try_open_session().unwrap();
    let held = session.reserve_encoded(8).await.unwrap();
    let engine = FailingLlm {
        output_session: Some(session),
        ..FailingLlm::after_stream_start()
    };
    let router = AxumServer::from_llm(Arc::new(engine))
        .build_router()
        .unwrap();
    let response = post_json(
        router,
        "/v1/completions",
        json!({
            "model": "failing-model", "prompt": "complete me", "stream": true
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let mut body = response.into_body().into_data_stream();
    let frame = body
        .next()
        .now_or_never()
        .expect("known failure cannot await normal credit")
        .unwrap()
        .unwrap();
    let wire = std::str::from_utf8(&frame).unwrap();
    assert_openai_stream_error(wire, "stub stream chunk failed");
    assert!(wire.ends_with("data: [DONE]\n\n"));
    assert_eq!(wire.matches("[DONE]").count(), 1);
    assert_eq!(budget.usage().encoded_bytes, 8);
    assert_eq!(budget.usage().control_bytes, frame.len());
    assert!(body.next().now_or_never().unwrap().is_none());
    drop(body);
    drop(frame);
    drop(held);
    assert_eq!(budget.usage().control_bytes, 0);
    assert_eq!(budget.usage().sessions, 0);
}

#[tokio::test]
async fn route_completions_stream_chunk_failure_emits_openai_error_event() {
    let response = post_json(
        router_with_stream_chunk_failing_llm(),
        "/v1/completions",
        json!({
            "model": "failing-model",
            "prompt": "complete me",
            "stream": true
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert_openai_stream_error(&body, "stub stream chunk failed");
}

#[tokio::test]
async fn route_completions_contract_uses_stub_engine() {
    let response = post_json(
        router_with_stub("done"),
        "/v1/completions",
        json!({
            "model": "stub-model",
            "prompt": "complete me",
            "max_tokens": 8,
            "temperature": 0.0
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_json(response).await;
    assert_eq!(body["object"], "text_completion");
    assert_eq!(body["choices"][0]["text"], "done");
    assert_eq!(body["usage"]["prompt_tokens"], 7);
    assert_eq!(body["usage"]["completion_tokens"], 2);
}

#[tokio::test]
async fn route_completions_public_alias_maps_to_internal_model() {
    let engine = Arc::new(CapturingLlm::new());
    let registry = ServedModelRegistry::try_new(
        "qwen3",
        ServedModelKind::Llm,
        vec!["served-alias".to_string()],
        vec![],
    )
    .unwrap();
    let router = AxumServer::from_llm(engine.clone())
        .with_served_model_registry(registry)
        .build_router()
        .unwrap();
    let response = post_json(
        router,
        "/v1/completions",
        json!({"model": "served-alias", "prompt": "complete me"}),
    )
    .await;

    assert_eq!(response.status(), AxumStatusCode::OK);
    assert_eq!(response_json(response).await["model"], "served-alias");
    assert_eq!(engine.last_request().model_id, ModelId::new("qwen3"));
}

#[tokio::test]
async fn route_completions_streaming_contract_uses_stub_engine() {
    let response = post_json(
        router_with_stub("done"),
        "/v1/completions",
        json!({
            "model": "stub-model",
            "prompt": "complete me",
            "max_tokens": 8,
            "temperature": 0.0,
            "stream": true
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert!(body.contains("data: [DONE]"), "missing DONE: {body}");
    assert!(
        body.contains("\"object\":\"text_completion\""),
        "missing completion chunk: {body}"
    );
    assert!(body.contains("\"text\":\"done\""), "missing text: {body}");
    assert!(
        body.contains("\"choices\":[],\"usage\""),
        "missing separate usage chunk: {body}"
    );
    assert!(
        body.contains("\"prompt_tokens\":5"),
        "stream usage should come from engine token usage: {body}"
    );
    assert!(
        body.contains("\"completion_tokens\":1"),
        "stream completion usage should come from engine token usage: {body}"
    );
}

#[tokio::test]
async fn route_completions_stream_waits_for_separate_final_usage_at_max_tokens() {
    let response = post_json(
        router_with_stub_separate_final_stream_chunk(&["do", "ne"]),
        "/v1/completions",
        json!({
            "model": "stub-model",
            "prompt": "complete me",
            "max_tokens": 2,
            "temperature": 0.0,
            "stream": true
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert_eq!(body.matches("data: [DONE]").count(), 1, "body: {body}");
    assert!(
        body.contains("\"text\":\"do\""),
        "missing first chunk: {body}"
    );
    assert!(
        body.contains("\"text\":\"ne\""),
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
async fn route_completions_invalid_json_maps_to_openai_error() {
    let response = post_raw_json(router_with_stub("unused"), "/v1/completions", "{").await;
    assert_eq!(response.status(), AxumStatusCode::BAD_REQUEST);
    let body = response_json(response).await;
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["param"], Value::Null);
    assert!(body["error"]["message"]
        .as_str()
        .unwrap()
        .contains("invalid completions request"));
}

#[tokio::test]
async fn route_completions_rejects_unsupported_fields_explicitly() {
    for (extra, param) in [
        (json!({"n": 2}), "n"),
        (json!({"logprobs": 3}), "logprobs"),
        (json!({"logit_bias": {"42": 1.0}}), "logit_bias"),
    ] {
        let mut body = json!({
            "model": "stub-model",
            "prompt": "complete me"
        });
        body.as_object_mut()
            .expect("object")
            .extend(extra.as_object().expect("extra object").clone());
        let response = post_json(router_with_stub("unused"), "/v1/completions", body).await;
        assert_eq!(response.status(), AxumStatusCode::BAD_REQUEST);
        let body = response_json(response).await;
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert_eq!(body["error"]["param"], param);
    }
}

#[tokio::test]
async fn streaming_completions_do_not_synthesize_whitespace_usage() {
    let response = post_json(
        router_with_stub_without_stream_usage("done"),
        "/v1/completions",
        json!({
            "model": "stub-model",
            "prompt": "one two three four",
            "stream": true
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert!(body.contains("data: [DONE]"), "missing DONE: {body}");
    assert!(
        !body.contains("\"usage\":{\"prompt_tokens\""),
        "server must not synthesize whitespace-count completion usage: {body}"
    );
}

#[tokio::test]
async fn completions_endpoint_uses_stub_engine() {
    let request = CompletionsRequest {
        model: "stub-model".to_string(),
        prompt: CompletionPrompt::Text("complete me".to_string()),
        max_tokens: Some(8),
        temperature: Some(0.0),
        top_p: None,
        n: None,
        stream: None,
        stop: None,
        logprobs: None,
        logit_bias: None,
    };
    let response = completions_handler(State(state_with_stub("done")), Ok(Json(request)))
        .await
        .expect("completion response");
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_json(response).await;
    assert_eq!(body["object"], "text_completion");
    assert_eq!(body["choices"][0]["text"], "done");
    assert_eq!(body["usage"]["prompt_tokens"], 7);
    assert_eq!(body["usage"]["completion_tokens"], 2);
}

#[tokio::test]
async fn route_completions_rejects_non_string_prompt_with_field_param() {
    for prompt in [
        json!(["a", "b"]),
        json!({"text": "complete me"}),
        Value::Null,
    ] {
        let response = post_json(
            router_with_stub("unused"),
            "/v1/completions",
            json!({
                "model": "stub-model",
                "prompt": prompt
            }),
        )
        .await;
        assert_eq!(response.status(), AxumStatusCode::BAD_REQUEST);
        let body = response_json(response).await;
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert_eq!(body["error"]["param"], "prompt");
    }

    let response = post_json(
        router_with_stub("unused"),
        "/v1/completions",
        json!({"model": "stub-model"}),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::BAD_REQUEST);
    let body = response_json(response).await;
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["param"], "prompt");
}
