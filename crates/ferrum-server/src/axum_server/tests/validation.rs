use super::*;

#[tokio::test]
async fn route_basic_chat_contract_uses_stub_engine() {
    let response = post_json(
        router_with_stub("hello"),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "Say hi"}],
            "max_tokens": 8,
            "temperature": 0.0
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_json(response).await;
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["choices"][0]["message"]["role"], "assistant");
    assert_eq!(body["choices"][0]["message"]["content"], "hello");
    assert_eq!(body["usage"]["prompt_tokens"], 7);
    assert_eq!(body["usage"]["completion_tokens"], 2);
}

#[tokio::test]
async fn route_rejects_non_object_stream_options() {
    for stream_options in [json!([]), json!("yes"), json!(42), json!(true)] {
        let response = post_json(
            router_with_stub("unused"),
            "/v1/chat/completions",
            json!({
                "model": "stub-model",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": true,
                "stream_options": stream_options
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
                .contains("stream_options must be a JSON object"),
            "body: {body}"
        );
    }
}

#[tokio::test]
async fn route_accepts_text_only_content_array() {
    let response = post_json(
        router_with_stub("ok"),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "say"},
                    {"type": "text", "text": "ok"}
                ]
            }]
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_json(response).await;
    assert_eq!(body["choices"][0]["message"]["content"], "ok");
}

#[tokio::test]
async fn route_chat_invalid_json_maps_to_openai_error() {
    let response = post_raw_json(router_with_stub("unused"), "/v1/chat/completions", "{").await;
    assert_eq!(response.status(), AxumStatusCode::BAD_REQUEST);
    let body = response_json(response).await;
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["param"], Value::Null);
    assert!(body["error"]["message"]
        .as_str()
        .unwrap()
        .contains("invalid chat completions request"));
}

#[tokio::test]
async fn route_rejects_logit_bias_with_openai_error_param() {
    let response = post_json(
        router_with_stub("unused"),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "hello"}],
            "logit_bias": {"1": 42.0}
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::BAD_REQUEST);
    let body = response_json(response).await;
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["param"], "logit_bias");
}

#[tokio::test]
async fn route_rejects_unsupported_tool_and_function_selection() {
    for (extra, param) in [
        (
            json!({
                "tools": [{
                    "type": "function",
                    "function": {"name": "weather", "parameters": {"type": "object"}}
                }],
                "tool_choice": {
                    "type": "function",
                    "function": {"name": "calendar"}
                }
            }),
            "tool_choice",
        ),
        (
            json!({
                "functions": [{"name": "weather", "parameters": {"type": "object"}}],
                "function_call": {"name": "calendar"}
            }),
            "function_call",
        ),
    ] {
        let mut body = json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "hello"}]
        });
        body.as_object_mut()
            .expect("object")
            .extend(extra.as_object().expect("extra object").clone());
        let response = post_json(router_with_stub("unused"), "/v1/chat/completions", body).await;
        assert_eq!(response.status(), AxumStatusCode::BAD_REQUEST);
        let body = response_json(response).await;
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert_eq!(body["error"]["param"], param);
    }
}

#[tokio::test]
async fn route_rejects_non_function_tools_with_openai_error_param() {
    let response = post_json(
        router_with_stub("unused"),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [{
                "type": "retrieval",
                "function": {"name": "search", "parameters": {"type": "object"}}
            }]
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::BAD_REQUEST);
    let body = response_json(response).await;
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["param"], "tools");
}

#[tokio::test]
async fn route_rejects_tool_choice_required_without_tools() {
    let response = post_json(
        router_with_stub("unused"),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "hello"}],
            "tool_choice": "required"
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::BAD_REQUEST);
    let body = response_json(response).await;
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["param"], "tool_choice");
}

#[tokio::test]
async fn route_rejects_unknown_response_format_type_with_openai_error_param() {
    let response = post_json(
        router_with_stub("unused"),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "hello"}],
            "response_format": {"type": "xml"}
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::BAD_REQUEST);
    let body = response_json(response).await;
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["param"], "response_format.type");
}

#[tokio::test]
async fn route_chat_engine_unavailable_maps_to_503() {
    let response = post_json(
        router_without_llm(),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "hello"}]
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::SERVICE_UNAVAILABLE);
    let body = response_json(response).await;
    assert_eq!(body["error"]["type"], "service_unavailable_error");
    assert_eq!(body["error"]["param"], Value::Null);
}

#[tokio::test]
async fn context_capacity_rejection_has_a_structured_code_on_openai_routes() {
    for stream in [false, true] {
        for (path, mut input) in [
            (
                "/v1/chat/completions",
                json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":100}),
            ),
            (
                "/v1/completions",
                json!({"prompt":"hello","max_tokens":100}),
            ),
            (
                "/v1/responses",
                json!({"input":"hello","max_output_tokens":100}),
            ),
        ] {
            input["model"] = json!("failing-model");
            input["stream"] = json!(stream);
            let router = AxumServer::from_llm(Arc::new(FailingLlm::context_length_exceeded()))
                .build_router()
                .unwrap();
            let response = post_json(router, path, input).await;
            assert_eq!(
                response.status(),
                AxumStatusCode::BAD_REQUEST,
                "{path}, stream={stream}"
            );
            let body = response_json(response).await;
            assert_eq!(body["error"]["code"], "context_length_exceeded", "{body}");
            assert_eq!(body["error"]["type"], "invalid_request_error");
            assert!(body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("500 input tokens + 100 output tokens"));
        }
    }
    let ordinary = server_error_from_ferrum_error(Error::request_validation("invalid parameter"))
        .into_response();
    assert_eq!(response_json(ordinary).await["error"]["code"], Value::Null);
}

#[tokio::test]
async fn route_chat_generation_failure_maps_to_500() {
    let response = post_json(
        router_with_failing_llm(),
        "/v1/chat/completions",
        json!({
            "model": "failing-model",
            "messages": [{"role": "user", "content": "hello"}]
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
async fn chat_rejects_n_not_one_with_openai_error_param() {
    let request = chat_request(json!({"n": 2}));
    let err = chat_completions_handler(
        State(state_with_stub("unused")),
        HeaderMap::new(),
        Ok(Json(request)),
    )
    .await
    .expect_err("n=2 should reject");
    let (status, body) = error_json(err).await;
    assert_eq!(status, AxumStatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["param"], "n");
}

#[tokio::test]
async fn chat_rejects_logit_bias_and_logprobs_explicitly() {
    for (extra, param) in [
        (json!({"logit_bias": {"1": 100.0}}), "logit_bias"),
        (json!({"logprobs": true}), "logprobs"),
        (json!({"top_logprobs": 2}), "top_logprobs"),
    ] {
        let request = chat_request(extra);
        let err = chat_completions_handler(
            State(state_with_stub("unused")),
            HeaderMap::new(),
            Ok(Json(request)),
        )
        .await
        .expect_err("unsupported field should reject");
        let (status, body) = error_json(err).await;
        assert_eq!(status, AxumStatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["param"], param);
        assert_eq!(body["error"]["type"], "invalid_request_error");
    }
}
