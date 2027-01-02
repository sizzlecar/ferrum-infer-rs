use super::*;

#[tokio::test]
async fn route_streaming_chat_serializes_generated_tool_call_delta() {
    let response = post_json(
            router_with_stub(
                r#"{"tool_calls":[{"id":"call_1","type":"function","function":{"name":"weather","arguments":{"city":"Paris"}}}]}"#,
            ),
            "/v1/chat/completions",
            json!({
                "model": "stub-model",
                "messages": [{"role": "user", "content": "Use the weather tool."}],
                "stream": true,
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "weather",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"]
                        }
                    }
                }],
                "tool_choice": "auto"
            }),
        )
        .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert!(body.contains("data: [DONE]"), "missing DONE: {body}");
    assert!(
        body.contains(r#""finish_reason":"tool_calls""#),
        "stream should finish with tool_calls: {body}"
    );
    assert!(
            body.contains(r#""tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"weather""#),
            "stream should emit OpenAI tool_calls delta with index: {body}"
        );
    assert!(
        body.contains(r#""arguments":"{\"city\":\"Paris\"}""#),
        "tool arguments should be serialized as JSON string: {body}"
    );
    assert!(
        !body.contains(r#""content":"{\"tool_calls\""#),
        "raw tool-call JSON should not be streamed as assistant content: {body}"
    );
}

#[tokio::test]
async fn route_streaming_chat_serializes_qwen3_function_parameters_tool_delta() {
    let response = post_json(
        router_with_stub(r#"{"function":"get_weather","parameters":{"city":"深圳","unit":"c"}}"#),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "深圳天气？"}],
            "stream": true,
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "unit": {"type": "string", "enum": ["c", "f"]}
                        },
                        "required": ["city"]
                    }
                }
            }],
            "tool_choice": "auto"
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert!(body.contains("data: [DONE]"), "missing DONE: {body}");
    assert!(
        body.contains(r#""finish_reason":"tool_calls""#),
        "stream should finish with tool_calls: {body}"
    );
    assert!(
        body.contains(
            r#""function":{"name":"get_weather","arguments":"{\"city\":\"深圳\",\"unit\":\"c\"}"}"#
        ),
        "stream should emit parsed Qwen3 function parameters as tool args: {body}"
    );
    assert!(
        !body.contains(r#""content":"{\"function\""#),
        "raw Qwen3 tool JSON should not leak as assistant content: {body}"
    );
}

#[tokio::test]
async fn route_streaming_chat_preserves_opencode_edit_xml_whitespace() {
    let template = ModelChatTemplate::new(
            "{% if tools %}<tool_call><function=name><parameter=key>value</parameter></function></tool_call>{% endif %}{% for message in messages %}{{ message.content }}{% endfor %}",
            "function-parameter-xml-template",
        );
    let generated = concat!(
        "<tool_call>\n",
        "<function=edit>\n",
        "<parameter=filePath>\n",
        "/workspace/src/main.rs\n",
        "</parameter>\n",
        "<parameter=oldString>\n",
        "    if x:\n",
        "        return 1\n",
        "\n",
        "</parameter>\n",
        "<parameter=newString>\n",
        "    if x:\n",
        "        return 2\n",
        "\n",
        "</parameter>\n",
        "<parameter=replaceAll>\n",
        "true\n",
        "</parameter>\n",
        "</function>\n",
        "</tool_call>",
    );
    let response = post_json(
        router_with_stub_and_template(generated, template),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "Replace the code."}],
            "stream": true,
            "tools": [{
                "type": "function",
                "function": {
                    "name": "edit",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "filePath": {"type": "string"},
                            "oldString": {"type": "string"},
                            "newString": {"type": "string"},
                            "replaceAll": {"type": "boolean"}
                        },
                        "required": ["filePath", "oldString", "newString"]
                    }
                }
            }]
        }),
    )
    .await;

    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert!(body.contains("data: [DONE]"), "missing DONE: {body}");
    assert!(
        body.contains(r#"\"oldString\":\"    if x:\\n        return 1\\n\""#),
        "stream must preserve exact code whitespace in tool arguments: {body}"
    );
    assert!(
        body.contains(r#"\"replaceAll\":true"#),
        "stream must preserve the boolean tool argument type: {body}"
    );
}

#[tokio::test]
async fn route_streaming_chat_honors_specific_tool_choice_for_generated_tool_call_delta() {
    let request = |generated: &'static str| {
        post_json(
            router_with_stub(generated),
            "/v1/chat/completions",
            json!({
                "model": "stub-model",
                "messages": [{"role": "user", "content": "Use the selected tool."}],
                "stream": true,
                "tools": [
                    {
                        "type": "function",
                        "function": {"name": "weather", "parameters": {"type": "object"}}
                    },
                    {
                        "type": "function",
                        "function": {"name": "calendar", "parameters": {"type": "object"}}
                    }
                ],
                "tool_choice": {
                    "type": "function",
                    "function": {"name": "weather"}
                }
            }),
        )
    };

    let response = request(r#"{"name":"weather","arguments":{"city":"Paris"}}"#).await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert!(body.contains("data: [DONE]"), "missing DONE: {body}");
    assert!(
        body.contains(r#""finish_reason":"tool_calls""#),
        "selected tool should finish with tool_calls: {body}"
    );
    assert!(
        body.contains(r#""function":{"name":"weather","arguments":"{\"city\":\"Paris\"}"}"#),
        "selected tool should stream as tool_calls delta: {body}"
    );

    let response = request(r#"{"name":"calendar","arguments":{}}"#).await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert!(
        body.contains(r#""error":{"message":"model output did not satisfy required tool_choice""#),
        "selected-tool stream should reject unselected tool output: {body}"
    );
    assert!(
        !body.contains(r#""finish_reason":"tool_calls""#),
        "unselected tool JSON must not become tool_calls: {body}"
    );
}

#[tokio::test]
async fn route_streaming_chat_prefers_chunk_api_response_for_tool_delta() {
    let response = post_json(
        router_with_stub_api_response(
            "raw text that should not stream",
            ferrum_types::ApiResponse::Chat(ferrum_types::ApiChatResponse {
                message: ferrum_types::ApiChatMessage {
                    role: ferrum_types::ApiMessageRole::Assistant,
                    content: String::new(),
                    name: None,
                    tool_calls: vec![ferrum_types::ApiToolCall {
                        id: "call_1".to_string(),
                        tool_type: "function".to_string(),
                        function: ferrum_types::ApiFunctionCall {
                            name: "weather".to_string(),
                            arguments: "{\"city\":\"Paris\"}".to_string(),
                        },
                    }],
                    tool_call_id: None,
                    function_call: None,
                },
                finish_reason: Some("tool_calls".to_string()),
            }),
        ),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "Use the weather tool."}],
            "stream": true,
            "tools": [{
                "type": "function",
                "function": {"name": "weather", "parameters": {"type": "object"}}
            }],
            "tool_choice": "auto"
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert!(body.contains("data: [DONE]"), "missing DONE: {body}");
    assert!(
        body.contains(r#""finish_reason":"tool_calls""#),
        "stream should finish with tool_calls: {body}"
    );
    assert!(
        body.contains(r#""tool_calls":[{"index":0,"id":"call_1""#),
        "stream should emit tool_calls from chunk api_response: {body}"
    );
    assert!(
        !body.contains("raw text that should not stream"),
        "structured api_response should suppress raw generated text in tool-call stream: {body}"
    );
}

#[tokio::test]
async fn route_streaming_chat_preserves_length_over_structured_tool_response() {
    let generated = r#"{"name":"weather","arguments":{"city":"Paris"}}"#;
    let response = post_json(
        router_with_stub_api_response_and_finish_reason(
            generated,
            weather_tool_api_response(),
            FinishReason::Length,
        ),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "Use the weather tool."}],
            "stream": true,
            "tools": [{
                "type": "function",
                "function": {"name": "weather", "parameters": {"type": "object"}}
            }],
            "tool_choice": "auto"
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert!(body.contains("data: [DONE]"), "missing DONE: {body}");
    assert!(
        body.contains(r#""finish_reason":"length""#),
        "stream must preserve the engine terminal reason: {body}"
    );
    assert!(
        !body.contains(r#""finish_reason":"tool_calls""#),
        "length must not be relabeled as tool_calls: {body}"
    );
}

#[tokio::test]
async fn route_streaming_chat_tool_choice_required_errors_without_leaking_content() {
    let response = post_json(
        router_with_stub("plain answer"),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "Use a tool."}],
            "stream": true,
            "tools": [{
                "type": "function",
                "function": {"name": "weather", "parameters": {"type": "object"}}
            }],
            "tool_choice": "required"
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert_eq!(body.matches("data: [DONE]").count(), 1, "body: {body}");
    assert!(
        body.contains(r#""error":{"message":"model output did not satisfy required tool_choice""#),
        "stream should emit OpenAI error envelope: {body}"
    );
    assert!(
        body.contains(r#""type":"invalid_request_error""#),
        "stream should use invalid_request_error: {body}"
    );
    assert!(
        body.contains(r#""param":"tool_choice""#),
        "stream should include tool_choice param: {body}"
    );
    assert!(
        !body.contains(r#""content":"plain answer""#),
        "required stream must not leak invalid content before validation: {body}"
    );
}

#[tokio::test]
async fn route_streaming_chat_tool_request_falls_back_to_content_when_no_tool_call() {
    let response = post_json(
        router_with_stub("plain answer"),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "Use the weather tool if needed."}],
            "stream": true,
            "tools": [{
                "type": "function",
                "function": {"name": "weather", "parameters": {"type": "object"}}
            }],
            "tool_choice": "auto"
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert!(
        body.contains(r#""content":"plain answer""#),
        "plain content should still stream when no tool call is generated: {body}"
    );
    assert!(
        body.contains(r#""finish_reason":"stop""#),
        "plain content should keep normal finish reason: {body}"
    );
    assert!(
        !body.contains(r#""tool_calls""#),
        "fallback content should not synthesize tool_calls: {body}"
    );
}

#[tokio::test]
async fn route_streaming_chat_serializes_generated_legacy_function_call_delta() {
    let response = post_json(
        router_with_stub(r#"{"function_call":{"name":"weather","arguments":{"city":"Paris"}}}"#),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "Use the weather function."}],
            "stream": true,
            "functions": [{
                "name": "weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }
            }],
            "function_call": "auto"
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert!(body.contains("data: [DONE]"), "missing DONE: {body}");
    assert!(
        body.contains(r#""finish_reason":"function_call""#),
        "stream should finish with function_call: {body}"
    );
    assert!(
        body.contains(r#""function_call":{"name":"weather","arguments":"{\"city\":\"Paris\"}"}"#),
        "stream should emit OpenAI legacy function_call delta: {body}"
    );
    assert!(
        !body.contains(r#""content":"{\"function_call\""#),
        "raw function-call JSON should not be streamed as assistant content: {body}"
    );
}

#[tokio::test]
async fn route_streaming_chat_honors_specific_legacy_function_call_delta() {
    let request = |generated: &'static str| {
        post_json(
            router_with_stub(generated),
            "/v1/chat/completions",
            json!({
                "model": "stub-model",
                "messages": [{"role": "user", "content": "Use the selected function."}],
                "stream": true,
                "functions": [
                    {"name": "weather", "parameters": {"type": "object"}},
                    {"name": "calendar", "parameters": {"type": "object"}}
                ],
                "function_call": {"name": "weather"}
            }),
        )
    };

    let response =
        request(r#"{"function_call":{"name":"weather","arguments":{"city":"Paris"}}}"#).await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert!(body.contains("data: [DONE]"), "missing DONE: {body}");
    assert!(
        body.contains(r#""finish_reason":"function_call""#),
        "selected function should finish with function_call: {body}"
    );
    assert!(
        body.contains(r#""function_call":{"name":"weather","arguments":"{\"city\":\"Paris\"}"}"#),
        "selected function should stream as function_call delta: {body}"
    );

    let response = request(r#"{"function_call":{"name":"calendar","arguments":{}}}"#).await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert!(
        body.contains(
            r#""content":"{\"function_call\":{\"name\":\"calendar\",\"arguments\":{}}}""#
        ),
        "unselected function JSON should stream as ordinary content: {body}"
    );
    assert!(
        body.contains(r#""finish_reason":"stop""#),
        "unselected function JSON should keep normal stop finish: {body}"
    );
    assert!(
        !body.contains(r#""finish_reason":"function_call""#),
        "unselected function JSON must not become function_call: {body}"
    );
}
