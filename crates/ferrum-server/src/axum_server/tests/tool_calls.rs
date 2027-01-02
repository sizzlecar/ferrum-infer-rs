use super::*;

#[tokio::test]
async fn route_chat_serializes_structured_tool_call_response() {
    let response = post_json(
        router_with_stub_api_response(
            "",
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
    let body = response_json(response).await;
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(
        body["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "weather"
    );
    assert_eq!(
        body["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
        "{\"city\":\"Paris\"}"
    );
}

#[tokio::test]
async fn route_chat_preserves_length_over_structured_tool_response() {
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
            "tools": [{
                "type": "function",
                "function": {"name": "weather", "parameters": {"type": "object"}}
            }],
            "tool_choice": "auto"
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_json(response).await;
    assert_eq!(body["choices"][0]["finish_reason"], "length");
    assert_eq!(body["choices"][0]["message"]["content"], generated);
    assert!(body["choices"][0]["message"]["tool_calls"].is_null());
}

#[tokio::test]
async fn route_chat_serializes_generated_tool_call_json_when_engine_returns_text_only() {
    let response = post_json(
            router_with_stub(
                r#"{"tool_calls":[{"id":"call_1","type":"function","function":{"name":"weather","arguments":{"city":"Paris"}}}]}"#,
            ),
            "/v1/chat/completions",
            json!({
                "model": "stub-model",
                "messages": [{"role": "user", "content": "Use the weather tool."}],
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
    let body = response_json(response).await;
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(body["choices"][0]["message"]["content"], "");
    assert_eq!(
        body["choices"][0]["message"]["tool_calls"][0]["id"],
        "call_1"
    );
    assert_eq!(
        body["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "weather"
    );
    assert_eq!(
        body["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
        "{\"city\":\"Paris\"}"
    );
}

#[tokio::test]
async fn route_chat_serializes_qwen3_function_parameters_tool_json() {
    let response = post_json(
        router_with_stub(r#"{"function":"get_weather","parameters":{"city":"北京","unit":"c"}}"#),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "北京现在天气怎么样？"}],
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
    let body = response_json(response).await;
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(body["choices"][0]["message"]["content"], "");
    assert_eq!(
        body["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "get_weather"
    );
    assert_eq!(
        body["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
        "{\"city\":\"北京\",\"unit\":\"c\"}"
    );
}

#[tokio::test]
async fn route_chat_uses_template_tool_protocol_for_function_parameter_xml() {
    let template = ModelChatTemplate::new(
            "{% if tools %}<tools>{{ tools | tojson }}</tools>Use <tool_call><function=name><parameter=key>value</parameter></function></tool_call>{% endif %}{% for message in messages %}{{ message.content }}{% endfor %}{% if add_generation_prompt %}<assistant>{% endif %}",
            "function-parameter-xml-template",
        );
    let response = post_json(
            router_with_stub_and_template(
                "<tool_call>\n<function=get_weather>\n<parameter=city>\n北京\n</parameter>\n<parameter=unit>\ncelsius\n</parameter>\n</function>\n</tool_call>",
                template,
            ),
            "/v1/chat/completions",
            json!({
                "model": "stub-model",
                "messages": [{"role": "user", "content": "请调用 get_weather 查询北京天气。"}],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "city": {"type": "string"},
                                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                            },
                            "required": ["city"]
                        }
                    }
                }]
            }),
        )
        .await;

    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_json(response).await;
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(
        body["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "get_weather"
    );
    assert_eq!(
        body["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
        "{\"city\":\"北京\",\"unit\":\"celsius\"}"
    );
}

fn xml_object_argument_tool_request(stream: bool) -> Value {
    json!({
        "model": "stub-model",
        "messages": [{"role": "user", "content": "Weather in Berlin with a forecast."}],
        "stream": stream,
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "$defs": {
                        "WeatherOptions": {
                            "type": "object",
                            "properties": {
                                "unit": {"type": "string"},
                                "include_forecast": {"type": "boolean"}
                            },
                            "required": ["unit", "include_forecast"],
                            "additionalProperties": false
                        }
                    },
                    "properties": {
                        "city": {"type": "string"},
                        "options": {"$ref": "#/$defs/WeatherOptions"}
                    },
                    "required": ["city", "options"],
                    "additionalProperties": false
                }
            }
        }]
    })
}

#[tokio::test]
async fn route_chat_decodes_xml_object_argument_through_local_schema_ref() {
    let template = ModelChatTemplate::new(
            "{% if tools %}<tool_call><function=name><parameter=key>value</parameter></function></tool_call>{% endif %}{% for message in messages %}{{ message.content }}{% endfor %}",
            "function-parameter-xml-template",
        );
    let response = post_json(
        router_with_stub_and_template(
            concat!(
                "<tool_call>\n",
                "<function=get_weather>\n",
                "<parameter=city>\nBerlin\n</parameter>\n",
                "<parameter=options>\n",
                "{\"unit\":\"celsius\",\"include_forecast\":true}\n",
                "</parameter>\n",
                "</function>\n",
                "</tool_call>",
            ),
            template,
        ),
        "/v1/chat/completions",
        xml_object_argument_tool_request(false),
    )
    .await;

    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_json(response).await;
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    let arguments = body["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
        .as_str()
        .and_then(|arguments| serde_json::from_str::<Value>(arguments).ok())
        .expect("tool arguments must contain one-decode structured JSON");
    assert_eq!(arguments["city"], json!("Berlin"));
    assert_eq!(
        arguments["options"],
        json!({"unit": "celsius", "include_forecast": true})
    );
}

#[tokio::test]
async fn route_chat_rejects_malformed_native_xml_object_argument() {
    let template = ModelChatTemplate::new(
            "{% if tools %}<tool_call><function=name><parameter=key>value</parameter></function></tool_call>{% endif %}{% for message in messages %}{{ message.content }}{% endfor %}",
            "function-parameter-xml-template",
        );
    let mut request = xml_object_argument_tool_request(false);
    request["tools"][0]["function"]["strict"] = json!(true);
    let response = post_json(
        router_with_stub_and_template(
            concat!(
                "<tool_call><function=get_weather>",
                "<parameter=city>Berlin</parameter>",
                "<parameter=options>{\"unit\":\"celsius\",</parameter>",
                "</function></tool_call>",
            ),
            template,
        ),
        "/v1/chat/completions",
        request,
    )
    .await;

    assert_eq!(response.status(), AxumStatusCode::INTERNAL_SERVER_ERROR);
    let body = response_json(response).await;
    assert_eq!(body["error"]["type"], "internal_server_error");
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("did not satisfy its schema")),
        "body: {body}"
    );
}

#[tokio::test]
async fn route_streaming_chat_rejects_malformed_native_xml_before_tool_delta() {
    let template = ModelChatTemplate::new(
            "{% if tools %}<tool_call><function=name><parameter=key>value</parameter></function></tool_call>{% endif %}{% for message in messages %}{{ message.content }}{% endfor %}",
            "function-parameter-xml-template",
        );
    let mut request = xml_object_argument_tool_request(true);
    request["tools"][0]["function"]["strict"] = json!(true);
    let response = post_json(
        router_with_stub_and_template(
            concat!(
                "<tool_call><function=get_weather>",
                "<parameter=city>Berlin</parameter>",
                "<parameter=options>{\"unit\":\"celsius\",</parameter>",
                "</function></tool_call>",
            ),
            template,
        ),
        "/v1/chat/completions",
        request,
    )
    .await;

    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert_eq!(body.matches("data: [DONE]").count(), 1, "body: {body}");
    assert!(
        body.contains(r#""error":{"#) && body.contains("did not satisfy its schema"),
        "stream must return a controlled schema error: {body}"
    );
    assert!(
        !body.contains(r#""tool_calls":[{"#),
        "invalid native arguments must not leak a tool delta: {body}"
    );
}

#[tokio::test]
async fn route_chat_parses_tool_call_from_reasoning_before_fake_tool_result_content() {
    let response = post_json(
            router_with_stub(
                "kaza\n\
                 {\"name\":\"get_weather\",\"arguments\":{\"city\":\"北京\",\"unit\":\"celsius\"}}\n\
                 </think>\n\
                 {\"name\":\"get_weather\",\"content\":{\"temperature\":25,\"condition\":\"晴\"}}\n\
                 {\"temperature\":25,\"condition\":\"晴\"}",
            ),
            "/v1/chat/completions",
            json!({
                "model": "stub-model",
                "messages": [{"role": "user", "content": "北京现在天气怎么样？请先调用工具。"}],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "city": {"type": "string"},
                                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                            },
                            "required": ["city"]
                        }
                    }
                }]
            }),
        )
        .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_json(response).await;
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(body["choices"][0]["message"]["content"], "");
    assert_eq!(
        body["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "get_weather"
    );
    assert_eq!(
        body["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
        "{\"city\":\"北京\",\"unit\":\"celsius\"}"
    );
}

#[tokio::test]
async fn route_chat_prefers_reasoning_tool_call_over_empty_visible_arguments() {
    let response = post_json(
            router_with_stub(
                "{\"name\":\"get_weather\",\"arguments\":{\"city\":\"北京\",\"unit\":\"celsius\"}}\n\
                 </think>\n\
                 {\"name\":\"get_weather\",\"arguments\":{}}",
            ),
            "/v1/chat/completions",
            json!({
                "model": "stub-model",
                "messages": [{"role": "user", "content": "北京现在天气怎么样？请先调用 get_weather 工具。"}],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "city": {"type": "string"},
                                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                            },
                            "required": ["city"]
                        }
                    }
                }]
            }),
        )
        .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_json(response).await;
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(
        body["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "get_weather"
    );
    assert_eq!(
        body["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
        "{\"city\":\"北京\",\"unit\":\"celsius\"}"
    );
}

#[tokio::test]
async fn route_chat_honors_specific_tool_choice_for_generated_tool_call_json() {
    let response = post_json(
        router_with_stub(r#"{"name":"weather","arguments":{"city":"Paris"}}"#),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "Use the selected tool."}],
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
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_json(response).await;
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(
        body["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "weather"
    );

    let response = post_json(
        router_with_stub(r#"{"name":"calendar","arguments":{}}"#),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "Use the selected tool."}],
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
    .await;
    assert_eq!(response.status(), AxumStatusCode::BAD_REQUEST);
    let body = response_json(response).await;
    assert_eq!(body["error"]["param"], "tool_choice");
    assert_eq!(body["error"]["type"], "invalid_request_error");
}

#[tokio::test]
async fn route_chat_specific_tool_choice_wraps_generated_arguments() {
    let response = post_json(
        router_with_stub(r#"{"city":"Paris"}"#),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "Use the selected tool."}],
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
            "tool_choice": {
                "type": "function",
                "function": {"name": "weather"}
            }
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_json(response).await;
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(body["choices"][0]["message"]["content"], "");
    assert_eq!(
        body["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "weather"
    );
    assert_eq!(
        body["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
        "{\"city\":\"Paris\"}"
    );
}

#[tokio::test]
async fn route_chat_tool_choice_none_keeps_generated_tool_json_as_content() {
    let generated = r#"{"name":"weather","arguments":{"city":"Paris"}}"#;
    let response = post_json(
        router_with_stub(generated),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "Do not use tools."}],
            "tools": [{
                "type": "function",
                "function": {"name": "weather", "parameters": {"type": "object"}}
            }],
            "tool_choice": "none"
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_json(response).await;
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(body["choices"][0]["message"]["content"], generated);
    assert!(body["choices"][0]["message"]["tool_calls"].is_null());
}

#[tokio::test]
async fn route_chat_tool_choice_required_wraps_generated_arguments() {
    let response = post_json(
        router_with_stub(r#"{"city":"Paris"}"#),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "Use a tool."}],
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
            "tool_choice": "required"
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_json(response).await;
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(body["choices"][0]["message"]["content"], "");
    assert_eq!(
        body["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "weather"
    );
    assert_eq!(
        body["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
        "{\"city\":\"Paris\"}"
    );
}

#[tokio::test]
async fn route_chat_required_tool_takes_priority_over_strict_response_format() {
    let response = post_json(
        router_with_stub(r#"{"city":"Paris"}"#),
        "/v1/chat/completions",
        required_tool_with_strict_response_format_request(false),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_json(response).await;
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(body["choices"][0]["message"]["content"], "");
    assert_eq!(
        body["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "weather"
    );
    assert_eq!(
        body["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
        r#"{"city":"Paris"}"#
    );
}

#[tokio::test]
async fn route_chat_required_tool_rejects_arguments_that_violate_const_schema() {
    let response = post_json(
        router_with_stub(r#"{"city":"London"}"#),
        "/v1/chat/completions",
        required_tool_with_strict_response_format_request(false),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::INTERNAL_SERVER_ERROR);
    let body = response_json(response).await;
    assert_eq!(body["error"]["type"], "internal_server_error");
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("did not satisfy its schema")),
        "body: {body}"
    );
}

#[tokio::test]
async fn route_streaming_required_tool_takes_priority_over_strict_response_format() {
    let response = post_json(
        router_with_stub(r#"{"city":"Paris"}"#),
        "/v1/chat/completions",
        required_tool_with_strict_response_format_request(true),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert_eq!(body.matches("data: [DONE]").count(), 1, "body: {body}");
    assert!(
        body.contains(r#""finish_reason":"tool_calls""#),
        "tool priority must finish with tool_calls: {body}"
    );
    assert!(
        body.contains(r#""name":"weather""#)
            && body.contains(r#""arguments":"{\"city\":\"Paris\"}""#),
        "stream must carry the reconstructed tool call: {body}"
    );
    assert_eq!(
        body.matches(r#""usage":{"#).count(),
        1,
        "stream must carry exactly one usage row: {body}"
    );
    assert!(
        !body.contains("strict json_schema") && !body.contains("invalid JSON"),
        "dormant content schema must not reject a required tool call: {body}"
    );
}

#[tokio::test]
async fn route_chat_tool_choice_required_errors_without_valid_tool_call() {
    let response = post_json(
        router_with_stub("plain answer"),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "Use a tool."}],
            "tools": [{
                "type": "function",
                "function": {"name": "weather", "parameters": {"type": "object"}}
            }],
            "tool_choice": "required"
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::BAD_REQUEST);
    let body = response_json(response).await;
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["param"], "tool_choice");
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("required tool_choice")),
        "body: {body}"
    );
}

#[tokio::test]
async fn route_chat_serializes_generated_legacy_function_call_when_engine_returns_text_only() {
    let response = post_json(
        router_with_stub(r#"{"function_call":{"name":"weather","arguments":{"city":"Paris"}}}"#),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "Use the weather function."}],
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
    let body = response_json(response).await;
    assert_eq!(body["choices"][0]["finish_reason"], "function_call");
    assert_eq!(body["choices"][0]["message"]["content"], "");
    assert_eq!(
        body["choices"][0]["message"]["function_call"]["name"],
        "weather"
    );
    assert_eq!(
        body["choices"][0]["message"]["function_call"]["arguments"],
        "{\"city\":\"Paris\"}"
    );
}

#[tokio::test]
async fn route_chat_serializes_legacy_function_call_response() {
    let response = post_json(
        router_with_stub_api_response(
            "",
            ferrum_types::ApiResponse::Chat(ferrum_types::ApiChatResponse {
                message: ferrum_types::ApiChatMessage {
                    role: ferrum_types::ApiMessageRole::Assistant,
                    content: String::new(),
                    name: None,
                    tool_calls: vec![],
                    tool_call_id: None,
                    function_call: Some(ferrum_types::ApiFunctionCall {
                        name: "weather".to_string(),
                        arguments: "{\"city\":\"Paris\"}".to_string(),
                    }),
                },
                finish_reason: Some("function_call".to_string()),
            }),
        ),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "Use the weather function."}],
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
    let body = response_json(response).await;
    assert_eq!(body["choices"][0]["finish_reason"], "function_call");
    assert_eq!(
        body["choices"][0]["message"]["function_call"]["name"],
        "weather"
    );
    assert_eq!(
        body["choices"][0]["message"]["function_call"]["arguments"],
        "{\"city\":\"Paris\"}"
    );
}
