use super::*;

#[tokio::test]
async fn json_object_rejects_markdown_fence_instead_of_repairing() {
    let request = chat_request(json!({
        "response_format": {"type": "json_object"}
    }));
    let err = chat_completions_handler(
        State(state_with_stub("```json\n{\"answer\":\"yes\"}\n```")),
        HeaderMap::new(),
        Ok(Json(request)),
    )
    .await
    .expect_err("fenced json_object must fail");
    let (status, body) = error_json(err).await;
    assert_eq!(status, AxumStatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(body["error"]["type"], "internal_server_error");
    assert!(body["error"]["message"]
        .as_str()
        .unwrap_or_default()
        .contains("response_format.json_object: invalid JSON"));
}

#[tokio::test]
async fn streaming_json_object_buffers_thinking_and_emits_clean_json_content() {
    let response = post_json(
        router_with_stub_stream_chunks(&[
            "<think>\n好的，我需要输出 JSON。",
            "\n</think>\n\n",
            "{\"name\":\"李四\",\"age\":30}",
        ]),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "输出JSON(name,age)：李四,30岁"}],
            "stream": true,
            "response_format": {"type": "json_object"}
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert!(body.contains("data: [DONE]"), "missing DONE: {body}");
    assert!(
        body.contains(r#""content":"{\"name\":\"李四\",\"age\":30}""#),
        "stream should emit clean JSON content: {body}"
    );
    assert!(
        body.contains(r#""reasoning":"\n好的，我需要输出 JSON。\n""#),
        "stream should keep thinking in reasoning field: {body}"
    );
    assert!(
        !body.contains(r#""content":"<think"#)
            && !body.contains(r#""content":"好的"#)
            && !body.contains(r#""content":"我需要"#),
        "thinking text must not leak as streamed content: {body}"
    );
}

#[tokio::test]
async fn json_object_preserves_literal_think_tags_after_prompt_opened_reasoning_sync() {
    let response = post_json(
        router_with_stub_and_template(
            "reason</think>\n{\"text\":\"<think>literal</think>\"}",
            prompt_opened_literal_json_template(),
        ),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "Return a JSON object."}],
            "response_format": {"type": "json_object"}
        }),
    )
    .await;
    let status = response.status();
    let body = response_json(response).await;
    assert_eq!(status, AxumStatusCode::OK, "{body}");
    assert!(body.get("error").is_none(), "{body}");
    let message = &body["choices"][0]["message"];
    assert_eq!(message["content"], r#"{"text":"<think>literal</think>"}"#);
    assert_eq!(message["reasoning"], "reason");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
}

#[tokio::test]
async fn json_object_preserves_literal_think_tags_after_prompt_opened_reasoning_sse() {
    for chunks in [
        vec!["reason</think>\n{\"text\":\"<think>literal</think>\"}"],
        vec![
            "reason</thi",
            "nk>\n{\"text\":\"<thi",
            "nk>literal</thi",
            "nk>\"}",
        ],
    ] {
        let router = AxumServer::from_llm(Arc::new(StubLlm::with_stream_chunks(&chunks)))
            .with_prompt_template(Some(prompt_opened_literal_json_template()))
            .build_router()
            .unwrap();
        let response = post_json(
            router,
            "/v1/chat/completions",
            json!({
                "model": "stub-model",
                "messages": [{"role": "user", "content": "Return a JSON object."}],
                "stream": true,
                "stream_options": {"include_usage": true},
                "response_format": {"type": "json_object"}
            }),
        )
        .await;
        let status = response.status();
        let body = response_text(response).await;
        assert_eq!(status, AxumStatusCode::OK, "{body}");
        let normalized = body.replace("\r\n", "\n");
        assert_eq!(normalized.matches("data: [DONE]").count(), 1, "{body}");
        assert!(normalized.ends_with("data: [DONE]\n\n"), "{body}");
        let events = responses_sse_json_events(&body);
        assert!(
            events.iter().all(|event| event.get("error").is_none()),
            "{body}"
        );
        let content: String = events
            .iter()
            .filter_map(|event| event["choices"][0]["delta"]["content"].as_str())
            .collect();
        let reasoning: String = events
            .iter()
            .filter_map(|event| event["choices"][0]["delta"]["reasoning"].as_str())
            .collect();
        assert_eq!(content, r#"{"text":"<think>literal</think>"}"#);
        assert_eq!(reasoning, "reason");
        assert_eq!(
            serde_json::from_str::<Value>(&content).expect("intact JSON body"),
            json!({"text": "<think>literal</think>"})
        );
        let terminals: Vec<_> = events
            .iter()
            .enumerate()
            .filter(|(_, event)| !event["choices"][0]["finish_reason"].is_null())
            .collect();
        assert_eq!(terminals.len(), 1, "{body}");
        let (terminal_index, terminal) = terminals[0];
        assert_eq!(terminal["choices"][0]["finish_reason"], "stop");
        for event in &events[terminal_index..] {
            for field in ["content", "reasoning", "reasoning_content"] {
                assert!(
                    event["choices"][0]["delta"][field]
                        .as_str()
                        .unwrap_or_default()
                        .is_empty(),
                    "payload after terminal: {event}"
                );
            }
        }
        let usages: Vec<_> = events
            .iter()
            .enumerate()
            .filter(|(_, event)| !event["usage"].is_null())
            .collect();
        assert_eq!(usages.len(), 1, "{body}");
        let (usage_index, usage) = usages[0];
        assert!(terminal_index < usage_index, "{body}");
        assert_eq!(usage_index, events.len() - 1, "usage must be last: {body}");
        assert_eq!(usage["choices"], json!([]));
    }
}

#[tokio::test]
async fn json_object_rejects_non_json_model_output() {
    let request = chat_request(json!({
        "response_format": {"type": "json_object"}
    }));
    let err = chat_completions_handler(
        State(state_with_stub("not json")),
        HeaderMap::new(),
        Ok(Json(request)),
    )
    .await
    .expect_err("invalid json_object must fail");
    let (status, body) = error_json(err).await;
    assert_eq!(status, AxumStatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(body["error"]["type"], "internal_server_error");
    assert!(body["error"]["message"]
        .as_str()
        .unwrap_or_default()
        .contains("response_format.json_object"));
}

#[test]
fn one_of_strict_json_schema_reaches_hard_decoder() {
    let request = chat_request(json!({
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "unsupported",
                "strict": true,
                "schema": {"oneOf": [{"type": "string"}, {"type": "integer"}]}
            }
        }
    }));
    validate_chat_request(&request).expect("oneOf strict schema should validate");
    let internal = convert_chat_request(&request).expect("convert oneOf strict schema");
    let ferrum_types::ResponseFormat::JsonSchema(schema) = internal.sampling_params.response_format
    else {
        panic!("strict schema did not reach hard decoder");
    };
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&schema).unwrap()["oneOf"],
        json!([{"type": "string"}, {"type": "integer"}])
    );
    let schema = serde_json::from_str::<serde_json::Value>(&schema).unwrap();
    validate_json_text_against_schema(&schema, r#""answer""#)
        .expect("oneOf string branch should pass final validation");
    validate_json_text_against_schema(&schema, "7")
        .expect("oneOf integer branch should pass final validation");
    assert!(validate_json_text_against_schema(&schema, "true").is_err());
}

#[tokio::test]
async fn missing_json_schema_schema_rejects_with_field_param() {
    let request = chat_request(json!({
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "missing_schema",
                "strict": true
            }
        }
    }));
    let err = chat_completions_handler(
        State(state_with_stub("unused")),
        HeaderMap::new(),
        Ok(Json(request)),
    )
    .await
    .expect_err("missing strict schema should reject");
    let (status, body) = error_json(err).await;
    assert_eq!(status, AxumStatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["param"], "response_format.json_schema");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(body["error"]["message"]
        .as_str()
        .unwrap()
        .contains("schema is required"));
}

#[test]
fn non_strict_json_schema_is_preserved_but_not_hard_masked() {
    let request = chat_request(json!({
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "best_effort",
                "strict": false,
                "schema": {"oneOf": [{"type": "string"}, {"type": "integer"}]}
            }
        }
    }));

    validate_chat_request(&request).expect("non-strict schema should not boundary reject");
    let internal = convert_chat_request(&request).expect("convert non-strict schema");
    assert!(
        internal
            .prompt
            .contains("response_format requires a single valid JSON value"),
        "response_format instruction should reach the model prompt: {}",
        internal.prompt
    );
    assert!(
        internal.prompt.contains("\"oneOf\""),
        "schema should reach the model prompt: {}",
        internal.prompt
    );
    assert_eq!(
        internal.sampling_params.response_format,
        ferrum_types::ResponseFormat::Text,
        "non-strict json_schema must stay best-effort instead of enabling hard guided decode"
    );
    let Some(ferrum_types::ApiRequest::Chat(api)) = internal.api_request.as_ref() else {
        panic!("expected structured chat api_request");
    };
    assert_eq!(
        api.response_format
            .as_ref()
            .and_then(|format| format.json_schema.as_ref())
            .and_then(|schema| schema.strict),
        Some(false)
    );
}

#[test]
fn json_object_response_format_instruction_reaches_model_prompt() {
    let request = chat_request(json!({
        "response_format": {"type": "json_object"}
    }));

    let internal = convert_chat_request(&request).expect("convert json_object");
    assert!(
        internal
            .prompt
            .contains("response_format requires a single valid JSON object"),
        "response_format instruction should reach the model prompt: {}",
        internal.prompt
    );
    assert!(
        internal.prompt.contains("Output only JSON"),
        "JSON-only instruction should reach the model prompt: {}",
        internal.prompt
    );
    assert_eq!(
        internal.sampling_params.response_format,
        ferrum_types::ResponseFormat::JsonObject,
        "json_object must reach the tokenizer-aware hard decoder"
    );
    assert_eq!(
        internal.sampling_params.structured_output_start,
        StructuredOutputStart::Immediate
    );
}

#[test]
fn strict_json_schema_response_format_uses_guided_sampling_mode() {
    let request = chat_request(json!({
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {"answer": {"type": "string"}},
                    "required": ["answer"]
                }
            }
        }
    }));

    let internal = convert_chat_request(&request).expect("convert strict json_schema");
    assert!(
        internal
            .prompt
            .contains("response_format requires a single valid JSON value"),
        "response_format instruction should reach the model prompt: {}",
        internal.prompt
    );
    let ferrum_types::ResponseFormat::JsonSchema(schema) = internal.sampling_params.response_format
    else {
        panic!(
            "strict json_schema must reach guided decoding, got {:?}",
            internal.sampling_params.response_format
        );
    };
    let schema: serde_json::Value = serde_json::from_str(&schema).unwrap();
    assert_eq!(schema["type"], "object");
    assert_eq!(schema["properties"]["answer"]["type"], "string");
    assert_eq!(schema["required"], json!(["answer"]));
}

#[tokio::test]
async fn strict_json_schema_validates_non_streaming_response() {
    let request = chat_request(json!({
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {"answer": {"type": "string"}},
                    "required": ["answer"]
                }
            }
        }
    }));
    let response = chat_completions_handler(
        State(state_with_stub("{\"answer\":\"yes\"}")),
        HeaderMap::new(),
        Ok(Json(request)),
    )
    .await
    .expect("strict response");
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_json(response).await;
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "{\"answer\":\"yes\"}"
    );
}

#[tokio::test]
async fn strict_json_schema_validates_non_streaming_response_after_reasoning_block() {
    let request = chat_request(json!({
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {"answer": {"type": "string"}},
                    "required": ["answer"]
                }
            }
        }
    }));
    let response = chat_completions_handler(
        State(state_with_stub(
            "<think>\nreasoning\n</think>\n\n{\"answer\":\"yes\"}",
        )),
        HeaderMap::new(),
        Ok(Json(request)),
    )
    .await
    .expect("strict response with reasoning");
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_json(response).await;
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "{\"answer\":\"yes\"}"
    );
    assert_eq!(body["choices"][0]["message"]["reasoning"], "\nreasoning\n");
}

#[tokio::test]
async fn strict_json_schema_validates_streaming_final_response() {
    let response = post_json(
        router_with_stub("{\"answer\":\"yes\"}"),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "Return an answer object."}],
            "stream": true,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "properties": {"answer": {"type": "string"}},
                        "required": ["answer"]
                    }
                }
            }
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert!(body.contains("data: [DONE]"), "missing DONE: {body}");
    assert!(
        body.contains("\\\"answer\\\":\\\"yes\\\""),
        "strict streaming content missing: {body}"
    );
    assert!(
        !body.contains("\"error\""),
        "valid strict streaming response should not emit error: {body}"
    );
}

#[tokio::test]
async fn strict_json_schema_validates_streaming_final_response_after_reasoning_block() {
    let response = post_json(
        router_with_stub_stream_chunks(&[
            "<think>\nreasoning",
            "\n</think>\n\n",
            "{\"answer\":\"yes\"}",
        ]),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "Return an answer object."}],
            "stream": true,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "properties": {"answer": {"type": "string"}},
                        "required": ["answer"]
                    }
                }
            }
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert!(body.contains("data: [DONE]"), "missing DONE: {body}");
    assert!(
        body.contains("\\\"answer\\\":\\\"yes\\\""),
        "strict streaming content missing: {body}"
    );
    assert!(
        body.contains(r#""reasoning":"\nreasoning\n""#),
        "strict streaming should keep reasoning separate: {body}"
    );
    assert!(
        !body.contains("\"error\""),
        "valid strict streaming response should not emit error: {body}"
    );
}

#[tokio::test]
async fn strict_json_schema_invalid_streaming_output_emits_error_event() {
    let response = post_json(
        router_with_stub("not json"),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "Return an answer object."}],
            "stream": true,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "properties": {"answer": {"type": "string"}},
                        "required": ["answer"]
                    }
                }
            }
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert!(body.contains("data: [DONE]"), "missing DONE: {body}");
    assert!(
        body.contains("\"type\":\"internal_server_error\""),
        "strict streaming validation failure should emit OpenAI error: {body}"
    );
    assert!(
        body.contains("\"param\":\"response_format.json_schema\""),
        "strict streaming validation error should identify schema param: {body}"
    );
    assert!(
        body.contains("invalid JSON"),
        "strict streaming validation should report invalid JSON: {body}"
    );
    assert!(
        !body.contains("not json"),
        "strict streaming must not emit invalid partial deltas before validation failure: {body}"
    );
}

#[tokio::test]
async fn route_strict_json_schema_supported_schema_passes_100_runs() {
    let request_body = json!({
        "model": "stub-model",
        "messages": [{"role": "user", "content": "Return an answer object."}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {"answer": {"type": "string"}},
                    "required": ["answer"]
                }
            }
        }
    });
    let router = router_with_stub("{\"answer\":\"yes\"}");
    for run in 0..100 {
        let response =
            post_json(router.clone(), "/v1/chat/completions", request_body.clone()).await;
        assert_eq!(
            response.status(),
            AxumStatusCode::OK,
            "strict schema run {run} returned non-200"
        );
        let body = response_json(response).await;
        let content = body["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("");
        assert_eq!(
            content, "{\"answer\":\"yes\"}",
            "strict schema run {run} returned unexpected content"
        );
        let parsed: serde_json::Value = serde_json::from_str(content).expect("strict content JSON");
        assert_eq!(parsed["answer"], "yes");
    }
}

#[tokio::test]
async fn strict_json_schema_invalid_model_output_fails_before_response() {
    let request = chat_request(json!({
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {"answer": {"type": "string"}},
                    "required": ["answer"]
                }
            }
        }
    }));
    let err = chat_completions_handler(
        State(state_with_stub("not json")),
        HeaderMap::new(),
        Ok(Json(request)),
    )
    .await
    .expect_err("invalid strict response should fail");
    let (status, body) = error_json(err).await;
    assert_eq!(status, AxumStatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(body["error"]["type"], "internal_server_error");
    assert!(body["error"]["message"]
        .as_str()
        .unwrap()
        .contains("json_schema.strict"));
}

#[tokio::test]
async fn strict_json_schema_does_not_rely_on_markdown_fence_stripping() {
    let request = chat_request(json!({
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {"answer": {"type": "string"}},
                    "required": ["answer"]
                }
            }
        }
    }));
    let err = chat_completions_handler(
        State(state_with_stub("```json\n{\"answer\":\"yes\"}\n```")),
        HeaderMap::new(),
        Ok(Json(request)),
    )
    .await
    .expect_err("strict schema should fail fenced JSON instead of repairing it");
    let (status, body) = error_json(err).await;
    assert_eq!(status, AxumStatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(body["error"]["type"], "internal_server_error");
    assert!(body["error"]["message"]
        .as_str()
        .unwrap()
        .contains("json_schema.strict: invalid JSON"));
}
