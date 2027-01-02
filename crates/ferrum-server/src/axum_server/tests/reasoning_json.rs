use super::*;

#[test]
fn harmony_structured_format_activates_at_final_payload() {
    let template = harmony_json_template();
    for (response_format, constrained) in [
        (json!({"type": "json_object"}), true),
        (
            json!({
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "properties": {"answer": {"type": "integer"}},
                        "required": ["answer"],
                        "additionalProperties": false
                    }
                }
            }),
            true,
        ),
        (
            json!({
                "type": "json_schema",
                "json_schema": {
                    "name": "best_effort",
                    "strict": false,
                    "schema": {"type": "object"}
                }
            }),
            false,
        ),
        (json!({"type": "text"}), false),
    ] {
        let request = chat_request(json!({"response_format": response_format}));
        let internal =
            convert_chat_request_with_template_model(&request, "stub-model", Some(&template))
                .unwrap();
        assert_eq!(
            internal.sampling_params.structured_output_start,
            if constrained {
                StructuredOutputStart::HarmonyFinal
            } else {
                StructuredOutputStart::Immediate
            }
        );
        assert_eq!(
            internal.sampling_params.response_completion_boundary,
            ResponseCompletionBoundary::Immediate,
            "Harmony framing must not be gated on a Text reasoning delimiter"
        );
        internal.sampling_params.validate().unwrap();
    }
}

#[tokio::test]
async fn harmony_strict_json_routes_validate_final_payload_in_sync_and_sse() {
    for (chunks, finish_reason, reasoning) in [
        (
            vec![
                "<|channel|>fi",
                "nal<|message|>{\"answer\":",
                "42}<|return|>",
            ],
            FinishReason::EOS,
            "",
        ),
        (
            vec![
                "<|channel|>analysis<|message|>Compute.",
                "<|end|><|start|>assistant<|channel|>fi",
                "nal<|message|>{\"answer\":42}<|return|>",
            ],
            FinishReason::EOS,
            "Compute.",
        ),
        (
            vec!["<|channel|>final<|message|>{\"answer\":", "42}"],
            FinishReason::Length,
            "",
        ),
        (
            vec!["<|channel|>final<|message|>{\"answer\":", "42}"],
            FinishReason::Stop,
            "",
        ),
    ] {
        for stream in [false, true] {
            let engine = StubLlm {
                finish_reason,
                ..StubLlm::with_stream_chunks(&chunks)
            };
            let router = AxumServer::from_llm(Arc::new(engine))
                .with_prompt_template(Some(harmony_json_template()))
                .build_router()
                .unwrap();
            let mut request = harmony_json_request(stream);
            if finish_reason == FinishReason::Stop {
                // An explicit stop at the model's terminal removes that
                // marker while preserving the already complete JSON value.
                request["stop"] = json!(["<|return|>"]);
            }
            let response = post_json(router, "/v1/chat/completions", request).await;
            assert_eq!(response.status(), AxumStatusCode::OK);
            if stream {
                let body = response_text(response).await;
                assert!(body.contains("data: [DONE]"));
                let events = responses_sse_json_events(&body);
                assert!(events.iter().all(|event| event.get("error").is_none()));
                let content: String = events
                    .iter()
                    .filter_map(|event| event["choices"][0]["delta"]["content"].as_str())
                    .collect();
                let actual_reasoning: String = events
                    .iter()
                    .filter_map(|event| event["choices"][0]["delta"]["reasoning"].as_str())
                    .collect();
                assert_eq!(
                    serde_json::from_str::<Value>(&content).unwrap(),
                    json!({"answer": 42})
                );
                assert_eq!(actual_reasoning, reasoning);
            } else {
                let body = response_json(response).await;
                let message = &body["choices"][0]["message"];
                assert_eq!(message["content"], "{\"answer\":42}");
                assert_eq!(message["reasoning"].as_str().unwrap_or(""), reasoning);
            }
        }
    }
}

#[tokio::test]
async fn harmony_strict_json_routes_reject_bad_framing_and_payload_without_sse_leaks() {
    for output in [
        "{\"answer\":42}",
        "<|channel|>final<|message|>{\"answer\":42}",
        "<|channel|>final<|message|>{\"answer\":42}<|call|>",
        "<|channel|>analysis<|message|>Compute.<|end|>\
             <|start|>assistant<|channel|>final<|message|>{\"answer\":\"wrong\"}<|return|>",
    ] {
        for stream in [false, true] {
            let response = post_json(
                router_with_stub_and_template(output, harmony_json_template()),
                "/v1/chat/completions",
                harmony_json_request(stream),
            )
            .await;
            if stream {
                assert_eq!(response.status(), AxumStatusCode::OK);
                let body = response_text(response).await;
                assert!(body.contains("data: [DONE]"));
                let events = responses_sse_json_events(&body);
                assert!(events.iter().any(|event| event.get("error").is_some()));
                for event in events {
                    for field in ["content", "reasoning"] {
                        assert!(event["choices"][0]["delta"][field]
                            .as_str()
                            .unwrap_or("")
                            .is_empty());
                    }
                }
            } else {
                assert_eq!(response.status(), AxumStatusCode::INTERNAL_SERVER_ERROR);
                let body = response_json(response).await;
                assert_eq!(body["error"]["type"], "internal_server_error");
                assert!(body.get("choices").is_none());
            }
        }
    }
}

#[test]
fn json_object_thinking_template_activates_after_typed_end_delimiter() {
    let request = chat_request(json!({
        "response_format": {"type": "json_object"}
    }));
    let template = ModelChatTemplate::new(
            "{% for message in messages %}[{{ message.role }}]{{ message.content }}{% endfor %}{% if add_generation_prompt %}<assistant><think>\n{% endif %}",
            "thinking-test-template",
        );

    assert_eq!(
        template.reasoning_protocol,
        ModelReasoningProtocol::PromptOpened
    );
    let internal =
        convert_chat_request_with_template_model(&request, "stub-model", Some(&template))
            .expect("convert thinking json_object");

    assert!(internal.prompt.ends_with("<assistant><think>\n"));
    assert!(internal
            .prompt
            .contains("Output only JSON, with no markdown fences, no explanation, no chain-of-thought, and no extra text"));
    assert!(
        !internal.prompt.contains(THINK_END_TAG),
        "the instruction must not echo the typed end delimiter: {}",
        internal.prompt
    );
    assert_eq!(
        internal.sampling_params.structured_output_start,
        StructuredOutputStart::AfterDelimiter(THINK_END_TAG.to_string())
    );
    assert_eq!(
        internal.sampling_params.response_completion_boundary,
        ResponseCompletionBoundary::AfterDelimiterAndPayload {
            delimiter: THINK_END_TAG.to_string(),
            alternate_envelope: None,
        }
    );
}

#[test]
fn json_object_model_generated_thinking_activates_after_typed_end_delimiter() {
    let request = chat_request(json!({
        "response_format": {"type": "json_object"},
        "chat_template_kwargs": {"enable_thinking": true}
    }));
    let template = ModelChatTemplate::new(
            "{% for message in messages %}[{{ message.role }}]{{ message.content }}{% endfor %}{% if add_generation_prompt %}<assistant>{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}{% endif %}",
            "qwen3-model-generated-thinking-template",
        );

    let internal =
        convert_chat_request_with_template_model(&request, "stub-model", Some(&template))
            .expect("convert model-generated thinking json_object");

    assert!(!has_unclosed_thinking_block(&internal.prompt));
    assert!(internal.prompt.ends_with("<assistant>"));
    assert!(internal
            .prompt
            .contains("Output only JSON, with no markdown fences, no explanation, no chain-of-thought, and no extra text"));
    assert!(
        !internal.prompt.contains(THINK_START_TAG) && !internal.prompt.contains(THINK_END_TAG),
        "the instruction must not teach the model the typed reasoning delimiter: {}",
        internal.prompt
    );
    assert_eq!(
        internal.sampling_params.structured_output_start,
        StructuredOutputStart::AfterDelimiter(THINK_END_TAG.to_string())
    );
    assert_eq!(
        internal.sampling_params.response_completion_boundary,
        ResponseCompletionBoundary::AfterDelimiterAndPayload {
            delimiter: THINK_END_TAG.to_string(),
            alternate_envelope: None,
        }
    );
}

#[test]
fn strict_schema_model_generated_thinking_does_not_echo_typed_delimiter() {
    let request = chat_request(json!({
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "reasoning_result",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {
                        "result": {"type": "string", "const": "G00-c21-schema-OK"}
                    },
                    "required": ["result"],
                    "additionalProperties": false
                }
            }
        },
        "chat_template_kwargs": {"enable_thinking": true}
    }));
    let template = ModelChatTemplate::new(
            "{% for message in messages %}[{{ message.role }}]{{ message.content }}{% endfor %}{% if add_generation_prompt %}<assistant>{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}{% endif %}",
            "qwen3-model-generated-thinking-template",
        );

    let internal =
        convert_chat_request_with_template_model(&request, "stub-model", Some(&template))
            .expect("convert model-generated thinking strict schema");

    assert!(!has_unclosed_thinking_block(&internal.prompt));
    assert!(internal.prompt.ends_with("<assistant>"));
    assert!(internal.prompt.contains("G00-c21-schema-OK"));
    assert!(
        !internal.prompt.contains(THINK_START_TAG) && !internal.prompt.contains(THINK_END_TAG),
        "the instruction must not teach the model the typed reasoning delimiter: {}",
        internal.prompt
    );
    assert_eq!(
        internal.sampling_params.structured_output_start,
        StructuredOutputStart::AfterDelimiter(THINK_END_TAG.to_string())
    );
    assert_eq!(
        internal.sampling_params.response_completion_boundary,
        ResponseCompletionBoundary::AfterDelimiterAndPayload {
            delimiter: THINK_END_TAG.to_string(),
            alternate_envelope: None,
        }
    );
}

#[test]
fn json_object_model_generated_thinking_hard_off_starts_immediately() {
    let request = chat_request(json!({
        "response_format": {"type": "json_object"},
        "chat_template_kwargs": {"enable_thinking": false}
    }));
    let template = ModelChatTemplate::new(
            "{% for message in messages %}[{{ message.role }}]{{ message.content }}{% endfor %}{% if add_generation_prompt %}<assistant>{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}{% endif %}",
            "qwen3-model-generated-thinking-template",
        );

    let internal =
        convert_chat_request_with_template_model(&request, "stub-model", Some(&template))
            .expect("convert disabled model-generated thinking json_object");

    assert_eq!(
        internal.sampling_params.structured_output_start,
        StructuredOutputStart::Immediate
    );
    assert_eq!(
        internal.sampling_params.response_completion_boundary,
        ResponseCompletionBoundary::Immediate
    );
    assert!(internal.prompt.contains("no chain-of-thought"));
}

#[test]
fn response_completion_contract_is_set_on_text_thinking_template() {
    let request = chat_request(json!({}));
    let template = ModelChatTemplate::new(
        "{% if add_generation_prompt %}<assistant><think>\n{% endif %}",
        "thinking-test-template",
    );

    let internal =
        convert_chat_request_with_template_model(&request, "stub-model", Some(&template))
            .expect("convert thinking text request");

    assert_eq!(
        internal.sampling_params.structured_output_start,
        StructuredOutputStart::Immediate
    );
    assert_eq!(
        internal.sampling_params.response_completion_boundary,
        ResponseCompletionBoundary::AfterDelimiterAndPayload {
            delimiter: THINK_END_TAG.to_string(),
            alternate_envelope: None,
        }
    );
}

#[test]
fn thinking_tool_request_compiles_typed_envelope_into_completion_contract() {
    let request = chat_request(json!({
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
        }]
    }));
    let template = ModelChatTemplate::new(
            "{% if tools %}<tool_call><function=name><parameter=key>value</parameter></function></tool_call>{% endif %}{% if add_generation_prompt %}<assistant><think>\n{% endif %}",
            "thinking-tool-template",
        );

    let internal =
        convert_chat_request_with_template_model(&request, "stub-model", Some(&template))
            .expect("convert thinking tool request");

    assert_eq!(
        internal.sampling_params.response_completion_boundary,
        ResponseCompletionBoundary::AfterDelimiterAndPayload {
            delimiter: THINK_END_TAG.to_string(),
            alternate_envelope: Some(ferrum_types::ResponseCompletionEnvelope {
                open_token_text: "<tool_call>".to_string(),
                close_token_text: "</tool_call>".to_string(),
                max_envelopes: 32,
            }),
        }
    );
}
