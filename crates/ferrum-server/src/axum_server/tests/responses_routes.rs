use super::*;

#[tokio::test]
async fn responses_route_returns_sync_text_and_usage() {
    let response = post_json(
        router_with_stub("hello from ferrum"),
        "/v1/responses",
        json!({
            "model": "stub-model",
            "input": "hello",
            "store": false
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_json(response).await;
    assert_eq!(body["object"], "response");
    assert_eq!(body["status"], "completed");
    assert_eq!(body["store"], false);
    assert_eq!(body["output"][0]["type"], "message");
    assert_eq!(body["output"][0]["phase"], "final_answer");
    assert_eq!(body["output"][0]["content"][0]["text"], "hello from ferrum");
    assert_eq!(body["usage"]["input_tokens"], 7);
    assert_eq!(body["usage"]["output_tokens"], 2);
    assert_eq!(body["usage"]["total_tokens"], 9);
    assert_eq!(body["presence_penalty"], 0.0);
    assert_eq!(body["frequency_penalty"], 0.0);
}

#[tokio::test]
async fn responses_route_streams_ordered_text_events_once() {
    let response = post_json(
        router_with_stub_stream_chunks(&["he", "llo"]),
        "/v1/responses",
        json!({
            "model": "stub-model",
            "input": [{"role": "user", "content": "say hello"}],
            "stream": true
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    for event in [
        "response.created",
        "response.output_item.added",
        "response.output_text.delta",
        "response.output_text.done",
        "response.output_item.done",
        "response.completed",
    ] {
        assert!(
            body.contains(&format!("event: {event}")),
            "missing {event}: {body}"
        );
    }
    assert_eq!(
        body.matches("event: response.completed").count(),
        1,
        "completed must be emitted exactly once: {body}"
    );
    assert!(
        body.contains("\"delta\":\"he\""),
        "missing first delta: {body}"
    );
    assert!(
        body.contains("\"delta\":\"llo\""),
        "missing second delta: {body}"
    );
    assert!(body.contains("\"input_tokens\":5"), "missing usage: {body}");
    let events = responses_sse_json_events(&body);
    let message_added = events
        .iter()
        .find(|event| {
            event["type"] == "response.output_item.added" && event["item"]["type"] == "message"
        })
        .expect("message item added");
    assert!(
        message_added["item"].get("phase").is_none(),
        "stream must not guess phase before later tool calls are known: {body}"
    );
    let message_done = events
        .iter()
        .find(|event| {
            event["type"] == "response.output_item.done" && event["item"]["type"] == "message"
        })
        .expect("message item done");
    assert_eq!(message_done["item"]["phase"], "final_answer");
    let terminal = events
        .iter()
        .find(|event| event["type"] == "response.completed")
        .expect("completed response");
    assert_eq!(terminal["response"]["output"][0]["phase"], "final_answer");
    let completed = body
        .find("event: response.completed")
        .expect("completed event");
    let done = body.find("data: [DONE]").expect("terminal DONE marker");
    assert!(
        completed < done,
        "DONE must follow response.completed: {body}"
    );
}

#[tokio::test]
async fn responses_route_supports_stateless_function_round_trip() {
    let tool = json!({
        "type": "function",
        "name": "weather",
        "description": "Get weather",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]
        }
    });
    let first = post_json(
        router_with_stub_api_response("", weather_tool_api_response()),
        "/v1/responses",
        json!({
            "model": "stub-model",
            "input": "Use the weather tool",
            "tools": [tool.clone()],
            "tool_choice": "auto"
        }),
    )
    .await;
    assert_eq!(first.status(), AxumStatusCode::OK);
    let first_body = response_json(first).await;
    let call = first_body["output"][0].clone();
    assert_eq!(call["type"], "function_call");
    assert_eq!(call["call_id"], "call_1");
    assert_eq!(call["name"], "weather");
    assert_eq!(call["arguments"], "{\"city\":\"Paris\"}");

    let second = post_json(
        router_with_stub("weather received"),
        "/v1/responses",
        json!({
            "model": "stub-model",
            "input": [
                {"role": "user", "content": "Use the weather tool"},
                call,
                {"type": "function_call_output", "call_id": "call_1", "output": "sunny"}
            ],
            "tools": [tool]
        }),
    )
    .await;
    assert_eq!(second.status(), AxumStatusCode::OK);
    let second_body = response_json(second).await;
    assert_eq!(
        second_body["output"][0]["content"][0]["text"],
        "weather received"
    );
}

#[tokio::test]
async fn responses_route_marks_text_before_calls_as_commentary() {
    let request = || {
        json!({
            "model": "stub-model",
            "input": "Use the weather tool",
            "stream": false,
            "tools": [{
                "type": "function",
                "name": "weather",
                "parameters": {"type": "object"}
            }]
        })
    };
    let sync = post_json(
        router_with_stub_api_response("", weather_tool_api_response_with_commentary()),
        "/v1/responses",
        request(),
    )
    .await;
    assert_eq!(sync.status(), AxumStatusCode::OK);
    let sync = response_json(sync).await;
    assert_eq!(sync["output"][0]["type"], "message");
    assert_eq!(sync["output"][0]["phase"], "commentary");
    assert_eq!(sync["output"][1]["type"], "function_call");

    let mut stream_request = request();
    stream_request["stream"] = json!(true);
    let stream = post_json(
        router_with_stub_api_response("", weather_tool_api_response_with_commentary()),
        "/v1/responses",
        stream_request,
    )
    .await;
    assert_eq!(stream.status(), AxumStatusCode::OK);
    let body = response_text(stream).await;
    let events = responses_sse_json_events(&body);
    let message_added = events
        .iter()
        .find(|event| {
            event["type"] == "response.output_item.added" && event["item"]["type"] == "message"
        })
        .expect("message item added");
    assert!(message_added["item"].get("phase").is_none());
    let message_done = events
        .iter()
        .find(|event| {
            event["type"] == "response.output_item.done" && event["item"]["type"] == "message"
        })
        .expect("message item done");
    assert_eq!(message_done["item"]["phase"], "commentary");
    let terminal = events
        .iter()
        .find(|event| event["type"] == "response.completed")
        .expect("completed response");
    assert_eq!(terminal["response"]["output"][0]["phase"], "commentary");
    assert_eq!(terminal["response"]["output"][1]["type"], "function_call");
}

#[tokio::test]
async fn responses_route_accepts_real_caller_owned_second_turn_shape() {
    let response = post_json(
        router_with_stub("You first said hello."),
        "/v1/responses",
        json!({
            "model": "stub-model",
            "instructions": "Answer from the supplied history.",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Hello"}]
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Hi there!"}]
                },
                {
                    "type": "reasoning",
                    "encrypted_content": null,
                    "summary": []
                },
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "What did I say first?"}]
                }
            ],
            "store": false,
            "stream": false,
            "include": ["reasoning.encrypted_content"],
            "parallel_tool_calls": false,
            "prompt_cache_key": "thread-1",
            "reasoning": {"effort": "high", "summary": "auto"}
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_json(response).await;
    assert_eq!(
        body["output"][0]["content"][0]["text"],
        "You first said hello."
    );
    assert_eq!(body["parallel_tool_calls"], false);
    assert_eq!(body["prompt_cache_key"], "thread-1");
    assert_eq!(body["reasoning"]["effort"], "high");
}

#[tokio::test]
async fn responses_route_merges_instructions_with_leading_developer_message() {
    let template = ModelChatTemplate::new(
            "{% for message in messages %}{% if message.role == 'system' and not loop.first %}{{ raise_exception('System message must be at the beginning.') }}{% endif %}[{{ message.role }}]{{ message.content }}{% endfor %}",
            "strict-leading-system-template",
        );
    let response = post_json(
        router_with_stub_and_template("ok", template),
        "/v1/responses",
        json!({
            "model": "stub-model",
            "instructions": "Top-level instructions",
            "input": [
                {"type": "message", "role": "developer", "content": "Developer instructions"},
                {"type": "message", "role": "user", "content": "Hello"}
            ]
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
}

#[tokio::test]
async fn responses_route_adapts_interleaved_system_for_strict_template() {
    let template = ModelChatTemplate::new(
            "{% for message in messages %}{% if message.role == 'system' and not loop.first %}{{ raise_exception('System message must be at the beginning.') }}{% endif %}{% endfor %}{% if messages|length != 2 %}{{ raise_exception('expected two messages') }}{% endif %}{% if messages[0].role != 'system' %}{{ raise_exception('system must be first') }}{% endif %}{% if messages[0].content != 'Initial instructions\\n\\nDeferred tool instructions' %}{{ raise_exception('system instructions were not preserved') }}{% endif %}[{{ messages[0].role }}]{{ messages[0].content }}[{{ messages[1].role }}]{{ messages[1].content }}",
            "strict-leading-system-template",
        );
    let response = post_json(
        router_with_stub_and_template("ok", template),
        "/v1/responses",
        json!({
            "model": "stub-model",
            "input": [
                {"role": "system", "content": "Initial instructions"},
                {"role": "user", "content": "Use the available tool"},
                {"role": "developer", "content": "Deferred tool instructions"}
            ]
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
}

#[tokio::test]
async fn responses_route_keeps_phase_aligned_through_system_injection() {
    let template = ModelChatTemplate::new(
            "{% if messages|length != 3 %}{{ raise_exception('expected three messages') }}{% endif %}{% if messages[0].role != 'system' %}{{ raise_exception('system must be first') }}{% endif %}{% if messages[1].role != 'assistant' or messages[1].phase != 'commentary' %}{{ raise_exception('assistant phase was not preserved') }}{% endif %}{% if messages[2].role != 'user' or messages[2].phase is defined %}{{ raise_exception('phase metadata shifted') }}{% endif %}[assistant]",
            "phase-alignment-template",
        );
    let response = post_json(
        router_with_stub_and_template(r#"{"ok":true}"#, template),
        "/v1/responses",
        json!({
            "model": "stub-model",
            "instructions": "Top-level instructions",
            "input": [
                {
                    "type": "message",
                    "role": "assistant",
                    "phase": "commentary",
                    "content": "I will inspect."
                },
                {"type": "message", "role": "user", "content": "Continue"}
            ],
            "text": {"format": {"type": "json_object"}}
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
}

#[tokio::test]
async fn responses_route_can_disable_interleaved_system_coalescing() {
    let template = ModelChatTemplate::new(
            "{% for message in messages %}{% if message.role == 'system' and not loop.first %}{{ raise_exception('System message must be at the beginning.') }}{% endif %}[{{ message.role }}]{{ message.content }}{% endfor %}",
            "strict-leading-system-template",
        );
    let mut engine = CapturingLlm::new();
    engine.config.model.model_id = ModelId::new("stub-model");
    let engine = Arc::new(engine);
    let router = AxumServer::from_state(
        AppState::default()
            .with_llm(engine.clone())
            .with_prompt_template(Some(template))
            .with_interleaved_system_coalescing(false),
    )
    .build_router()
    .unwrap();
    let response = post_json(
        router,
        "/v1/responses",
        json!({
            "model": "stub-model",
            "input": [
                {"role": "system", "content": "Initial instructions"},
                {"role": "user", "content": "Use the available tool"},
                {"role": "developer", "content": "Deferred tool instructions"}
            ]
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::BAD_REQUEST);
    let body = response_json(response).await;
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(!engine.has_captured_request());
    assert!(
        body.to_string()
            .contains("System message must be at the beginning."),
        "{body}"
    );
}

#[tokio::test]
async fn chat_route_applies_and_can_disable_interleaved_system_coalescing() {
    let template = || {
        ModelChatTemplate::new(
                "{% for message in messages %}{% if message.role == 'system' and not loop.first %}{{ raise_exception('System message must be at the beginning.') }}{% endif %}[{{ message.role }}]{{ message.content }}{% endfor %}",
                "strict-leading-system-template",
            )
    };
    let request = || {
        json!({
            "model": "stub-model",
            "messages": [
                {"role": "system", "content": "Initial instructions"},
                {"role": "user", "content": "Use the available tool"},
                {"role": "system", "content": "Deferred tool instructions"}
            ]
        })
    };

    let enabled = post_json(
        router_with_stub_and_template("ok", template()),
        "/v1/chat/completions",
        request(),
    )
    .await;
    assert_eq!(enabled.status(), AxumStatusCode::OK);

    let consecutive = post_json(
        router_with_stub_and_template("ok", template()),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [
                {"role": "system", "content": "Initial instructions"},
                {"role": "system", "content": "Deferred tool instructions"},
                {"role": "user", "content": "Use the available tool"}
            ]
        }),
    )
    .await;
    assert_eq!(consecutive.status(), AxumStatusCode::OK);

    let mut engine = CapturingLlm::new();
    engine.config.model.model_id = ModelId::new("stub-model");
    let engine = Arc::new(engine);
    let disabled_router = AxumServer::from_state(
        AppState::default()
            .with_llm(engine.clone())
            .with_prompt_template(Some(template()))
            .with_interleaved_system_coalescing(false),
    )
    .build_router()
    .unwrap();
    let disabled = post_json(disabled_router, "/v1/chat/completions", request()).await;
    assert_eq!(disabled.status(), AxumStatusCode::BAD_REQUEST);
    let body = response_json(disabled).await;
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(!engine.has_captured_request());
    assert!(
        body.to_string()
            .contains("System message must be at the beginning."),
        "{body}"
    );
}

#[tokio::test]
async fn responses_route_keeps_structured_output_to_one_leading_system_message() {
    let template = ModelChatTemplate::new(
            "{% for message in messages %}{% if message.role == 'system' and not loop.first %}{{ raise_exception('System message must be at the beginning.') }}{% endif %}[{{ message.role }}]{{ message.content }}{% endfor %}",
            "strict-leading-system-template",
        );
    let response = post_json(
        router_with_stub_and_template(r#"{"ok":true}"#, template),
        "/v1/responses",
        json!({
            "model": "stub-model",
            "instructions": "Top-level instructions",
            "input": [
                {"type": "message", "role": "developer", "content": "Developer instructions"},
                {"type": "message", "role": "user", "content": "Return JSON"}
            ],
            "text": {"format": {"type": "json_object"}}
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_json(response).await;
    assert_eq!(body["output"][0]["content"][0]["text"], r#"{"ok":true}"#);
}

#[tokio::test]
async fn responses_route_output_can_be_replayed_with_readable_reasoning() {
    let first = post_json(
        router_with_stub("<think>Checked the supplied facts.</think>\nFirst answer"),
        "/v1/responses",
        json!({
            "model": "stub-model",
            "input": "First question",
            "include": ["reasoning.encrypted_content"]
        }),
    )
    .await;
    assert_eq!(first.status(), AxumStatusCode::OK);
    let first_body = response_json(first).await;
    assert_eq!(first_body["output"][0]["type"], "reasoning");
    assert_eq!(
        first_body["output"][0]["content"][0]["text"],
        "Checked the supplied facts."
    );
    assert_eq!(first_body["output"][0]["encrypted_content"], Value::Null);
    assert_eq!(first_body["output"][1]["type"], "message");

    let mut input = vec![json!({
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": "First question"}]
    })];
    input.extend(first_body["output"].as_array().unwrap().iter().cloned());
    input.push(json!({
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": "Continue"}]
    }));
    let second = post_json(
        router_with_stub("Second answer"),
        "/v1/responses",
        json!({"model": "stub-model", "input": input}),
    )
    .await;
    assert_eq!(second.status(), AxumStatusCode::OK);
    let second_body = response_json(second).await;
    assert_eq!(
        second_body["output"][0]["content"][0]["text"],
        "Second answer"
    );
}

#[tokio::test]
async fn responses_route_streams_reasoning_before_text_with_stable_indices() {
    let response = post_json(
        router_with_stub_stream_chunks(&["<think>inspect", " history</think>\nfinal"]),
        "/v1/responses",
        json!({
            "model": "stub-model",
            "input": "answer",
            "stream": true,
            "include": ["reasoning.encrypted_content"]
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    let events = responses_sse_json_events(&body);
    for (sequence, event) in events.iter().enumerate() {
        assert_eq!(
            event["sequence_number"], sequence,
            "Responses sequence numbers must be contiguous: {body}"
        );
    }
    for event in [
        "response.reasoning_text.delta",
        "response.reasoning_text.done",
        "response.output_text.delta",
        "response.completed",
    ] {
        assert!(
            body.contains(&format!("event: {event}")),
            "missing {event}: {body}"
        );
    }
    let reasoning_done = body
        .find("event: response.reasoning_text.done")
        .expect("reasoning done");
    let text_added = body[reasoning_done..]
        .find("event: response.output_item.added")
        .map(|offset| reasoning_done + offset)
        .expect("text item added");
    assert!(
        reasoning_done < text_added,
        "reasoning must finish before text: {body}"
    );
    assert!(
        body.contains("\"output_index\":0,\"content_index\":0,\"delta\":\"inspect"),
        "reasoning must use output index 0: {body}"
    );
    assert!(
        body.contains("\"output_index\":1,\"content_index\":0,\"delta\":\"final"),
        "text must use output index 1: {body}"
    );
    let reasoning_added = events
        .iter()
        .find(|event| {
            event["type"] == "response.output_item.added" && event["item"]["type"] == "reasoning"
        })
        .expect("reasoning item added");
    assert_eq!(reasoning_added["item"]["status"], "in_progress");
    let reasoning_part_added = events
        .iter()
        .find(|event| {
            event["type"] == "response.content_part.added"
                && event["part"]["type"] == "reasoning_text"
        })
        .expect("reasoning content part added");
    assert_eq!(reasoning_part_added["output_index"], 0);
    let reasoning_item_done = events
        .iter()
        .find(|event| {
            event["type"] == "response.output_item.done" && event["item"]["type"] == "reasoning"
        })
        .expect("reasoning item done");
    assert_eq!(reasoning_item_done["item"]["status"], "completed");
    let terminal = events
        .iter()
        .find(|event| event["type"] == "response.completed")
        .expect("terminal response");
    assert_eq!(
        terminal["response"]["output"][0],
        reasoning_item_done["item"]
    );
    assert!(
        body.contains("data: [DONE]"),
        "missing terminal marker: {body}"
    );
}

#[tokio::test]
async fn responses_route_streams_function_call_events() {
    let response = post_json(
        router_with_stub_api_response("", weather_tool_api_response()),
        "/v1/responses",
        json!({
            "model": "stub-model",
            "input": "Use the weather tool",
            "stream": true,
            "tools": [{
                "type": "function",
                "name": "weather",
                "parameters": {"type": "object"}
            }]
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert!(
        body.contains("event: response.function_call_arguments.delta"),
        "missing function delta: {body}"
    );
    assert!(
        body.contains("event: response.function_call_arguments.done"),
        "missing function done: {body}"
    );
    assert!(
        body.contains("\"call_id\":\"call_1\""),
        "missing call id: {body}"
    );
    assert_eq!(body.matches("event: response.completed").count(), 1);
}

#[tokio::test]
async fn responses_route_round_trips_namespace_identity_without_leaking_chat_alias() {
    let namespace_tool = json!({
        "type": "namespace",
        "name": "collaboration",
        "description": "Agent coordination tools",
        "tools": [{
            "type": "function",
            "name": "wait_agent",
            "parameters": {"type": "object"}
        }]
    });
    let sync = post_json(
        router_with_stub_api_response("", namespaced_tool_api_response()),
        "/v1/responses",
        json!({
            "model": "stub-model",
            "input": "Wait for the agent",
            "tools": [namespace_tool.clone()]
        }),
    )
    .await;
    assert_eq!(sync.status(), AxumStatusCode::OK);
    let sync_body = response_json(sync).await;
    assert_eq!(sync_body["output"][0]["type"], "function_call");
    assert_eq!(sync_body["output"][0]["namespace"], "collaboration");
    assert_eq!(sync_body["output"][0]["name"], "wait_agent");

    let stream = post_json(
        router_with_stub_api_response("", namespaced_tool_api_response()),
        "/v1/responses",
        json!({
            "model": "stub-model",
            "input": "Wait for the agent",
            "tools": [namespace_tool],
            "stream": true
        }),
    )
    .await;
    assert_eq!(stream.status(), AxumStatusCode::OK);
    let stream_body = response_text(stream).await;
    let events = responses_sse_json_events(&stream_body);
    let function_events = events
        .iter()
        .filter(|event| {
            event["item"]["type"] == "function_call"
                || event["type"] == "response.function_call_arguments.done"
        })
        .collect::<Vec<_>>();
    assert!(!function_events.is_empty());
    for event in function_events {
        let value = event.get("item").unwrap_or(event);
        assert_eq!(value["namespace"], "collaboration");
        assert_eq!(value["name"], "wait_agent");
    }
    assert!(stream_body.contains("data: [DONE]"));
    assert!(!stream_body.contains("collaboration__wait_agent"));
}

#[tokio::test]
async fn responses_route_enforces_parallel_tool_call_constraint() {
    let tools = json!([
        {"type": "function", "name": "weather", "parameters": {"type": "object"}},
        {"type": "function", "name": "clock", "parameters": {"type": "object"}}
    ]);
    let sync = post_json(
        router_with_stub_api_response("", two_tool_api_response()),
        "/v1/responses",
        json!({
            "model": "stub-model",
            "input": "Use both tools",
            "tools": tools.clone(),
            "parallel_tool_calls": false
        }),
    )
    .await;
    assert_eq!(sync.status(), AxumStatusCode::INTERNAL_SERVER_ERROR);

    let stream = post_json(
        router_with_stub_api_response("", two_tool_api_response()),
        "/v1/responses",
        json!({
            "model": "stub-model",
            "input": "Use both tools",
            "tools": tools,
            "parallel_tool_calls": false,
            "stream": true
        }),
    )
    .await;
    assert_eq!(stream.status(), AxumStatusCode::OK);
    let body = response_text(stream).await;
    assert!(
        body.contains("event: response.failed"),
        "missing failure: {body}"
    );
    assert!(
        !body.contains("event: response.completed"),
        "must not complete: {body}"
    );
    assert!(
        body.contains("data: [DONE]"),
        "missing terminal marker: {body}"
    );
}

#[tokio::test]
async fn responses_route_streams_incomplete_terminal_event() {
    let response = post_json(
        router_with_stub_finish_reason("partial", FinishReason::Length),
        "/v1/responses",
        json!({"model": "stub-model", "input": "answer", "stream": true}),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert!(
        body.contains("event: response.incomplete"),
        "missing incomplete terminal event: {body}"
    );
    assert!(
        !body.contains("event: response.completed"),
        "incomplete response must not emit completed: {body}"
    );
    assert!(
        body.contains("data: [DONE]"),
        "missing terminal marker: {body}"
    );
    let events = responses_sse_json_events(&body);
    let output_done = events
        .iter()
        .find(|event| event["type"] == "response.output_item.done")
        .expect("incomplete output item done event");
    assert_eq!(output_done["item"]["status"], "incomplete");
    let terminal = events
        .iter()
        .find(|event| event["type"] == "response.incomplete")
        .expect("incomplete terminal event");
    assert_eq!(terminal["response"]["output"][0]["status"], "incomplete");
}

#[tokio::test]
async fn responses_route_marks_sync_length_output_incomplete() {
    let response = post_json(
        router_with_stub_finish_reason("partial", FinishReason::Length),
        "/v1/responses",
        json!({"model": "stub-model", "input": "answer"}),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_json(response).await;
    assert_eq!(body["status"], "incomplete");
    assert_eq!(body["output"][0]["status"], "incomplete");
}

#[tokio::test]
async fn responses_route_rejects_state_and_non_function_tools() {
    for (extra, param) in [
        (json!({"store": true}), "store"),
        (
            json!({"previous_response_id": "resp_previous"}),
            "previous_response_id",
        ),
        (
            json!({"tools": [{"type": "mcp", "server_label": "docs"}]}),
            "tools[0].type",
        ),
    ] {
        let mut body = json!({"model": "stub-model", "input": "hello"});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let response = post_json(router_with_stub("unused"), "/v1/responses", body).await;
        assert_eq!(response.status(), AxumStatusCode::BAD_REQUEST);
        let error = response_json(response).await;
        assert_eq!(error["error"]["param"], param, "error: {error}");
    }
}

#[tokio::test]
async fn responses_mvp_keeps_chat_completions_route_working() {
    let response = post_json(
        router_with_stub("chat still works"),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "hello"}]
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_json(response).await;
    assert_eq!(body["choices"][0]["message"]["content"], "chat still works");
}
