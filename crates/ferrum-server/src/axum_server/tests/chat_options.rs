use super::*;

#[tokio::test]
async fn chat_omitted_output_budget_uses_auto_ceiling() {
    let (router, engine) = router_with_capturing_llm();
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

    let request = engine.last_request();
    assert_eq!(request.sampling_params.max_tokens, 4096);
    assert_eq!(
        request.metadata.get(DEFAULT_MAX_TOKENS_METADATA_KEY),
        Some(&serde_json::json!(true))
    );
}

#[tokio::test]
async fn chat_accepts_stop_string_and_max_completion_tokens() {
    let (router, engine) = router_with_capturing_llm();
    let response = post_json(
        router,
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 99,
            "max_completion_tokens": 3,
            "stop": "<END>"
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);

    let request = engine.last_request();
    let defaults = default_chat_sampling_params();
    assert_eq!(request.sampling_params.max_tokens, 3);
    assert!(!request
        .metadata
        .contains_key(DEFAULT_MAX_TOKENS_METADATA_KEY));
    assert_eq!(request.sampling_params.temperature, defaults.temperature);
    assert_eq!(
        request.sampling_params.repetition_penalty,
        defaults.repetition_penalty
    );
    assert_eq!(request.sampling_params.stop_sequences, vec!["<END>"]);
}

#[tokio::test]
async fn chat_maps_vllm_sampling_extensions_without_hidden_defaults() {
    let (router, engine) = router_with_capturing_llm();
    let response = post_json(
        router,
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "hello"}],
            "top_k": 20,
            "min_p": 0.05,
            "repetition_penalty": 1.25
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);

    let request = engine.last_request();
    assert_eq!(request.sampling_params.top_k, Some(20));
    assert_eq!(request.sampling_params.min_p, Some(0.05));
    assert_eq!(request.sampling_params.repetition_penalty, 1.25);
}

#[tokio::test]
async fn chat_normalizes_disabled_sampling_extensions_and_rejects_invalid_ranges() {
    let (router, engine) = router_with_capturing_llm();
    let response = post_json(
        router,
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "hello"}],
            "top_k": -1,
            "min_p": 0.0,
            "repetition_penalty": 1.0
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let request = engine.last_request();
    assert_eq!(request.sampling_params.top_k, None);
    assert_eq!(request.sampling_params.min_p, None);
    assert_eq!(request.sampling_params.repetition_penalty, 1.0);

    for (field, value) in [
        ("top_k", json!(-2)),
        ("min_p", json!(1.01)),
        ("repetition_penalty", json!(0.0)),
        ("presence_penalty", json!(2.01)),
        ("frequency_penalty", json!(-2.01)),
    ] {
        let (router, _) = router_with_capturing_llm();
        let response = post_json(
            router,
            "/v1/chat/completions",
            json!({
                "model": "stub-model",
                "messages": [{"role": "user", "content": "hello"}],
                (field): value
            }),
        )
        .await;
        assert_eq!(response.status(), AxumStatusCode::BAD_REQUEST, "{field}");
        let body = response_json(response).await;
        assert_eq!(body["error"]["param"], field);
    }
}

#[tokio::test]
async fn chat_request_forbids_initial_think_close_token() {
    let engine = Arc::new(CapturingLlm::new());
    let router = AxumServer::from_llm(engine.clone()).build_router().unwrap();
    let response = post_json(
        router,
        "/v1/chat/completions",
        json!({
            "model": "qwen3",
            "messages": [{"role": "user", "content": "hello"}]
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);

    let request = engine.last_request();
    assert_eq!(
        request
            .metadata
            .get(INITIAL_FORBIDDEN_TOKEN_TEXTS_METADATA_KEY),
        Some(&serde_json::json!([THINK_END_TAG]))
    );
}

#[tokio::test]
async fn omitted_enable_thinking_preserves_model_template_default() {
    let template = ModelChatTemplate::new(
            "{% for message in messages %}{{ '<|im_start|>' ~ message.role ~ '\n' ~ message.content ~ '<|im_end|>\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% if enable_thinking is defined and enable_thinking is false %}{{ '<think>\n\n</think>\n\n' }}{% else %}{{ '<think>\n' }}{% endif %}{% endif %}",
            "test-template",
        );
    let (router, engine) = router_with_capturing_llm_and_template(template);
    let response = post_json(
        router,
        "/v1/chat/completions",
        json!({
            "model": "served-alias",
            "messages": [{"role": "user", "content": "hello"}]
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);

    let request = engine.last_request();
    assert!(request.prompt.ends_with("<|im_start|>assistant\n<think>\n"));
    assert!(!request
        .metadata
        .contains_key(INITIAL_FORBIDDEN_TOKEN_TEXTS_METADATA_KEY));
}

#[tokio::test]
async fn server_thinking_default_applies_but_request_override_wins() {
    let template = ModelChatTemplate::new(
            "{% if add_generation_prompt %}<assistant>{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% else %}<think>\n{% endif %}{% endif %}",
            "test-template",
        );
    let (router, engine) = router_with_capturing_llm_and_template_default(template, Some(false));

    let response = post_json(
        router.clone(),
        "/v1/chat/completions",
        json!({
            "model": "served-alias",
            "messages": [{"role": "user", "content": "hello"}]
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let request = engine.last_request();
    assert_eq!(request.prompt, "<assistant><think>\n\n</think>\n\n");
    assert_eq!(
        request
            .metadata
            .get(INITIAL_FORBIDDEN_TOKEN_TEXTS_METADATA_KEY),
        Some(&serde_json::json!([THINK_END_TAG, THINK_START_TAG]))
    );

    let response = post_json(
        router,
        "/v1/chat/completions",
        json!({
            "model": "served-alias",
            "messages": [{"role": "user", "content": "hello"}],
            "chat_template_kwargs": {"enable_thinking": true}
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let request = engine.last_request();
    assert_eq!(request.prompt, "<assistant><think>\n");
    assert!(!request
        .metadata
        .contains_key(INITIAL_FORBIDDEN_TOKEN_TEXTS_METADATA_KEY));
}

#[tokio::test]
async fn chat_template_enable_thinking_true_overrides_default() {
    let template = ModelChatTemplate::new(
            "{% if add_generation_prompt %}<assistant>{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% else %}<think>\n{% endif %}{% endif %}",
            "test-template",
        );
    let (router, engine) = router_with_capturing_llm_and_template(template);
    let response = post_json(
        router,
        "/v1/chat/completions",
        json!({
            "model": "served-alias",
            "messages": [{"role": "user", "content": "hello"}],
            "chat_template_kwargs": {"enable_thinking": true}
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);

    let request = engine.last_request();
    assert_eq!(request.prompt, "<assistant><think>\n");
    assert!(!request
        .metadata
        .contains_key(INITIAL_FORBIDDEN_TOKEN_TEXTS_METADATA_KEY));
}

#[tokio::test]
async fn chat_template_enable_thinking_false_is_a_hard_override() {
    let template = ModelChatTemplate::new(
            "{% if add_generation_prompt %}<assistant>{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% else %}<think>\n{% endif %}{% endif %}",
            "test-template",
        );
    let (router, engine) = router_with_capturing_llm_and_template(template);
    let response = post_json(
        router,
        "/v1/chat/completions",
        json!({
            "model": "served-alias",
            "messages": [{"role": "user", "content": "hello"}],
            "chat_template_kwargs": {"enable_thinking": false}
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);

    let request = engine.last_request();
    assert_eq!(request.prompt, "<assistant><think>\n\n</think>\n\n");
    assert_eq!(
        request
            .metadata
            .get(INITIAL_FORBIDDEN_TOKEN_TEXTS_METADATA_KEY),
        Some(&serde_json::json!([THINK_END_TAG, THINK_START_TAG]))
    );
}

#[tokio::test]
async fn chat_template_reasoning_effort_is_typed_and_rendered() {
    let template = ModelChatTemplate::new(
            "{% if reasoning_effort is defined %}Reasoning: {{ reasoning_effort }}{% else %}Reasoning: model-default{% endif %}",
            "test-template",
        );
    let (router, engine) = router_with_capturing_llm_and_template(template);
    let response = post_json(
        router.clone(),
        "/v1/chat/completions",
        json!({
            "model": "served-alias",
            "messages": [{"role": "user", "content": "hello"}],
            "chat_template_kwargs": {"reasoning_effort": "low"}
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    assert_eq!(engine.last_request().prompt, "Reasoning: low");

    let response = post_json(
        router.clone(),
        "/v1/chat/completions",
        json!({
            "model": "served-alias",
            "messages": [{"role": "user", "content": "hello"}],
            "chat_template_kwargs": {"reasoning_effort": "xhigh"}
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    assert_eq!(engine.last_request().prompt, "Reasoning: xhigh");

    for invalid in [json!("extreme"), json!(1)] {
        let response = post_json(
            router.clone(),
            "/v1/chat/completions",
            json!({
                "model": "served-alias",
                "messages": [{"role": "user", "content": "hello"}],
                "chat_template_kwargs": {"reasoning_effort": invalid}
            }),
        )
        .await;
        assert_eq!(response.status(), AxumStatusCode::BAD_REQUEST);
        let body = response_json(response).await;
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert!(body["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("reasoning_effort"));
    }
}

#[tokio::test]
async fn chat_template_enable_thinking_rejects_non_bool() {
    let template = ModelChatTemplate::new(
        "{% if add_generation_prompt %}<assistant>{% endif %}",
        "test-template",
    );
    let (router, _) = router_with_capturing_llm_and_template(template);
    let response = post_json(
        router,
        "/v1/chat/completions",
        json!({
            "model": "served-alias",
            "messages": [{"role": "user", "content": "hello"}],
            "chat_template_kwargs": {"enable_thinking": "false"}
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::BAD_REQUEST);
    let body = response_json(response).await;
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(body["error"]["message"]
        .as_str()
        .unwrap_or_default()
        .contains("chat_template_kwargs.enable_thinking must be a boolean"));
}

#[tokio::test]
async fn stop_string_strips_chat_and_completion_suffixes() {
    let chat = post_json(
        router_with_stub("hello<END>"),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "hello"}],
            "stop": "<END>"
        }),
    )
    .await;
    assert_eq!(chat.status(), AxumStatusCode::OK);
    let chat_body = response_json(chat).await;
    assert_eq!(chat_body["choices"][0]["message"]["content"], "hello");

    let completion = post_json(
        router_with_stub("done<END>"),
        "/v1/completions",
        json!({
            "model": "stub-model",
            "prompt": "complete",
            "stop": "<END>"
        }),
    )
    .await;
    assert_eq!(completion.status(), AxumStatusCode::OK);
    let completion_body = response_json(completion).await;
    assert_eq!(completion_body["choices"][0]["text"], "done");
}

#[test]
fn started_in_think_parse_streams_reasoning_before_end_tag() {
    // R1-distill templates open `<think>` inside the prompt, so the
    // generated text never contains the start tag. Mid-think text must
    // be reasoning, not content (this leaked as content deltas before).
    let parsed = parse_reasoning_response_started_in_think("Okay, the user wants");
    assert_eq!(parsed.reasoning.as_deref(), Some("Okay, the user wants"));
    assert_eq!(parsed.content, "");

    let parsed = parse_reasoning_response_started_in_think("thinking...</think>\nanswer");
    assert_eq!(parsed.reasoning.as_deref(), Some("thinking..."));
    assert_eq!(parsed.content, "answer");

    // Model re-opening its own think block defers to the normal parse.
    let parsed = parse_reasoning_response_started_in_think("<think>\nx\n</think>\n\nanswer");
    assert_eq!(parsed.reasoning.as_deref(), Some("\nx\n"));
    assert_eq!(parsed.content, "answer");
}

#[tokio::test]
async fn chat_response_splits_reasoning_from_content() {
    let response = post_json(
        router_with_stub("<think>\nreasoning\n</think>\n\nfinal answer"),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "hello"}]
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);

    let body = response_json(response).await;
    let message = &body["choices"][0]["message"];
    assert_eq!(message["content"], "final answer");
    assert_eq!(message["reasoning"], "\nreasoning\n");
    assert!(message.get("reasoning_content").is_none());
}

#[tokio::test]
async fn streaming_chat_reasoning_prefix_chunks_do_not_panic_or_leak_content() {
    let response = post_json(
        router_with_stub_stream_chunks(&["<", "think", ">\nreason", "\n</think>\n\nfinal"]),
        "/v1/chat/completions",
        json!({
            "model": "stub-model",
            "messages": [{"role": "user", "content": "think then answer"}],
            "stream": true
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_text(response).await;
    assert!(body.contains("data: [DONE]"), "missing DONE: {body}");
    assert!(
        body.contains(r#""reasoning":"\nreason"#),
        "stream should emit reasoning delta after full think prefix: {body}"
    );
    assert!(!body.contains("\"reasoning_content\":"));
    assert!(
        body.contains(r#""content":"final""#),
        "stream should emit visible content after think close: {body}"
    );
    assert!(
        !body.contains(r#""content":"<"#),
        "partial think prefix must not leak as content: {body}"
    );
}
