use super::*;

#[tokio::test]
async fn native_vision_chat_preserves_media_order_and_user_text_boundaries() {
    let url = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAOkpN4YAAAAASUVORK5CYII=";
    let request = json!({"model":"served-alias","messages":[{"role":"user","content":[
            {"type":"text","text":"A<|image_pad|>"},{"type":"image_url","image_url":{"url":url}},
            {"type":"text","text":"B"},{"type":"image_url","image_url":{"url":url}},
            {"type":"text","text":"C"}]}]});
    let wire: ChatCompletionsRequest = serde_json::from_value(request.clone()).unwrap();
    assert_eq!(
        serde_json::to_value(&wire.messages[0]).unwrap()["content"],
        request["messages"][0]["content"]
    );
    let sanitized = sanitized_chat_request_body(&wire).to_string();
    assert!(!sanitized.contains("iVBORw0") && !sanitized.contains("A<|image_pad|>"));
    let mut template = ModelChatTemplate::qwen4("tokenizer_config.json".into());
    let (unsupported, _) = router_with_capturing_llm_and_template(template.clone());
    assert_eq!(
        post_json(unsupported, "/v1/chat/completions", request.clone())
            .await
            .status(),
        AxumStatusCode::BAD_REQUEST
    );
    template.supports_image_input = true;
    let (router, engine) = router_with_capturing_llm_and_template(template);
    assert_eq!(
        post_json(router, "/v1/chat/completions", request)
            .await
            .status(),
        AxumStatusCode::OK
    );
    let req = engine.last_request();
    let marker = "<|vision_start|><|image_pad|><|vision_end|>";
    assert!(req
        .prompt
        .contains(&format!("A<|image_pad|>{marker}B{marker}C")));
    assert_eq!(req.prompt_media.len(), 2);
    assert!(req
        .prompt_media
        .iter()
        .all(|m| m.kind == ferrum_types::PromptMediaKind::Image
            && m.mime_type == "image/png"
            && m.bytes.starts_with(b"\x89PNG")));
    let parts: Vec<ferrum_types::PromptTokenSegment> =
        serde_json::from_value(req.metadata[ferrum_types::PROMPT_SEGMENTS_METADATA_KEY].clone())
            .unwrap();
    let mut start = 0;
    let marked = parts
        .iter()
        .filter_map(|s| {
            let text = &req.prompt[start..s.end];
            start = s.end;
            (text.contains("<|image_pad|>")).then_some((text, s.allow_special))
        })
        .collect::<Vec<_>>();
    assert_eq!(
        marked,
        vec![("A<|image_pad|>", false), (marker, true), (marker, true)]
    );
}

#[tokio::test]
async fn native_video_chat_requires_the_video_encoder_and_preserves_mixed_media_order() {
    let video = "data:video/mp4;base64,AAAAEGZ0eXBpc29tAAAAAA==";
    let image = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAOkpN4YAAAAASUVORK5CYII=";
    let request = json!({"model":"served-alias","messages":[{"role":"user","content":[
        {"type":"text","text":"A<|video_pad|>"},{"type":"video_url","video_url":{"url":video}},
        {"type":"text","text":"B"},{"type":"image_url","image_url":{"url":image}},
        {"type":"video_url","video_url":{"url":video}}
    ]}]});
    let mut template = ModelChatTemplate::qwen4("tokenizer_config.json".into());
    template.supports_image_input = true;
    let (router, _) = router_with_capturing_llm_and_template(template.clone());
    assert_eq!(
        post_json(router, "/v1/chat/completions", request.clone())
            .await
            .status(),
        AxumStatusCode::BAD_REQUEST
    );
    template.supports_video_input = true;
    let (router, engine) = router_with_capturing_llm_and_template(template);
    assert_eq!(
        post_json(router, "/v1/chat/completions", request)
            .await
            .status(),
        AxumStatusCode::OK
    );
    let req = engine.last_request();
    let video_marker = "<|vision_start|><|video_pad|><|vision_end|>";
    let image_marker = "<|vision_start|><|image_pad|><|vision_end|>";
    assert!(req.prompt.contains(&format!(
        "A<|video_pad|>{video_marker}B{image_marker}{video_marker}"
    )));
    let kinds = req
        .prompt_media
        .iter()
        .map(|m| (m.kind, m.mime_type.as_str()))
        .collect::<Vec<_>>();
    use ferrum_types::PromptMediaKind::{Image, Video};
    assert_eq!(
        kinds,
        [
            (Video, "video/mp4"),
            (Image, "image/png"),
            (Video, "video/mp4")
        ]
    );
    assert_eq!(&req.prompt_media[0].bytes[4..8], b"ftyp");
}

#[tokio::test]
async fn route_rejects_multimodal_content_with_400() {
    for content in [
        json!([{"type": "image_url", "image_url": {"url": "https://example.com/image.png"}}]),
        json!([{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]),
        json!([{"type": "video_url", "video_url": {"url": "https://example.com/video.mp4"}}]),
        json!([
            {"type": "text", "text": "describe this"},
            {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}}
        ]),
    ] {
        let response = post_json(
            router_with_stub("unused"),
            "/v1/chat/completions",
            json!({
                "model": "stub-model",
                "messages": [{"role": "user", "content": content}]
            }),
        )
        .await;
        assert_eq!(response.status(), AxumStatusCode::BAD_REQUEST);
        let body = response_json(response).await;
        assert_eq!(body["error"]["type"], "invalid_request_error");
        let message = body["error"]["message"].as_str().unwrap();
        assert!(
            message.contains("base64 data URL") || message.contains("PNG, JPEG or WebP"),
            "{body}"
        );
    }
}

#[test]
fn unsupported_multimodal_content_is_not_silently_dropped() {
    let err = serde_json::from_value::<ChatCompletionsRequest>(json!({
        "model": "stub-model",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "describe this"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
            ]
        }]
    }))
    .expect_err("unsupported content part should fail parsing");
    assert!(
        err.to_string().contains("PNG, JPEG or WebP"),
        "unexpected error: {err}"
    );
}
