use super::*;

#[tokio::test]
async fn route_models_lists_loaded_stub_model() {
    let response = get(router_with_stub("ok"), "/v1/models").await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_json(response).await;
    assert_eq!(body["object"], "list");
    let data = body["data"].as_array().expect("models data array");
    assert_eq!(data.len(), 1, "body: {body}");
    assert_eq!(data[0]["id"], "stub-model");
    assert_eq!(data[0]["object"], "model");
    assert_eq!(data[0]["owned_by"], "ferrum");
    assert!(data[0]["created"].as_u64().unwrap_or_default() > 0);
    assert_eq!(data[0]["modalities"], json!(["text"]));
    assert!(data[0]["permission"].as_array().unwrap().is_empty());
    assert!(data[0]["root"].is_null());
    assert!(data[0]["parent"].is_null());
    assert!(data[0].get("max_model_len").is_none());
}

#[tokio::test]
async fn route_chat_public_alias_maps_to_internal_model_and_is_echoed() {
    let engine = Arc::new(CapturingLlm::new());
    let registry = ServedModelRegistry::try_new(
        "qwen3",
        ServedModelKind::Llm,
        vec!["served-alias".to_string(), "secondary-alias".to_string()],
        vec![],
    )
    .unwrap();
    let router = AxumServer::from_llm(engine.clone())
        .with_served_model_registry(registry)
        .build_router()
        .unwrap();
    let response = post_json(
        router,
        "/v1/chat/completions",
        json!({
            "model": "secondary-alias",
            "messages": [{"role": "user", "content": "Say hi"}],
            "max_tokens": 8
        }),
    )
    .await;

    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_json(response).await;
    assert_eq!(body["model"], "secondary-alias");
    assert_eq!(engine.last_request().model_id, ModelId::new("qwen3"));
}

#[tokio::test]
async fn route_models_lists_public_aliases_without_internal_model_id() {
    let registry = ServedModelRegistry::try_new(
        "qwen3",
        ServedModelKind::Llm,
        vec!["served-alias".to_string(), "secondary-alias".to_string()],
        vec![],
    )
    .unwrap();
    let router = AxumServer::from_llm(Arc::new(CapturingLlm::new()))
        .with_served_model_registry(registry)
        .build_router()
        .unwrap();
    let body = response_json(get(router, "/v1/models").await).await;
    let ids = body["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["id"].as_str().unwrap())
        .collect::<Vec<_>>();

    assert_eq!(ids, vec!["served-alias", "secondary-alias"]);
    assert!(!ids.contains(&"qwen3"));
    assert!(body["data"]
        .as_array()
        .unwrap()
        .iter()
        .all(|entry| entry["modalities"] == json!(["text"])));
}

#[tokio::test]
async fn route_models_reports_engine_capacity_for_public_aliases_and_adapters() {
    let capacity = 3072;
    let engine = StubLlm {
        adapter_support: AdapterExecutionSupport::PerSequenceLora,
        context_capacity: Some(capacity),
        ..StubLlm::new("ok")
    };
    let registry = ServedModelRegistry::try_new(
        "stub-model",
        ServedModelKind::Llm,
        vec!["public-model".to_owned(), "second-alias".to_owned()],
        vec![LoraAdapterModel::new(
            "sql",
            "public-model:sql",
            "/tmp/adapter",
        )],
    )
    .unwrap();
    let router = AxumServer::from_llm(Arc::new(engine))
        .with_served_model_registry(registry)
        .build_router()
        .unwrap();
    let body = response_json(get(router, "/v1/models").await).await;
    let entries = body["data"].as_array().unwrap();
    assert_eq!(entries.len(), 3);
    for entry in entries {
        assert_eq!(entry["max_model_len"], capacity);
    }
}

#[tokio::test]
async fn route_models_lists_startup_lora_adapters() {
    let router = AxumServer::from_llm(Arc::new(
        StubLlm::new("ok").with_adapter_support(AdapterExecutionSupport::PerSequenceLora),
    ))
    .with_lora_adapters(
        "stub-model",
        vec![LoraAdapterModel::new(
            "sql",
            "stub-model:sql",
            "/tmp/sql-adapter",
        )],
    )
    .unwrap()
    .build_router()
    .unwrap();
    let response = get(router, "/v1/models").await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_json(response).await;
    let data = body["data"].as_array().expect("models data array");
    let ids: Vec<_> = data
        .iter()
        .map(|item| item["id"].as_str().unwrap_or_default())
        .collect();
    assert!(ids.contains(&"stub-model"), "body: {body}");
    assert!(ids.contains(&"stub-model:sql"), "body: {body}");
    let adapter = data
        .iter()
        .find(|item| item["id"] == "stub-model:sql")
        .expect("adapter model");
    assert_eq!(adapter["root"], "stub-model");
    assert_eq!(adapter["parent"], "stub-model");
    assert_eq!(adapter["modalities"], json!(["text"]));
}

#[tokio::test]
async fn route_chat_lora_adapter_maps_internal_request_to_base_model() {
    let (router, engine) = router_with_capturing_lora_llm();
    let response = post_json(
        router,
        "/v1/chat/completions",
        json!({
            "model": "qwen3:sql",
            "messages": [{"role": "user", "content": "Say hi"}],
            "max_tokens": 8,
            "temperature": 0.0
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_json(response).await;
    assert_eq!(body["model"], "qwen3:sql");
    let captured = engine.last_request();
    assert_eq!(captured.model_id, ModelId::new("qwen3"));
    assert_eq!(captured.metadata["ferrum_lora_adapter"], "sql");
    assert_eq!(captured.metadata["ferrum_lora_model_id"], "qwen3:sql");
}

#[tokio::test]
async fn route_chat_base_model_still_uses_base_path_with_lora_loaded() {
    let (router, engine) = router_with_capturing_lora_llm();
    let response = post_json(
        router,
        "/v1/chat/completions",
        json!({
            "model": "qwen3",
            "messages": [{"role": "user", "content": "Say hi"}],
            "max_tokens": 8,
            "temperature": 0.0
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let captured = engine.last_request();
    assert_eq!(captured.model_id, ModelId::new("qwen3"));
    assert!(!captured.metadata.contains_key("ferrum_lora_adapter"));
}

#[tokio::test]
async fn route_chat_unknown_lora_adapter_returns_openai_model_error() {
    let (router, _) = router_with_capturing_lora_llm();
    let response = post_json(
        router,
        "/v1/chat/completions",
        json!({
            "model": "qwen3:missing",
            "messages": [{"role": "user", "content": "Say hi"}],
            "max_tokens": 8
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::BAD_REQUEST);
    let body = response_json(response).await;
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["param"], "model");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("unknown model"),
        "body: {body}"
    );
}

#[tokio::test]
async fn route_chat_unknown_served_model_returns_openai_model_error() {
    let engine = Arc::new(CapturingLlm::new());
    let router = AxumServer::from_llm(engine.clone()).build_router().unwrap();
    let response = post_json(
        router,
        "/v1/chat/completions",
        json!({
            "model": "not-a-loaded-model",
            "messages": [{"role": "user", "content": "Say hi"}],
            "max_tokens": 8
        }),
    )
    .await;
    assert_eq!(response.status(), AxumStatusCode::BAD_REQUEST);
    let body = response_json(response).await;
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["param"], "model");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("unknown model"),
        "body: {body}"
    );
    assert!(!engine.has_captured_request());
}

#[tokio::test]
async fn route_models_without_engine_returns_empty_list() {
    let response = get(router_without_llm(), "/v1/models").await;
    assert_eq!(response.status(), AxumStatusCode::OK);
    let body = response_json(response).await;
    assert_eq!(body["object"], "list");
    assert!(body["data"].as_array().unwrap().is_empty(), "body: {body}");
}
