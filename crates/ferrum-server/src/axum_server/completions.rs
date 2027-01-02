//! Legacy text completions, including streaming responses.

use super::*;

fn convert_completion_request(request: &CompletionsRequest) -> InferenceRequest {
    let prompt = request
        .prompt
        .as_text()
        .expect("completion prompt validated before conversion");
    InferenceRequest {
        id: RequestId(Uuid::new_v4()),
        model_id: ModelId(request.model.clone()),
        prompt: prompt.to_string(),
        sampling_params: SamplingParams {
            max_tokens: request.max_tokens.unwrap_or(DEFAULT_COMPLETION_MAX_TOKENS) as usize,
            temperature: request.temperature.unwrap_or(DEFAULT_SAMPLING_TEMPERATURE),
            top_p: request.top_p.unwrap_or(DEFAULT_SAMPLING_TOP_P),
            top_k: None,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            stop_sequences: request.stop.clone().unwrap_or_default(),
            seed: None,
            min_p: None,
            tfs: None,
            typical_p: None,
            mirostat: None,
            response_format: ferrum_types::ResponseFormat::Text,
            structured_output_start: StructuredOutputStart::Immediate,
            response_completion_boundary: ResponseCompletionBoundary::Immediate,
            model_output_protocol: ferrum_types::ModelOutputProtocol::Text,
        },
        stream: request.stream.unwrap_or(false),
        priority: Priority::Normal,
        client_id: None,
        session_id: None,
        created_at: chrono::Utc::now(),
        ingress: None,
        prompt_media: Vec::new(),
        api_request: Some(ferrum_types::ApiRequest::Completion(
            ferrum_types::ApiCompletionRequest {
                prompt: prompt.to_string(),
                response_format: None,
            },
        )),
        evidence_request: Default::default(),
        metadata: if request.max_tokens.is_none() {
            HashMap::from([(
                DEFAULT_MAX_TOKENS_METADATA_KEY.to_string(),
                serde_json::json!(true),
            )])
        } else {
            HashMap::new()
        },
    }
}

async fn handle_completions_sync(
    state: AppState,
    openai_request: CompletionsRequest,
    inference_request: InferenceRequest,
) -> std::result::Result<Response, ServerError> {
    let engine = state.llm.clone().ok_or_else(|| {
        ServerError::ServiceUnavailable("LLM engine not loaded; completions unavailable".into())
    })?;
    match engine.infer(inference_request).await {
        Ok(output) => {
            let InferenceResponse {
                text: output_text,
                finish_reason,
                usage,
                api_response,
                ..
            } = output.response();
            let stop_sequences = openai_request.stop.clone().unwrap_or_default();
            let mut text = strip_after_stop(&output_text, &stop_sequences);
            let mut openai_finish_reason = finish_reason_to_string(&finish_reason);
            if let Some(ferrum_types::ApiResponse::Completion(completion_response)) =
                api_response.as_ref()
            {
                text = strip_after_stop(&completion_response.text, &stop_sequences);
                if let Some(reason) = &completion_response.finish_reason {
                    openai_finish_reason = reason.clone();
                }
            }
            let response = CompletionsResponse {
                id: Uuid::new_v4().to_string(),
                object: "text_completion".to_string(),
                created: chrono::Utc::now().timestamp() as u64,
                model: openai_request.model,
                choices: vec![CompletionChoice {
                    text,
                    index: 0,
                    finish_reason: Some(openai_finish_reason),
                }],
                usage: Some(openai_usage_from_token_usage(&usage)),
            };
            let response = output::Retained::new(output.output_session(), response)
                .map_err(server_error_from_ferrum_error)?;
            output::json_response(response.output_session(), response.value())
                .await
                .map_err(server_error_from_ferrum_error)
        }
        Err(e) => {
            error!(target: HTTP_TRACE_TARGET, "Completion generation failed: {}", e);
            Err(server_error_from_ferrum_error(e))
        }
    }
}

async fn handle_completions_stream(
    state: AppState,
    openai_request: CompletionsRequest,
    inference_request: InferenceRequest,
) -> std::result::Result<Response, ServerError> {
    let engine = state.llm.clone().ok_or_else(|| {
        ServerError::ServiceUnavailable("LLM engine not loaded; completions unavailable".into())
    })?;
    let request_id = Uuid::new_v4().to_string();

    // Resolve startup rejection before sending SSE headers, as on the Chat
    // route. Once a stream exists, later failures remain SSE error events.
    let mut stream = engine.infer_stream(inference_request).await.map_err(|e| {
        error!(target: HTTP_TRACE_TARGET, "Failed to start completion stream: {}", e);
        server_error_from_ferrum_error(e)
    })?;
    let session = stream.output_session().clone();
    let body_session = session.clone();
    let frames = async_stream::try_stream! {
        while let Some(result) = stream.next().await {
            match result {
                Ok(owned_chunk) => {
                    let chunk = owned_chunk.chunk();
                    let response_chunk = CompletionsResponse {
                        id: request_id.clone(),
                        object: "text_completion".to_string(),
                        created: chrono::Utc::now().timestamp() as u64,
                        model: openai_request.model.clone(),
                        choices: vec![CompletionChoice {
                            text: chunk.text.clone(),
                            index: 0,
                            finish_reason: chunk
                                .finish_reason
                                .as_ref()
                                .map(finish_reason_to_string),
                        }],
                        usage: None,
                    };
                    let encoded = match output::Retained::new(&session, response_chunk) { Ok(value) => output::encode_json(&session, None, value.value()).await, Err(error) => Err(error) };
                    let (bytes, terminal_error) = output::chat_encoding_result(&session, encoded)?;
                    if terminal_error {
                        drop(owned_chunk);
                        drop(stream);
                        yield bytes;
                        return;
                    }
                    yield bytes;
                    if chunk.finish_reason.is_some() {
                        if let Some(usage) = chunk.usage.as_ref().map(openai_usage_from_token_usage)
                        {
                            let final_chunk = CompletionsResponse {
                                id: request_id.clone(),
                                object: "text_completion".to_string(),
                                created: chrono::Utc::now().timestamp() as u64,
                                model: openai_request.model.clone(),
                                choices: vec![],
                                usage: Some(usage),
                            };
                            let encoded = match output::Retained::new(&session, final_chunk) { Ok(value) => output::encode_json(&session, None, value.value()).await, Err(error) => Err(error) };
                            let (bytes, terminal_error) = output::chat_encoding_result(&session, encoded)?;
                            if terminal_error {
                                drop(owned_chunk);
                                drop(stream);
                                yield bytes;
                                return;
                            }
                            yield bytes;
                        }
                        let encoded = output::encode_done(&session).await;
                        let (bytes, terminal_error) = output::chat_encoding_result(&session, encoded)?;
                        if terminal_error {
                            drop(owned_chunk);
                            drop(stream);
                            yield bytes;
                            return;
                        }
                        yield bytes;
                        break;
                    }
                }
                Err(e) => {
                    error!(target: HTTP_TRACE_TARGET, "Completion stream generation error: {}", e);
                    let bytes = output::encode_chat_failure(&session, &stream_error_payload(
                        e.to_string(),
                        "internal_server_error",
                        None,
                    ))?;
                    drop(stream);
                    yield bytes;
                    return;
                }
            }
        }
    };
    Ok(output::sse_response(body_session, frames))
}

/// Other handlers
pub(super) async fn completions_handler(
    State(state): State<AppState>,
    request: std::result::Result<Json<CompletionsRequest>, JsonRejection>,
) -> std::result::Result<Response, ServerError> {
    let ingress = RequestIngressAnchor::capture(RequestIngressBoundary::HttpHandler);
    #[cfg(test)]
    if let Some(observer) = &state.request_construction_observer {
        observer(ingress, "completion_prompt");
    }
    let Json(request) = request.map_err(|e| {
        ServerError::invalid_request(format!("invalid completions request: {e}"), None)
    })?;
    validate_completion_request(&request)?;
    let (engine_model_id, lora_adapter) =
        resolve_request_model(&state, &request.model, ServedModelKind::Llm)?;
    let mut inference_request = convert_completion_request(&request);
    inference_request.ingress = Some(ingress);
    apply_served_model_resolution(&mut inference_request, engine_model_id, lora_adapter);
    if request.stream.unwrap_or(false) {
        handle_completions_stream(state, request, inference_request).await
    } else {
        handle_completions_sync(state, request, inference_request).await
    }
}

fn validate_completion_request(
    request: &CompletionsRequest,
) -> std::result::Result<(), ServerError> {
    if request.prompt.as_text().is_none() {
        return Err(ServerError::invalid_request(
            "only string prompt is supported for completions",
            Some("prompt"),
        ));
    }
    if let Some(n) = request.n {
        if n != 1 {
            return Err(ServerError::unsupported_feature(
                "only n=1 is supported for completions",
                Some("n"),
            ));
        }
    }
    if request.logprobs.is_some() {
        return Err(ServerError::unsupported_feature(
            "logprobs is not supported for completions",
            Some("logprobs"),
        ));
    }
    if request
        .logit_bias
        .as_ref()
        .is_some_and(|bias| !bias.is_empty())
    {
        return Err(ServerError::unsupported_feature(
            "logit_bias is not supported",
            Some("logit_bias"),
        ));
    }
    Ok(())
}
