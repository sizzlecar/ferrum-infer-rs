//! Chat completion routing and synchronous generation.

use super::*;

/// Main chat completions handler
pub(super) async fn chat_completions_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    request: std::result::Result<Json<ChatCompletionsRequest>, JsonRejection>,
) -> std::result::Result<Response, ServerError> {
    let ingress = RequestIngressAnchor::capture(RequestIngressBoundary::HttpHandler);
    chat_completions_handler_with_phases(State(state), headers, request, None, ingress).await
}

async fn chat_completions_handler_with_phases(
    State(state): State<AppState>,
    headers: HeaderMap,
    request: std::result::Result<Json<ChatCompletionsRequest>, JsonRejection>,
    message_phases: Option<Vec<Option<AssistantMessagePhase>>>,
    ingress: RequestIngressAnchor,
) -> std::result::Result<Response, ServerError> {
    chat_completions_handler_with_projection(
        State(state),
        headers,
        request,
        message_phases,
        None,
        ingress,
    )
    .await
}

pub(super) async fn chat_completions_handler_with_projection(
    State(state): State<AppState>,
    headers: HeaderMap,
    request: std::result::Result<Json<ChatCompletionsRequest>, JsonRejection>,
    mut message_phases: Option<Vec<Option<AssistantMessagePhase>>>,
    response_context: Option<responses::ResponseContext>,
    ingress: RequestIngressAnchor,
) -> std::result::Result<Response, ServerError> {
    #[cfg(test)]
    if let Some(observer) = &state.request_construction_observer {
        observer(ingress, "chat_session_and_prompt");
    }
    let Json(mut request) = request.map_err(|error| {
        ServerError::invalid_request(
            format!(
                "invalid chat completions request: {}",
                json_rejection_detail(&error)
            ),
            None,
        )
    })?;
    let benchmark_correlation = benchmark_request_correlation(&headers)?;
    let cache_policy = CachePolicy::current();
    if message_phases
        .as_ref()
        .is_some_and(|phases| phases.len() != request.messages.len())
    {
        return Err(ServerError::InternalError(
            "Responses message phase metadata did not match input history".to_string(),
        ));
    }
    let session_context =
        state
            .cache
            .prepare_session_request(&mut request, &headers, &cache_policy)?;
    if let Some(phases) = &mut message_phases {
        let prepended = request
            .messages
            .len()
            .checked_sub(phases.len())
            .ok_or_else(|| {
                ServerError::InternalError(
                    "session preparation shortened Responses input history".to_string(),
                )
            })?;
        phases.splice(0..0, std::iter::repeat(None).take(prepended));
    }

    let span =
        span!(target: HTTP_TRACE_TARGET, Level::INFO, "chat_completions", model = %request.model);
    let _enter = span.enter();

    info!(target: HTTP_TRACE_TARGET,
        "Received chat completions request for model: {}",
        request.model
    );
    debug!(target: HTTP_TRACE_TARGET, "Request: {:?}", request);

    // OpenAI spec requires at least one message. Reject empty arrays at
    // the boundary rather than synthesising a fake prompt downstream.
    validate_chat_request(&request)?;
    let (engine_model_id, lora_adapter) =
        resolve_request_model(&state, &request.model, ServedModelKind::Llm)?;

    // Convert OpenAI request to internal format
    let mut inference_request = convert_chat_request_with_template_model_and_default(
        &request,
        &engine_model_id.0,
        state.prompt_template.as_deref(),
        state.default_enable_thinking,
        state.interleaved_system_coalescing.unwrap_or(true),
        message_phases.as_deref(),
    )
    .map_err(server_error_from_ferrum_error)?;
    inference_request.ingress = Some(ingress);
    apply_served_model_resolution(&mut inference_request, engine_model_id, lora_adapter);
    if state.request_dump_dir.is_some() {
        inference_request.evidence_request.capture_prompt_token_ids = true;
    }
    inference_request
        .evidence_request
        .capture_engine_token_timing = state.profile_detail.captures_engine_token_timing();
    if let Err(err) =
        write_chat_request_replay_bundle(&state, &headers, &request, &inference_request)
    {
        warn!(target: HTTP_TRACE_TARGET, "failed to write chat request replay bundle: {}", err);
    }

    // Check if streaming is requested
    if request.stream.unwrap_or(false) {
        handle_chat_completions_stream(
            state,
            request,
            inference_request,
            benchmark_correlation,
            response_context,
            session_context,
        )
        .await
    } else {
        let output = handle_chat_completions_sync(
            state,
            request,
            inference_request,
            session_context,
            benchmark_correlation,
        )
        .await?;
        if let Some(context) = response_context {
            responses::adapt_chat_sync(output, context).await
        } else {
            output::json_response(output.output_session(), output.value())
                .await
                .map_err(server_error_from_ferrum_error)
        }
    }
}

pub(super) struct ParsedChatModelOutput {
    pub(super) visible: ParsedReasoningResponse,
    pub(super) harmony_response: Option<ferrum_types::ApiChatResponse>,
}

pub(super) fn parse_chat_model_output(
    protocol: ModelOutputProtocol,
    text: &str,
    started_in_think: bool,
    finish_reason: FinishReason,
) -> std::result::Result<ParsedChatModelOutput, ServerError> {
    match protocol {
        ModelOutputProtocol::Text | ModelOutputProtocol::GemmaThought => {
            Ok(ParsedChatModelOutput {
                visible: parse_model_reasoning_response(protocol, text, started_in_think)
                    .map_err(|error| ServerError::InternalError(error.to_string()))?,
                harmony_response: None,
            })
        }
        ModelOutputProtocol::HarmonyGptOss => {
            let parsed = parse_harmony_response_for_finish_reason(text, Some(finish_reason))
                .map_err(|error| {
                    ServerError::InternalError(format!(
                        "model output did not satisfy the GPT-OSS Harmony protocol: {error}"
                    ))
                })?;
            let harmony_response =
                parsed
                    .tool_call
                    .map(|tool_call| ferrum_types::ApiChatResponse {
                        message: ferrum_types::ApiChatMessage {
                            role: ferrum_types::ApiMessageRole::Assistant,
                            content: String::new(),
                            name: None,
                            tool_calls: vec![ferrum_types::ApiToolCall {
                                id: format!("call_{}", Uuid::new_v4().simple()),
                                tool_type: "function".to_string(),
                                function: ferrum_types::ApiFunctionCall {
                                    name: tool_call.name,
                                    arguments: tool_call.arguments_json,
                                },
                            }],
                            tool_call_id: None,
                            function_call: None,
                        },
                        finish_reason: Some("tool_calls".to_string()),
                    });
            Ok(ParsedChatModelOutput {
                visible: ParsedReasoningResponse {
                    content: parsed.content,
                    reasoning: parsed.reasoning_content,
                },
                harmony_response,
            })
        }
    }
}

/// Handle streaming chat completions
async fn handle_chat_completions_stream(
    state: AppState,
    openai_request: ChatCompletionsRequest,
    inference_request: InferenceRequest,
    benchmark_correlation: Option<BenchmarkRequestCorrelation>,
    response_context: Option<responses::ResponseContext>,
    session_context: Option<SessionContext>,
) -> std::result::Result<Response, ServerError> {
    let events = chat_stream::open_chat_events(
        state,
        openai_request,
        inference_request,
        benchmark_correlation,
        session_context,
    )
    .await?;
    Ok(match response_context {
        Some(context) => responses::stream::adapt_chat_stream(events, context),
        None => chat_stream::into_response(events),
    })
}

/// Handle non-streaming chat completions
pub(super) type ChatSyncOutput = output::Retained<ChatCompletionsResponse>;

async fn handle_chat_completions_sync(
    state: AppState,
    openai_request: ChatCompletionsRequest,
    inference_request: InferenceRequest,
    session_context: Option<SessionContext>,
    benchmark_correlation: Option<BenchmarkRequestCorrelation>,
) -> std::result::Result<ChatSyncOutput, ServerError> {
    info!(target: HTTP_TRACE_TARGET, "Processing non-streaming chat completion");

    let engine = state.llm.clone().ok_or_else(|| {
        ServerError::ServiceUnavailable("LLM engine not loaded; chat unavailable".into())
    })?;
    let request_chat_api = inference_request
        .api_request
        .as_ref()
        .and_then(|api_request| match api_request {
            ferrum_types::ApiRequest::Chat(chat_request) => {
                ferrum_types::chat_api_may_emit_tool_or_function_call(chat_request)
                    .then(|| chat_request.clone())
            }
            _ => None,
        });
    let model_output_protocol = inference_request.sampling_params.model_output_protocol;
    // R1-distill-style templates open the think block inside the prompt.
    let started_in_think = request_started_in_reasoning(&inference_request);
    let native_render_state = inference_request
        .metadata
        .get(ferrum_types::PROMPT_OPENED_REASONING_METADATA_KEY)
        .and_then(serde_json::Value::as_bool);
    let replay_request_id = inference_request.id.to_string();
    let profile_request_model = openai_request.model.clone();
    let profile_started_at = inference_request.ingress.ok_or_else(|| {
        ServerError::InternalError("HTTP request is missing its handler ingress clock".into())
    })?;
    let request_memory_before = request_memory_sample_before(&state);
    match engine.infer(inference_request).await {
        Ok(output) => {
            let InferenceResponse {
                text: output_text,
                tokens,
                finish_reason,
                usage,
                api_response,
                execution_evidence,
                ..
            } = output.response();
            let finish_reason = *finish_reason;
            if let Err(err) = write_chat_prompt_token_evidence(
                state.request_dump_dir.as_ref().map(|root| root.as_path()),
                &replay_request_id,
                &profile_request_model,
                execution_evidence.as_ref(),
            ) {
                warn!(target: HTTP_TRACE_TARGET, "failed to write chat prompt-token evidence: {}", err);
            }

            // OpenAI stop strings mark a boundary and are not included in the
            // returned completion. Hard structured formats are never repaired
            // here; malformed output must fail the response contract below.
            let stop_sequences = openai_request.stop.clone().unwrap_or_default();
            let content = strip_after_stop(&output_text, &stop_sequences);
            let qwen4 =
                ferrum_types::Qwen4OutputChannels::from_metadata(&output.response().metadata);
            let native_projected = request_chat_api
                .as_ref()
                .filter(|_| qwen4.is_none())
                .zip(native_render_state)
                .and_then(|(request, started)| {
                    ferrum_types::project_native_chat_output(
                        request,
                        model_output_protocol,
                        started,
                        &content,
                        finish_reason,
                    )
                });
            let parsed_model_output = if let Some(channels) = qwen4 {
                ParsedChatModelOutput {
                    visible: channels.parsed(&content),
                    harmony_response: None,
                }
            } else if let Some(projected) = native_projected.as_ref() {
                ParsedChatModelOutput {
                    visible: projected.visible.clone(),
                    harmony_response: None,
                }
            } else {
                parse_chat_model_output(
                    model_output_protocol,
                    &content,
                    started_in_think,
                    finish_reason,
                )?
            };
            let parsed = parsed_model_output.visible;
            let visible_content =
                normalize_structured_response_content(&openai_request, &parsed.content);
            let mut message = ChatMessage {
                content_parts: Vec::new(),
                role: MessageRole::Assistant,
                content: visible_content,
                reasoning: parsed.reasoning.clone(),
                name: None,
                tool_calls: None,
                tool_call_id: None,
                function_call: None,
            };
            let mut openai_finish_reason = finish_reason_to_string(&finish_reason);
            let mut structured_chat_response =
                finish_reason_allows_structured_api_response(finish_reason)
                    .then(|| match api_response.as_ref() {
                        // The native envelope owns the recipient and whether this is
                        // a call at all, including a final answer containing JSON.
                        _ if model_output_protocol == ModelOutputProtocol::HarmonyGptOss => {
                            parsed_model_output.harmony_response.clone()
                        }
                        _ if qwen4.is_some() => qwen4
                            .and_then(|channels| channels.tool_text(&content))
                            .and_then(|tool_text| {
                                ferrum_types::chat_api_response_from_generated_text(
                                    request_chat_api.as_ref()?,
                                    tool_text,
                                    finish_reason,
                                )
                            })
                            .map(|mut response| {
                                response.message.content = parsed.content.clone();
                                response
                            }),
                        Some(ferrum_types::ApiResponse::Chat(chat_response)) => {
                            Some(chat_response.clone())
                        }
                        _ if native_projected.is_some() => native_projected
                            .as_ref()
                            .and_then(|projected| projected.api_response.clone()),
                        _ => match request_chat_api.as_ref() {
                            Some(chat_request) => chat_api_response_from_parsed_generated_text(
                                chat_request,
                                &parsed,
                                finish_reason,
                            ),
                            _ => None,
                        },
                    })
                    .flatten();
            if qwen4.is_none()
                && native_projected.is_none()
                && matches!(api_response, Some(ferrum_types::ApiResponse::Chat(_)))
            {
                if let Some(response) = structured_chat_response.as_mut() {
                    project_typed_tool_response_content(
                        response,
                        model_output_protocol,
                        started_in_think,
                    )?;
                }
            }
            if let Some(chat_response) = structured_chat_response.as_ref() {
                if let Err(error) =
                    validate_structured_tool_response(&openai_request, chat_response)
                {
                    if let Err(err) = write_chat_request_profile_event(
                        &state,
                        &replay_request_id,
                        benchmark_correlation.as_ref(),
                        &profile_request_model,
                        false,
                        "chat_completions_sync_tool_contract",
                        profile_started_at,
                        ChatRequestProfileTiming {
                            engine_evidence: execution_evidence.as_ref(),
                            ..Default::default()
                        },
                        tokens.len(),
                        Some(&usage),
                        Some("error"),
                        Some(ProfileError {
                            kind: "tool_contract_failure".to_string(),
                            message: format!("{error:?}"),
                            blocking: true,
                        }),
                    ) {
                        warn!(target: HTTP_TRACE_TARGET, "failed to write chat tool-contract profile event: {}", err);
                    }
                    return Err(error);
                }
                message = openai_chat_message_from_api(&chat_response.message);
                if message.reasoning.is_none() {
                    message.reasoning = parsed.reasoning.clone();
                }
                if let Some(reason) = &chat_response.finish_reason {
                    openai_finish_reason = reason.clone();
                }
            } else if tool_choice_required(&openai_request) {
                log_required_tool_choice_failure(
                    &openai_request,
                    &parsed.content,
                    parsed.reasoning.as_deref(),
                );
                if let Err(err) = write_chat_request_profile_event(
                    &state,
                    &replay_request_id,
                    benchmark_correlation.as_ref(),
                    &profile_request_model,
                    false,
                    "chat_completions_sync_tool_choice",
                    profile_started_at,
                    ChatRequestProfileTiming {
                        engine_evidence: execution_evidence.as_ref(),
                        ..Default::default()
                    },
                    tokens.len(),
                    Some(&usage),
                    Some("error"),
                    Some(ProfileError {
                        kind: "required_tool_failure".to_string(),
                        message: "model output did not satisfy required tool_choice".to_string(),
                        blocking: true,
                    }),
                ) {
                    warn!(target: HTTP_TRACE_TARGET, "failed to write chat tool-choice profile event: {}", err);
                }
                return Err(ServerError::invalid_request(
                    "model output did not satisfy required tool_choice",
                    Some("tool_choice"),
                ));
            }
            if let Err(error) = validate_hard_structured_response(
                &openai_request,
                &message.content,
                structured_chat_response.as_ref(),
            ) {
                if let Err(err) = write_chat_request_profile_event(
                    &state,
                    &replay_request_id,
                    benchmark_correlation.as_ref(),
                    &profile_request_model,
                    false,
                    "chat_completions_sync_structured_output",
                    profile_started_at,
                    ChatRequestProfileTiming {
                        engine_evidence: execution_evidence.as_ref(),
                        ..Default::default()
                    },
                    tokens.len(),
                    Some(&usage),
                    Some("error"),
                    Some(ProfileError {
                        kind: "structured_output_failure".to_string(),
                        message: format!("{error:?}"),
                        blocking: true,
                    }),
                ) {
                    warn!(target: HTTP_TRACE_TARGET, "failed to write chat strict-schema profile event: {}", err);
                }
                return Err(error);
            }
            if let Err(err) = write_chat_request_completion_replay_bundle(
                state.request_dump_dir.as_ref().map(|root| root.as_path()),
                &replay_request_id,
                &message.content,
                &tokens,
                Some(&openai_finish_reason),
            ) {
                warn!(target: HTTP_TRACE_TARGET, "failed to write chat completion replay bundle: {}", err);
            }
            if let Err(err) = write_chat_request_profile_event(
                &state,
                &replay_request_id,
                benchmark_correlation.as_ref(),
                &profile_request_model,
                false,
                "chat_completions_sync_complete",
                profile_started_at,
                ChatRequestProfileTiming {
                    engine_evidence: execution_evidence.as_ref(),
                    ..Default::default()
                },
                tokens.len(),
                Some(&usage),
                Some(&openai_finish_reason),
                None,
            ) {
                warn!(target: HTTP_TRACE_TARGET, "failed to write chat sync profile event: {}", err);
            }
            if let Err(err) = maybe_write_first_request_memory_stage(
                &state,
                &replay_request_id,
                benchmark_correlation.as_ref(),
                &profile_request_model,
                false,
                profile_started_at,
                request_memory_before,
            ) {
                warn!(target: HTTP_TRACE_TARGET, "failed to write chat sync memory profile event: {}", err);
            }
            let response = ChatCompletionsResponse {
                id: replay_request_id,
                object: "chat.completion".to_string(),
                created: chrono::Utc::now().timestamp() as u64,
                model: openai_request.model,
                choices: vec![ChatChoice {
                    index: 0,
                    message: Some(message),
                    delta: None,
                    finish_reason: Some(openai_finish_reason),
                }],
                usage: Some(openai_usage_from_token_usage(&usage)),
            };

            let response = output::Retained::new(output.output_session(), response)
                .map_err(server_error_from_ferrum_error)?;
            state
                .cache
                .update_session(session_context, response.clone(), &CachePolicy::current());
            Ok(response)
        }
        Err(e) => {
            let failure_kind = e.observability_failure_kind();
            let error_kind = e.observability_error_kind();
            let error_message = e.to_string();
            let engine_status = if chat_resource_failure_kind(failure_kind) {
                Some(engine.status().await)
            } else {
                None
            };
            error!(target: HTTP_TRACE_TARGET, "Generation failed: {}", error_message);
            if let Err(err) = write_chat_request_profile_event(
                &state,
                &replay_request_id,
                benchmark_correlation.as_ref(),
                &profile_request_model,
                false,
                "chat_completions_sync",
                profile_started_at,
                ChatRequestProfileTiming::default(),
                0,
                None,
                Some("error"),
                Some(ProfileError {
                    kind: error_kind.to_string(),
                    message: error_message.clone(),
                    blocking: false,
                }),
            ) {
                warn!(target: HTTP_TRACE_TARGET, "failed to write chat sync failure profile event: {}", err);
            }
            if let Err(err) = write_chat_request_failure_diagnostics(
                &state,
                &replay_request_id,
                failure_kind,
                "chat_completions_sync",
                error_kind,
                &error_message,
                engine_status.as_ref(),
            ) {
                warn!(target: HTTP_TRACE_TARGET,
                    "failed to write chat generation failure diagnostics: {}",
                    err
                );
            }
            Err(server_error_from_ferrum_error(e))
        }
    }
}
