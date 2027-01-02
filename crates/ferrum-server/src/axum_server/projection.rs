//! Project model output into OpenAI chat messages, deltas and usage.

use super::*;

pub(super) fn stream_text_delta(text: &str, sent_len: &mut usize) -> String {
    if *sent_len <= text.len() && text.is_char_boundary(*sent_len) {
        let delta = text[*sent_len..].to_string();
        *sent_len = text.len();
        return delta;
    }
    *sent_len = text.len();
    String::new()
}

pub(super) fn project_typed_tool_response_content(
    response: &mut ferrum_types::ApiChatResponse,
    protocol: ModelOutputProtocol,
    started_in_think: bool,
) -> std::result::Result<(), ServerError> {
    if protocol == ModelOutputProtocol::HarmonyGptOss
        || response.message.tool_calls.is_empty()
        || response.message.content.is_empty()
    {
        return Ok(());
    }
    // Engine tool parsing can precede reasoning projection. Its structural
    // parser already removed the envelopes and owns every call and argument;
    // project only the outside text, never a payload or classified final JSON.
    response.message.content =
        parse_model_reasoning_response(protocol, &response.message.content, started_in_think)
            .map_err(|error| ServerError::InternalError(error.to_string()))?
            .content;
    Ok(())
}

pub(super) fn chat_api_response_from_parsed_generated_text(
    chat_request: &ferrum_types::ApiChatRequest,
    parsed: &ParsedReasoningResponse,
    finish_reason: FinishReason,
) -> Option<ferrum_types::ApiChatResponse> {
    parsed
        .reasoning
        .as_deref()
        .and_then(|reasoning| {
            ferrum_types::chat_api_response_from_generated_text(
                chat_request,
                reasoning,
                finish_reason,
            )
        })
        .map(|mut response| {
            // Reasoning is published through its own channel. Detecting a tool
            // there must not promote its surrounding text to visible content.
            response.message.content.clear();
            response
        })
        .or_else(|| {
            ferrum_types::chat_api_response_from_generated_text(
                chat_request,
                &parsed.content,
                finish_reason,
            )
        })
}

pub(super) fn finish_reason_allows_structured_api_response(finish_reason: FinishReason) -> bool {
    matches!(finish_reason, FinishReason::Stop | FinishReason::EOS)
}

pub(super) fn log_required_tool_choice_failure(
    request: &ChatCompletionsRequest,
    content: &str,
    reasoning: Option<&str>,
) {
    warn!(target: HTTP_TRACE_TARGET,
        model = %request.model,
        content_len = content.len(),
        content_head = %log_excerpt(content, 512),
        reasoning_len = reasoning.map(str::len).unwrap_or(0),
        reasoning_head = %reasoning.map(|value| log_excerpt(value, 512)).unwrap_or_default(),
        "model output did not satisfy required tool_choice"
    );
}

fn log_excerpt(value: &str, max_chars: usize) -> String {
    let mut out = value.chars().take(max_chars).collect::<String>();
    if value.chars().count() > max_chars {
        out.push_str("...");
    }
    out
}

pub(super) fn normalize_structured_response_content(
    request: &ChatCompletionsRequest,
    content: &str,
) -> String {
    match EffectiveChatOutputContract::resolve(request) {
        EffectiveChatOutputContract::BestEffortJsonSchemaContent => {
            extract_json_object_text(content)
                .unwrap_or_else(|| strip_markdown_json_fence(content).to_string())
        }
        EffectiveChatOutputContract::RequiredToolCall
        | EffectiveChatOutputContract::StrictJsonSchemaContent
        | EffectiveChatOutputContract::JsonObjectContent
        | EffectiveChatOutputContract::Text => content.to_string(),
    }
}

fn extract_json_object_text(text: &str) -> Option<String> {
    let text = strip_markdown_json_fence(text.trim());
    if serde_json::from_str::<serde_json::Value>(&text)
        .ok()
        .filter(|value| value.is_object())
        .is_some()
    {
        return Some(text.to_string());
    }

    let start = text.find('{')?;
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for (offset, ch) in text[start..].char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' => depth += 1,
            '}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    let end = start + offset + ch.len_utf8();
                    let candidate = &text[start..end];
                    if serde_json::from_str::<serde_json::Value>(candidate)
                        .ok()
                        .filter(|value| value.is_object())
                        .is_some()
                    {
                        return Some(candidate.to_string());
                    }
                }
            }
            _ => {}
        }
    }
    None
}

pub(super) fn api_chat_request(
    request: &ChatCompletionsRequest,
    effective_tool_choice: Option<&ToolChoice>,
    tool_call_protocol: ferrum_types::ApiToolCallProtocol,
) -> ferrum_types::ApiChatRequest {
    ferrum_types::ApiChatRequest {
        messages: request.messages.iter().map(api_chat_message).collect(),
        tools: request
            .tools
            .as_deref()
            .unwrap_or_default()
            .iter()
            .map(api_tool)
            .collect(),
        tool_choice: effective_tool_choice.map(api_tool_choice),
        tool_call_protocol,
        legacy_functions: request
            .functions
            .as_deref()
            .unwrap_or_default()
            .iter()
            .map(api_function)
            .collect(),
        legacy_function_call: request.function_call.as_ref().map(api_function_call_choice),
        response_format: request.response_format.as_ref().map(api_response_format),
        stream_options: request.stream_options.as_ref().map(|opts| {
            ferrum_types::ApiStreamOptions {
                include_usage: opts.include_usage,
            }
        }),
    }
}

fn api_chat_message(message: &ChatMessage) -> ferrum_types::ApiChatMessage {
    ferrum_types::ApiChatMessage {
        role: match message.role {
            MessageRole::System => ferrum_types::ApiMessageRole::System,
            MessageRole::User => ferrum_types::ApiMessageRole::User,
            MessageRole::Assistant => ferrum_types::ApiMessageRole::Assistant,
            MessageRole::Function => ferrum_types::ApiMessageRole::Function,
            MessageRole::Tool => ferrum_types::ApiMessageRole::Tool,
        },
        content: message.content.clone(),
        name: message.name.clone(),
        tool_calls: message
            .tool_calls
            .as_deref()
            .unwrap_or_default()
            .iter()
            .map(api_tool_call)
            .collect(),
        tool_call_id: message.tool_call_id.clone(),
        function_call: message.function_call.as_ref().map(api_function_call),
    }
}

fn api_tool(tool: &ChatTool) -> ferrum_types::ApiTool {
    ferrum_types::ApiTool {
        tool_type: tool.tool_type.clone(),
        function: api_function(&tool.function),
    }
}

fn api_function(function: &ChatFunction) -> ferrum_types::ApiFunction {
    ferrum_types::ApiFunction {
        name: function.name.clone(),
        description: function.description.clone(),
        parameters: function.parameters.clone(),
        strict: function.strict,
    }
}

fn api_tool_choice(choice: &ToolChoice) -> ferrum_types::ApiToolChoice {
    match choice {
        ToolChoice::Mode(mode) => ferrum_types::ApiToolChoice::Mode(mode.clone()),
        ToolChoice::Function {
            tool_type,
            function,
        } => ferrum_types::ApiToolChoice::Function {
            tool_type: tool_type.clone(),
            function: ferrum_types::ApiToolChoiceFunction {
                name: function.name.clone(),
            },
        },
    }
}

fn api_function_call_choice(choice: &FunctionCallChoice) -> ferrum_types::ApiFunctionCallChoice {
    match choice {
        FunctionCallChoice::Mode(mode) => ferrum_types::ApiFunctionCallChoice::Mode(mode.clone()),
        FunctionCallChoice::Function { name } => {
            ferrum_types::ApiFunctionCallChoice::Function { name: name.clone() }
        }
    }
}

fn api_tool_call(tool_call: &ChatToolCall) -> ferrum_types::ApiToolCall {
    ferrum_types::ApiToolCall {
        id: tool_call.id.clone(),
        tool_type: tool_call.tool_type.clone(),
        function: api_function_call(&tool_call.function),
    }
}

fn api_function_call(function_call: &ChatFunctionCall) -> ferrum_types::ApiFunctionCall {
    ferrum_types::ApiFunctionCall {
        name: function_call.name.clone(),
        arguments: function_call.arguments.clone(),
    }
}

pub(super) fn openai_chat_message_from_api(message: &ferrum_types::ApiChatMessage) -> ChatMessage {
    ChatMessage {
        content_parts: Vec::new(),
        role: openai_message_role_from_api(message.role),
        content: message.content.clone(),
        reasoning: None,
        name: message.name.clone(),
        tool_calls: if message.tool_calls.is_empty() {
            None
        } else {
            Some(
                message
                    .tool_calls
                    .iter()
                    .map(openai_tool_call_from_api)
                    .collect(),
            )
        },
        tool_call_id: message.tool_call_id.clone(),
        function_call: message
            .function_call
            .as_ref()
            .map(openai_function_call_from_api),
    }
}

fn openai_message_role_from_api(role: ferrum_types::ApiMessageRole) -> MessageRole {
    match role {
        ferrum_types::ApiMessageRole::System => MessageRole::System,
        ferrum_types::ApiMessageRole::User => MessageRole::User,
        ferrum_types::ApiMessageRole::Assistant => MessageRole::Assistant,
        ferrum_types::ApiMessageRole::Function => MessageRole::Function,
        ferrum_types::ApiMessageRole::Tool => MessageRole::Tool,
    }
}

fn openai_tool_call_from_api(tool_call: &ferrum_types::ApiToolCall) -> ChatToolCall {
    ChatToolCall {
        index: None,
        id: tool_call.id.clone(),
        tool_type: tool_call.tool_type.clone(),
        function: openai_function_call_from_api(&tool_call.function),
    }
}

fn openai_tool_call_delta_from_api(
    index: usize,
    tool_call: &ferrum_types::ApiToolCall,
) -> ChatToolCall {
    ChatToolCall {
        index: Some(usize_to_u32_saturating(index)),
        id: tool_call.id.clone(),
        tool_type: tool_call.tool_type.clone(),
        function: openai_function_call_from_api(&tool_call.function),
    }
}

pub(super) fn openai_chat_delta_from_api(message: &ferrum_types::ApiChatMessage) -> ChatMessage {
    let mut delta = openai_chat_message_from_api(message);
    if !message.tool_calls.is_empty() {
        delta.tool_calls = Some(
            message
                .tool_calls
                .iter()
                .enumerate()
                .map(|(index, call)| openai_tool_call_delta_from_api(index, call))
                .collect(),
        );
    }
    delta
}

fn openai_function_call_from_api(
    function_call: &ferrum_types::ApiFunctionCall,
) -> ChatFunctionCall {
    ChatFunctionCall {
        name: function_call.name.clone(),
        arguments: function_call.arguments.clone(),
    }
}

fn api_response_format(format: &OpenAiResponseFormat) -> ferrum_types::ApiResponseFormat {
    ferrum_types::ApiResponseFormat {
        format_type: format.format_type.clone(),
        json_schema: format
            .json_schema
            .as_ref()
            .map(|schema| ferrum_types::ApiJsonSchema {
                name: schema.name.clone(),
                schema: schema.schema.clone().unwrap_or(serde_json::Value::Null),
                strict: schema.strict,
            }),
    }
}

pub(super) fn openai_usage_from_token_usage(usage: &TokenUsage) -> Usage {
    let prompt_tokens = usize_to_u32_saturating(usage.prompt_tokens);
    let completion_tokens = usize_to_u32_saturating(usage.completion_tokens);
    let total_tokens = usize_to_u32_saturating(usage.total_tokens);
    Usage {
        prompt_tokens,
        completion_tokens,
        total_tokens,
    }
}

fn usize_to_u32_saturating(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

/// Strip model output at the first user-supplied stop sequence.
/// OpenAI-compatible `stop` strings are generation boundaries and must not
/// be returned to the caller, even if the model continued after the boundary.
pub(super) fn strip_after_stop(text: &str, stops: &[String]) -> String {
    let mut first: Option<usize> = None;
    for stop in stops {
        if stop.is_empty() {
            continue;
        }
        if let Some(idx) = text.find(stop.as_str()) {
            first = Some(first.map_or(idx, |current| current.min(idx)));
        }
    }
    match first {
        Some(idx) => text[..idx].to_string(),
        None => text.to_string(),
    }
}

/// Compatibility cleanup for explicitly best-effort structured output.
/// Hard `json_object` and strict schema contracts never call this helper.
fn strip_markdown_json_fence(text: &str) -> String {
    let trimmed = text.trim();
    // Try the most specific marker first.
    for prefix in ["```json\n", "```json", "```\n", "```"] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            if let Some(inner) = rest.strip_suffix("```") {
                return inner.trim().to_string();
            }
        }
    }
    text.to_string()
}
