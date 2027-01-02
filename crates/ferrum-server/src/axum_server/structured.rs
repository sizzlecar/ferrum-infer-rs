//! Structured output validation and the compiled JSON Schema cache.

use super::*;

const MAX_CACHED_JSON_SCHEMA_VALIDATORS: usize = 64;

static JSON_SCHEMA_VALIDATOR_CACHE: OnceLock<Mutex<HashMap<String, Arc<jsonschema::Validator>>>> =
    OnceLock::new();

pub(super) fn ensure_response_format_supported(
    request: &ChatCompletionsRequest,
) -> std::result::Result<(), ServerError> {
    if let Some(rf) = &request.response_format {
        match rf.format_type.as_str() {
            "text" | "json_object" => {}
            "json_schema" => {
                let Some(schema_config) = rf.json_schema.as_ref() else {
                    return Err(ServerError::invalid_request(
                        "response_format.json_schema.schema is required",
                        Some("response_format.json_schema"),
                    ));
                };
                let Some(schema) = schema_config.schema.as_ref() else {
                    return Err(ServerError::invalid_request(
                        "response_format.json_schema.schema is required",
                        Some("response_format.json_schema"),
                    ));
                };
                if schema_config.strict.unwrap_or(false) {
                    compiled_json_schema_validator(schema).map_err(|reason| {
                        ServerError::invalid_request(
                            format!("unsupported strict json_schema: {reason}"),
                            Some("response_format.json_schema"),
                        )
                    })?;
                }
            }
            _ => {
                return Err(ServerError::invalid_request(
                    "unsupported response_format.type",
                    Some("response_format.type"),
                ));
            }
        }
    }
    Ok(())
}

fn strict_json_schema_string(
    request: &ChatCompletionsRequest,
) -> std::result::Result<Option<String>, ServerError> {
    let Some(rf) = &request.response_format else {
        return Ok(None);
    };
    if rf.format_type != "json_schema" {
        return Ok(None);
    }
    let Some(schema) = &rf.json_schema else {
        return Err(ServerError::invalid_request(
            "response_format.json_schema.schema is required",
            Some("response_format.json_schema"),
        ));
    };
    let Some(schema_value) = schema.schema.as_ref() else {
        return Err(ServerError::invalid_request(
            "response_format.json_schema.schema is required",
            Some("response_format.json_schema"),
        ));
    };
    if !schema.strict.unwrap_or(false) {
        return Ok(None);
    }
    serde_json::to_string(schema_value).map(Some).map_err(|e| {
        ServerError::invalid_request(e.to_string(), Some("response_format.json_schema"))
    })
}

pub(super) fn validate_hard_structured_response(
    request: &ChatCompletionsRequest,
    content: &str,
    validated_chat_response: Option<&ferrum_types::ApiChatResponse>,
) -> std::result::Result<(), ServerError> {
    // Both terminal paths validate tool names, arguments and choice before
    // reaching this point. The final-answer schema applies to the content
    // branch; a tool call has its own independently validated argument schema.
    if validated_chat_response.is_some_and(|response| !response.message.tool_calls.is_empty()) {
        return Ok(());
    }
    // Validate the same content that the typed response will publish. A text
    // fallback may interpret marker-like strings inside valid JSON as framing.
    let content = validated_chat_response
        .map(|response| response.message.content.as_str())
        .unwrap_or(content);
    match EffectiveChatOutputContract::resolve(request) {
        EffectiveChatOutputContract::JsonObjectContent => {
            let value = serde_json::from_str::<serde_json::Value>(content).map_err(|error| {
                ServerError::InternalError(format!(
                    "model output did not satisfy response_format.json_object: invalid JSON: {error}"
                ))
            })?;
            if !value.is_object() {
                return Err(ServerError::InternalError(
                    "model output did not satisfy response_format.json_object: root must be an object"
                        .to_string(),
                ));
            }
            Ok(())
        }
        EffectiveChatOutputContract::StrictJsonSchemaContent => {
            let Some(schema_json) = strict_json_schema_string(request)? else {
                return Ok(());
            };
            let schema: serde_json::Value = serde_json::from_str(&schema_json).map_err(|e| {
                ServerError::InternalError(format!(
                    "strict json_schema could not be reconstructed after request validation: {e}"
                ))
            })?;
            validate_json_text_against_schema(&schema, content).map_err(|reason| {
                ServerError::InternalError(format!(
                    "model output did not satisfy response_format.json_schema.strict: {reason}"
                ))
            })
        }
        EffectiveChatOutputContract::RequiredToolCall
        | EffectiveChatOutputContract::BestEffortJsonSchemaContent
        | EffectiveChatOutputContract::Text => Ok(()),
    }
}

pub(super) fn structured_response_error_param(
    contract: EffectiveChatOutputContract,
) -> Option<&'static str> {
    match contract {
        EffectiveChatOutputContract::JsonObjectContent => Some("response_format"),
        EffectiveChatOutputContract::StrictJsonSchemaContent => Some("response_format.json_schema"),
        _ => None,
    }
}

pub(super) fn validate_structured_tool_response(
    request: &ChatCompletionsRequest,
    response: &ferrum_types::ApiChatResponse,
) -> std::result::Result<(), ServerError> {
    let required = tool_choice_required(request);
    if response.message.tool_calls.is_empty() {
        if required {
            return Err(ServerError::invalid_request(
                "model output did not satisfy required tool_choice",
                Some("tool_choice"),
            ));
        }
        return Ok(());
    }

    if tool_choice_none(request.tool_choice.as_ref()) {
        return Err(ServerError::InternalError(
            "model emitted a tool call while tool_choice is 'none'".to_string(),
        ));
    }

    if required {
        if !response.message.content.trim().is_empty() {
            return Err(ServerError::InternalError(
                "required tool response contained assistant content".to_string(),
            ));
        }
        if response.finish_reason.as_deref() != Some("tool_calls") {
            return Err(ServerError::InternalError(
                "required tool response did not finish with tool_calls".to_string(),
            ));
        }
    }

    let tools = request.tools.as_deref().unwrap_or_default();
    for call in &response.message.tool_calls {
        if call.tool_type != "function" {
            return Err(ServerError::InternalError(format!(
                "model emitted unsupported tool call type '{}'",
                call.tool_type
            )));
        }
        let Some(tool) = tools
            .iter()
            .find(|tool| tool.tool_type == "function" && tool.function.name == call.function.name)
        else {
            return Err(ServerError::InternalError(format!(
                "model emitted undeclared tool call '{}'",
                call.function.name
            )));
        };
        if let Some(ToolChoice::Function {
            tool_type,
            function,
        }) = request.tool_choice.as_ref()
        {
            if tool_type != "function" || function.name != call.function.name {
                return Err(ServerError::InternalError(format!(
                    "model emitted tool '{}' instead of selected tool '{}'",
                    call.function.name, function.name
                )));
            }
        }

        let arguments: serde_json::Value =
            serde_json::from_str(&call.function.arguments).map_err(|e| {
                ServerError::InternalError(format!(
                    "model emitted invalid JSON arguments for tool '{}': {e}",
                    call.function.name
                ))
            })?;
        if !arguments.is_object() {
            return Err(ServerError::InternalError(format!(
                "model emitted non-object arguments for tool '{}'",
                call.function.name
            )));
        }
        // Automatic Chat Completions tools are best effort unless the tool
        // opts into strict mode. Keep non-strict arguments intact so clients
        // can report validation errors through the normal tool-result turn.
        // Required/forced calls retain their existing hard output contract.
        if let Some(schema) = tool
            .function
            .parameters
            .as_ref()
            .filter(|_| required || tool.function.strict.unwrap_or(false))
        {
            validate_json_text_against_schema(schema, &call.function.arguments).map_err(
                |reason| {
                    ServerError::InternalError(format!(
                        "model arguments for tool '{}' did not satisfy its schema: {reason}",
                        call.function.name
                    ))
                },
            )?;
        }
    }
    Ok(())
}

pub(super) fn validate_json_text_against_schema(
    schema: &serde_json::Value,
    content: &str,
) -> std::result::Result<(), String> {
    let value = serde_json::from_str::<serde_json::Value>(content)
        .map_err(|e| format!("invalid JSON: {e}"))?;
    compiled_json_schema_validator(schema)?
        .validate(&value)
        .map_err(|error| error.to_string())
}

fn compiled_json_schema_validator(
    schema: &serde_json::Value,
) -> std::result::Result<Arc<jsonschema::Validator>, String> {
    let cache_key = serde_json::to_string(schema)
        .map_err(|error| format!("could not serialize JSON Schema: {error}"))?;
    let cache = JSON_SCHEMA_VALIDATOR_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut validators = cache
        .lock()
        .map_err(|_| "JSON Schema validator cache lock was poisoned".to_string())?;
    if let Some(validator) = validators.get(&cache_key) {
        return Ok(Arc::clone(validator));
    }

    let validator = Arc::new(
        jsonschema::validator_for(schema)
            .map_err(|error| format!("could not compile JSON Schema: {error}"))?,
    );
    if validators.len() >= MAX_CACHED_JSON_SCHEMA_VALIDATORS {
        validators.clear();
    }
    validators.insert(cache_key, Arc::clone(&validator));
    Ok(validator)
}
