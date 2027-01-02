//! Validate chat options and translate them into engine requests.

use super::*;

pub(super) const INITIAL_FORBIDDEN_TOKEN_TEXTS_METADATA_KEY: &str =
    "ferrum_initial_forbidden_token_texts";
pub(super) const DEFAULT_GUIDED_TOOL_ARGUMENT_STRING_MAX_LENGTH: u64 = 128;

const INITIAL_STRUCTURED_CALL_FORBIDDEN_TOKEN_TEXTS: &[&str] =
    &["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "</s>"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum EffectiveChatOutputContract {
    RequiredToolCall,
    StrictJsonSchemaContent,
    JsonObjectContent,
    BestEffortJsonSchemaContent,
    Text,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChatOutputBudget {
    AutoCeiling(u32),
    Explicit(u32),
}

impl ChatOutputBudget {
    fn resolve(request: &ChatCompletionsRequest) -> Self {
        request
            .max_completion_tokens
            .or(request.max_tokens)
            .map(Self::Explicit)
            .unwrap_or(Self::AutoCeiling(DEFAULT_COMPLETION_MAX_TOKENS))
    }

    const fn ceiling(self) -> u32 {
        match self {
            Self::AutoCeiling(value) | Self::Explicit(value) => value,
        }
    }

    const fn is_auto(self) -> bool {
        matches!(self, Self::AutoCeiling(_))
    }
}

impl EffectiveChatOutputContract {
    pub(super) fn resolve(request: &ChatCompletionsRequest) -> Self {
        if tool_choice_required(request) {
            return Self::RequiredToolCall;
        }
        let Some(format) = request.response_format.as_ref() else {
            return Self::Text;
        };
        match format.format_type.as_str() {
            "json_schema"
                if format
                    .json_schema
                    .as_ref()
                    .and_then(|schema| schema.strict)
                    .unwrap_or(false) =>
            {
                Self::StrictJsonSchemaContent
            }
            "json_schema" => Self::BestEffortJsonSchemaContent,
            "json_object" => Self::JsonObjectContent,
            _ => Self::Text,
        }
    }

    fn accepts_requested_response_format(self) -> bool {
        !matches!(self, Self::RequiredToolCall)
    }
}

/// Convert OpenAI chat request to internal inference request
#[allow(dead_code)]
pub(super) fn convert_chat_request(
    request: &ChatCompletionsRequest,
) -> ferrum_types::Result<InferenceRequest> {
    convert_chat_request_with_template_model(request, &request.model, None)
}

pub(super) fn request_started_in_reasoning(request: &InferenceRequest) -> bool {
    request
        .metadata
        .get(PROMPT_OPENED_REASONING_METADATA_KEY)
        .and_then(serde_json::Value::as_bool)
        .unwrap_or_else(|| {
            // Requests constructed outside the chat converter retain their
            // legacy parser behavior. Rendered chat requests carry the actual
            // generation-suffix state, independent of user/schema text.
            has_unclosed_model_reasoning_block(
                request.sampling_params.model_output_protocol,
                &request.prompt,
            )
        })
}

/// Convert OpenAI chat request to internal inference request.
///
/// `template_model_id` is the loaded model id used for prompt-template family
/// detection. The request `model` field may be an OpenAI-compatible alias such
/// as "ferrum"; using it for template selection can feed a fallback prompt to
/// a Qwen/Llama model.
pub(super) fn convert_chat_request_with_template_model(
    request: &ChatCompletionsRequest,
    template_model_id: &str,
    model_template: Option<&ModelChatTemplate>,
) -> ferrum_types::Result<InferenceRequest> {
    convert_chat_request_with_template_model_and_default(
        request,
        template_model_id,
        model_template,
        None,
        true,
        None,
    )
}

pub(super) fn convert_chat_request_with_template_model_and_default(
    request: &ChatCompletionsRequest,
    template_model_id: &str,
    model_template: Option<&ModelChatTemplate>,
    default_enable_thinking: Option<bool>,
    interleaved_system_coalescing: bool,
    message_phases: Option<&[Option<AssistantMessagePhase>]>,
) -> ferrum_types::Result<InferenceRequest> {
    crate::chat_media::validate_parts(
        request
            .messages
            .iter()
            .flat_map(|message| &message.content_parts),
        model_template,
    )?;
    let no_tools: &[ChatTool] = &[];
    let tools = if tool_choice_none_hides_tools(request.tool_choice.as_ref(), model_template) {
        no_tools
    } else {
        request.tools.as_deref().unwrap_or_default()
    };
    let default_tool_choice =
        default_auto_tool_choice_for_tools(tools, request.tool_choice.as_ref());
    let effective_tool_choice = request
        .tool_choice
        .as_ref()
        .or(default_tool_choice.as_ref());
    let functions = request.functions.as_deref().unwrap_or_default();
    let model_output_protocol = model_template
        .map(|template| template.output_protocol)
        .unwrap_or(ModelOutputProtocol::Text);
    let output_contract = EffectiveChatOutputContract::resolve(request);
    let output_budget = ChatOutputBudget::resolve(request);
    let tool_call_protocol = model_template
        .map(|template| {
            // Harmony owns its channel/recipient envelope independently of the
            // generic native JSON tool grammar.
            if model_output_protocol == ModelOutputProtocol::HarmonyGptOss
                && template.tool_call_protocol == ferrum_types::ApiToolCallProtocol::NativeJson
            {
                ferrum_types::ApiToolCallProtocol::Json
            } else {
                template.tool_call_protocol
            }
        })
        .unwrap_or_default();
    let api_chat = api_chat_request(request, effective_tool_choice, tool_call_protocol);
    let native_tool_call_contract = api_chat.requires_native_tool_call();
    // Harmony tool calls own their complete channel/message/call envelope.
    // Applying the generic tool-argument JSON grammar at token zero would
    // mask that envelope and force the model to emit bare arguments instead.
    let forced_response_format = (model_output_protocol != ModelOutputProtocol::HarmonyGptOss
        && !native_tool_call_contract)
        .then(|| forced_tool_choice_response_format(request))
        .flatten();
    let hard_tool_call_contract = forced_response_format.is_some() || native_tool_call_contract;
    let requested_response_format = output_contract
        .accepts_requested_response_format()
        .then(|| requested_response_format_for_sampling(request))
        .transpose()?
        .flatten();
    let chat_template_options =
        chat_template_options_for_request(request, model_template, default_enable_thinking)?;
    let response_format = forced_response_format
        .or(requested_response_format)
        .unwrap_or(ferrum_types::ResponseFormat::Text);
    let model_generated_thinking = model_template.is_some_and(|template| {
        template.reasoning_protocol == ModelReasoningProtocol::ModelGenerated
            && template.reasoning_enabled(chat_template_options.enable_thinking)
    });
    let reasoning_enabled = model_template
        .is_some_and(|template| template.reasoning_enabled(chat_template_options.enable_thinking));
    let (render_messages, render_message_phases) = render_messages_with_response_format_instruction(
        request,
        output_contract,
        reasoning_enabled,
        model_template,
        message_phases,
    );
    let rendered_prompt = if tools.is_empty() && functions.is_empty() {
        render_chat_prompt_with_model_template_options_and_compatibility_with_prefill(
            &render_messages,
            template_model_id,
            model_template,
            &chat_template_options,
            interleaved_system_coalescing,
            Some(&render_message_phases),
        )?
    } else {
        render_chat_prompt_with_tools_and_model_template_compatibility_with_prefill(
            &render_messages,
            template_model_id,
            model_template,
            &chat_template_options,
            tools,
            effective_tool_choice,
            functions,
            request.function_call.as_ref(),
            interleaved_system_coalescing,
            Some(&render_message_phases),
        )?
    };
    let prompt = rendered_prompt.text;
    let prompt_opened_thinking = rendered_prompt.reasoning_prefill;
    let mut metadata = HashMap::new();
    if !rendered_prompt.segments.is_empty() {
        ferrum_types::Qwen4OutputChannels {
            started_in_reasoning: prompt_opened_thinking,
            ..Default::default()
        }
        .insert(&mut metadata);
        metadata.insert(
            ferrum_types::PROMPT_SEGMENTS_METADATA_KEY.into(),
            serde_json::to_value(rendered_prompt.segments)?,
        );
    }
    metadata.insert(
        PROMPT_OPENED_REASONING_METADATA_KEY.to_string(),
        serde_json::Value::Bool(prompt_opened_thinking),
    );
    metadata.insert(
        "openai_messages".to_string(),
        // The executor owns the encoded media. Keep native request metadata
        // compact and retain the existing plain-text history projection.
        serde_json::Value::Array(
            request
                .messages
                .iter()
                .map(|message| {
                    if message.content_parts.is_empty() {
                        return serde_json::to_value(message);
                    }
                    let mut text_only = message.clone();
                    text_only.content_parts.clear();
                    serde_json::to_value(text_only)
                })
                .collect::<std::result::Result<_, _>>()?,
        ),
    );
    if let Some(tools) = &request.tools {
        metadata.insert("openai_tools".to_string(), serde_json::to_value(tools)?);
    }
    if let Some(tool_choice) = effective_tool_choice {
        metadata.insert(
            "openai_tool_choice".to_string(),
            serde_json::to_value(tool_choice)?,
        );
    }
    if let Some(functions) = &request.functions {
        metadata.insert(
            "openai_legacy_functions".to_string(),
            serde_json::to_value(functions)?,
        );
    }
    if let Some(function_call) = &request.function_call {
        metadata.insert(
            "openai_legacy_function_call".to_string(),
            serde_json::to_value(function_call)?,
        );
    }
    if request.ignore_eos.unwrap_or(false) {
        metadata.insert("ferrum_ignore_eos".to_string(), serde_json::json!(true));
    }
    if output_budget.is_auto() {
        metadata.insert(
            DEFAULT_MAX_TOKENS_METADATA_KEY.to_string(),
            serde_json::json!(true),
        );
    }
    let reasoning_markers = model_reasoning_markers(model_output_protocol);
    if !prompt_opened_thinking {
        let mut forbidden = reasoning_markers
            .map(|(_, close)| vec![close.to_string()])
            .unwrap_or_default();
        if hard_tool_call_contract {
            for token_text in INITIAL_STRUCTURED_CALL_FORBIDDEN_TOKEN_TEXTS {
                push_unique_forbidden_token_text(&mut forbidden, token_text);
            }
            if let Some(eos) = model_template.as_ref().and_then(|template| {
                template
                    .eos_token
                    .as_deref()
                    .filter(|token| !token.is_empty())
            }) {
                push_unique_forbidden_token_text(&mut forbidden, eos);
            }
        }
        if model_output_protocol == ModelOutputProtocol::Text
            && chat_template_options.enable_thinking == Some(false)
            && model_template
                .is_some_and(|template| template.reasoning_protocol.supports_reasoning())
        {
            push_unique_forbidden_token_text(&mut forbidden, THINK_START_TAG);
        }
        metadata.insert(
            INITIAL_FORBIDDEN_TOKEN_TEXTS_METADATA_KEY.to_string(),
            serde_json::json!(forbidden),
        );
    }
    let structured_output =
        !matches!(response_format, ferrum_types::ResponseFormat::Text) || native_tool_call_contract;
    let structured_output_after_reasoning = structured_output
        && model_output_protocol == ModelOutputProtocol::Text
        && (prompt_opened_thinking || model_generated_thinking);
    let structured_output_start =
        if structured_output && model_output_protocol == ModelOutputProtocol::HarmonyGptOss {
            StructuredOutputStart::HarmonyFinal
        } else if structured_output && model_output_protocol == ModelOutputProtocol::GemmaThought {
            let (opening, closing) = reasoning_markers.expect("Gemma thought markers");
            if prompt_opened_thinking {
                StructuredOutputStart::AfterDelimiter(closing.to_string())
            } else if prompt.trim_end().ends_with(closing) {
                StructuredOutputStart::Immediate
            } else {
                StructuredOutputStart::AfterReasoningEnvelope {
                    opening: opening.to_string(),
                    closing: closing.to_string(),
                    allow_reasoning: reasoning_enabled,
                }
            }
        } else if structured_output_after_reasoning {
            StructuredOutputStart::AfterDelimiter(THINK_END_TAG.to_string())
        } else {
            StructuredOutputStart::Immediate
        };
    let delayed_grammar = matches!(
        structured_output_start,
        StructuredOutputStart::AfterDelimiter(_)
            | StructuredOutputStart::AfterReasoningEnvelope { .. }
    );
    let response_completion_boundary = if let Some((_, closing)) =
        reasoning_markers.filter(|_| prompt_opened_thinking || delayed_grammar)
    {
        ResponseCompletionBoundary::AfterDelimiterAndPayload {
            delimiter: closing.to_string(),
            alternate_envelope: api_chat.generated_response_envelope(),
        }
    } else {
        ResponseCompletionBoundary::Immediate
    };

    Ok(InferenceRequest {
        id: RequestId(Uuid::new_v4()),
        model_id: ModelId(request.model.clone()),
        prompt,
        sampling_params: SamplingParams {
            max_tokens: output_budget.ceiling() as usize,
            temperature: request.temperature.unwrap_or(DEFAULT_SAMPLING_TEMPERATURE),
            top_p: request.top_p.unwrap_or(DEFAULT_SAMPLING_TOP_P),
            top_k: request
                .top_k
                .filter(|value| *value > 0)
                .and_then(|value| usize::try_from(value).ok()),
            repetition_penalty: request
                .repetition_penalty
                .unwrap_or(DEFAULT_CHAT_REPETITION_PENALTY),
            presence_penalty: request.presence_penalty.unwrap_or(0.0),
            frequency_penalty: request.frequency_penalty.unwrap_or(0.0),
            stop_sequences: request.stop.clone().unwrap_or_default(),
            seed: request.seed,
            min_p: request.min_p.filter(|value| *value > 0.0),
            tfs: None,
            typical_p: None,
            mirostat: None,
            response_format,
            structured_output_start,
            response_completion_boundary,
            model_output_protocol,
        },
        stream: request.stream.unwrap_or(false),
        priority: Priority::Normal, // Default priority
        client_id: None,
        session_id: None,
        created_at: chrono::Utc::now(),
        ingress: None,
        prompt_media: rendered_prompt.media,
        api_request: Some(ferrum_types::ApiRequest::Chat(api_chat)),
        evidence_request: Default::default(),
        metadata,
    })
}

fn push_unique_forbidden_token_text(tokens: &mut Vec<String>, token: &str) {
    if !token.is_empty() && !tokens.iter().any(|existing| existing == token) {
        tokens.push(token.to_string());
    }
}

fn default_auto_tool_choice_for_tools(
    tools: &[ChatTool],
    choice: Option<&ToolChoice>,
) -> Option<ToolChoice> {
    if choice.is_none() && !tools.is_empty() {
        Some(ToolChoice::Mode("auto".to_string()))
    } else {
        None
    }
}

pub(super) fn tool_choice_none(choice: Option<&ToolChoice>) -> bool {
    matches!(choice, Some(ToolChoice::Mode(mode)) if mode.eq_ignore_ascii_case("none"))
}

fn tool_choice_none_hides_tools(
    choice: Option<&ToolChoice>,
    model_template: Option<&ModelChatTemplate>,
) -> bool {
    tool_choice_none(choice)
        && model_template
            .map(|template| template.template.contains("tools_in_user_message"))
            .unwrap_or(false)
}

fn chat_template_options_for_request(
    request: &ChatCompletionsRequest,
    model_template: Option<&ModelChatTemplate>,
    default_enable_thinking: Option<bool>,
) -> ferrum_types::Result<ChatTemplateOptions> {
    let mut options = ChatTemplateOptions::default_for_template(model_template);
    let kwargs = request.chat_template_kwargs.as_ref();
    let explicit_thinking = kwargs
        .and_then(|values| values.get("enable_thinking"))
        .filter(|value| !value.is_null())
        .map(|value| {
            value.as_bool().ok_or_else(|| {
                Error::invalid_request("chat_template_kwargs.enable_thinking must be a boolean")
            })
        })
        .transpose()?;
    let extension_effort = kwargs
        .and_then(|values| values.get("reasoning_effort"))
        .filter(|value| !value.is_null())
        .map(|value| {
            serde_json::from_value::<ReasoningEffort>(value.clone()).map_err(|error| {
                Error::invalid_request(format!("chat_template_kwargs.reasoning_effort: {error}"))
            })
        })
        .transpose()?;
    if let (Some(standard), Some(extension)) = (request.reasoning_effort, extension_effort) {
        if standard != extension {
            return Err(Error::invalid_request(
                "reasoning_effort conflicts with chat_template_kwargs.reasoning_effort",
            ));
        }
    }
    options.reasoning_effort = request.reasoning_effort.or(extension_effort);
    let native_qwen4 = model_template.is_some_and(ModelChatTemplate::uses_native_qwen4);
    if native_qwen4 {
        options.preserve_thinking = kwargs
            .and_then(|k| k.get("preserve_thinking"))
            .filter(|v| !v.is_null())
            .map(|v| {
                v.as_bool()
                    .ok_or_else(|| Error::invalid_request("preserve_thinking must be a boolean"))
            })
            .transpose()?;
    }
    let effort_thinking = if native_qwen4 {
        options.reasoning_effort
    } else {
        request.reasoning_effort
    }
    .map(|effort| !matches!(effort, ReasoningEffort::Off | ReasoningEffort::None));
    if let (Some(explicit), Some(derived)) = (explicit_thinking, effort_thinking) {
        if explicit != derived {
            return Err(Error::invalid_request(
                "reasoning_effort conflicts with chat_template_kwargs.enable_thinking",
            ));
        }
    }
    // Standard effort overrides product defaults and supplies both variables.
    // Legacy-only kwargs keep their template-level behavior: an effort alone
    // must not change their thinking switch or acquire new capability checks.
    options.enable_thinking = explicit_thinking
        .or(effort_thinking)
        .or(default_enable_thinking);
    if let (Some(template), Some(effort)) = (model_template, request.reasoning_effort) {
        template.validate_reasoning_effort(effort)?;
    }
    Ok(options)
}

fn render_messages_with_response_format_instruction(
    request: &ChatCompletionsRequest,
    output_contract: EffectiveChatOutputContract,
    reasoning_enabled: bool,
    model_template: Option<&ModelChatTemplate>,
    message_phases: Option<&[Option<AssistantMessagePhase>]>,
) -> (Vec<ChatMessage>, Vec<Option<AssistantMessagePhase>>) {
    let mut phases = message_phases
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| vec![None; request.messages.len()]);
    debug_assert_eq!(phases.len(), request.messages.len());
    let Some(instruction) = response_format_prompt_instruction(
        request,
        output_contract,
        reasoning_enabled,
        model_template,
    ) else {
        return (request.messages.clone(), phases);
    };
    let mut messages = request.messages.clone();
    let leading_systems = messages
        .iter()
        .take_while(|message| message.role == MessageRole::System)
        .count();
    let mut system_parts = Vec::with_capacity(leading_systems + 1);
    system_parts.push(instruction);
    system_parts.extend(
        messages
            .drain(..leading_systems)
            .map(|message| message.content)
            .filter(|content| !content.is_empty()),
    );
    phases.drain(..leading_systems);
    messages.insert(
        0,
        ChatMessage {
            content_parts: Vec::new(),
            role: MessageRole::System,
            content: system_parts.join("\n\n"),
            reasoning: None,
            name: None,
            tool_calls: None,
            tool_call_id: None,
            function_call: None,
        },
    );
    phases.insert(0, None);
    (messages, phases)
}

fn response_format_prompt_instruction(
    request: &ChatCompletionsRequest,
    output_contract: EffectiveChatOutputContract,
    reasoning_enabled: bool,
    model_template: Option<&ModelChatTemplate>,
) -> Option<String> {
    if !output_contract.accepts_requested_response_format() {
        return None;
    }
    let automatic_tools = request
        .tools
        .as_ref()
        .is_some_and(|tools| !tools.is_empty())
        && match request.tool_choice.as_ref() {
            None => true,
            Some(ToolChoice::Mode(mode)) => mode.eq_ignore_ascii_case("auto"),
            _ => false,
        }
        && matches!(
            output_contract,
            EffectiveChatOutputContract::StrictJsonSchemaContent
                | EffectiveChatOutputContract::JsonObjectContent
        );
    let native_tool_template =
        model_template.is_some_and(crate::chat_template::model_template_supports_tools);
    let tool_instruction = "If a tool is needed, put a JSON object with the declared function name in the name field and its argument object in the arguments field inside <tool_call>...</tool_call>. This envelope distinguishes a tool call from a final JSON answer.";
    if let Some(format) = request.response_format.as_ref() {
        return match format.format_type.as_str() {
            "json_object" if automatic_tools && native_tool_template => {
                Some(native_tool_final_format_instruction(r#"{"type":"object"}"#))
            }
            "json_object" if automatic_tools => Some(format!(
                "{tool_instruction} The response_format applies only to the final answer: output a single valid JSON object, with no markdown fences or extra text."
            )),
            "json_object" => Some(
                "The response_format requires a single valid JSON object. Output only JSON, with no markdown fences, no explanation, no chain-of-thought, and no extra text."
                    .to_string(),
            ),
            "json_schema" => {
                let schema = format.json_schema.as_ref()?.schema.as_ref()?;
                let schema_text = serde_json::to_string(schema).ok()?;
                Some(if automatic_tools && native_tool_template {
                    native_tool_final_format_instruction(&schema_text)
                } else if automatic_tools {
                    format!(
                        "{tool_instruction} Complete any enabled reasoning before the final answer. The response_format applies only to the final answer: output a single valid JSON value satisfying this JSON Schema, with no markdown fences or extra text. Schema: {schema_text}"
                    )
                } else if reasoning_enabled {
                    format!(
                        "The response_format requires a single valid JSON value satisfying this JSON Schema. Complete any enabled reasoning before the final answer. In the final answer, output only JSON, with no markdown fences, no explanation, and no extra text. Schema: {schema_text}"
                    )
                } else {
                    format!(
                        "The response_format requires a single valid JSON value satisfying this JSON Schema. Output only JSON, with no markdown fences, no explanation, no chain-of-thought, and no extra text. Schema: {schema_text}"
                    )
                })
            }
            _ => None,
        };
    }
    None
}

fn native_tool_final_format_instruction(schema: &str) -> String {
    // The model template owns tool selection and wire instructions. Give the
    // final-answer schema its own section so it is not folded into those tool
    // instructions, and leave the native call format unchanged.
    format!(
        "# Response Format\n\nYour final response should be a JSON value that conforms to the following schema:\n\n{schema}\n\nDo not wrap your JSON response in Markdown code blocks."
    )
}

fn forced_tool_choice_response_format(
    request: &ChatCompletionsRequest,
) -> Option<ferrum_types::ResponseFormat> {
    let selected_tool = selected_tool_for_forced_tool_choice(request)?;
    let schema = guided_tool_arguments_schema(selected_tool.function.parameters.as_ref())?;
    serde_json::to_string(&schema)
        .ok()
        .map(ferrum_types::ResponseFormat::JsonSchema)
}

fn requested_response_format_for_sampling(
    request: &ChatCompletionsRequest,
) -> ferrum_types::Result<Option<ferrum_types::ResponseFormat>> {
    let Some(format) = request.response_format.as_ref() else {
        return Ok(None);
    };
    match format.format_type.as_str() {
        "json_object" => Ok(Some(ferrum_types::ResponseFormat::JsonObject)),
        "json_schema" => {
            let Some(schema) = format.json_schema.as_ref() else {
                return Err(Error::invalid_request(
                    "response_format.json_schema.schema is required",
                ));
            };
            if !schema.strict.unwrap_or(false) {
                return Ok(None);
            }
            let Some(schema_value) = schema.schema.as_ref() else {
                return Err(Error::invalid_request(
                    "response_format.json_schema.schema is required",
                ));
            };
            serde_json::to_string(schema_value)
                .map(|schema| Some(ferrum_types::ResponseFormat::JsonSchema(schema)))
                .map_err(|err| Error::invalid_request(err.to_string()))
        }
        _ => Ok(None),
    }
}

fn selected_tool_for_forced_tool_choice(request: &ChatCompletionsRequest) -> Option<&ChatTool> {
    match request.tool_choice.as_ref()? {
        ToolChoice::Function {
            tool_type,
            function,
        } if tool_type == "function" => request
            .tools
            .as_ref()?
            .iter()
            .find(|tool| tool.function.name == function.name),
        ToolChoice::Mode(mode) if mode.eq_ignore_ascii_case("required") => {
            single_function_tool(request.tools.as_deref()?)
        }
        _ => None,
    }
}

fn guided_tool_arguments_schema(
    parameters: Option<&serde_json::Value>,
) -> Option<serde_json::Value> {
    let mut schema = parameters?.clone();
    bound_unconstrained_tool_argument_strings(
        &mut schema,
        DEFAULT_GUIDED_TOOL_ARGUMENT_STRING_MAX_LENGTH,
    );
    Some(schema)
}

fn bound_unconstrained_tool_argument_strings(value: &mut serde_json::Value, default_max: u64) {
    match value {
        serde_json::Value::Object(map) => {
            let is_string = map
                .get("type")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|ty| ty == "string");
            let has_finite_string_shape = map.contains_key("enum") || map.contains_key("maxLength");
            if is_string && !has_finite_string_shape {
                map.insert(
                    "maxLength".to_string(),
                    serde_json::Value::Number(default_max.into()),
                );
            }
            if let Some(properties) = map
                .get_mut("properties")
                .and_then(serde_json::Value::as_object_mut)
            {
                for property in properties.values_mut() {
                    bound_unconstrained_tool_argument_strings(property, default_max);
                }
            }
            if let Some(items) = map.get_mut("items") {
                bound_unconstrained_tool_argument_strings(items, default_max);
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                bound_unconstrained_tool_argument_strings(item, default_max);
            }
        }
        _ => {}
    }
}

fn single_function_tool(tools: &[ChatTool]) -> Option<&ChatTool> {
    let mut function_tools = tools.iter().filter(|tool| tool.tool_type == "function");
    let tool = function_tools.next()?;
    function_tools.next().is_none().then_some(tool)
}

pub(super) fn validate_chat_request(
    request: &ChatCompletionsRequest,
) -> std::result::Result<(), ServerError> {
    if request.messages.is_empty() {
        return Err(ServerError::invalid_request(
            "messages array must not be empty",
            Some("messages"),
        ));
    }

    if let Some(n) = request.n {
        if n != 1 {
            return Err(ServerError::unsupported_feature(
                "only n=1 is supported for chat completions",
                Some("n"),
            ));
        }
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
    if request.logprobs.unwrap_or(false) {
        return Err(ServerError::unsupported_feature(
            "logprobs is not supported",
            Some("logprobs"),
        ));
    }
    if request.top_logprobs.unwrap_or(0) > 0 {
        return Err(ServerError::unsupported_feature(
            "top_logprobs is not supported",
            Some("top_logprobs"),
        ));
    }

    if let Some(top_k) = request.top_k {
        if top_k < -1 {
            return Err(ServerError::invalid_request(
                "top_k must be -1, 0, or a positive integer",
                Some("top_k"),
            ));
        }
    }
    if let Some(min_p) = request.min_p {
        if !min_p.is_finite() || !(0.0..=1.0).contains(&min_p) {
            return Err(ServerError::invalid_request(
                "min_p must be in range [0, 1]",
                Some("min_p"),
            ));
        }
    }
    if let Some(repetition_penalty) = request.repetition_penalty {
        if !repetition_penalty.is_finite() || repetition_penalty <= 0.0 {
            return Err(ServerError::invalid_request(
                "repetition_penalty must be positive",
                Some("repetition_penalty"),
            ));
        }
    }
    if let Some(presence_penalty) = request.presence_penalty {
        if !presence_penalty.is_finite() || !(-2.0..=2.0).contains(&presence_penalty) {
            return Err(ServerError::invalid_request(
                "presence_penalty must be in range [-2, 2]",
                Some("presence_penalty"),
            ));
        }
    }
    if let Some(frequency_penalty) = request.frequency_penalty {
        if !frequency_penalty.is_finite() || !(-2.0..=2.0).contains(&frequency_penalty) {
            return Err(ServerError::invalid_request(
                "frequency_penalty must be in range [-2, 2]",
                Some("frequency_penalty"),
            ));
        }
    }

    if request.stream_options.is_some() && !request.stream.unwrap_or(false) {
        return Err(ServerError::invalid_request(
            "stream_options is only valid when stream=true",
            Some("stream_options"),
        ));
    }
    ensure_response_format_supported(request)?;

    if let Some(tools) = &request.tools {
        for tool in tools {
            if tool.tool_type != "function" {
                return Err(ServerError::unsupported_feature(
                    "only function tools are supported",
                    Some("tools"),
                ));
            }
        }
    }

    if let Some(choice) = &request.tool_choice {
        match choice {
            ToolChoice::Mode(mode)
                if mode.eq_ignore_ascii_case("auto") || mode.eq_ignore_ascii_case("none") => {}
            ToolChoice::Mode(mode) if mode.eq_ignore_ascii_case("required") => {
                if request.tools.as_deref().unwrap_or_default().is_empty() {
                    return Err(ServerError::invalid_request(
                        "tool_choice=required requires at least one function tool",
                        Some("tool_choice"),
                    ));
                }
            }
            ToolChoice::Mode(_) => {
                return Err(ServerError::unsupported_feature(
                    "unsupported tool_choice mode",
                    Some("tool_choice"),
                ));
            }
            ToolChoice::Function {
                tool_type,
                function,
            } => {
                if tool_type != "function" {
                    return Err(ServerError::unsupported_feature(
                        "only function tool_choice is supported",
                        Some("tool_choice"),
                    ));
                }
                let declared = request
                    .tools
                    .as_deref()
                    .unwrap_or_default()
                    .iter()
                    .any(|tool| tool.function.name == function.name);
                if !declared {
                    return Err(ServerError::invalid_request(
                        "tool_choice selects a function that is not declared in tools",
                        Some("tool_choice"),
                    ));
                }
            }
        }
    }

    if let Some(choice) = &request.function_call {
        match choice {
            FunctionCallChoice::Mode(mode)
                if mode.eq_ignore_ascii_case("auto") || mode.eq_ignore_ascii_case("none") => {}
            FunctionCallChoice::Mode(_) => {
                return Err(ServerError::unsupported_feature(
                    "unsupported function_call mode",
                    Some("function_call"),
                ));
            }
            FunctionCallChoice::Function { name } => {
                let declared = request
                    .functions
                    .as_deref()
                    .unwrap_or_default()
                    .iter()
                    .any(|function| function.name == *name);
                if !declared {
                    return Err(ServerError::invalid_request(
                        "function_call selects a function that is not declared in functions",
                        Some("function_call"),
                    ));
                }
            }
        }
    }

    Ok(())
}

pub(super) fn tool_choice_required(request: &ChatCompletionsRequest) -> bool {
    match request.tool_choice.as_ref() {
        Some(ToolChoice::Mode(mode)) if mode.eq_ignore_ascii_case("required") => true,
        Some(ToolChoice::Function {
            tool_type,
            function,
        }) => {
            tool_type == "function"
                && request
                    .tools
                    .as_deref()
                    .unwrap_or_default()
                    .iter()
                    .any(|tool| tool.function.name == function.name)
        }
        _ => false,
    }
}
