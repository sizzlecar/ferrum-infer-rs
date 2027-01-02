use super::*;

#[test]
fn tool_requests_and_tool_messages_parse_into_structured_api_request() {
    let request: ChatCompletionsRequest = serde_json::from_value(json!({
        "model": "qwen3",
        "messages": [
            {"role": "user", "content": "Use the weather tool."},
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "weather", "arguments": "{\"city\":\"Paris\"}"}
                }]
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny"}
        ],
        "tools": [{
            "type": "function",
            "function": {
                "name": "weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }
            }
        }],
        "tool_choice": "auto"
    }))
    .expect("tool request parses");

    validate_chat_request(&request).expect("tool request validates");
    let internal = convert_chat_request(&request).expect("convert");
    assert!(internal.prompt.contains("\"tools\":[{"));
    assert!(internal.prompt.contains("\"type\":\"function\""));
    assert!(internal.prompt.contains("\"name\":\"weather\""));
    assert!(internal.prompt.contains("<|im_start|>assistant\n{"));
    assert!(internal.prompt.contains("\"tool_calls\":[{"));
    assert!(internal.prompt.contains("\"id\":\"call_1\""));
    assert!(internal
        .prompt
        .contains("<|im_start|>tool\nsunny<|im_end|>"));
    assert_eq!(
        internal.metadata["openai_tools"][0]["function"]["name"],
        "weather"
    );
    assert_eq!(internal.metadata["openai_tool_choice"], "auto");
    let Some(ferrum_types::ApiRequest::Chat(api)) = internal.api_request.as_ref() else {
        panic!("expected structured chat api_request");
    };
    assert_eq!(api.messages.len(), 3);
    assert_eq!(api.messages[2].role, ferrum_types::ApiMessageRole::Tool);
    assert_eq!(api.messages[2].content, "sunny");
    assert_eq!(api.messages[2].tool_call_id.as_deref(), Some("call_1"));
    assert_eq!(api.tools[0].function.name, "weather");
    assert_eq!(
        api.tool_choice,
        Some(ferrum_types::ApiToolChoice::Mode("auto".into()))
    );
    assert_eq!(
        api.messages[1].tool_calls[0].function.arguments,
        "{\"city\":\"Paris\"}"
    );
}

#[test]
fn omitted_tool_choice_defaults_to_auto_when_tools_are_present() {
    let request: ChatCompletionsRequest = serde_json::from_value(json!({
        "model": "served-alias",
        "messages": [{"role": "user", "content": "Use the weather tool."}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }
            }
        }]
    }))
    .expect("tool request parses");

    validate_chat_request(&request).expect("tool request validates");
    let internal = convert_chat_request(&request).expect("convert");
    assert!(internal.prompt.contains("\"tools\":[{"));
    assert!(internal.prompt.contains("\"tool_choice\":\"auto\""));
    assert_eq!(internal.metadata["openai_tool_choice"], "auto");
    let initial_forbidden = internal.metadata[INITIAL_FORBIDDEN_TOKEN_TEXTS_METADATA_KEY]
        .as_array()
        .expect("initial forbidden token list");
    assert_eq!(initial_forbidden, &[serde_json::json!(THINK_END_TAG)]);
    assert_eq!(
        internal.sampling_params.response_format,
        ferrum_types::ResponseFormat::Text,
        "auto tool choice must preserve native model selection instead of forcing arguments JSON",
    );
    let Some(ferrum_types::ApiRequest::Chat(api)) = internal.api_request.as_ref() else {
        panic!("expected structured chat api_request");
    };
    assert_eq!(
        api.tool_choice,
        Some(ferrum_types::ApiToolChoice::Mode("auto".into()))
    );
}

#[test]
fn omitted_tool_choice_uses_native_template_protocol_without_hard_schema() {
    let request: ChatCompletionsRequest = serde_json::from_value(json!({
        "model": "served-alias",
        "messages": [{"role": "user", "content": "北京现在天气怎么样?用摄氏度。"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "查询指定城市的当前天气",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                    },
                    "required": ["city"]
                }
            }
        }]
    }))
    .expect("tool request parses");
    let template = ModelChatTemplate::new(
            "{% if tools %}<tools>{{ tools | tojson }}</tools>Use <tool_call><function=name><parameter=key>value</parameter></function></tool_call>{% endif %}{% for message in messages %}{{ message.content }}{% endfor %}",
            "function-parameter-xml-template",
        );

    validate_chat_request(&request).expect("tool request validates");
    let internal =
        convert_chat_request_with_template_model(&request, "served-alias", Some(&template))
            .expect("convert");
    assert_eq!(internal.metadata["openai_tool_choice"], "auto");
    assert_eq!(
        internal.sampling_params.response_format,
        ferrum_types::ResponseFormat::Text,
    );
    let Some(ferrum_types::ApiRequest::Chat(api)) = internal.api_request else {
        panic!("expected chat API request");
    };
    assert_eq!(
        api.tool_call_protocol,
        ferrum_types::ApiToolCallProtocol::FunctionParameterXml,
    );
}

#[test]
fn tool_schema_response_format_bounds_unconstrained_strings() {
    let request: ChatCompletionsRequest = serde_json::from_value(json!({
        "model": "served-alias",
        "messages": [{"role": "user", "content": "Use the selected tool."}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                    },
                    "required": ["city"]
                }
            }
        }],
        "tool_choice": {
            "type": "function",
            "function": {"name": "get_weather"}
        }
    }))
    .expect("tool request parses");

    validate_chat_request(&request).expect("tool request validates");
    let internal = convert_chat_request(&request).expect("convert");
    match internal.sampling_params.response_format {
        ferrum_types::ResponseFormat::JsonSchema(ref schema) => {
            let value: serde_json::Value =
                serde_json::from_str(schema).expect("schema should be JSON");
            assert_eq!(
                value["properties"]["city"]["maxLength"],
                DEFAULT_GUIDED_TOOL_ARGUMENT_STRING_MAX_LENGTH
            );
            assert_eq!(
                value["properties"]["unit"]["enum"],
                json!(["celsius", "fahrenheit"])
            );
            assert!(
                value["properties"]["unit"]["maxLength"].is_null(),
                "enum string should remain finite via enum instead of maxLength: {value}"
            );
        }
        ref other => panic!("expected forced tool json schema, got {other:?}"),
    }
}

#[test]
fn forced_native_tool_choice_preserves_xml_framing_with_a_tool_only_grammar() {
    let template = ModelChatTemplate::new(
            "{% if tools %}<tools>{{ tools | tojson }}</tools>Use <tool_call><function=name><parameter=key>value</parameter></function></tool_call>{% endif %}{% for message in messages %}{{ message.content }}{% endfor %}",
            "native-tool-fixture",
        );
    for choice in [
        json!({"type":"function","function":{"name":"calc"}}),
        json!("required"),
    ] {
        let request: ChatCompletionsRequest = serde_json::from_value(json!({
                "model":"served-alias","messages":[{"role":"user","content":"Use the selected tool."}],
                "tools":[
                    {"type":"function","function":{"name":"calc","parameters":{"type":"object","properties":{"expression":{"type":"string"}},"required":["expression"]}}},
                    {"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}
                ],
                "tool_choice":choice
            })).unwrap();
        validate_chat_request(&request).unwrap();
        let internal =
            convert_chat_request_with_template_model(&request, "served-alias", Some(&template))
                .unwrap();
        assert!(internal.requires_structured_output());
        assert_eq!(
            internal.sampling_params.response_format,
            ferrum_types::ResponseFormat::Text
        );
        assert!(internal.prompt.contains("<function=name>"));
        let Some(ferrum_types::ApiRequest::Chat(chat)) = &internal.api_request else {
            panic!("chat contract")
        };
        assert!(chat.requires_native_tool_call());
        assert!(chat.allows_tool_name("calc"));
        assert_eq!(chat.allows_tool_name("lookup"), choice == json!("required"));
        assert_eq!(
            internal.sampling_params.structured_output_start,
            StructuredOutputStart::Immediate
        );
    }
}

#[test]
fn harmony_named_tool_choice_preserves_native_protocol_envelope() {
    let request: ChatCompletionsRequest = serde_json::from_value(json!({
        "model": "gpt-oss-20b-mxfp4",
        "messages": [{
            "role": "user",
            "content": "Call get_weather exactly once with city set to Paris."
        }],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                    "additionalProperties": false
                }
            }
        }],
        "tool_choice": {
            "type": "function",
            "function": {"name": "get_weather"}
        }
    }))
    .expect("Harmony tool request parses");
    let mut template = ModelChatTemplate::new(
            "{% if tools %}<|start|>developer<|message|>{{ tools | tojson }}<|end|>{% endif %}{% for message in messages %}<|start|>{{ message.role }}<|message|>{{ message.content }}<|end|>{% endfor %}{% if add_generation_prompt %}<|start|>assistant{% endif %}",
            "harmony-tool-template",
        );
    template.output_protocol = ModelOutputProtocol::HarmonyGptOss;

    validate_chat_request(&request).expect("Harmony tool request validates");
    let internal =
        convert_chat_request_with_template_model(&request, "gpt-oss-20b", Some(&template))
            .expect("convert Harmony tool request");

    assert!(internal.prompt.ends_with("<|start|>assistant"));
    assert_eq!(
        internal.sampling_params.model_output_protocol,
        ModelOutputProtocol::HarmonyGptOss
    );
    assert_eq!(
        internal.sampling_params.response_format,
        ferrum_types::ResponseFormat::Text,
        "Harmony must generate its channel/message/call envelope before tool arguments"
    );
    assert_eq!(
        internal.metadata[INITIAL_FORBIDDEN_TOKEN_TEXTS_METADATA_KEY],
        json!([]),
        "Harmony declares no think delimiter and must not receive the generic structured-call mask"
    );
    let Some(ferrum_types::ApiRequest::Chat(api)) = internal.api_request else {
        panic!("expected chat API request");
    };
    assert_eq!(
        api.tool_choice,
        Some(ferrum_types::ApiToolChoice::Function {
            tool_type: "function".to_string(),
            function: ferrum_types::ApiToolChoiceFunction {
                name: "get_weather".to_string(),
            },
        })
    );
}

#[test]
fn required_tool_choice_uses_tool_schema_response_format_without_extra_prompt_instruction() {
    let request: ChatCompletionsRequest = serde_json::from_value(json!({
        "model": "served-alias",
        "messages": [{"role": "user", "content": "Call capture_quality_marker."}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "capture_quality_marker",
                "description": "Record one marker.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "marker": {"type": "string", "enum": ["ferrum0401"]},
                        "checksum": {"type": "string", "enum": ["S0004"]}
                    },
                    "required": ["marker", "checksum"]
                }
            }
        }],
        "tool_choice": "required"
    }))
    .expect("tool request parses");

    validate_chat_request(&request).expect("tool request validates");
    let internal = convert_chat_request(&request).expect("convert");

    assert!(
        !internal.prompt.contains(
            "Output only a single JSON object containing the selected function arguments"
        ),
        "{}",
        internal.prompt
    );
    assert!(
        internal.prompt.contains("\"tool_choice\":\"required\""),
        "{}",
        internal.prompt
    );
    assert_eq!(internal.metadata["openai_tool_choice"], "required");
    match internal.sampling_params.response_format {
        ferrum_types::ResponseFormat::JsonSchema(ref schema) => {
            assert!(schema.contains(r#""enum":["ferrum0401"]"#), "{schema}");
            assert!(schema.contains(r#""enum":["S0004"]"#), "{schema}");
        }
        ref other => panic!("expected forced tool json schema, got {other:?}"),
    }
}

#[test]
fn required_tool_choice_suppresses_conflicting_response_format_instruction() {
    let request: ChatCompletionsRequest =
        serde_json::from_value(required_tool_with_strict_response_format_request(false))
            .expect("request parses");

    validate_chat_request(&request).expect("request validates");
    let internal = convert_chat_request(&request).expect("convert");

    assert!(
        !internal.prompt.contains("response_format requires"),
        "required tool output must not receive a conflicting content-schema instruction: {}",
        internal.prompt
    );
    let ferrum_types::ResponseFormat::JsonSchema(schema) = internal.sampling_params.response_format
    else {
        panic!("single required tool must use its argument schema");
    };
    let schema: Value = serde_json::from_str(&schema).expect("tool schema JSON");
    assert!(schema["properties"].get("city").is_some(), "{schema}");
    assert!(schema["properties"].get("answer").is_none(), "{schema}");
}

#[test]
fn required_multiple_tools_do_not_force_the_first_tool_schema() {
    let request: ChatCompletionsRequest = serde_json::from_value(json!({
        "model": "stub-model",
        "messages": [{"role": "user", "content": "Use the appropriate tool."}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "calendar",
                    "parameters": {
                        "type": "object",
                        "properties": {"date": {"type": "string"}},
                        "required": ["date"]
                    }
                }
            }
        ],
        "tool_choice": "required"
    }))
    .expect("request parses");

    validate_chat_request(&request).expect("request validates");
    let internal = convert_chat_request(&request).expect("convert");
    assert_eq!(
            internal.sampling_params.response_format,
            ferrum_types::ResponseFormat::Text,
            "required permits either declared tool, so guided decoding cannot bind the first tool's arguments"
        );
}

#[test]
fn omitted_single_unrelated_tool_keeps_text_response_format() {
    let request: ChatCompletionsRequest = serde_json::from_value(json!({
        "model": "served-alias",
        "messages": [{"role": "user", "content": "讲一个短笑话。"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "查询指定城市的当前天气",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }
            }
        }]
    }))
    .expect("tool request parses");

    validate_chat_request(&request).expect("tool request validates");
    let internal = convert_chat_request(&request).expect("convert");
    assert_eq!(
        internal.sampling_params.response_format,
        ferrum_types::ResponseFormat::Text
    );
}

#[test]
fn tool_choice_none_omits_tools_from_model_template_prompt() {
    let request: ChatCompletionsRequest = serde_json::from_value(json!({
        "model": "served-alias",
        "messages": [
            {"role": "user", "content": "Use the weather tool if needed."},
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "weather", "arguments": "{\"city\":\"Paris\"}"}
                }]
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp\":22}"}
        ],
        "tools": [{
            "type": "function",
            "function": {"name": "weather", "parameters": {"type": "object"}}
        }],
        "tool_choice": "none"
    }))
    .expect("tool_choice none request parses");
    let template = ModelChatTemplate::new(
            "{% set tools_in_user_message = true %}{% if tools %}<tools>{% for tool in tools %}{{ tool.function.name }}{% endfor %}</tools>{% endif %}{% for message in messages %}[{{ message.role }}]{{ message.content }}{% endfor %}{% if add_generation_prompt %}[assistant]{% endif %}",
            "tool-choice-none-template",
        );

    validate_chat_request(&request).expect("tool_choice none request validates");
    let internal = convert_chat_request_with_template_model(
        &request,
        "served-template-model",
        Some(&template),
    )
    .expect("convert");
    assert!(
        !internal.prompt.contains("<tools>"),
        "tool_choice none must not expose tools to the model template: {}",
        internal.prompt
    );
    assert!(internal.prompt.contains("[tool]"), "{}", internal.prompt);
    assert_eq!(
        internal.metadata["openai_tools"][0]["function"]["name"],
        "weather"
    );
    assert_eq!(internal.metadata["openai_tool_choice"], "none");
    let Some(ferrum_types::ApiRequest::Chat(api)) = internal.api_request.as_ref() else {
        panic!("expected structured chat api_request");
    };
    assert_eq!(api.tools[0].function.name, "weather");
    assert_eq!(
        api.tool_choice,
        Some(ferrum_types::ApiToolChoice::Mode("none".into()))
    );
}

#[test]
fn specific_tool_choice_parses_into_structured_api_request() {
    let request: ChatCompletionsRequest = serde_json::from_value(json!({
        "model": "qwen3",
        "messages": [{"role": "user", "content": "Use the selected tool."}],
        "tools": [
            {
                "type": "function",
                "function": {"name": "weather", "parameters": {"type": "object"}}
            },
            {
                "type": "function",
                "function": {"name": "calendar", "parameters": {"type": "object"}}
            }
        ],
        "tool_choice": {
            "type": "function",
            "function": {"name": "weather"}
        }
    }))
    .expect("specific tool_choice request parses");

    validate_chat_request(&request).expect("specific tool_choice validates");
    let internal = convert_chat_request(&request).expect("convert");
    assert!(internal.prompt.contains("\"tool_choice\":{"));
    assert!(internal.prompt.contains("\"name\":\"weather\""));
    let Some(ferrum_types::ApiRequest::Chat(api)) = internal.api_request.as_ref() else {
        panic!("expected structured chat api_request");
    };
    assert_eq!(
        api.tool_choice,
        Some(ferrum_types::ApiToolChoice::Function {
            tool_type: "function".to_string(),
            function: ferrum_types::ApiToolChoiceFunction {
                name: "weather".to_string()
            },
        })
    );

    let invalid: ChatCompletionsRequest = serde_json::from_value(json!({
        "model": "qwen3",
        "messages": [{"role": "user", "content": "Use the selected tool."}],
        "tools": [{
            "type": "function",
            "function": {"name": "weather", "parameters": {"type": "object"}}
        }],
        "tool_choice": {
            "type": "function",
            "function": {"name": "calendar"}
        }
    }))
    .expect("invalid specific tool_choice request parses");
    let err = validate_chat_request(&invalid).expect_err("undeclared tool should reject");
    match err {
        ServerError::InvalidRequest { param, .. } => {
            assert_eq!(param.as_deref(), Some("tool_choice"));
        }
        other => panic!("expected invalid_request_error for tool_choice, got {other:?}"),
    }
}

#[test]
fn legacy_function_role_messages_parse_into_structured_api_request() {
    let request: ChatCompletionsRequest = serde_json::from_value(json!({
        "model": "mystery-model",
        "messages": [
            {"role": "user", "content": "Call weather."},
            {
                "role": "assistant",
                "content": null,
                "function_call": {"name": "weather", "arguments": "{\"city\":\"Paris\"}"}
            },
            {"role": "function", "name": "weather", "content": "{\"forecast\":\"sunny\"}"}
        ],
        "functions": [{
            "name": "weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }
        }],
        "function_call": "auto"
    }))
    .expect("legacy function request parses");

    validate_chat_request(&request).expect("legacy function request validates");
    let internal = convert_chat_request(&request).expect("convert");
    assert!(
        internal
            .prompt
            .contains("<|function|>\n{\"forecast\":\"sunny\"}</s>"),
        "legacy function role should be preserved in fallback template: {}",
        internal.prompt
    );
    assert_eq!(
        internal.metadata["openai_legacy_functions"][0]["name"],
        "weather"
    );
    assert_eq!(internal.metadata["openai_legacy_function_call"], "auto");
    let Some(ferrum_types::ApiRequest::Chat(api)) = internal.api_request.as_ref() else {
        panic!("expected structured chat api_request");
    };
    assert_eq!(api.messages.len(), 3);
    assert_eq!(api.messages[2].role, ferrum_types::ApiMessageRole::Function);
    assert_eq!(api.messages[2].name.as_deref(), Some("weather"));
    assert_eq!(
        api.messages[1]
            .function_call
            .as_ref()
            .map(|call| call.name.as_str()),
        Some("weather")
    );
    assert_eq!(api.legacy_functions[0].name, "weather");
    assert_eq!(
        api.legacy_function_call,
        Some(ferrum_types::ApiFunctionCallChoice::Mode("auto".into()))
    );
}

#[test]
fn specific_legacy_function_call_parses_into_structured_api_request() {
    let request: ChatCompletionsRequest = serde_json::from_value(json!({
        "model": "mystery-model",
        "messages": [{"role": "user", "content": "Use the selected function."}],
        "functions": [
            {"name": "weather", "parameters": {"type": "object"}},
            {"name": "calendar", "parameters": {"type": "object"}}
        ],
        "function_call": {"name": "weather"}
    }))
    .expect("specific function_call request parses");

    validate_chat_request(&request).expect("specific function_call validates");
    let internal = convert_chat_request(&request).expect("convert");
    assert!(internal.prompt.contains("\"function_call\":{"));
    assert!(internal.prompt.contains("\"name\":\"weather\""));
    let Some(ferrum_types::ApiRequest::Chat(api)) = internal.api_request.as_ref() else {
        panic!("expected structured chat api_request");
    };
    assert_eq!(
        api.legacy_function_call,
        Some(ferrum_types::ApiFunctionCallChoice::Function {
            name: "weather".to_string(),
        })
    );

    let invalid: ChatCompletionsRequest = serde_json::from_value(json!({
        "model": "mystery-model",
        "messages": [{"role": "user", "content": "Use the selected function."}],
        "functions": [{"name": "weather", "parameters": {"type": "object"}}],
        "function_call": {"name": "calendar"}
    }))
    .expect("invalid specific function_call request parses");
    let err = validate_chat_request(&invalid).expect_err("undeclared function should reject");
    match err {
        ServerError::InvalidRequest { param, .. } => {
            assert_eq!(param.as_deref(), Some("function_call"));
        }
        other => panic!("expected invalid_request_error for function_call, got {other:?}"),
    }
}

#[test]
fn assistant_tool_call_serializes_openai_shape() {
    let message = ChatMessage {
        content_parts: Vec::new(),
        role: MessageRole::Assistant,
        content: String::new(),
        reasoning: None,
        name: None,
        tool_calls: Some(vec![ChatToolCall {
            index: None,
            id: "call_1".to_string(),
            tool_type: "function".to_string(),
            function: ChatFunctionCall {
                name: "weather".to_string(),
                arguments: "{\"city\":\"Paris\"}".to_string(),
            },
        }]),
        tool_call_id: None,
        function_call: None,
    };
    let value = serde_json::to_value(message).expect("serialize");
    assert_eq!(value["role"], "assistant");
    assert_eq!(value["tool_calls"][0]["type"], "function");
    assert_eq!(value["tool_calls"][0]["function"]["name"], "weather");
}
