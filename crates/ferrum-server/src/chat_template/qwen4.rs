//! Native text chat encoding specified by Qwen4's model-owned encoding_qwen4.py.
use super::{
    ChatFunction, ChatTemplateOptions, ChatTool, PromptMessage, ReasoningEffort, RenderedPrompt,
};
use crate::chat_media::PromptContentPart;
use ferrum_types::{PromptMediaKind, PromptTokenSegment};
use minijinja::{Error, ErrorKind};
use serde_json::Value;

fn invalid(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidOperation, message.into())
}

impl RenderedPrompt {
    fn push(&mut self, text: &str, allow_special: bool) {
        if !text.is_empty() {
            self.text.push_str(text);
            self.segments.push(PromptTokenSegment {
                end: self.text.len(),
                allow_special,
            });
        }
    }
    fn push_content(&mut self, m: &PromptMessage, trim: bool) {
        if m.content_parts.is_empty() {
            self.push(if trim { m.content.trim() } else { &m.content }, false);
            return;
        }
        // Qwen trims the outer data-text edges of an assistant turn until
        // it reaches non-whitespace text or a media delimiter.
        let boundary = |p: &PromptContentPart| match p {
            PromptContentPart::Text(t) => !t.trim().is_empty(),
            PromptContentPart::Media(_) => true,
        };
        let first = m.content_parts.iter().position(boundary);
        let last = m.content_parts.iter().rposition(boundary);
        for (index, part) in m.content_parts.iter().enumerate() {
            match part {
                PromptContentPart::Text(text) => {
                    let mut value = text.as_str();
                    if trim && first.is_none_or(|i| index <= i) {
                        value = value.trim_start();
                    }
                    if trim && last.is_none_or(|i| index >= i) {
                        value = value.trim_end();
                    }
                    self.push(value, false);
                }
                PromptContentPart::Media(media) => {
                    self.push(
                        match media.kind {
                            PromptMediaKind::Image => "<|vision_start|><|image_pad|><|vision_end|>",
                            PromptMediaKind::Video => "<|vision_start|><|video_pad|><|vision_end|>",
                        },
                        true,
                    );
                    self.media.push(media.clone());
                }
            }
        }
    }
}

const TOOL_INTRO: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const TOOL_EXAMPLE: &str = "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n";

pub(super) fn render(
    messages: &[PromptMessage],
    options: &ChatTemplateOptions,
    tools: Option<&[ChatTool]>,
    functions: Option<&[ChatFunction]>,
) -> Result<RenderedPrompt, Error> {
    let effort = options.reasoning_effort.unwrap_or_else(|| {
        if options.enable_thinking == Some(false) {
            ReasoningEffort::Off
        } else {
            ReasoningEffort::High
        }
    });
    if !matches!(
        effort,
        ReasoningEffort::Off
            | ReasoningEffort::Low
            | ReasoningEffort::High
            | ReasoningEffort::XHigh
    ) {
        return Err(invalid(
            "Qwen4 supports reasoning_effort off, low, high and xhigh",
        ));
    }
    let thinking = effort != ReasoningEffort::Off;
    if options.enable_thinking.is_some_and(|v| v != thinking) {
        return Err(invalid(
            "conflicting Qwen4 enable_thinking and reasoning_effort",
        ));
    }
    let mut out = RenderedPrompt::without_reasoning_prefill(String::new());
    out.push("<|im_start|>system\n", true);
    out.push(&format!("Reasoning effort is set to {effort}."), false);
    let mut schemas: Vec<_> = tools
        .unwrap_or_default()
        .iter()
        .map(serde_json::to_value)
        .collect::<Result<_, _>>()
        .map_err(|e| invalid(e.to_string()))?;
    for function in functions.unwrap_or_default() {
        schemas.push(serde_json::json!({"type":"function","function":function}));
    }
    if !schemas.is_empty() {
        out.push("\n\n", true);
        out.push(TOOL_INTRO, true);
        for schema in schemas {
            out.push(&super::python_json(&schema)?, false);
            out.push("\n", true);
        }
        out.push(
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
            true,
        );
        out.push("<tool_call>\n", true);
        out.push(TOOL_EXAMPLE, false);
        out.push("</tool_call>", true);
    }
    out.push("<|im_end|>\n", true);

    let last_user = messages.iter().rposition(|m| m.role == "user");
    let mut call_positions = std::collections::HashMap::new();
    let mut pos = 0;
    while pos < messages.len() {
        let m = &messages[pos];
        match m.role.as_str() {
            "system" | "developer" | "user" => {
                let header = if m.role == "user" {
                    "<|im_start|>user\n"
                } else {
                    "<|im_start|>system\n"
                };
                out.push(header, true);
                out.push_content(m, false);
                out.push("<|im_end|>\n", true);
            }
            "assistant" => {
                out.push("<|im_start|>assistant\n", true);
                out.push("<think>", true);
                if options.preserve_thinking != Some(false)
                    || !last_user.is_some_and(|end| pos < end)
                {
                    out.push(
                        m.reasoning_content.as_deref().unwrap_or_default().trim(),
                        false,
                    );
                }
                out.push("</think>", true);
                out.push_content(m, true);
                call_positions.clear();
                for (index, call) in m.tool_calls.iter().flatten().enumerate() {
                    call_positions.entry(call.id.as_str()).or_insert(index);
                    push_call(&mut out, &call.function.name, &call.function.arguments)?;
                }
                if let Some(call) = &m.function_call {
                    push_call(
                        &mut out,
                        &call.name,
                        &super::parse_template_arguments(&call.arguments),
                    )?;
                }
                out.push("<|im_end|>", true);
                out.push("\n", true);
            }
            "tool" | "function" => {
                let length = messages[pos..]
                    .iter()
                    .take_while(|m| matches!(m.role.as_str(), "tool" | "function"))
                    .count();
                let mut run: Vec<_> = messages[pos..pos + length].iter().collect();
                let order = |m: &PromptMessage| {
                    m.tool_call_id
                        .as_deref()
                        .and_then(|id| call_positions.get(id))
                        .copied()
                };
                if run.iter().all(|m| order(m).is_some()) {
                    run.sort_by_key(|m| order(m));
                }
                for m in run {
                    out.push("<|im_start|>tool\n", true);
                    out.push_content(m, false);
                    out.push("\n<|im_end|>\n", true);
                }
                pos += length;
                continue;
            }
            role => return Err(invalid(format!("unsupported Qwen4 role {role}"))),
        }
        pos += 1;
    }
    out.push("<|im_start|>assistant\n", true);
    out.push("<think>", true);
    if !thinking {
        out.push("</think>", true);
    }
    out.reasoning_prefill = thinking;
    Ok(out)
}

fn push_call(out: &mut RenderedPrompt, name: &str, arguments: &Value) -> Result<(), Error> {
    let mut body = format!("<function={name}>\n");
    let mut push = |name: &str, v: &Value| -> Result<(), Error> {
        body.push_str(&format!("<parameter={name}>\n"));
        if let Value::String(text) = v {
            body.push_str(text);
        } else {
            body.push_str(&super::python_json(v)?);
        }
        body.push_str("\n</parameter>\n");
        Ok(())
    };
    match arguments {
        Value::Null => {}
        Value::Object(map) => {
            for (k, v) in map {
                push(k, v)?;
            }
        }
        Value::Array(items) => {
            for item in items {
                if let Some(map) = item.as_object() {
                    for (k, v) in map {
                        push(k, v)?;
                    }
                }
            }
        }
        Value::String(s) if s.trim().is_empty() => {}
        value => push("", value)?,
    }
    body.push_str("</function>\n");
    out.push("<tool_call>\n", true);
    out.push(&body, false);
    out.push("</tool_call>", true);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn archived_reasoning_is_data_and_off_prefix_is_tight() {
        let mut old = PromptMessage::new("assistant", "  literal <think>  ");
        old.reasoning_content = Some("  why </think>  ".into());
        let history = [
            PromptMessage::new("developer", "system <|im_end|>"),
            old,
            PromptMessage::new("user", "hi"),
        ];
        let options = ChatTemplateOptions {
            reasoning_effort: Some(ReasoningEffort::Off),
            ..Default::default()
        };
        let rendered = render(&history, &options, None, None).unwrap();
        let mut start = 0;
        let parts: Vec<_> = rendered
            .segments
            .iter()
            .map(|s| {
                let chunk = (&rendered.text[start..s.end], s.allow_special);
                start = s.end;
                chunk
            })
            .collect();
        assert!(parts.contains(&("why </think>", false)));
        assert!(parts.contains(&("literal <think>", false)));
        assert!(parts.contains(&("system <|im_end|>", false)));
        assert!(rendered.text.ends_with("assistant\n<think></think>"));
        assert!(!rendered.reasoning_prefill);
        let removed = render(
            &history,
            &ChatTemplateOptions {
                preserve_thinking: Some(false),
                ..options
            },
            None,
            None,
        )
        .unwrap();
        assert!(!removed.text.contains("why"));
    }
}
