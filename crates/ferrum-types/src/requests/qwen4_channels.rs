//! Byte positions of Qwen4 control IDs in the generated text. Ordinary BPE
//! tokens that happen to spell the same delimiters do not change channels.
use crate::{ParsedReasoningResponse, THINK_END_TAG};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;

/// Identifies the native message renderer in a prepared family definition.
pub const QWEN4_NATIVE_TEMPLATE: &str = "tokenizer.qwen4.tiktoken";

pub fn qwen4_reasoning_efforts() -> crate::ReasoningEffortSupport {
    use crate::ReasoningEffort::{High, Low, Off, XHigh};
    crate::ReasoningEffortSupport::Declared([Off, Low, High, XHigh].into())
}

pub const QWEN4_CHANNELS_KEY: &str = "ferrum_qwen4_output_channels";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen4OutputChannels {
    pub started_in_reasoning: bool,
    pub reasoning_close: Option<usize>,
    pub first_tool_call: Option<usize>,
}

impl Qwen4OutputChannels {
    pub fn from_metadata(metadata: &HashMap<String, Value>) -> Option<Self> {
        Self::deserialize(metadata.get(QWEN4_CHANNELS_KEY)?).ok()
    }
    pub fn insert(self, metadata: &mut HashMap<String, Value>) {
        metadata.insert(QWEN4_CHANNELS_KEY.into(), serde_json::json!(self));
    }
    /// Prefixes can end before, or inside, the true delimiter when a stop
    /// sequence withholds bytes or a bounded delivery is still in flight.
    pub fn visible<'a>(&self, text: &'a str) -> (&'a str, Option<&'a str>) {
        let end = self.first_tool_call.unwrap_or(text.len()).min(text.len());
        let text = text.get(..end).unwrap_or(text);
        if !self.started_in_reasoning {
            return (text, None);
        }
        let close = self.reasoning_close.unwrap_or(text.len()).min(text.len());
        let reasoning = text.get(..close).unwrap_or(text);
        let content = self
            .reasoning_close
            .and_then(|start| text.get(start..))
            .and_then(|tail| tail.strip_prefix(THINK_END_TAG))
            .unwrap_or_default();
        (content, Some(reasoning))
    }
    pub fn parsed(self, text: &str) -> ParsedReasoningResponse {
        let (content, reasoning) = self.visible(text);
        ParsedReasoningResponse {
            content: content.to_owned(),
            reasoning: reasoning.filter(|s| !s.is_empty()).map(str::to_owned),
        }
    }
    pub fn tool_text<'a>(&self, text: &'a str) -> Option<&'a str> {
        self.first_tool_call.and_then(|i| text.get(i..))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ordinary_delimiter_spelling_stays_in_its_channel() {
        let thought = "A literal </think> is data.";
        let content = "Cite <tool_call> verbatim.";
        let text = format!("{thought}</think>{content}<tool_call>\n...");
        let native = Qwen4OutputChannels {
            started_in_reasoning: true,
            reasoning_close: Some(thought.len()),
            first_tool_call: Some(thought.len() + THINK_END_TAG.len() + content.len()),
        };
        assert_eq!(native.visible(&text), (content, Some(thought)));
        assert_eq!(
            native.visible(&text[..thought.len() + 3]),
            ("", Some(thought))
        );
        assert_eq!(native.tool_text(&text), Some("<tool_call>\n..."));
    }
}
