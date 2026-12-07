use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptMediaKind {
    Image,
    Video,
}

/// The compressed input bytes belong to this request. A request clone shares
/// their allocation while the renderer or scheduler retains it.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptMedia {
    pub kind: PromptMediaKind,
    pub mime_type: String,
    pub bytes: Arc<[u8]>,
}

impl std::fmt::Debug for PromptMedia {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PromptMedia")
            .field("kind", &self.kind)
            .field("mime_type", &self.mime_type)
            .field("byte_len", &self.bytes.len())
            .finish()
    }
}
