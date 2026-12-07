//! Ordered chat content at the CLI and OpenAI boundaries.
use base64::{engine::general_purpose::STANDARD, Engine};
use ferrum_models::image_input::ImageInputLimits;
use ferrum_types::{FerrumError, PromptMedia, PromptMediaKind, Result};
use serde::Deserialize;

#[derive(Clone, Debug)]
pub enum PromptContentPart {
    Text(String),
    Media(PromptMedia),
}

impl serde::Serialize for PromptContentPart {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut part = serializer.serialize_map(Some(2))?;
        match self {
            Self::Text(text) => {
                part.serialize_entry("type", "text")?;
                part.serialize_entry("text", text)?;
            }
            Self::Media(media) => {
                let field = match media.kind {
                    PromptMediaKind::Image => "image_url",
                    PromptMediaKind::Video => "video_url",
                };
                part.serialize_entry("type", field)?;
                let url = format!(
                    "data:{};base64,{}",
                    media.mime_type,
                    STANDARD.encode(&media.bytes)
                );
                part.serialize_entry(field, &serde_json::json!({"url": url}))?;
            }
        }
        part.end()
    }
}

pub fn image_byte_limit() -> usize {
    input_byte_limit()
}

/// The image and video codecs share the maximum encoded input size.
pub fn input_byte_limit() -> usize {
    ImageInputLimits::default().maximum_encoded_bytes()
}

/// File extensions and data-URL labels are client input. Detect the three
/// formats accepted by the shared image decoder from their encoded headers.
pub fn image_from_bytes(bytes: Vec<u8>) -> Result<PromptMedia> {
    if bytes.len() > image_byte_limit() {
        return Err(FerrumError::invalid_request(
            "encoded image exceeds the image input byte limit",
        ));
    }
    let mime_type = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        "image/png"
    } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        "image/jpeg"
    } else if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP") {
        "image/webp"
    } else {
        return Err(FerrumError::invalid_request(
            "image content must contain PNG, JPEG or WebP bytes",
        ));
    };
    Ok(PromptMedia {
        kind: PromptMediaKind::Image,
        mime_type: mime_type.into(),
        bytes: bytes.into(),
    })
}

pub fn media_from_bytes(kind: PromptMediaKind, bytes: Vec<u8>) -> Result<PromptMedia> {
    if kind == PromptMediaKind::Image {
        return image_from_bytes(bytes);
    }
    if bytes.len() > input_byte_limit() {
        return Err(FerrumError::invalid_request(
            "encoded video exceeds the video input byte limit",
        ));
    }
    // The codec validates the actual tracks, duration and decodability.
    if bytes.len() < 16 || bytes.get(4..8) != Some(b"ftyp") {
        return Err(FerrumError::invalid_request(
            "video content must contain MP4 bytes",
        ));
    }
    Ok(PromptMedia {
        kind,
        mime_type: "video/mp4".into(),
        bytes: bytes.into(),
    })
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum WirePart {
    Text { text: String },
    ImageUrl { image_url: UrlPart },
    VideoUrl { video_url: UrlPart },
}

#[derive(Deserialize)]
struct UrlPart {
    url: String,
}

fn inline_media(url: &str, kind: PromptMediaKind) -> Result<PromptMedia> {
    let (mime, payload) = url
        .strip_prefix("data:")
        .and_then(|url| url.split_once(";base64,"))
        .ok_or_else(|| FerrumError::invalid_request("chat media requires a base64 data URL"))?;
    let limit = input_byte_limit();
    if payload.len() > limit.div_ceil(3) * 4 {
        return Err(FerrumError::invalid_request(
            "chat media exceeds the encoded input byte limit",
        ));
    }
    let bytes = STANDARD
        .decode(payload)
        .map_err(|_| FerrumError::invalid_request("invalid base64 chat media"))?;
    let media = media_from_bytes(kind, bytes)?;
    if mime != media.mime_type {
        return Err(FerrumError::invalid_request(
            "media data URL MIME type differs from its encoded bytes",
        ));
    }
    Ok(media)
}

#[derive(Default)]
pub(crate) struct MessageContent {
    pub text: String,
    pub parts: Vec<PromptContentPart>,
}
impl<'de> Deserialize<'de> for MessageContent {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        use serde::de::Error;
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Content {
            Plain(String),
            Parts(Vec<serde_json::Value>),
        }
        let wire = Option::<Content>::deserialize(d)?;
        match wire {
            None => Ok(Self::default()),
            Some(Content::Plain(text)) => Ok(Self {
                text,
                parts: Vec::new(),
            }),
            Some(Content::Parts(raw)) => {
                let mut parts = Vec::with_capacity(raw.len());
                for item in raw {
                    let part = serde_json::from_value(item).map_err(D::Error::custom)?;
                    parts.push(match part {
                        WirePart::Text { text } => PromptContentPart::Text(text),
                        WirePart::ImageUrl { image_url } => PromptContentPart::Media(
                            inline_media(&image_url.url, PromptMediaKind::Image)
                                .map_err(D::Error::custom)?,
                        ),
                        WirePart::VideoUrl { video_url } => PromptContentPart::Media(
                            inline_media(&video_url.url, PromptMediaKind::Video)
                                .map_err(D::Error::custom)?,
                        ),
                    });
                }
                // Existing text templates use a newline between OpenAI text parts.
                let text = parts
                    .iter()
                    .filter_map(|part| match part {
                        PromptContentPart::Text(text) => Some(text.as_str()),
                        PromptContentPart::Media(_) => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                Ok(Self { text, parts })
            }
        }
    }
}

pub fn validate_parts<'a>(
    parts: impl Iterator<Item = &'a PromptContentPart>,
    template: Option<&crate::chat_template::ModelChatTemplate>,
) -> Result<()> {
    validate_kinds(
        parts.filter_map(|part| match part {
            PromptContentPart::Text(_) => None,
            PromptContentPart::Media(media) => Some(media.kind),
        }),
        template,
    )
}

pub fn validate_kinds(
    kinds: impl Iterator<Item = PromptMediaKind>,
    template: Option<&crate::chat_template::ModelChatTemplate>,
) -> Result<()> {
    let native = template.filter(|t| t.uses_native_qwen4());
    for kind in kinds {
        let (supported, label) = match kind {
            PromptMediaKind::Image => (native.is_some_and(|t| t.supports_image_input), "image"),
            PromptMediaKind::Video => (native.is_some_and(|t| t.supports_video_input), "video"),
        };
        if !supported {
            return Err(FerrumError::invalid_request(format!(
                "the selected model has no {label} input encoder"
            )));
        }
    }
    Ok(())
}
