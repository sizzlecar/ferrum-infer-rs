use super::{
    capacity, internal, invalid, Ingress, ManagedHostBuffer, ManagedHostBytes, MediaInput,
    ParsedVideo, ServerError, VideoReferenceKind,
};
use axum::body::Bytes;
use ferrum_engine::video_generation::VideoGeometryOverrides;
use ferrum_runtime::HostMemoryClass;
use futures::stream;
use std::{collections::HashSet, convert::Infallible};

mod motion;

pub(super) async fn parse(
    body: ManagedHostBytes,
    boundary: String,
    ingress: &Ingress,
) -> Result<ParsedVideo, ServerError> {
    let body = Bytes::from_owner(body);
    // Feed the MIME parser bounded fragments of the already admitted request.
    let chunks = stream::iter((0..body.len()).step_by(16384).map(move |offset| {
        Ok::<_, Infallible>(body.slice(offset..(offset + 16384).min(body.len())))
    }));
    let mut form = multer::Multipart::new(chunks, boundary);
    let mut seen = HashSet::new();
    let mut prompt = None;
    let mut motion: Option<motion::Fields> = None;
    let mut size = None;
    let mut frames = None;
    let mut seconds = None;
    let mut seed = None;
    let mut image = None;
    let mut driving = None;
    while let Some(field) = form.next_field().await.map_err(invalid)? {
        if let Some(key) = field.name().and_then(motion::Key::from_field_name) {
            motion
                .get_or_insert_with(Default::default)
                .read(key, field, ingress)
                .await?;
            continue;
        }
        let name = match field.name() {
            Some("input_reference[image_url]") | Some("input_reference") => "input_reference",
            Some("driving_video") => "driving_video",
            Some("prompt") => "prompt",
            Some("model") => "model",
            Some("seconds") => "seconds",
            Some("size") => "size",
            Some("num_frames") => "num_frames",
            Some("seed") => "seed",
            _ => return Err(invalid("unknown video multipart field")),
        };
        if !seen.insert(name) {
            return Err(invalid(format!("duplicate video field {name}")));
        }
        let binary = field.file_name().is_some();
        if name == "input_reference" || name == "driving_video" {
            let kind = if name == "input_reference" {
                VideoReferenceKind::Image
            } else {
                VideoReferenceKind::Video
            };
            let max = if binary {
                ingress.config.image_limits.maximum_encoded_bytes()
            } else {
                ingress.config.maximum_body_bytes
            };
            let bytes = read_field(field, ingress, max).await?;
            let reference = if binary {
                MediaInput::Encoded(kind, bytes)
            } else {
                let text = std::str::from_utf8(bytes.bytes()).map_err(invalid)?;
                MediaInput::from_url(kind, text, ingress)?
            };
            if kind == VideoReferenceKind::Image {
                image = Some(reference);
            } else {
                driving = Some(reference);
            }
            continue;
        }
        if binary {
            return Err(invalid("video control fields must be text"));
        }
        let maximum = match name {
            "prompt" => ingress.config.maximum_prompt_bytes,
            "model" => ingress.model.len(),
            _ => 32,
        };
        let bytes = read_field(field, ingress, maximum).await?;
        let text = std::str::from_utf8(bytes.bytes()).map_err(invalid)?;
        match name {
            "prompt" if !text.trim().is_empty() => prompt = Some(text.to_owned()),
            "prompt" => return Err(invalid("empty video prompt")),
            "model" if text != ingress.model.as_ref() => {
                return Err(invalid("unknown video model"))
            }
            "model" => {}
            "seconds" => seconds = Some(positive(text, "seconds")?),
            "num_frames" => frames = Some(positive(text, "num_frames")?),
            "seed" => seed = Some(text.parse::<u64>().map_err(invalid)?),
            "size" => {
                let (w, h) = text
                    .split_once('x')
                    .ok_or_else(|| invalid("size must be WIDTHxHEIGHT"))?;
                size = Some((positive(w, "width")?, positive(h, "height")?));
            }
            _ => unreachable!(),
        }
    }
    let config = &ingress.config;
    let duration = seconds
        .map(|s: u32| {
            config
                .geometry_defaults
                .duration
                .frames(s, config.geometry_defaults.fps)
                .ok_or_else(|| invalid("video duration exceeds supported frame count"))
        })
        .transpose()?;
    if frames.is_some() && duration.is_some() {
        return Err(invalid("choose seconds or num_frames"));
    }
    let parameters = VideoGeometryOverrides {
        width: size.map(|s| s.0),
        height: size.map(|s| s.1),
        num_frames: frames.or(duration),
        fps: None,
    }
    .resolve(
        config.geometry_defaults,
        prompt.ok_or_else(|| invalid("video prompt is required"))?,
        seed.unwrap_or_else(|| uuid::Uuid::new_v4().as_u64_pair().0),
    );
    let mut media: Vec<_> = image.into_iter().chain(driving).collect();
    config
        .references
        .validate_kinds(media.iter().map(MediaInput::kind))
        .map_err(invalid)?;
    let motion = motion
        .map(|fields| fields.finish(ingress, &mut media))
        .transpose()?;
    Ok(ParsedVideo {
        parameters,
        motion,
        media,
    })
}

fn positive(text: &str, name: &str) -> Result<u32, ServerError> {
    text.parse::<u32>()
        .ok()
        .filter(|x| *x != 0)
        .ok_or_else(|| invalid(format!("{name} must be a positive integer")))
}

async fn read_field(
    mut field: multer::Field<'_>,
    ingress: &Ingress,
    maximum: usize,
) -> Result<ManagedHostBytes, ServerError> {
    let mut buffer: Option<ManagedHostBuffer> = None;
    let mut used: usize = 0;
    while let Some(part) = field.chunk().await.map_err(invalid)? {
        if part.is_empty() {
            continue;
        }
        let end = used
            .checked_add(part.len())
            .filter(|end| *end <= maximum)
            .ok_or_else(|| invalid("video field exceeds configured limit"))?;
        if buffer.as_ref().map_or(0, |b| b.len()) < end {
            let size = buffer
                .as_ref()
                .map_or(end, |b| b.len().saturating_mul(2).max(end))
                .min(maximum);
            let mut next = ingress
                .host
                .allocate_zeroed(HostMemoryClass::InputPreprocess, size)
                .map_err(capacity)?;
            if let Some(old) = buffer.take() {
                next.as_mut()[..used].copy_from_slice(&old.as_ref()[..used]);
            }
            buffer = Some(next);
        }
        buffer.as_mut().expect("field buffer").as_mut()[used..end].copy_from_slice(&part);
        used = end;
    }
    buffer
        .ok_or_else(|| invalid("empty video field"))?
        .freeze()
        .slice(0..used)
        .map_err(internal)
}
