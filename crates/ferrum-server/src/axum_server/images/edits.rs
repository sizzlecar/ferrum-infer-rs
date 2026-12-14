//! Ordered-image OpenAI multipart adapter. Transport/parser buffers are bounded
//! by the generator's reference count and per-file cap. Uploaded PNG storage
//! grows under Host admission and is compacted to its actual encoded length
//! before entering the worker queue.

use super::super::media_url::{self, MediaUrlPolicy};
use super::*;
use axum::extract::{
    multipart::{Field, MultipartRejection},
    Multipart,
};
use ferrum_engine::image_generation::ImageEditRequest;
use ferrum_models::qwen_image21::image_input::ImageInputLimits;
use ferrum_runtime::{HostMemoryAccount, HostMemoryClass, ManagedHostBytes};
use std::collections::BTreeSet;
use std::time::Duration;

pub(in crate::axum_server) fn edit_body_limit(maximum_images: usize) -> usize {
    maximum_images
        .saturating_mul(ImageInputLimits::DEFAULT_MAXIMUM_ENCODED_BYTES)
        .saturating_add(2 * 1024 * 1024)
}
const PROMPT_LIMIT: usize = 1024 * 1024;

pub(in crate::axum_server) async fn edits_handler(
    State(state): State<AppState>,
    headers: axum::http::HeaderMap,
    multipart: Result<Multipart, MultipartRejection>,
) -> Result<Response, correlation::HttpError> {
    let client_attempt = correlation::attempt(&headers)?;
    let images = state
        .images
        .as_ref()
        .ok_or_else(|| ServerError::ServiceUnavailable("image generator not loaded".into()))?;
    if !images.service.supports_edits() {
        return Err(ServerError::unsupported_feature(
            "loaded image pipeline does not support editing",
            None,
        )
        .into());
    }
    let multipart =
        multipart.map_err(|error| invalid(format!("invalid multipart request: {error}")))?;
    // Reserve the same output-session capacity used by generation before
    // retaining an upload or joining the worker queue.
    let session = images
        .output
        .try_open_session()
        .map_err(|error| ServerError::CapacityExceeded(error.to_string()))?;
    let (wire, mut inputs) = parse_images(
        multipart,
        images.service.host_account(),
        images.service.maximum_reference_images(),
        &images.media_urls,
    )
    .await?;
    let storage = wire.output_store(images.storage.as_ref())?;
    let image = inputs.remove(0);
    let request = ImageEditRequest {
        references: inputs,
        generation: wire.convert(images.model_name(), &images.config)?,
        image,
    };
    images
        .service
        .validate_edit_request(&request)
        .map_err(service_error)?;
    let response = admit_response(images, session, &request.generation, storage.is_some())?;
    let started = Instant::now();
    let job = images
        .service
        .try_submit_edit_with_output_and_client_attempt(request, response, client_attempt)
        .map_err(|error| correlation::service_failure(images, error))?;
    let identity = job.correlation();
    let correlation = correlation::Context::for_job(images, identity);
    let (result, grant) = job
        .wait_with_output()
        .await
        .map_err(|error| correlation.error(service_error(error)))?;
    let elapsed = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
    let admission = grant.into_inner::<response::Admission>().map_err(|_| {
        correlation.error(ServerError::InternalError(
            "image edit response grant belongs to another output gate".into(),
        ))
    })?;
    encode_result(
        identity.request_id,
        admission,
        result,
        elapsed,
        storage.as_ref(),
    )
    .await
    .map(|response| correlation.response(response))
    .map_err(|error| correlation.error(error))
}

async fn parse_images(
    mut multipart: Multipart,
    host: &HostMemoryAccount,
    maximum_images: usize,
    policy: &MediaUrlPolicy,
) -> Result<(ImageRequest, Vec<ManagedHostBytes>), ServerError> {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(120);
    let mut seen = BTreeSet::new();
    let mut model = None;
    let mut prompt = None;
    let mut n = 1;
    let mut size = None;
    let mut response_format = None;
    let mut seed = None;
    let mut images = Vec::new();
    while let Some(mut field) = multipart.next_field().await.map_err(invalid)? {
        let name = field
            .name()
            .filter(|name| name.len() <= 64)
            .ok_or_else(|| invalid("multipart field requires a bounded name"))?
            .to_owned();
        // image and image[] preserve file order as Picture 1, Picture 2, etc. No
        // filename is interpreted as a filesystem path or model identity.
        let key = if name == "image[]" { "image" } else { &name };
        if !matches!(
            key,
            "model" | "prompt" | "n" | "size" | "response_format" | "seed" | "image"
        ) {
            return Err(ServerError::unsupported_feature(
                format!("unsupported image edit field: {name}"),
                None,
            ));
        }
        if key != "image" && !seen.insert(key.to_owned()) {
            return Err(invalid("duplicate text/control field"));
        }
        if key == "image" {
            if images.len() >= maximum_images {
                return Err(invalid(
                    "reference image count exceeds the loaded generator capability",
                ));
            }
            if field.content_type().is_some_and(|mime| {
                mime != "image/png"
                    && mime != "application/octet-stream"
                    && !(field.file_name().is_none()
                        && mime.split(';').next() == Some("text/plain"))
            }) {
                return Err(ServerError::unsupported_feature(
                    "image input must be a static RGB/RGBA8 PNG",
                    Some("image"),
                ));
            }
            images.push(read_image(&mut field, host, policy, deadline).await?);
        } else {
            if field.file_name().is_some() {
                return Err(invalid("text field cannot be a file"));
            }
            let value = read_text(field, if key == "prompt" { PROMPT_LIMIT } else { 1024 }).await?;
            match key {
                "model" => model = Some(value),
                "prompt" => prompt = Some(value),
                "size" => size = Some(value),
                "response_format" => response_format = Some(value),
                "n" => n = decimal(&value, "n")?,
                "seed" => seed = Some(decimal(&value, "seed")?),
                _ => unreachable!(),
            }
        }
    }
    if images.is_empty() {
        return Err(invalid("missing image"));
    }
    Ok((
        ImageRequest {
            model: model.ok_or_else(|| invalid("missing model"))?,
            prompt: prompt.ok_or_else(|| invalid("missing prompt"))?,
            n,
            size,
            response_format,
            seed,
        },
        images,
    ))
}

#[cfg(test)]
async fn parse(
    multipart: Multipart,
    host: &HostMemoryAccount,
) -> Result<(ImageRequest, ManagedHostBytes), ServerError> {
    let (wire, mut images) = parse_images(multipart, host, 1, &MediaUrlPolicy::default()).await?;
    Ok((wire, images.remove(0)))
}

async fn read_image(
    field: &mut Field<'_>,
    host: &HostMemoryAccount,
    policy: &MediaUrlPolicy,
    deadline: tokio::time::Instant,
) -> Result<ManagedHostBytes, ServerError> {
    let maximum = ImageInputLimits::default().maximum_encoded_bytes();
    let mut backing: Option<ferrum_runtime::ManagedHostBuffer> = None;
    let mut count = 0usize;
    while let Some(chunk) = field.chunk().await.map_err(invalid)? {
        let end = count
            .checked_add(chunk.len())
            .filter(|&length| length <= maximum)
            .ok_or_else(|| invalid(format!("encoded image exceeds {maximum} bytes")))?;
        let previous_capacity = backing.as_ref().map_or(0, |buffer| buffer.len());
        if end > previous_capacity {
            let capacity = previous_capacity
                .checked_mul(2)
                .unwrap_or(maximum)
                .max(end)
                .min(maximum);
            // Admit the new allocation while the old one is still charged:
            // copying, compaction and failures must preserve the real peak.
            let mut next = host
                .allocate_zeroed(HostMemoryClass::InputPreprocess, capacity)
                .map_err(|error| ServerError::CapacityExceeded(error.to_string()))?;
            if let Some(previous) = &backing {
                next.as_mut()[..count].copy_from_slice(&previous.as_ref()[..count]);
            }
            backing = Some(next);
        }
        if let Some(buffer) = &mut backing {
            buffer.as_mut()[count..end].copy_from_slice(&chunk);
        }
        count = end;
    }
    let backing = backing.ok_or_else(|| invalid("image input is empty"))?;
    if !backing.as_ref()[..count].starts_with(b"\x89PNG\r\n\x1a\n") {
        if field.file_name().is_none() && count <= media_url::MAX_URL_BYTES {
            let text = std::str::from_utf8(&backing.as_ref()[..count])
                .map_err(|_| invalid("expected PNG or HTTP(S) reference URL"))?;
            let url = media_url::parse_http(text)?;
            drop(backing);
            let image = policy
                .download(url, host, maximum, deadline, Duration::from_secs(15))
                .await?;
            if image.bytes().starts_with(b"\x89PNG\r\n\x1a\n") {
                return Ok(image);
            }
        }
        return Err(ServerError::unsupported_feature(
            "image input is not PNG",
            Some("image"),
        ));
    }
    if count == backing.len() {
        return Ok(backing.freeze());
    }
    let mut exact = host
        .allocate_zeroed(HostMemoryClass::InputPreprocess, count)
        .map_err(|error| ServerError::CapacityExceeded(error.to_string()))?;
    exact.as_mut().copy_from_slice(&backing.as_ref()[..count]);
    Ok(exact.freeze())
}

async fn read_text(mut field: Field<'_>, maximum: usize) -> Result<String, ServerError> {
    // Prompt/control strings are separately bounded request metadata, not image
    // pixel payload. UTF-8 is checked after chunks are joined (a codepoint may
    // straddle transport chunks).
    let mut bytes = Vec::new();
    while let Some(chunk) = field.chunk().await.map_err(invalid)? {
        if bytes
            .len()
            .checked_add(chunk.len())
            .is_none_or(|length| length > maximum)
        {
            return Err(invalid("multipart text field exceeds its byte limit"));
        }
        bytes.extend_from_slice(&chunk);
    }
    String::from_utf8(bytes).map_err(invalid)
}
fn decimal<T: std::str::FromStr>(value: &str, field: &str) -> Result<T, ServerError> {
    if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
        return Err(invalid(format!(
            "{field} must be an unsigned decimal integer"
        )));
    }
    value
        .parse()
        .map_err(|_| invalid(format!("{field} is out of range")))
}
fn invalid(error: impl std::fmt::Display) -> ServerError {
    ServerError::invalid_request(error.to_string(), None)
}

#[cfg(test)]
mod tests;
