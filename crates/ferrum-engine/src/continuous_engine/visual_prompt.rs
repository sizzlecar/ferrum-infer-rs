//! Keep original image pad IDs in decoder history. The embedding replacement
//! and the compressed three-axis coordinates belong to this request alone.
use super::EngineInner;
use ferrum_execution::{
    causal_vision::{CausalVisionEncoder, EncodedVisionImage},
    CausalInputSchema, CausalInputSegment, CausalRequestInputs, CausalTokenInput,
};
use ferrum_models::vnext::{
    qwen35::{VISUAL_REPLACE_MASK_INPUT_ID, VISUAL_ROWS_INPUT_ID},
    qwen4::MROPE_OFFSETS_INPUT_ID,
};
use ferrum_runtime::{HostMemoryAccount, HostMemoryClass, ProgramValueId};
use ferrum_types::{FerrumError, InferenceRequest, PromptMediaKind, Result, TokenId};
use std::sync::Arc;

pub(super) struct PromptInputs {
    host: HostMemoryAccount,
    schema: CausalInputSchema,
    rows: Vec<CausalInputSegment>,
    masks: Vec<CausalInputSegment>,
    offsets: Vec<[i32; 3]>,
    decode_offset: i32,
}

fn invalid(error: impl std::fmt::Display) -> FerrumError {
    FerrumError::request_validation(format!("visual prompt: {error}"))
}

impl PromptInputs {
    pub(super) fn finish(mut self, max_tokens: usize) -> Result<Arc<CausalRequestInputs>> {
        let zero = [0; 3];
        let first_offset = self
            .offsets
            .iter()
            .position(|v| *v != zero)
            .unwrap_or(self.offsets.len());
        if max_tokens < self.offsets.len() {
            return Err(invalid("expanded prompt exceeds admitted context"));
        }
        let mut rotary = Vec::new();
        if first_offset < self.offsets.len()
            || (self.decode_offset != 0 && first_offset < max_tokens)
        {
            let rows = if self.decode_offset == 0 {
                self.offsets.len()
            } else {
                max_tokens
            } - first_offset;
            let mut data = self
                .host
                .allocate_zeroed(
                    HostMemoryClass::InputPreprocess,
                    rows.checked_mul(12)
                        .ok_or_else(|| invalid("position table overflows"))?,
                )
                .map_err(invalid)?;
            let tail = [self.decode_offset; 3];
            for (dst, coordinates) in data.as_mut().chunks_exact_mut(12).zip(
                self.offsets
                    .drain(first_offset..)
                    .chain(std::iter::repeat(tail)),
            ) {
                for (slot, v) in dst.chunks_exact_mut(4).zip(coordinates) {
                    slot.copy_from_slice(&v.to_le_bytes());
                }
            }
            rotary.push(CausalInputSegment::new(first_offset, rows, data.freeze())?);
        }
        let values = [
            (VISUAL_ROWS_INPUT_ID, self.rows),
            (VISUAL_REPLACE_MASK_INPUT_ID, self.masks),
            (MROPE_OFFSETS_INPUT_ID, rotary),
        ]
        .into_iter()
        .map(|(id, segments)| {
            Ok(CausalTokenInput::new(
                ProgramValueId::new(id).map_err(invalid)?,
                segments,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
        Ok(Arc::new(CausalRequestInputs::new(
            &self.host,
            &self.schema,
            max_tokens,
            values,
        )?))
    }

    fn text(&mut self, out: &mut PromptBuilder, token: TokenId) -> Result<()> {
        if out.tokens.len() >= out.maximum {
            return Err(invalid("expanded prompt exceeds the model context"));
        }
        self.offsets
            .push([i32::try_from(out.next - out.tokens.len() as i64).map_err(invalid)?; 3]);
        out.tokens.push(token);
        out.next += 1;
        Ok(())
    }

    fn visual_plane(
        &mut self,
        out: &mut PromptBuilder,
        image: &EncodedVisionImage,
        frame: usize,
        pad: TokenId,
    ) -> Result<()> {
        let [t, h, w] = image.grid_thw;
        let merge = image.spatial_merge_size;
        if frame >= t || merge == 0 || h % merge != 0 || w % merge != 0 {
            return Err(invalid("invalid visual patch grid"));
        }
        let (h, w) = (h / merge, w / merge);
        let count = h
            .checked_mul(w)
            .filter(|&v| v > 0)
            .ok_or_else(|| invalid("empty visual plane"))?;
        let start = out.tokens.len();
        let end = start
            .checked_add(count)
            .filter(|&n| n <= out.maximum)
            .ok_or_else(|| invalid("expanded visual exceeds the model context"))?;
        let total = t
            .checked_mul(count)
            .ok_or_else(|| invalid("merged visual row count overflows"))?;
        if image.rows.tensor().dimensions().first().copied() != Some(total as u64)
            || image.rows.bytes().len() % t != 0
        {
            return Err(invalid(
                "visual merger rows differ from the placeholder grid",
            ));
        }
        let stride = image.rows.bytes().len() / t;
        let mut rows = self
            .host
            .allocate_zeroed(HostMemoryClass::InputPreprocess, stride)
            .map_err(invalid)?;
        rows.as_mut()
            .copy_from_slice(&image.rows.bytes().bytes()[frame * stride..(frame + 1) * stride]);
        let mut mask = self
            .host
            .allocate_zeroed(HostMemoryClass::InputPreprocess, count)
            .map_err(invalid)?;
        mask.as_mut().fill(1);
        self.rows
            .push(CausalInputSegment::new(start, count, rows.freeze())?);
        self.masks
            .push(CausalInputSegment::new(start, count, mask.freeze())?);
        for y in 0..h {
            for x in 0..w {
                let base = out.next - self.offsets.len() as i64;
                self.offsets.push([
                    i32::try_from(base).map_err(invalid)?,
                    i32::try_from(base + y as i64).map_err(invalid)?,
                    i32::try_from(base + x as i64).map_err(invalid)?,
                ]);
            }
        }
        out.tokens.resize(end, pad);
        out.next += h.max(w) as i64;
        Ok(())
    }
}

struct PromptBuilder {
    tokens: Vec<TokenId>,
    next: i64,
    maximum: usize,
}

pub(super) async fn prepare(
    inner: &Arc<EngineInner>,
    request: &InferenceRequest,
    tokens: Vec<TokenId>,
) -> Result<(Vec<TokenId>, Option<PromptInputs>)> {
    if request.prompt_media.is_empty() {
        return Ok((tokens, None));
    }
    if inner.model_executor.vision_encoder().is_none() {
        return Err(invalid("unsupported message content part type: image_url"));
    }
    let inner = Arc::clone(inner);
    let media = request.prompt_media.clone();
    tokio::task::spawn_blocking(move || {
        let encoder = inner
            .model_executor
            .vision_encoder()
            .ok_or_else(|| invalid("visual encoder unavailable"))?;
        let maximum = super::effective_request_context_capacity(
            &inner.config,
            &inner.runtime_config,
            inner.model_executor.kv_capacity(),
        )
        .unwrap_or(inner.model_executor.info().max_sequence_length);
        expand(encoder, &media, tokens, maximum, |text| {
            inner.tokenizer.encode(text, false)
        })
    })
    .await
    .map_err(|error| FerrumError::internal(format!("visual prompt preparation: {error}")))?
}

fn expand(
    encoder: &dyn CausalVisionEncoder,
    media: &[ferrum_types::PromptMedia],
    tokens: Vec<TokenId>,
    maximum: usize,
    tokenize_time: impl Fn(&str) -> Result<Vec<TokenId>>,
) -> Result<(Vec<TokenId>, Option<PromptInputs>)> {
    let ids = encoder.token_ids();
    let mut markers = Vec::new();
    for (i, token) in tokens.iter().enumerate() {
        if token.0 == ids.image || token.0 == ids.video {
            if i == 0
                || tokens[i - 1].0 != ids.start
                || tokens.get(i + 1).map(|t| t.0) != Some(ids.end)
            {
                return Err(invalid(
                    "media placeholder is missing its vision delimiters",
                ));
            }
            markers.push((i, token.0));
        }
    }
    if markers.len() != media.len()
        || markers
            .iter()
            .zip(media)
            .any(|((_, token), part)| match part.kind {
                PromptMediaKind::Image => *token != ids.image,
                PromptMediaKind::Video => *token != ids.video,
            })
    {
        return Err(invalid(
            "media parts differ from the ordered template placeholders",
        ));
    }
    let mut state = PromptInputs {
        host: encoder.host().clone(),
        schema: encoder.schema().clone(),
        rows: vec![],
        masks: vec![],
        offsets: vec![],
        decode_offset: 0,
    };
    let mut parts = markers.into_iter().zip(media).peekable();
    let mut out = PromptBuilder {
        tokens: Vec::with_capacity(tokens.len()),
        maximum,
        next: 0,
    };
    for (i, token) in tokens.into_iter().enumerate() {
        if !parts.peek().is_some_and(|((at, _), _)| *at == i) {
            state.text(&mut out, token)?;
            continue;
        }
        let (_, part) = parts.next().expect("matched visual placeholder");
        match part.kind {
            PromptMediaKind::Image => {
                let image = encoder.encode_image(&part.bytes)?;
                if image.grid_thw[0] != 1 {
                    return Err(invalid("image encoder returned multiple temporal patches"));
                }
                state.visual_plane(&mut out, &image, 0, token)?;
            }
            PromptMediaKind::Video => {
                let video = encoder.encode_video(&part.bytes)?;
                if video.timestamps.is_empty()
                    || video.timestamps.len() != video.embedding.grid_thw[0]
                {
                    return Err(invalid(
                        "timestamp count differs from visual temporal patches",
                    ));
                }
                // Qwen4 replaces just the pad ID, retaining the template's outer boundaries.
                for (frame, seconds) in video.timestamps.into_iter().enumerate() {
                    for id in tokenize_time(&format!("<{seconds:.1} seconds>"))? {
                        state.text(&mut out, id)?;
                    }
                    state.text(&mut out, TokenId(ids.start))?;
                    state.visual_plane(&mut out, &video.embedding, frame, token)?;
                    state.text(&mut out, TokenId(ids.end))?;
                }
            }
        }
    }
    state.decode_offset = i32::try_from(out.next - out.tokens.len() as i64).map_err(invalid)?;
    Ok((out.tokens, Some(state)))
}

#[cfg(test)]
#[path = "visual_prompt_tests.rs"]
mod tests;
