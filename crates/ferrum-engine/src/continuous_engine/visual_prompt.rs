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

    fn append_image(
        &mut self,
        image: EncodedVisionImage,
        pad: TokenId,
        prompt: &mut Vec<TokenId>,
        next: &mut i64,
        maximum: usize,
    ) -> Result<()> {
        let [t, h, w] = image.grid_thw;
        let merge = image.spatial_merge_size;
        if merge == 0 || h % merge != 0 || w % merge != 0 {
            return Err(invalid("invalid spatial merge grid"));
        }
        let (h, w) = (h / merge, w / merge);
        let count = t
            .checked_mul(h)
            .and_then(|n| n.checked_mul(w))
            .filter(|&n| n > 0)
            .ok_or_else(|| invalid("invalid merged grid extent"))?;
        let start = prompt.len();
        let end = start
            .checked_add(count)
            .filter(|&n| n <= maximum)
            .ok_or_else(|| invalid("expanded image exceeds the model context"))?;
        if image.rows.tensor().dimensions().first().copied() != Some(count as u64) {
            return Err(invalid(
                "visual merger rows differ from the placeholder grid",
            ));
        }
        let mut rows = self
            .host
            .allocate_zeroed(HostMemoryClass::InputPreprocess, image.rows.bytes().len())
            .map_err(invalid)?;
        rows.as_mut().copy_from_slice(image.rows.bytes().bytes());
        let mut mask = self
            .host
            .allocate_zeroed(HostMemoryClass::InputPreprocess, count)
            .map_err(invalid)?;
        mask.as_mut().fill(1);
        self.rows
            .push(CausalInputSegment::new(start, count, rows.freeze())?);
        self.masks
            .push(CausalInputSegment::new(start, count, mask.freeze())?);
        for frame in 0..t {
            for y in 0..h {
                for x in 0..w {
                    let base = *next - self.offsets.len() as i64;
                    self.offsets.push([
                        i32::try_from(base + frame as i64).map_err(invalid)?,
                        i32::try_from(base + y as i64).map_err(invalid)?,
                        i32::try_from(base + x as i64).map_err(invalid)?,
                    ]);
                }
            }
        }
        prompt.resize(end, pad);
        *next += t.max(h).max(w) as i64;
        Ok(())
    }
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
        expand(encoder, &media, tokens, maximum)
    })
    .await
    .map_err(|error| FerrumError::internal(format!("visual prompt preparation: {error}")))?
}

fn expand(
    encoder: &dyn CausalVisionEncoder,
    media: &[ferrum_types::PromptMedia],
    tokens: Vec<TokenId>,
    maximum: usize,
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
    if media.iter().any(|part| part.kind == PromptMediaKind::Video) {
        return Err(invalid("unsupported message content part type: video_url"));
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
    let mut prompt = Vec::with_capacity(tokens.len());
    let mut next = 0i64;
    for (i, token) in tokens.into_iter().enumerate() {
        if parts.peek().is_some_and(|((at, _), _)| *at == i) {
            let (_, part) = parts.next().expect("matched image placeholder");
            state.append_image(
                encoder.encode_image(&part.bytes)?,
                token,
                &mut prompt,
                &mut next,
                maximum,
            )?;
        } else {
            if prompt.len() >= maximum {
                return Err(invalid("expanded prompt exceeds the model context"));
            }
            state
                .offsets
                .push([i32::try_from(next - prompt.len() as i64).map_err(invalid)?; 3]);
            prompt.push(token);
            next += 1;
        }
    }
    state.decode_offset = i32::try_from(next - prompt.len() as i64).map_err(invalid)?;
    Ok((prompt, Some(state)))
}

#[cfg(test)]
#[path = "visual_prompt_tests.rs"]
mod tests;
