//! Host lookup for the sharded Qwen4 N-gram table. Shards retain their
//! checkpoint mappings. Only the rows selected for the current step are read.
use super::config::{invalid, Qwen4DecoderConfig};
use crate::vnext::source::{HostLookupWeight, HostWeightRanges};
use ferrum_execution::{TokenHistoryInput, TokenHistoryRows};
use ferrum_quantization::SafetensorsArchive;
use ferrum_runtime::{ElementType, ProgramValueId};
use ferrum_types::Result;
use float8::F8E4M3;
use half::{bf16, slice::HalfFloatSliceExt};
use safetensors::Dtype;
use std::sync::Arc;

/// One independently scheduled sequence. The caller owns its committed token
/// history, so a cancelled or retried step cannot advance another request.
#[derive(Clone, Copy)]
pub struct PleTokenSegment<'a> {
    pub prior_tokens: &'a [u32],
    pub tokens: &'a [u32],
}

struct Geometry {
    eos_token: u32,
    token_vocab_size: u64,
    order: usize,
    heads_per_order: usize,
    embedding_width: usize,
    parts: usize,
    row_alignment: usize,
}

enum RowFormat {
    Bf16,
    Fp8(Box<[bf16; 256]>),
}

pub struct Qwen4PleEmbedding {
    geometry: Geometry,
    multipliers: Vec<i64>,
    heads: Vec<(i64, usize)>,
    rows_per_shard: usize,
    head_width: usize,
    format: RowFormat,
    shards: Vec<(String, Arc<HostLookupWeight>)>,
}

impl Qwen4PleEmbedding {
    pub fn load(
        archive: &SafetensorsArchive,
        config: &Qwen4DecoderConfig,
        zero_based_layer: usize,
    ) -> Result<Self> {
        if !config.has_ple(zero_based_layer) {
            return Err(invalid(format!("no PLE at layer {zero_based_layer}")));
        }
        let t = &config.text;
        let size = |n| usize::try_from(n).map_err(|_| invalid("PLE dimension exceeds host range"));
        let geometry = Geometry {
            eos_token: t.eos_token_id,
            token_vocab_size: t.vocab_size,
            order: size(t.ngram_size)?,
            heads_per_order: size(t.heads_per_ngram)?,
            embedding_width: size(t.ple_embed_dim)?,
            parts: size(t.split_ngram_parts)?,
            row_alignment: size(t.make_ngram_vocab_size_divisible_by)?,
        };
        let prefix = format!("model.language_model.layers.{zero_based_layer}.ple.ple_embedding");
        Self::bind(archive, &prefix, geometry)
    }

    fn bind(archive: &SafetensorsArchive, prefix: &str, g: Geometry) -> Result<Self> {
        let head_count = g
            .order
            .saturating_sub(1)
            .checked_mul(g.heads_per_order)
            .filter(|n| *n > 0)
            .ok_or_else(|| invalid("invalid PLE hash head count"))?;
        if u64::from(g.eos_token) >= g.token_vocab_size
            || g.parts == 0
            || g.row_alignment == 0
            || g.embedding_width == 0
            || !g.embedding_width.is_multiple_of(head_count)
        {
            return Err(invalid("invalid PLE vocabulary or table dimensions"));
        }
        let head_width = g.embedding_width / head_count;
        let buffer = |name, length| read_i64(archive, &format!("{prefix}.{name}"), length);
        let multipliers = buffer("layer_multipliers", g.order)?;
        let sizes = buffer("ngram_heads_vocab_sizes", head_count)?;
        let offsets = buffer("ngram_heads_offsets", head_count)?;
        let mut row_count = 0usize;
        let mut heads = Vec::with_capacity(head_count);
        for (size, offset) in sizes.into_iter().zip(offsets) {
            let buckets = usize::try_from(size).map_err(|_| invalid("invalid PLE bucket count"))?;
            if buckets == 0 || usize::try_from(offset).ok() != Some(row_count) {
                return Err(invalid(
                    "PLE hash head ranges must be positive and consecutive",
                ));
            }
            heads.push((size, row_count));
            row_count = row_count
                .checked_add(buckets)
                .ok_or_else(|| invalid("PLE row count overflow"))?;
        }
        let padded_rows = row_count
            .checked_next_multiple_of(g.row_alignment)
            .ok_or_else(|| invalid("PLE padded row count overflow"))?;
        let rows_per_shard = padded_rows.div_ceil(g.parts);
        let table = format!("{prefix}.ngram_embedding");
        let dtype = archive.tensor_layout(&format!("{table}.shard_0.weight"))?.0;
        let scale_name = format!("{table}.weight_scale");
        let format = match dtype {
            Dtype::BF16 if !archive.contains(&scale_name) => RowFormat::Bf16,
            Dtype::F8_E4M3 => {
                let scale = read_scale(archive, &scale_name)?;
                RowFormat::Fp8(Box::new(std::array::from_fn(|code| {
                    bf16::from_f32(F8E4M3::from_bits(code as u8).to_f32() * scale)
                })))
            }
            _ => return Err(invalid(format!("unsupported PLE table encoding {dtype:?}"))),
        };
        // Read in checkpoint shard order, independent of file and index ordering.
        let mut shards = Vec::new();
        for part in 0..g.parts {
            let tensor = archive.tensor(&format!("{table}.shard_{part}.weight"))?;
            let start = part
                .checked_mul(rows_per_shard)
                .ok_or_else(|| invalid("PLE shard index overflow"))?;
            let rows = padded_rows.saturating_sub(start).min(rows_per_shard);
            if rows == 0
                || tensor.dtype() != dtype
                || tensor.shape() != [rows as u64, head_width as u64]
            {
                return Err(invalid(format!(
                    "invalid PLE tensor {}",
                    tensor.external_name()
                )));
            }
            shards.push((
                tensor.source_file().to_owned(),
                HostLookupWeight::new(tensor.retained_host_memory().clone()),
            ));
        }
        Ok(Self {
            geometry: g,
            multipliers,
            heads,
            rows_per_shard,
            head_width,
            format,
            shards,
        })
    }

    /// Width of one flattened, dequantized PLE input to the decoder layer.
    pub fn embedding_width(&self) -> usize {
        self.geometry.embedding_width
    }

    /// Gather into contiguous [token, head, channel] order. Validates every
    /// supplied step before writing, including interleaved batch segments.
    pub fn lookup_bf16(&self, batch: &[PleTokenSegment<'_>], output: &mut [bf16]) -> Result<()> {
        let words = output.reinterpret_cast_mut();
        self.lookup_le_bytes(batch, bytemuck::cast_slice_mut(words))?;
        #[cfg(target_endian = "big")]
        for word in words {
            *word = u16::from_le(*word);
        }
        Ok(())
    }

    fn lookup_le_bytes(&self, batch: &[PleTokenSegment<'_>], destination: &mut [u8]) -> Result<()> {
        if !destination.len().is_multiple_of(2) {
            return Err(invalid("PLE destination ends inside a BF16 element"));
        }
        let elements = destination.len() / 2;
        let mut rows = destination.chunks_exact_mut(self.head_width * 2);
        let mut total = 0usize;
        let context_length = self.multipliers.len() - 1;
        for segment in batch {
            let suffix =
                &segment.prior_tokens[segment.prior_tokens.len().saturating_sub(context_length)..];
            if suffix
                .iter()
                .chain(segment.tokens)
                .any(|&id| u64::from(id) >= self.geometry.token_vocab_size)
            {
                return Err(invalid("PLE input token outside vocabulary"));
            }
            total = total
                .checked_add(segment.tokens.len())
                .ok_or_else(|| invalid("PLE batch length overflow"))?;
        }
        if total.checked_mul(self.embedding_width()) != Some(elements) {
            return Err(invalid("PLE output has the wrong batch extent"));
        }
        for segment in batch {
            for (i, &token) in segment.tokens.iter().enumerate() {
                // EOS itself can see the preceding segment. Starting with the
                // following token, every shift beyond that boundary pads with EOS.
                let mut past = segment.tokens[..i]
                    .iter()
                    .rev()
                    .chain(segment.prior_tokens.iter().rev())
                    .copied()
                    .take_while(|&id| id != self.geometry.eos_token);
                let mut mixed = i64::from(token).wrapping_mul(self.multipliers[0]);
                for (multiplier, heads) in self.multipliers[1..]
                    .iter()
                    .zip(self.heads.chunks_exact(self.geometry.heads_per_order))
                {
                    let previous_token = past.next().unwrap_or(self.geometry.eos_token);
                    mixed ^= i64::from(previous_token).wrapping_mul(*multiplier);
                    for &(size, offset) in heads {
                        let id = offset + mixed.rem_euclid(size) as usize;
                        self.read_row_le(id, rows.next().expect("validated PLE output extent"));
                    }
                }
            }
        }
        Ok(())
    }

    fn read_row_le(&self, id: usize, output: &mut [u8]) {
        let shard = self.shards[id / self.rows_per_shard].1.bytes();
        let start = (id % self.rows_per_shard) * self.head_width;
        match &self.format {
            RowFormat::Bf16 => output.copy_from_slice(&shard[start * 2..start * 2 + output.len()]),
            RowFormat::Fp8(values) => {
                for (out, &code) in output
                    .chunks_exact_mut(2)
                    .zip(&shard[start..start + self.head_width])
                {
                    out.copy_from_slice(&values[usize::from(code)].to_le_bytes());
                }
            }
        }
    }
}

/// Bind the exact mapped tables once during family preparation. Every consumer
/// in the compiled program is matched against its token-scaled input shape.
pub fn load_token_history_inputs(
    archive: &SafetensorsArchive,
    config: &Qwen4DecoderConfig,
) -> Result<Vec<TokenHistoryInput>> {
    bind_token_history_inputs(archive, config, &mut HostWeightRanges::default())
}

pub(super) fn bind_token_history_inputs(
    archive: &SafetensorsArchive,
    config: &Qwen4DecoderConfig,
    retained: &mut HostWeightRanges,
) -> Result<Vec<TokenHistoryInput>> {
    (0..config.layers().len())
        .filter(|&layer| config.has_ple(layer))
        .map(|layer| {
            let table = Qwen4PleEmbedding::load(archive, config, layer)?;
            for (file, region) in &table.shards {
                retained.insert(file, region);
            }
            let id = ProgramValueId::new(format!("value.input.qwen4_ple.layer{layer}.rows"))
                .map_err(invalid)?;
            TokenHistoryInput::new(
                id,
                ElementType::Bf16,
                vec![table.embedding_width() as u64],
                Arc::new(table),
            )
        })
        .collect()
}

impl TokenHistoryRows for Qwen4PleEmbedding {
    fn fill_rows(
        &self,
        prior_tokens: &[u32],
        tokens: &[u32],
        destination: &mut [u8],
    ) -> Result<()> {
        self.lookup_le_bytes(
            &[PleTokenSegment {
                prior_tokens,
                tokens,
            }],
            destination,
        )
    }
}

fn read_i64(archive: &SafetensorsArchive, name: &str, length: usize) -> Result<Vec<i64>> {
    let tensor = archive.tensor(name)?;
    if tensor.dtype() != Dtype::I64 || tensor.shape() != [length as u64] {
        return Err(invalid(format!("invalid PLE hash buffer {name}")));
    }
    Ok(tensor
        .bytes()
        .chunks_exact(8)
        .map(|bytes| i64::from_le_bytes(bytes.try_into().expect("eight-byte chunk")))
        .collect())
}

fn read_scale(archive: &SafetensorsArchive, name: &str) -> Result<f32> {
    let scale = archive.tensor(name)?;
    if !scale.shape().is_empty() && scale.shape() != [1] {
        return Err(invalid("PLE FP8 weight scale must be scalar"));
    }
    let value = match (scale.dtype(), scale.bytes()) {
        (Dtype::BF16, &[a, b]) => bf16::from_le_bytes([a, b]),
        (Dtype::F32, &[a, b, c, d]) => bf16::from_f32(f32::from_le_bytes([a, b, c, d])),
        _ => return Err(invalid("invalid PLE FP8 weight scale dtype")),
    };
    if !value.is_finite() || value <= bf16::ZERO {
        return Err(invalid("PLE FP8 weight scale must be finite and positive"));
    }
    Ok(value.to_f32())
}

#[cfg(test)]
mod tests;
