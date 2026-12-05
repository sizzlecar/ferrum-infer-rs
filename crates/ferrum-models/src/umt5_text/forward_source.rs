use super::{Umt5TextInput, Umt5XxlCheckpoint, XXL};
use anyhow::{ensure, Context, Result};
use ferrum_runtime::{
    ElementType, HostMemoryAccount, HostMemoryClass, ManagedHostBytes, VNextError,
    WeightComponentPayload, WeightComponentSource, WeightComponentSpec,
};
use half::f16;
use rayon::prelude::*;
use safetensors::Dtype;

/// A bidirectional encoder only attends to valid keys. Padded query rows
/// cannot influence any valid query and the final text-encoder mask zeros
/// their output. Keep only the original attended prefix in the device graph.
pub struct Umt5EncoderInput {
    embeddings: ManagedHostBytes,
    valid_rows: usize,
    padded_rows: usize,
}

impl Umt5EncoderInput {
    pub fn embeddings(&self) -> &ManagedHostBytes {
        &self.embeddings
    }
    pub fn valid_rows(&self) -> usize {
        self.valid_rows
    }
    pub fn padded_rows(&self) -> usize {
        self.padded_rows
    }

    pub fn padded_hidden(
        &self,
        host: &HostMemoryAccount,
        valid_hidden: &[u8],
    ) -> Result<ManagedHostBytes> {
        let row_bytes = XXL.hidden as usize * 4;
        ensure!(
            valid_hidden.len() == self.embeddings.len(),
            "UMT5 valid hidden extent differs from input"
        );
        let bytes = self
            .padded_rows
            .checked_mul(row_bytes)
            .context("padded hidden size overflow")?;
        let mut padded = host.allocate_zeroed(HostMemoryClass::Output, bytes)?;
        padded.as_mut()[..valid_hidden.len()].copy_from_slice(valid_hidden);
        Ok(padded.freeze())
    }
}

impl Umt5XxlCheckpoint {
    pub fn prepare_input(
        &self,
        input: &Umt5TextInput,
        host: &HostMemoryAccount,
    ) -> Result<Umt5EncoderInput> {
        let mask = &input.attention_mask;
        let ids = &input.token_ids;
        ensure!(
            ids.len() == mask.len(),
            "UMT5 token and mask extents differ"
        );
        let rows = mask.iter().take_while(|&&m| m == 1).count();
        ensure!(
            rows > 0
                && mask[rows..].iter().all(|&m| m == 0)
                && ids[rows..].iter().all(|&id| id == 0)
                && ids[rows - 1] == 1
                && ids[..rows - 1]
                    .iter()
                    .all(|&id| id > 1 && u64::from(id) < XXL.vocabulary),
            "UMT5 requires valid tokens and EOS followed by masked right padding"
        );
        let source = self.archive.tensor("shared.weight")?;
        let width = XXL.hidden as usize;
        let bytes = rows
            .checked_mul(width * 4)
            .context("UMT5 embedding size overflow")?;
        let mut out = host.allocate_zeroed(HostMemoryClass::InputPreprocess, bytes)?;
        for (&id, row) in ids.iter().zip(out.as_mut().chunks_exact_mut(width * 4)) {
            let start = id as usize * width * 2;
            widen_f16(&source.bytes()[start..start + width * 2], row);
        }
        Ok(Umt5EncoderInput {
            embeddings: out.freeze(),
            valid_rows: rows,
            padded_rows: ids.len(),
        })
    }
}

fn widen_f16(input: &[u8], output: &mut [u8]) {
    for (src, dst) in input.chunks_exact(2).zip(output.chunks_exact_mut(4)) {
        dst.copy_from_slice(&f16::from_le_bytes([src[0], src[1]]).to_f32().to_le_bytes());
    }
}

/// Signed key minus query distance. Bins 0..7 and 16..23 are exact;
/// longer distances use the logarithmic mesh-transformer buckets up to 128.
fn relative_bucket(key_minus_query: i64) -> usize {
    let sign = if key_minus_query > 0 { 16 } else { 0 };
    let distance = key_minus_query.unsigned_abs();
    let bucket = if distance < 8 {
        distance as usize
    } else {
        (8 + ((distance as f32 / 8.).ln() / 16_f32.ln() * 8.) as usize).min(15)
    };
    sign + bucket
}

/// Freeze the original CPU scaling expression into 256 entries. Both storage
/// policies use these exact words, including signed zeros and subnormals.
fn scaled_table(factor: f32) -> [[u8; 4]; 256] {
    std::array::from_fn(|code| {
        (float8::F8E4M3::from_bits(code as u8).to_f32() * factor).to_le_bytes()
    })
}

/// Installation asks for one weight at a time. Only that weight's decoded
/// representation is retained by its accounted host owner during transfer.
pub(super) struct LayerSource<'a> {
    pub components: &'a [WeightComponentSpec],
    pub checkpoint: &'a Umt5XxlCheckpoint,
    pub host: &'a HostMemoryAccount,
    pub rows: usize,
}

impl WeightComponentSource for LayerSource<'_> {
    fn component<'a>(
        &'a self,
        spec: &WeightComponentSpec,
    ) -> Result<WeightComponentPayload<'a>, VNextError> {
        self.load(spec)
            .map_err(|e| VNextError::InvalidExecutionPlan {
                reason: format!("UMT5 source: {e:#}"),
            })
    }
}
impl LayerSource<'_> {
    fn load<'a>(&'a self, spec: &WeightComponentSpec) -> Result<WeightComponentPayload<'a>> {
        ensure!(
            self.components.contains(spec),
            "weight does not belong to this prepared UMT5 layer"
        );
        let names = &spec.external_names;
        let source = self
            .checkpoint
            .archive
            .tensor(names.first().context("missing source name")?)?;
        if spec.physical_element_type() == ElementType::U8 {
            ensure!(
                names.len() == 1
                    && names[0].ends_with(".weight")
                    && source.dtype() == Dtype::F8_E4M3
                    && source.shape().len() == 2
                    && spec.dimensions == source.shape(),
                "invalid compact UMT5 matrix"
            );
            return Ok(WeightComponentPayload::new(
                spec,
                &names[0],
                source.source_file(),
                source.shape().to_vec(),
                ElementType::U8,
                source.bytes(),
            )?
            .with_retained_host_memory(source.retained_host_memory().clone())?);
        }
        ensure!(
            spec.physical_element_type() == ElementType::F32,
            "UMT5 execution requires F32 components"
        );
        let mut bytes = self.host.allocate_zeroed(
            HostMemoryClass::WeightBacking,
            usize::try_from(spec.physical_bytes()?)?,
        )?;
        let mut sources = vec![source.source_file().to_owned()];
        match &names[..] {
            [matrix, scale] => {
                ensure!(
                    source.dtype() == Dtype::F8_E4M3
                        && spec.dimensions == source.shape()
                        && matrix.strip_suffix(".weight") == scale.strip_suffix(".scale_weight")
                        && scale.ends_with(".scale_weight"),
                    "invalid scaled UMT5 projection"
                );
                let scalar = self.checkpoint.archive.tensor(scale)?;
                ensure!(
                    scalar.dtype() == Dtype::F32 && scalar.shape().is_empty(),
                    "invalid UMT5 scalar"
                );
                let factor = f32::from_le_bytes(scalar.bytes().try_into()?);
                sources.push(scalar.source_file().to_owned());
                let table = scaled_table(factor);
                // Assign disjoint contiguous regions of the accounted output
                // to workers. Each source byte still uses its exact scaled F32.
                const CODES_PER_CHUNK: usize = 64 * 1024;
                bytes
                    .as_mut()
                    .par_chunks_mut(CODES_PER_CHUNK * 4)
                    .zip(source.bytes().par_chunks(CODES_PER_CHUNK))
                    .for_each(|(output, codes)| {
                        for (dst, &code) in output.chunks_exact_mut(4).zip(codes) {
                            dst.copy_from_slice(&table[code as usize]);
                        }
                    });
            }
            [scale] if scale.ends_with(".scale_weight") => {
                ensure!(
                    source.dtype() == Dtype::F32
                        && source.shape().is_empty()
                        && spec.dimensions == [256],
                    "invalid compact UMT5 scale"
                );
                let table = scaled_table(f32::from_le_bytes(source.bytes().try_into()?));
                bytes.as_mut().copy_from_slice(table.as_flattened());
            }
            [table] if table.ends_with(".relative_attention_bias.weight") => {
                let heads = XXL.heads as usize;
                let rows = u64::try_from(self.rows)?;
                let distances = rows
                    .checked_mul(2)
                    .and_then(|n| n.checked_sub(1))
                    .context("relative bias size overflow")?;
                ensure!(
                    source.dtype() == Dtype::F16
                        && source.shape() == [32, XXL.heads]
                        && spec.dimensions == [distances, XXL.heads],
                    "invalid UMT5 relative bias extent"
                );
                for (index, dst) in bytes.as_mut().chunks_exact_mut(heads * 4).enumerate() {
                    let bucket = relative_bucket(index as i64 - (self.rows - 1) as i64);
                    let start = bucket * heads * 2;
                    widen_f16(&source.bytes()[start..start + heads * 2], dst);
                }
            }
            [_] => {
                ensure!(
                    source.dtype() == Dtype::F16 && spec.dimensions == source.shape(),
                    "invalid UMT5 F16 dense source"
                );
                widen_f16(source.bytes(), bytes.as_mut());
            }
            _ => anyhow::bail!("unexpected source list for UMT5 component"),
        }
        Ok(WeightComponentPayload::from_managed_host(
            spec,
            names.clone(),
            sources,
            spec.dimensions.clone(),
            ElementType::F32,
            bytes.freeze(),
        )?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn signed_relative_buckets_match_bidirectional_logarithmic_edges() {
        for (d, bucket) in [
            (0, 0),
            (1, 17),
            (-1, 1),
            (7, 23),
            (8, 24),
            (11, 24),
            (12, 25),
            (16, 26),
            (32, 28),
            (64, 30),
            (91, 31),
            (128, 31),
            (-1000, 15),
        ] {
            assert_eq!(relative_bucket(d), bucket, "distance {d}");
        }
    }
}
