//! UMT5-XXL encoder inputs from a Comfy tensorwise-scaled FP8 archive.

use anyhow::{ensure, Result};
use ferrum_quantization::SafetensorsArchive;
use safetensors::Dtype;
use std::sync::Arc;

mod tokenizer;
pub use tokenizer::{Umt5TextInput, Umt5Tokenizer};
mod forward_source;
pub use forward_source::Umt5EncoderInput;
mod forward;
pub use forward::{Umt5LayerPlan, Umt5WeightStorage};

const XXL: EncoderShape = EncoderShape {
    layers: 24,
    vocabulary: 256384,
    hidden: 4096,
    feed_forward: 10240,
    heads: 64,
    relative_buckets: 32,
};

struct EncoderShape {
    layers: usize,
    vocabulary: u64,
    hidden: u64,
    feed_forward: u64,
    heads: u64,
    relative_buckets: u64,
}

/// Validated CPU-side source. Weight payloads stay in their original mmap
/// representation, including each projection's independent dequantization scale.
pub struct Umt5XxlCheckpoint {
    archive: SafetensorsArchive,
    tokenizer: Arc<Umt5Tokenizer>,
}

impl Umt5XxlCheckpoint {
    pub fn from_archive(archive: SafetensorsArchive) -> Result<Self> {
        validate_weights(&archive, &XXL)?;
        let model = archive.tensor("spiece_model")?;
        ensure!(
            model.dtype() == Dtype::U8 && matches!(model.shape(), [n] if *n > 0),
            "spiece_model must be a nonempty U8 vector"
        );
        let tokenizer = Arc::new(Umt5Tokenizer::from_model(model.bytes())?);
        Ok(Self { archive, tokenizer })
    }

    /// Keep the validated tokenizer and index. Scoped archives map the original
    /// open files for the lifetime of this encoder pass and any retained DMA.
    pub fn materialization_view(self: &Arc<Self>) -> Result<Arc<Self>> {
        Ok(match self.archive.materialization_view()? {
            Some(archive) => Arc::new(Self {
                archive,
                tokenizer: Arc::clone(&self.tokenizer),
            }),
            None => Arc::clone(self),
        })
    }

    pub fn archive(&self) -> &SafetensorsArchive {
        &self.archive
    }

    pub fn tokenizer(&self) -> &Umt5Tokenizer {
        &self.tokenizer
    }
}

fn validate_weights(archive: &SafetensorsArchive, shape: &EncoderShape) -> Result<()> {
    let check = |name: &str, dtype: Dtype, dims: &[u64]| -> Result<()> {
        let layout = archive.tensor_layout(name)?;
        ensure!(
            layout == (dtype, dims),
            "UMT5 tensor {name} has {layout:?}, expected {dtype:?} {dims:?}"
        );
        Ok(())
    };
    // A zero-length marker is legal safetensors metadata. It has no mappable
    // weight payload. The archive parser has already validated its byte extent.
    check("scaled_fp8", Dtype::F8_E4M3, &[0])?;
    check(
        "shared.weight",
        Dtype::F16,
        &[shape.vocabulary, shape.hidden],
    )?;
    check(
        "encoder.final_layer_norm.weight",
        Dtype::F16,
        &[shape.hidden],
    )?;
    for layer in 0..shape.layers {
        let block = format!("encoder.block.{layer}");
        let self_attention = format!("{block}.layer.0.SelfAttention");
        let ffn = format!("{block}.layer.1.DenseReluDense");
        check(
            &format!("{self_attention}.relative_attention_bias.weight"),
            Dtype::F16,
            &[shape.relative_buckets, shape.heads],
        )?;
        for sublayer in [0, 1] {
            check(
                &format!("{block}.layer.{sublayer}.layer_norm.weight"),
                Dtype::F16,
                &[shape.hidden],
            )?;
        }
        for (module, projection, output, input) in [
            (&self_attention, "q", shape.hidden, shape.hidden),
            (&self_attention, "k", shape.hidden, shape.hidden),
            (&self_attention, "v", shape.hidden, shape.hidden),
            (&self_attention, "o", shape.hidden, shape.hidden),
            (&ffn, "wi_0", shape.feed_forward, shape.hidden),
            (&ffn, "wi_1", shape.feed_forward, shape.hidden),
            (&ffn, "wo", shape.hidden, shape.feed_forward),
        ] {
            check(
                &format!("{module}.{projection}.weight"),
                Dtype::F8_E4M3,
                &[output, input],
            )?;
            let name = format!("{module}.{projection}.scale_weight");
            check(&name, Dtype::F32, &[])?;
            let scale = f32::from_le_bytes(archive.tensor(&name)?.bytes().try_into()?);
            ensure!(
                scale.is_finite() && scale > 0.0,
                "UMT5 {name} must be finite and positive"
            );
        }
    }
    // Four common tensors and each layer's seven weight/scale pairs, two
    // layer norms and relative attention bias exhaust the supported archive.
    ensure!(
        archive.tensor_count() == 4 + shape.layers * 17,
        "unexpected tensor inventory in UMT5 encoder"
    );
    Ok(())
}

#[cfg(test)]
mod tests;
