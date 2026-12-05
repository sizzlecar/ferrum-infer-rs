use super::{BLOCKS, INNER, WIDTH};
use anyhow::{ensure, Context, Result};
use ferrum_quantization::comfy_convrot::{ComfyCanonicalWeightSource, ComfyQuantizationMetadata};
use ferrum_quantization::SafetensorsArchive;
use safetensors::Dtype;
use std::sync::Arc;

/// The full original checkpoint, shared by the individual layer plans. The
/// canonical source exposes the archive's original bytes and per-row scales.
pub struct WanAnimate2Checkpoint {
    source: ComfyCanonicalWeightSource,
}
impl WanAnimate2Checkpoint {
    pub fn new(archive: Arc<SafetensorsArchive>) -> Result<Self> {
        let mut expected = 0;
        let mut check = |name: &str, dtype: Dtype, shape: &[u64]| -> Result<()> {
            let tensor = archive
                .tensor(name)
                .with_context(|| format!("missing Wan tensor {name}"))?;
            ensure!(
                tensor.dtype() == dtype && tensor.shape() == shape,
                "Wan tensor {name} has {:?} {:?}, expected {dtype:?} {shape:?}",
                tensor.dtype(),
                tensor.shape()
            );
            expected += 1;
            Ok(())
        };
        let d = WIDTH;
        for (module, shape) in [
            ("patch_embedding", vec![d, 36, 1, 2, 2]),
            ("text_embedding.0", vec![d, 4096]),
            ("text_embedding.2", vec![d, d]),
            ("time_embedding.0", vec![d, 256]),
            ("time_embedding.2", vec![d, d]),
            ("time_projection.1", vec![6 * d, d]),
            ("img_emb.proj.0", vec![1280]),
            ("img_emb.proj.1", vec![1280, 1280]),
            ("img_emb.proj.3", vec![d, 1280]),
            ("img_emb.proj.4", vec![d]),
            ("head.head", vec![64, d]),
        ] {
            check(&format!("{module}.weight"), Dtype::BF16, &shape)?;
            check(&format!("{module}.bias"), Dtype::BF16, &shape[..1])?;
        }
        check("head.modulation", Dtype::BF16, &[1, 2, d])?;
        let source = ComfyCanonicalWeightSource::from_shared_archive(archive.clone())?;
        for layer in 0..BLOCKS {
            let block = format!("blocks.{layer}");
            check(&format!("{block}.modulation"), Dtype::BF16, &[1, 6, d])?;
            for name in [
                "norm3.weight",
                "norm3.bias",
                "self_attn.norm_q.weight",
                "self_attn.norm_k.weight",
                "cross_attn.norm_q.weight",
                "cross_attn.norm_k.weight",
                "cross_attn.norm_k_img.weight",
            ] {
                check(&format!("{block}.{name}"), Dtype::BF16, &[d])?;
            }
            for (name, k, n) in [
                ("self_attn.q", d, d),
                ("self_attn.k", d, d),
                ("self_attn.v", d, d),
                ("self_attn.o", d, d),
                ("cross_attn.q", d, d),
                ("cross_attn.k", d, d),
                ("cross_attn.v", d, d),
                ("cross_attn.o", d, d),
                ("cross_attn.k_img", d, d),
                ("cross_attn.v_img", d, d),
                ("ffn.0", d, INNER),
                ("ffn.2", INNER, d),
            ] {
                let module = format!("{block}.{name}");
                check(&format!("{module}.weight"), Dtype::I8, &[n, k])?;
                check(&format!("{module}.bias"), Dtype::BF16, &[n])?;
                check(&format!("{module}.weight_scale"), Dtype::F32, &[n, 1])?;
                // Parsed by the canonical source, independently of JSON formatting.
                ensure!(
                    matches!(
                        source.modules().get(&module),
                        Some(ComfyQuantizationMetadata::Int8Tensorwise {
                            convrot: true,
                            convrot_groupsize: 256
                        })
                    ),
                    "Wan {module} must be per-output INT8 with regular H256 ConvRot"
                );
            }
        }
        ensure!(
            archive.tensor_names().len() == expected + source.modules().len()
                && source.modules().len() == BLOCKS * 12,
            "unexpected tensors or quantized modules in Wan Animate-2 checkpoint"
        );
        Ok(Self { source })
    }

    pub fn weight_source(&self) -> &ComfyCanonicalWeightSource {
        &self.source
    }
}
