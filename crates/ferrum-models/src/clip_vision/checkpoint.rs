use super::{Architecture, H14};
use anyhow::{ensure, Result};
use ferrum_quantization::SafetensorsArchive;
use safetensors::Dtype;

pub(super) const PATCH: &str = "vision_model.embeddings.patch_embedding.weight";
pub(super) const CLASS: &str = "vision_model.embeddings.class_embedding";
pub(super) const POSITION: &str = "vision_model.embeddings.position_embedding.weight";
const POSITION_IDS: &str = "vision_model.embeddings.position_ids";

/// Physical shapes in the original archive. Only tensors contributing to the
/// penultimate hidden state are installed by an execution plan.
pub(super) struct StoredTensor {
    pub name: String,
    pub shape: Vec<u64>,
    pub used: bool,
}
pub(super) fn inventory(a: Architecture) -> Vec<StoredTensor> {
    let h = a.hidden as u64;
    let m = a.inner as u64;
    let p = a.patch as u64;
    let t = a.tokens() as u64;
    let mut result = Vec::new();
    let mut add =
        |name: String, shape: Vec<u64>, used| result.push(StoredTensor { name, shape, used });
    add(PATCH.into(), vec![h, 3, p, p], true);
    add(CLASS.into(), vec![h], true);
    add(POSITION.into(), vec![t, h], true);
    add(POSITION_IDS.into(), vec![1, t], false);
    for (name, used) in [("pre_layrnorm", true), ("post_layernorm", false)] {
        for field in ["weight", "bias"] {
            add(format!("vision_model.{name}.{field}"), vec![h], used);
        }
    }
    add(
        "visual_projection.weight".into(),
        vec![a.projection as u64, h],
        false,
    );
    for layer in 0..a.layers {
        let used = layer + 1 < a.layers;
        let prefix = format!("vision_model.encoder.layers.{layer}");
        for norm in ["layer_norm1", "layer_norm2"] {
            for field in ["weight", "bias"] {
                add(format!("{prefix}.{norm}.{field}"), vec![h], used);
            }
        }
        for (name, k, n) in [
            ("self_attn.q_proj", h, h),
            ("self_attn.k_proj", h, h),
            ("self_attn.v_proj", h, h),
            ("self_attn.out_proj", h, h),
            ("mlp.fc1", h, m),
            ("mlp.fc2", m, h),
        ] {
            add(format!("{prefix}.{name}.weight"), vec![n, k], used);
            add(format!("{prefix}.{name}.bias"), vec![n], used);
        }
    }
    result
}

/// Checked immutable view of the full original checkpoint. Opening checks
/// every dtype and axis, including the final block and pooled projection.
pub struct ClipVisionCheckpoint<'a> {
    pub(super) archive: &'a SafetensorsArchive,
    pub(super) architecture: Architecture,
}
impl<'a> ClipVisionCheckpoint<'a> {
    pub fn new(archive: &'a SafetensorsArchive) -> Result<Self> {
        Self::for_architecture(archive, H14)
    }

    pub(super) fn for_architecture(
        archive: &'a SafetensorsArchive,
        a: Architecture,
    ) -> Result<Self> {
        let expected = inventory(a);
        ensure!(
            archive.tensor_count() == expected.len(),
            "CLIP vision archive contains {} tensors, expected {}",
            archive.tensor_count(),
            expected.len()
        );
        for spec in expected {
            let tensor = archive.tensor(&spec.name)?;
            let dtype = if spec.name == POSITION_IDS {
                Dtype::I64
            } else {
                Dtype::F16
            };
            ensure!(
                tensor.dtype() == dtype && tensor.shape() == spec.shape,
                "CLIP vision tensor {} has {:?} {:?}, expected {:?} {:?}",
                spec.name,
                tensor.dtype(),
                tensor.shape(),
                dtype,
                spec.shape
            );
            if spec.name == POSITION_IDS {
                ensure!(
                    tensor
                        .bytes()
                        .chunks_exact(8)
                        .enumerate()
                        .all(|(i, b)| b == (i as i64).to_le_bytes()),
                    "CLIP vision position_ids must enumerate CLS and spatial tokens in order"
                );
            }
        }
        Ok(Self {
            archive,
            architecture: a,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clip_vision::TEST_ARCH;
    use safetensors::tensor::{serialize_to_file, TensorView};

    #[test]
    fn checks_unused_final_block_and_position_buffer() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("clip.safetensors");
        for bad in [
            "",
            POSITION_IDS,
            "vision_model.encoder.layers.2.mlp.fc2.weight",
        ] {
            let entries = inventory(TEST_ARCH)
                .into_iter()
                .map(|s| {
                    let mut shape: Vec<_> = s.shape.iter().map(|&d| d as usize).collect();
                    let dtype = if s.name == POSITION_IDS {
                        Dtype::I64
                    } else {
                        Dtype::F16
                    };
                    let bytes = if s.name == POSITION_IDS {
                        (0..TEST_ARCH.tokens() as i64)
                            .flat_map(|i| (i + i64::from(bad == POSITION_IDS)).to_le_bytes())
                            .collect()
                    } else {
                        if s.name == bad {
                            shape.reverse();
                        }
                        vec![0; shape.iter().product::<usize>() * 2]
                    };
                    (s.name, shape, dtype, bytes)
                })
                .collect::<Vec<_>>();
            let views = entries.iter().map(|(name, shape, dtype, bytes)| {
                (name, TensorView::new(*dtype, shape.clone(), bytes).unwrap())
            });
            serialize_to_file(views, &None, &file).unwrap();
            let archive =
                SafetensorsArchive::open_single_file(dir.path(), "clip.safetensors").unwrap();
            assert_eq!(
                ClipVisionCheckpoint::for_architecture(&archive, TEST_ARCH).is_ok(),
                bad.is_empty()
            );
        }
    }
}
