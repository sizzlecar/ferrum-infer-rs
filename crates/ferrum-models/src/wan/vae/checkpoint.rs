use super::{
    topology::{layers, Layer},
    WanVaeDirection,
};
use anyhow::{ensure, Result};
use ferrum_quantization::SafetensorsArchive;
use safetensors::Dtype;

pub(super) struct StoredTensor {
    pub name: String,
    pub shape: Vec<u64>,
    pub time_resampler: bool,
}

fn conv(
    tensors: &mut Vec<StoredTensor>,
    name: &str,
    input: u64,
    output: u64,
    kernel: &[u64],
    time_resampler: bool,
) {
    let mut shape = vec![output, input];
    shape.extend_from_slice(kernel);
    tensors.push(StoredTensor {
        name: format!("{name}.weight"),
        shape,
        time_resampler,
    });
    tensors.push(StoredTensor {
        name: format!("{name}.bias"),
        shape: vec![output],
        time_resampler,
    });
}
fn norm(tensors: &mut Vec<StoredTensor>, name: &str, channels: u64, image: bool) {
    let shape = if image {
        vec![channels, 1, 1]
    } else {
        vec![channels, 1, 1, 1]
    };
    tensors.push(StoredTensor {
        name: format!("{name}.gamma"),
        shape,
        time_resampler: false,
    });
}

pub(super) fn inventory(dir: WanVaeDirection) -> Vec<StoredTensor> {
    use Layer::*;
    let mut tensors = Vec::new();
    for (name, layer) in layers(dir) {
        match layer {
            Causal { input, output, k } => conv(&mut tensors, &name, input, output, &[k; 3], false),
            Residual { input, output } => {
                norm(&mut tensors, &format!("{name}.residual.0"), input, false);
                conv(
                    &mut tensors,
                    &format!("{name}.residual.2"),
                    input,
                    output,
                    &[3; 3],
                    false,
                );
                norm(&mut tensors, &format!("{name}.residual.3"), output, false);
                conv(
                    &mut tensors,
                    &format!("{name}.residual.6"),
                    output,
                    output,
                    &[3; 3],
                    false,
                );
                if input != output {
                    conv(
                        &mut tensors,
                        &format!("{name}.shortcut"),
                        input,
                        output,
                        &[1; 3],
                        false,
                    );
                }
            }
            Attention(c) => {
                norm(&mut tensors, &format!("{name}.norm"), c, true);
                conv(
                    &mut tensors,
                    &format!("{name}.to_qkv"),
                    c,
                    3 * c,
                    &[1; 2],
                    false,
                );
                conv(&mut tensors, &format!("{name}.proj"), c, c, &[1; 2], false);
            }
            Down {
                channels: c,
                temporal,
            }
            | Up {
                channels: c,
                temporal,
            } => {
                let up = matches!(layer, Up { .. });
                conv(
                    &mut tensors,
                    &format!("{name}.resample.1"),
                    c,
                    if up { c / 2 } else { c },
                    &[3; 2],
                    false,
                );
                if temporal {
                    conv(
                        &mut tensors,
                        &format!("{name}.time_conv"),
                        c,
                        if up { 2 * c } else { c },
                        &[3, 1, 1],
                        true,
                    );
                }
            }
            Norm(c) => norm(&mut tensors, &name, c, false),
            Silu | Mean => {}
        }
    }
    tensors
}

/// Checked view of all original encoder, decoder and quantization tensors.
pub struct WanVaeCheckpoint<'a> {
    pub(super) archive: &'a SafetensorsArchive,
}
impl<'a> WanVaeCheckpoint<'a> {
    pub fn new(archive: &'a SafetensorsArchive) -> Result<Self> {
        let tensors = inventory(WanVaeDirection::Encode)
            .into_iter()
            .chain(inventory(WanVaeDirection::Decode));
        ensure!(
            archive.tensor_count() == 194,
            "Wan2.1 VAE expects 194 original tensors, got {}",
            archive.tensor_count()
        );
        for w in tensors {
            let raw = archive.tensor(&w.name)?;
            ensure!(
                raw.dtype() == Dtype::BF16 && raw.shape() == w.shape,
                "Wan2.1 VAE tensor {} has {:?} {:?}, expected BF16 {:?}",
                w.name,
                raw.dtype(),
                raw.shape(),
                w.shape
            );
        }
        Ok(Self { archive })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn accounts_for_original_encoder_decoder_and_quantization_weights() {
        let tensors: Vec<_> = inventory(WanVaeDirection::Encode)
            .into_iter()
            .chain(inventory(WanVaeDirection::Decode))
            .collect();
        let names: std::collections::BTreeSet<_> = tensors.iter().map(|w| &w.name).collect();
        assert_eq!(names.len(), 194);
        assert_eq!(
            tensors
                .iter()
                .map(|w| w.shape.iter().product::<u64>() * 2)
                .sum::<u64>(),
            253785062
        );
        assert_eq!(tensors.iter().filter(|w| w.time_resampler).count(), 8);
    }
}
