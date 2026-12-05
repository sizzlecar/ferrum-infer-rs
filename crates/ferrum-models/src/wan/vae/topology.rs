use super::WanVaeDirection;

/// Exact layer order of the original Wan2.1 encoder and decoder. The spatial
/// and temporal resamplers have distinct parameters and first-frame behavior.
#[derive(Clone, Copy)]
pub(super) enum Layer {
    Causal { input: u64, output: u64, k: u64 },
    Residual { input: u64, output: u64 },
    Attention(u64),
    Down { channels: u64, temporal: bool },
    Up { channels: u64, temporal: bool },
    Norm(u64),
    Silu,
    Mean,
}

pub(super) fn layers(dir: WanVaeDirection) -> Vec<(String, Layer)> {
    use Layer::*;
    let mut result = Vec::new();
    let mut add = |n: &str, layer| result.push((n.to_owned(), layer));
    match dir {
        WanVaeDirection::Encode => {
            add(
                "encoder.conv1",
                Causal {
                    input: 3,
                    output: 96,
                    k: 3,
                },
            );
            let mut index = 0;
            let mut input = 96;
            for (stage, output) in [96, 192, 384, 384].into_iter().enumerate() {
                for _ in 0..2 {
                    add(
                        &format!("encoder.downsamples.{index}"),
                        Residual { input, output },
                    );
                    input = output;
                    index += 1;
                }
                if stage < 3 {
                    add(
                        &format!("encoder.downsamples.{index}"),
                        Down {
                            channels: output,
                            temporal: stage != 0,
                        },
                    );
                    index += 1;
                }
            }
            add(
                "encoder.middle.0",
                Residual {
                    input: 384,
                    output: 384,
                },
            );
            add("encoder.middle.1", Attention(384));
            add(
                "encoder.middle.2",
                Residual {
                    input: 384,
                    output: 384,
                },
            );
            add("encoder.head.0", Norm(384));
            add("encoder.head.1", Silu);
            add(
                "encoder.head.2",
                Causal {
                    input: 384,
                    output: 32,
                    k: 3,
                },
            );
            add(
                "conv1",
                Causal {
                    input: 32,
                    output: 32,
                    k: 1,
                },
            );
            add("posterior_mean", Mean);
        }
        WanVaeDirection::Decode => {
            add(
                "conv2",
                Causal {
                    input: 16,
                    output: 16,
                    k: 1,
                },
            );
            add(
                "decoder.conv1",
                Causal {
                    input: 16,
                    output: 384,
                    k: 3,
                },
            );
            add(
                "decoder.middle.0",
                Residual {
                    input: 384,
                    output: 384,
                },
            );
            add("decoder.middle.1", Attention(384));
            add(
                "decoder.middle.2",
                Residual {
                    input: 384,
                    output: 384,
                },
            );
            let mut index = 0;
            let mut input = 384;
            for (stage, output) in [384, 384, 192, 96].into_iter().enumerate() {
                for _ in 0..3 {
                    add(
                        &format!("decoder.upsamples.{index}"),
                        Residual { input, output },
                    );
                    input = output;
                    index += 1;
                }
                if stage < 3 {
                    add(
                        &format!("decoder.upsamples.{index}"),
                        Up {
                            channels: output,
                            temporal: stage < 2,
                        },
                    );
                    input = output / 2;
                    index += 1;
                }
            }
            add("decoder.head.0", Norm(96));
            add("decoder.head.1", Silu);
            add(
                "decoder.head.2",
                Causal {
                    input: 96,
                    output: 3,
                    k: 3,
                },
            );
        }
    }
    result
}
