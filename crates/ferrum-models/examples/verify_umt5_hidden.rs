//! Verify a real UMT5 encoder against a frozen ComfyUI text fixture.
#[path = "verify_umt5_hidden/execution.rs"]
mod execution;
#[path = "support/retained_failure.rs"]
mod retained_failure;
use std::path::Path;

use anyhow::{ensure, Context, Result};
use ferrum_models::umt5_text::{Umt5WeightStorage, Umt5XxlCheckpoint};
use ferrum_quantization::SafetensorsArchive;
use ferrum_runtime::{HostMemoryAccount, HostMemoryClassLimits, HostMemoryLimits};
use retained_failure::Failure;
use safetensors::Dtype;
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};

impl From<anyhow::Error> for Failure {
    fn from(error: anyhow::Error) -> Self {
        Self::retain("UMT5", error, ())
    }
}
#[derive(Deserialize)]
struct Reference {
    prompt: String,
    token_ids: Vec<u32>,
    attention_mask: Vec<u8>,
    valid_text_tokens: usize,
}

fn archive(path: &str) -> Result<SafetensorsArchive> {
    let file = Path::new(path);
    Ok(SafetensorsArchive::open_single_file(
        file.parent().context("missing directory")?,
        file.file_name()
            .and_then(|s| s.to_str())
            .context("invalid filename")?,
    )?)
}
fn main() {
    if let Err(error) = verify() {
        eprintln!("{}: {}", error.stage, error.message);
        // Native errors may carry a submitted session or completion fence.
        std::mem::forget(error.owner);
        std::process::exit(1);
    }
}
fn verify() -> Result<(), Failure> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [checkpoint, metadata, hidden, options @ ..] = args.as_slice() else {
        return Err(anyhow::anyhow!("usage: verify_umt5_hidden CHECKPOINT REFERENCE.json HIDDEN.safetensors [--upload-window-mib MIB] [--weight-storage expanded-f32|compact-fp8]").into());
    };
    let mut upload_mib = 8u64;
    let mut storage = Umt5WeightStorage::default();
    for option in options.chunks(2) {
        match option {
            [flag, value] if flag == "--upload-window-mib" => {
                upload_mib = value.parse().context("invalid upload window MiB")?
            }
            [flag, value] if flag == "--weight-storage" => {
                storage = match value.as_str() {
                    "expanded-f32" => Umt5WeightStorage::ExpandedF32,
                    "compact-fp8" => Umt5WeightStorage::CompactFp8,
                    _ => return Err(anyhow::anyhow!("unknown UMT5 storage {value}").into()),
                }
            }
            _ => return Err(anyhow::anyhow!("invalid option {option:?}").into()),
        }
    }
    let upload_bytes = upload_mib
        .checked_mul(1 << 20)
        .context("upload window overflows bytes")?;
    let static_policy = ferrum_runtime::StaticInitializationPolicy::new(upload_bytes, 64)
        .context("upload policy")?;
    let reference: Reference =
        serde_json::from_reader(std::fs::File::open(metadata).context("open reference metadata")?)
            .context("decode reference metadata")?;
    let source = Umt5XxlCheckpoint::from_archive(archive(checkpoint)?)?;
    let tokens = source.tokenizer().encode_text(&reference.prompt)?;
    if tokens.token_ids != reference.token_ids
        || tokens.attention_mask != reference.attention_mask
        || reference.valid_text_tokens != tokens.attention_mask.iter().filter(|&&m| m == 1).count()
    {
        return Err(anyhow::anyhow!("reference token IDs, mask or valid prefix differ").into());
    }
    let expected_archive = archive(hidden)?;
    let expected = expected_archive
        .tensor("last_hidden_state")
        .context("reference hidden state")?;
    let rows = tokens.token_ids.len();
    if expected.dtype() != Dtype::F32 || expected.shape() != [1, rows as u64, 4096] {
        return Err(anyhow::anyhow!("reference must be F32[1,{rows},4096]").into());
    }
    let host_bytes = 1 << 30;
    let host = HostMemoryAccount::new(
        HostMemoryLimits::new(
            host_bytes,
            HostMemoryClassLimits {
                input_preprocess_bytes: host_bytes,
                transfer_staging_bytes: host_bytes,
                output_bytes: host_bytes,
                weight_backing_bytes: host_bytes,
            },
        )
        .context("host capacity")?,
    );
    let runner = execution::Runner::new(static_policy)?;
    let started = std::time::Instant::now();
    let actual = source.forward_layers_with_weight_storage(
        &tokens,
        &host,
        storage,
        |layer, plan, input| runner.run_layer(layer, plan, &source, &host, input),
    )?;
    let forward_ms = started.elapsed().as_secs_f64() * 1e3;
    let metrics = compare(
        actual.bytes(),
        expected.bytes(),
        &tokens.attention_mask,
        4096,
    )?;
    let hidden_sha256 = format!("{:x}", Sha256::digest(actual.bytes()));
    drop(actual);
    let remaining = host.usage().context("host retirement")?.committed_bytes();
    println!(
        "{}",
        json!({"prompt":reference.prompt,"forward_ms": forward_ms, "weight_storage":storage, "hidden_sha256":hidden_sha256, "upload_window_bytes": upload_bytes, "layers":24,"rows":rows,"valid_tokens":reference.valid_text_tokens,
        "token_differences":0,"mask_differences":0,"cosine":metrics.cosine,"relative_l2":metrics.relative_l2,"max_abs":metrics.max_abs,
        "nonzero_masked":metrics.nonzero_masked,"host_bytes_after_close":remaining,"device_budget":execution::DEVICE_BYTES})
    );
    if metrics.cosine < 0.999
        || metrics.relative_l2 > 0.015
        || metrics.nonzero_masked != 0
        || remaining != 0
    {
        return Err(
            anyhow::anyhow!("UMT5 hidden state or retirement outside frozen thresholds").into(),
        );
    }
    Ok(())
}

struct Metrics {
    cosine: f64,
    relative_l2: f64,
    max_abs: f64,
    nonzero_masked: usize,
}
fn compare(actual: &[u8], expected: &[u8], mask: &[u8], width: usize) -> Result<Metrics> {
    let floats = |b: &[u8]| f32::from_le_bytes(b.try_into().expect("four bytes")) as f64;
    ensure!(
        actual.len() == expected.len()
            && actual.len()
                == mask
                    .len()
                    .checked_mul(width)
                    .and_then(|n| n.checked_mul(4))
                    .context("hidden extent overflow")?,
        "hidden state extents differ"
    );
    let mut dot = 0.;
    let mut aa = 0.;
    let mut bb = 0.;
    let mut diff = 0.;
    let mut max_abs = 0_f64;
    let mut nonzero_masked = 0;
    for (index, (a, b)) in actual
        .chunks_exact(4)
        .zip(expected.chunks_exact(4))
        .enumerate()
    {
        let a = floats(a);
        let b = floats(b);
        ensure!(
            a.is_finite() && b.is_finite(),
            "nonfinite hidden value at {index}"
        );
        if mask[index / width] == 0 {
            ensure!(b == 0., "reference masked tail is nonzero");
            nonzero_masked += usize::from(a != 0.);
        } else {
            dot += a * b;
            aa += a * a;
            bb += b * b;
            diff += (a - b) * (a - b);
            max_abs = max_abs.max((a - b).abs());
        }
    }
    ensure!(aa > 0. && bb > 0., "undefined cosine");
    Ok(Metrics {
        cosine: dot / (aa * bb).sqrt(),
        relative_l2: (diff / bb).sqrt(),
        max_abs,
        nonzero_masked,
    })
}
