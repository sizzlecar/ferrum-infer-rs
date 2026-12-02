//! Inspect the original Animate-2 diffusion transformer archive.
use anyhow::{ensure, Context, Result};
use ferrum_models::wan::animate2::{WanAnimate2Checkpoint, BLOCKS, HEADS, HEAD_DIM, WIDTH};
use ferrum_quantization::SafetensorsArchive;
use std::{path::Path, sync::Arc};

fn open(path: &Path) -> Result<SafetensorsArchive> {
    let path = path.canonicalize()?;
    Ok(SafetensorsArchive::open_single_file(
        path.parent().context("missing archive directory")?,
        path.file_name()
            .and_then(|n| n.to_str())
            .context("invalid checkpoint filename")?,
    )?)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    ensure!(
        args.len() == 1,
        "usage: verify_wan_animate2_block DIT.safetensors"
    );
    let checkpoint = WanAnimate2Checkpoint::new(Arc::new(open(Path::new(&args[0]))?))?;
    let source = checkpoint.weight_source();
    println!(
        "{}",
        serde_json::json!({"tensors":source.archive().tensor_count(), "quantized_modules":source.modules().len(),
        "blocks":BLOCKS,"width":WIDTH,"heads":HEADS,"head_dimension":HEAD_DIM})
    );
    Ok(())
}
