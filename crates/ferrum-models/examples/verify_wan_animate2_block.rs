//! Inspect the original Animate-2 diffusion transformer archive.
use anyhow::{ensure, Context, Result};
use ferrum_models::wan::animate2::{WanAnimate2Checkpoint, BLOCKS, HEADS, HEAD_DIM, WIDTH};
use ferrum_quantization::SafetensorsArchive;
use std::{path::Path, sync::Arc};

#[cfg(feature = "cuda")]
#[path = "verify_wan_animate2_block/cuda.rs"]
mod cuda;
#[cfg(feature = "cuda")]
#[path = "verify_wan_animate2_block/full.rs"]
mod full;

#[cfg(feature = "cuda")]
#[path = "verify_wan_animate2_block/cache.rs"]
mod cache;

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
    #[cfg(feature = "cuda")]
    if args
        .first()
        .is_some_and(|a| a == "--profile-int8-archive" || a == "--profile-int8-adopted-archive")
    {
        let [_, model, source, cudnn, repeats] = args.as_slice() else {
            anyhow::bail!("usage: --profile-int8-archive MODEL FROZEN_POSE CUDNN REPEATS")
        };
        let filter = tracing_subscriber::EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("off"));
        tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_writer(std::io::stderr)
            .with_ansi(false)
            .init();
        let cp = WanAnimate2Checkpoint::new(Arc::new(open(Path::new(model))?))?;
        println!(
            "{}",
            full::profile_archive(
                &cp,
                &open(Path::new(source))?,
                Path::new(cudnn),
                repeats
                    .to_str()
                    .context("invalid repetition count")?
                    .parse()?,
                args[0] == "--profile-int8-adopted-archive"
            )?
        );
        return Ok(());
    }
    #[cfg(feature = "cuda")]
    if args.first().is_some_and(|a| a == "--windowed-int8-fill") {
        let [_, model, cold, hit, cudnn] = args.as_slice() else {
            anyhow::bail!("usage: --windowed-int8-fill MODEL COLD_CAPTURE HIT_CAPTURE CUDNN")
        };
        let cp = WanAnimate2Checkpoint::new(Arc::new(open(Path::new(model))?))?;
        println!(
            "{}",
            full::verify_window_fill(
                &cp,
                &open(Path::new(cold))?,
                &open(Path::new(hit))?,
                Path::new(cudnn)
            )?
        );
        return Ok(());
    }
    #[cfg(feature = "cuda")]
    if args.first().is_some_and(|a| a == "--cache-retirement") {
        use ferrum_models::wan::animate2::pose_cache::PoseCacheDtype;
        let [_, model, source, cudnn, mode] = args.as_slice() else {
            anyhow::bail!("usage: --cache-retirement MODEL CAPTURE CUDNN bf16|int8")
        };
        let dtype = match mode.to_str() {
            Some("bf16") => PoseCacheDtype::Bf16,
            Some("int8") => PoseCacheDtype::Int8ConvRot,
            _ => anyhow::bail!("unknown pose cache dtype"),
        };
        let cp = WanAnimate2Checkpoint::new(Arc::new(open(Path::new(model))?))?;
        println!(
            "{}",
            full::verify_cache_retirement(&cp, &open(Path::new(source))?, Path::new(cudnn), dtype)?
        );
        return Ok(());
    }
    #[cfg(feature = "cuda")]
    if args.first().is_some_and(|a| a == "--cache-memory") {
        let [_, source, cudnn, mib, tail @ ..] = args.as_slice() else {
            anyhow::bail!("usage: --cache-memory DIT_CAPTURE CUDNN DEVICE_MIB [FFN_CHUNK_ROWS]")
        };
        let chunk_rows = match tail {
            [] => None,
            [rows] => Some(rows.to_str().context("invalid FFN chunk rows")?.parse()?),
            _ => anyhow::bail!("expected one optional FFN chunk row limit"),
        };
        let budget = mib
            .to_str()
            .context("invalid device MiB")?
            .parse::<u64>()?
            .checked_mul(1 << 20)
            .context("device MiB overflow")?;
        println!(
            "{}",
            full::describe_cache_plans(
                &open(Path::new(source))?,
                Path::new(cudnn),
                budget,
                chunk_rows
            )?
        );
        return Ok(());
    }
    #[cfg(feature = "cuda")]
    if args.first().is_some_and(|a| a == "--cache-route") {
        let [_, model, cold, hot, cudnn, route, out, mib] = args.as_slice() else {
            anyhow::bail!("usage: verify_wan_animate2_block --cache-route MODEL COLD HOT CUDNN live|bf16|int8 OUTPUT.safetensors DEVICE_MIB");
        };
        let cp = WanAnimate2Checkpoint::new(Arc::new(open(Path::new(model))?))?;
        let budget = mib
            .to_str()
            .context("invalid device MiB")?
            .parse::<u64>()?
            .checked_mul(1 << 20)
            .context("device MiB overflow")?;
        println!(
            "{}",
            full::run_cache_route(
                &cp,
                &open(Path::new(cold))?,
                &open(Path::new(hot))?,
                Path::new(cudnn),
                route.to_str().context("invalid route")?,
                Path::new(out),
                budget
            )?
        );
        return Ok(());
    }
    #[cfg(feature = "cuda")]
    if args.first().is_some_and(|a| a == "--cache-velocity") {
        let [_, model, cold, hot, cudnn] = args.as_slice() else {
            anyhow::bail!("usage: verify_wan_animate2_block --cache-velocity DIT.safetensors COLD.safetensors HOT.safetensors CUDNN_LIBRARY")
        };
        let cp = WanAnimate2Checkpoint::new(Arc::new(open(Path::new(model))?))?;
        println!(
            "{}",
            full::run_cache(
                &cp,
                &open(Path::new(cold))?,
                &open(Path::new(hot))?,
                Path::new(cudnn)
            )?
        );
        return Ok(());
    }
    #[cfg(feature = "cuda")]
    if args.first().is_some_and(|a| {
        a == "--full"
            || a == "--from-inputs"
            || a == "--resident-from-inputs"
            || a == "--shared-prefix-from-inputs"
    }) {
        let [_, model, capture, cudnn, layers, options @ ..] = args.as_slice() else {
            anyhow::bail!("usage: verify_wan_animate2_block --full|--from-inputs|--resident-from-inputs|--shared-prefix-from-inputs DIT.safetensors COLD.safetensors CUDNN_LIBRARY LAYERS [--ffn-chunk-rows ROWS] [--attention bf16_sdpa|sage_dense_v1] [--convrot-output separate|cutlass_fused]");
        };
        let cp = WanAnimate2Checkpoint::new(Arc::new(open(Path::new(model))?))?;
        let layers = layers.to_str().context("invalid layer count")?.parse()?;
        let mut chunk_rows = None;
        let mut attention = None;
        let mut fused_w8 = None;
        for option in options.chunks(2) {
            let [name, value] = option else {
                anyhow::bail!("expected a value for the final option");
            };
            let value = value.to_str().context("invalid option value")?;
            match name.to_str() {
                Some("--ffn-chunk-rows") if chunk_rows.is_none() => {
                    chunk_rows = Some(value.parse()?)
                }
                Some("--convrot-output") if fused_w8.is_none() => {
                    fused_w8 = Some(match value {
                        "separate" => false,
                        "cutlass_fused" => true,
                        _ => anyhow::bail!("unsupported ConvRot output {value}"),
                    });
                }
                Some("--attention") if attention.is_none() => {
                    attention = Some(serde_json::from_value(serde_json::Value::String(
                        value.to_owned(),
                    ))?);
                }
                _ => anyhow::bail!("unsupported or duplicate verification option {name:?}"),
            }
        }
        println!(
            "{}",
            full::run(
                &cp,
                &open(Path::new(capture))?,
                Path::new(cudnn),
                full::BlockRunOptions {
                    layers,
                    from_inputs: args[0] != "--full",
                    resident: args[0] == "--resident-from-inputs",
                    shared_prefix: args[0] == "--shared-prefix-from-inputs",
                    chunk_rows,
                    attention: attention.unwrap_or_default(),
                    fused_w8: fused_w8.unwrap_or(false),
                },
            )?
        );
        return Ok(());
    }
    ensure!(
        (1..=2).contains(&args.len()) || (args.len() == 5 && args[2] == "--cache-from"),
        "usage: verify_wan_animate2_block DIT.safetensors [STEP.safetensors [--cache-from COLD.safetensors bf16|int8|gpu-bf16|gpu-int8]]"
    );
    let checkpoint = WanAnimate2Checkpoint::new(Arc::new(open(Path::new(&args[0]))?))?;
    let source = checkpoint.weight_source();
    println!(
        "{}",
        serde_json::json!({"tensors":source.archive().tensor_count(), "quantized_modules":source.modules().len(),
        "blocks":BLOCKS,"width":WIDTH,"heads":HEADS,"head_dimension":HEAD_DIM})
    );
    if let Some(path) = args.get(1) {
        #[cfg(feature = "cuda")]
        {
            let cold = args.get(3).map(|p| open(Path::new(p))).transpose()?;
            let probe = match cold.as_ref() {
                Some(cold) => Some(cache::probe(cold, &args[4])?),
                None => None,
            };
            println!(
                "{}",
                cuda::compare(&checkpoint, &open(Path::new(path))?, probe.as_ref())?
            );
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = path;
            anyhow::bail!("step comparison requires CUDA")
        }
    }
    Ok(())
}
