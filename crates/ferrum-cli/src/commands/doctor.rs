//! Read-only first-run diagnostics.

use super::video_product::{VideoPreset, VideoSource};
use crate::config::CliConfig;
use clap::Args;
use ferrum_types::Result;
use std::{path::PathBuf, time::Duration};
use tokio::process::Command;

#[derive(Args)]
pub struct DoctorCommand {
    /// Model alias, repository, GGUF path, or local image/video model directory.
    #[arg(value_name = "MODEL")]
    pub model: Option<String>,
}

#[derive(Args)]
pub struct DoctorCliCommand {
    #[command(flatten)]
    command: DoctorCommand,
    /// Select the same video preset as run or serve.
    #[arg(long, value_enum)]
    video_preset: Option<VideoPreset>,
    /// Inspect the model subdirectory under this absolute video output base without creating it.
    #[arg(long, value_name = "PATH")]
    video_output_dir: Option<PathBuf>,
    /// Check a specific cuDNN 9 library for a local P-H3 image directory.
    #[arg(long, value_name = "PATH", conflicts_with_all = ["video_preset", "video_output_dir"])]
    image_cudnn_library: Option<PathBuf>,
}

pub async fn execute(cmd: DoctorCommand, config: CliConfig) -> Result<()> {
    execute_cli(
        DoctorCliCommand {
            command: cmd,
            video_preset: None,
            video_output_dir: None,
            image_cudnn_library: None,
        },
        config,
    )
    .await
}

pub async fn execute_cli(cmd: DoctorCliCommand, config: CliConfig) -> Result<()> {
    println!("Ferrum {}", env!("CARGO_PKG_VERSION"));
    println!(
        "Platform: {} {}",
        std::env::consts::OS,
        std::env::consts::ARCH
    );

    let accelerators = compiled_accelerators();
    if accelerators.is_empty() {
        println!("Compiled acceleration: none (CPU/default build)");
    } else {
        println!("Compiled acceleration: {}", accelerators.join(", "));
    }

    let cache = crate::source_resolver::hf_cache_dir(&config);
    println!("Model cache: {}", cache.display());
    println!(
        "Cache status: {}",
        if cache.exists() {
            "present"
        } else {
            "not created yet"
        }
    );

    println!();
    if inspect_media(&cmd)
        .await
        .map_err(|error| ferrum_types::FerrumError::config(format!("{error:#}")))?
    {
        return Ok(());
    }
    // Media presets inspect the actual driver-visible device above. The
    // optional, host-wide inventory can stall on WSL while a GPU is busy.
    if cfg!(feature = "cuda") {
        match cuda_devices().await {
            Some(devices) => println!("CUDA devices: {devices}"),
            None => println!(
                "CUDA device inventory unavailable. Check the NVIDIA driver and nvidia-smi."
            ),
        }
    }
    if let Some(model) = cmd.command.model.as_deref() {
        let (source, format) = describe_model(model);
        println!("Requested model: {model}");
        println!("Resolved source: {source}");
        println!("Expected format: {format}");
        println!("No model was downloaded and no inference engine was started.");
        println!();
        println!("Next:");
        println!("  ferrum run {model}");
        println!("  ferrum serve --model {model}");
    } else {
        println!("Recommended first model:");
        if cfg!(feature = "metal") {
            println!(
                "  Metal: ferrum run {} --disable-thinking",
                crate::source_resolver::METAL_FIRST_SUCCESS_MODEL
            );
        }
        if cfg!(feature = "cuda") {
            println!(
                "  CUDA:  ferrum run {} --disable-thinking",
                crate::source_resolver::CUDA_FIRST_SUCCESS_MODEL
            );
        }
        if accelerators.is_empty() {
            println!("  Install a Metal or CUDA build for the v0.8 accelerator paths.");
        }
        println!("Pass a model to inspect its source without downloading it.");
    }

    Ok(())
}

async fn inspect_media(cmd: &DoctorCliCommand) -> anyhow::Result<bool> {
    let model = cmd.command.model.as_deref();
    let video = VideoSource::resolve(
        model,
        None,
        cmd.video_preset,
        cmd.video_output_dir.as_deref(),
    )?;
    let mut flags = String::new();
    if let Some(source) = video {
        anyhow::ensure!(
            cmd.image_cudnn_library.is_none(),
            "--image-cudnn-library requires a P-H3 image directory"
        );
        source.diagnose().await?;
        if cmd.video_preset.is_some() {
            flags.push_str(" --video-preset wan-animate-2-rtx5090");
        }
        if let Some(path) = &cmd.video_output_dir {
            flags.push_str(&format!(
                " --video-output-dir {}",
                shell_arg(&path.to_string_lossy())
            ));
        }
    } else if let Some(report) = super::image_product::inspect_ph3(model)? {
        inspect_image(&report, cmd.image_cudnn_library.as_deref())?;
        if let Some(path) = &cmd.image_cudnn_library {
            flags.push_str(&format!(
                " --image-cudnn-library {}",
                shell_arg(&path.to_string_lossy())
            ));
        }
    } else {
        anyhow::ensure!(
            cmd.image_cudnn_library.is_none(),
            "--image-cudnn-library requires a P-H3 image directory"
        );
        return Ok(false);
    }
    println!("Preflight complete. No model was downloaded and no inference was run.");
    if let Some(model) = model {
        println!("Next: ferrum serve {}{flags}", shell_arg(model));
    }
    Ok(true)
}

fn inspect_image(
    report: &super::image_product::PH3Preflight,
    library: Option<&std::path::Path>,
) -> anyhow::Result<()> {
    println!(
        "P-H3 model={} preset={} metadata={} weights={}\nW4A8 text encoder and DiT, INT8 VAE, BF16 prompt upsampler weights (F16 execution). GPU lower bound {} bytes, host budget {} bytes.",
        report.model, report.preset, report.metadata_directory.display(), report.weights_directory.display(),
        report.device_bytes, report.host_bytes
    );
    let memory =
        super::media_preflight::check_cuda(0, report.device_bytes, report.host_bytes, library)?;
    let budget = report.check_budget(&memory, 0.9)?;
    println!("Estimated GPU budget {budget} bytes. Batch ceiling {}. Startup still checks the complete weights and execution plan. Request size can reduce concurrency.", report.maximum_batch_size);
    Ok(())
}

fn shell_arg(value: &str) -> String {
    format!("'{}'", value.replace('\'', "'\\''"))
}

fn compiled_accelerators() -> Vec<&'static str> {
    let mut accelerators = Vec::new();
    if cfg!(feature = "metal") {
        accelerators.push("metal");
    }
    if cfg!(feature = "cuda") {
        accelerators.push("cuda");
    }
    accelerators
}

async fn cuda_devices() -> Option<String> {
    let mut command = Command::new("nvidia-smi");
    command.kill_on_drop(true).args([
        "--query-gpu=name,memory.total",
        "--format=csv,noheader,nounits",
    ]);
    let output = tokio::time::timeout(Duration::from_secs(5), command.output())
        .await
        .ok()?
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let devices = String::from_utf8_lossy(&output.stdout).trim().to_string();
    (!devices.is_empty()).then_some(devices)
}

fn describe_model(model: &str) -> (String, &'static str) {
    if let Some((repo, filename)) = crate::source_resolver::resolve_gguf_alias(model) {
        return (format!("{repo} / {filename}"), "GGUF");
    }

    let source = crate::source_resolver::resolve_model_alias(model);
    let format = if model.to_ascii_lowercase().ends_with(".gguf") {
        "GGUF"
    } else {
        "repository weights (resolved at startup)"
    };
    (source, format)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doctor_reuses_curated_gguf_resolution() {
        let (source, format) = describe_model("qwen3.5:4b-q4_k_m");
        assert_eq!(format, "GGUF");
        assert!(source.contains("unsloth/Qwen3.5-4B-GGUF"));
        assert!(source.contains("Qwen3.5-4B-Q4_K_M.gguf"));
    }

    #[test]
    fn doctor_reuses_hf_alias_resolution() {
        let (source, format) = describe_model("qwen3.5:4b");
        assert_eq!(source, "Qwen/Qwen3.5-4B");
        assert_eq!(format, "repository weights (resolved at startup)");
    }
}
