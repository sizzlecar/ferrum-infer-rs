//! Compare all values of the native Wan2.1 encoder and same-latent decoder
//! to an external safetensors capture of the original ComfyUI checkpoint.
#[cfg(feature = "cuda")]
#[path = "verify_wan21_vae/capture.rs"]
mod capture;
#[cfg(feature = "cuda")]
#[path = "verify_wan21_vae/cuda.rs"]
mod cuda;
#[cfg(feature = "cuda")]
#[path = "verify_wan21_vae/media.rs"]
mod media;
#[cfg(any(feature = "cuda", test))]
#[path = "verify_wan21_vae/metrics.rs"]
mod metrics;
#[path = "verify_wan21_vae/per_frame.rs"]
mod per_frame;
#[cfg(feature = "cuda")]
#[path = "verify_wan21_vae/retirement.rs"]
mod retirement;
use anyhow::Result;

const USAGE:&str="verify_wan21_vae WEIGHTS.safetensors CAPTURE.safetensors CUDNN_LIBRARY [--cudnn-dependency FILE] [--device-gib N] [--conv-workspace-mib N] [--spatial-attention online_f32|cublas_f32|cutlass_bf16] [--host-gib N] [--device-timing off|kernel] [--direction both|encode|decode] [--execution whole|stream|compare|check-retirement] [--output DIRECTORY] [--media PNG_OR_MP4]";

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.first().is_some_and(|s| s == "--check-rgb") {
        anyhow::ensure!(
            args.len() == 3,
            "--check-rgb requires CAPTURE.safetensors and ACTUAL_RGB.safetensors"
        );
        return per_frame::archived(
            std::path::Path::new(&args[1]),
            std::path::Path::new(&args[2]),
        );
    }
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!(
            "{USAGE}\nverify_wan21_vae --check-rgb CAPTURE.safetensors ACTUAL_RGB.safetensors"
        );
        return Ok(());
    }
    #[cfg(feature = "cuda")]
    return capture::run(args);
    #[cfg(not(feature = "cuda"))]
    anyhow::bail!("build with --features cuda; {USAGE}");
}
