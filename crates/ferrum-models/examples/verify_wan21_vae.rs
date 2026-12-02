//! Compare all values of the native Wan2.1 encoder and same-latent decoder
//! to an external safetensors capture of the original ComfyUI checkpoint.
#[cfg(feature = "cuda")]
#[path = "verify_wan21_vae/capture.rs"]
mod capture;
#[cfg(feature = "cuda")]
#[path = "verify_wan21_vae/cuda.rs"]
mod cuda;
#[cfg(any(feature = "cuda", test))]
#[path = "verify_wan21_vae/metrics.rs"]
mod metrics;
#[cfg(feature = "cuda")]
#[path = "verify_wan21_vae/stream.rs"]
mod stream;
use anyhow::Result;

const USAGE:&str="verify_wan21_vae WEIGHTS.safetensors CAPTURE.safetensors CUDNN_LIBRARY [--cudnn-dependency FILE] [--device-gib N] [--direction both|encode|decode] [--execution whole|stream|compare] [--output DIRECTORY]";

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!("{USAGE}");
        return Ok(());
    }
    #[cfg(feature = "cuda")]
    return capture::run(args);
    #[cfg(not(feature = "cuda"))]
    anyhow::bail!("build with --features cuda; {USAGE}");
}
