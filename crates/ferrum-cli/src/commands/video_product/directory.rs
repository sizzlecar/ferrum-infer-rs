//! Resolve a local installation without rewriting the shipped video presets.
use super::{document::VideoProductDocument, media, VideoSource};
use anyhow::{ensure, Context, Result};
use std::{fs, path::Path};

mod assets;
mod results;
#[cfg(test)]
mod tests;

pub(super) const JOB_DIRECTORY: &str = "jobs-v1";
pub(super) const REFERENCE_DIRECTORY: &str = "reference-input";

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Usage {
    Run,
    Serve,
    Doctor,
}

/// The original FastH3 distribution ships a companion modular index. Any
/// other pipeline in the same directory would make automatic routing ambiguous.
pub(super) fn is_fast_h3_index(path: &Path) -> Result<bool> {
    #[derive(serde::Deserialize)]
    struct Index {
        #[serde(rename = "_class_name")]
        class_name: String,
    }
    let bytes = assets::read("modular pipeline declaration", path, 64 << 20)?;
    let index: Index = serde_json::from_slice(&bytes).map_err(|error| {
        anyhow::anyhow!("invalid modular declaration {}: {error}. Repair it or select --image-config or --video-config explicitly", path.display())
    })?;
    Ok(index.class_name == "MiniMaxH3ModularPipeline")
}

impl VideoSource {
    /// Inspect only files and metadata here. In particular, neither parsing a
    /// model nor running doctor can create a persistent store or replay a job.
    pub(super) fn document(&self, usage: Usage) -> Result<VideoProductDocument> {
        let (root, output, preset) = match self {
            Self::ExplicitConfig(path) => return VideoProductDocument::load(path),
            Self::FastH3 { root, output } => (root, output, "rtx5090_ref2va_v1"),
            Self::WanAnimate2 { root, output } => (root, output, "wan-animate-2-rtx5090"),
        };
        let root = fs::canonicalize(root)
            .with_context(|| format!("resolve video model directory {}", root.display()))?;
        ensure!(
            root.is_dir(),
            "expected a video model directory: {}",
            root.display()
        );
        // The one-shot CLI needs only a private encoder spool and temporary
        // input files. It must not depend on a writable service data root.
        let directory = if usage == Usage::Run {
            fs::canonicalize(std::env::temp_dir()).context("resolve video temporary directory")?
        } else {
            results::select(&root, preset, output.as_deref())?
        };
        let document = match self {
            Self::FastH3 { .. } => VideoProductDocument::fast_h3_directory(&root, &directory)?,
            Self::WanAnimate2 { .. } => VideoProductDocument::wan_directory(&root, &directory)?,
            Self::ExplicitConfig(_) => unreachable!(),
        };
        let product = document.product()?;
        let cuda = document.cuda();
        let description = format!(
            "Video model={} preset={preset} root={} CUDA device={} device_bytes={} host_bytes={} max_num_seqs={}",
            product.model, root.display(), cuda.device, cuda.device_bytes, cuda.host_bytes,
            product.serving.max_num_seqs.context("missing preset concurrency")?,
        );
        let summary = if usage == Usage::Run {
            description
        } else {
            format!(
                "{description}\nVideo output={} retention={} jobs, {} bytes, TTL {} seconds",
                directory.display(),
                product.output.maximum_retained_jobs,
                product.output.maximum_retained_bytes,
                product.output.retention_seconds,
            )
        };
        if usage == Usage::Doctor {
            println!("{summary}");
        } else {
            // Keep stdout machine-readable for a one-shot run.
            eprintln!("{summary}");
        }
        assets::inspect(&document).map_err(|error| {
            anyhow::anyhow!("{preset} at {}: {error:#}. Restore the standard components or use --video-config FILE for a custom layout", root.display())
        })?;
        if usage != Usage::Run {
            results::inspect(&directory).map_err(|error| {
                anyhow::anyhow!("video output {}: {error:#}. Select a writable, independent --video-output-dir for the service", directory.display())
            })?;
        }
        Ok(document)
    }

    pub(super) fn prepare(&self, document: &mut VideoProductDocument) -> Result<()> {
        // This also checks the compiled family feature (cuda-fast-h3 or cuda).
        document.prepare_backend()?;
        if !matches!(self, Self::ExplicitConfig(_)) {
            let cuda = document.cuda();
            crate::commands::media_preflight::check_cuda(
                cuda.device,
                cuda.device_bytes,
                cuda.host_bytes,
                cuda.cudnn_library.as_deref(),
            )?;
        }
        Ok(())
    }

    pub(crate) async fn diagnose(&self) -> Result<()> {
        let mut document = self.document(Usage::Doctor)?;
        self.prepare(&mut document)?;
        let product = document.product()?;
        let encoder = product.output.probe_encoder(product.audio_profiles).await?;
        let (ffmpeg, ffprobe) = product.input.tools(&encoder)?;
        println!(
            "MP4 H.264/AAC test encode succeeded with {}",
            encoder.display()
        );
        check_service_tools(&document, &ffmpeg, &ffprobe).await?;
        document.check_assets()?;
        println!("Video checkpoint metadata checked. Startup still validates writes, job recovery, and GPU execution.");
        Ok(())
    }
}

/// A missing decoder must not disable the image-only FastH3 path. Wan always
/// consumes a driving video, so fail before starting a worker in that case.
pub(super) async fn check_service_tools(
    document: &VideoProductDocument,
    ffmpeg: &Path,
    ffprobe: &Path,
) -> Result<media::VideoInputTools> {
    match media::VideoInputTools::probe(ffmpeg, ffprobe).await {
        Err(error) if matches!(document, VideoProductDocument::FastH3(_)) => {
            eprintln!("FastH3 image references remain available. Video input disabled: {error}");
            Ok(media::VideoInputTools::Unavailable)
        }
        result => result,
    }
}
