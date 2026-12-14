//! Local, bounded metadata inspection before any CUDA or model initialization.
use super::VideoProductDocument;
use anyhow::{ensure, Context, Result};
use ferrum_engine::video_generation::fast_h3::assets::{FastH3ArchivePath, FastH3AssetPaths};
use ferrum_models::fast_h3::{FastH3Checkpoint, FastH3MetadataLimits, FAST_H3_INFERENCE_SCHEMA};
use std::{fs::File, io::Read, path::Path};

fn required(role: &str, path: &Path) -> Result<File> {
    let metadata = std::fs::metadata(path)
        .with_context(|| format!("missing or inaccessible {role}: {}", path.display()))?;
    ensure!(
        metadata.is_file() && metadata.len() > 0,
        "{role} must be a nonempty file: {}",
        path.display()
    );
    File::open(path).with_context(|| format!("unreadable {role}: {}", path.display()))
}

pub(super) fn read(role: &str, path: &Path, limit: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    required(role, path)?
        .take(limit as u64 + 1)
        .read_to_end(&mut bytes)
        .with_context(|| format!("read {role}: {}", path.display()))?;
    ensure!(
        bytes.len() <= limit,
        "{role} exceeds the metadata limit: {}",
        path.display()
    );
    Ok(bytes)
}

fn fast_h3(paths: &FastH3AssetPaths) -> Result<()> {
    // Use the same bounds as the shipped RTX 5090 pipeline, including on a
    // CPU build where that CUDA composition module is not available.
    let limits = FastH3MetadataLimits {
        max_file_bytes: 64 << 20,
        max_pdd_steps: 32,
    };
    let metadata = |role, path: &Path| read(role, path, limits.max_file_bytes);
    let inference = metadata("FastH3 declaration", &paths.inference)?;
    // Diagnose an invalid declaration even when the rest of the model has
    // not been installed yet. The full parser below validates all four files.
    #[derive(serde::Deserialize)]
    struct Declaration {
        schema: String,
        model_type: String,
        transformer_component: String,
    }
    let declaration: Declaration = serde_json::from_slice(&inference)
        .with_context(|| format!("invalid FastH3 declaration {}", paths.inference.display()))?;
    ensure!(
        declaration.schema == FAST_H3_INFERENCE_SCHEMA
            && declaration.model_type == "ref2va"
            && declaration.transformer_component == "transformer_ref",
        "expected the FastH3 Ref2VA contract in {}",
        paths.inference.display()
    );
    FastH3Checkpoint::parse(
        &inference,
        &metadata("FastH3 reference transformer", &paths.transformer_config)?,
        &metadata("FastH3 video scheduler", &paths.video_scheduler)?,
        &metadata("FastH3 audio scheduler", &paths.audio_scheduler)?,
        limits,
    ).context("invalid FastH3 fastvideo_inference.json, transformer_ref/config.json or scheduler configuration")?;
    components(paths)
}

pub(super) fn components(paths: &FastH3AssetPaths) -> Result<()> {
    for (role, archive) in [
        ("NVFP4 transformer", &paths.transformer_packed),
        ("reference transformer index", &paths.transformer_dense),
        ("video VAE encoder", &paths.video_encoder),
        ("NVFP4 video decoder", &paths.video_decoder),
        ("audio VAE", &paths.audio_vae),
        ("Qwen3-VL encoder", &paths.encoder),
    ] {
        let (FastH3ArchivePath::File { path } | FastH3ArchivePath::Index { path }) = archive;
        required(role, path)?;
    }
    for (role, path) in [
        ("video VAE configuration", &paths.video_vae_config),
        ("audio VAE configuration", &paths.audio_vae_config),
        ("encoder configuration", &paths.encoder_config),
        ("image processor", &paths.processor),
        ("tokenizer", &paths.tokenizer),
    ] {
        required(role, path)?;
    }
    if let Some(path) = &paths.video_processor {
        required("video processor", path)?;
    }
    Ok(())
}

pub(super) fn inspect(document: &VideoProductDocument) -> Result<()> {
    match document {
        VideoProductDocument::FastH3(config) => fast_h3(&config.source.paths()),
        VideoProductDocument::WanAnimate2(config) => {
            let paths = &config.source;
            for (role, path) in [
                ("Wan Animate-2 INT8 DiT", &paths.diffusion_model),
                ("UMT5 scaled FP8 text encoder", &paths.text_encoder),
                ("CLIP Vision", &paths.clip_vision),
                ("Wan BF16 VAE", &paths.vae),
            ] {
                required(role, path)?;
            }
            Ok(())
        }
    }
}
