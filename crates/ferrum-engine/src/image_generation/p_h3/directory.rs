//! Explicit local metadata and original Comfy archives. This loader performs
//! no network resolution and creates no runtime or Host memory account.
use super::{
    metadata::ComponentDeclarations, PH3ImageAssetLimits, PH3ImageAssets, PH3ImageMetadata,
    PH3ImageSources,
};
use anyhow::{ensure, Context, Result};
use ferrum_models::pipeline_source::PipelineSourceLimits;
use ferrum_quantization::{
    comfy_convrot::{ComfyCanonicalWeightSource, ComfyQuantizationMetadata},
    SafetensorsArchive,
};
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
    sync::Arc,
};

/// Caller-selected single-file archives. These paths may live outside the
/// metadata directory, including explicitly selected local HF cache symlinks.
/// Their files and package metadata must remain immutable while being opened.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PH3ImageArchivePaths {
    pub text_encoder: PathBuf,
    pub transformer: PathBuf,
    pub vae: PathBuf,
}
impl PH3ImageArchivePaths {
    pub fn new(
        text_encoder: impl Into<PathBuf>,
        transformer: impl Into<PathBuf>,
        vae: impl Into<PathBuf>,
    ) -> Self {
        Self {
            text_encoder: text_encoder.into(),
            transformer: transformer.into(),
            vae: vae.into(),
        }
    }
    /// An explicit filename preset for the published Comfy package. It only
    /// selects paths; it does not infer an architecture, discover alternatives,
    /// download missing files, or select a differently quantized archive.
    pub fn comfy_layout(root: impl AsRef<Path>) -> Self {
        let root = root.as_ref();
        Self::new(
            root.join("text_encoders/p-h3-image_text_encoder_w4a8.safetensors"),
            root.join("diffusion_models/p-h3-image_w4a8.safetensors"),
            root.join("vae/p-h3-image_vae_int8_convrot.safetensors"),
        )
    }
    fn open(&self) -> Result<PH3ImageSources> {
        Ok(PH3ImageSources {
            text_encoder: open_archive("text_encoder", &self.text_encoder)?,
            transformer: open_archive("transformer", &self.transformer)?,
            vae: open_archive("vae", &self.vae)?,
        })
    }
}

impl PH3ImageAssets {
    /// Identify the declared pipeline without reading any other component.
    pub fn validate_directory_declaration(root: &Path) -> Result<()> {
        let limits = PipelineSourceLimits::default();
        let mut reader = MetadataReader::new(root, limits.total_bytes())?;
        reader.read_index(
            limits.configuration_bytes(),
            PH3ImageAssetLimits::default().metadata_bytes_per_file,
        )?;
        Ok(())
    }

    /// Read bounded metadata, safetensors headers and the tiny per-module
    /// Comfy format declarations. Full scale and codebook validation belongs
    /// to the canonical source at load time.
    ///
    /// Returns a lower bound on the full DiT installation, counting only
    /// packed block matrices. The execution-family and request-specific
    /// admission checks at startup remain authoritative.
    pub fn preflight_comfy_directory(
        metadata_root: &Path,
        archives: &PH3ImageArchivePaths,
        read_limits: PipelineSourceLimits,
        asset_limits: PH3ImageAssetLimits,
    ) -> Result<u64> {
        LocalMetadata::open(metadata_root, read_limits, asset_limits)?;
        let check = |slot: &str, path: &Path, prefix: &str, w4: bool| {
            let archive = map_archive(slot, path)?;
            inspect_projections(&archive, prefix, w4).with_context(|| {
                format!(
                    "check P-H3 {slot} {} archive {}",
                    if w4 { "W4A8" } else { "INT8" },
                    path.display()
                )
            })
        };
        check(
            "text_encoder",
            &archives.text_encoder,
            "model.language_model.layers.",
            true,
        )?;
        let dit = check("transformer", &archives.transformer, "blocks.", true)?;
        check("vae", &archives.vae, "decoder.transformer_blocks.", false)?;
        Ok(dit)
    }

    /// Read the original modular Diffusers metadata layout, then map exactly
    /// the three caller-selected Comfy archives and validate the existing
    /// native component composition. A successful load is source validation,
    /// not device execution or a claim of end-to-end numerical qualification.
    ///
    /// Metadata symlinks must stay inside the canonical metadata root. Archive
    /// paths are separate explicit authorizations, so an external archive is
    /// permitted without relaxing the metadata root boundary. Limits bound
    /// retained file bytes; JSON/tokenizer parser scratch is additional CPU
    /// memory, as with the shared `PipelineSourceLimits` contract.
    pub fn from_directory(
        metadata_root: impl AsRef<Path>,
        archives: PH3ImageArchivePaths,
        read_limits: PipelineSourceLimits,
        asset_limits: PH3ImageAssetLimits,
    ) -> Result<Self> {
        let metadata = LocalMetadata::open(metadata_root.as_ref(), read_limits, asset_limits)?;
        let sources = archives.open()?;
        Self::prepare(metadata.borrowed(), sources, asset_limits)
            .context("validate local H3 component assets")
    }
}

fn inspect_projections(archive: &SafetensorsArchive, prefix: &str, w4: bool) -> Result<u64> {
    use safetensors::Dtype;
    let mut packed_bytes = 0u64;
    let mut has_w4 = false;
    // The W4A8 packages intentionally mix W4 and INT8 projections.
    for name in archive.tensor_names().filter(|n| n.starts_with(prefix)) {
        let Some(module) = name.strip_suffix(".comfy_quant") else {
            continue;
        };
        let descriptor = archive.tensor(name)?;
        ensure!(
            descriptor.dtype() == Dtype::U8
                && descriptor.shape().len() == 1
                && descriptor.bytes().len() <= 4096,
            "{name} must be a bounded Comfy U8 JSON declaration"
        );
        let metadata = ComfyQuantizationMetadata::parse(descriptor.bytes())?;
        let (dtype, shape) = archive.tensor_layout(&format!("{module}.weight"))?;
        let [rows, columns] = shape else {
            anyhow::bail!("expected a matrix at {module}.weight")
        };
        ensure!(
            dtype == Dtype::I8
                && *rows > 0
                && *columns > 0
                && metadata.rotation_group_size() == Some(256),
            "expected a non-empty I8 ConvRot projection at {module}"
        );
        match metadata {
            ComfyQuantizationMetadata::CodebookW4A8 { group_size, .. } => {
                ensure!(
                    w4 && group_size == 16
                        && archive.contains(&format!("{module}.weight_codebook"))
                        && archive.contains(&format!("{module}.weight_s_rel"))
                        && archive.contains(&format!("{module}.weight_s_channel")),
                    "incompatible W4A8 codebook or scale layout at {module}"
                );
                has_w4 = true;
            }
            ComfyQuantizationMetadata::Int8Tensorwise { .. } => {
                ensure!(
                    archive.contains(&format!("{module}.weight_scale")),
                    "missing INT8 scale at {module}"
                );
            }
        }
        packed_bytes = rows
            .checked_mul(*columns)
            .and_then(|n| packed_bytes.checked_add(n))
            .context("P-H3 packed projection size overflows")?;
    }
    ensure!(
        packed_bytes > 0 && has_w4 == w4,
        "missing expected Comfy projections under {prefix}"
    );
    Ok(packed_bytes)
}

fn open_archive(slot: &str, path: &Path) -> Result<Arc<ComfyCanonicalWeightSource>> {
    ComfyCanonicalWeightSource::new(map_archive(slot, path)?)
        .map(Arc::new)
        .with_context(|| format!("validate H3 {slot} archive {}", path.display()))
}

fn map_archive(slot: &str, path: &Path) -> Result<SafetensorsArchive> {
    let open = || -> Result<_> {
        let basename = path
            .file_name()
            .and_then(|name| name.to_str())
            .context("archive must have a UTF-8 .safetensors basename")?;
        let resolved = fs::canonicalize(path).context("resolve explicit archive")?;
        ensure!(
            fs::metadata(&resolved)?.is_file(),
            "explicit archive must be a regular file"
        );
        let directory = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        // Keep the selected basename rather than the resolved blob basename:
        // explicitly authorized HF-cache symlinks may target extensionless
        // blobs. The existing archive API validates the selected filename and
        // mmaps that exact file without discovering another archive.
        Ok(SafetensorsArchive::open_single_file(directory, basename)?)
    };
    open().with_context(|| format!("open H3 {slot} archive {}", path.display()))
}

struct LocalMetadata {
    model_index: Vec<u8>,
    text_encoder: Vec<u8>,
    text_connector: Vec<u8>,
    transformer: Vec<u8>,
    vae: Vec<u8>,
    scheduler: Vec<u8>,
    audio_scheduler: Vec<u8>,
    tokenizer: Vec<u8>,
    tokenizer_config: Vec<u8>,
}
impl LocalMetadata {
    fn open(
        root: &Path,
        limits: PipelineSourceLimits,
        assets: PH3ImageAssetLimits,
    ) -> Result<Self> {
        ensure!(
            assets.metadata_bytes_per_file > 0 && assets.tokenizer.max_source_bytes > 0,
            "H3 metadata and tokenizer source capacities must be positive"
        );
        let config_limit = limits
            .configuration_bytes()
            .min(u64::try_from(assets.metadata_bytes_per_file)?);
        let mut reader = MetadataReader::new(root, limits.total_bytes())?;
        let model_index = reader.read_index(config_limit, assets.metadata_bytes_per_file)?;
        let text_encoder = reader.read("text_encoder/config.json", config_limit)?;
        let text_connector = reader.read("text_connector/config.json", config_limit)?;
        let transformer = reader.read("transformer/config.json", config_limit)?;
        let vae = reader.read("vae/config.json", config_limit)?;
        let scheduler = reader.read("scheduler/scheduler_config.json", config_limit)?;
        let audio_scheduler = reader.read("audio_scheduler/scheduler_config.json", config_limit)?;
        let tokenizer_config = reader.read(
            "tokenizer/tokenizer_config.json",
            config_limit.min(u64::try_from(assets.tokenizer.max_source_bytes)?),
        )?;
        // The tokenizer's product capacity covers both original files. Apply
        // the remaining capacity before reading, rather than reading an
        // unrestricted tokenizer and checking its size afterwards.
        let tokenizer_remaining = assets
            .tokenizer
            .max_source_bytes
            .checked_sub(tokenizer_config.len())
            .context("tokenizer/tokenizer_config.json exceeds H3 tokenizer source capacity")?;
        let tokenizer = reader.read(
            "tokenizer/tokenizer.json",
            limits
                .tokenizer_bytes()
                .min(u64::try_from(tokenizer_remaining)?),
        )?;
        let result = Self {
            model_index,
            text_encoder,
            text_connector,
            transformer,
            vae,
            scheduler,
            audio_scheduler,
            tokenizer,
            tokenizer_config,
        };
        // Reject malformed original JSON before opening any weight archive.
        // IgnoredAny checks syntax without constructing a second vocabulary.
        for (path, bytes) in result.files() {
            serde_json::from_slice::<serde::de::IgnoredAny>(bytes)
                .with_context(|| format!("invalid H3 metadata {path}"))?;
        }
        Ok(result)
    }
    fn files(&self) -> [(&'static str, &[u8]); 9] {
        [
            ("modular_model_index.json", &self.model_index),
            ("text_encoder/config.json", &self.text_encoder),
            ("text_connector/config.json", &self.text_connector),
            ("transformer/config.json", &self.transformer),
            ("vae/config.json", &self.vae),
            ("scheduler/scheduler_config.json", &self.scheduler),
            (
                "audio_scheduler/scheduler_config.json",
                &self.audio_scheduler,
            ),
            ("tokenizer/tokenizer.json", &self.tokenizer),
            ("tokenizer/tokenizer_config.json", &self.tokenizer_config),
        ]
    }
    fn borrowed(&self) -> PH3ImageMetadata<'_> {
        PH3ImageMetadata {
            model_index: &self.model_index,
            text_encoder: &self.text_encoder,
            text_connector: &self.text_connector,
            transformer: &self.transformer,
            vae: &self.vae,
            scheduler: &self.scheduler,
            audio_scheduler: &self.audio_scheduler,
            tokenizer: &self.tokenizer,
            tokenizer_config: &self.tokenizer_config,
        }
    }
}

// The shared model-package MetadataReader is private to ferrum-models and its
// PipelineSourceBundle recognizes a different entrypoint/declaration schema.
// Preserve the same local immutable-root, bounded-read rules here without
// changing that existing Qwen package resolver.
struct MetadataReader {
    root: PathBuf,
    remaining: u64,
}
impl MetadataReader {
    fn read_index(&mut self, config_limit: u64, metadata_limit: usize) -> Result<Vec<u8>> {
        let index = self.read(
            "modular_model_index.json",
            config_limit.min(u64::try_from(metadata_limit)?),
        )?;
        ComponentDeclarations::parse(&index, metadata_limit)
            .context("invalid H3 modular_model_index.json")?;
        Ok(index)
    }

    fn new(root: &Path, total_bytes: u64) -> Result<Self> {
        let root = fs::canonicalize(root)
            .with_context(|| format!("resolve H3 metadata root {}", root.display()))?;
        ensure!(root.is_dir(), "H3 metadata root must be a directory");
        Ok(Self {
            root,
            remaining: total_bytes,
        })
    }
    fn read(&mut self, relative: &str, per_file_limit: u64) -> Result<Vec<u8>> {
        let path = fs::canonicalize(self.root.join(relative))
            .with_context(|| format!("required H3 metadata {relative}"))?;
        ensure!(
            path.starts_with(&self.root),
            "H3 metadata {relative} resolves outside its source root"
        );
        let metadata =
            fs::metadata(&path).with_context(|| format!("inspect H3 metadata {relative}"))?;
        ensure!(
            metadata.is_file(),
            "H3 metadata {relative} must be a regular file"
        );
        let limit = per_file_limit.min(self.remaining);
        ensure!(
            metadata.len() <= limit,
            "H3 metadata {relative} exceeds its remaining read limit ({limit} bytes)"
        );
        let file = File::open(&path).with_context(|| format!("open H3 metadata {relative}"))?;
        ensure!(
            file.metadata()?.is_file(),
            "opened H3 metadata {relative} must be a regular file"
        );
        let mut bytes = Vec::new();
        file.take(limit + 1)
            .read_to_end(&mut bytes)
            .with_context(|| format!("read H3 metadata {relative}"))?;
        ensure!(
            !bytes.is_empty(),
            "required H3 metadata {relative} is empty"
        );
        let length = u64::try_from(bytes.len())?;
        ensure!(
            length <= limit,
            "H3 metadata {relative} exceeds its remaining read limit ({limit} bytes)"
        );
        self.remaining = self
            .remaining
            .checked_sub(length)
            .context("H3 metadata size accounting overflows")?;
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests;
