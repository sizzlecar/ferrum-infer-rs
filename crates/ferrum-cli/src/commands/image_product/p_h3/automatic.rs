//! Location and admission for the published P-H3 package. Only the selected
//! directory and its exact Comfy sibling are consulted.
use super::*;
use crate::commands::image_product::{
    directory::{self, DirectoryBatchLimit, DirectoryOptions, ImageBackendKind, ImageDirectory},
    source::read_bounded,
};
use ferrum_types::DeviceMemorySnapshot;

const PRODUCT: &[u8] = include_bytes!("../../../../examples/config/p-h3-image-cuda.json");
const CUSTOM_LAYOUT: &str = "For separate paths, use --image-config /path/to/p-h3-image-cuda.json instead of MODEL (example: crates/ferrum-cli/examples/config/p-h3-image-cuda.json)";

#[derive(Debug)]
pub(crate) struct PH3Preflight {
    pub model: String,
    pub preset: &'static str,
    pub metadata_directory: PathBuf,
    pub weights_directory: PathBuf,
    pub host_bytes: usize,
    /// A necessary bound. The actual family schemas and activations still
    /// need to be admitted by the runtime and per-request planner.
    pub device_bytes: u64,
    pub device_ceiling_bytes: u64,
    pub maximum_batch_size: usize,
}

impl PH3Preflight {
    pub(crate) fn check_budget(
        &self,
        memory: &DeviceMemorySnapshot,
        utilization: f32,
    ) -> Result<u64> {
        // A startup estimate. The CUDA owner computes its own exact ceiling
        // again on the actual runtime context before admitting the pipeline.
        let available = memory
            .available_bytes
            .min((memory.capacity_bytes as f64 * f64::from(utilization)) as u64)
            .min(self.device_ceiling_bytes);
        ensure!(
            available >= self.device_bytes,
            "P-H3 cannot admit one request: CUDA budget {available} bytes is below the minimum {} bytes for native allowances and DiT storage. Free GPU memory or revise --gpu-memory-utilization and --runtime-memory-budget-bytes",
            self.device_bytes
        );
        Ok(available)
    }
}

/// The doctor and both generation entrypoints use the same metadata,
/// precision, layout and static-capacity checks. No CUDA context here.
pub(crate) fn inspect_ph3(model: Option<&str>) -> Result<Option<PH3Preflight>> {
    let Some(ImageDirectory::PH3Image(path)) = directory::discover(model)? else {
        return Ok(None);
    };
    let options = DirectoryOptions::from_cli(0.9, None, None, "cuda", None, None)?;
    PH3ImageProductConfig::for_directory(&path, &options)?
        .inspect()
        .map(Some)
}

impl PH3ImageProductConfig {
    pub(in crate::commands::image_product) fn for_directory(
        root: &Path,
        options: &DirectoryOptions,
    ) -> Result<Self> {
        options.validate()?;
        ensure!(
            options.backend == ImageBackendKind::Cuda,
            "P-H3 requires the CUDA backend"
        );
        ensure!(
            options.lora.is_none() && options.precision == Default::default(),
            "P-H3 requires its original Comfy precision and no image LoRA"
        );
        let mut config: Self =
            serde_json::from_slice(PRODUCT).context("invalid P-H3 directory preset")?;
        let PH3ImagePromptExpansionConfig::Enabled(expansion) = &mut config.prompt_expansion else {
            anyhow::bail!("P-H3 directory preset must enable prompt expansion");
        };
        for path in [
            &mut expansion.semantic_directory,
            &mut expansion.tokenizer_directory,
            &mut expansion.processor_config,
            &mut expansion.bf16_archive,
        ] {
            *path = root.join(path.strip_prefix(&config.metadata_directory)?);
        }
        config.metadata_directory = root.to_path_buf();
        config.model = root
            .file_name()
            .and_then(|s| s.to_str())
            .context("P-H3 directory needs a UTF-8 public name; rename it or use --image-config")?
            .to_owned();
        config.archives = PH3ImageArchivePaths::comfy_layout(comfy_directory(root)?);
        let PH3ImageBackendConfig::Cuda(backend) = &mut config.backend;
        backend.ordinal = options.ordinal;
        backend.cudnn.library_path = options
            .cudnn_library
            .as_ref()
            .map(std::path::absolute)
            .transpose()?;
        if let Some(bytes) = options.maximum_memory_bytes {
            backend.usable_memory_bytes = backend.usable_memory_bytes.min(bytes.get());
        }
        // These are candidate ceilings. Auto batching may admit fewer
        // requests for a particular output shape and available capacity.
        let serving = config
            .serving
            .as_mut()
            .context("P-H3 preset lacks serving settings")?;
        let mut cap = backend
            .pipeline
            .maximum_batch_size
            .min(serving.max_num_seqs);
        if let DirectoryBatchLimit::Configured(count) = options.batch_limit {
            cap = cap.min(count);
        }
        backend.pipeline.maximum_batch_size = cap;
        serving.max_num_seqs = cap;
        config
            .validated()
            .context("invalid P-H3 directory settings or insufficient CUDA memory budget")
    }

    fn inspect(&self) -> Result<PH3Preflight> {
        let dit_bytes = PH3ImageAssets::preflight_comfy_directory(
            &self.metadata_directory,
            &self.archives,
            self.metadata_limits.resolved()?,
            PH3ImageAssetLimits::default(),
        )
        .with_context(|| {
            format!(
                "check P-H3 package {}. {CUSTOM_LAYOUT}",
                self.metadata_directory.display()
            )
        })?;
        let PH3ImagePromptExpansionConfig::Enabled(expansion) = &self.prompt_expansion else {
            anyhow::bail!("P-H3 directory preset must enable prompt expansion");
        };
        expansion.inspect().context(CUSTOM_LAYOUT)?;
        let PH3ImageBackendConfig::Cuda(backend) = &self.backend;
        // Mirrors PH3ImageCudaConfig::validate_capacity: workspace and
        // installed component each must fit, not necessarily simultaneously.
        let device_bytes = backend
            .validate_and_opaque_bytes()?
            .checked_add(dit_bytes.max(backend.cudnn.workspace_limit_bytes))
            .and_then(|n| n.checked_add(1))
            .context("P-H3 device memory lower bound overflows")?;
        ensure!(backend.usable_memory_bytes >= device_bytes,
            "P-H3 cannot admit one request: the CUDA ceiling {} bytes is below the minimum {device_bytes} bytes for native allowances and DiT storage. Increase --runtime-memory-budget-bytes or use --image-config",
            backend.usable_memory_bytes);
        Ok(PH3Preflight {
            model: self.model.clone(),
            preset: self.preset.identity(),
            metadata_directory: self.metadata_directory.clone(),
            weights_directory: comfy_directory(&self.metadata_directory)?,
            host_bytes: backend.host.total_bytes,
            device_bytes,
            device_ceiling_bytes: backend.usable_memory_bytes,
            maximum_batch_size: backend.pipeline.maximum_batch_size,
        })
    }

    pub(in crate::commands::image_product) fn check_startup(
        &self,
        options: &DirectoryOptions,
    ) -> Result<()> {
        let report = self.inspect()?;
        let PH3ImageBackendConfig::Cuda(backend) = &self.backend;
        let memory = crate::commands::media_preflight::check_cuda(
            backend.ordinal,
            report.device_bytes,
            report.host_bytes,
            backend.cudnn.library_path.as_deref(),
        )?;
        report.check_budget(&memory, options.utilization as f32)?;
        Ok(())
    }
}

fn comfy_directory(root: &Path) -> Result<PathBuf> {
    Ok(root
        .parent()
        .context("P-H3 needs a sibling P-H3-Image-Comfy directory")?
        .join("P-H3-Image-Comfy"))
}

impl prompt_expansion::PH3ImagePromptExpansionEnabledConfig {
    fn inspect(&self) -> Result<()> {
        self.validate_metadata_extents()?;
        let limits = self.metadata_limits;
        let semantic = self.semantic_directory.join("config.json");
        ferrum_models::vnext::validate_registered_model_semantics(&read_bounded(
            &semantic,
            limits.max_config_bytes,
        )?)
        .with_context(|| format!("invalid P-H3 prompt expansion {}", semantic.display()))?;
        for (name, limit) in [
            ("tokenizer_config.json", limits.max_config_bytes),
            ("tokenizer.json", limits.max_tokenizer_bytes),
        ] {
            let path = self.tokenizer_directory.join(name);
            serde_json::from_slice::<serde::de::IgnoredAny>(&read_bounded(&path, limit)?)
                .with_context(|| format!("invalid P-H3 prompt expansion {}", path.display()))?;
        }
        self.prepare_processor().with_context(|| {
            format!(
                "invalid P-H3 prompt expansion {}",
                self.processor_config.display()
            )
        })?;
        // Opening the full production source bundle also hashes its contents.
        // Here inspect just the mapped header of the selected BF16 file.
        check_bf16(&self.bf16_archive).with_context(|| {
            format!(
                "P-H3 prompt expansion requires the BF16 archive {}",
                self.bf16_archive.display()
            )
        })
    }
}

fn check_bf16(path: &Path) -> Result<()> {
    ensure!(path.is_file(), "expected a regular safetensors file");
    let archive = ferrum_quantization::SafetensorsArchive::open_single_file(
        path.parent().context("missing BF16 parent")?,
        path.file_name()
            .and_then(|s| s.to_str())
            .context("invalid BF16 file name")?,
    )?;
    const EMBEDDING: &str = "model.language_model.embed_tokens.weight";
    ensure!(
        archive.tensor(EMBEDDING)?.element_type() == Some(ferrum_runtime::ElementType::Bf16),
        "prompt expansion requires a BF16 language embedding"
    );
    let mut layers = archive
        .tensor_names()
        .filter(|name| {
            name.starts_with("model.language_model.layers.") && name.ends_with(".weight")
        })
        .peekable();
    ensure!(
        layers.peek().is_some(),
        "prompt expansion archive lacks language layers"
    );
    for name in layers {
        ensure!(
            archive.tensor(name)?.element_type() == Some(ferrum_runtime::ElementType::Bf16),
            "prompt expansion requires BF16 language weights, found incompatible {name}"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests;
