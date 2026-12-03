//! Typed safetensors inputs and request policy for the Wan video family.
use anyhow::{ensure, Context, Result};
use ferrum_models::{
    clip_vision::ClipVisionCheckpoint,
    umt5_text::Umt5XxlCheckpoint,
    wan::{
        animate2::{
            pose_cache::PoseCacheDtype, sampling::WanSamplingConfig, WanAnimate2Checkpoint,
        },
        vae::WanVaeCheckpoint,
    },
};
use ferrum_quantization::SafetensorsArchive;
use serde::Deserialize;
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WanAssetPaths {
    pub diffusion_model: PathBuf,
    pub text_encoder: PathBuf,
    pub clip_vision: PathBuf,
    pub vae: PathBuf,
}
impl WanAssetPaths {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            [
                &self.diffusion_model,
                &self.text_encoder,
                &self.clip_vision,
                &self.vae
            ]
            .into_iter()
            .all(|p| !p.as_os_str().is_empty()),
            "Wan component paths must be nonempty"
        );
        Ok(())
    }
}
pub struct WanAssets {
    pub(super) dit: Arc<WanAnimate2Checkpoint>,
    pub(super) text: Arc<Umt5XxlCheckpoint>,
    pub(super) vision: Arc<SafetensorsArchive>,
    pub(super) vae: Arc<SafetensorsArchive>,
}
impl WanAssets {
    pub fn open(paths: &WanAssetPaths) -> Result<Self> {
        paths.validate()?;
        fn open(path: &Path) -> Result<SafetensorsArchive> {
            SafetensorsArchive::open_single_file(
                path.parent().unwrap_or_else(|| Path::new(".")),
                path.file_name()
                    .and_then(|n| n.to_str())
                    .context("Wan archive must have a UTF-8 filename")?,
            )
            .with_context(|| format!("open Wan component {}", path.display()))
        }
        let vision = Arc::new(open(&paths.clip_vision)?);
        ClipVisionCheckpoint::new(&vision)?;
        let vae = Arc::new(open(&paths.vae)?);
        WanVaeCheckpoint::new(&vae)?;
        Ok(Self {
            dit: Arc::new(WanAnimate2Checkpoint::new(Arc::new(open(
                &paths.diffusion_model,
            )?))?),
            text: Arc::new(Umt5XxlCheckpoint::from_archive(open(&paths.text_encoder)?)?),
            vision,
            vae,
        })
    }
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(tag = "store", rename_all = "snake_case", deny_unknown_fields)]
pub enum WanPoseCacheConfig {
    Off,
    Cpu {
        dtype: PoseCacheDtype,
        capacity_bytes: usize,
    },
    Gpu {
        dtype: PoseCacheDtype,
        capacity_bytes: usize,
    },
}
impl WanPoseCacheConfig {
    /// Bind the selected CPU store to the construction-time CUDA registration
    /// budget. A stricter explicit override fails before CUDA or model work.
    pub fn cuda_config(
        self,
        original: &crate::video_generation::VideoCudaRuntimeConfig,
    ) -> Result<crate::video_generation::VideoCudaRuntimeConfig> {
        let mut config = original.clone();
        if let Self::Cpu { capacity_bytes, .. } = self {
            let cache = std::num::NonZeroUsize::new(capacity_bytes)
                .context("CPU pose cache requires a positive byte capacity")?;
            if let Some(limit) = config.pinned_tensor_input_bytes {
                ensure!(limit>=cache,"CPU pose cache requires {cache} registered Host bytes, configured limit is {limit}");
            } else {
                config.pinned_tensor_input_bytes = Some(cache);
            }
        }
        config.validate()?;
        Ok(config)
    }
}
impl Default for WanPoseCacheConfig {
    fn default() -> Self {
        Self::Gpu {
            dtype: PoseCacheDtype::Int8ConvRot,
            capacity_bytes: 7 << 30,
        }
    }
}
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WanPipelineOptions {
    pub sampling: WanSamplingConfig,
    pub attention: ferrum_types::WanAttentionProfile,
    pub pose_cache: WanPoseCacheConfig,
    pub retain_dit_between_requests: bool,
    /// Maximum token rows processed by each feed-forward projection tile.
    pub feed_forward_chunk_rows: Option<std::num::NonZeroU32>,
}
impl Default for WanPipelineOptions {
    fn default() -> Self {
        Self {
            sampling: Default::default(),
            attention: Default::default(),
            pose_cache: Default::default(),
            retain_dit_between_requests: true,
            feed_forward_chunk_rows: std::num::NonZeroU32::new(4096),
        }
    }
}
impl WanPipelineOptions {
    pub fn validate(self) -> Result<()> {
        self.sampling.validate()?;
        if let WanPoseCacheConfig::Cpu { capacity_bytes, .. }
        | WanPoseCacheConfig::Gpu { capacity_bytes, .. } = self.pose_cache
        {
            ensure!(
                capacity_bytes > 0 && capacity_bytes < isize::MAX as usize,
                "invalid Wan pose cache budget"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod pin_tests {
    use super::*;
    #[test]
    fn cpu_cache_provisions_only_its_explicit_host_budget() {
        let mut cuda = crate::video_generation::VideoCudaRuntimeConfig::rtx5090(
            "/fixture/cudnn".into(),
            vec![],
        );
        let n = 32 << 20;
        let cpu = WanPoseCacheConfig::Cpu {
            dtype: PoseCacheDtype::Int8ConvRot,
            capacity_bytes: n,
        };
        let derived = cpu.cuda_config(&cuda).unwrap();
        assert_eq!(derived.pinned_tensor_input_bytes.unwrap().get(), n);
        assert_eq!(derived.staging_bytes, cuda.staging_bytes);
        assert_eq!(
            WanPoseCacheConfig::Off
                .cuda_config(&cuda)
                .unwrap()
                .pinned_tensor_input_bytes,
            None
        );
        cuda.pinned_tensor_input_bytes = std::num::NonZeroUsize::new(n - 1);
        assert!(cpu.cuda_config(&cuda).is_err());
        cuda.pinned_tensor_input_bytes = std::num::NonZeroUsize::new(n);
        cuda.host_bytes = 2 * cuda.staging_bytes + n - 1;
        assert!(cpu.cuda_config(&cuda).is_err());
        cuda.host_bytes += 1;
        assert!(cpu.cuda_config(&cuda).is_ok());
    }
}
