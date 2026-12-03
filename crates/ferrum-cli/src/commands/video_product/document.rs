use super::{
    configuration::{FastH3Configuration, Input, Output, Serving},
    VideoProductError,
};
use anyhow::{ensure, Context, Result};
use ferrum_engine::video_generation::{VideoGeometryDefaults, VideoPipeline, VideoServiceConfig};
use ferrum_models::video_input::VideoInputCodec;
use serde::Deserialize;
use std::{
    fs::File,
    io::Read,
    path::{Path, PathBuf},
};

#[derive(Deserialize, Default)]
pub(super) enum FastH3Architecture {
    #[default]
    #[serde(rename = "fast_h3")]
    FastH3,
}

#[derive(Deserialize, Default)]
enum Architecture {
    #[default]
    #[serde(rename = "fast_h3")]
    FastH3,
    #[serde(rename = "wan_animate_2")]
    WanAnimate2,
}

#[derive(Deserialize)]
enum WanArchitecture {
    #[serde(rename = "wan_animate_2")]
    Animate2,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct WanAnimate2Configuration {
    #[serde(rename = "architecture")]
    _architecture: WanArchitecture,
    model: String,
    source: ferrum_engine::video_generation::wan_animate2::assets::WanAssetPaths,
    #[serde(default)]
    inference: ferrum_engine::video_generation::wan_animate2::assets::WanPipelineOptions,
    cuda: ferrum_engine::video_generation::VideoCudaRuntimeConfig,
    #[serde(default)]
    serving: Serving,
    #[serde(default)]
    input: Input,
    output: Output,
}

impl WanAnimate2Configuration {
    fn parse(data: &[u8]) -> Result<Self> {
        let config: Self =
            serde_json::from_slice(data).context("invalid Wan Animate-2 product document")?;
        ensure!(
            !config.model.trim().is_empty(),
            "video model name must be nonempty"
        );
        config.source.validate()?;
        config.inference.validate()?;
        config.output.validate()?;
        Ok(config)
    }
}

pub(super) enum VideoProductDocument {
    FastH3(FastH3Configuration),
    WanAnimate2(WanAnimate2Configuration),
}

pub(super) struct VideoProductSettings<'a> {
    pub model: &'a str,
    pub input: &'a Input,
    pub output: &'a Output,
    pub serving: &'a Serving,
    pub service: VideoServiceConfig,
    pub defaults: VideoGeometryDefaults,
    pub audio_profiles: &'static [Option<u32>],
}

impl VideoProductDocument {
    pub(super) fn load(path: &Path) -> Result<Self> {
        #[derive(Deserialize)]
        struct Declaration {
            #[serde(default)]
            architecture: Architecture,
        }
        let mut data = Vec::new();
        File::open(path)?
            .take(1024 * 1024 + 1)
            .read_to_end(&mut data)?;
        ensure!(
            data.len() <= 1024 * 1024,
            "video configuration exceeds 1 MiB"
        );
        let declaration: Declaration =
            serde_json::from_slice(&data).context("invalid video architecture declaration")?;
        let doc = match declaration.architecture {
            Architecture::WanAnimate2 => Self::WanAnimate2(WanAnimate2Configuration::parse(&data)?),
            Architecture::FastH3 => Self::FastH3(FastH3Configuration::parse(&data)?),
        };
        doc.product()?;
        Ok(doc)
    }
    pub(super) fn prepare_backend(&mut self) -> Result<()> {
        match self {
            #[cfg(feature = "cuda-fast-h3")]
            Self::FastH3(c) => {
                c.cuda
                    .resolve_cudnn(|| crate::commands::cudnn_library::resolve(None))?;
                c.cuda.validate()
            }
            #[cfg(not(feature = "cuda-fast-h3"))]
            Self::FastH3(_) => anyhow::bail!("FastH3 video requires the cuda-fast-h3 feature"),
            #[cfg(feature = "cuda")]
            Self::WanAnimate2(c) => {
                c.cuda
                    .resolve_cudnn(|| crate::commands::cudnn_library::resolve(None))?;
                c.cuda.validate()
            }
            #[cfg(not(feature = "cuda"))]
            Self::WanAnimate2(_) => {
                anyhow::bail!("Wan Animate-2 requires the cuda feature")
            }
        }
    }
    pub(super) fn product(&self) -> Result<VideoProductSettings<'_>> {
        match self {
            Self::FastH3(c) => Ok(VideoProductSettings {
                model: &c.model,
                input: &c.input,
                output: &c.output,
                serving: &c.serving,
                service: c.serving.service_config(
                    2,
                    false,
                    ferrum_engine::video_generation::fast_h3::REFERENCE_LIMITS,
                )?,
                audio_profiles: &[Some(32_000)],
                defaults: ferrum_engine::video_generation::fast_h3::GEOMETRY_DEFAULTS,
            }),
            Self::WanAnimate2(c) => Ok(VideoProductSettings {
                model: &c.model,
                input: &c.input,
                output: &c.output,
                serving: &c.serving,
                service: c.serving.service_config(
                    1,
                    true,
                    ferrum_engine::video_generation::wan_animate2::REFERENCE_LIMITS,
                )?,
                defaults: ferrum_engine::video_generation::wan_animate2::GEOMETRY_DEFAULTS,
                audio_profiles: &[None, Some(48_000)],
            }),
        }
    }
    pub(super) fn open(&self, input: VideoInputCodec) -> Result<VideoPipeline, VideoProductError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::WanAnimate2(c) => {
                use ferrum_engine::video_generation::wan_animate2::{assets::WanAssets, pipeline};
                let assets = std::sync::Arc::new(WanAssets::open(&c.source)?);
                pipeline::open(assets, &c.cuda, c.inference, input)
                    .map_err(|e| VideoProductError::retain_error("Wan Animate-2 startup", e))
            }
            #[cfg(not(feature = "cuda"))]
            Self::WanAnimate2(_) => {
                Err(anyhow::anyhow!("Wan Animate-2 requires the cuda feature").into())
            }
            #[cfg(feature = "cuda-fast-h3")]
            Self::FastH3(c) => open_fast_h3(c, input),
            #[cfg(not(feature = "cuda-fast-h3"))]
            Self::FastH3(_) => {
                let _ = input;
                Err(anyhow::anyhow!("FastH3 video requires the cuda-fast-h3 feature").into())
            }
        }
    }
}

#[cfg(feature = "cuda-fast-h3")]
fn open_fast_h3(
    config: &FastH3Configuration,
    input: ferrum_models::video_input::VideoInputCodec,
) -> Result<VideoPipeline, VideoProductError> {
    use ferrum_engine::video_generation::fast_h3::{
        assets::FastH3Assets,
        composition::{FastH3Pipeline, FastH3PipelineLimits},
    };
    use std::sync::Arc;
    let mut limits = FastH3PipelineLimits::rtx5090();
    limits.conditioning.reuse = config.conditioning_reuse;
    limits.video_decoder_tile_batch = config.video_decoder_tile_batch;
    limits.video_postprocessing = config.video_postprocessing;
    limits.denoiser_residency = config.denoiser_residency;
    limits.prediction_handoff = config.prediction_handoff;
    limits.feed_forward_chunk_rows = config.feed_forward_chunk_rows;
    limits.feed_forward_partition = config.feed_forward_partition;
    limits.maximum_plan_nodes = config.maximum_plan_nodes.get();
    let assets = Arc::new(FastH3Assets::load(
        &config.source.paths(),
        limits.asset_limits(),
    )?);
    FastH3Pipeline::new(assets, config.cuda.clone(), limits, input)
        .map(FastH3Pipeline::into_video_pipeline)
        .map_err(|error| VideoProductError::retain_error("FastH3 startup", error))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn architecture_selects_geometry_and_requires_its_own_source_schema() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("video.json");
        let mut doc: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../examples/config/fast-h3-video-cuda.json"
        ))
        .unwrap();
        let write = |doc: &serde_json::Value| {
            std::fs::write(&path, serde_json::to_vec(doc).unwrap()).unwrap()
        };
        write(&doc);
        let legacy = VideoProductDocument::load(&path).unwrap();
        assert_eq!(legacy.product().unwrap().defaults.num_frames, 124);
        doc["architecture"] = "wan_animate_2".into();
        write(&doc);
        assert!(VideoProductDocument::load(&path).is_err());
        let wan = serde_json::json!({"architecture":"wan_animate_2", "model":"arbitrary-alias", "cuda":doc["cuda"],
            "source":{"diffusion_model":"dit", "text_encoder":"text", "clip_vision":"clip", "vae":"vae"},
            "output":doc["output"], "serving":{}});
        write(&wan);
        let wan = VideoProductDocument::load(&path).unwrap();
        let settings = wan.product().unwrap();
        assert_eq!(settings.defaults.num_frames, 81);
        assert_eq!(settings.service.service().max_num_seqs, 1);
    }
}
