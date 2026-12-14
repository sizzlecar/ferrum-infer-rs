use super::{
    configuration::{FastH3Configuration, Input, Output, Serving},
    VideoProductError,
};
use anyhow::{ensure, Context, Result};
#[cfg(feature = "cuda-fast-h3")]
use ferrum_engine::video_generation::fast_h3::{
    assets::FastH3Assets,
    composition::{FastH3Pipeline, FastH3PipelineLimits},
};
use ferrum_engine::video_generation::{
    wan_animate2::assets::WanAssets, VideoGeometryDefaults, VideoPipeline, VideoServiceConfig,
};
use ferrum_models::video_input::VideoInputCodec;
use serde::Deserialize;
use std::{fs::File, io::Read, path::Path};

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
    pub(super) source: ferrum_engine::video_generation::wan_animate2::assets::WanAssetPaths,
    #[serde(default)]
    inference: ferrum_engine::video_generation::wan_animate2::assets::WanPipelineOptions,
    #[serde(default)]
    geometry_profiles: ferrum_engine::video_generation::wan_animate2::assets::WanGeometryProfiles,
    #[cfg_attr(
        not(feature = "cuda"),
        allow(
            dead_code,
            reason = "the CUDA settings remain part of the typed document on every build"
        )
    )]
    cuda: ferrum_engine::video_generation::VideoCudaRuntimeConfig,
    #[serde(default)]
    serving: Serving,
    #[serde(default)]
    input: Input,
    output: Output,
}

impl WanAnimate2Configuration {
    fn assets(&self) -> Result<WanAssets> {
        WanAssets::open(&self.source).map_err(|error| anyhow::anyhow!(
            "incompatible Wan Animate-2 checkpoint: {error:#}. Check DiT ({}), UMT5 ({}), CLIP Vision ({}) and VAE ({}), or specify --video-config FILE",
            self.source.diffusion_model.display(), self.source.text_encoder.display(),
            self.source.clip_vision.display(), self.source.vae.display(),
        ))
    }

    fn parse(data: &[u8]) -> Result<Self> {
        let config: Self =
            serde_json::from_slice(data).context("invalid Wan Animate-2 product document")?;
        ensure!(
            !config.model.trim().is_empty(),
            "video model name must be nonempty"
        );
        config.source.validate()?;
        config.geometry_profiles.validate(config.inference)?;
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
    /// Reuse the shipped typed templates, substituting only installation paths.
    /// This keeps the selected precision, geometry, admission and retention
    /// policies identical to an explicit configuration.
    pub(super) fn fast_h3_directory(root: &Path, output: &Path) -> Result<Self> {
        let mut config = FastH3Configuration::parse(super::preset::FAST_H3_5090)?;
        config.source = super::configuration::Source::ModelDirectory {
            path: root.to_owned(),
        };
        config.output.directory = output.to_owned();
        config.output.validate()?;
        Ok(Self::FastH3(config))
    }

    pub(super) fn wan_directory(root: &Path, output: &Path) -> Result<Self> {
        let mut config = WanAnimate2Configuration::parse(super::preset::WAN_5090)?;
        // The example's component paths describe the standard Comfy layout.
        // Do not glob or select other precisions from a shared checkpoint tree.
        let paths = &mut config.source;
        for path in [
            &mut paths.diffusion_model,
            &mut paths.text_encoder,
            &mut paths.clip_vision,
            &mut paths.vae,
        ] {
            let component = path
                .strip_prefix("/opt/ferrum/models")
                .context("invalid Wan preset component layout")?;
            *path = root.join(component);
        }
        config.output.directory = output.to_owned();
        config.output.validate()?;
        Ok(Self::WanAnimate2(config))
    }

    pub(super) fn cuda(&self) -> &ferrum_engine::video_generation::VideoCudaRuntimeConfig {
        match self {
            Self::FastH3(config) => &config.cuda,
            Self::WanAnimate2(config) => &config.cuda,
        }
    }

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
                c.cuda = c.geometry_profiles.cuda_config(c.inference, &c.cuda)?;
                Ok(())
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
    /// Use the same read-only archive/shape and tokenizer validators as the
    /// worker. Do not construct a GPU pipeline or materialize the model.
    pub(super) fn check_assets(&self) -> Result<()> {
        match self {
            Self::WanAnimate2(config) => config.assets().map(drop),
            #[cfg(feature = "cuda-fast-h3")]
            Self::FastH3(config) => fast_h3_assets(config).map(drop),
            #[cfg(not(feature = "cuda-fast-h3"))]
            Self::FastH3(_) => anyhow::bail!("FastH3 video requires the cuda-fast-h3 feature"),
        }
    }

    pub(super) fn open(&self, input: VideoInputCodec) -> Result<VideoPipeline, VideoProductError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::WanAnimate2(c) => {
                use ferrum_engine::video_generation::wan_animate2::pipeline;
                let assets = std::sync::Arc::new(c.assets()?);
                pipeline::open_with_profiles(
                    assets,
                    &c.cuda,
                    c.inference,
                    c.geometry_profiles.clone(),
                    input,
                )
                .map_err(|e| VideoProductError::retain_error("Wan Animate-2 startup", e))
            }
            #[cfg(not(feature = "cuda"))]
            Self::WanAnimate2(_) => {
                Err(anyhow::anyhow!("Wan Animate-2 requires the cuda feature").into())
            }
            #[cfg(feature = "cuda-fast-h3")]
            Self::FastH3(c) => {
                let (assets, limits) = fast_h3_assets(c)?;
                FastH3Pipeline::new(std::sync::Arc::new(assets), c.cuda.clone(), limits, input)
                    .map(FastH3Pipeline::into_video_pipeline)
                    .map_err(|error| VideoProductError::retain_error("FastH3 startup", error))
            }
            #[cfg(not(feature = "cuda-fast-h3"))]
            Self::FastH3(_) => {
                let _ = input;
                Err(anyhow::anyhow!("FastH3 video requires the cuda-fast-h3 feature").into())
            }
        }
    }
}

#[cfg(feature = "cuda-fast-h3")]
fn fast_h3_assets(config: &FastH3Configuration) -> Result<(FastH3Assets, FastH3PipelineLimits)> {
    let mut limits = FastH3PipelineLimits::rtx5090();
    limits.conditioning.reuse = config.conditioning_reuse;
    limits.video_decoder_tile_batch = config.video_decoder_tile_batch;
    limits.video_postprocessing = config.video_postprocessing;
    limits.denoiser_residency = config.denoiser_residency;
    limits.prediction_handoff = config.prediction_handoff;
    limits.feed_forward_chunk_rows = config.feed_forward_chunk_rows;
    limits.feed_forward_partition = config.feed_forward_partition;
    limits.maximum_plan_nodes = config.maximum_plan_nodes.get();
    let assets = FastH3Assets::load(&config.source.paths(), limits.asset_limits()).map_err(
        |error| anyhow::anyhow!("incompatible FastH3 Ref2VA/NVFP4 checkpoint: {error:#}. Restore the expected components or specify --video-config FILE"),
    )?;
    Ok((assets, limits))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn serving_accepts_a_positive_reference_download_limit_and_defaults_to_serial() {
        let parse = |json: &str| serde_json::from_str::<Serving>(json);
        assert_eq!(parse("{}").unwrap().reference_download_concurrency.get(), 1);
        assert_eq!(
            parse(r#"{"reference_download_concurrency":2}"#)
                .unwrap()
                .reference_download_concurrency
                .get(),
            2
        );
        assert!(parse(r#"{"reference_download_concurrency":0}"#).is_err());
    }

    #[test]
    fn wan_profiles_follow_request_geometry_on_a_shared_registration_budget() {
        use ferrum_engine::video_generation::wan_animate2::assets::WanPoseCacheConfig;
        use ferrum_models::wan::animate2::block::WanRotaryFrequencyLayout;
        let preset = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("examples/config/wan-animate-2-rtx5090.json");
        let VideoProductDocument::WanAnimate2(mut config) =
            VideoProductDocument::load(&preset).unwrap()
        else {
            panic!("expected a Wan Animate-2 product configuration");
        };
        config.cuda.cudnn_library = Some("/fixture/libcudnn.so".into());
        let profile = |w, h, f| config.geometry_profiles.select(config.inference, w, h, f);
        for (w, h, f, window, bytes, resident) in [
            (480, 832, 81, None, 7usize << 30, true),
            (1024, 576, 121, Some((9, 3)), 20 << 30, false),
            (480, 832, 121, Some((21, 8)), 13 << 30, false),
            (480, 832, 9, None, 7 << 30, true),
            (480, 832, 81, None, 7 << 30, true),
        ] {
            let options = profile(w, h, f);
            assert_eq!(
                options
                    .sampling
                    .context_window
                    .map(|w| (w.length, w.overlap)),
                window
            );
            assert_eq!(options.retain_dit_between_requests, resident);
            let landscape = (w, h, f) == (1024, 576, 121);
            assert_eq!(
                options.rotary_frequency_layout,
                if landscape {
                    WanRotaryFrequencyLayout::PerAxis
                } else {
                    WanRotaryFrequencyLayout::PerToken
                }
            );
            assert_eq!(options.retain_projected_context, landscape);
            let cache_motion = landscape || (w, h, f) == (480, 832, 81);
            assert_eq!(
                options.neutral_motion_cache_bytes,
                if cache_motion { 32 << 20 } else { 0 }
            );
            assert_eq!(
                options.vae_convolution_workspace_bytes,
                landscape.then_some(2 << 30)
            );
            let tuned_decoder = matches!((w, h, f), (1024, 576, 121) | (480, 832, 81));
            assert_eq!(
                options.vae_decode_convolution_workspace_bytes,
                tuned_decoder.then_some(2 << 30)
            );
            assert_eq!(
                options.vae_decode_spatial_attention,
                tuned_decoder.then_some(ferrum_types::SpatialAttentionProfile::CublasF32)
            );
            assert_eq!(
                options.vae_spatial_attention,
                if landscape {
                    ferrum_types::SpatialAttentionProfile::CublasF32
                } else {
                    ferrum_types::SpatialAttentionProfile::OnlineF32
                }
            );
            match options.pose_cache {
                WanPoseCacheConfig::Cpu { capacity_bytes, .. } if window.is_some() => {
                    assert_eq!(capacity_bytes, bytes)
                }
                WanPoseCacheConfig::Gpu {
                    capacity_bytes,
                    forward_residual,
                    ..
                } if window.is_none() => {
                    assert_eq!(capacity_bytes, bytes);
                    assert_eq!(forward_residual, (w, h, f) == (480, 832, 81));
                }
                other => panic!("unexpected pose cache {other:?}"),
            }
        }
        let mut cuda = config
            .geometry_profiles
            .cuda_config(config.inference, &config.cuda)
            .unwrap();
        assert_eq!(cuda.pinned_tensor_input_bytes.unwrap().get(), 20usize << 30);
        cuda.pinned_tensor_input_bytes = std::num::NonZeroUsize::new((20usize << 30) - 1);
        assert!(config
            .geometry_profiles
            .cuda_config(config.inference, &cuda)
            .is_err());

        let mut document: serde_json::Value =
            serde_json::from_reader(File::open(preset).unwrap()).unwrap();
        let parse = |value: &serde_json::Value| {
            WanAnimate2Configuration::parse(&serde_json::to_vec(value).unwrap())
        };
        let entry = document["geometry_profiles"][0].clone();
        document["geometry_profiles"] = serde_json::json!([entry, entry]);
        assert!(parse(&document).is_err());
        document["geometry_profiles"] = serde_json::json!([entry]);
        document["geometry_profiles"][0]["num_frames"] = 120.into();
        assert!(parse(&document).is_err());
        document["geometry_profiles"][0]["num_frames"] = 121.into();
        document["geometry_profiles"][0]["context_window"]["overlap"] = 9.into();
        assert!(parse(&document).is_err());
        document
            .as_object_mut()
            .unwrap()
            .remove("geometry_profiles");
        let legacy = parse(&document).unwrap();
        assert!(legacy
            .geometry_profiles
            .select(legacy.inference, 1024, 576, 121)
            .sampling
            .context_window
            .is_none());
    }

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
        let mut wan: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../examples/config/wan-animate-2-rtx5090.json"
        ))
        .unwrap();
        wan["model"] = "arbitrary-alias".into();
        write(&wan);
        let wan = VideoProductDocument::load(&path).unwrap();
        let settings = wan.product().unwrap();
        assert_eq!(settings.defaults.num_frames, 81);
        assert_eq!(settings.service.service().max_num_seqs, 1);
    }
}
