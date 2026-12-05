//! Typed safetensors inputs and request policy for the Wan video family.
use anyhow::{ensure, Context, Result};
#[cfg(any(feature = "cuda", test))]
use ferrum_models::wan::vae::WanVaeDirection;
use ferrum_models::{
    clip_vision::ClipVisionCheckpoint,
    umt5_text::Umt5XxlCheckpoint,
    wan::{
        animate2::{
            block::WanRotaryFrequencyLayout, pose_cache::PoseCacheDtype,
            sampling::WanSamplingConfig, WanAnimate2Checkpoint,
        },
        vae::WanVaeCheckpoint,
    },
};
use ferrum_quantization::{SafetensorsArchive, SafetensorsMappingPolicy};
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
    dit: Arc<WanAnimate2Checkpoint>,
    text: Arc<Umt5XxlCheckpoint>,
    vision: Arc<SafetensorsArchive>,
    vae: Arc<SafetensorsArchive>,
}
impl WanAssets {
    pub fn diffusion_model(&self) -> &Arc<WanAnimate2Checkpoint> {
        &self.dit
    }

    pub fn text_encoder(&self) -> &Arc<Umt5XxlCheckpoint> {
        &self.text
    }

    pub fn clip_vision(&self) -> &Arc<SafetensorsArchive> {
        &self.vision
    }

    pub fn vae(&self) -> &SafetensorsArchive {
        &self.vae
    }

    pub fn open(paths: &WanAssetPaths) -> Result<Self> {
        paths.validate()?;
        fn open(path: &Path, policy: SafetensorsMappingPolicy) -> Result<SafetensorsArchive> {
            SafetensorsArchive::open_single_file_with_mapping_policy(
                path.parent().unwrap_or_else(|| Path::new(".")),
                path.file_name()
                    .and_then(|n| n.to_str())
                    .context("Wan archive must have a UTF-8 filename")?,
                policy,
            )
            .with_context(|| format!("open Wan component {}", path.display()))
        }
        let vision = Arc::new(open(
            &paths.clip_vision,
            SafetensorsMappingPolicy::ScopedMaterialization,
        )?);
        ClipVisionCheckpoint::new(&vision)?;
        let vae = Arc::new(open(&paths.vae, SafetensorsMappingPolicy::Shared)?);
        WanVaeCheckpoint::new(&vae)?;
        Ok(Self {
            dit: Arc::new(WanAnimate2Checkpoint::new(Arc::new(open(
                &paths.diffusion_model,
                SafetensorsMappingPolicy::ScopedMaterialization,
            )?))?),
            text: Arc::new(Umt5XxlCheckpoint::from_archive(open(
                &paths.text_encoder,
                SafetensorsMappingPolicy::ScopedMaterialization,
            )?)?),
            vision,
            vae,
        })
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WanPoseReadbackLayout {
    #[default]
    PerLayer,
    Window,
    WindowLookahead,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(tag = "store", rename_all = "snake_case", deny_unknown_fields)]
pub enum WanPoseCacheConfig {
    Off,
    Cpu {
        dtype: PoseCacheDtype,
        capacity_bytes: usize,
        #[serde(default)]
        readback_layout: WanPoseReadbackLayout,
    },
    Gpu {
        dtype: PoseCacheDtype,
        capacity_bytes: usize,
        /// Hand off the BF16 residual directly to the next pose block on a cache miss.
        #[serde(default)]
        forward_residual: bool,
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
            forward_residual: false,
        }
    }
}
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WanPipelineOptions {
    pub sampling: WanSamplingConfig,
    /// Upload decoded F32 matrices or expand original FP8 codes on CUDA before each F32 projection.
    pub umt5_weight_storage: ferrum_models::umt5_text::Umt5WeightStorage,
    pub attention: ferrum_types::WanAttentionProfile,
    pub vae_spatial_attention: ferrum_types::SpatialAttentionProfile,
    pub convrot_output_policy: crate::ConvRotOutputPolicy,
    /// Fuse the two activation casts with F32 affine LayerNorm in wide DiT blocks.
    pub fuse_modulation_layer_norm: bool,
    /// Forward the projected conditioning through read-only device state in one denoising window.
    pub retain_projected_context: bool,
    /// Run the three input VAE sequences on the worker lane used for conditioning.
    pub reuse_worker_for_vae_encode: bool,
    /// Maximum reclaimable Host bytes shared by normalized, unanchored motion-reference latents.
    pub neutral_motion_cache_bytes: usize,
    /// Decode a passthrough soundtrack during the first denoising step when Host credit is available.
    pub overlap_driving_audio_with_denoising: bool,
    /// Run the output VAE on the worker lane that completed denoising.
    pub reuse_worker_for_vae_decode: bool,
    pub pose_cache: WanPoseCacheConfig,
    pub retain_dit_between_requests: bool,
    /// Store Wan rotary frequencies by token row or by each axis coordinate.
    pub rotary_frequency_layout: WanRotaryFrequencyLayout,
    /// Maximum token rows processed by each feed-forward projection tile.
    pub feed_forward_chunk_rows: Option<std::num::NonZeroU32>,
    /// cuDNN BF16 VAE convolution search limit. Omission inherits CUDA workspace_bytes.
    pub vae_convolution_workspace_bytes: Option<u64>,
    /// Optional output-decoder overrides. The conditioning encoder uses the shared VAE settings.
    pub vae_decode_convolution_workspace_bytes: Option<u64>,
    pub vae_decode_spatial_attention: Option<ferrum_types::SpatialAttentionProfile>,
}
impl Default for WanPipelineOptions {
    fn default() -> Self {
        Self {
            sampling: Default::default(),
            umt5_weight_storage: Default::default(),
            attention: Default::default(),
            vae_spatial_attention: Default::default(),
            convrot_output_policy: crate::ConvRotOutputPolicy::Separate,
            retain_projected_context: false,
            fuse_modulation_layer_norm: cfg!(feature = "cuda-layer-norm-f32-affine-bf16-io"),
            reuse_worker_for_vae_encode: false,
            neutral_motion_cache_bytes: 0,
            overlap_driving_audio_with_denoising: false,
            reuse_worker_for_vae_decode: false,
            pose_cache: Default::default(),
            retain_dit_between_requests: true,
            feed_forward_chunk_rows: None,
            rotary_frequency_layout: WanRotaryFrequencyLayout::default(),
            vae_convolution_workspace_bytes: None,
            vae_decode_convolution_workspace_bytes: None,
            vae_decode_spatial_attention: None,
        }
    }
}
#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct WanVaePolicy {
    pub workspace_bytes: u64,
    pub spatial_attention: ferrum_types::SpatialAttentionProfile,
}

impl WanPipelineOptions {
    #[cfg(any(feature = "cuda", test))]
    pub(super) fn first_pose_window(
        self,
        layout: ferrum_models::wan::animate2::conditioning::Animate2LatentLayout,
        start: f32,
        end: f32,
    ) -> Result<Option<ferrum_models::wan::animate2::sampling::FirstPoseWindow>> {
        match self.pose_cache {
            WanPoseCacheConfig::Cpu {
                dtype: PoseCacheDtype::Int8ConvRot,
                readback_layout: WanPoseReadbackLayout::WindowLookahead,
                ..
            } => self.sampling.first_pose_window(layout, start, end),
            _ => Ok(None),
        }
    }

    #[cfg(any(feature = "cuda", test))]
    pub(super) fn vae_policy(
        self,
        direction: WanVaeDirection,
        default_workspace: u64,
    ) -> WanVaePolicy {
        let shared = WanVaePolicy {
            workspace_bytes: self
                .vae_convolution_workspace_bytes
                .unwrap_or(default_workspace),
            spatial_attention: self.vae_spatial_attention,
        };
        match direction {
            WanVaeDirection::Encode => shared,
            WanVaeDirection::Decode => WanVaePolicy {
                workspace_bytes: self
                    .vae_decode_convolution_workspace_bytes
                    .unwrap_or(shared.workspace_bytes),
                spatial_attention: self
                    .vae_decode_spatial_attention
                    .unwrap_or(shared.spatial_attention),
            },
        }
    }

    pub fn validate(self) -> Result<()> {
        self.sampling.validate()?;
        ensure!(
            !self.fuse_modulation_layer_norm
                || cfg!(feature = "cuda-layer-norm-f32-affine-bf16-io"),
            "fused Wan modulation LayerNorm requires feature cuda-layer-norm-f32-affine-bf16-io"
        );
        if let WanPoseCacheConfig::Cpu {
            readback_layout: WanPoseReadbackLayout::Window | WanPoseReadbackLayout::WindowLookahead,
            dtype,
            ..
        } = self.pose_cache
        {
            ensure!(
                dtype == PoseCacheDtype::Int8ConvRot,
                "whole-window pose readback requires a CPU INT8 ConvRot cache"
            );
        }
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

/// Memory and temporal policy for requests matching one output geometry.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
struct WanGeometryProfile {
    width: u32,
    height: u32,
    num_frames: u32,
    vae_spatial_attention: Option<ferrum_types::SpatialAttentionProfile>,
    vae_convolution_workspace_bytes: Option<u64>,
    vae_decode_convolution_workspace_bytes: Option<u64>,
    vae_decode_spatial_attention: Option<ferrum_types::SpatialAttentionProfile>,
    reuse_worker_for_vae_encode: Option<bool>,
    neutral_motion_cache_bytes: Option<usize>,
    retain_projected_context: Option<bool>,
    rotary_frequency_layout: Option<WanRotaryFrequencyLayout>,
    overlap_driving_audio_with_denoising: Option<bool>,
    reuse_worker_for_vae_decode: Option<bool>,
    context_window: Option<ferrum_models::wan::animate2::sampling::WanContextWindow>,
    pose_cache: WanPoseCacheConfig,
    retain_dit_between_requests: bool,
}

impl WanGeometryProfile {
    fn geometry(self) -> (u32, u32, u32) {
        (self.width, self.height, self.num_frames)
    }

    fn apply(self, mut options: WanPipelineOptions) -> WanPipelineOptions {
        options.vae_decode_convolution_workspace_bytes = self
            .vae_decode_convolution_workspace_bytes
            .or(self.vae_convolution_workspace_bytes)
            .or(options.vae_decode_convolution_workspace_bytes);
        options.vae_decode_spatial_attention = self
            .vae_decode_spatial_attention
            .or(self.vae_spatial_attention)
            .or(options.vae_decode_spatial_attention);
        options.vae_convolution_workspace_bytes = self
            .vae_convolution_workspace_bytes
            .or(options.vae_convolution_workspace_bytes);
        options.vae_spatial_attention = self
            .vae_spatial_attention
            .unwrap_or(options.vae_spatial_attention);
        options.reuse_worker_for_vae_encode = self
            .reuse_worker_for_vae_encode
            .unwrap_or(options.reuse_worker_for_vae_encode);
        options.rotary_frequency_layout = self
            .rotary_frequency_layout
            .unwrap_or(options.rotary_frequency_layout);
        options.retain_projected_context = self
            .retain_projected_context
            .unwrap_or(options.retain_projected_context);
        options.neutral_motion_cache_bytes = self
            .neutral_motion_cache_bytes
            .unwrap_or(options.neutral_motion_cache_bytes);
        options.overlap_driving_audio_with_denoising = self
            .overlap_driving_audio_with_denoising
            .unwrap_or(options.overlap_driving_audio_with_denoising);
        options.reuse_worker_for_vae_decode = self
            .reuse_worker_for_vae_decode
            .unwrap_or(options.reuse_worker_for_vae_decode);
        options.sampling.context_window = self.context_window;
        options.pose_cache = self.pose_cache;
        options.retain_dit_between_requests = self.retain_dit_between_requests;
        options
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(transparent)]
pub struct WanGeometryProfiles(Vec<WanGeometryProfile>);

impl WanGeometryProfiles {
    pub fn validate(&self, base: WanPipelineOptions) -> Result<()> {
        use ferrum_models::wan::animate2::conditioning::Animate2LatentLayout;
        base.validate()?;
        let mut seen = std::collections::HashSet::new();
        for profile in &self.0 {
            let (width, height, frames) = profile.geometry();
            ensure!(
                seen.insert(profile.geometry()),
                "duplicate Wan geometry profile {width}x{height}x{frames}"
            );
            Animate2LatentLayout::from_video(width as usize, height as usize, frames as usize)?;
            profile.apply(base).validate()?;
        }
        Ok(())
    }

    pub fn select(
        &self,
        base: WanPipelineOptions,
        width: u32,
        height: u32,
        frames: u32,
    ) -> WanPipelineOptions {
        self.0
            .iter()
            .find(|profile| profile.geometry() == (width, height, frames))
            .map_or(base, |profile| profile.apply(base))
    }

    fn pipeline_options(
        &self,
        base: WanPipelineOptions,
    ) -> impl Iterator<Item = WanPipelineOptions> + '_ {
        std::iter::once(base).chain(self.0.iter().map(move |profile| profile.apply(base)))
    }

    #[cfg(any(feature = "cuda", test))]
    pub(super) fn vae_policies(
        &self,
        base: WanPipelineOptions,
        default_workspace: u64,
    ) -> std::collections::BTreeSet<WanVaePolicy> {
        self.pipeline_options(base)
            .flat_map(|options| {
                [WanVaeDirection::Encode, WanVaeDirection::Decode]
                    .map(|direction| options.vae_policy(direction, default_workspace))
            })
            .collect()
    }

    pub(super) fn convolution_workspace_limits(&self, base: WanPipelineOptions) -> Vec<u64> {
        let limits: std::collections::BTreeSet<_> = self
            .pipeline_options(base)
            .flat_map(|options| {
                [
                    options.vae_convolution_workspace_bytes,
                    options.vae_decode_convolution_workspace_bytes,
                ]
            })
            .flatten()
            .collect();
        limits.into_iter().collect()
    }

    /// One serial lane shares the registration budget across request-local CPU stores.
    pub fn cuda_config(
        &self,
        base: WanPipelineOptions,
        cuda: &crate::video_generation::VideoCudaRuntimeConfig,
    ) -> Result<crate::video_generation::VideoCudaRuntimeConfig> {
        self.validate(base)?;
        for limit in self.convolution_workspace_limits(base) {
            ensure!(
                limit < cuda.device_bytes && limit < isize::MAX as u64,
                "Wan VAE convolution workspace {limit} must fit within the CUDA device budget {}",
                cuda.device_bytes
            );
        }
        let largest_cpu = std::iter::once(base.pose_cache)
            .chain(self.0.iter().map(|profile| profile.pose_cache))
            .filter_map(|policy| match policy {
                WanPoseCacheConfig::Cpu { capacity_bytes, .. } => Some((capacity_bytes, policy)),
                _ => None,
            })
            .max_by_key(|(bytes, _)| *bytes);
        largest_cpu
            .map_or(WanPoseCacheConfig::Off, |(_, policy)| policy)
            .cuda_config(cuda)
    }
}

#[cfg(test)]
mod pin_tests {
    use super::*;
    #[test]
    fn first_pose_registration_uses_selected_cpu_policy_and_the_real_active_context() {
        use ferrum_models::wan::animate2::{
            conditioning::Animate2LatentLayout, sampling::WanContextWindow,
        };
        let layout = Animate2LatentLayout::from_video(1024, 576, 121).unwrap();
        let mut options = WanPipelineOptions::default();
        options.sampling.context_window = Some(WanContextWindow {
            length: 9,
            overlap: 3,
        });
        let cpu = |readback_layout| WanPoseCacheConfig::Cpu {
            dtype: PoseCacheDtype::Int8ConvRot,
            capacity_bytes: 20 << 30,
            readback_layout,
        };
        for policy in [
            options.pose_cache,
            WanPoseCacheConfig::Off,
            cpu(WanPoseReadbackLayout::PerLayer),
            cpu(WanPoseReadbackLayout::Window),
        ] {
            options.pose_cache = policy;
            assert!(options
                .first_pose_window(layout, 0.0, 1.0)
                .unwrap()
                .is_none());
        }
        options.pose_cache = cpu(WanPoseReadbackLayout::WindowLookahead);
        let first = options
            .first_pose_window(layout, 0.0, 1.0)
            .unwrap()
            .unwrap();
        assert_eq!(first.frames, 0..8);
        assert_eq!(first.tokens_per_frame, 2304);
        assert!(options
            .first_pose_window(layout, 0.2, 1.0)
            .unwrap()
            .is_none());
        options.sampling.context_window = None;
        assert!(options
            .first_pose_window(layout, 0.0, 1.0)
            .unwrap()
            .is_none());
    }

    #[test]
    fn umt5_storage_preserves_default_and_rejects_unknown_modes() {
        use ferrum_models::umt5_text::Umt5WeightStorage;
        for (json, storage) in [
            (r#"{}"#, Umt5WeightStorage::ExpandedF32),
            (
                r#"{"umt5_weight_storage":"compact_fp8"}"#,
                Umt5WeightStorage::CompactFp8,
            ),
        ] {
            let config: WanPipelineOptions = serde_json::from_str(json).unwrap();
            assert_eq!(config.umt5_weight_storage, storage);
        }
        assert!(
            serde_json::from_str::<WanPipelineOptions>(r#"{"umt5_weight_storage":"fp16"}"#)
                .is_err()
        );
    }

    #[test]
    fn gpu_pose_cache_selects_residual_forwarding_per_geometry() {
        let base = WanPipelineOptions::default();
        let on = |options: WanPipelineOptions| {
            matches!(
                options.pose_cache,
                WanPoseCacheConfig::Gpu {
                    forward_residual: true,
                    ..
                }
            )
        };
        let profiles: WanGeometryProfiles = serde_json::from_value(serde_json::json!([
            {"width":32,"height":48,"num_frames":5,"retain_dit_between_requests":false,
             "pose_cache":{"store":"gpu","dtype":"int8_convrot","capacity_bytes":33554432,"forward_residual":true}},
            {"width":48,"height":32,"num_frames":5,"retain_dit_between_requests":false,
             "pose_cache":{"store":"gpu","dtype":"bf16","capacity_bytes":33554432}}
        ])).unwrap();
        assert!(on(profiles.select(base, 32, 48, 5)));
        assert!(!on(profiles.select(base, 48, 32, 5)));
        assert!(!on(profiles.select(base, 64, 64, 5)));
    }

    #[test]
    fn retained_projected_context_is_opt_in() {
        let original = WanPipelineOptions::default();
        assert!(!original.retain_projected_context);
        let retained: WanPipelineOptions =
            serde_json::from_str(r#"{"retain_projected_context":true}"#).unwrap();
        assert!(retained.retain_projected_context);
        retained.validate().unwrap();
        let profiles: WanGeometryProfiles = serde_json::from_value(serde_json::json!([
            {"width":32,"height":48,"num_frames":5,"pose_cache":{"store":"off"},"retain_dit_between_requests":false,"retain_projected_context":true},
            {"width":48,"height":32,"num_frames":5,"pose_cache":{"store":"off"},"retain_dit_between_requests":false,"retain_projected_context":false},
            {"width":48,"height":48,"num_frames":5,"pose_cache":{"store":"off"},"retain_dit_between_requests":false}
        ])).unwrap();
        for base in [original, retained] {
            assert!(profiles.select(base, 32, 48, 5).retain_projected_context);
            assert!(!profiles.select(base, 48, 32, 5).retain_projected_context);
            assert_eq!(
                profiles.select(base, 48, 48, 5).retain_projected_context,
                base.retain_projected_context
            );
            assert_eq!(
                profiles.select(base, 64, 64, 5).retain_projected_context,
                base.retain_projected_context
            );
        }
    }

    #[test]
    fn rotary_frequency_layout_defaults_to_per_token_and_accepts_per_axis() {
        let default: WanPipelineOptions = serde_json::from_str("{}").unwrap();
        assert_eq!(
            default.rotary_frequency_layout,
            WanRotaryFrequencyLayout::PerToken
        );
        let profiles: WanGeometryProfiles = serde_json::from_value(serde_json::json!([
            {"width": 1024, "height": 576, "num_frames": 121, "pose_cache": {"store": "off"},
             "retain_dit_between_requests": false, "rotary_frequency_layout": "per_axis"},
            {"width": 480, "height": 832, "num_frames": 81, "pose_cache": {"store": "off"},
             "retain_dit_between_requests": false, "rotary_frequency_layout": "per_token"}
        ]))
        .unwrap();
        for (value, layout) in [
            ("per_token", WanRotaryFrequencyLayout::PerToken),
            ("per_axis", WanRotaryFrequencyLayout::PerAxis),
        ] {
            let options: WanPipelineOptions = serde_json::from_value(serde_json::json!({
                "rotary_frequency_layout": value
            }))
            .unwrap();
            assert_eq!(options.rotary_frequency_layout, layout);
            assert_eq!(
                profiles
                    .select(options, 1024, 576, 121)
                    .rotary_frequency_layout,
                WanRotaryFrequencyLayout::PerAxis
            );
            assert_eq!(
                profiles
                    .select(options, 480, 832, 81)
                    .rotary_frequency_layout,
                WanRotaryFrequencyLayout::PerToken
            );
            assert_eq!(
                profiles
                    .select(options, 480, 832, 121)
                    .rotary_frequency_layout,
                layout
            );
        }
        assert!(serde_json::from_str::<WanPipelineOptions>(
            r#"{"rotary_frequency_layout":"auto"}"#
        )
        .is_err());
    }

    #[test]
    fn modulation_layer_norm_respects_build_capability_and_explicit_selection() {
        let available = cfg!(feature = "cuda-layer-norm-f32-affine-bf16-io");
        let default: WanPipelineOptions = serde_json::from_str("{}").unwrap();
        assert_eq!(default.fuse_modulation_layer_norm, available);
        for fused in [false, true] {
            let options: WanPipelineOptions = serde_json::from_value(serde_json::json!({
                "fuse_modulation_layer_norm": fused,
            }))
            .unwrap();
            assert_eq!(options.fuse_modulation_layer_norm, fused);
            assert_eq!(options.validate().is_ok(), !fused || available);
        }
    }

    #[test]
    fn driving_audio_overlap_is_opt_in_and_geometry_scoped() {
        let mut options = WanPipelineOptions::default();
        assert!(!options.overlap_driving_audio_with_denoising);
        for (base, value, expected) in [
            (true, None, true),
            (false, Some(true), true),
            (true, Some(false), false),
        ] {
            options.overlap_driving_audio_with_denoising = base;
            let mut profile = serde_json::json!({
                "width": 128, "height": 96, "num_frames": 5,
                "pose_cache": {"store":"off"}, "retain_dit_between_requests": false,
            });
            if let Some(v) = value {
                profile["overlap_driving_audio_with_denoising"] = v.into();
            }
            let profiles: WanGeometryProfiles =
                serde_json::from_value(serde_json::json!([profile])).unwrap();
            assert_eq!(
                profiles
                    .select(options, 128, 96, 5)
                    .overlap_driving_audio_with_denoising,
                expected
            );
            assert_eq!(
                profiles
                    .select(options, 64, 64, 5)
                    .overlap_driving_audio_with_denoising,
                base
            );
        }
    }

    #[test]
    fn input_vae_worker_reuse_is_independent_of_decoder_and_geometry_scoped() {
        assert!(!WanPipelineOptions::default().reuse_worker_for_vae_encode);
        for (base, override_value, expected) in [
            (false, None, false),
            (true, None, true),
            (false, Some(true), true),
            (true, Some(false), false),
        ] {
            let options: WanPipelineOptions = serde_json::from_value(serde_json::json!({
                "reuse_worker_for_vae_encode": base,
                "reuse_worker_for_vae_decode": true,
            }))
            .unwrap();
            let mut geometry = serde_json::json!({
                "width": 128, "height": 96, "num_frames": 5,
                "pose_cache": {"store":"off"}, "retain_dit_between_requests": false,
            });
            if let Some(value) = override_value {
                geometry["reuse_worker_for_vae_encode"] = value.into();
            }
            let profiles: WanGeometryProfiles =
                serde_json::from_value(serde_json::json!([geometry])).unwrap();
            profiles.validate(options).unwrap();
            let matched = profiles.select(options, 128, 96, 5);
            let unmatched = profiles.select(options, 64, 64, 5);
            assert_eq!(matched.reuse_worker_for_vae_encode, expected);
            assert_eq!(unmatched.reuse_worker_for_vae_encode, base);
            assert!(matched.reuse_worker_for_vae_decode && unmatched.reuse_worker_for_vae_decode);
        }
    }

    #[test]
    fn output_vae_worker_reuse_inherits_the_base_or_uses_the_matching_override() {
        let base = WanPipelineOptions::default();
        assert!(!base.reuse_worker_for_vae_decode);
        let geometry = serde_json::json!({
            "width": 128, "height": 96, "num_frames": 5,
            "pose_cache": {"store":"off"}, "retain_dit_between_requests": false
        });
        for (base_enabled, override_enabled, expected) in [
            (false, None, false),
            (true, None, true),
            (true, Some(false), false),
            (false, Some(true), true),
        ] {
            let mut profile = geometry.clone();
            if let Some(value) = override_enabled {
                profile["reuse_worker_for_vae_decode"] = value.into();
            }
            let profiles: WanGeometryProfiles =
                serde_json::from_value(serde_json::json!([profile])).unwrap();
            let options: WanPipelineOptions = serde_json::from_value(
                serde_json::json!({"reuse_worker_for_vae_decode": base_enabled}),
            )
            .unwrap();
            profiles.validate(options).unwrap();
            assert_eq!(
                profiles
                    .select(options, 128, 96, 5)
                    .reuse_worker_for_vae_decode,
                expected
            );
            assert_eq!(
                profiles
                    .select(options, 64, 64, 5)
                    .reuse_worker_for_vae_decode,
                base_enabled
            );
        }
    }

    #[test]
    fn window_readback_requires_cpu_int8_and_is_opt_in() {
        let config = |cache| {
            serde_json::from_value::<WanPipelineOptions>(serde_json::json!({"pose_cache": cache}))
        };
        let mut cache =
            serde_json::json!({"store":"cpu", "dtype":"int8_convrot", "capacity_bytes":4096});
        let old = config(cache.clone()).unwrap();
        assert!(matches!(
            old.pose_cache,
            WanPoseCacheConfig::Cpu {
                readback_layout: WanPoseReadbackLayout::PerLayer,
                ..
            }
        ));
        for layout in ["window", "window_lookahead"] {
            cache["readback_layout"] = layout.into();
            config(cache.clone()).unwrap().validate().unwrap();
            let mut bf16 = cache.clone();
            bf16["dtype"] = "bf16".into();
            assert!(config(bf16).unwrap().validate().is_err());
        }
        cache["store"] = "gpu".into();
        assert!(config(cache).is_err());
    }

    #[test]
    fn spatial_attention_profile_is_independent_of_dit_attention() {
        use ferrum_types::{SpatialAttentionProfile, WanAttentionProfile};
        let original: WanPipelineOptions = serde_json::from_str("{}").unwrap();
        assert_eq!(
            original.vae_spatial_attention,
            SpatialAttentionProfile::OnlineF32
        );
        let selected: WanPipelineOptions =
            serde_json::from_str(r#"{"vae_spatial_attention":"cublas_f32"}"#).unwrap();
        assert_eq!(
            selected.vae_spatial_attention,
            SpatialAttentionProfile::CublasF32
        );
        assert_eq!(selected.attention, WanAttentionProfile::Bf16Sdpa);
        assert!(
            serde_json::from_str::<WanPipelineOptions>(r#"{"vae_spatial_attention":"tf32"}"#)
                .is_err()
        );
    }

    #[test]
    fn convrot_output_is_separate_until_selected() {
        let old: WanPipelineOptions = serde_json::from_str("{}").unwrap();
        assert_eq!(
            old.convrot_output_policy,
            crate::ConvRotOutputPolicy::Separate
        );
        let fused: WanPipelineOptions =
            serde_json::from_str(r#"{"convrot_output_policy":"cutlass_fused"}"#).unwrap();
        assert_eq!(
            fused.convrot_output_policy,
            crate::ConvRotOutputPolicy::CutlassFused
        );
    }

    #[test]
    fn geometry_convolution_workspace_preserves_attention_and_total_capacity() {
        let profiles = |limit: u64| {
            serde_json::from_value::<WanGeometryProfiles>(serde_json::json!([{
                "width": 1024, "height": 576, "num_frames": 121,
                "pose_cache": {"store": "off"}, "retain_dit_between_requests": false,
                "vae_convolution_workspace_bytes": limit
            }]))
        };
        let mut cuda = crate::video_generation::VideoCudaRuntimeConfig::rtx5090(
            "/fixture/cudnn".into(),
            vec![],
        );
        cuda.workspace_bytes = 512 << 20;
        let base: WanPipelineOptions = serde_json::from_str("{}").unwrap();
        let selected = profiles(2 << 30).unwrap();
        let derived = selected.cuda_config(base, &cuda).unwrap();
        assert_eq!(derived.workspace_bytes, cuda.workspace_bytes);
        assert_eq!(derived.device_bytes, cuda.device_bytes);
        assert_eq!(
            selected
                .select(base, 1024, 576, 121)
                .vae_convolution_workspace_bytes
                .unwrap(),
            2 << 30
        );
        assert!(selected
            .select(base, 480, 832, 81)
            .vae_convolution_workspace_bytes
            .is_none());
        assert_eq!(selected.convolution_workspace_limits(base), vec![2 << 30]);
        assert_eq!(
            profiles(cuda.workspace_bytes)
                .unwrap()
                .convolution_workspace_limits(base),
            vec![cuda.workspace_bytes]
        );
        assert!(profiles(cuda.device_bytes)
            .unwrap()
            .cuda_config(base, &cuda)
            .is_err());
        let zero = profiles(0).unwrap();
        assert_eq!(zero.convolution_workspace_limits(base), vec![0]);
        assert_eq!(
            zero.cuda_config(base, &cuda).unwrap().workspace_bytes,
            cuda.workspace_bytes
        );
    }

    #[test]
    fn geometry_spatial_policy_inherits_each_unspecified_setting() {
        use ferrum_types::SpatialAttentionProfile::{CublasF32, OnlineF32};
        let base: WanPipelineOptions = serde_json::from_value(serde_json::json!({
            "vae_spatial_attention": "cublas_f32", "vae_convolution_workspace_bytes": 128
        }))
        .unwrap();
        let profiles: WanGeometryProfiles = serde_json::from_value(serde_json::json!([
            {"width": 32, "height": 32, "num_frames": 5, "pose_cache": {"store": "off"}, "retain_dit_between_requests": false, "vae_spatial_attention": "online_f32"},
            {"width": 32, "height": 48, "num_frames": 5, "pose_cache": {"store": "off"}, "retain_dit_between_requests": false, "vae_convolution_workspace_bytes": 0}
        ])).unwrap();
        let policies = profiles.vae_policies(base, 64);
        for (height, workspace_bytes, spatial_attention) in [
            (32, 128, OnlineF32),
            (48, 0, CublasF32),
            (64, 128, CublasF32),
        ] {
            let selected = profiles
                .select(base, 32, height, 5)
                .vae_policy(WanVaeDirection::Encode, 64);
            assert_eq!(
                selected,
                WanVaePolicy {
                    workspace_bytes,
                    spatial_attention
                }
            );
            assert!(policies.contains(&selected));
        }
    }

    #[test]
    fn decoder_overrides_preserve_encoder_and_register_both_policies() {
        use ferrum_types::SpatialAttentionProfile::{CublasF32, OnlineF32};
        use WanVaeDirection::{Decode, Encode};
        let base: WanPipelineOptions = serde_json::from_value(serde_json::json!({
            "vae_decode_spatial_attention": "cublas_f32",
            "vae_decode_convolution_workspace_bytes": 256
        }))
        .unwrap();
        let profiles: WanGeometryProfiles = serde_json::from_value(serde_json::json!([{
            "width": 32, "height": 48, "num_frames": 5,
            "pose_cache": {"store":"off"}, "retain_dit_between_requests": false,
            "vae_spatial_attention": "online_f32", "vae_convolution_workspace_bytes": 128,
            "vae_decode_convolution_workspace_bytes": 0
        }]))
        .unwrap();
        let local = profiles.select(base, 32, 48, 5);
        let inherited = profiles.select(base, 48, 32, 5);
        let registered = profiles.vae_policies(base, 64);
        for (options, direction, workspace_bytes, spatial_attention) in [
            (local, Encode, 128, OnlineF32),
            (local, Decode, 0, OnlineF32),
            (inherited, Encode, 64, OnlineF32),
            (inherited, Decode, 256, CublasF32),
        ] {
            let policy = options.vae_policy(direction, 64);
            assert_eq!(
                policy,
                WanVaePolicy {
                    workspace_bytes,
                    spatial_attention
                }
            );
            assert!(registered.contains(&policy));
        }
        let legacy = WanPipelineOptions::default();
        assert_eq!(legacy.vae_policy(Encode, 64), legacy.vae_policy(Decode, 64));
    }

    #[test]
    fn decoder_workspace_is_validated_before_cuda_initialization() {
        let cuda = crate::video_generation::VideoCudaRuntimeConfig::rtx5090(
            "/fixture/cudnn".into(),
            vec![],
        );
        let geometry: WanGeometryProfiles = serde_json::from_value(serde_json::json!([{
            "width": 32, "height": 48, "num_frames": 5,
            "pose_cache": {"store":"off"}, "retain_dit_between_requests": false,
            "vae_decode_convolution_workspace_bytes": cuda.device_bytes
        }]))
        .unwrap();
        assert!(geometry
            .cuda_config(WanPipelineOptions::default(), &cuda)
            .is_err());
    }

    #[test]
    fn fused_spatial_can_be_global_or_selected_for_one_geometry() {
        use ferrum_types::SpatialAttentionProfile::{CutlassBf16, OnlineF32};
        let local: WanGeometryProfiles = serde_json::from_value(serde_json::json!([{
            "width": 1024, "height": 576, "num_frames": 121,
            "pose_cache": {"store": "off"}, "retain_dit_between_requests": false,
            "vae_spatial_attention": "cutlass_bf16"
        }]))
        .unwrap();
        let strict: WanPipelineOptions = serde_json::from_str("{}").unwrap();
        let global: WanPipelineOptions =
            serde_json::from_str(r#"{"vae_spatial_attention":"cutlass_bf16"}"#).unwrap();
        for (base, other) in [(strict, OnlineF32), (global, CutlassBf16)] {
            let matching = local
                .select(base, 1024, 576, 121)
                .vae_policy(WanVaeDirection::Encode, 512);
            let unmatched = local
                .select(base, 832, 480, 81)
                .vae_policy(WanVaeDirection::Encode, 512);
            assert_eq!(matching.spatial_attention, CutlassBf16);
            assert_eq!(unmatched.spatial_attention, other);
            let policies = local.vae_policies(base, 512);
            assert!(policies.contains(&matching) && policies.contains(&unmatched));
        }
    }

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
            readback_layout: WanPoseReadbackLayout::PerLayer,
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
