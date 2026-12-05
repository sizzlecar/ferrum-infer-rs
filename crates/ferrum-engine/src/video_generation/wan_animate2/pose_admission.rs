//! Request-local feasibility of the largest pose cache entry.
use super::assets::{
    WanGeometryProfiles, WanPipelineOptions, WanPoseCacheConfig, WanPoseReadbackLayout,
};
use crate::video_generation::{
    VideoGenerationParameters, VideoGenerationRequest, VideoMotionControl, VideoOutputGeometry,
    VideoReferenceKind,
};
use anyhow::Result;
use ferrum_models::wan::animate2::{
    block::X,
    conditioning::Animate2LatentLayout,
    pose_cache::{HostPoseStorage, PoseCacheDtype},
    BLOCKS, WIDTH,
};
use ferrum_runtime::{HostMemoryAccount, ProgramValueId};

#[derive(Debug, thiserror::Error)]
#[error("Wan pose cache for {width}x{height} with {frames} frames requires {needed} bytes for its largest active window ({rows} tokens), configured capacity is {capacity} bytes")]
struct PoseWindowTooLarge {
    width: u32,
    height: u32,
    frames: u32,
    rows: usize,
    needed: usize,
    capacity: usize,
}

impl WanPoseReadbackLayout {
    pub(super) fn host_storage(
        self,
        host: &HostMemoryAccount,
        dtype: PoseCacheDtype,
    ) -> Result<HostPoseStorage> {
        let storage = HostPoseStorage::new(host.clone(), ProgramValueId::new(X)?, dtype);
        Ok(match self {
            Self::PerLayer => storage.retain_packed_readbacks(),
            Self::Window | Self::WindowLookahead => storage.packed_windows(),
        })
    }
}

impl WanGeometryProfiles {
    /// Resolve the same policy at output planning and worker admission. Only one complete
    /// pose window must fit; the cache may evict every preceding window as it streams.
    pub(super) fn for_request(
        &self,
        base: WanPipelineOptions,
        request: &VideoGenerationRequest,
        host: &HostMemoryAccount,
    ) -> Result<WanPipelineOptions> {
        let p = &request.parameters;
        let motion = request.motion_control.as_ref();
        let geometry = super::WanRequestGeometry::new(p, motion)?;
        self.for_geometry(base, p, motion, geometry.layout, host)
    }

    pub(super) fn preflight(
        &self,
        base: WanPipelineOptions,
        p: &VideoGenerationParameters,
        motion: Option<&VideoMotionControl<()>>,
        references: &[VideoReferenceKind],
        maximum_duration: std::time::Duration,
        host: &HostMemoryAccount,
    ) -> Result<VideoOutputGeometry> {
        super::REFERENCE_LIMITS.validate_kinds(references.iter().copied())?;
        let geometry = super::WanRequestGeometry::new(p, motion)?;
        geometry.check_duration(maximum_duration)?;
        self.for_geometry(base, p, motion, geometry.layout, host)?;
        Ok(geometry.output)
    }

    fn for_geometry<T>(
        &self,
        base: WanPipelineOptions,
        p: &VideoGenerationParameters,
        motion: Option<&VideoMotionControl<T>>,
        layout: Animate2LatentLayout,
        host: &HostMemoryAccount,
    ) -> Result<WanPipelineOptions> {
        let options = self.select(base, p.width, p.height, p.num_frames);
        if matches!(options.pose_cache, WanPoseCacheConfig::Off) {
            return Ok(options);
        }
        let Some(rows) = options.sampling.maximum_pose_rows(
            layout,
            motion.and_then(|m| m.pose_start_percent).unwrap_or(0.0),
            motion.and_then(|m| m.pose_end_percent).unwrap_or(1.0),
        )?
        else {
            return Ok(options);
        };
        let (needed, capacity) = match options.pose_cache {
            WanPoseCacheConfig::Cpu {
                dtype,
                readback_layout,
                capacity_bytes,
            } => (
                readback_layout
                    .host_storage(host, dtype)?
                    .physical_window_bytes(rows, WIDTH as usize, BLOCKS)?,
                capacity_bytes,
            ),
            WanPoseCacheConfig::Gpu {
                dtype,
                capacity_bytes,
                ..
            } => (
                dtype.encoded_window_bytes(rows, WIDTH as usize, BLOCKS)?,
                capacity_bytes,
            ),
            WanPoseCacheConfig::Off => return Ok(options),
        };
        if needed > capacity {
            return Err(PoseWindowTooLarge {
                width: p.width,
                height: p.height,
                frames: p.num_frames,
                rows,
                needed,
                capacity,
            }
            .into());
        }
        Ok(options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video_generation::{VideoFrameRate, VideoGenerationParameters, VideoMotionControl};
    use ferrum_models::wan::animate2::sampling::WanContextWindow;
    use ferrum_runtime::{HostMemoryClassLimits, HostMemoryLimits};
    use std::time::Duration;

    fn host() -> HostMemoryAccount {
        let limits = HostMemoryLimits::new(
            4096,
            HostMemoryClassLimits {
                input_preprocess_bytes: 4096,
                transfer_staging_bytes: 0,
                output_bytes: 0,
                weight_backing_bytes: 0,
            },
        )
        .unwrap();
        HostMemoryAccount::with_allocation_alignment(limits, 4096).unwrap()
    }

    fn request(width: u32, height: u32, num_frames: u32) -> VideoGenerationRequest {
        VideoGenerationRequest {
            parameters: VideoGenerationParameters {
                width,
                height,
                num_frames,
                frame_rate: VideoFrameRate {
                    numerator: 24,
                    denominator: 1,
                },
                seed: 1,
                prompt: String::new(),
            },
            motion_control: None,
            references: vec![],
        }
    }

    #[test]
    fn oversize_unwindowed_request_is_rejected_before_the_next_admissible_request() {
        let host = host();
        let profiles = WanGeometryProfiles::default();
        let base = WanPipelineOptions::default();
        let mut oversized = request(1280, 720, 97);
        let failure = profiles.for_request(base, &oversized, &host).unwrap_err();
        let failure = failure.downcast_ref::<PoseWindowTooLarge>().unwrap();
        assert_eq!(failure.rows, 90_000);
        assert_eq!(failure.needed, 18_446_400_000);
        assert_eq!(failure.capacity, 7 << 30);
        profiles
            .for_request(base, &request(480, 832, 81), &host)
            .unwrap();
        let mut streaming = base;
        streaming.sampling.context_window = Some(WanContextWindow {
            length: 10,
            overlap: 3,
        });
        profiles.for_request(streaming, &oversized, &host).unwrap();
        // The terminal sigma is never sent to the denoiser. A later active interval must
        // still fit even if the first LCM evaluation does not request pose.
        oversized.motion_control = Some(VideoMotionControl {
            pose_start_percent: Some(1.0),
            pose_end_percent: None,
            pose_prompt: None,
            pose_strength: None,
            reference_image_strength: None,
            video_frame_offset: 0,
            continue_motion: None,
            audio_policy: None,
        });
        profiles.for_request(base, &oversized, &host).unwrap();
        oversized
            .motion_control
            .as_mut()
            .unwrap()
            .pose_start_percent = Some(0.2);
        assert!(profiles.for_request(base, &oversized, &host).is_err());
        profiles
            .for_request(
                WanPipelineOptions {
                    pose_cache: WanPoseCacheConfig::Off,
                    ..base
                },
                &oversized,
                &host,
            )
            .unwrap();
        assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    }

    #[test]
    fn static_media_geometry_validates_the_pose_interval_refs_and_continuation_trim() {
        let host = host();
        let profiles = WanGeometryProfiles::default();
        let base = WanPipelineOptions {
            pose_cache: WanPoseCacheConfig::Off,
            ..Default::default()
        };
        let kinds = [VideoReferenceKind::Video, VideoReferenceKind::Image];
        let mut p = request(480, 832, 5).parameters;
        let mut motion = VideoMotionControl {
            continue_motion: Some(()),
            ..Default::default()
        };
        let check = |p: &VideoGenerationParameters,
                     m: &VideoMotionControl<()>,
                     k: &[VideoReferenceKind]| {
            profiles.preflight(base, p, Some(m), k, Duration::from_secs(16), &host)
        };
        let geometry = check(&p, &motion, &kinds).unwrap();
        assert_eq!(geometry.frames, 4);
        assert!(profiles
            .preflight(
                base,
                &p,
                Some(&motion),
                &kinds,
                Duration::from_millis(200),
                &host
            )
            .is_err());
        assert_eq!(geometry.frame_rate, p.frame_rate);
        assert!(check(&p, &motion, &kinds[..1]).is_err());
        motion.pose_start_percent = Some(0.7);
        motion.pose_end_percent = Some(0.3);
        assert!(check(&p, &motion, &kinds).is_err());
        motion.pose_end_percent = None;
        motion.pose_strength = Some(11.0);
        assert!(check(&p, &motion, &kinds)
            .unwrap_err()
            .to_string()
            .contains("pose_strength"));
        motion.pose_strength = None;
        p.num_frames = 1;
        assert!(check(&p, &motion, &kinds).is_err());
        p.num_frames = 4;
        assert!(check(&p, &motion, &kinds).is_err());
        p.num_frames = 5;
        p.frame_rate.numerator = 25;
        assert!(check(&p, &motion, &kinds).is_err());
        assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    }

    #[test]
    fn selected_profile_charges_the_largest_causal_window_with_its_own_storage_layout() {
        let host = host();
        let base = WanPipelineOptions::default();
        let input = request(1024, 576, 121);
        let rows = 9 * 2304;
        let aligned = |n| host.backing_bytes(n).unwrap();
        let int8_one = rows * (5120 + 4);
        let bf16_one = rows * 5120 * 2;
        for (store, dtype, layout, needed) in [
            (
                "cpu",
                "int8_convrot",
                Some("window"),
                aligned(40 * int8_one),
            ),
            (
                "cpu",
                "int8_convrot",
                Some("window_lookahead"),
                aligned(40 * int8_one),
            ),
            (
                "cpu",
                "int8_convrot",
                Some("per_layer"),
                40 * (aligned(rows * 5120) + aligned(rows * 4)),
            ),
            ("cpu", "bf16", Some("per_layer"), 40 * aligned(bf16_one)),
            ("gpu", "bf16", None, 40 * bf16_one),
            ("gpu", "int8_convrot", None, 40 * int8_one),
        ] {
            for capacity in [needed - 1, needed] {
                let mut cache =
                    serde_json::json!({"store":store,"dtype":dtype,"capacity_bytes":capacity});
                if let Some(layout) = layout {
                    cache["readback_layout"] = layout.into();
                }
                let profiles: WanGeometryProfiles = serde_json::from_value(serde_json::json!([{
                    "width":1024, "height":576, "num_frames":121, "context_window":{"length":9, "overlap":3},
                    "pose_cache":cache, "retain_dit_between_requests":true
                }])).unwrap();
                let kinds = [VideoReferenceKind::Image, VideoReferenceKind::Video];
                let before_media = profiles.preflight(
                    base,
                    &input.parameters,
                    None,
                    &kinds,
                    Duration::from_secs(16),
                    &host,
                );
                let decision = profiles.for_request(base, &input, &host);
                if capacity < needed {
                    let rejected = before_media
                        .unwrap_err()
                        .downcast::<PoseWindowTooLarge>()
                        .unwrap();
                    assert_eq!(
                        (rejected.rows, rejected.needed, rejected.capacity),
                        (rows, needed, capacity)
                    );
                    let failure = decision.unwrap_err();
                    let failure = failure.downcast_ref::<PoseWindowTooLarge>().unwrap();
                    assert_eq!(
                        (failure.rows, failure.needed, failure.capacity),
                        (rows, needed, capacity)
                    );
                } else {
                    let geometry = before_media.unwrap();
                    assert_eq!(
                        (geometry.width, geometry.height, geometry.frames),
                        (1024, 576, 121)
                    );
                    decision.unwrap();
                }
            }
        }
        assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    }
}
