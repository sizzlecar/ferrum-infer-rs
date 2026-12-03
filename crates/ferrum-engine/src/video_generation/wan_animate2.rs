//! Animate-2 media selection and output geometry for the shared video pipeline.
pub mod assets;
#[cfg(feature = "cuda")]
mod conditioning;
#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "cuda")]
pub mod dit;
#[cfg(feature = "cuda")]
pub mod noise;
#[cfg(feature = "cuda")]
pub mod pipeline;
#[cfg(any(feature = "cuda", test))]
mod pose_admission;
pub mod vae;
#[cfg(any(feature = "cuda", test))]
mod window_registration;

use super::{
    VideoAudioPolicy, VideoGenerationRequest, VideoGeometryDefaults, VideoMotionControl,
    VideoReference, VideoReferenceLimits,
};
use anyhow::{ensure, Context, Result};
use ferrum_models::{
    image_input::{ImageInputLimits, ManagedRgba8Image},
    video_input::{VideoContainerPlan, VideoInputCodec, VideoSegmentRequest, VideoSegmentTail},
    wan::{
        animate2::{conditioning::Animate2LatentLayout, CONDITIONING_STRENGTH_RANGE},
        vae::{WanVaeConfig, WanVaeFrame},
    },
};
use ferrum_output::mp4::{AudioTrackSpec, VideoAudioSpec};
use ferrum_runtime::{HostMemoryAccount, ManagedHostBytes, ManagedHostTensor};
use std::sync::atomic::AtomicBool;

pub const GEOMETRY_DEFAULTS: VideoGeometryDefaults = VideoGeometryDefaults {
    duration: super::VideoDurationGeometry::InclusiveEndpoints,
    width: 480,
    height: 832,
    num_frames: 81,
    fps: 24,
};
pub const REFERENCE_LIMITS: VideoReferenceLimits = VideoReferenceLimits {
    minimum_visual: 2,
    maximum_images: 1,
    maximum_videos: 1,
    maximum_audio: 0,
    maximum_total: 2,
};
const AUDIO_RATE: u32 = 48_000;

fn validate_strengths<T>(motion: &VideoMotionControl<T>) -> Result<()> {
    for (field, value) in [
        ("pose_strength", motion.pose_strength),
        ("reference_image_strength", motion.reference_image_strength),
    ] {
        ensure!(
            value.is_none_or(|v| CONDITIONING_STRENGTH_RANGE.contains(&v)),
            "motion_control.{field} must be in {CONDITIONING_STRENGTH_RANGE:?}"
        );
    }
    Ok(())
}

pub struct WanMediaPlan {
    reference: ManagedHostBytes,
    continuation: Option<ManagedHostBytes>,
    driving: VideoContainerPlan,
    layout: Animate2LatentLayout,
    output: VideoAudioSpec,
}
impl WanMediaPlan {
    /// Inspect metadata before reading video pixels. The same span supplies
    /// decoder frames, the overlap cut for the output, and the AAC sample range.
    pub fn inspect(
        request: &VideoGenerationRequest,
        codec: &VideoInputCodec,
        cancelled: &AtomicBool,
    ) -> Result<Self> {
        let motion = request.motion_control.as_ref();
        if let Some(motion) = motion {
            validate_strengths(motion)?;
        }
        let p = &request.parameters;
        ensure!(
            p.frame_rate.denominator > 0
                && u64::from(p.frame_rate.numerator) == 24 * u64::from(p.frame_rate.denominator),
            "Animate-2 requires 24 fps"
        );
        let layout = Animate2LatentLayout::from_video(
            p.width as usize,
            p.height as usize,
            p.num_frames as usize,
        )?;
        let (reference, driving) = match request.references.as_slice() {
            [VideoReference::Image(i), VideoReference::Video(v)]
            | [VideoReference::Video(v), VideoReference::Image(i)] => (i, v),
            _ => anyhow::bail!("Animate-2 requires one reference image and one driving video"),
        };
        let continuation = request.continuation_frame().cloned();
        let overlap = u32::from(continuation.is_some());
        let segment = VideoSegmentRequest {
            source_frame_offset: motion.map_or(0, |m| m.video_frame_offset),
            overlap_source_frames: overlap,
            output_fps: 24,
            output_frames: p.num_frames,
            trim_output_frames: overlap,
        };
        let driving = codec.inspect_segment_with_tail(
            driving.clone(),
            segment,
            VideoSegmentTail::HoldLast,
            cancelled,
        )?;
        let span = driving
            .source_span()
            .context("driving clip lacks source span")?;
        let want_audio = motion
            .and_then(|m| m.audio_policy)
            .unwrap_or(VideoAudioPolicy::PassthroughDriving)
            == VideoAudioPolicy::PassthroughDriving;
        let audio = if want_audio && driving.audio().is_some() {
            let samples = span.sample_range(AUDIO_RATE)?;
            Some(AudioTrackSpec {
                sample_rate: AUDIO_RATE,
                sample_frames: samples.end - samples.start,
            })
        } else {
            None
        };
        let output = VideoAudioSpec {
            width: p.width,
            height: p.height,
            frames: span.effective_frames().len() as u64,
            fps_numerator: 24,
            fps_denominator: 1,
            audio,
        };
        output.rgb_bytes().map_err(|e| anyhow::anyhow!("{e}"))?;
        output.pcm_bytes().map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(Self {
            reference: reference.clone(),
            continuation,
            driving,
            layout,
            output,
        })
    }
    pub fn output_spec(&self) -> VideoAudioSpec {
        self.output
    }
    pub fn latent_layout(&self) -> Animate2LatentLayout {
        self.layout
    }
    pub fn driving(&self) -> &VideoContainerPlan {
        &self.driving
    }
    pub fn reference_image(
        &self,
        host: &HostMemoryAccount,
        limits: ImageInputLimits,
    ) -> Result<ManagedRgba8Image> {
        Ok(ManagedRgba8Image::decode_png(
            host,
            &self.reference,
            limits,
        )?)
    }
    pub fn continuation_image(
        &self,
        host: &HostMemoryAccount,
        limits: ImageInputLimits,
    ) -> Result<Option<ManagedRgba8Image>> {
        self.continuation
            .as_ref()
            .map(|b| ManagedRgba8Image::decode_png(host, b, limits))
            .transpose()
            .map_err(Into::into)
    }
    /// Only the first motion-reference frame is known, if a continuation was
    /// supplied. All remaining input pixels are exact model-domain zero.
    pub fn motion_reference_chunk(
        &self,
        config: &WanVaeConfig,
        host: &HostMemoryAccount,
        first: usize,
        anchor: Option<&ManagedRgba8Image>,
    ) -> Result<ManagedHostTensor> {
        ensure!(
            anchor.is_some() == self.continuation.is_some(),
            "continuation anchor does not match request"
        );
        config.encoder_media_input(host, |i| {
            Ok(if first == 0 && i == 0 {
                anchor
                    .cloned()
                    .map_or(WanVaeFrame::Neutral, WanVaeFrame::Image)
            } else {
                WanVaeFrame::Neutral
            })
        })
    }
    pub fn driving_audio(
        &self,
        host: &HostMemoryAccount,
        cancelled: &AtomicBool,
    ) -> Result<Option<ManagedHostTensor>> {
        self.output
            .audio
            .map(|track| {
                self.driving.prepare_audio(
                    track.sample_rate,
                    usize::try_from(track.sample_frames)?,
                    host,
                    cancelled,
                )
            })
            .transpose()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn motion_strengths_accept_defaults_and_inclusive_bounds() {
        for (pose_strength, reference_image_strength) in [
            (None, None),
            (Some(0.0), Some(10.0)),
            (Some(10.0), Some(0.0)),
        ] {
            validate_strengths(&VideoMotionControl::<()> {
                pose_strength,
                reference_image_strength,
                ..Default::default()
            })
            .unwrap();
        }
    }

    #[test]
    fn motion_strengths_reject_invalid_values_by_field() {
        for value in [-0.1, 11.0, f32::NAN, f32::INFINITY] {
            for (pose_strength, reference_image_strength, field) in [
                (Some(value), None, "pose_strength"),
                (None, Some(value), "reference_image_strength"),
            ] {
                let error = validate_strengths(&VideoMotionControl::<()> {
                    pose_strength,
                    reference_image_strength,
                    ..Default::default()
                })
                .unwrap_err();
                assert!(error.to_string().contains(field));
            }
        }
    }
}
