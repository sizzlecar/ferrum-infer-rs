use super::{VideoMotionControl, VideoReference, VideoReferenceLimits};
use crate::iterative_service::{service_error, ServiceError, ServiceErrorKind, ServiceRequest};
use ferrum_output::mp4::VideoAudioSpec;
use ferrum_runtime::{HostMemoryAccount, HostMemoryClass, ManagedHostBytes};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VideoFrameRate {
    pub numerator: u32,
    pub denominator: u32,
}

/// How the model maps a requested duration to discrete output samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoDurationGeometry {
    Frames,
    InclusiveEndpoints,
}
impl VideoDurationGeometry {
    pub fn frames(self, seconds: u32, fps: u32) -> Option<u32> {
        seconds
            .checked_mul(fps)?
            .checked_add(u32::from(self == Self::InclusiveEndpoints))
    }
    pub fn seconds(self, frames: u64, fps: VideoFrameRate) -> f64 {
        let intervals = frames.saturating_sub(u64::from(self == Self::InclusiveEndpoints));
        intervals as f64 * f64::from(fps.denominator) / f64::from(fps.numerator)
    }
}

/// Geometry defaults declared by the selected video family at both entrypoints.
#[derive(Debug, Clone, Copy)]
pub struct VideoGeometryDefaults {
    pub duration: VideoDurationGeometry,
    pub width: u32,
    pub height: u32,
    pub num_frames: u32,
    pub fps: u32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct VideoGeometryOverrides {
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub num_frames: Option<u32>,
    pub fps: Option<u32>,
}

impl VideoGeometryOverrides {
    pub fn resolve(
        self,
        defaults: VideoGeometryDefaults,
        prompt: String,
        seed: u64,
    ) -> VideoGenerationParameters {
        VideoGenerationParameters {
            prompt,
            seed,
            width: self.width.unwrap_or(defaults.width),
            height: self.height.unwrap_or(defaults.height),
            num_frames: self.num_frames.unwrap_or(defaults.num_frames),
            frame_rate: VideoFrameRate {
                numerator: self.fps.unwrap_or(defaults.fps),
                denominator: 1,
            },
        }
    }
}

/// Product metadata; no latent dimensions, token tags, native budgets or model
/// sampling tables are accepted from a transport as request metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VideoGenerationParameters {
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    pub num_frames: u32,
    pub frame_rate: VideoFrameRate,
    pub seed: u64,
}
#[derive(Debug, Clone)]
pub struct VideoGenerationRequest {
    pub parameters: VideoGenerationParameters,
    pub motion_control: Option<VideoMotionControl<ManagedHostBytes>>,
    /// Encoded media in the model template's original reference order. The
    /// loaded adapter validates format and declares the actual supported count.
    pub references: Vec<VideoReference>,
}
#[derive(Debug, Clone, Copy)]
pub struct VideoRequestLimits {
    pub maximum_prompt_bytes: usize,
    pub supports_motion_control: bool,
    pub references: VideoReferenceLimits,
    pub maximum_encoded_reference_bytes: usize,
}
impl VideoRequestLimits {
    pub(super) fn validate(self) -> Result<(), ServiceError> {
        self.references.validate()?;
        if self.maximum_prompt_bytes == 0
            || (self.references.maximum_total > 0 && self.maximum_encoded_reference_bytes == 0)
            || self.maximum_prompt_bytes > isize::MAX as usize
        {
            return Err(invalid("invalid bounded video ingress limits"));
        }
        Ok(())
    }
}
pub(super) fn invalid(message: impl Into<String>) -> ServiceError {
    service_error(ServiceErrorKind::InvalidRequest, message)
}
impl VideoGenerationRequest {
    pub(super) fn continuation_frame(&self) -> Option<&ManagedHostBytes> {
        self.motion_control.as_ref()?.continue_motion.as_ref()
    }

    pub(super) fn validate(
        &self,
        limits: VideoRequestLimits,
        host: &HostMemoryAccount,
        output: VideoAudioSpec,
    ) -> Result<(), ServiceError> {
        let p = &self.parameters;
        if p.prompt.is_empty()
            || p.prompt.len() > limits.maximum_prompt_bytes
            || p.width == 0
            || p.height == 0
            || p.num_frames == 0
            || p.frame_rate.numerator == 0
            || p.frame_rate.denominator == 0
        {
            return Err(invalid(
                "video prompt, dimensions, rate or reference count exceeds declared ingress limits",
            ));
        }
        limits
            .references
            .validate_kinds(self.references.iter().map(VideoReference::kind))?;
        if let Some(motion) = &self.motion_control {
            motion.validate(limits.supports_motion_control, limits.maximum_prompt_bytes)?;
        }
        let anchor = self.continuation_frame();
        let mut encoded = 0usize;
        for image in self
            .references
            .iter()
            .map(VideoReference::bytes)
            .chain(anchor)
        {
            if image.is_empty()
                || !host.owns(image)
                || image.class() != HostMemoryClass::InputPreprocess
            {
                return Err(invalid(
                    "video references must retain nonempty backings from the original Host account",
                ));
            }
            encoded = encoded
                .checked_add(image.len())
                .ok_or_else(|| invalid("encoded reference extent overflow"))?;
        }
        if encoded > limits.maximum_encoded_reference_bytes {
            return Err(invalid("video references exceed the encoded-byte limit"));
        }
        let new_frames = p.num_frames - u32::from(anchor.is_some());
        if new_frames == 0
            || p.width != output.width
            || p.height != output.height
            || u64::from(new_frames) != output.frames
            || u64::from(p.frame_rate.numerator) * u64::from(output.fps_denominator)
                != u64::from(output.fps_numerator) * u64::from(p.frame_rate.denominator)
        {
            return Err(invalid(
                "resolved output plan differs from requested video geometry",
            ));
        }
        Ok(())
    }
}
impl ServiceRequest for VideoGenerationRequest {
    fn pending_bytes(&self) -> usize {
        let anchor = self.continuation_frame();
        self.references
            .iter()
            .map(VideoReference::bytes)
            .chain(anchor)
            .fold(self.admission_bytes(), |bytes, image| {
                bytes.saturating_add(image.backing_bytes())
            })
    }
    fn admission_bytes(&self) -> usize {
        // The encoded backings are already charged to this Host account.
        self.parameters
            .prompt
            .capacity()
            .saturating_add(
                self.motion_control
                    .as_ref()
                    .and_then(|m| m.pose_prompt.as_ref())
                    .map_or(0, String::capacity),
            )
            .saturating_add(
                self.references
                    .capacity()
                    .saturating_mul(std::mem::size_of::<VideoReference>()),
            )
    }
    fn record_admission(&self, timing: crate::iterative_service::AdmissionTiming) {
        timing.record(self.kind());
        tracing::info!(target: "ferrum_video_jobs",
            job_id = %timing.correlation.request_id, event = "worker_started",
            wait_ms = timing.queue_and_prepare_us / 1000,
            queue_wait_ms = timing.queue_wait_us / 1000,
            preparation_ms = timing.preparation_us / 1000,
            "video worker execution started");
    }
    fn kind(&self) -> &'static str {
        "video"
    }
}
