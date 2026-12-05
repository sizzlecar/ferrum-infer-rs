use super::request::invalid;
use crate::iterative_service::ServiceError;
use serde::Deserialize;

/// Optional controls for a video family with a separate motion branch. The
/// anchor is a path or URL at ingress and a managed encoded image at execution.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VideoMotionControl<T> {
    pub pose_prompt: Option<String>,
    pub pose_strength: Option<f32>,
    pub reference_image_strength: Option<f32>,
    pub pose_start_percent: Option<f32>,
    pub pose_end_percent: Option<f32>,
    #[serde(default)]
    pub video_frame_offset: u64,
    pub continue_motion: Option<T>,
    pub audio_policy: Option<VideoAudioPolicy>,
}

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum VideoAudioPolicy {
    PassthroughDriving,
    None,
}

impl<T> VideoMotionControl<T> {
    pub fn validate(
        &self,
        supported: bool,
        maximum_prompt_bytes: usize,
    ) -> Result<(), ServiceError> {
        if !supported {
            return Err(invalid(
                "selected video family does not support motion_control",
            ));
        }
        let start = self.pose_start_percent.unwrap_or(0.0);
        let end = self.pose_end_percent.unwrap_or(1.0);
        if !(0.0..=1.0).contains(&start)
            || !(start..=1.0).contains(&end)
            || [self.pose_strength, self.reference_image_strength]
                .into_iter()
                .flatten()
                .any(|v| !v.is_finite())
            || self
                .pose_prompt
                .as_ref()
                .is_some_and(|p| p.len() > maximum_prompt_bytes)
        {
            return Err(invalid(
                "invalid motion strength, pose interval or pose prompt length",
            ));
        }
        Ok(())
    }

    pub fn try_map_anchor<U, E>(
        self,
        load: impl FnOnce(T) -> Result<U, E>,
    ) -> Result<VideoMotionControl<U>, E> {
        Ok(VideoMotionControl {
            pose_prompt: self.pose_prompt,
            pose_strength: self.pose_strength,
            reference_image_strength: self.reference_image_strength,
            pose_start_percent: self.pose_start_percent,
            pose_end_percent: self.pose_end_percent,
            video_frame_offset: self.video_frame_offset,
            audio_policy: self.audio_policy,
            continue_motion: self.continue_motion.map(load).transpose()?,
        })
    }
}
