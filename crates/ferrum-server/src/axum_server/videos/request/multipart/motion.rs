use super::{
    invalid, read_field, Ingress, ManagedHostBytes, MediaInput, ServerError, VideoReferenceKind,
};
use ferrum_engine::video_generation::{VideoAudioPolicy, VideoMotionControl};
use serde::{
    de::value::{Error, StrDeserializer},
    Deserialize,
};
use std::collections::HashSet;

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(super) enum Key {
    PosePrompt,
    PoseStrength,
    ReferenceImageStrength,
    PoseStartPercent,
    PoseEndPercent,
    VideoFrameOffset,
    ContinueMotion,
    AudioPolicy,
}

impl Key {
    pub(super) fn from_field_name(name: &str) -> Option<Self> {
        let key = name.strip_prefix("motion_control[")?.strip_suffix(']')?;
        Self::deserialize(StrDeserializer::<Error>::new(key)).ok()
    }
}

#[derive(Default)]
pub(super) struct Fields {
    seen: HashSet<Key>,
    control: VideoMotionControl<()>,
    anchor: Option<ManagedHostBytes>,
}

impl Fields {
    pub(super) async fn read(
        &mut self,
        key: Key,
        field: multer::Field<'_>,
        ingress: &Ingress,
    ) -> Result<(), ServerError> {
        if !self.seen.insert(key) {
            return Err(invalid("duplicate video motion control field"));
        }
        if field.file_name().is_some() {
            return Err(invalid("video motion control fields must be text"));
        }
        let maximum = match key {
            Key::PosePrompt => ingress.config.maximum_prompt_bytes,
            Key::ContinueMotion => ingress.config.maximum_body_bytes,
            _ => 32,
        };
        let bytes = read_field(field, ingress, maximum).await?;
        let text = std::str::from_utf8(bytes.bytes()).map_err(invalid)?;
        match key {
            Key::PosePrompt => self.control.pose_prompt = Some(text.to_owned()),
            Key::PoseStrength => self.control.pose_strength = Some(text.parse().map_err(invalid)?),
            Key::ReferenceImageStrength => {
                self.control.reference_image_strength = Some(text.parse().map_err(invalid)?)
            }
            Key::PoseStartPercent => {
                self.control.pose_start_percent = Some(text.parse().map_err(invalid)?)
            }
            Key::PoseEndPercent => {
                self.control.pose_end_percent = Some(text.parse().map_err(invalid)?)
            }
            Key::VideoFrameOffset => {
                self.control.video_frame_offset = text.parse().map_err(invalid)?
            }
            Key::ContinueMotion => self.anchor = Some(bytes),
            Key::AudioPolicy => {
                self.control.audio_policy = Some(
                    VideoAudioPolicy::deserialize(StrDeserializer::<Error>::new(text))
                        .map_err(invalid)?,
                )
            }
        }
        Ok(())
    }

    pub(super) fn finish(
        mut self,
        ingress: &Ingress,
        media: &mut Vec<MediaInput>,
    ) -> Result<VideoMotionControl<()>, ServerError> {
        self.control
            .validate(
                ingress.config.supports_motion_control,
                ingress.config.maximum_prompt_bytes,
            )
            .map_err(invalid)?;
        if let Some(anchor) = self.anchor {
            let url = std::str::from_utf8(anchor.bytes()).map_err(invalid)?;
            media.push(MediaInput::from_url(
                VideoReferenceKind::Image,
                url,
                ingress,
            )?);
            self.control.continue_motion = Some(());
        }
        Ok(self.control)
    }
}
