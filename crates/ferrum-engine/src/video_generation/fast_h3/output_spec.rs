use crate::video_generation::{
    VideoGenerationParameters, VideoMotionControl, VideoOutputGeometry, VideoReferenceKind,
};
use anyhow::{ensure, Context};
use ferrum_models::fast_h3::FastH3VideoGeometry;
use ferrum_output::mp4::{AudioTrackSpec, VideoAudioSpec};

/// Pure output geometry survives transfer of the pipeline into its service.
/// It owns no runtime, weight installation, native plan or request payload.
#[derive(Clone)]
pub struct FastH3OutputSpecResolver {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) frames: u32,
    pub(super) audio_sample_rate: u32,
    pub(super) audio_hop: u64,
}
impl FastH3OutputSpecResolver {
    pub fn resolve(
        &self,
        parameters: &VideoGenerationParameters,
    ) -> anyhow::Result<VideoAudioSpec> {
        let geometry = self.geometry(parameters)?;
        let spec = VideoAudioSpec {
            width: parameters.width,
            height: parameters.height,
            frames: geometry.aligned_frames() as u64,
            fps_numerator: 24,
            fps_denominator: 1,
            audio: Some(AudioTrackSpec {
                sample_rate: self.audio_sample_rate,
                sample_frames: (geometry.audio_latents_per_channel() as u64)
                    .checked_mul(self.audio_hop)
                    .context("audio output extent overflow")?,
            }),
        };
        spec.rgb_bytes()
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        spec.pcm_bytes()
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        Ok(spec)
    }
    pub(super) fn preflight(
        &self,
        p: &VideoGenerationParameters,
        motion: Option<&VideoMotionControl<()>>,
        kinds: &[VideoReferenceKind],
    ) -> anyhow::Result<VideoOutputGeometry> {
        super::REFERENCE_LIMITS.validate_kinds(kinds.iter().copied())?;
        if let Some(motion) = motion {
            motion.validate(false, 0)?;
        }
        Ok(self.resolve(p)?.into())
    }
    pub(super) fn geometry(
        &self,
        p: &VideoGenerationParameters,
    ) -> anyhow::Result<FastH3VideoGeometry> {
        ensure!(
            p.width <= self.width && p.height <= self.height && p.num_frames <= self.frames,
            "video exceeds the declared pipeline geometry limits"
        );
        ensure!(
            p.frame_rate.denominator > 0
                && u64::from(p.frame_rate.numerator) == 24 * u64::from(p.frame_rate.denominator),
            "original FastH3 pipeline requires 24 fps"
        );
        let geometry =
            FastH3VideoGeometry::new(p.width as usize, p.height as usize, p.num_frames as usize)?;
        ensure!(geometry.aligned_frames() == p.num_frames as usize,
            "FastH3 frame count must already follow 5 + 17*n; resolve the requested duration explicitly");
        Ok(geometry)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video_generation::VideoFrameRate;

    #[test]
    fn preflight_applies_the_loaded_geometry_limits_and_reference_capabilities() {
        let resolver = FastH3OutputSpecResolver {
            width: 832,
            height: 480,
            frames: 124,
            audio_sample_rate: 32_000,
            audio_hop: 800,
        };
        let mut p = VideoGenerationParameters {
            width: 832,
            height: 480,
            num_frames: 124,
            frame_rate: VideoFrameRate {
                numerator: 24,
                denominator: 1,
            },
            seed: 17,
            prompt: "dance".into(),
        };
        let kinds = [VideoReferenceKind::Image];
        let accepted = resolver.preflight(&p, None, &kinds).unwrap();
        assert_eq!(accepted, resolver.resolve(&p).unwrap().into());
        assert!(resolver
            .preflight(&p, Some(&VideoMotionControl::default()), &kinds)
            .is_err());
        assert!(resolver
            .preflight(&p, None, &[VideoReferenceKind::Audio])
            .is_err());
        p.num_frames = 121;
        assert!(resolver.preflight(&p, None, &kinds).is_err());
        p.num_frames = 141;
        assert!(resolver.preflight(&p, None, &kinds).is_err());
    }
}
