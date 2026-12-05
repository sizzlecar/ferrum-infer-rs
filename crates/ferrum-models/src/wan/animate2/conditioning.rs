//! Single-video Animate-2 latent channel order at the patch embedding.
//! Conditioning inputs have already crossed the Wan21 latent normalization boundary.
use anyhow::{ensure, Context, Result};
use ferrum_diffusion::{temporal_context::StaticContextWindow, SpatiotemporalLatentShape};
use std::num::NonZeroUsize;

mod window;
pub use window::WanWindowPatches;

const LATENT_CHANNELS: usize = 16;
const MASK_CHANNELS: usize = 4;
const PATCH_CHANNELS: usize = 2 * LATENT_CHANNELS + MASK_CHANNELS;

/// Geometry for one output video and the additional reference latent at time zero.
#[derive(Debug, Clone, Copy)]
pub struct Animate2LatentLayout {
    denoise: SpatiotemporalLatentShape,
    motion: SpatiotemporalLatentShape,
}

impl Animate2LatentLayout {
    pub fn from_video(width: usize, height: usize, frames: usize) -> Result<Self> {
        ensure!(
            width > 0 && height > 0 && width % 16 == 0 && height % 16 == 0,
            "Animate-2 width and height must be positive multiples of 16"
        );
        ensure!(
            frames > 0 && (frames - 1) % 4 == 0,
            "Animate-2 needs 4n+1 video frames"
        );
        let slots = (frames - 1) / 4 + 1;
        let shape = |channels, time| -> Result<SpatiotemporalLatentShape> {
            let shape = SpatiotemporalLatentShape::new(
                [1, channels, time, height / 8, width / 8],
                [1, 2, 2],
            )?;
            shape.byte_len::<f32>()?;
            Ok(shape)
        };
        shape(PATCH_CHANNELS, slots + 1)?;
        Ok(Self {
            denoise: shape(LATENT_CHANNELS, slots + 1)?,
            motion: shape(LATENT_CHANNELS, slots)?,
        })
    }

    pub fn denoise(self) -> SpatiotemporalLatentShape {
        self.denoise
    }
    pub fn motion(self) -> SpatiotemporalLatentShape {
        self.motion
    }

    /// Strip one latent per channel before VAE decode. A continuation's
    /// additional one-frame overlap is trimmed later on the decoded RGB clock.
    pub fn trim_reference_into<T: Copy>(
        self,
        denoised: &[T],
        decoded_input: &mut [T],
    ) -> Result<()> {
        ensure!(
            denoised.len() == self.denoise.element_count()
                && decoded_input.len() == self.motion.element_count(),
            "invalid trim_latent extent"
        );
        let plane = self.plane();
        let channel_elements = self.motion.ncthw_dims()[2] * plane;
        for (src, dst) in denoised
            .chunks_exact(channel_elements + plane)
            .zip(decoded_input.chunks_exact_mut(channel_elements))
        {
            dst.copy_from_slice(&src[plane..]);
        }
        Ok(())
    }

    fn plane(self) -> usize {
        let [_, _, _, h, w] = self.motion.ncthw_dims();
        h * w
    }
}

/// Original reference, neutral-grey (or continued) video and the driving video
/// are separate VAE encodes. All are read-only for the entire LCM request.
pub struct Animate2Conditioning<'a> {
    layout: Animate2LatentLayout,
    reference: &'a [f32],
    motion_reference: &'a [f32],
    pose: &'a [f32],
    known_slots: usize,
}

impl<'a> Animate2Conditioning<'a> {
    pub fn new(
        layout: Animate2LatentLayout,
        reference: &'a [f32],
        motion_reference: &'a [f32],
        pose: &'a [f32],
        has_continuation_frame: bool,
    ) -> Result<Self> {
        ensure!(
            reference.len() == LATENT_CHANNELS * layout.plane()
                && motion_reference.len() == layout.motion.element_count()
                && pose.len() == layout.motion.element_count(),
            "invalid conditioning latent extent"
        );
        Ok(Self {
            layout,
            reference,
            motion_reference,
            pose,
            known_slots: 1 + usize::from(has_continuation_frame),
        })
    }

    /// Writes [noisy 16 | known mask 4 | image condition 16] in NCTHW order.
    /// The context window selects noisy and conditioning indices independently.
    pub fn generation_window_into(
        &self,
        noisy: &[f32],
        window: StaticContextWindow<'_>,
        dst: &mut [f32],
    ) -> Result<()> {
        let frames = self.layout.denoise.ncthw_dims()[2];
        ensure!(
            noisy.len() == self.layout.denoise.element_count(),
            "invalid generation latent extent"
        );
        let plane = self.layout.plane();
        let count = window.forward_frames();
        ensure!(
            window.latent_indices().all(|t| t < frames)
                && window.conditioning_indices().all(|t| t < frames),
            "context exceeds generation or conditioning time extent"
        );
        self.check_window(count, dst)?;
        for c in 0..LATENT_CHANNELS {
            for (local, t) in window.latent_indices().enumerate() {
                let start = (c * frames + t) * plane;
                let target = (c * count + local) * plane;
                dst[target..target + plane].copy_from_slice(&noisy[start..start + plane]);
            }
        }
        for (local, t) in window.conditioning_indices().enumerate() {
            for c in LATENT_CHANNELS..LATENT_CHANNELS + MASK_CHANNELS {
                let i = (c * count + local) * plane;
                dst[i..i + plane].fill(if t < self.known_slots { 1.0 } else { 0.0 });
            }
            for c in 0..LATENT_CHANNELS {
                let i = ((c + LATENT_CHANNELS + MASK_CHANNELS) * count + local) * plane;
                let src = if t == 0 {
                    &self.reference[c * plane..(c + 1) * plane]
                } else {
                    let j = (c * (frames - 1) + t - 1) * plane;
                    &self.motion_reference[j..j + plane]
                };
                dst[i..i + plane].copy_from_slice(src);
            }
        }
        Ok(())
    }

    /// Writes [pose 16 | ones 4 | pose 16]. There is no reference slot in
    /// the driving branch, including a noninitial window with a causal prefix.
    pub fn pose_window_into(&self, window: StaticContextWindow<'_>, dst: &mut [f32]) -> Result<()> {
        let pose_frames = self.layout.motion.ncthw_dims()[2];
        let range = window.offset_conditioning_indices(NonZeroUsize::MIN);
        let slots = range.len();
        ensure!(
            range.end <= pose_frames && slots + 1 == window.forward_frames(),
            "invalid pose time extent"
        );
        self.check_window(slots, dst)?;
        if slots == 0 {
            return Ok(());
        }
        let plane = self.layout.plane();
        let channel_size = slots * plane;
        let (left, rest) = dst.split_at_mut(LATENT_CHANNELS * channel_size);
        let (mask, right) = rest.split_at_mut(MASK_CHANNELS * channel_size);
        mask.fill(1.0);
        for (c, channel) in left.chunks_exact_mut(channel_size).enumerate() {
            let i = (c * pose_frames + range.start) * plane;
            channel.copy_from_slice(&self.pose[i..i + channel_size]);
        }
        right.copy_from_slice(left);
        Ok(())
    }

    fn check_window(&self, frames: usize, destination: &[f32]) -> Result<()> {
        let elements = frames
            .checked_mul(PATCH_CHANNELS)
            .and_then(|n| n.checked_mul(self.layout.plane()))
            .context("Animate-2 window extent overflow")?;
        ensure!(
            destination.len() == elements,
            "invalid 36-channel destination extent"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests;
