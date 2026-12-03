//! Accounted BF16 tensors at the original patch-embedding input boundary.
use super::*;
use crate::wan::rope::WanPatchGrid;
use ferrum_runtime::{HostMemoryAccount, HostMemoryClass, ManagedHostBytes};
use half::bf16;

pub struct WanWindowPatches {
    pub grid: WanPatchGrid,
    generation: ManagedHostBytes,
    pose: Option<ManagedHostBytes>,
}
impl WanWindowPatches {
    pub fn generation(&self) -> &[bf16] {
        bytemuck::cast_slice(self.generation.bytes())
    }
    pub fn pose(&self) -> Option<&[bf16]> {
        self.pose.as_ref().map(|b| bytemuck::cast_slice(b.bytes()))
    }
}
impl Animate2Conditioning<'_> {
    pub fn window_patches(
        &self,
        host: &HostMemoryAccount,
        latent: &[f32],
        window: StaticContextWindow<'_>,
        with_pose: bool,
    ) -> Result<WanWindowPatches> {
        let [_, height, width] = self.layout.denoise.patch_grid();
        let frames = window.forward_frames();
        let frame_elements = PATCH_CHANNELS
            .checked_mul(self.layout.plane())
            .context("Wan patch frame overflow")?;
        let elements = frames
            .checked_mul(frame_elements)
            .context("Wan patch window overflow")?;
        let mut scratch = host.allocate_zeroed(
            HostMemoryClass::InputPreprocess,
            elements
                .checked_mul(4)
                .context("Wan patch scratch overflow")?,
        )?;
        let f32_values = bytemuck::try_cast_slice_mut(scratch.as_mut())
            .map_err(|_| anyhow::anyhow!("Wan patch scratch alignment"))?;
        self.generation_window_into(latent, window, f32_values)?;
        let pack = |values: &[f32]| -> Result<ManagedHostBytes> {
            let mut out =
                host.allocate_zeroed(HostMemoryClass::InputPreprocess, values.len() * 2)?;
            let dst = bytemuck::try_cast_slice_mut::<u8, bf16>(out.as_mut())
                .map_err(|_| anyhow::anyhow!("Wan BF16 patch alignment"))?;
            for (dst, &src) in dst.iter_mut().zip(values) {
                *dst = bf16::from_f32(src);
            }
            Ok(out.freeze())
        };
        let generation = pack(f32_values)?;
        let pose = if with_pose && frames > 1 {
            let pose_values = &mut f32_values[..elements - frame_elements];
            self.pose_window_into(window, pose_values)?;
            Some(pack(pose_values)?)
        } else {
            None
        };
        Ok(WanWindowPatches {
            grid: WanPatchGrid {
                frames: frames.try_into()?,
                height: height.try_into()?,
                width: width.try_into()?,
            },
            generation,
            pose,
        })
    }
}
