//! Fit decoded reference, driving, and continuation frames to the encoder's
//! spatial geometry using Comfy's symmetric center crop and area interpolation.
use super::{WanVaeConfig, WanVaeDirection, WanVaeFamily};
use crate::image_input::ManagedRgba8Image;
use crate::video_input::{ManagedGbrF32Image, VideoColorFrame};
use anyhow::{ensure, Result};
use ferrum_runtime::{
    ElementType, HostMemoryAccount, HostMemoryClass, ManagedHostTensor, ProgramValueId,
    ResolvedTensorLayout, ResolvedTensorSpec,
};
use half::bf16;

#[derive(Clone, Debug)]
pub enum WanVaeFrame {
    Image(ManagedRgba8Image),
    FloatImage(ManagedGbrF32Image),
    /// Mid-grey RGB 0.5 is exactly zero in the model's [-1,1] domain.
    Neutral,
}

impl From<VideoColorFrame> for WanVaeFrame {
    fn from(value: VideoColorFrame) -> Self {
        match value {
            VideoColorFrame::Rgba8(image) => Self::Image(image),
            VideoColorFrame::GbrPlanarF32(image) => Self::FloatImage(image),
        }
    }
}

impl WanVaeConfig {
    /// Read frames one at a time and bind a single admitted [T,3,H,W] buffer.
    /// The caller controls the clip interval and the continuation anchor.
    pub fn encoder_media_input(
        &self,
        host: &HostMemoryAccount,
        mut frame: impl FnMut(usize) -> Result<WanVaeFrame>,
    ) -> Result<ManagedHostTensor> {
        ensure!(
            self.direction == WanVaeDirection::Encode,
            "media frames require a Wan encoder plan"
        );
        self.validate()?;
        let dims = self.input_dims();
        let tensor = ResolvedTensorSpec::new(
            dims.to_vec(),
            ElementType::Bf16,
            ResolvedTensorLayout::Contiguous,
        )?;
        let size = usize::try_from(tensor.minimum_storage_bytes()?)?;
        let mut data = host.allocate_zeroed(HostMemoryClass::InputPreprocess, size)?;
        let height = usize::try_from(dims[2])?;
        let width = usize::try_from(dims[3])?;
        for (i, plane) in data
            .as_mut()
            .chunks_exact_mut(size / usize::try_from(dims[0])?)
            .enumerate()
        {
            match frame(i)? {
                WanVaeFrame::Neutral => {}
                WanVaeFrame::Image(image) => {
                    image.validate_parent(host)?;
                    let bytes = image.bytes().bytes();
                    write_rgb(
                        image.width() as usize,
                        image.height() as usize,
                        width,
                        height,
                        plane,
                        |p| [0, 1, 2].map(|c| f32::from(bytes[4 * p + c]) / 255.),
                    )?;
                }
                WanVaeFrame::FloatImage(image) => {
                    ensure!(
                        host.owns(image.bytes()),
                        "driving frame belongs to another Host account"
                    );
                    let (sw, sh) = (image.width() as usize, image.height() as usize);
                    write_rgb(sw, sh, width, height, plane, |p| image.rgb_at(p))?;
                }
            }
        }
        Ok(ManagedHostTensor::new(
            ProgramValueId::new(WanVaeFamily::INPUT_ID)?,
            tensor,
            data.freeze(),
        )?)
    }
}

fn write_rgb(
    sw: usize,
    sh: usize,
    width: usize,
    height: usize,
    out: &mut [u8],
    pixel: impl Fn(usize) -> [f32; 3],
) -> Result<()> {
    let plane = width * height;
    crate::image_input::centered_area_rgb(sw, sh, width, height, pixel, |index, rgb| {
        for (c, value) in rgb.into_iter().enumerate() {
            let pixel = bf16::from_f32(value * 2. - 1.);
            ensure!(pixel.is_finite(), "nonfinite source video color");
            let offset = 2 * (c * plane + index);
            out[offset..offset + 2].copy_from_slice(&pixel.to_le_bytes());
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrum_runtime::{HostMemoryClassLimits, HostMemoryLimits};
    #[test]
    fn area_pool_overlaps_edges_and_neutral_continuation_is_zero() {
        let host = HostMemoryAccount::new(
            HostMemoryLimits::new(
                1 << 20,
                HostMemoryClassLimits {
                    input_preprocess_bytes: 1 << 20,
                    output_bytes: 1 << 20,
                    transfer_staging_bytes: 1 << 20,
                    weight_backing_bytes: 1 << 20,
                },
            )
            .unwrap(),
        );
        let mut raw = host
            .allocate_zeroed(HostMemoryClass::InputPreprocess, 11 * 9 * 4)
            .unwrap();
        for (i, p) in raw.as_mut().chunks_exact_mut(4).enumerate() {
            p.copy_from_slice(&[(i % 11 * 20) as u8, (i / 11 * 20) as u8, 255, 0]);
        }
        let image = ManagedRgba8Image::from_rgba8(
            &host,
            raw.freeze(),
            11,
            9,
            crate::image_input::ImageInputLimits::default(),
        )
        .unwrap();
        let c = WanVaeConfig::new(WanVaeDirection::Encode, 5, 8, 8).unwrap();
        let ports = c
            .encoder_media_input(&host, |t| {
                Ok(if t == 0 {
                    WanVaeFrame::Image(image.clone())
                } else {
                    WanVaeFrame::Neutral
                })
            })
            .unwrap();
        let data = ports.bytes().bytes();
        let at = |i: usize| bf16::from_le_bytes([data[i * 2], data[i * 2 + 1]]);
        // The symmetric crop removes columns 0 and 10. Columns 1/2 and 2/3
        // contribute to the first two red cells; rows 0/1 to the first green.
        for (i, avg) in [(0, 30.), (1, 50.), (64, 10.), (128, 255.)] {
            assert_eq!(at(i), bf16::from_f32(2. * (avg / 255.) - 1.));
        }
        assert!(data[3 * 64 * 2..].iter().all(|b| *b == 0));
    }
}
