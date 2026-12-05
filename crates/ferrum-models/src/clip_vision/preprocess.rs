//! Comfy CLIPVisionEncode crop=none. Interpolate RGB in floating point,
//! round to the nearest byte once after both axes, then normalize in NCHW.
use crate::image_input::ManagedRgba8Image;
use anyhow::{Context, Result};
use ferrum_runtime::{HostMemoryAccount, HostMemoryClass, ManagedHostBytes};

pub const IMAGE_SIZE: usize = 224;
const MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];
const PLANE: usize = IMAGE_SIZE * IMAGE_SIZE;

#[derive(Clone, Copy)]
struct Filter {
    start: usize,
    end: usize,
    start_from_center: f32,
    inverse_scale: f32,
    total: f32,
}

impl Filter {
    fn new(index: usize, source: usize) -> Self {
        let scale = source as f32 / IMAGE_SIZE as f32;
        let center = (index as f32 + 0.5) * scale;
        let radius = 2.0 * scale.max(1.0);
        let start = ((center - radius + 0.5) as usize).min(source);
        let mut filter = Self {
            start,
            end: ((center + radius + 0.5) as usize).min(source),
            start_from_center: (-scale).mul_add(index as f32 + 0.5, start as f32),
            inverse_scale: 1.0 / scale.max(1.0),
            total: 0.0,
        };
        filter.total = (filter.start..filter.end).map(|i| filter.weight(i)).sum();
        filter
    }

    // Keys cubic with a=-0.5, the antialias variant used by interpolate.
    fn weight(&self, i: usize) -> f32 {
        // ATen evaluates distance relative to the first tap. Preserve its
        // CUDA F32 multiply-adds on both lobes before the final RGB byte round.
        let offset = (i - self.start) as f32 + self.start_from_center;
        let x = ((offset + 0.5) * self.inverse_scale).abs();
        if x < 1.0 {
            (1.5_f32.mul_add(x, -2.5) * x).mul_add(x, 1.0)
        } else if x < 2.0 {
            (x - 5.0).mul_add(x, 8.0).mul_add(x, -4.0) * -0.5
        } else {
            0.0
        }
    }

    fn apply(&self, mut pixel: impl FnMut(usize) -> [f32; 3]) -> [f32; 3] {
        let mut rgb = [0.0; 3];
        for i in self.start..self.end {
            let w = self.weight(i) / self.total;
            let v = pixel(i);
            for c in 0..3 {
                rgb[c] = v[c].mul_add(w, rgb[c]);
            }
        }
        rgb
    }
}

/// Returns contiguous little-endian F32 [1,3,224,224] on the input's host
/// account. Alpha is discarded before resizing, as in clip_preprocess.
pub fn preprocess_no_crop(
    host: &HostMemoryAccount,
    image: &ManagedRgba8Image,
) -> Result<ManagedHostBytes> {
    image.validate_parent(host)?;
    let (width, height) = (image.width() as usize, image.height() as usize);
    let source = image.bytes().bytes();
    preprocess_rgb(host, width, height, |x, y| {
        let i = (y * width + x) * 4;
        std::array::from_fn(|c| f32::from(source[i + c]) / 255.0)
    })
}

pub(super) fn preprocess_fitted(
    host: &HostMemoryAccount,
    frame: &crate::video_input::VideoColorFrame,
    width: usize,
    height: usize,
) -> Result<ManagedHostBytes> {
    use crate::video_input::VideoColorFrame;
    let (sw, sh) = match frame {
        VideoColorFrame::Rgba8(i) => {
            i.validate_parent(host)?;
            (i.width() as usize, i.height() as usize)
        }
        VideoColorFrame::GbrPlanarF32(i) => {
            anyhow::ensure!(
                host.owns(i.bytes()),
                "CLIP driving frame belongs to another Host account"
            );
            (i.width() as usize, i.height() as usize)
        }
    };
    let pixel = |p: usize| match frame {
        VideoColorFrame::Rgba8(i) => {
            [0, 1, 2].map(|c| f32::from(i.bytes().bytes()[4 * p + c]) / 255.0)
        }
        VideoColorFrame::GbrPlanarF32(i) => i.rgb_at(p),
    };
    if (width, height) == (sw, sh) {
        return preprocess_rgb(host, width, height, |x, y| pixel(y * width + x));
    }
    let bytes = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(12))
        .context("CLIP fitted frame extent overflow")?;
    let mut fitted = host.allocate_zeroed(HostMemoryClass::InputPreprocess, bytes)?;
    let rgb: &mut [[f32; 3]] = bytemuck::try_cast_slice_mut(fitted.as_mut())
        .map_err(|_| anyhow::anyhow!("unaligned fitted CLIP input"))?;
    crate::image_input::centered_area_rgb(sw, sh, width, height, pixel, |index, value| {
        rgb[index] = value;
        Ok(())
    })?;
    preprocess_rgb(host, width, height, |x, y| rgb[y * width + x])
}

fn preprocess_rgb(
    host: &HostMemoryAccount,
    width: usize,
    height: usize,
    rgb: impl Fn(usize, usize) -> [f32; 3],
) -> Result<ManagedHostBytes> {
    let class = HostMemoryClass::InputPreprocess;
    let mut output = host.allocate_zeroed(class, PLANE * 3 * 4)?;
    let mut store = |x: usize, y: usize, values: [f32; 3]| {
        for c in 0..3 {
            let byte = (255.0 * values[c]).clamp(0.0, 255.0).round_ties_even();
            // Torch's CUDA scalar division multiplies by the F32 reciprocal.
            let value = (byte * (1.0 / 255.0) - MEAN[c]) / STD[c];
            let i = (c * PLANE + y * IMAGE_SIZE + x) * 4;
            output.as_mut()[i..i + 4].copy_from_slice(&value.to_le_bytes());
        }
    };
    if (width, height) == (IMAGE_SIZE, IMAGE_SIZE) {
        for y in 0..height {
            for x in 0..width {
                store(x, y, rgb(x, y));
            }
        }
        return Ok(output.freeze());
    }
    // Vertical resampling reads horizontal F32 values before byte rounding.
    let bytes = height
        .checked_mul(IMAGE_SIZE * 3 * 4)
        .context("CLIP intermediate size overflow")?;
    let mut intermediate = host.allocate_zeroed(class, bytes)?;
    let rows: &mut [[f32; 3]] = bytemuck::try_cast_slice_mut(intermediate.as_mut())
        .map_err(|_| anyhow::anyhow!("unaligned CLIP intermediate backing"))?;
    let horizontal: [Filter; IMAGE_SIZE] = std::array::from_fn(|x| Filter::new(x, width));
    for y in 0..height {
        for (x, filter) in horizontal.iter().enumerate() {
            rows[y * IMAGE_SIZE + x] = filter.apply(|i| rgb(i, y));
        }
    }
    for y in 0..IMAGE_SIZE {
        let filter = Filter::new(y, height);
        for x in 0..IMAGE_SIZE {
            store(x, y, filter.apply(|i| rows[i * IMAGE_SIZE + x]));
        }
    }
    Ok(output.freeze())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image_input::tests::{host, limits, managed};

    #[test]
    fn fitted_motion_frame_crops_to_video_geometry_before_clip_resizing() {
        let account = host(4 << 20);
        let image = ManagedRgba8Image::from_rgba8(
            &account,
            managed(&account, &[255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255]),
            3,
            1,
            limits(),
        )
        .unwrap();
        let green = ManagedRgba8Image::from_rgba8(
            &account,
            managed(&account, &[0, 255, 0, 255]),
            1,
            1,
            limits(),
        )
        .unwrap();
        let fitted = preprocess_fitted(
            &account,
            &crate::video_input::VideoColorFrame::Rgba8(image),
            1,
            1,
        )
        .unwrap();
        assert_eq!(
            fitted.bytes(),
            preprocess_no_crop(&account, &green).unwrap().bytes()
        );
    }
    #[test]
    fn stretches_full_width_ignores_alpha_and_normalizes_rgb_planes() {
        let account = host(2 << 20);
        let image = ManagedRgba8Image::from_rgba8(
            &account,
            managed(&account, &[0, 128, 255, 0, 255, 128, 0, 255]),
            2,
            1,
            limits(),
        )
        .unwrap();
        let pixels = preprocess_no_crop(&account, &image).unwrap();
        let read = |c: usize, y: usize, x: usize| {
            let i = (c * PLANE + y * IMAGE_SIZE + x) * 4;
            f32::from_le_bytes(pixels.bytes()[i..i + 4].try_into().unwrap())
        };
        for y in [0, 112, 223] {
            assert_eq!(read(0, y, 0), -MEAN[0] / STD[0]);
            assert_eq!(read(0, y, 223), (1.0 - MEAN[0]) / STD[0]);
            assert_eq!(read(2, y, 0), (1.0 - MEAN[2]) / STD[2]);
            assert_eq!(read(2, y, 223), -MEAN[2] / STD[2]);
            assert_eq!(read(1, y, 112), (128.0 / 255.0 - MEAN[1]) / STD[1]);
        }
    }

    #[test]
    fn bicubic_rounds_a_near_half_byte_after_both_axes() {
        let account = host(2 << 20);
        let gray = [102_u8, 213, 68, 179];
        let output = preprocess_rgb(&account, gray.len(), 1, |x, _| {
            [f32::from(gray[x]) / 255.0; 3]
        })
        .unwrap();
        // The frozen CUDA bicubic filter gives 210.50003 at this location.
        let i = (112 * IMAGE_SIZE + 87) * 4;
        let red = f32::from_le_bytes(output.bytes()[i..i + 4].try_into().unwrap());
        assert_eq!(red, (211.0 * (1.0 / 255.0) - MEAN[0]) / STD[0]);
    }

    #[test]
    fn rounded_gray_bytes_use_the_cuda_scalar_reciprocal() {
        let account = host(2 << 20);
        let pixels =
            preprocess_rgb(&account, 1, 1, |_, _| [0.0, 117.0 / 255.0, 106.0 / 255.0]).unwrap();
        for (channel, byte) in [(1, 117.0_f32), (2, 106.0)] {
            let start = channel * PLANE * 4;
            let value = f32::from_le_bytes(pixels.bytes()[start..start + 4].try_into().unwrap());
            assert_eq!(value, (byte * (1.0 / 255.0) - MEAN[channel]) / STD[channel]);
        }
    }
}
