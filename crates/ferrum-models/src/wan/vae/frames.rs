use super::WanVaeFamily;
use anyhow::{ensure, Context, Result};
use ferrum_execution::TensorExecutionOutput;
use ferrum_runtime::*;
use half::bf16;

pub(super) struct LatentFrames {
    t: usize,
    c: usize,
    h: usize,
    w: usize,
    plane: usize,
}
impl LatentFrames {
    pub fn new(dims: [u64; 4], length: usize) -> Result<Self> {
        let [t, c, h, w] = dims.map(usize::try_from);
        let (t, c, h, w) = (t?, c?, h?, w?);
        let plane = h.checked_mul(w).context("Wan latent plane overflow")?;
        ensure!(
            c == 16 && c.checked_mul(t).and_then(|k| k.checked_mul(plane)) == Some(length),
            "incorrect raw Wan NCTHW latent length"
        );
        Ok(Self { t, c, h, w, plane })
    }
    fn indices(&self, ch: usize, t: usize) -> std::ops::Range<usize> {
        let begin = (ch * self.t + t) * self.plane;
        begin..begin + self.plane
    }
    pub fn input_frame(
        &self,
        host: &HostMemoryAccount,
        t: u64,
        raw: &[f32],
    ) -> Result<ManagedHostTensor> {
        let t = usize::try_from(t)?;
        ensure!(t < self.t, "latent frame is outside video");
        let tensor = ResolvedTensorSpec::new(
            vec![1, self.c as u64, self.h as u64, self.w as u64],
            ElementType::Bf16,
            ResolvedTensorLayout::Contiguous,
        )?;
        let mut bytes = host.allocate_zeroed(
            HostMemoryClass::InputPreprocess,
            usize::try_from(tensor.minimum_storage_bytes()?)?,
        )?;
        for (ch, output) in bytes.as_mut().chunks_exact_mut(self.plane * 2).enumerate() {
            for (&v, dst) in raw[self.indices(ch, t)]
                .iter()
                .zip(output.chunks_exact_mut(2))
            {
                let value = bf16::from_f32(v);
                ensure!(value.is_finite(), "nonfinite Wan decoder latent");
                dst.copy_from_slice(&value.to_le_bytes());
            }
        }
        Ok(ManagedHostTensor::new(
            ProgramValueId::new(WanVaeFamily::INPUT_ID)?,
            tensor,
            bytes.freeze(),
        )?)
    }
    pub fn write_mean(
        &self,
        t: u64,
        readback: &TensorExecutionOutput,
        dest: &mut [f32],
    ) -> Result<()> {
        let t = usize::try_from(t)?;
        ensure!(t < self.t, "latent output frame is outside video");
        let bytes = readback.bytes().bytes();
        ensure!(
            bytes.len() == self.c * self.plane * 2,
            "expected one posterior mean frame"
        );
        for (ch, input) in bytes.chunks_exact(self.plane * 2).enumerate() {
            for (src, dst) in input.chunks_exact(2).zip(&mut dest[self.indices(ch, t)]) {
                *dst = bf16::from_le_bytes([src[0], src[1]]).to_f32();
            }
        }
        Ok(())
    }
}

/// One borrowed model-domain BF16 CHW frame. Conversion performs the
/// original FP32 output affine, clamp and RGB interleave on demand.
pub struct WanDecodedFrame<'a> {
    bytes: &'a [u8],
    width: usize,
    height: usize,
}
impl<'a> WanDecodedFrame<'a> {
    pub(super) fn new(bytes: &'a [u8], width: usize, height: usize) -> Self {
        Self {
            bytes,
            width,
            height,
        }
    }
    pub fn width(&self) -> usize {
        self.width
    }
    pub fn height(&self) -> usize {
        self.height
    }
    fn write<T>(&self, dst: &mut [T], convert: impl Fn(f32) -> T) -> Result<()> {
        let plane = self.width * self.height;
        ensure!(
            dst.len() == 3 * plane,
            "RGB output buffer has incorrect length"
        );
        for (p, pixel) in dst.chunks_exact_mut(3).enumerate() {
            for (ch, out) in pixel.iter_mut().enumerate() {
                let i = 2 * (ch * plane + p);
                let value = bf16::from_le_bytes([self.bytes[i], self.bytes[i + 1]]).to_f32();
                *out = convert(((value + 1.) / 2.).clamp(0., 1.))
            }
        }
        Ok(())
    }
    pub fn write_rgb_f32(&self, dst: &mut [f32]) -> Result<()> {
        self.write(dst, |v| v)
    }
    /// Match the video RGB24 transfer: clamp FP32 then truncate after
    /// multiplying by 255.
    pub fn write_rgb24(&self, dst: &mut [u8]) -> Result<()> {
        self.write(dst, |v| (v * 255.) as u8)
    }
}
