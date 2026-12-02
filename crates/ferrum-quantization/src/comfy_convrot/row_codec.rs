//! BF16 row-wise cache encoding used by comfy-kitchen v0.2.37
//! `quantize_int8_rowwise_convrot64_kernel`. The scale is F32 per token.
//! Work space is one H256 group, independent of the number of token rows.
use super::{a8_reference::rotate_staged, invalid, Result};
use half::bf16;

#[derive(Clone, Copy, Debug)]
pub struct ComfyConvRotRowCodec {
    width: usize,
    group: usize,
}
impl ComfyConvRotRowCodec {
    pub fn new(width: usize) -> Result<Self> {
        let group = [256, 64, 16, 4]
            .into_iter()
            .find(|&g| width != 0 && width % g == 0)
            .ok_or_else(|| invalid("ConvRot row width must be divisible by four"))?;
        width
            .checked_mul(2)
            .ok_or_else(|| invalid("BF16 row byte extent overflow"))?;
        Ok(Self { width, group })
    }
    pub fn group_size(self) -> usize {
        self.group
    }

    pub fn encode_bf16_le(self, input: &[u8], codes: &mut [u8]) -> Result<f32> {
        self.check_extents(input.len(), codes.len())?;
        let mut scratch = [0.0; 256];
        let group = &mut scratch[..self.group];
        let mut maximum = 0.0f32;
        for source in input.chunks_exact(self.group * 2) {
            rotate_source(source, group)?;
            for &v in group.iter() {
                maximum = maximum.max(v.abs());
            }
        }
        let scale = (maximum.min(bf16::MAX.to_f32()) * (1.0f32 / 127.0)).max(1e-30);
        let denominator = bf16::from_f32(scale).to_f32();
        for (source, out) in input
            .chunks_exact(self.group * 2)
            .zip(codes.chunks_exact_mut(self.group))
        {
            rotate_source(source, group)?;
            for (code, &v) in out.iter_mut().zip(group.iter()) {
                let quotient = bf16::from_f32(bf16::from_f32(v).to_f32() / denominator).to_f32();
                *code = quotient.round_ties_even().clamp(-128.0, 127.0) as i8 as u8;
            }
        }
        Ok(scale)
    }
    pub fn decode_bf16_le(self, codes: &[u8], scale: f32, output: &mut [u8]) -> Result<()> {
        self.check_extents(output.len(), codes.len())?;
        if !scale.is_finite() || scale <= 0.0 {
            return Err(invalid("invalid ConvRot token scale"));
        }
        let mut scratch = [0.0; 256];
        let group = &mut scratch[..self.group];
        for (source, out) in codes
            .chunks_exact(self.group)
            .zip(output.chunks_exact_mut(self.group * 2))
        {
            for (v, &code) in group.iter_mut().zip(source) {
                *v = f32::from(code as i8) * scale;
            }
            rotate_staged(group)?;
            for (bytes, &v) in out.chunks_exact_mut(2).zip(group.iter()) {
                bytes.copy_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
            }
        }
        Ok(())
    }
    fn check_extents(self, bf16_bytes: usize, i8_bytes: usize) -> Result<()> {
        if bf16_bytes != self.width * 2 || i8_bytes != self.width {
            return Err(invalid("ConvRot row extents differ"));
        }
        Ok(())
    }
}
fn rotate_source(source: &[u8], group: &mut [f32]) -> Result<()> {
    for (v, bytes) in group.iter_mut().zip(source.chunks_exact(2)) {
        *v = bf16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])).to_f32();
    }
    rotate_staged(group)
}
