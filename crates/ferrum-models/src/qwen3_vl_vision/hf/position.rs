//! HF learned-table gather uses F32 interpolation weights/products/sum, then
//! the actual native F32 visual dtype. No intermediate BF16 rounding occurs.
use super::*;
use ferrum_quantization::ArchiveTensor;
use half::bf16;
pub const QWEN3_VL_HF_POSITION_PROFILE: &str =
    "qwen3_5.hf_input.positions.f32_coords_weights_products_leftfold.libm0215_axial.f32.v1";
impl Qwen3VLVisionHfConfig {
    fn position_extents(&self) -> Result<[usize; 3]> {
        let rows = self.rows()?;
        let extent = |width: u64| -> Result<usize> {
            Ok(usize::try_from(
                rows.checked_mul(width)
                    .and_then(|n| n.checked_mul(4))
                    .context("HF visual position extent overflow")?,
            )?)
        };
        Ok([
            extent(self.architecture().hidden_size())?,
            extent(self.architecture().head_dim())?,
            extent(self.architecture().head_dim())?,
        ])
    }
    /// All three independent physical grants, excluding the borrowed original
    /// BF16 table and already-live patch/decoded-image owners.
    pub fn position_input_backing_bytes(&self, host: &HostMemoryAccount) -> Result<usize> {
        self.position_extents()?
            .into_iter()
            .try_fold(0usize, |sum, n| {
                sum.checked_add(host.backing_bytes(n)?)
                    .context("HF physical position capacity overflow")
            })
    }
    pub fn managed_position_inputs(
        &self,
        host: &HostMemoryAccount,
        table: &ArchiveTensor<'_>,
    ) -> Result<[ManagedHostTensor; 3]> {
        self.check()?;
        let a = self.architecture();
        ensure!(
            table.external_name() == super::super::Qwen3VLVisionFamily::POSITION_EXTERNAL_NAME
                && table.element_type() == Some(ElementType::Bf16)
                && table.shape() == [a.position_embeddings(), a.hidden_size()],
            "original HF visual position identity/dtype/shape differs"
        );
        let d = usize::try_from(a.head_dim())?;
        let h = usize::try_from(a.hidden_size())?;
        let rows = usize::try_from(self.rows()?)?;
        let side = usize::try_from(a.position_embeddings().isqrt())?;
        ensure!(
            d <= 256
                && d % 4 == 0
                && side <= 1 << 24
                && self.grid().height() <= 1 << 24
                && self.grid().width() <= 1 << 24,
            "HF position coordinates exceed declared numerical profile"
        );
        // The retained archive region is immutable throughout this borrow.
        // Read its slice once for both validation and the four taps per channel.
        let table = table.bytes();
        ensure!(
            table
                .chunks_exact(2)
                .all(|v| u16::from_le_bytes(v.try_into().unwrap()) & 0x7f80 != 0x7f80),
            "nonfinite original learned visual positions"
        );
        let lengths = self.position_extents()?;
        let mut grants = host
            .reserve_many(&lengths.map(|n| (HostMemoryClass::InputPreprocess, n)))?
            .into_iter();
        let mut pos = grants.next().unwrap().allocate_zeroed()?;
        let mut cos = grants.next().unwrap().allocate_zeroed()?;
        let mut sin = grants.next().unwrap().allocate_zeroed()?;
        let (positions, cosine, sine) = (pos.as_mut(), cos.as_mut(), sin.as_mut());
        let merge = a.merge_size() as usize;
        let width = self.grid().width() as usize;
        let height = self.grid().height() as usize;
        let mut inverse = [0f32; 256 / 4];
        let inverse = &mut inverse[..d / 4];
        for (frequency, inv) in inverse.iter_mut().enumerate() {
            *inv = 1. / libm::powf(10000., (2 * frequency) as f32 / (d / 2) as f32);
        }
        let axis_bytes = inverse.len() * 4;
        for row in 0..rows {
            let y = row / (merge * merge * (width / merge)) * merge + (row / merge) % merge;
            let x = (row / (merge * merge)) % (width / merge) * merge + row % merge;
            let (ys, yw) = taps(y, height, side);
            let (xs, xw) = taps(x, width, side);
            let weights = [yw[0] * xw[0], yw[0] * xw[1], yw[1] * xw[0], yw[1] * xw[1]];
            let locations = [
                ys[0] * side + xs[0],
                ys[0] * side + xs[1],
                ys[1] * side + xs[0],
                ys[1] * side + xs[1],
            ];
            // Each tap reads a contiguous BF16 row. Check the four spans once
            // so adjacent channels can be evaluated together. The four F32
            // additions for each channel still run in tap order.
            let taps = locations.map(|location| {
                let offset = location * h * 2;
                table[offset..offset + h * 2].as_chunks::<2>().0
            });
            let start = row * h * 4;
            let output = positions[start..start + h * 4].as_chunks_mut::<4>().0;
            let mut finite = true;
            for (channel, out) in output.iter_mut().enumerate() {
                let mut value = 0f32;
                for tap in 0..4 {
                    let v = bf16::from_bits(u16::from_le_bytes(taps[tap][channel])).to_f32();
                    value += v * weights[tap];
                }
                finite &= value.is_finite();
                *out = value.to_le_bytes();
            }
            ensure!(finite, "HF F32 position interpolation overflow");
            // In merge order the row index is the sum of the indices at
            // (y, 0) and (0, x). Each is the first use of its axis coordinate.
            let first_y = (y / merge * width + y % merge) * merge;
            let first_x = row - first_y;
            let start = row * d * 4;
            for (coordinate, first, offset) in [(y, first_y, 0), (x, first_x, axis_bytes)] {
                let dest = start + offset;
                if first != row {
                    let src = first * d * 4 + offset;
                    cosine.copy_within(src..src + axis_bytes, dest);
                    sine.copy_within(src..src + axis_bytes, dest);
                    continue;
                }
                for (frequency, &inv) in inverse.iter().enumerate() {
                    let phase = coordinate as f32 * inv;
                    let o = dest + frequency * 4;
                    cosine[o..o + 4].copy_from_slice(&libm::cosf(phase).to_le_bytes());
                    sine[o..o + 4].copy_from_slice(&libm::sinf(phase).to_le_bytes());
                }
            }
            // Both halves have the same [y, x] frequency order.
            let middle = start + 2 * axis_bytes;
            cosine.copy_within(start..middle, middle);
            sine.copy_within(start..middle, middle);
        }
        let input =
            |name: &str, width: usize, bytes: ManagedHostBytes| -> Result<ManagedHostTensor> {
                Ok(ManagedHostTensor::new(
                    ProgramValueId::new(name)?,
                    ResolvedTensorSpec::new(
                        vec![rows as u64, width as u64],
                        ElementType::F32,
                        ResolvedTensorLayout::Contiguous,
                    )?,
                    bytes,
                )?)
            };
        Ok([
            input(Qwen3VLVisionHfFamily::POSITIONS_ID, h, pos.freeze())?,
            input(Qwen3VLVisionHfFamily::COSINE_ID, d, cos.freeze())?,
            input(Qwen3VLVisionHfFamily::SINE_ID, d, sin.freeze())?,
        ])
    }
}
fn taps(index: usize, length: usize, side: usize) -> ([usize; 2], [f32; 2]) {
    // The fixed HF helper computes its closed form directly in F32, rather
    // than evaluating a F64 endpoint interpolation and converting once.
    let coordinate = index as f32 * (side - 1) as f32 / length.saturating_sub(1).max(1) as f32;
    let low = libm::floorf(coordinate) as usize;
    let fraction = coordinate - low as f32;
    (
        [low.min(side - 1), (low + 1).min(side - 1)],
        [1. - fraction, fraction],
    )
}
