use super::{family, H14};
use ferrum_runtime::{HostMemoryAccount, ManagedHostTensor};

/// Precision of normalized image values supplied to the patch projection.
/// The original finite F16 weights are exact in both operand formats. The
/// projector accumulates F32, as do the subsequent F32 transformer layers.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum ClipVisionPatchPrecision {
    /// Round each normalized pixel to ten fraction bits, ties to even, and
    /// present it in F32 storage. This models the TF32 convolution operands
    /// independently of the vendor convolution algorithm's reduction order.
    #[default]
    Tf32Rne,
    IeeeF32,
}
impl ClipVisionPatchPrecision {
    pub const fn profile_id(self) -> &'static str {
        match self {
            Self::Tf32Rne => "clip_vision.h14.tf32_rne_patch.f32.penultimate.v1",
            Self::IeeeF32 => "clip_vision.h14.f32.penultimate.v1",
        }
    }
    pub const fn patches_id(self) -> &'static str {
        match self {
            Self::Tf32Rne => "value.clip_vision.tf32_rne_patches",
            Self::IeeeF32 => "value.clip_vision.patches",
        }
    }
    pub fn patch_input(
        self,
        host: &HostMemoryAccount,
        nchw: &[f32],
    ) -> anyhow::Result<ManagedHostTensor> {
        family::patch_input(H14, self, host, nchw)
    }
    pub(super) fn operand(self, pixel: f32) -> f32 {
        if self == Self::IeeeF32 || !pixel.is_finite() {
            return pixel;
        }
        let bits = pixel.to_bits();
        // Discard 13 fraction bits. Adding half an ulp minus one makes the
        // low retained bit select the even neighbor at an exact midpoint.
        let rounded = bits + 0xfff + ((bits >> 13) & 1);
        f32::from_bits(rounded & !0x1fff)
    }
}

#[cfg(test)]
mod tests {
    use super::ClipVisionPatchPrecision::{IeeeF32, Tf32Rne};

    #[test]
    fn tf32_uses_ties_to_even_and_preserves_all_finite_checkpoint_halves() {
        for (bits, rounded) in [
            (0x3f80_0fff, 0x3f80_0000),
            (0x3f80_1000, 0x3f80_0000),
            (0x3f80_1001, 0x3f80_2000),
            (0x3f80_3000, 0x3f80_4000),
            (0xbf80_3000, 0xbf80_4000),
            (0x3fff_f000, 0x4000_0000),
            (0x8000_0000, 0x8000_0000),
        ] {
            let x = f32::from_bits(bits);
            assert_eq!(Tf32Rne.operand(x).to_bits(), rounded);
            assert_eq!(IeeeF32.operand(x).to_bits(), bits);
        }
        for bits in u16::MIN..=u16::MAX {
            let x = half::f16::from_bits(bits).to_f32();
            if x.is_finite() {
                assert_eq!(Tf32Rne.operand(x).to_bits(), x.to_bits());
            }
        }
    }
}
