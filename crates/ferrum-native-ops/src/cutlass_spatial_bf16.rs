//! Locked ABI for single-head, token-global CUTLASS spatial BF16 attention.
pub const OPERATOR: &str = "ferrum.cuda.cutlass_spatial_bf16_attention";
pub const EXPORTS: [&str; 2] = [
    "ferrum_cutlass_spatial_bf16_prepare_v1",
    "ferrum_cutlass_spatial_bf16_run_v1",
];
/// Rust ABI declaration used to fingerprint this provider across crate boundaries.
pub const ABI_SOURCE: &[u8] = include_bytes!("cutlass_spatial_bf16.rs");
pub const NUMERICAL_IDENTITY: &str = "NCHW BF16 fused QKV; single head C384; full unmasked keys; finite input; supplied FP32 scale; CUTLASS cb4247394 SM80 32x128 aligned gmem online softmax with BF16 probability fragments and FP32 partial outputs; BF16 final; no dropout; per-sample scratch reused in stream order";

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Request {
    pub abi: u32,
    pub size: u32,
    pub batches: u32,
    pub spatial: u32,
    pub channels: u32,
    pub scale: f32,
}
impl Request {
    pub fn new(
        batches: u64,
        spatial: u64,
        channels: u64,
        scale: f32,
    ) -> Result<Self, &'static str> {
        if !(1..=65535).contains(&batches)
            || !(1..=65535).contains(&spatial)
            || channels != 384
            || !scale.is_finite()
            || scale <= 0.0
        {
            return Err("CUTLASS spatial BF16 requires 1..=65535 images and positions, 384 channels and a finite positive scale");
        }
        Ok(Self {
            abi: 1,
            size: size_of::<Self>() as u32,
            batches: batches as u32,
            spatial: spatial as u32,
            channels: channels as u32,
            scale,
        })
    }
    pub fn workspace_bytes(self) -> u64 {
        u64::from(self.spatial) * u64::from(self.channels) * 12
    }
}
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Span {
    pub address: u64,
    pub bytes: u64,
}
#[repr(C)]
pub struct Bindings {
    pub qkv: Span,
    pub output: Span,
    pub workspace: Span,
}
#[repr(C)]
#[derive(Default)]
pub struct Info {
    pub abi: u32,
    pub size: u32,
    pub workspace_bytes: u64,
}

pub fn validate_package_contract(
    abi: &str,
    exports: &[String],
) -> Result<(), crate::CudaNativeBuildCoverageError> {
    use crate::CudaNativeBuildCoverageError::{MissingExport, WrongOperatorAbi};
    if abi != "1" {
        return Err(WrongOperatorAbi {
            unit: OPERATOR,
            expected: "1",
            actual: abi.to_owned(),
        });
    }
    for export in EXPORTS {
        if !exports.iter().any(|e| e == export) {
            return Err(MissingExport {
                unit: OPERATOR,
                export,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scratch_is_per_sample_and_matches_the_packed_bf16_and_fp32_arrays() {
        let a = Request::new(1, 9216, 384, 0.051).unwrap();
        let b = Request::new(4, 9216, 384, 0.051).unwrap();
        assert_eq!(a.workspace_bytes(), 9216 * 384 * (2 * 4 + 4));
        assert_eq!(b.workspace_bytes(), a.workspace_bytes());
        assert!(Request::new(1, 65536, 384, 0.051).is_err());
        assert!(Request::new(1, 128, 383, 1.0).is_err());
        assert!(Request::new(1, 128, 384, f32::NAN).is_err());
        assert_eq!(
            (
                size_of::<Request>(),
                size_of::<Info>(),
                size_of::<Bindings>()
            ),
            (24, 16, 48)
        );
    }
}
