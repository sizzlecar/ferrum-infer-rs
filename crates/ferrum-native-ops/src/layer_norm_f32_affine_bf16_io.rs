//! Locked ABI for centered two-pass F32 LayerNorm with BF16 activation ports.
pub const OPERATOR: &str = "ferrum.cuda.layer_norm_f32_affine_bf16_io";
pub const EXPORTS: [&str; 1] = ["ferrum_layer_norm_f32_affine_bf16_io_launch"];
/// Rust ABI declaration used to fingerprint this provider across crate boundaries.
pub const ABI_SOURCE: &[u8] = include_bytes!("layer_norm_f32_affine_bf16_io.rs");
pub const NUMERICAL_IDENTITY: &str = "BF16 input widened to F32; same 256-lane two-pass population variance, F32 mean, sqrt, division and independent affine multiplies/add as layer_norm.f32; one RN BF16 output conversion; no global workspace or implicit stream";

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Request {
    pub abi: u32,
    pub size: u32,
    pub rows: u64,
    pub width: u64,
    pub epsilon: f32,
    pub reserved: u32,
}
impl Request {
    pub fn new(rows: u64, width: u64, epsilon: f32) -> Result<Self, String> {
        if rows == 0 || !(1..=(1 << 24)).contains(&width) || rows > (i64::MAX as u64) / (width * 2)
        {
            return Err("LayerNorm shape exceeds the population or address-space bound".into());
        }
        if !(1e-12..=1.).contains(&epsilon) {
            return Err("LayerNorm epsilon must be in [1e-12,1]".into());
        }
        Ok(Self {
            abi: 1,
            size: size_of::<Self>() as u32,
            rows,
            width,
            epsilon,
            reserved: 0,
        })
    }
}
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Span {
    pub address: u64,
    pub bytes: u64,
}
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Bindings {
    pub input: Span,
    pub scale: Span,
    pub bias: Span,
    pub output: Span,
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
    fn wire_layout_and_extents_match_the_native_row_grid_and_population_reduction() {
        let r = Request::new(i32::MAX as u64, 1 << 24, 1e-6).unwrap();
        assert_eq!((r.abi, r.size, r.reserved), (1, 32, 0));
        assert_eq!(size_of::<Bindings>(), 64);
        for (rows, width, eps) in [
            (0, 1, 1.),
            (u64::MAX, 1, 1.),
            (1, 0, 1.),
            (1, (1 << 24) + 1, 1.),
            (1, 1, 0.),
            (1, 1, f32::NAN),
        ] {
            assert!(Request::new(rows, width, eps).is_err());
        }
        assert!(validate_package_contract("1", &[EXPORTS[0].into()]).is_ok());
        assert!(validate_package_contract("1", &[]).is_err());
        assert!(validate_package_contract("2", &[EXPORTS[0].into()]).is_err());
    }
}
