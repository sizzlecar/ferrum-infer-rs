//! The statically locked, noncausal SageAttention 1.0.6 BF16 boundary.
use std::mem::size_of;

pub const OPERATOR: &str = "ferrum.cuda.sage_dense_attention";
pub const EXPORTS: [&str; 4] = [
    "ferrum_sage_dense_group_prepare_v1",
    "ferrum_sage_dense_group_run_v1",
    "ferrum_sage_dense_prepare_v1",
    "ferrum_sage_dense_run_v1",
];

/// Validate the independently selectable Sage artifact at packaging and resolution.
/// Its optional Cargo selector is separate from the original CUDA build-unit set.
pub fn validate_package_contract(
    abi: &str,
    exports: &[String],
) -> Result<(), crate::CudaNativeBuildCoverageError> {
    use crate::CudaNativeBuildCoverageError::{MissingExport, WrongOperatorAbi};
    if abi != "1" {
        return Err(WrongOperatorAbi {
            unit: OPERATOR,
            expected: "1",
            actual: abi.into(),
        });
    }
    for export in EXPORTS {
        if !exports.iter().any(|item| item == export) {
            return Err(MissingExport {
                unit: OPERATOR,
                export,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod package_tests {
    use super::*;
    #[test]
    fn optional_package_requires_both_rectangular_and_shared_prefix_abis() {
        let mut exports = EXPORTS.map(String::from).to_vec();
        validate_package_contract("1", &exports).unwrap();
        assert!(validate_package_contract("2", &exports).is_err());
        exports.remove(0);
        assert!(validate_package_contract("1", &exports).is_err());
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Request {
    pub abi: u32,
    pub size: u32,
    pub batches: u32,
    pub heads: u32,
    pub queries: u32,
    pub keys: u32,
    pub dimension: u32,
    pub scale: f32,
}

impl Request {
    pub fn new(
        batches: u32,
        heads: u32,
        queries: u32,
        keys: u32,
        dimension: u32,
        scale: f32,
    ) -> Result<Self, &'static str> {
        let r = Self {
            abi: 1,
            size: size_of::<Self>() as u32,
            batches,
            heads,
            queries,
            keys,
            dimension,
            scale,
        };
        r.workspace_bytes()?;
        Ok(r)
    }
    /// Q and K are signed bytes, V is FP16 and each Q128 or K64 tile has
    /// one FP32 scale. Padding belongs to the invocation's workspace.
    pub fn workspace_bytes(&self) -> Result<u64, &'static str> {
        if self.abi != 1
            || self.size as usize != size_of::<Self>()
            || self.dimension != 128
            || !(1..=65535).contains(&self.batches)
            || !(1..=65535).contains(&self.heads)
            || self.queries == 0
            || self.keys == 0
            || !self.scale.is_finite()
            || self.scale <= 0.
        {
            return Err("invalid dense SageAttention request");
        }
        let bh = u64::from(self.batches) * u64::from(self.heads);
        let q = bh * u64::from(self.queries).div_ceil(128);
        let k = bh * u64::from(self.keys).div_ceil(64);
        let bound = i64::MAX as u64 / 8;
        if q > bound / (128 * 128) || k > bound / (64 * 128) {
            return Err("dense SageAttention workspace overflow");
        }
        Ok(q * (128 * 128 + 4) + k * (64 * 128 * 3 + 4))
    }
}
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Info {
    pub abi: u32,
    pub size: u32,
    pub workspace_bytes: u64,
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
    pub q: Span,
    pub k: Span,
    pub v: Span,
    pub y: Span,
    pub workspace: Span,
}
const _: () = {
    assert!(size_of::<Request>() == 32);
    assert!(size_of::<Info>() == 16);
    assert!(size_of::<Bindings>() == 80);
};

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rectangular_quantization_tiles_are_charged_per_batch_and_head() {
        let r = Request::new(2, 3, 129, 65, 128, 128f32.sqrt().recip()).unwrap();
        assert_eq!(
            r.workspace_bytes().unwrap(),
            6 * (2 * (128 * 128 + 4) + 2 * (64 * 128 * 3 + 4))
        );
        assert!(Request::new(65535, 65535, u32::MAX, u32::MAX, 128, 1.).is_err());
        assert!(Request::new(1, 1, 1, 1, 32, 1.).is_err());
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GroupRequest {
    pub abi: u32,
    pub size: u32,
    pub groups: u32,
    pub heads: u32,
    pub queries: u32,
    pub prefix: u32,
    pub suffix: u32,
    pub dimension: u32,
    pub scale: f32,
}
impl GroupRequest {
    pub fn new(
        groups: u32,
        heads: u32,
        queries: u32,
        prefix: u32,
        suffix: u32,
        dimension: u32,
        scale: f32,
    ) -> Result<Self, &'static str> {
        let r = Self {
            abi: 1,
            size: size_of::<Self>() as u32,
            groups,
            heads,
            queries,
            prefix,
            suffix,
            dimension,
            scale,
        };
        r.workspace_bytes()?;
        Ok(r)
    }
    pub fn workspace_bytes(self) -> Result<u64, &'static str> {
        if self.abi != 1
            || self.size as usize != size_of::<Self>()
            || self.groups < 2
            || self.suffix == 0
            || self.prefix.checked_add(self.suffix).is_none()
        {
            return Err("invalid grouped SageAttention request");
        }
        Request::new(
            self.groups,
            self.heads,
            self.queries,
            self.prefix,
            self.dimension,
            self.scale,
        )?;
        let heads = u64::from(self.heads);
        let groups = u64::from(self.groups);
        let q = groups * heads * u64::from(self.queries).div_ceil(128);
        let prefix = u64::from(self.prefix).div_ceil(64);
        let tail = (u64::from(self.prefix % 64) + u64::from(self.suffix)).div_ceil(64);
        let keys = heads
            .checked_mul(prefix + (groups - 1) * tail)
            .ok_or("grouped key overflow")?;
        if keys > i64::MAX as u64 / 8 / (64 * 128) {
            return Err("grouped SageAttention scratch overflow");
        }
        Ok(q * (128 * 128 + 4) + keys * (64 * 128 * 3 + 4))
    }
}
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GroupBindings {
    pub q: Span,
    pub prefix_k: Span,
    pub prefix_v: Span,
    pub suffix_k: Span,
    pub suffix_v: Span,
    pub y: Span,
    pub workspace: Span,
}
const _: () = {
    assert!(size_of::<GroupRequest>() == 36);
    assert!(size_of::<GroupBindings>() == 112);
};
