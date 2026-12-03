//! Numerical profiles for video attention.
use serde::{Deserialize, Serialize};

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WanAttentionProfile {
    #[default]
    Bf16Sdpa,
    SageDenseV1,
}

/// Numerical policy for single-head spatial BF16 attention.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpatialAttentionProfile {
    /// Ordered online softmax with bounded per-block scratch.
    #[default]
    OnlineF32,
    /// Tiled BF16 QK and pedantic F32 PV using the CUDA lane's BLAS owner.
    CublasF32,
    /// CUTLASS memory-efficient BF16 attention with FP32 online accumulation.
    CutlassBf16,
}

impl SpatialAttentionProfile {
    /// The provider for graphs that declare full-precision probabilities.
    /// The fused profile uses an independent operation and numerical contract.
    pub fn strict_profile(self) -> Option<Self> {
        match self {
            Self::OnlineF32 | Self::CublasF32 => Some(self),
            Self::CutlassBf16 => None,
        }
    }
}
