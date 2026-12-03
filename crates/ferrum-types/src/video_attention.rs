//! Numerical profiles for video attention.
use serde::{Deserialize, Serialize};

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WanAttentionProfile {
    #[default]
    Bf16Sdpa,
    SageDenseV1,
}

/// Single-head spatial BF16 attention. Both profiles keep softmax and
/// probabilities in F32 and round the final output to BF16.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpatialAttentionProfile {
    /// Ordered online softmax with bounded per-block scratch.
    #[default]
    OnlineF32,
    /// Tiled BF16 QK and pedantic F32 PV using the CUDA lane's BLAS owner.
    CublasF32,
}
