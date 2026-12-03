//! Numerical profiles for Wan Animate-2 dense attention.
use serde::{Deserialize, Serialize};

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WanAttentionProfile {
    #[default]
    Bf16Sdpa,
    SageDenseV1,
}
