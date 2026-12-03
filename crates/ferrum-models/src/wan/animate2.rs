//! Wan Animate-2 dual-branch diffusion transformer.
pub mod block;
mod checkpoint;
pub mod conditioning;
pub mod pose_cache;
pub mod projections;
pub mod sampling;
pub use block::{forward_gen, forward_pose, kv_from_input, ContextLengths, WanBlockPlan};
pub use checkpoint::WanAnimate2Checkpoint;

pub const BLOCKS: usize = 40;
pub const WIDTH: u64 = 5120;
pub const INNER: u64 = 13824;
pub const HEADS: u64 = 40;
pub const HEAD_DIM: u64 = WIDTH / HEADS;
/// Inclusive range for Wan pose and reference-image conditioning strengths.
pub const CONDITIONING_STRENGTH_RANGE: std::ops::RangeInclusive<f32> = 0.0..=10.0;
