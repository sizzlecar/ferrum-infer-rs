//! Wan Animate-2 dual-branch diffusion transformer.
mod checkpoint;
pub mod conditioning;
pub mod pose_cache;
pub use checkpoint::WanAnimate2Checkpoint;

pub const BLOCKS: usize = 40;
pub const WIDTH: u64 = 5120;
pub const INNER: u64 = 13824;
pub const HEADS: u64 = 40;
pub const HEAD_DIM: u64 = WIDTH / HEADS;
