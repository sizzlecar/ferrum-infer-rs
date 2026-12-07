//! Optional image-to-embedding provider for a causal model.
use ferrum_runtime::{HostMemoryAccount, ManagedHostTensor};
use ferrum_types::Result;

#[derive(Clone, Copy, Debug)]
pub struct VisionTokenIds {
    pub start: u32,
    pub end: u32,
    pub image: u32,
    pub video: u32,
}
pub struct EncodedVisionImage {
    pub grid_thw: [usize; 3],
    pub spatial_merge_size: usize,
    pub rows: ManagedHostTensor,
}

pub trait CausalVisionEncoder: Send + Sync {
    fn token_ids(&self) -> VisionTokenIds;
    fn schema(&self) -> &crate::CausalInputSchema;
    fn host(&self) -> &HostMemoryAccount;
    fn encode_image(&self, encoded: &[u8]) -> Result<EncodedVisionImage>;
}
