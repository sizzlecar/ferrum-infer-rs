use super::*;
use ferrum_runtime::{
    HostMemoryAccount, HostMemoryClass, ManagedHostBytes, ManagedHostTensor, ProgramValueId,
};

/// BF16 host storage. The cache owns an exact-sized immutable allocation for
/// each block and passes a shared view directly to the next component.
pub struct HostPoseStorage {
    host: HostMemoryAccount,
    projection_input: ProgramValueId,
}
impl HostPoseStorage {
    pub fn bf16(host: HostMemoryAccount, projection_input: ProgramValueId) -> Self {
        Self {
            host,
            projection_input,
        }
    }
}
impl PoseBlockStorage for HostPoseStorage {
    type Input = ManagedHostTensor;
    type Block = ManagedHostBytes;
    type Read = ManagedHostTensor;
    fn block_bytes(&self, window: &PoseWindowKey) -> Result<usize, VNextError> {
        window
            .elements
            .checked_mul(2)
            .ok_or_else(|| invalid("BF16 byte extent overflow"))
    }
    fn put(
        &self,
        window: &PoseWindowKey,
        input: &ManagedHostTensor,
    ) -> Result<Self::Block, VNextError> {
        if input.tensor() != &window.bf16_spec()? {
            return Err(invalid(
                "pose block input must be contiguous BF16 [tokens,hidden]",
            ));
        }
        let mut owned = self
            .host
            .allocate_zeroed(HostMemoryClass::InputPreprocess, self.block_bytes(window)?)
            .map_err(invalid)?;
        owned.as_mut().copy_from_slice(input.bytes().bytes());
        Ok(owned.freeze())
    }
    fn take(&self, window: &PoseWindowKey, block: &Self::Block) -> Result<Self::Read, VNextError> {
        ManagedHostTensor::new(
            self.projection_input.clone(),
            window.bf16_spec()?,
            block.clone(),
        )
    }
}
