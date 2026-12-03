//! Request-local cache of pose block *inputs*. Only completely filled windows
//! may supply a later `kv_from_input` projection. A window's causal anchor,
//! ordered pose frames and source identity are part of its key.
use ferrum_runtime::{ElementType, ResolvedTensorLayout, ResolvedTensorSpec, VNextError};
use std::collections::VecDeque;
mod device_plan;
mod host;
mod prefetch;
mod resident;
mod upload_plan;
pub use device_plan::{device_pose_input_mapping, device_pose_mappings, DevicePosePhase};
pub(crate) use device_plan::{pose_codec_node, CODES, SCALES};
pub use device_plan::{CODES as PACKED_CODES, SCALES as PACKED_SCALES};
pub use host::{
    AdmittedHostWindow, EncodedHostPose, HostPoseBlock, HostPoseStorage, HostPoseWindowFill,
    HostWindowPreparation, HostWindowPreparationError, PoseCacheDtype, PreparedHostWindow,
};
pub use prefetch::{
    PosePrefetchTicket, PoseTransferFailure, PoseUploadLane, PoseUploadTiming, PoseWindowUploads,
};
pub use resident::{DevicePoseStorage, ResidentPoseBlock, ResidentPoseHandoff};
pub use upload_plan::PoseUploadPlan;

fn invalid(reason: impl std::fmt::Display) -> VNextError {
    VNextError::InvalidExecutionPlan {
        reason: format!("Wan pose cache: {reason}"),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PoseWindowKey {
    source_sha256: [u8; 32],
    // Actual pose conditioning indices after the context handler: includes
    // the causal anchor when present and excludes the generation reference.
    frames: Vec<usize>,
    tokens_per_frame: usize,
    hidden: usize,
    rows: usize,
    elements: usize,
}
impl PoseWindowKey {
    pub fn new(
        source_sha256: [u8; 32],
        frames: Vec<usize>,
        tokens_per_frame: usize,
        hidden: usize,
    ) -> Result<Self, VNextError> {
        let rows = frames
            .len()
            .checked_mul(tokens_per_frame)
            .ok_or_else(|| invalid("token count overflow"))?;
        let elements = rows
            .checked_mul(hidden)
            .ok_or_else(|| invalid("element count overflow"))?;
        if elements == 0 {
            return Err(invalid("empty pose window"));
        }
        Ok(Self {
            source_sha256,
            frames,
            tokens_per_frame,
            hidden,
            rows,
            elements,
        })
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn hidden(&self) -> usize {
        self.hidden
    }
    pub fn elements(&self) -> usize {
        self.elements
    }
    pub fn bf16_spec(&self) -> Result<ResolvedTensorSpec, VNextError> {
        ResolvedTensorSpec::new(
            vec![self.rows as u64, self.hidden as u64],
            ElementType::Bf16,
            ResolvedTensorLayout::Contiguous,
        )
    }
}

/// A backend owns the actual storage and any transfer fences. Replacement and
/// reads go through this same backend, keeping ownership with the payload.
pub trait PoseBlockStorage {
    type Input;
    type Block;
    type Read;
    fn block_bytes(&self, window: &PoseWindowKey) -> Result<usize, VNextError>;
    fn window_bytes(&self, key: &PoseWindowKey, blocks: usize) -> Result<usize, VNextError> {
        self.block_bytes(key)?
            .checked_mul(blocks)
            .ok_or_else(|| invalid("window size overflow"))
    }
    fn put(
        &self,
        window: &PoseWindowKey,
        layer: usize,
        input: &Self::Input,
    ) -> Result<Self::Block, VNextError>;
    fn take(&self, window: &PoseWindowKey, block: &Self::Block) -> Result<Self::Read, VNextError>;
}

struct Window<B> {
    key: PoseWindowKey,
    blocks: Vec<B>,
    bytes: usize,
}

pub struct PoseBranchCache<S: PoseBlockStorage> {
    storage: S,
    blocks: usize,
    capacity: usize,
    used: usize,
    // Least recently selected first. One cache belongs to one denoising request.
    windows: VecDeque<Window<S::Block>>,
}

impl<S: PoseBlockStorage> PoseBranchCache<S> {
    pub fn new(storage: S, blocks: usize, capacity_bytes: usize) -> Result<Self, VNextError> {
        if blocks == 0 || capacity_bytes == 0 {
            return Err(invalid("empty block count or byte budget"));
        }
        Ok(Self {
            storage,
            blocks,
            capacity: capacity_bytes,
            used: 0,
            windows: VecDeque::new(),
        })
    }
    pub fn resident_bytes(&self) -> usize {
        self.used
    }

    /// Transfer every payload to the caller for explicit, fallible retirement.
    pub fn into_blocks(self) -> impl Iterator<Item = S::Block> {
        self.windows.into_iter().flat_map(|window| window.blocks)
    }
    fn window_bytes(&self, key: &PoseWindowKey) -> Result<usize, VNextError> {
        let bytes = self.storage.window_bytes(key, self.blocks)?;
        if bytes == 0 || bytes > self.capacity {
            return Err(invalid("window exceeds cache budget"));
        }
        Ok(bytes)
    }
    /// Extract just the LRU owners an ensuing miss would replace, before
    /// admitting a new window. Their native close errors belong to the caller.
    pub fn take_evictions(&mut self, key: &PoseWindowKey) -> Result<Vec<S::Block>, VNextError> {
        if self.windows.iter().any(|w| &w.key == key) {
            return Ok(vec![]);
        }
        let target = self.capacity - self.window_bytes(key)?;
        let mut remaining = self.used;
        let mut count = 0usize;
        for w in &self.windows {
            if remaining <= target {
                break;
            }
            remaining -= w.bytes;
            count = count
                .checked_add(w.blocks.len())
                .ok_or_else(|| invalid("eviction count overflow"))?;
        }
        let mut owners = Vec::new();
        owners.try_reserve_exact(count).map_err(invalid)?;
        while self.used > target {
            let w = self.windows.pop_front().expect("accounted resident window");
            self.used -= w.bytes;
            owners.extend(w.blocks);
        }
        Ok(owners)
    }
    /// Select once at the start of a forward. The first unwindowed step uses
    /// the live K/V it just produced. A later selection of a committed window
    /// yields a hit, from which every block input can be read repeatedly.
    pub fn select(&mut self, key: PoseWindowKey) -> Result<PoseCacheSelection<'_, S>, VNextError> {
        if let Some(index) = self.windows.iter().position(|w| w.key == key) {
            let window = self.windows.remove(index).expect("located cached window");
            self.windows.push_back(window);
            return Ok(PoseCacheSelection::Hit(PoseCacheHit {
                storage: &self.storage,
                window: self.windows.back().expect("selected window"),
            }));
        }
        let bytes = self.window_bytes(&key)?;
        let mut blocks = Vec::new();
        blocks.try_reserve_exact(self.blocks).map_err(invalid)?;
        while self.used > self.capacity - bytes {
            let evicted = self.windows.pop_front().expect("accounted resident window");
            self.used -= evicted.bytes;
        }
        Ok(PoseCacheSelection::Miss(PoseCacheFill {
            cache: self,
            window: Window { key, blocks, bytes },
        }))
    }
}

pub enum PoseCacheSelection<'a, S: PoseBlockStorage> {
    Hit(PoseCacheHit<'a, S>),
    Miss(PoseCacheFill<'a, S>),
}
pub struct PoseCacheHit<'a, S: PoseBlockStorage> {
    storage: &'a S,
    window: &'a Window<S::Block>,
}
impl<S: PoseBlockStorage> Copy for PoseCacheHit<'_, S> {}
impl<S: PoseBlockStorage> Clone for PoseCacheHit<'_, S> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<S: PoseBlockStorage> PoseCacheHit<'_, S> {
    pub fn take(&self, index: usize) -> Result<S::Read, VNextError> {
        let block = self
            .window
            .blocks
            .get(index)
            .ok_or_else(|| invalid("block index outside cached window"))?;
        self.storage.take(&self.window.key, block)
    }
}

pub struct PoseCacheFill<'a, S: PoseBlockStorage> {
    cache: &'a mut PoseBranchCache<S>,
    window: Window<S::Block>,
}
impl<S: PoseBlockStorage> PoseCacheFill<'_, S> {
    pub fn put(&mut self, index: usize, input: &S::Input) -> Result<(), VNextError> {
        self.insert_with(index, |storage, key| storage.put(key, index, input))
    }
    fn insert_with(
        &mut self,
        index: usize,
        make: impl FnOnce(&S, &PoseWindowKey) -> Result<S::Block, VNextError>,
    ) -> Result<(), VNextError> {
        if index != self.window.blocks.len() || index >= self.cache.blocks {
            return Err(invalid("fill requires successive block indices"));
        }
        let block = make(&self.cache.storage, &self.window.key)?;
        self.window.blocks.push(block);
        Ok(())
    }
    /// Withdraw an unfinished transaction for explicit native retirement.
    /// Its blocks have never been visible as a cache hit.
    pub fn is_complete(&self) -> bool {
        self.window.blocks.len() == self.cache.blocks
    }
    pub fn into_uncommitted_blocks(self) -> Vec<S::Block> {
        self.window.blocks
    }
    /// Dropping an incomplete fill releases its owners. No partial window
    /// becomes visible to the next generation step.
    pub fn commit(self) -> Result<(), VNextError> {
        if !self.is_complete() {
            return Err(invalid("incomplete pose window"));
        }
        self.cache.used += self.window.bytes;
        self.cache.windows.push_back(self.window);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
