use super::*;
use ferrum_runtime::{HostMemoryError, ManagedHostBuffer};

/// The cold writer owns the entire admitted allocation until every directed
/// readback completes. A partially filled window is never visible as a hit.
pub struct HostPoseWindowFill<'a> {
    fill: Option<PoseCacheFill<'a, HostPoseStorage>>,
    target: Option<ManagedHostBuffer>,
    layers: usize,
    codes: usize,
    stride: usize,
    completed: usize,
    selected: bool,
    next_preparation_issued: bool,
}

/// An empty transfer destination for one actual upcoming window. It carries no
/// cache identity: only the normal selection with a content hash can publish it.
pub struct HostWindowPreparation {
    storage: HostPoseStorage,
    frames: Range<usize>,
    tokens_per_frame: usize,
    hidden: usize,
    layers: usize,
    rows: usize,
    length: usize,
    physical: usize,
}

pub struct PreparedHostWindow {
    plan: HostWindowPreparation,
    buffer: ManagedHostBuffer,
}

impl PreparedHostWindow {
    pub fn physical_bytes(&self) -> usize {
        self.plan.physical
    }

    pub fn matches(&self, key: &PoseWindowKey) -> bool {
        self.plan.tokens_per_frame == key.tokens_per_frame
            && self.plan.hidden == key.hidden
            && key.frames.iter().copied().eq(self.plan.frames.clone())
    }

    pub fn into_retirement(self) -> HostPoseBlock {
        HostPoseBlock(HostPoseAllocation::Block(self.buffer.freeze()))
    }
}

#[derive(Debug, thiserror::Error)]
pub(super) enum WindowAllocationError {
    #[error(transparent)]
    Host(#[from] HostMemoryError),
    #[cfg(feature = "cuda")]
    #[error(transparent)]
    Cuda(#[from] ferrum_kernels::backend::cuda::vnext_runtime::CudaDeviceRuntimeError),
    #[error("prepared pose window still has shared native storage: {0:?}")]
    Shared(ManagedHostBytes),
}

/// Keeps the registration context and any still-referenced backing with the original error.
#[derive(thiserror::Error)]
#[error("{source}")]
pub struct HostWindowPreparationError {
    source: WindowAllocationError,
    _plan: HostWindowPreparation,
}

impl std::fmt::Debug for HostWindowPreparationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.source.fmt(f)
    }
}

impl HostWindowPreparationError {
    pub fn is_temporary_capacity(&self) -> bool {
        match &self.source {
            WindowAllocationError::Host(error) => error.is_temporary_capacity(),
            #[cfg(feature = "cuda")]
            WindowAllocationError::Cuda(ferrum_kernels::backend::cuda::vnext_runtime::CudaDeviceRuntimeError::PinnedHostCapacity { requested, limit, .. }) => requested <= limit,
            _ => false,
        }
    }
}

impl HostWindowPreparation {
    pub fn prepare(self) -> Result<PreparedHostWindow, HostWindowPreparationError> {
        self.prepare_with(HostPoseStorage::pin_input)
    }

    fn prepare_with(
        self,
        register: impl FnOnce(
            &HostPoseStorage,
            ManagedHostBytes,
        ) -> Result<ManagedHostBytes, WindowAllocationError>,
    ) -> Result<PreparedHostWindow, HostWindowPreparationError> {
        let result = self
            .storage
            .allocate_empty_window(self.rows, self.layers, self.length)
            .map_err(WindowAllocationError::from)
            .and_then(|bytes| register(&self.storage, bytes))
            .and_then(|bytes| bytes.try_thaw().map_err(WindowAllocationError::Shared));
        match result {
            Ok(buffer) => Ok(PreparedHostWindow { plan: self, buffer }),
            Err(source) => Err(HostWindowPreparationError {
                source,
                _plan: self,
            }),
        }
    }
}

impl HostPoseStorage {
    fn allocate_empty_window(
        &self,
        rows: usize,
        layers: usize,
        length: usize,
    ) -> Result<ManagedHostBytes, HostMemoryError> {
        let start =
            tracing::enabled!(target: "ferrum_models::wan::pose_archive", tracing::Level::DEBUG)
                .then(std::time::Instant::now);
        let target = self
            .host
            .allocate_zeroed(HostMemoryClass::InputPreprocess, length)?;
        if let Some(start) = start {
            tracing::debug!(target: "ferrum_models::wan::pose_archive",
                rows, layers, bytes = length, allocate_zeroed_us = start.elapsed().as_micros(),
                "allocated cold Wan pose window before registration");
        }
        Ok(target.freeze())
    }
}

impl<'a> PoseCacheFill<'a, HostPoseStorage> {
    pub fn begin_window(self) -> Result<HostPoseWindowFill<'a>, VNextError> {
        self.begin_window_with(HostPoseStorage::finish)
    }

    fn begin_window_with(
        self,
        register: impl FnOnce(
            &HostPoseStorage,
            ManagedHostBytes,
        ) -> Result<ManagedHostBytes, VNextError>,
    ) -> Result<HostPoseWindowFill<'a>, VNextError> {
        self.begin_window_with_preparation(&mut None, register)
    }

    pub fn begin_prepared_window(
        self,
        prepared: &mut Option<PreparedHostWindow>,
    ) -> Result<HostPoseWindowFill<'a>, VNextError> {
        self.begin_window_with_preparation(prepared, HostPoseStorage::finish)
    }

    fn begin_window_with_preparation(
        self,
        prepared: &mut Option<PreparedHostWindow>,
        register: impl FnOnce(
            &HostPoseStorage,
            ManagedHostBytes,
        ) -> Result<ManagedHostBytes, VNextError>,
    ) -> Result<HostPoseWindowFill<'a>, VNextError> {
        let storage = &self.cache.storage;
        if storage.layout != PackedLayout::Window || !self.window.blocks.is_empty() {
            return Err(invalid("expected a new directed INT8 window fill"));
        }
        let stride = storage.dtype.block_bytes(&self.window.key)?;
        let layers = self.cache.blocks;
        let length = stride
            .checked_mul(layers)
            .ok_or_else(|| invalid("window size overflow"))?;
        let codes = self.window.key.elements();
        let target = if let Some(ready) = prepared.as_ref() {
            if !ready.matches(&self.window.key)
                || ready.plan.layers != layers
                || ready.buffer.len() != length
                || !Arc::ptr_eq(&storage.host, &ready.plan.storage.host)
            {
                return Err(invalid("prepared window does not match the selected fill"));
            }
            #[cfg(feature = "cuda")]
            match (&storage.pin, &ready.plan.storage.pin) {
                (None, None) => {}
                (Some(a), Some(b)) if Arc::ptr_eq(a, b) => {}
                _ => {
                    return Err(invalid(
                        "prepared window belongs to a different CUDA runtime",
                    ))
                }
            }
            tracing::debug!(target: "ferrum_models::wan::pose_archive",
                first_frame = ready.plan.frames.start, end_frame = ready.plan.frames.end,
                physical_bytes = ready.physical_bytes(), "adopted prepared Wan pose window");
            prepared.take().expect("selected preparation").buffer
        } else {
            let bytes = storage
                .allocate_empty_window(self.window.key.rows, layers, length)
                .map_err(invalid)?;
            register(storage, bytes)?
                .try_thaw()
                .map_err(|_| invalid("new pose window has shared ownership"))?
        };
        Ok(HostPoseWindowFill {
            fill: Some(self),
            target: Some(target),
            layers,
            codes,
            stride,
            completed: 0,
            selected: false,
            next_preparation_issued: false,
        })
    }
}

impl HostPoseWindowFill<'_> {
    /// Schedule at most one additional owner, only after this writer has its
    /// own allocation. No speculative LRU change or eviction is permitted.
    pub fn next_window_preparation(
        &mut self,
        frames: Range<usize>,
    ) -> Option<HostWindowPreparation> {
        let fill = self.fill.as_ref()?;
        let key = &fill.window.key;
        let cache = &fill.cache;
        let same_frames = |k: &PoseWindowKey| k.frames.iter().copied().eq(frames.clone());
        if self.next_preparation_issued
            || frames.is_empty()
            || same_frames(key)
            || cache.windows.iter().any(|w| same_frames(&w.key))
        {
            return None;
        }
        let rows = frames.len().checked_mul(key.tokens_per_frame)?;
        let length = cache
            .storage
            .dtype
            .bytes_for_rows(rows, key.hidden)
            .ok()?
            .checked_mul(self.layers)?;
        let physical = cache.storage.host.backing_bytes(length).ok()?;
        if cache
            .used
            .checked_add(fill.window.bytes)?
            .checked_add(physical)?
            > cache.capacity
        {
            return None;
        }
        self.next_preparation_issued = true;
        Some(HostWindowPreparation {
            storage: cache.storage.clone(),
            frames,
            tokens_per_frame: key.tokens_per_frame,
            hidden: key.hidden,
            layers: self.layers,
            rows,
            length,
            physical,
        })
    }

    /// Both returned ranges are relative to this exclusive whole-window target.
    pub fn layer_target(
        &mut self,
        index: usize,
    ) -> Result<(&mut ManagedHostBuffer, Range<usize>, Range<usize>), VNextError> {
        if index != self.completed || index >= self.layers {
            return Err(invalid("directed fill requires successive layer indices"));
        }
        let target = self
            .target
            .as_mut()
            .ok_or_else(|| invalid("pose window is already frozen"))?;
        // The complete extent stride * layers was checked before allocation.
        let start = index * self.stride;
        let split = start + self.codes;
        self.selected = true;
        Ok((target, start..split, split..start + self.stride))
    }

    /// Call only after both writes for this layer have completed.
    pub fn complete_layer(&mut self, index: usize) -> Result<(), VNextError> {
        if !self.selected || index != self.completed {
            return Err(invalid("no matching directed layer target"));
        }
        self.completed += 1;
        self.selected = false;
        Ok(())
    }

    pub fn is_complete(&self) -> bool {
        self.completed == self.layers
    }

    pub fn finish_window(&mut self) -> Result<(), VNextError> {
        if !self.is_complete() {
            return Err(invalid("incomplete directed pose window"));
        }
        let fill = self
            .fill
            .as_mut()
            .ok_or_else(|| invalid("pose window already committed"))?;
        if let Some(target) = self.target.take() {
            let owner = Arc::new(target.freeze());
            // select() reserved all layer slots. This creates only range metadata.
            for i in 0..self.layers {
                fill.window
                    .blocks
                    .push(HostPoseBlock(HostPoseAllocation::Window {
                        owner: owner.clone(),
                        layer: i * self.stride..(i + 1) * self.stride,
                    }));
            }
        }
        Ok(())
    }

    /// On a validation failure the writer keeps the complete native owner.
    pub fn commit(&mut self) -> Result<(), VNextError> {
        self.finish_window()?;
        self.fill.take().expect("finished window fill").commit()
    }

    pub fn into_uncommitted_blocks(mut self) -> Vec<HostPoseBlock> {
        let Some(fill) = self.fill.take() else {
            return Vec::new();
        };
        let mut blocks = fill.into_uncommitted_blocks();
        if let Some(target) = self.target.take() {
            blocks.push(HostPoseBlock(HostPoseAllocation::Block(target.freeze())));
        }
        blocks
    }
}

#[cfg(test)]
mod tests;
