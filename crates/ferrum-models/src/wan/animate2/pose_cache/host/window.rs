use super::*;
use ferrum_runtime::{HostMemoryError, ManagedHostBuffer, ReclaimableHostBuffer};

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
    length: usize,
    physical: usize,
}

pub struct PreparedHostWindow {
    plan: HostWindowPreparation,
    buffer: ReclaimableHostBuffer,
}

/// The actual selected miss claimed this target. Other callers can no longer withdraw it.
pub struct AdmittedHostWindow {
    plan: HostWindowPreparation,
    buffer: ManagedHostBuffer,
}

impl AdmittedHostWindow {
    pub fn into_retirement(self) -> HostPoseBlock {
        HostPoseBlock(HostPoseAllocation::Block(self.buffer.freeze()))
    }
}

impl PreparedHostWindow {
    pub fn physical_bytes(&self) -> usize {
        self.buffer.retained_bytes()
    }

    pub fn matches(&self, key: &PoseWindowKey) -> bool {
        self.plan.matches(key)
    }

    /// At commit or cancellation deliver an already-observed unregister failure immediately.
    /// A successful target stays reclaimable until the following actual miss claims it.
    pub fn finish_registration(self) -> Result<Self, HostWindowPreparationError> {
        if let Some(owner) = self.buffer.unconfirmed_retirement() {
            return Err(HostWindowPreparationError {
                source: WindowAllocationError::Unregister(owner),
                _plan: self.plan,
            });
        }
        Ok(self)
    }

    pub fn claim(self) -> Result<Option<AdmittedHostWindow>, HostWindowPreparationError> {
        match self.buffer.claim() {
            Ok(buffer) => Ok(buffer.map(|buffer| AdmittedHostWindow {
                plan: self.plan,
                buffer,
            })),
            Err(owner) => Err(HostWindowPreparationError {
                source: WindowAllocationError::Unregister(owner),
                _plan: self.plan,
            }),
        }
    }

    pub fn into_retirement(self) -> Result<Option<HostPoseBlock>, HostWindowPreparationError> {
        Ok(self.claim()?.map(AdmittedHostWindow::into_retirement))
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
    #[error("unconfirmed speculative Host native retirement: {0:?}")]
    Unregister(ManagedHostBytes),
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
    fn matches(&self, key: &PoseWindowKey) -> bool {
        self.tokens_per_frame == key.tokens_per_frame
            && self.hidden == key.hidden
            && key.frames.iter().copied().eq(self.frames.clone())
    }

    pub fn prepare(self) -> Result<PreparedHostWindow, HostWindowPreparationError> {
        self.prepare_with(HostPoseStorage::pin_input)
    }

    fn prepare_with(
        self,
        register: impl FnOnce(&HostPoseStorage, &ManagedHostBytes) -> Result<(), WindowAllocationError>,
    ) -> Result<PreparedHostWindow, HostWindowPreparationError> {
        let result = self.storage.host.prepare_reclaimable_buffer(
            HostMemoryClass::InputPreprocess,
            self.length,
            |bytes| register(&self.storage, bytes),
            WindowAllocationError::Shared,
        );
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
        prepared: &mut Option<AdmittedHostWindow>,
    ) -> Result<HostPoseWindowFill<'a>, VNextError> {
        self.begin_window_with_preparation(prepared, HostPoseStorage::finish)
    }

    fn begin_window_with_preparation(
        self,
        prepared: &mut Option<AdmittedHostWindow>,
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
            if !ready.plan.matches(&self.window.key)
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
                physical_bytes = ready.plan.physical, "adopted prepared Wan pose window");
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

impl PoseBranchCache<HostPoseStorage> {
    /// Only a request's empty cache may plan a first-window target before conditioning.
    pub fn first_window_preparation(
        &self,
        geometry: crate::wan::animate2::sampling::FirstPoseWindow,
        hidden: usize,
    ) -> Option<HostWindowPreparation> {
        if self.storage.layout != PackedLayout::Window || !self.windows.is_empty() || self.used != 0
        {
            return None;
        }
        self.plan_window(
            geometry.frames,
            geometry.tokens_per_frame,
            hidden,
            self.capacity,
        )
    }

    fn plan_window(
        &self,
        frames: Range<usize>,
        tokens_per_frame: usize,
        hidden: usize,
        available: usize,
    ) -> Option<HostWindowPreparation> {
        let rows = frames.len().checked_mul(tokens_per_frame)?;
        let length = self
            .storage
            .dtype
            .bytes_for_rows(rows, hidden)
            .ok()?
            .checked_mul(self.blocks)?;
        let physical = self.storage.host.backing_bytes(length).ok()?;
        (physical <= available).then(|| HostWindowPreparation {
            storage: self.storage.clone(),
            frames,
            tokens_per_frame,
            hidden,
            layers: self.blocks,
            length,
            physical,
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
        let available = cache
            .capacity
            .checked_sub(cache.used)?
            .checked_sub(fill.window.bytes)?;
        let plan = cache.plan_window(frames, key.tokens_per_frame, key.hidden, available)?;
        self.next_preparation_issued = true;
        Some(plan)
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
