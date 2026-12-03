use super::*;
use ferrum_runtime::ManagedHostBuffer;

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
        let start =
            tracing::enabled!(target: "ferrum_models::wan::pose_archive", tracing::Level::DEBUG)
                .then(std::time::Instant::now);
        let target = storage
            .host
            .allocate_zeroed(HostMemoryClass::InputPreprocess, length)
            .map_err(invalid)?;
        if let Some(start) = start {
            tracing::debug!(target: "ferrum_models::wan::pose_archive",
                rows = self.window.key.rows(), layers, bytes = length,
                allocate_zeroed_us = start.elapsed().as_micros(),
                "allocated cold Wan pose window before registration");
        }
        // Registration attaches to this allocation but does not hold a byte view.
        // No layer target or external view has been published yet.
        let target = register(storage, target.freeze())?
            .try_thaw()
            .map_err(|_| invalid("new pose window has shared ownership"))?;
        Ok(HostPoseWindowFill {
            fill: Some(self),
            target: Some(target),
            layers,
            codes,
            stride,
            completed: 0,
            selected: false,
        })
    }
}

impl HostPoseWindowFill<'_> {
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
