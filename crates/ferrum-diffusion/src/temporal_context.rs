//! Static, overlapping temporal windows for contiguous [N,C,T,H,W] latents.
//! A causal prefix participates in evaluation and is cropped before fusion.
use crate::SpatiotemporalLatentShape;
use std::ops::Range;
use thiserror::Error;

mod freenoise;
mod pyramid;
pub use pyramid::PyramidFusion;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ContextError {
    #[error("context requires positive time and window length, and overlap smaller than length")]
    InvalidGeometry,
    #[error("retained index {0} does not fit every extracted window")]
    RetainedIndex(usize),
    #[error("NCTHW tensor shape or storage does not match the temporal plan")]
    TensorExtent,
    #[error("temporal working storage is too small")]
    ScratchExtent,
    #[error("pyramid fusion requires one prediction for each window in order")]
    WindowCount,
}

/// One plan is shared by all evaluations. Window positions and weights do not
/// depend on the denoising step. Retained slots index the *local* slice, where
/// each such slot takes its value from the same index of the full tensor.
#[derive(Debug, Clone)]
pub struct StaticContextPlan {
    frames: usize,
    length: usize,
    step: usize,
    causal: bool,
    cond_retain: Box<[usize]>,
    latent_retain: Box<[usize]>,
}

impl StaticContextPlan {
    pub fn new(
        frames: usize,
        context_length: usize,
        overlap: usize,
        causal_window_fix: bool,
        cond_retain: &[usize],
        latent_retain: &[usize],
    ) -> Result<Self, ContextError> {
        if frames == 0 || context_length == 0 || overlap >= context_length {
            return Err(ContextError::InvalidGeometry);
        }
        let length = context_length.min(frames);
        if let Some(&invalid) = cond_retain
            .iter()
            .chain(latent_retain)
            .find(|&&i| i >= length)
        {
            return Err(ContextError::RetainedIndex(invalid));
        }
        Ok(Self {
            frames,
            length,
            step: context_length - overlap,
            causal: causal_window_fix,
            cond_retain: cond_retain.into(),
            latent_retain: latent_retain.into(),
        })
    }

    pub fn window_count(&self) -> usize {
        (self.frames - self.length).div_ceil(self.step) + 1
    }

    pub fn window(&self, index: usize) -> Option<StaticContextWindow<'_>> {
        if index >= self.window_count() {
            return None;
        }
        // The final full-size window ends exactly at the last frame.
        let start = (index * self.step).min(self.frames - self.length);
        Some(StaticContextWindow { plan: self, start })
    }

    pub fn windows(&self) -> impl ExactSizeIterator<Item = StaticContextWindow<'_>> {
        (0..self.window_count()).map(|i| self.window(i).expect("window index is in range"))
    }

    /// Includes the pre-window causal slot in the execution budget.
    pub fn maximum_forward_frames(&self) -> usize {
        self.length + usize::from(self.causal && self.length < self.frames)
    }

    fn check_tensor<T>(
        &self,
        shape: SpatiotemporalLatentShape,
        elements: usize,
    ) -> Result<(), ContextError> {
        if shape.ncthw_dims()[2] != self.frames
            || shape.element_count() != elements
            || shape.byte_len::<T>().is_err()
        {
            return Err(ContextError::TensorExtent);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct StaticContextWindow<'a> {
    plan: &'a StaticContextPlan,
    start: usize,
}

impl<'a> StaticContextWindow<'a> {
    /// Whether the scheduler actually split the full latent into windows.
    pub fn is_windowed(&self) -> bool {
        self.plan.frames > self.plan.length
    }

    pub fn output_frames(self) -> Range<usize> {
        self.start..self.start + self.plan.length
    }

    pub fn causal_prefix(self) -> usize {
        usize::from(self.plan.causal && self.start > 0)
    }

    pub fn forward_frames(self) -> usize {
        self.plan.length + self.causal_prefix()
    }

    fn indices(self, retained: &'a [usize]) -> impl ExactSizeIterator<Item = usize> + 'a {
        let first = self.start - self.causal_prefix();
        (0..self.forward_frames()).map(move |i| if retained.contains(&i) { i } else { first + i })
    }

    pub fn latent_indices(self) -> impl ExactSizeIterator<Item = usize> + 'a {
        self.indices(&self.plan.latent_retain)
    }

    /// Conditioning whose time extent equals the full latent time extent.
    pub fn conditioning_indices(self) -> impl ExactSizeIterator<Item = usize> + 'a {
        self.indices(&self.plan.cond_retain)
    }

    /// Conditioning with missing leading frames, e.g. a motion clip of T-1
    /// alongside a T-frame latent with a leading reference frame. Comfy's
    /// temporal-offset path slices this tensor separately from retained slots.
    pub fn offset_conditioning_indices(
        self,
        missing_prefix: std::num::NonZeroUsize,
    ) -> Range<usize> {
        let missing = missing_prefix.get();
        let skip = (missing - self.causal_prefix()).min(self.plan.length);
        (self.start + skip).saturating_sub(missing)
            ..self.output_frames().end.saturating_sub(missing)
    }

    /// Positive pyramid weights on the cropped output span.
    pub fn pyramid_weights(self) -> impl ExactSizeIterator<Item = usize> {
        let len = self.plan.length;
        (0..len).map(move |i| (i + 1).min(len - i))
    }
}

#[cfg(test)]
mod tests;
