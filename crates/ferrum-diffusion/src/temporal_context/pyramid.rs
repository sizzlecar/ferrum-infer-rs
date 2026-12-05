use super::*;

/// Ordered FP32 reduction over an evaluation's windows. Callers own the full
/// output and T weight sums, and can release each window after accumulation.
pub struct PyramidFusion<'a> {
    plan: &'a StaticContextPlan,
    shape: SpatiotemporalLatentShape,
    output: &'a mut [f32],
    sums: &'a mut [f32],
    next: usize,
}

impl<'a> PyramidFusion<'a> {
    pub fn new(
        plan: &'a StaticContextPlan,
        shape: SpatiotemporalLatentShape,
        output: &'a mut [f32],
        sums: &'a mut [f32],
    ) -> Result<Self, ContextError> {
        plan.check_tensor::<f32>(shape, output.len())?;
        if sums.len() != plan.frames {
            return Err(ContextError::ScratchExtent);
        }
        output.fill(0.0);
        sums.fill(0.0);
        Ok(Self {
            plan,
            shape,
            output,
            sums,
            next: 0,
        })
    }

    pub fn next_window(&self) -> Option<StaticContextWindow<'a>> {
        self.plan.window(self.next)
    }

    /// Accumulate an entire forward output in NCTHW order. The causal anchor
    /// is skipped independently in each batch/channel plane before weighting.
    pub fn accumulate(&mut self, prediction: &[f32]) -> Result<(), ContextError> {
        let window = self.next_window().ok_or(ContextError::WindowCount)?;
        let [batch, channels, time, height, width] = self.shape.ncthw_dims();
        let pixels = height * width;
        let forward_plane = window.forward_frames() * pixels;
        if prediction.len() != batch * channels * forward_plane {
            return Err(ContextError::TensorExtent);
        }
        // A clip that fits one window bypasses Comfy's context handler:
        // preserve the denoiser output without a lossy multiply/divide pair.
        if self.plan.window_count() == 1 {
            self.output.copy_from_slice(prediction);
            self.sums.fill(1.0);
            self.next += 1;
            return Ok(());
        }
        let cropped = window.causal_prefix() * pixels;
        for (input, output) in prediction
            .chunks_exact(forward_plane)
            .zip(self.output.chunks_exact_mut(time * pixels))
        {
            let first = window.start * pixels;
            for ((src, dst), weight) in input[cropped..]
                .chunks_exact(pixels)
                .zip(output[first..].chunks_exact_mut(pixels))
                .zip(window.pyramid_weights())
            {
                let weight = weight as f32;
                for (v, x) in dst.iter_mut().zip(src) {
                    *v += *x * weight;
                }
            }
        }
        for (sum, w) in self.sums[window.output_frames()]
            .iter_mut()
            .zip(window.pyramid_weights())
        {
            *sum += w as f32;
        }
        self.next += 1;
        Ok(())
    }

    pub fn finish(self) -> Result<(), ContextError> {
        if self.next != self.plan.window_count() {
            return Err(ContextError::WindowCount);
        }
        if self.plan.window_count() == 1 {
            return Ok(());
        }
        let [_, _, time, height, width] = self.shape.ncthw_dims();
        let pixels = height * width;
        for channel in self.output.chunks_exact_mut(time * pixels) {
            // Every frame occurs in at least one window with positive weight.
            for (frame, sum) in channel.chunks_exact_mut(pixels).zip(self.sums.iter()) {
                for x in frame {
                    *x /= sum;
                }
            }
        }
        Ok(())
    }
}
