use super::*;
use crate::mt19937::{Mt19937, SCRATCH_BYTES};

impl StaticContextPlan {
    /// Number of usize entries needed to shuffle one block. RNG state occupies
    /// an additional fixed-size array on the stack during this operation.
    pub fn freenoise_scratch_slots(&self) -> usize {
        self.step.min(self.frames - self.length)
    }

    /// Apply FreeNoise once to the initial noise, before the first solver step.
    /// A fresh Torch CPU generator is independent from the normal draws. Each
    /// shuffle is shared across batch/channel planes, and subsequent blocks
    /// read the already-modified tensor. No additional latent backing is used.
    pub fn apply_freenoise<T: Copy>(
        &self,
        seed: u64,
        shape: SpatiotemporalLatentShape,
        noise: &mut [T],
        scratch: &mut [usize],
    ) -> Result<(), ContextError> {
        self.check_tensor::<T>(shape, noise.len())?;
        if scratch.len() < self.freenoise_scratch_slots() {
            return Err(ContextError::ScratchExtent);
        }
        if self.frames == self.length {
            return Ok(());
        }
        let [_, _, time, height, width] = shape.ncthw_dims();
        let pixels = height * width;
        let mut state = [0; SCRATCH_BYTES];
        let mut rng = Mt19937::seeded(seed, &mut state);
        for start in (0..time - self.length).step_by(self.step) {
            let destination = start + self.length;
            let slots = self.step.min(time - destination);
            let permutation = &mut scratch[..slots];
            randperm(&mut rng, permutation);
            for channel in noise.chunks_exact_mut(time * pixels) {
                for (i, &j) in permutation.iter().enumerate() {
                    let from = (start + j) * pixels;
                    channel.copy_within(from..from + pixels, (destination + i) * pixels);
                }
            }
        }
        Ok(())
    }
}

/// ATen's CPU randperm uses a forward shuffle for small n and a 64-bit
/// inside-out Fisher-Yates shuffle for large n (TensorFactories.cpp).
fn randperm(rng: &mut Mt19937, out: &mut [usize]) {
    let n = out.len();
    if n < u32::MAX as usize / 20 {
        for (i, index) in out.iter_mut().enumerate() {
            *index = i;
        }
        for i in 0..n.saturating_sub(1) {
            out.swap(i, i + rng.next_u32() as usize % (n - i));
        }
    } else {
        for i in 0..n {
            let draw = (u64::from(rng.next_u32()) << 32) | u64::from(rng.next_u32());
            let j = (draw % (i as u64 + 1)) as usize;
            out[i] = out[j];
            out[j] = i;
        }
    }
}
