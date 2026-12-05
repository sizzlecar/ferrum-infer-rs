//! SD3 discrete-flow sampling with ComfyUI's simple schedule and LCM update.
use ferrum_runtime::PhiloxSeedOffset;
use std::sync::Arc;
use thiserror::Error;

const TABLE_SIZE: usize = 1000;

#[derive(Debug, Clone, Copy)]
pub struct ModelSamplingSd3Shift(f32);

impl ModelSamplingSd3Shift {
    pub fn new(shift: f32) -> Result<Self, LcmError> {
        if !shift.is_finite() || shift <= 0.0 {
            return Err(LcmError::InvalidShift);
        }
        Ok(Self(shift))
    }

    fn training_sigma(self, index: usize) -> f32 {
        // ModelSamplingDiscreteFlow builds its table in FP32, including the
        // round trip through a timestep with multiplier 1000.
        let t = ((index + 1) as f32 / TABLE_SIZE as f32 * TABLE_SIZE as f32) / TABLE_SIZE as f32;
        self.0 * t / (1.0 + (self.0 - 1.0) * t)
    }
}

#[derive(Debug, Clone)]
pub struct FlowMatchLcmSchedule {
    sigmas: Arc<[f32]>,
}

impl FlowMatchLcmSchedule {
    /// Select from the training table in the same order as simple_scheduler.
    /// The last zero ends sampling and does not receive a denoiser evaluation.
    pub fn simple(shift: ModelSamplingSd3Shift, steps: usize) -> Result<Self, LcmError> {
        if !(1..=TABLE_SIZE).contains(&steps) {
            return Err(LcmError::InvalidStepCount);
        }
        let stride = TABLE_SIZE as f64 / steps as f64;
        let mut sigmas = Vec::with_capacity(steps + 1);
        for i in 0..steps {
            let index = TABLE_SIZE - 1 - (i as f64 * stride) as usize;
            let sigma = shift.training_sigma(index);
            if !(sigma > 0.0 && sigma <= 1.0) || sigmas.last().is_some_and(|prev| sigma >= *prev) {
                return Err(LcmError::InvalidGrid);
            }
            sigmas.push(sigma);
        }
        sigmas.push(0.0);
        Ok(Self {
            sigmas: sigmas.into(),
        })
    }

    pub fn sigmas(&self) -> &[f32] {
        &self.sigmas
    }

    /// `offset_advance` comes from the provider's F32 launch for the request
    /// shape. CUDA counts Philox words per thread, not elements in the tensor.
    pub fn start(&self, seed: u64, offset_advance: u64) -> Result<FlowMatchLcm, LcmError> {
        let draws = (self.sigmas.len() - 2) as u64;
        if offset_advance == 0
            || offset_advance % 4 != 0
            || offset_advance.checked_mul(draws).is_none()
        {
            return Err(LcmError::InvalidNoiseAdvance);
        }
        Ok(FlowMatchLcm {
            schedule: self.clone(),
            index: 0,
            noise: PhiloxSeedOffset::fresh(seed),
            offset_advance,
        })
    }
}

/// Request-owned continuation. Preparing or retrying a step consumes no RNG.
/// The worker commits the observed step only after the device work retires.
#[derive(Debug)]
pub struct FlowMatchLcm {
    schedule: FlowMatchLcmSchedule,
    index: usize,
    noise: PhiloxSeedOffset,
    offset_advance: u64,
}

impl FlowMatchLcm {
    pub fn current_step(&self) -> Option<LcmStep> {
        let next_sigma = *self.schedule.sigmas.get(self.index + 1)?;
        Some(LcmStep {
            index: self.index,
            sigma: self.schedule.sigmas[self.index],
            next_sigma,
            noise: (next_sigma > 0.0).then_some(self.noise),
        })
    }

    pub fn commit(&mut self, step: LcmStep) -> Result<(), LcmError> {
        if self.current_step() != Some(step) {
            return Err(LcmError::StaleStep);
        }
        if step.noise.is_some() {
            self.noise =
                PhiloxSeedOffset::new(self.noise.seed(), self.noise.offset() + self.offset_advance);
        }
        self.index += 1;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LcmStep {
    index: usize,
    sigma: f32,
    next_sigma: f32,
    noise: Option<PhiloxSeedOffset>,
}

impl LcmStep {
    pub fn index(self) -> usize {
        self.index
    }
    pub fn sigma(self) -> f32 {
        self.sigma
    }
    pub fn next_sigma(self) -> f32 {
        self.next_sigma
    }
    pub fn timestep(self) -> f32 {
        self.sigma * TABLE_SIZE as f32
    }
    pub fn noise_state(self) -> Option<PhiloxSeedOffset> {
        self.noise
    }

    /// Mix a denoised prediction with this step's continuous noise draw. A
    /// windowed caller has already fused predictions in denoised space.
    pub fn advance_denoised_f32(
        self,
        denoised: &mut [f32],
        noise: Option<&[f32]>,
    ) -> Result<(), LcmError> {
        if denoised.is_empty()
            || noise.is_some() != self.noise.is_some()
            || noise.is_some_and(|values| values.len() != denoised.len())
        {
            return Err(LcmError::InvalidOperands);
        }
        let mix = |i: usize, x: f32| match noise {
            Some(z) => self.next_sigma * z[i] + (1.0 - self.next_sigma) * x,
            None => x,
        };
        if denoised
            .iter()
            .enumerate()
            .any(|(i, &x)| !mix(i, x).is_finite())
        {
            return Err(LcmError::NonFinite);
        }
        for (i, x) in denoised.iter_mut().enumerate() {
            *x = mix(i, *x);
        }
        Ok(())
    }

    /// Update the FP32 latent in place. Invalid operands leave it intact.
    pub fn advance_f32(
        self,
        latent: &mut [f32],
        velocity: &[f32],
        noise: Option<&[f32]>,
    ) -> Result<(), LcmError> {
        if latent.is_empty()
            || velocity.len() != latent.len()
            || noise.is_some() != self.noise.is_some()
            || noise.is_some_and(|values| values.len() != latent.len())
        {
            return Err(LcmError::InvalidOperands);
        }
        let value = |i: usize, x: f32| {
            let denoised = x - self.sigma * velocity[i];
            match noise {
                Some(z) => self.next_sigma * z[i] + (1.0 - self.next_sigma) * denoised,
                None => denoised,
            }
        };
        if latent
            .iter()
            .enumerate()
            .any(|(i, &x)| !value(i, x).is_finite())
        {
            return Err(LcmError::NonFinite);
        }
        for (i, x) in latent.iter_mut().enumerate() {
            *x = value(i, *x);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum LcmError {
    #[error("SD3 shift must be finite and positive")]
    InvalidShift,
    #[error("simple LCM requires one to 1000 distinct evaluations")]
    InvalidStepCount,
    #[error("SD3 sigma grid must be positive, bounded by one and strictly decreasing in FP32")]
    InvalidGrid,
    #[error("invalid Philox launch offset or unrepresentable request noise stream")]
    InvalidNoiseAdvance,
    #[error("LCM step no longer matches request progress")]
    StaleStep,
    #[error("LCM latent, velocity and optional next-step noise extents disagree")]
    InvalidOperands,
    #[error("nonfinite LCM result")]
    NonFinite,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shifted_simple_grid_matches_frozen_comfy_and_draws_only_between_steps() {
        let schedule =
            FlowMatchLcmSchedule::simple(ModelSamplingSd3Shift::new(5.0).unwrap(), 10).unwrap();
        // Fixed ComfyUI bdc63e72 FP32 ModelSamplingDiscreteFlow + simple_scheduler.
        let oracle = [
            0x3f800000, 0x3f7a6f4e, 0x3f73cf3e, 0x3f6bca1b, 0x3f61e1e1, 0x3f555555, 0x3f44ec4f,
            0x3f2e8ba3, 0x3f0e38e4, 0x3eb6db6e, 0,
        ];
        assert!(schedule.sigmas().iter().map(|x| x.to_bits()).eq(oracle));
        let mut request = schedule.start(1101, 16).unwrap();
        for index in 0..10 {
            let step = request.current_step().unwrap();
            assert_eq!(step.index(), index);
            assert_eq!(
                step.noise_state(),
                (index < 9).then(|| PhiloxSeedOffset::new(1101, index as u64 * 16))
            );
            assert_eq!(request.current_step(), Some(step));
            request.commit(step).unwrap();
            assert_eq!(request.commit(step), Err(LcmError::StaleStep));
        }
        assert!(request.current_step().is_none());
    }

    #[test]
    fn final_denoised_uses_no_noise_and_invalid_draw_leaves_latent_intact() {
        let schedule =
            FlowMatchLcmSchedule::simple(ModelSamplingSd3Shift::new(1.).unwrap(), 2).unwrap();
        let mut request = schedule.start(0, 4).unwrap();
        let first = request.current_step().unwrap();
        let mut x = [5., 8.];
        assert_eq!(
            first.advance_f32(&mut x, &[1., 2.], Some(&[2., f32::NAN])),
            Err(LcmError::NonFinite)
        );
        assert_eq!(x, [5., 8.]);
        first
            .advance_f32(&mut x, &[1., 2.], Some(&[2., 4.]))
            .unwrap();
        assert_eq!(x, [3., 5.]);
        request.commit(first).unwrap();
        let last = request.current_step().unwrap();
        assert_eq!(
            last.advance_f32(&mut x, &[1., 2.], Some(&[2., 4.])),
            Err(LcmError::InvalidOperands)
        );
        last.advance_f32(&mut x, &[1., 2.], None).unwrap();
        assert_eq!(x, [2.5, 4.]);
    }
}
