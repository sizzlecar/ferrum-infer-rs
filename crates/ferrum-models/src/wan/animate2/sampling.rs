//! Per-request LCM state, initial noise and static temporal fusion for Animate-2.
use super::conditioning::Animate2LatentLayout;
use crate::{normal_noise::cpu_mt19937, wan::vae::WanLatentBuffer};
use anyhow::{ensure, Context, Result};
use ferrum_diffusion::{
    temporal_context::{PyramidFusion, StaticContextPlan, StaticContextWindow},
    FlowMatchLcm, FlowMatchLcmSchedule, LcmStep, ModelSamplingSd3Shift,
};
use ferrum_runtime::{HostMemoryAccount, HostMemoryClass};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WanContextWindow {
    pub length: usize,
    pub overlap: usize,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WanSamplingConfig {
    pub steps: usize,
    pub shift: f32,
    pub context_window: Option<WanContextWindow>,
}
impl Default for WanSamplingConfig {
    fn default() -> Self {
        Self {
            steps: 10,
            shift: 5.0,
            context_window: None,
        }
    }
}
/// Shape only. The source identity is computed from actual conditioned pixels at the DiT.
pub struct FirstPoseWindow {
    pub frames: std::ops::Range<usize>,
    pub tokens_per_frame: usize,
}

impl WanSamplingConfig {
    pub fn validate(self) -> Result<()> {
        self.schedule()?;
        if let Some(window) = self.context_window {
            ensure!(
                window.length > 0 && window.overlap < window.length,
                "invalid Wan static context window"
            );
        }
        Ok(())
    }
    fn schedule(self) -> Result<FlowMatchLcmSchedule> {
        Ok(FlowMatchLcmSchedule::simple(
            ModelSamplingSd3Shift::new(self.shift)?,
            self.steps,
        )?)
    }
    /// A motion control range is expressed on the original scheduler's percentage clock.
    pub fn pose_active(self, step: LcmStep, start: f32, end: f32) -> bool {
        self.pose_active_at_sigma(step.sigma(), start, end)
    }

    fn pose_active_at_sigma(self, step_sigma: f32, start: f32, end: f32) -> bool {
        let sigma = |percent: f32| {
            let time = 1.0 - f64::from(percent);
            (f64::from(self.shift) * time / (1.0 + (f64::from(self.shift) - 1.0) * time)) as f32
        };
        step_sigma <= sigma(start) && step_sigma >= sigma(end)
    }

    fn context_plan(self, layout: Animate2LatentLayout) -> Result<StaticContextPlan> {
        let frames = layout.denoise().ncthw_dims()[2];
        let window = self.context_window.unwrap_or(WanContextWindow {
            length: frames,
            overlap: 0,
        });
        Ok(StaticContextPlan::new(
            frames,
            window.length,
            window.overlap,
            true,
            &[0],
            &[],
        )?)
    }

    /// Largest pose block actually evaluated by this request. Each forward window uses its
    /// first slot for the reference, including when a later window adds a causal prefix.
    pub fn maximum_pose_rows(
        self,
        layout: Animate2LatentLayout,
        start: f32,
        end: f32,
    ) -> Result<Option<usize>> {
        let schedule = self.schedule()?;
        if !schedule.sigmas()[..self.steps]
            .iter()
            .any(|&sigma| self.pose_active_at_sigma(sigma, start, end))
        {
            return Ok(None);
        }
        let frames = self.context_plan(layout)?.maximum_forward_frames() - 1;
        let [_, height, width] = layout.denoise().patch_grid();
        let rows = frames
            .checked_mul(height)
            .and_then(|n| n.checked_mul(width))
            .context("Wan pose token count overflow")?;
        Ok((rows > 0).then_some(rows))
    }

    /// Predict only the empty archive extent, using precisely the schedule and temporal span
    /// consumed by the first denoiser invocation. No noise is drawn and no cache key is minted.
    pub fn first_pose_window(
        self,
        layout: Animate2LatentLayout,
        start: f32,
        end: f32,
    ) -> Result<Option<FirstPoseWindow>> {
        let plan = self.context_plan(layout)?;
        let first = plan
            .window(0)
            .context("Wan schedule has no first context")?;
        if !first.is_windowed()
            || first.forward_frames() <= 1
            || !self.pose_active_at_sigma(self.schedule()?.sigmas()[0], start, end)
        {
            return Ok(None);
        }
        let [_, height, width] = layout.denoise().patch_grid();
        Ok(Some(FirstPoseWindow {
            frames: first.offset_conditioning_indices(std::num::NonZeroUsize::MIN),
            tokens_per_frame: height
                .checked_mul(width)
                .context("Wan patch plane overflow")?,
        }))
    }
}

pub struct WanSamplingState {
    latent: WanLatentBuffer,
    solver: FlowMatchLcm,
    plan: StaticContextPlan,
    total_steps: usize,
}
impl WanSamplingState {
    pub fn new(
        config: WanSamplingConfig,
        host: &HostMemoryAccount,
        layout: Animate2LatentLayout,
        seed: u64,
        cuda_noise_offset_advance: u64,
    ) -> Result<Self> {
        config.validate()?;
        let shape = layout.denoise();
        let plan = config.context_plan(layout)?;
        let solver = config.schedule()?.start(seed, cuda_noise_offset_advance)?;
        let latent = WanLatentBuffer::fill(host, shape, |noise| {
            let mut state = [0u8; cpu_mt19937::SCRATCH_BYTES];
            cpu_mt19937::fill_normal_noise(seed, bytemuck::cast_slice_mut(noise), &mut state)?;
            let n = plan.freenoise_scratch_slots();
            let bytes = n
                .checked_mul(size_of::<usize>())
                .context("FreeNoise scratch overflow")?;
            if bytes > 0 {
                let mut scratch = host.allocate_zeroed(HostMemoryClass::InputPreprocess, bytes)?;
                let indices = bytemuck::try_cast_slice_mut(scratch.as_mut())
                    .map_err(|_| anyhow::anyhow!("FreeNoise scratch alignment"))?;
                plan.apply_freenoise(seed, shape, noise, indices)?;
            }
            Ok(())
        })?;
        Ok(Self {
            latent,
            solver,
            plan,
            total_steps: config.steps,
        })
    }
    pub fn latent(&self) -> &WanLatentBuffer {
        &self.latent
    }
    pub fn step(&self) -> Option<LcmStep> {
        self.solver.current_step()
    }
    pub fn remaining_evaluations(&self) -> usize {
        self.step()
            .map_or(0, |step| self.total_steps - step.index())
    }
    pub fn plan(&self) -> &StaticContextPlan {
        &self.plan
    }
    /// A window failure leaves the current latent, step and CUDA RNG offset intact.
    pub fn predict_denoised<E: From<anyhow::Error>>(
        &self,
        host: &HostMemoryAccount,
        mut window_velocity: impl FnMut(StaticContextWindow<'_>, &[f32], &mut [f32]) -> Result<(), E>,
    ) -> Result<WanLatentBuffer, E> {
        let shape = self.latent.shape();
        let [_, _, t, h, w] = shape.ncthw_dims();
        let step = self.step().context("Wan sampling has completed")?;
        let mut weights = host
            .allocate_zeroed(HostMemoryClass::InputPreprocess, t * size_of::<f32>())
            .map_err(anyhow::Error::from)?;
        let sums = bytemuck::try_cast_slice_mut(weights.as_mut())
            .map_err(|_| anyhow::anyhow!("Wan pyramid scratch alignment"))?;
        WanLatentBuffer::try_fill(host, shape, |target| {
            let mut fusion =
                PyramidFusion::new(&self.plan, shape, target, sums).map_err(anyhow::Error::from)?;
            while let Some(window) = fusion.next_window() {
                let window_size = shape.byte_len::<f32>().map_err(anyhow::Error::from)? / t
                    * window.forward_frames();
                let mut bytes = host
                    .allocate_zeroed(HostMemoryClass::InputPreprocess, window_size)
                    .map_err(anyhow::Error::from)?;
                let values = bytemuck::try_cast_slice_mut(bytes.as_mut())
                    .map_err(|_| anyhow::anyhow!("Wan velocity window alignment"))?;
                window_velocity(window, self.latent.values(), values)?;
                // Comfy calc_cond_batch returns calculate_denoised on each
                // window; its pyramid handler accumulates those F32 results.
                let plane = h * w;
                for (channel, prediction) in self
                    .latent
                    .values()
                    .chunks_exact(t * plane)
                    .zip(values.chunks_exact_mut(window.forward_frames() * plane))
                {
                    for (frame, pred) in window
                        .latent_indices()
                        .zip(prediction.chunks_exact_mut(plane))
                    {
                        for (value, x) in pred
                            .iter_mut()
                            .zip(&channel[frame * plane..(frame + 1) * plane])
                        {
                            *value = *x - step.sigma() * *value;
                        }
                    }
                }
                fusion.accumulate(values).map_err(anyhow::Error::from)?;
            }
            fusion.finish().map_err(anyhow::Error::from)?;
            Ok(())
        })
    }
    pub fn advance(
        &mut self,
        host: &HostMemoryAccount,
        step: LcmStep,
        denoised: &WanLatentBuffer,
        noise: Option<&[f32]>,
    ) -> Result<()> {
        ensure!(
            self.step() == Some(step) && denoised.shape() == self.latent.shape(),
            "stale or misshaped Wan prediction"
        );
        let updated = WanLatentBuffer::fill(host, self.latent.shape(), |out| {
            out.copy_from_slice(denoised.values());
            step.advance_denoised_f32(out, noise)?;
            Ok(())
        })?;
        self.solver.commit(step)?;
        self.latent = updated;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrum_runtime::{HostMemoryClassLimits, HostMemoryLimits};
    #[test]
    fn window_failure_preserves_the_latent_and_next_cuda_noise_draw() {
        let limit = 1 << 20;
        let host = HostMemoryAccount::new(
            HostMemoryLimits::new(
                limit,
                HostMemoryClassLimits {
                    input_preprocess_bytes: limit,
                    transfer_staging_bytes: limit,
                    output_bytes: limit,
                    weight_backing_bytes: limit,
                },
            )
            .unwrap(),
        );
        let cfg = WanSamplingConfig {
            steps: 2,
            context_window: Some(WanContextWindow {
                length: 3,
                overlap: 1,
            }),
            ..Default::default()
        };
        let layout = Animate2LatentLayout::from_video(32, 32, 17).unwrap();
        let mut sampler = WanSamplingState::new(cfg, &host, layout, 1101, 4).unwrap();
        let before = sampler.latent().values().to_vec();
        let first = sampler.step().unwrap();
        let result = sampler.predict_denoised::<anyhow::Error>(&host, |w, _, out| {
            if w.output_frames().start > 0 {
                anyhow::bail!("window cancelled");
            }
            out.fill(1.0);
            Ok(())
        });
        assert!(result.is_err());
        assert_eq!(sampler.step(), Some(first));
        assert_eq!(sampler.latent().values(), before);
        let prediction = sampler
            .predict_denoised::<anyhow::Error>(&host, |_, _, out| {
                out.fill(1.0);
                Ok(())
            })
            .unwrap();
        assert!(prediction
            .values()
            .iter()
            .zip(&before)
            .all(|(x, b)| (*x - (*b - first.sigma())).abs() < 2e-6));
        assert!(sampler.advance(&host, first, &prediction, None).is_err());
        let noise = vec![0.0; before.len()];
        sampler
            .advance(&host, first, &prediction, Some(&noise))
            .unwrap();
        assert_eq!(sampler.remaining_evaluations(), 1);
        let last = sampler.step().unwrap();
        assert!(last.noise_state().is_none());
        assert!(!cfg.pose_active(first, 0.5, 1.0));
        assert!(cfg.pose_active(first, 0.0, 0.5));
        sampler.advance(&host, last, &prediction, None).unwrap();
        assert_eq!(sampler.remaining_evaluations(), 0);
        drop((sampler, prediction));
        assert_eq!(host.usage().unwrap().allocated_bytes(), 0);
    }
}
