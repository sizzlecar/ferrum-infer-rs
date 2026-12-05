//! Request windows through the original Animate-2 projections and resident dual transformer.
use super::cuda::WanCudaComposition;
use crate::video_generation::conditioning::ConditioningFailure;
use ferrum_execution::{component::ComponentInitializationConfig, TensorSerialActor};
use ferrum_kernels::backend::cuda::vnext_runtime::CudaDeviceRuntime;
use ferrum_models::wan::{
    animate2::{
        block::{self, WanBlockSpec, WanWindowRotary},
        pose_cache::PoseWindowKey,
        projections::{self as projection, io, WanProjection},
        ContextLengths, WanAnimate2Checkpoint, BLOCKS, CONDITIONING_STRENGTH_RANGE, WIDTH,
    },
    rope::WanPatchGrid,
};
use ferrum_runtime::*;
use ferrum_types::WanAttentionProfile;
use half::bf16;
use sha2::{Digest, Sha256};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::{Duration, Instant};

mod cache;
mod execution;
mod generation;
mod head;
mod plans;
pub(crate) use plans::BlockPlans;
mod projections;
pub(super) use projections::ProjectionPlans;
pub(super) use projections::RequestTimestepProjections;

pub use cache::{WanDitCache, WanPoseTransferTimings};
use execution::{close_session, output, WanDitLayer};

type Result<T, E = ConditioningFailure> = std::result::Result<T, E>;
fn invalid(error: impl std::fmt::Display) -> ConditioningFailure {
    ConditioningFailure::preparation("Wan DiT", error)
}

#[derive(Clone, Copy)]
pub struct WanTextInput<'a> {
    pub rows: usize,
    /// Contiguous F32 hidden state, including the UMT5 masked padding.
    pub hidden: &'a ManagedHostBytes,
}
#[derive(Clone)]
struct WanProjectedContext {
    bytes: ManagedHostBytes,
    lengths: ContextLengths,
}
pub struct WanDitContext {
    generation: WanProjectedContext,
    pose: WanProjectedContext,
    pose_identity: [u8; 32],
    retain_projected_context: bool,
    rotary_frequency_layout: block::WanRotaryFrequencyLayout,
}

impl WanDitContext {
    pub(super) fn with_execution_options(
        mut self,
        options: &super::assets::WanPipelineOptions,
    ) -> Self {
        self.retain_projected_context = options.retain_projected_context;
        self.rotary_frequency_layout = options.rotary_frequency_layout;
        self
    }
}

pub struct WanDitPoseWindow<'a> {
    pub windowed: bool,
    /// Actual pose indices after static-window and causal-anchor selection.
    pub frame_indices: &'a [usize],
    pub ncthw: &'a [bf16],
}
pub struct WanDitWindow<'a> {
    /// Generation patch rows include the reference slot.
    pub grid: WanPatchGrid,
    /// Contiguous source-format [1,36,T,2*grid.height,2*grid.width].
    pub generation: &'a [bf16],
    pub pose: Option<WanDitPoseWindow<'a>>,
    pub timestep: f32,
    pub pose_strength: f32,
    pub reference_strength: f32,
}
#[derive(Debug, Clone, Copy)]
pub struct WanDitStep {
    pub cache_hit: bool,
}

pub struct WanDit {
    checkpoint: Arc<WanAnimate2Checkpoint>,
    weights: [Option<SharedComponentWeights<CudaDeviceRuntime>>; BLOCKS],
    window_sequence: u64,
    attention: WanAttentionProfile,
}
impl WanDit {
    pub fn new(checkpoint: Arc<WanAnimate2Checkpoint>) -> Self {
        Self {
            checkpoint,
            weights: std::array::from_fn(|_| None),
            window_sequence: 0,
            attention: WanAttentionProfile::Bf16Sdpa,
        }
    }

    pub fn with_attention(mut self, attention: WanAttentionProfile) -> Self {
        self.attention = attention;
        self
    }

    /// Restore all immutable block weights without allocating a production window's dynamic pools.
    pub fn install(
        &mut self,
        cuda: &WanCudaComposition,
        init: &ComponentInitializationConfig,
    ) -> Result<()> {
        let grid = WanPatchGrid {
            frames: 1,
            height: 1,
            width: 1,
        };
        for (index, slot) in self.weights.iter_mut().enumerate() {
            if slot.is_none() {
                let plan = cuda.block_plans.get(
                    cuda,
                    WanBlockSpec::pose(
                        index,
                        grid,
                        ContextLengths {
                            image: 257,
                            text: 512,
                        },
                        ferrum_models::wan::animate2::pose_cache::DevicePosePhase::Direct,
                    )
                    .resident(self.attention),
                )?;
                let session = execution::open_layer(
                    cuda,
                    &self.checkpoint,
                    init,
                    slot,
                    plan,
                    &format!("layer.{index}.install"),
                )?;
                close_session(session)?;
            }
        }
        self.trace_weight_owners();
        Ok(())
    }

    fn trace_weight_owners(&self) {
        if tracing::enabled!(target: "ferrum_engine::video_memory", tracing::Level::DEBUG) {
            let bytes: u128 = self
                .weights
                .iter()
                .flatten()
                .map(|w| u128::from(w.evidence().physical_bytes()))
                .sum();
            tracing::debug!(target: "ferrum_engine::video_memory", installed_layers = self.installed_layers(),
                resident_dit_weight_bytes = bytes, "observed installed Wan DiT weight owners");
        }
    }
    pub fn installed_layers(&self) -> usize {
        self.weights.iter().flatten().count()
    }

    pub fn first_weight(&self) -> Option<&SharedComponentWeights<CudaDeviceRuntime>> {
        self.weights.iter().flatten().next()
    }

    /// Retire request caches before suspending the pipeline weight owners.
    /// Referenced weights remain accessible here for a later shutdown retry.
    pub fn suspend(&mut self) -> Result<()> {
        let mut referenced = 0;
        for slot in &mut self.weights {
            if let Some(weights) = slot.take() {
                match weights.close() {
                    Ok(SharedComponentWeightsCloseOutcome::Closed(_)) => {}
                    Ok(SharedComponentWeightsCloseOutcome::Referenced { weights }) => {
                        *slot = Some(weights);
                        referenced += 1;
                    }
                    Err(e) => {
                        let reason = format!("{:?}", e.failure());
                        return Err(ConditioningFailure::retain(
                            "Wan DiT weight retirement",
                            reason,
                            e,
                        ));
                    }
                }
            }
        }
        self.trace_weight_owners();
        if referenced != 0 {
            return Err(invalid(format!(
                "{referenced} Wan layer installations still have active references"
            )));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn velocity(
        &mut self,
        cuda: &WanCudaComposition,
        init: &ComponentInitializationConfig,
        actor: &mut TensorSerialActor<CudaDeviceRuntime>,
        context: &WanDitContext,
        window: WanDitWindow<'_>,
        cache: &mut WanDitCache,
        dst: &mut [f32],
        cancelled: &AtomicBool,
    ) -> Result<WanDitStep> {
        self.velocity_with_projections(
            cuda,
            init,
            actor,
            context,
            window,
            cache,
            dst,
            cancelled,
            &mut RequestTimestepProjections::default(),
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn velocity_with_projections(
        &mut self,
        cuda: &WanCudaComposition,
        init: &ComponentInitializationConfig,
        actor: &mut TensorSerialActor<CudaDeviceRuntime>,
        context: &WanDitContext,
        window: WanDitWindow<'_>,
        cache: &mut WanDitCache,
        dst: &mut [f32],
        cancelled: &AtomicBool,
        times: &mut RequestTimestepProjections,
        next_pose_frames: Option<std::ops::Range<usize>>,
    ) -> Result<WanDitStep> {
        let g = window.grid;
        let rows = g.rows()?;
        let expected = |width| {
            usize::try_from(
                rows.checked_mul(width)
                    .ok_or_else(|| invalid("window extent overflow"))?,
            )
            .map_err(invalid)
        };
        if window.generation.len() != expected(144)?
            || dst.len() != expected(64)?
            || !window.timestep.is_finite()
            || ![window.pose_strength, window.reference_strength]
                .into_iter()
                .all(|s| CONDITIONING_STRENGTH_RANGE.contains(&s))
        {
            return Err(invalid(
                "invalid raw generation extent, timestep or conditioning strength",
            ));
        }
        let host = &cuda.device.host;
        if !host.owns(&context.pose.bytes) || !host.owns(&context.generation.bytes) {
            return Err(invalid(
                "encoder context belongs to a different host account",
            ));
        }
        let check_cancelled = || {
            if cancelled.load(Ordering::Acquire) {
                Err(invalid("request cancelled"))
            } else {
                Ok(())
            }
        };
        check_cancelled()?;
        let scoped = execution::scoped_init(init, &format!("window.{}", self.window_sequence))?;
        self.window_sequence = self
            .window_sequence
            .checked_add(1)
            .ok_or_else(|| invalid("window execution count overflow"))?;
        let init = &scoped;
        let uploads_before = cache.transfer_timings();
        let mut pose_wall = Duration::ZERO;
        let mut gen_wall = Duration::ZERO;
        let mut segment = Instant::now();
        let mut pose = None;
        let mut pose_grid = g;
        let mut selection = None;
        let mut pose_time = None;
        let mut trace_cold_setup = false;
        if let Some(raw) = &window.pose {
            pose_grid.frames = g
                .frames
                .checked_sub(1)
                .ok_or_else(|| invalid("missing generation reference"))?;
            let pr = pose_grid.rows()?;
            if raw.ncthw.len() as u64
                != pr
                    .checked_mul(144)
                    .ok_or_else(|| invalid("pose window overflow"))?
                || raw.frame_indices.len() != pose_grid.frames as usize
            {
                return Err(invalid(
                    "raw pose tokens or frame indices do not match this window",
                ));
            }
            let mut identity = Sha256::new();
            identity.update(context.pose_identity);
            identity.update(match self.attention {
                WanAttentionProfile::Bf16Sdpa => b"bf16_sdpa".as_slice(),
                WanAttentionProfile::SageDenseV1 => b"sage_dense_v1".as_slice(),
            });
            identity.update(pose_grid.height.to_le_bytes());
            identity.update(pose_grid.width.to_le_bytes());
            identity.update(io::bf16_bytes(raw.ncthw));
            let key = PoseWindowKey::new(
                identity.finalize().into(),
                raw.frame_indices.to_vec(),
                usize::try_from(pr / u64::from(pose_grid.frames)).map_err(invalid)?,
                WIDTH as usize,
            )
            .map_err(invalid)?;
            let select_start =
                tracing::enabled!(target: "ferrum_engine::wan_stages", tracing::Level::DEBUG)
                    .then(Instant::now);
            let selected = cache.select(key, raw.windowed, next_pose_frames)?;
            trace_cold_setup = select_start.is_some() && !selected.hit();
            let selected_at = trace_cold_setup.then(Instant::now);
            if !selected.hit() {
                pose = Some(self.patch(cuda, init, actor, pose_grid, raw.ncthw, "pose.patch")?);
            }
            let patched_at = trace_cold_setup.then(Instant::now);
            let mut projected_time = false;
            pose_time = Some(times.pose(|| {
                projected_time = true;
                self.project_time(cuda, init, actor, 1.0, "pose.time")
            })?);
            if let (Some(start), Some(selected), Some(patched)) =
                (select_start, selected_at, patched_at)
            {
                tracing::debug!(target: "ferrum_engine::wan_stages",
                    request = %init.request_id.as_str(), run = %init.run_id.as_str(), rows = pr,
                    pose_key_us = (start - segment).as_micros(),
                    cache_select_us = (selected - start).as_micros(),
                    pose_patch_us = (patched - selected).as_micros(),
                    pose_time_us = patched.elapsed().as_micros(), projected_time,
                    "prepared cold Wan pose inputs");
            }
            selection = Some(selected);
        }
        pose_wall += segment.elapsed();
        segment = Instant::now();
        let cache_hit = selection.as_ref().is_some_and(|c| c.hit());
        let (head_time, gen_time) = times.generation(window.timestep, || {
            self.project_time(cuda, init, actor, window.timestep, "gen.time")
        })?;
        let gen_time = io::bf16_values(&gen_time).map_err(invalid)?;
        let rotary = WanWindowRotary::with_layout(
            &cuda.device.host,
            g,
            selection.as_ref().map(|_| pose_grid),
            context.rotary_frequency_layout,
        )
        .map_err(invalid)?;
        let gen_window = generation::GenerationWindow {
            cuda,
            rotary: &rotary,
            init,
            context,
            grid: g,
            time: gen_time,
            head_time: io::bf16_values(&head_time).map_err(invalid)?,
            pose_strength: window.pose_strength,
            device_pose: selection.is_some() && window.pose_strength == 1.0,
            reference_strength: window.reference_strength,
        };
        let mut generation = generation::GenerationResidual::from_patch(
            self,
            &gen_window,
            actor,
            window.generation,
            selection.is_some(),
        )?;
        let generation_setup = segment.elapsed();
        gen_wall += generation_setup;
        let layers = (|| -> Result<()> {
            for index in 0..BLOCKS {
                check_cancelled()?;
                segment = Instant::now();
                let destination = if gen_window.device_pose {
                    generation.pose_destination()
                } else {
                    None
                };
                gen_wall += segment.elapsed();
                segment = Instant::now();
                if let (Some(pass), Some(owner)) = (&mut selection, self.weights.get_mut(index + 1))
                {
                    let mut next = WanDitLayer::new(
                        cuda,
                        &rotary,
                        &self.checkpoint,
                        init,
                        actor,
                        index + 1,
                        owner,
                        self.attention,
                    );
                    pass.prepare_cold_successor(&mut next, pose_grid, &context.pose)?;
                }
                let mut layer = WanDitLayer::new(
                    cuda,
                    &rotary,
                    &self.checkpoint,
                    init,
                    actor,
                    index,
                    &mut self.weights[index],
                    self.attention,
                );
                if index == 0 && trace_cold_setup {
                    tracing::debug!(target: "ferrum_engine::wan_stages",
                        request = %init.request_id.as_str(), run = %init.run_id.as_str(), layer = index,
                        generation_setup_us = generation_setup.as_micros(),
                        prepare_pose_successor_us = segment.elapsed().as_micros(),
                        "starting first cold Wan pose layer");
                }
                let pose_kv = if let (Some(pass), Some(time)) = (&mut selection, &pose_time) {
                    let time = io::bf16_values(time).map_err(invalid)?;
                    if let Some(destination) = destination {
                        pass.pose_to(
                            &mut layer,
                            pose_grid,
                            &context.pose,
                            time,
                            &mut pose,
                            destination,
                        )?;
                        None
                    } else {
                        Some(pass.pose(&mut layer, pose_grid, &context.pose, time, &mut pose)?)
                    }
                } else {
                    None
                };
                if let (Some(pass), Some(time), Some(owner)) =
                    (&mut selection, &pose_time, self.weights.get_mut(index + 1))
                {
                    let mut next = WanDitLayer::new(
                        cuda,
                        &rotary,
                        &self.checkpoint,
                        init,
                        actor,
                        index + 1,
                        owner,
                        self.attention,
                    );
                    pass.prefetch(
                        &mut next,
                        pose_grid,
                        io::bf16_values(time).map_err(invalid)?,
                    )?;
                }
                pose_wall += segment.elapsed();
                segment = Instant::now();
                generation.step(self, &gen_window, actor, index, pose_kv)?;
                gen_wall += segment.elapsed();
            }
            Ok(())
        })();
        if let Err(failure) = layers {
            return Err(generation.retire_after_failure(failure));
        }
        segment = Instant::now();
        if let Err(cancelled) = check_cancelled() {
            return Err(generation.retire_after_failure(cancelled));
        }
        let bytes = generation.finish(actor)?;
        io::unpack_velocity(g, io::bf16_values(&bytes).map_err(invalid)?, dst).map_err(invalid)?;
        gen_wall += segment.elapsed();
        segment = Instant::now();
        if selection.map(|pass| pass.commit()).transpose()?.is_some() {
            tracing::debug!(
                target: "ferrum_engine::wan_pose_cache",
                run = %init.run_id.as_str(),
                frame_indices = ?window.pose.as_ref().map(|pose| pose.frame_indices),
                cache_hit,
                resident_bytes = cache.resident_bytes(),
                registered_host_bytes = cuda.device.runtime.pinned_host_registered_bytes(),
                "pose window completed"
            );
        }
        pose_wall += segment.elapsed();
        let uploads_after = cache.transfer_timings();
        tracing::debug!(target: "ferrum_engine::wan_stages", request = %init.request_id.as_str(),
            run = %init.run_id.as_str(), timestep = window.timestep, frames = g.frames, cache_hit,
            pose_us = pose_wall.as_micros() as u64, gen_us = gen_wall.as_micros() as u64,
            pose_uploads = uploads_after.uploads - uploads_before.uploads,
            pose_upload_bytes = uploads_after.payload_bytes - uploads_before.payload_bytes,
            pose_upload_worker_us = (uploads_after.worker - uploads_before.worker).as_micros() as u64,
            pose_upload_wait_us = (uploads_after.consumer_wait - uploads_before.consumer_wait).as_micros() as u64,
            pose_upload_work_before_wait_us = (uploads_after.work_before_wait - uploads_before.work_before_wait).as_micros() as u64,
            "Wan diffusion window completed");
        Ok(WanDitStep { cache_hit })
    }
}
