//! Request-owned Animate-2 pose state. Every hit reprojects the cached input
//! with the current timestep; keys include the actual ordered window and anchor.
use super::{close_session, output, WanDitLayer, WanProjectedContext};
use crate::video_generation::wan_animate2::assets::WanPoseReadbackLayout;
use crate::video_generation::{
    conditioning::ConditioningFailure, wan_animate2::cuda::WanCudaComposition,
};
use ferrum_execution::{
    component::{
        ColdPoolInitializationPolicy, CompiledTensorComponent, ComponentWeightSource,
        TensorComponentSession,
    },
    TensorExecutionOutput, TensorHostReadbackMapping, TensorHostReadbackTarget,
    TensorRequestInitialization, TensorRequestSession,
};
use ferrum_kernels::backend::cuda::vnext_runtime::CudaDeviceRuntime;
use ferrum_models::wan::{
    animate2::{
        block::{self, WanBlockSpec},
        pose_cache::*,
        BLOCKS,
    },
    rope::WanPatchGrid,
};
use ferrum_runtime::*;
use half::bf16;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
mod cold;
mod uploads;
use crate::video_generation::wan_animate2::window_registration::{
    retire_prepared_window, WindowRegistration,
};
use uploads::HostUploads;
type Failure = ConditioningFailure;
type Result<T> = std::result::Result<T, Failure>;
type Session = TensorComponentSession<CudaDeviceRuntime>;
type Request = TensorRequestSession<CudaDeviceRuntime>;
fn prep(e: impl std::fmt::Display) -> Failure {
    Failure::preparation("Wan pose cache", e)
}
fn retain<E: std::fmt::Display + Send + 'static, O: Send + 'static>(e: E, o: O) -> Failure {
    Failure::retain("Wan pose cache", e, o)
}

/// Cumulative host wall times for completed CPU cache uploads. The worker
/// interval covers H2D, decode and D2D publication; the consumer wait can
/// overlap that interval.
#[derive(Default, Debug, Clone, Copy)]
pub struct WanPoseTransferTimings {
    pub uploads: usize,
    pub payload_bytes: u64,
    pub worker: Duration,
    pub consumer_wait: Duration,
    pub work_before_wait: Duration,
}

pub struct WanDitCache {
    transfers: WanPoseTransferTimings,
    storage: Storage,
    pending_retirement: Vec<Retirement>,
    uploads: HostUploads,
    prepared_window: Option<PreparedHostWindow>,
}
enum Storage {
    Off,
    Failed(
        usize,
        String,
        Arc<Mutex<(Failure, Vec<Retirement>, Storage)>>,
    ),
    Host(
        PoseCacheDtype,
        WanPoseReadbackLayout,
        PoseBranchCache<HostPoseStorage>,
    ),
    Gpu {
        dtype: PoseCacheDtype,
        cache: PoseBranchCache<GpuStorage>,
        forward_residual: bool,
    },
}
impl WanDitCache {
    pub(in crate::video_generation::wan_animate2) fn first_registration(
        &self,
        geometry: ferrum_models::wan::animate2::sampling::FirstPoseWindow,
    ) -> Option<WindowRegistration> {
        let Storage::Host(_, WanPoseReadbackLayout::WindowLookahead, cache) = &self.storage else {
            return None;
        };
        cache
            .first_window_preparation(geometry, ferrum_models::wan::animate2::WIDTH as usize)
            .and_then(WindowRegistration::start)
    }

    pub(in crate::video_generation::wan_animate2) fn prepared_window_slot(
        &mut self,
    ) -> Option<&mut Option<PreparedHostWindow>> {
        self.prepared_window
            .is_none()
            .then_some(&mut self.prepared_window)
    }

    pub fn transfer_timings(&self) -> WanPoseTransferTimings {
        self.transfers
    }
    pub fn off() -> Self {
        Self {
            storage: Storage::Off,
            pending_retirement: vec![],
            uploads: HostUploads::default(),
            prepared_window: None,
            transfers: WanPoseTransferTimings::default(),
        }
    }
    pub fn host(
        cuda: &WanCudaComposition,
        dtype: PoseCacheDtype,
        capacity_bytes: usize,
    ) -> Result<Self> {
        Self::host_with_readback_layout(
            cuda,
            dtype,
            capacity_bytes,
            WanPoseReadbackLayout::PerLayer,
        )
    }
    pub(crate) fn host_with_readback_layout(
        cuda: &WanCudaComposition,
        dtype: PoseCacheDtype,
        capacity_bytes: usize,
        layout: WanPoseReadbackLayout,
    ) -> Result<Self> {
        let store = layout
            .host_storage(&cuda.device.host, dtype)
            .map_err(prep)?
            .with_cuda_pinning(cuda.device.runtime.clone())
            .map_err(prep)?;
        Ok(Self {
            pending_retirement: vec![],
            uploads: HostUploads::default(),
            prepared_window: None,
            transfers: WanPoseTransferTimings::default(),
            storage: Storage::Host(
                dtype,
                layout,
                PoseBranchCache::new(store, BLOCKS, capacity_bytes).map_err(prep)?,
            ),
        })
    }
    pub fn device(dtype: PoseCacheDtype, capacity_bytes: usize) -> Result<Self> {
        Self::device_with_residual_policy(dtype, capacity_bytes, false)
    }

    pub(in crate::video_generation::wan_animate2) fn device_with_residual_policy(
        dtype: PoseCacheDtype,
        capacity_bytes: usize,
        forward_residual: bool,
    ) -> Result<Self> {
        Ok(Self {
            pending_retirement: vec![],
            uploads: HostUploads::default(),
            prepared_window: None,
            transfers: WanPoseTransferTimings::default(),
            storage: Storage::Gpu {
                dtype,
                cache: PoseBranchCache::new(GpuStorage(dtype), BLOCKS, capacity_bytes)
                    .map_err(prep)?,
                forward_residual,
            },
        })
    }
    pub fn resident_bytes(&self) -> usize {
        let ready = self
            .prepared_window
            .as_ref()
            .map_or(0, PreparedHostWindow::physical_bytes);
        ready
            + match &self.storage {
                Storage::Off => 0,
                Storage::Failed(bytes, ..) => *bytes,
                Storage::Host(.., c) => c.resident_bytes(),
                Storage::Gpu { cache: c, .. } => c.resident_bytes(),
            }
    }
    fn drain_retirements(
        &mut self,
        before: usize,
        request: Option<&RequestIdentity>,
    ) -> Result<()> {
        if let Storage::Failed(_, msg, owner) = &self.storage {
            return Err(retain(msg.clone(), owner.clone()));
        }
        while let Some(group) = self.pending_retirement.pop() {
            let result = match request {
                Some(request) if tracing::enabled!(target: "ferrum_engine::wan_stages", tracing::Level::DEBUG) => {
                    group.close_for_request(request, before)
                }
                _ => group.close(),
            };
            if let Err(e) = result {
                let msg = e.to_string();
                self.pending_retirement
                    .push(Retirement::Uploads(std::mem::take(&mut self.uploads)));
                if let Some(prepared) = self.prepared_window.take() {
                    self.pending_retirement
                        .push(Retirement::Preparation(prepared));
                }
                let rest = std::mem::take(&mut self.pending_retirement);
                let active = std::mem::replace(&mut self.storage, Storage::Off);
                let owner = Arc::new(Mutex::new((e, rest, active)));
                self.storage = Storage::Failed(before, msg.clone(), owner.clone());
                return Err(retain(msg, owner));
            }
        }
        Ok(())
    }
    /// Retire every cached request before its component and before suspension.
    /// On failure the caller receives custody of the native error, unfinished
    /// entries and any contexts or pinned Host allocations they still own.
    pub fn retire(&mut self) -> Result<()> {
        self.retire_with_timing(None)
    }

    pub(in crate::video_generation::wan_animate2) fn retire_with_timing(
        &mut self,
        request: Option<&RequestIdentity>,
    ) -> Result<()> {
        let bytes = self.resident_bytes();
        if let Some(window) = self.prepared_window.take() {
            self.pending_retirement
                .push(Retirement::Preparation(window));
        }
        if let Storage::Failed(_, msg, owner) = &self.storage {
            return Err(retain(msg.clone(), owner.clone()));
        }
        match std::mem::replace(&mut self.storage, Storage::Off) {
            Storage::Off => {}
            Storage::Host(.., c) => self
                .pending_retirement
                .push(Retirement::Host(c.into_blocks().collect())),
            Storage::Gpu { cache: c, .. } => self
                .pending_retirement
                .push(Retirement::Gpu(c.into_blocks().collect())),
            Storage::Failed(..) => unreachable!(),
        }
        self.pending_retirement
            .push(Retirement::Uploads(std::mem::take(&mut self.uploads)));
        self.drain_retirements(bytes, request)
    }
    pub(super) fn select(
        &mut self,
        key: PoseWindowKey,
        windowed: bool,
        next_frames: Option<std::ops::Range<usize>>,
    ) -> Result<PoseStep<'_>> {
        let before = self.resident_bytes();
        if self
            .prepared_window
            .as_ref()
            .is_some_and(|w| !w.matches(&key))
        {
            let window = self.prepared_window.take().expect("mismatched preparation");
            self.pending_retirement
                .push(Retirement::Preparation(window));
        }
        match &mut self.storage {
            Storage::Host(.., c) => {
                let blocks = c.take_evictions(&key).map_err(prep)?;
                if !blocks.is_empty() {
                    self.pending_retirement.push(Retirement::Host(blocks));
                }
            }
            Storage::Gpu { cache: c, .. } => {
                let blocks = c.take_evictions(&key).map_err(prep)?;
                if !blocks.is_empty() {
                    self.pending_retirement.push(Retirement::Gpu(blocks));
                }
            }
            _ => {}
        }
        self.drain_retirements(before, None)?;
        let mut registration = None;
        let route = match &mut self.storage {
            Storage::Failed(..) => unreachable!("failed retirement blocks selection"),
            Storage::Off => Route::Off,
            Storage::Host(dtype, layout, c) => match c.select(key.clone()).map_err(prep)? {
                PoseCacheSelection::Hit(h) => Route::HostHit {
                    dtype: *dtype,
                    h,
                    pending: None,
                },
                PoseCacheSelection::Miss(fill)
                    if *layout == WanPoseReadbackLayout::WindowLookahead =>
                {
                    let mut admitted = self
                        .prepared_window
                        .take()
                        .map(PreparedHostWindow::claim)
                        .transpose()
                        .map_err(|e| retain(e, ()))?
                        .flatten();
                    let mut writer = fill.begin_prepared_window(&mut admitted).map_err(prep)?;
                    registration = next_frames
                        .and_then(|frames| writer.next_window_preparation(frames))
                        .and_then(WindowRegistration::start);
                    Route::HostWindow(writer)
                }
                PoseCacheSelection::Miss(fill) if *layout == WanPoseReadbackLayout::Window => {
                    Route::HostWindow(fill.begin_window().map_err(prep)?)
                }
                PoseCacheSelection::Miss(fill) => Route::HostFill(*dtype, fill),
            },
            Storage::Gpu {
                dtype,
                cache,
                forward_residual,
            } => match cache.select(key.clone()).map_err(prep)? {
                PoseCacheSelection::Hit(h) => Route::GpuHit { dtype: *dtype, h },
                PoseCacheSelection::Miss(fill) => Route::GpuFill {
                    dtype: *dtype,
                    forward_residual: *forward_residual,
                    fill,
                },
            },
        };
        if let Some(unused) = self.prepared_window.take() {
            Retirement::Preparation(unused).close()?;
        }
        let fill_phase = match &route {
            Route::HostWindow(_) => {
                DevicePosePhase::populate_for_context(PoseCacheDtype::Int8ConvRot, windowed)
            }
            Route::HostFill(dtype, _) | Route::GpuFill { dtype, .. } => {
                DevicePosePhase::populate_for_context(*dtype, windowed)
            }
            _ => DevicePosePhase::Direct,
        };
        Ok(PoseStep {
            key,
            route,
            cold: cold::ColdPoseChain::new(fill_phase),
            abandoned: &mut self.pending_retirement,
            transfers: &mut self.transfers,
            uploads: &mut self.uploads,
            registration,
            prepared_window: &mut self.prepared_window,
        })
    }
}
pub(super) struct PoseStep<'a> {
    key: PoseWindowKey,
    route: Route<'a>,
    cold: cold::ColdPoseChain,
    abandoned: &'a mut Vec<Retirement>,
    transfers: &'a mut WanPoseTransferTimings,
    uploads: &'a mut HostUploads,
    registration: Option<WindowRegistration>,
    prepared_window: &'a mut Option<PreparedHostWindow>,
}
enum Route<'a> {
    Off,
    HostFill(PoseCacheDtype, PoseCacheFill<'a, HostPoseStorage>),
    HostWindow(HostPoseWindowFill<'a>),
    HostHit {
        dtype: PoseCacheDtype,
        h: PoseCacheHit<'a, HostPoseStorage>,
        pending: Option<Pending>,
    },
    GpuFill {
        dtype: PoseCacheDtype,
        forward_residual: bool,
        fill: PoseCacheFill<'a, GpuStorage>,
    },
    GpuHit {
        dtype: PoseCacheDtype,
        h: PoseCacheHit<'a, GpuStorage>,
    },
}
impl PoseStep<'_> {
    pub(super) fn prepare_cold_successor(
        &mut self,
        lane: &mut WanDitLayer<'_>,
        grid: WanPatchGrid,
        context: &WanProjectedContext,
    ) -> Result<()> {
        if matches!(
            &self.route,
            Route::HostFill(PoseCacheDtype::Int8ConvRot, _)
                | Route::HostWindow(_)
                | Route::GpuFill {
                    forward_residual: true,
                    ..
                }
        ) {
            self.cold.prepare_next(lane, grid, context)?;
        }
        Ok(())
    }
    pub(super) fn hit(&self) -> bool {
        matches!(self.route, Route::HostHit { .. } | Route::GpuHit { .. })
    }
    pub(super) fn prefetch(
        &mut self,
        lane: &mut WanDitLayer<'_>,
        grid: WanPatchGrid,
        time: &[bf16],
    ) -> Result<()> {
        let Route::HostHit { dtype, h, pending } = &mut self.route else {
            return Ok(());
        };
        if let Some(p) = pending {
            return if p.index == lane.index {
                Ok(())
            } else {
                Err(prep("previous layer transfer has not been consumed"))
            };
        }
        let upload_plan = PoseUploadPlan::new(&self.key, *dtype).map_err(prep)?;
        let uploads = self.uploads.lane(upload_plan, lane)?;
        let p = lane.prepare(WanBlockSpec::reproject(
            lane.index,
            grid,
            DevicePosePhase::Reproject,
        ))?;
        let inputs = p
            .resident_pose_inputs(lane.checkpoint, lane.rotary, time)
            .map_err(prep)?;
        let session = lane.open(p, "pose.cached")?;
        let run = RunId::new(format!(
            "{}.pose.prefetch.{}",
            lane.init.run_id.as_str(),
            lane.index
        ))
        .map_err(prep)?;
        let id = lane.init.request_id.clone();
        let request = match session.begin_request(run.clone(), id.clone(), inputs.clone()) {
            Ok(r) => r,
            Err(e) => return Err(retain(e, session)),
        };
        let transfer = match uploads.submit(h, lane.index, run, id, request) {
            Ok(t) => t,
            Err(e) => return Err(retain(e, session)),
        };
        *pending = Some(Pending {
            index: lane.index,
            transfer,
            session,
            inputs,
        });
        Ok(())
    }
    pub(super) fn pose(
        &mut self,
        lane: &mut WanDitLayer<'_>,
        grid: WanPatchGrid,
        context: &WanProjectedContext,
        time: &[bf16],
        x: &mut Option<ManagedHostBytes>,
    ) -> Result<(ManagedHostBytes, ManagedHostBytes)> {
        let outputs = self.pose_outputs(lane, grid, context, time, x, None)?;
        Ok((output(&outputs, block::K)?, output(&outputs, block::V)?))
    }
    pub(super) fn pose_to(
        &mut self,
        lane: &mut WanDitLayer<'_>,
        grid: WanPatchGrid,
        context: &WanProjectedContext,
        time: &[bf16],
        x: &mut Option<ManagedHostBytes>,
        destination: &mut Request,
    ) -> Result<()> {
        let map = |source, destination| -> Result<TensorRequestStateMapping> {
            Ok(TensorRequestStateMapping {
                source_output: ProgramValueId::new(source).map_err(prep)?,
                destination_state: ProgramValueId::new(destination).map_err(prep)?,
                selection: TensorOutputSelection::Whole,
            })
        };
        let mappings = [map(block::K, block::POSE_K)?, map(block::V, block::POSE_V)?];
        self.pose_outputs(
            lane,
            grid,
            context,
            time,
            x,
            Some(TensorRequestInitialization {
                request: destination,
                mappings: &mappings,
            }),
        )?;
        if tracing::enabled!(target: "ferrum_engine::wan_pose_cache", tracing::Level::DEBUG) {
            let (storage, dtype) = match &self.route {
                Route::Off => ("off", None),
                Route::HostWindow(_) => ("host", Some(&PoseCacheDtype::Int8ConvRot)),
                Route::HostFill(dtype, _) | Route::HostHit { dtype, .. } => ("host", Some(dtype)),
                Route::GpuFill { dtype, .. } | Route::GpuHit { dtype, .. } => {
                    ("device", Some(dtype))
                }
            };
            let published_bytes =
                self.key.elements() as u128 * (2 * std::mem::size_of::<bf16>()) as u128;
            tracing::debug!(target: "ferrum_engine::wan_pose_cache",
                run = lane.init.run_id.as_str(), layer = lane.index, storage, ?dtype,
                cache_hit = self.hit(), rows = self.key.rows(), width = self.key.hidden(),
                published_bytes = %published_bytes,
                "pose K/V published to generation request");
        }
        Ok(())
    }
    fn pose_outputs(
        &mut self,
        lane: &mut WanDitLayer<'_>,
        grid: WanPatchGrid,
        context: &WanProjectedContext,
        time: &[bf16],
        x: &mut Option<ManagedHostBytes>,
        destination: Option<TensorRequestInitialization<'_, CudaDeviceRuntime>>,
    ) -> Result<Vec<TensorExecutionOutput>> {
        self.prefetch(lane, grid, time)?;
        let outputs = match &mut self.route {
            Route::HostWindow(fill) => {
                let (buffer, codes, scales) = fill.layer_target(lane.index).map_err(prep)?;
                let mapping = |source, offset| -> Result<TensorHostReadbackMapping> {
                    Ok(TensorHostReadbackMapping {
                        source_output: ProgramValueId::new(source).map_err(prep)?,
                        destination_offset_bytes: u64::try_from(offset).map_err(prep)?,
                    })
                };
                let mappings = [
                    mapping(PACKED_CODES, codes.start)?,
                    mapping(PACKED_SCALES, scales.start)?,
                ];
                let target = TensorHostReadbackTarget {
                    buffer,
                    mappings: &mappings,
                };
                let outputs =
                    self.cold
                        .execute(lane, grid, context, time, x, destination, Some(target))?;
                fill.complete_layer(lane.index).map_err(prep)?;
                outputs
            }
            Route::HostFill(PoseCacheDtype::Int8ConvRot, fill) => {
                let mut outputs =
                    self.cold
                        .execute(lane, grid, context, time, x, destination, None)?;
                fill.adopt_packed_outputs(lane.index, &mut outputs)
                    .map_err(prep)?;
                outputs
            }
            Route::HostHit { pending, .. } => pending
                .take()
                .ok_or_else(|| prep("missing CPU prefetch"))?
                .run(lane, self.transfers, destination)?,
            Route::GpuHit { dtype, h } => {
                let entry = h.take(lane.index).map_err(prep)?;
                let p =
                    lane.prepare(WanBlockSpec::reproject(lane.index, grid, reproject(*dtype)))?;
                let inputs = p
                    .resident_pose_inputs(lane.checkpoint, lane.rotary, time)
                    .map_err(prep)?;
                let mut owner = entry
                    .owner
                    .lock()
                    .map_err(|_| prep("poisoned pose cache request"))?;
                let outputs = fixed_pose_outputs(&mut owner.request, lane, inputs, destination)
                    .map_err(|e| retain(e, entry.clone()))?;
                match owner
                    .session
                    .try_release_idle_frame_workspace()
                    .map_err(|e| retain(e, entry.clone()))?
                {
                    IdleDynamicReleaseOutcome::Released(_) => outputs,
                    IdleDynamicReleaseOutcome::Busy(reason) => {
                        return Err(retain(
                            format!("completed GPU pose frame still owns workspace: {reason:?}"),
                            entry.clone(),
                        ))
                    }
                }
            }
            Route::GpuFill {
                dtype,
                forward_residual,
                fill,
            } => {
                let warm =
                    lane.prepare(WanBlockSpec::reproject(lane.index, grid, reproject(*dtype)))?;
                let ports = warm
                    .resident_pose_inputs(lane.checkpoint, lane.rotary, time)
                    .map_err(prep)?;
                let run = RunId::new(format!(
                    "{}.pose.publish.{}",
                    lane.init.run_id.as_str(),
                    lane.index
                ))
                .map_err(prep)?;
                let maps = device_pose_mappings(*dtype).map_err(prep)?;
                let producer = if *forward_residual {
                    None
                } else {
                    let src = x
                        .take()
                        .ok_or_else(|| prep("cold pose requires a live residual"))?;
                    let plan = lane.prepare(WanBlockSpec::pose(
                        lane.index,
                        grid,
                        context.lengths,
                        self.cold.phase(),
                    ))?;
                    let inputs = plan
                        .pose_forward_inputs(
                            lane.checkpoint,
                            lane.rotary,
                            src,
                            time,
                            context.bytes.clone(),
                        )
                        .map_err(prep)?;
                    Some((lane.open(plan, "pose.fill")?, inputs))
                };
                let consumer = match lane.open(warm, "pose.cached") {
                    Ok(session) => session,
                    Err(e) => return Err(retain(e, producer)),
                };
                let mut request = match consumer.begin_request(
                    run.clone(),
                    lane.init.request_id.clone(),
                    ports,
                ) {
                    Ok(request) => request,
                    Err(e) => return Err(retain(e, (producer, consumer))),
                };
                let mut targets = vec![TensorRequestInitialization {
                    request: &mut request,
                    mappings: &maps,
                }];
                targets.extend(destination);
                let outputs = if let Some((mut producer, inputs)) = producer {
                    let result = producer.execute_initializing_requests_on_actor(
                        lane.actor,
                        run,
                        lane.init.request_id.clone(),
                        inputs,
                        &mut targets,
                    );
                    let outputs = match result {
                        Ok(outputs) => outputs,
                        Err(e) => return Err(retain(e, (request, consumer, producer))),
                    };
                    if let Err(e) = close_session(producer) {
                        return Err(retain(e, (request, consumer)));
                    }
                    match output(&outputs, block::OUTPUT) {
                        Ok(residual) => *x = Some(residual),
                        Err(e) => return Err(retain(e, (request, consumer))),
                    }
                    outputs
                } else {
                    match self
                        .cold
                        .execute(lane, grid, context, time, x, targets, None)
                    {
                        Ok(outputs) => outputs,
                        Err(e) => return Err(retain(e, (request, consumer))),
                    }
                };
                let entry = GpuEntry {
                    index: lane.index,
                    dtype: *dtype,
                    key: self.key.clone(),
                    owner: Arc::new(Mutex::new(GpuOwner {
                        request,
                        session: consumer,
                    })),
                };
                fill.put(lane.index, &entry).map_err(|e| retain(e, entry))?;
                outputs
            }
            route => {
                let src = x
                    .take()
                    .ok_or_else(|| prep("cold pose requires a live residual"))?;
                let p = lane.prepare(WanBlockSpec::pose(
                    lane.index,
                    grid,
                    context.lengths,
                    DevicePosePhase::Direct,
                ))?;
                if let Route::HostFill(_, fill) = route {
                    let id = ProgramValueId::new(block::X).map_err(prep)?;
                    let spec = self.key.bf16_spec().map_err(prep)?;
                    let src = match src.class() {
                        HostMemoryClass::Output => {
                            ManagedHostTensor::from_retained_output(id, spec, src.clone())
                        }
                        _ => ManagedHostTensor::new(id, spec, src.clone()),
                    }
                    .map_err(prep)?;
                    fill.put(lane.index, &src).map_err(prep)?;
                }
                let ports = p
                    .pose_forward_inputs(
                        lane.checkpoint,
                        lane.rotary,
                        src,
                        time,
                        context.bytes.clone(),
                    )
                    .map_err(prep)?;
                let outputs = lane.run_to(p, ports, "pose.live", destination)?;
                *x = Some(output(&outputs, block::OUTPUT)?);
                outputs
            }
        };
        Ok(outputs)
    }
    pub(super) fn commit(mut self) -> Result<()> {
        if let Route::HostWindow(fill) = &mut self.route {
            fill.commit().map_err(prep)?;
            if let Some(registration) = self.registration.take() {
                *self.prepared_window = registration.finish()?;
            }
            return Ok(());
        }
        let complete = match &self.route {
            Route::GpuFill { fill, .. } => fill.is_complete(),
            Route::HostFill(_, fill) => fill.is_complete(),
            _ => true,
        };
        if !complete {
            return Err(prep("incomplete Wan pose window"));
        }
        match std::mem::replace(&mut self.route, Route::Off) {
            Route::HostFill(_, fill) => fill.commit().map_err(prep),
            Route::GpuFill { fill, .. } => fill.commit().map_err(prep),
            Route::HostHit {
                pending: Some(p), ..
            } => p.cancel(),
            _ => Ok(()),
        }
    }
}
impl Drop for PoseStep<'_> {
    fn drop(&mut self) {
        if let Some(registration) = self.registration.take() {
            match registration.finish() {
                Ok(Some(window)) => self.abandoned.push(Retirement::Preparation(window)),
                Ok(None) => {}
                Err(error) => self.abandoned.push(Retirement::Failed(error)),
            }
        }
        if let Err(e) = self.cold.close() {
            self.abandoned.push(Retirement::Failed(e));
        }
        match std::mem::replace(&mut self.route, Route::Off) {
            Route::HostWindow(fill) => {
                let blocks = fill.into_uncommitted_blocks();
                if !blocks.is_empty() {
                    self.abandoned.push(Retirement::Host(blocks));
                }
            }
            Route::HostFill(_, f) => self
                .abandoned
                .push(Retirement::Host(f.into_uncommitted_blocks())),
            Route::GpuFill { fill, .. } => self
                .abandoned
                .push(Retirement::Gpu(fill.into_uncommitted_blocks())),
            Route::HostHit {
                pending: Some(p), ..
            } => {
                if let Err(e) = p.cancel() {
                    self.abandoned.push(Retirement::Failed(e));
                }
            }
            _ => {}
        }
    }
}
enum Retirement {
    Preparation(PreparedHostWindow),
    Uploads(HostUploads),
    Host(Vec<HostPoseBlock>),
    Gpu(Vec<GpuEntry>),
    Failed(Failure),
}
impl Retirement {
    fn close_for_request(
        self,
        request: &RequestIdentity,
        cache_resident_bytes: usize,
    ) -> Result<()> {
        let group = match &self {
            Self::Preparation(_) => "prepared_window",
            Self::Uploads(_) => "upload_lanes",
            Self::Host(_) => "host_pose_blocks",
            Self::Gpu(_) => "device_pose_blocks",
            Self::Failed(_) => "failed_owner",
        };
        let span = tracing::debug_span!(target: "ferrum_engine::wan_stages", "Wan final pose retirement",
            %request, group);
        let _entered = span.enter();
        let start = Instant::now();
        let result = self.close();
        tracing::debug!(target: "ferrum_engine::wan_stages", %request, group, cache_resident_bytes,
            elapsed_us = start.elapsed().as_micros() as u64, success = result.is_ok(),
            "Wan pose retirement group closed");
        result
    }

    fn close(self) -> Result<()> {
        match self {
            Self::Preparation(window) => retire_prepared_window(window),
            Self::Failed(e) => Err(e),
            Self::Uploads(uploads) => uploads.close(),
            Self::Host(mut blocks) => {
                while let Some(b) = blocks.pop() {
                    if let Err(owner) = b.try_retire_native() {
                        return Err(retain(
                            "CUDA Host input still referenced or unregister unconfirmed",
                            (owner, blocks),
                        ));
                    }
                }
                Ok(())
            }
            Self::Gpu(mut blocks) => {
                while let Some(b) = blocks.pop() {
                    let mut owner = match Arc::try_unwrap(b.owner) {
                        Ok(o) => o,
                        Err(o) => {
                            return Err(retain("GPU pose request is still referenced", (o, blocks)))
                        }
                    };
                    if owner.get_mut().is_err() {
                        return Err(retain("GPU pose state lock poisoned", (owner, blocks)));
                    }
                    let GpuOwner { request, session } = owner
                        .into_inner()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if let Err(e) = request.close() {
                        return Err(retain(e, (session, blocks)));
                    }
                    if let Err(e) = close_session(session) {
                        return Err(retain(e, blocks));
                    }
                }
                Ok(())
            }
        }
    }
}
fn reproject(d: PoseCacheDtype) -> DevicePosePhase {
    match d {
        PoseCacheDtype::Bf16 => DevicePosePhase::Reproject,
        PoseCacheDtype::Int8ConvRot => DevicePosePhase::ReprojectInt8,
    }
}
struct Pending {
    index: usize,
    transfer: PosePrefetchTicket<CudaDeviceRuntime>,
    session: Session,
    inputs: Vec<ManagedHostTensor>,
}
impl Pending {
    fn cancel(self) -> Result<()> {
        if let Err(e) = self.transfer.cancel() {
            return Err(retain(e, self.session));
        }
        close_session(self.session)
    }
    fn run(
        self,
        lane: &mut WanDitLayer<'_>,
        totals: &mut WanPoseTransferTimings,
        destination: Option<TensorRequestInitialization<'_, CudaDeviceRuntime>>,
    ) -> Result<Vec<TensorExecutionOutput>> {
        let (mut request, timing) = match self.transfer.wait_with_timing() {
            Ok(r) => r,
            Err(e) => return Err(retain(e, self.session)),
        };
        totals.uploads += 1;
        totals.payload_bytes += timing.payload_bytes as u64;
        totals.worker += timing.worker;
        totals.consumer_wait += timing.consumer_wait;
        totals.work_before_wait += timing.work_before_wait;
        tracing::debug!(target: "ferrum_engine::wan_pose_cache", layer=self.index,
            payload_bytes=timing.payload_bytes, worker_us=timing.worker.as_micros(),
            consumer_wait_us=timing.consumer_wait.as_micros(),
            work_before_wait_us=timing.work_before_wait.as_micros(),
            "pose cache transfer completed");
        let out = match fixed_pose_outputs(&mut request, lane, self.inputs, destination) {
            Ok(o) => o,
            Err(e) => return Err(retain(e, (request, self.session))),
        };
        if let Err(e) = request.close() {
            return Err(retain(e, self.session));
        }
        close_session(self.session)?;
        Ok(out)
    }
}
fn fixed_pose_outputs(
    source: &mut Request,
    lane: &mut WanDitLayer<'_>,
    inputs: Vec<ManagedHostTensor>,
    destination: Option<TensorRequestInitialization<'_, CudaDeviceRuntime>>,
) -> std::result::Result<
    Vec<TensorExecutionOutput>,
    ferrum_execution::TensorExecutionError<CudaDeviceRuntime>,
> {
    match destination {
        Some(target) => source.execute_initializing_request_on_actor(
            lane.actor,
            inputs,
            target.request,
            target.mappings,
        ),
        None => source.execute_on_actor(lane.actor, inputs),
    }
}

struct GpuStorage(PoseCacheDtype);
#[derive(Clone)]
struct GpuEntry {
    key: PoseWindowKey,
    index: usize,
    dtype: PoseCacheDtype,
    owner: Arc<Mutex<GpuOwner>>,
}
struct GpuOwner {
    request: Request,
    session: Session,
}
impl PoseBlockStorage for GpuStorage {
    type Input = GpuEntry;
    type Block = GpuEntry;
    type Read = GpuEntry;
    fn block_bytes(&self, key: &PoseWindowKey) -> std::result::Result<usize, VNextError> {
        self.0.block_bytes(key)
    }
    fn put(
        &self,
        key: &PoseWindowKey,
        layer: usize,
        entry: &GpuEntry,
    ) -> std::result::Result<GpuEntry, VNextError> {
        if &entry.key != key || entry.index != layer || entry.dtype != self.0 {
            return Err(VNextError::InvalidExecutionPlan {
                reason: "resident pose entry belongs to another window, layer or dtype".into(),
            });
        }
        Ok(entry.clone())
    }
    fn take(&self, _: &PoseWindowKey, b: &GpuEntry) -> std::result::Result<GpuEntry, VNextError> {
        Ok(b.clone())
    }
}
