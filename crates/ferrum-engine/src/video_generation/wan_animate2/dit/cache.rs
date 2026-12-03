//! Request-owned Animate-2 pose state. Every hit reprojects the cached input
//! with the current timestep; keys include the actual ordered window and anchor.
use super::{close_session, output, WanDitLayer, WanProjectedContext};
use crate::video_generation::{
    conditioning::ConditioningFailure, wan_animate2::cuda::WanCudaComposition,
};
use ferrum_execution::{
    component::{
        ColdPoolInitializationPolicy, CompiledTensorComponent, ComponentWeightSource,
        TensorComponentSession,
    },
    TensorExecutionOutput, TensorRequestSession,
};
use ferrum_kernels::backend::cuda::vnext_runtime::CudaDeviceRuntime;
use ferrum_models::wan::{
    animate2::{block, forward_pose, pose_cache::*, BLOCKS},
    rope::WanPatchGrid,
};
use ferrum_runtime::*;
use half::bf16;
use std::sync::{Arc, Mutex};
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

pub struct WanDitCache {
    storage: Storage,
}
enum Storage {
    Off,
    Host(PoseCacheDtype, PoseBranchCache<HostPoseStorage>),
    Gpu(PoseCacheDtype, PoseBranchCache<GpuStorage>),
}
impl WanDitCache {
    pub fn off() -> Self {
        Self {
            storage: Storage::Off,
        }
    }
    pub fn host(
        cuda: &WanCudaComposition,
        dtype: PoseCacheDtype,
        capacity_bytes: usize,
    ) -> Result<Self> {
        let store = HostPoseStorage::new(
            cuda.device.host.clone(),
            ProgramValueId::new(block::X).map_err(prep)?,
            dtype,
        )
        .with_cuda_pinning(cuda.device.runtime.clone())
        .map_err(prep)?;
        Ok(Self {
            storage: Storage::Host(
                dtype,
                PoseBranchCache::new(store, BLOCKS, capacity_bytes).map_err(prep)?,
            ),
        })
    }
    pub fn device(dtype: PoseCacheDtype, capacity_bytes: usize) -> Result<Self> {
        Ok(Self {
            storage: Storage::Gpu(
                dtype,
                PoseBranchCache::new(GpuStorage(dtype), BLOCKS, capacity_bytes).map_err(prep)?,
            ),
        })
    }
    pub fn resident_bytes(&self) -> usize {
        match &self.storage {
            Storage::Off => 0,
            Storage::Host(_, c) => c.resident_bytes(),
            Storage::Gpu(_, c) => c.resident_bytes(),
        }
    }
    pub(super) fn select(&mut self, key: PoseWindowKey) -> Result<PoseStep<'_>> {
        let route = match &mut self.storage {
            Storage::Off => Route::Off,
            Storage::Host(dtype, c) => match c.select(key.clone()).map_err(prep)? {
                PoseCacheSelection::Hit(h) => Route::HostHit {
                    dtype: *dtype,
                    h,
                    uploads: None,
                    pending: None,
                },
                PoseCacheSelection::Miss(fill) => Route::HostFill(*dtype, fill),
            },
            Storage::Gpu(dtype, c) => match c.select(key.clone()).map_err(prep)? {
                PoseCacheSelection::Hit(h) => Route::GpuHit { dtype: *dtype, h },
                PoseCacheSelection::Miss(fill) => Route::GpuFill {
                    dtype: *dtype,
                    fill,
                },
            },
        };
        Ok(PoseStep { key, route })
    }
}
pub(super) struct PoseStep<'a> {
    key: PoseWindowKey,
    route: Route<'a>,
}
enum Route<'a> {
    Off,
    HostFill(PoseCacheDtype, PoseCacheFill<'a, HostPoseStorage>),
    HostHit {
        dtype: PoseCacheDtype,
        h: PoseCacheHit<'a, HostPoseStorage>,
        pending: Option<Pending>,
        uploads: Option<PoseWindowUploads<'a, CudaDeviceRuntime>>,
    },
    GpuFill {
        dtype: PoseCacheDtype,
        fill: PoseCacheFill<'a, GpuStorage>,
    },
    GpuHit {
        dtype: PoseCacheDtype,
        h: PoseCacheHit<'a, GpuStorage>,
    },
}
impl PoseStep<'_> {
    pub(super) fn hit(&self) -> bool {
        matches!(self.route, Route::HostHit { .. } | Route::GpuHit { .. })
    }
    pub(super) fn prefetch(
        &mut self,
        lane: &mut WanDitLayer<'_>,
        grid: WanPatchGrid,
        time: &[bf16],
    ) -> Result<()> {
        let Route::HostHit {
            dtype,
            h,
            pending,
            uploads,
        } = &mut self.route
        else {
            return Ok(());
        };
        if let Some(p) = pending {
            return if p.index == lane.index {
                Ok(())
            } else {
                Err(prep("previous layer transfer has not been consumed"))
            };
        }
        if uploads.is_none() {
            let (family, options) = PoseUploadPlan::new(&self.key, *dtype)
                .and_then(PoseUploadPlan::prepare)
                .map_err(prep)?;
            let cuda = lane.cuda;
            let d = &cuda.device;
            let compiled = CompiledTensorComponent::compile(
                family,
                &cuda.registry,
                &cuda.catalog,
                &d.policy,
                &d.materializers,
                &options,
            )
            .map_err(prep)?;
            let stage = || {
                compiled
                    .initialize_with_pool_policy(
                        d.runtime.clone(),
                        d.host.clone(),
                        ComponentWeightSource::None,
                        lane.init.clone(),
                        ColdPoolInitializationPolicy::OnExecutionAdmission,
                    )
                    .map_err(|e| retain(e, ()))
            };
            *uploads = Some(
                PoseWindowUploads::new(h, d.runtime.clone(), [stage()?, stage()?]).map_err(prep)?,
            );
        }
        let p = block::kv_with_device_cache(lane.index, grid, DevicePosePhase::Reproject)
            .map_err(prep)?;
        let inputs = p
            .resident_pose_inputs(lane.checkpoint, &lane.cuda.device.host, time)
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
        let transfer = match uploads
            .as_mut()
            .expect("opened transfer worker")
            .submit(lane.index, run, id, request)
        {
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
        self.prefetch(lane, grid, time)?;
        let outputs = match &mut self.route {
            Route::HostHit { pending, .. } => pending
                .take()
                .ok_or_else(|| prep("missing CPU prefetch"))?
                .run(lane)?,
            Route::GpuHit { dtype, h } => {
                let entry = h.take(lane.index).map_err(prep)?;
                let p = block::kv_with_device_cache(lane.index, grid, reproject(*dtype))
                    .map_err(prep)?;
                let inputs = p
                    .resident_pose_inputs(lane.checkpoint, &lane.cuda.device.host, time)
                    .map_err(prep)?;
                let mut owner = entry
                    .owner
                    .lock()
                    .map_err(|_| prep("poisoned pose cache request"))?;
                owner
                    .request
                    .execute_on_actor(lane.actor, inputs)
                    .map_err(|e| retain(e, entry.clone()))?
            }
            route => {
                let src = x
                    .take()
                    .ok_or_else(|| prep("cold pose requires a live residual"))?;
                let p = forward_pose(lane.index, grid, context.lengths).map_err(prep)?;
                let outputs = match route {
                    Route::GpuFill { dtype, fill } => {
                        let cold = p.with_device_cache(populate(*dtype)).map_err(prep)?;
                        let warm = block::kv_with_device_cache(lane.index, grid, reproject(*dtype))
                            .map_err(prep)?;
                        let ports = cold
                            .pose_forward_inputs(
                                lane.checkpoint,
                                &lane.cuda.device.host,
                                src,
                                time,
                                context.bytes.clone(),
                            )
                            .map_err(prep)?;
                        let warm_ports = warm
                            .resident_pose_inputs(lane.checkpoint, &lane.cuda.device.host, time)
                            .map_err(prep)?;
                        let mut producer = lane.open(cold, "pose.fill")?;
                        let consumer = lane.open(warm, "pose.cached")?;
                        let run = RunId::new(format!(
                            "{}.pose.publish.{}",
                            lane.init.run_id.as_str(),
                            lane.index
                        ))
                        .map_err(prep)?;
                        let id = lane.init.request_id.clone();
                        let mut request =
                            match consumer.begin_request(run.clone(), id.clone(), warm_ports) {
                                Ok(r) => r,
                                Err(e) => return Err(retain(e, (producer, consumer))),
                            };
                        let maps = device_pose_mappings(*dtype).map_err(prep)?;
                        let outputs = match producer.execute_initializing_request_on_actor(
                            lane.actor,
                            run,
                            id,
                            ports,
                            &mut request,
                            &maps,
                        ) {
                            Ok(o) => o,
                            Err(e) => return Err(retain(e, (request, consumer, producer))),
                        };
                        close_session(producer)?;
                        let entry = GpuEntry {
                            index: lane.index,
                            dtype: *dtype,
                            key: self.key.clone(),
                            owner: Arc::new(Mutex::new(GpuOwner {
                                request,
                                _session: consumer,
                            })),
                        };
                        fill.put(lane.index, &entry).map_err(prep)?;
                        outputs
                    }
                    Route::HostFill(PoseCacheDtype::Int8ConvRot, fill) => {
                        let p = p
                            .with_device_cache(DevicePosePhase::PopulateInt8)
                            .map_err(prep)?;
                        let ports = p
                            .pose_forward_inputs(
                                lane.checkpoint,
                                &lane.cuda.device.host,
                                src,
                                time,
                                context.bytes.clone(),
                            )
                            .map_err(prep)?;
                        let out = lane.run(p, ports, "pose.pack")?;
                        fill.put_packed_outputs(lane.index, &out).map_err(prep)?;
                        out
                    }
                    _ => {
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
                                &lane.cuda.device.host,
                                src,
                                time,
                                context.bytes.clone(),
                            )
                            .map_err(prep)?;
                        lane.run(p, ports, "pose.live")?
                    }
                };
                *x = Some(output(&outputs, block::OUTPUT)?);
                outputs
            }
        };
        Ok((output(&outputs, block::K)?, output(&outputs, block::V)?))
    }
    pub(super) fn commit(self) -> Result<()> {
        match self.route {
            Route::HostFill(_, fill) => fill.commit().map_err(prep),
            Route::GpuFill { fill, .. } => fill.commit().map_err(prep),
            Route::HostHit {
                uploads: Some(u),
                pending,
                ..
            } => {
                drop(pending);
                u.finish().map_err(|e| retain(e, ()))
            }
            _ => Ok(()),
        }
    }
}
fn populate(d: PoseCacheDtype) -> DevicePosePhase {
    match d {
        PoseCacheDtype::Bf16 => DevicePosePhase::Populate,
        PoseCacheDtype::Int8ConvRot => DevicePosePhase::PopulateInt8,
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
    fn run(self, lane: &mut WanDitLayer<'_>) -> Result<Vec<TensorExecutionOutput>> {
        let mut request = match self.transfer.wait() {
            Ok(r) => r,
            Err(e) => return Err(retain(e, self.session)),
        };
        let out = match request.execute_on_actor(lane.actor, self.inputs) {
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
    _session: Session,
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
