//! Two alternating upload slots on an admitted transfer stream. A ticket only
//! becomes readable after the upload, optional decode and D2D publication have
//! completed on that stream.
use super::{
    invalid, upload_plan::STAGED, HostPoseStorage, PoseCacheDtype, PoseCacheHit, PoseUploadPlan,
};
use crate::wan::animate2::block;
use ferrum_execution::{
    component::TensorComponentSession, TensorRequestSession, TensorSerialActor,
};
use ferrum_runtime::*;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc::{channel, sync_channel, Receiver, Sender, SyncSender},
    Arc, Mutex,
};
use std::thread::{Builder, JoinHandle};
use std::time::{Duration, Instant};

/// A failed native transfer keeps the original submission error, reaper and
/// resource owners together. Both the ticket and the worker can report it.
#[derive(Clone)]
pub struct PoseTransferFailure {
    reason: Arc<str>,
    _owner: Arc<Mutex<Box<dyn std::any::Any + Send>>>,
}
impl PoseTransferFailure {
    fn retained(owner: impl Send + 'static, reason: impl Into<String>) -> Self {
        Self {
            reason: Arc::from(reason.into()),
            _owner: Arc::new(Mutex::new(Box::new(owner))),
        }
    }
}
impl std::fmt::Display for PoseTransferFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.reason)
    }
}
impl std::fmt::Debug for PoseTransferFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(self, f)
    }
}
impl std::error::Error for PoseTransferFailure {}
impl From<VNextError> for PoseTransferFailure {
    fn from(e: VNextError) -> Self {
        let msg = e.to_string();
        Self::retained(e, msg)
    }
}
struct Credit(Arc<AtomicBool>);
impl Drop for Credit {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

struct ReadyUpload<R: DeviceRuntime> {
    request: TensorRequestSession<R>,
    _credit: Credit,
    started: Instant,
    completed: Instant,
}

/// Host wall times for one completed upload, including decode and D2D publication.
pub struct PoseUploadTiming {
    pub payload_bytes: usize,
    pub worker: Duration,
    pub consumer_wait: Duration,
    pub work_before_wait: Duration,
}

struct Upload<R: DeviceRuntime> {
    slot: usize,
    inputs: Vec<ManagedHostTensor>,
    request: TensorRequestSession<R>,
    run: RunId,
    id: RequestIdentity,
    reply: Sender<Result<ReadyUpload<R>, PoseTransferFailure>>,
    credit: Credit,
}
/// Holds the layer's slot until the upload completes, even when its waiting
/// caller is cancelled or unwinds.
pub struct PosePrefetchTicket<R: DeviceRuntime> {
    ready: Option<Receiver<Result<ReadyUpload<R>, PoseTransferFailure>>>,
    payload_bytes: usize,
}
impl<R: DeviceRuntime> PosePrefetchTicket<R> {
    pub fn wait(self) -> Result<TensorRequestSession<R>, PoseTransferFailure> {
        self.wait_with_timing().map(|(request, _)| request)
    }
    pub fn wait_with_timing(
        mut self,
    ) -> Result<(TensorRequestSession<R>, PoseUploadTiming), PoseTransferFailure> {
        let waiting = Instant::now();
        let upload = self
            .ready
            .take()
            .expect("active pose transfer ticket")
            .recv()
            .map_err(invalid)??;
        let timing = PoseUploadTiming {
            payload_bytes: self.payload_bytes,
            worker: upload.completed - upload.started,
            consumer_wait: waiting.elapsed(),
            work_before_wait: waiting
                .min(upload.completed)
                .saturating_duration_since(upload.started),
        };
        Ok((upload.request, timing))
    }
    pub fn cancel(self) -> Result<(), PoseTransferFailure> {
        self.wait()?.close().map_err(|e| {
            let msg = format!("cancel completed pose input: {e}");
            PoseTransferFailure::retained(e, msg)
        })
    }
}
impl<R: DeviceRuntime> Drop for PosePrefetchTicket<R> {
    fn drop(&mut self) {
        if let Some(ready) = self.ready.take() {
            if let Ok(Ok(upload)) = ready.recv() {
                let _ = upload.request.close();
            }
        }
    }
}
/// An upload lane owns the admitted staging sessions for one physical shape.
/// Each job owns its inputs through the transfer fence, independently of
/// which cache window supplied them.
pub struct PoseUploadLane<R: DeviceRuntime> {
    plan: PoseUploadPlan,
    queue: Option<SyncSender<Upload<R>>>,
    worker: Option<JoinHandle<Result<(), PoseTransferFailure>>>,
    slots: [Arc<AtomicBool>; 2],
    next: usize,
}

impl<R: DeviceRuntime> PoseUploadLane<R> {
    pub fn new(
        plan: PoseUploadPlan,
        actor: Arc<Mutex<TensorSerialActor<R>>>,
        mut staging: [TensorComponentSession<R>; 2],
    ) -> Result<Self, VNextError> {
        let mapping = [TensorRequestStateMapping {
            source_output: ProgramValueId::new(STAGED)?,
            destination_state: ProgramValueId::new(block::X)?,
            selection: TensorOutputSelection::Whole,
        }];
        let (queue, rx) = sync_channel::<Upload<R>>(1);
        let worker = Builder::new()
            .name("wan-pose-transfer".into())
            .spawn(move || {
                for job in rx {
                    let Upload {
                        slot,
                        inputs,
                        mut request,
                        run,
                        id,
                        reply,
                        credit,
                    } = job;
                    let started = Instant::now();
                    let result = match actor.lock() {
                        Ok(mut stream) => staging[slot].execute_initializing_request_on_actor(
                            &mut stream,
                            run,
                            id,
                            inputs,
                            &mut request,
                            &mapping,
                        ),
                        Err(poison) => {
                            drop(poison);
                            let failure = PoseTransferFailure::retained(
                                (staging, request, actor.clone(), credit),
                                "pose upload stream poisoned",
                            );
                            let _ = reply.send(Err(failure.clone()));
                            return Err(failure);
                        }
                    };
                    match result {
                        Ok(outputs) if outputs.is_empty() => {
                            let completed = Instant::now();
                            let _ = reply.send(Ok(ReadyUpload {
                                request,
                                _credit: credit,
                                started,
                                completed,
                            }));
                        }
                        other => {
                            let reason = match &other {
                                Ok(_) => "pose upload returned unmapped outputs".to_owned(),
                                Err(e) => format!("pose upload failed: {e}"),
                            };
                            let failure = PoseTransferFailure::retained(
                                (other, request, staging, actor, credit),
                                reason,
                            );
                            let _ = reply.send(Err(failure.clone()));
                            return Err(failure);
                        }
                    }
                }
                drop(actor);
                let mut stages = staging.into_iter();
                while let Some(stage) = stages.next() {
                    match stage.close() {
                        Ok(PlanRuntimeCloseOutcome::Closed(_)) => {}
                        Ok(other) => {
                            return Err(PoseTransferFailure::retained(
                                (other, stages),
                                "pose upload slot retained its resource plan",
                            ))
                        }
                        Err(e) => {
                            let msg = format!("pose upload slot retirement: {:?}", e.failure());
                            return Err(PoseTransferFailure::retained((e, stages), msg));
                        }
                    }
                }
                Ok(())
            })
            .map_err(invalid)?;
        Ok(Self {
            plan,
            queue: Some(queue),
            worker: Some(worker),
            slots: std::array::from_fn(|_| Arc::new(AtomicBool::new(false))),
            next: 0,
        })
    }
    /// The caller admits the intended K/V request with the actual per-step
    /// ports. Success publishes directly into its private BF16 pose state.
    pub fn submit(
        &mut self,
        hit: &PoseCacheHit<'_, HostPoseStorage>,
        layer: usize,
        run: RunId,
        id: RequestIdentity,
        request: TensorRequestSession<R>,
    ) -> Result<PosePrefetchTicket<R>, VNextError> {
        if self.plan != PoseUploadPlan::new(&hit.window.key, hit.storage.dtype)? {
            return Err(invalid("pose upload lane geometry or dtype mismatch"));
        }
        let slot = self.next;
        self.slots[slot]
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| invalid("two pose upload slots already in use"))?;
        let credit = Credit(self.slots[slot].clone());
        let inputs = match hit.storage.dtype {
            PoseCacheDtype::Bf16 => vec![hit.take(layer)?],
            PoseCacheDtype::Int8ConvRot => self.plan.encoded_inputs(hit.encoded(layer)?)?,
        };
        let payload_bytes = inputs.iter().map(|tensor| tensor.bytes().len()).sum();
        let (reply, ready) = channel();
        self.queue
            .as_ref()
            .ok_or_else(|| invalid("pose transfer queue closed"))?
            .send(Upload {
                slot,
                inputs,
                request,
                run,
                id,
                reply,
                credit,
            })
            .map_err(|_| invalid("pose transfer worker exited"))?;
        self.next = 1 - slot;
        Ok(PosePrefetchTicket {
            ready: Some(ready),
            payload_bytes,
        })
    }
    fn drain(&mut self) -> Result<(), PoseTransferFailure> {
        self.queue.take();
        if let Some(worker) = self.worker.take() {
            worker
                .join()
                .map_err(|_| invalid("pose transfer worker panicked"))??;
        }
        Ok(())
    }
    pub fn finish(mut self) -> Result<(), PoseTransferFailure> {
        self.drain()
    }
}
impl<R: DeviceRuntime> Drop for PoseUploadLane<R> {
    fn drop(&mut self) {
        let _ = self.drain();
    }
}

/// Window-bound API for standalone callers. The request-owned engine can
/// reuse its underlying lane across windows with the same upload geometry.
pub struct PoseWindowUploads<'cache, R: DeviceRuntime> {
    hit: PoseCacheHit<'cache, HostPoseStorage>,
    lane: PoseUploadLane<R>,
}

impl<'cache, R: DeviceRuntime> PoseWindowUploads<'cache, R> {
    pub fn new(
        hit: &PoseCacheHit<'cache, HostPoseStorage>,
        runtime: Arc<R>,
        staging: [TensorComponentSession<R>; 2],
    ) -> Result<Self, VNextError> {
        let plan = PoseUploadPlan::new(&hit.window.key, hit.storage.dtype)?;
        let actor = TensorSerialActor::new(runtime)
            .map_err(|e| invalid(format!("pose upload lane: {e:?}")))?;
        Ok(Self {
            hit: *hit,
            lane: PoseUploadLane::new(plan, Arc::new(Mutex::new(actor)), staging)?,
        })
    }
    pub fn submit(
        &mut self,
        layer: usize,
        run: RunId,
        id: RequestIdentity,
        request: TensorRequestSession<R>,
    ) -> Result<PosePrefetchTicket<R>, VNextError> {
        self.lane.submit(&self.hit, layer, run, id, request)
    }
    pub fn finish(self) -> Result<(), PoseTransferFailure> {
        self.lane.finish()
    }
}
