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
    Arc,
};
use std::thread::{Builder, JoinHandle};

struct Credit(Arc<AtomicBool>);
impl Drop for Credit {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

struct Upload<R: DeviceRuntime> {
    slot: usize,
    inputs: Vec<ManagedHostTensor>,
    request: TensorRequestSession<R>,
    run: RunId,
    id: RequestIdentity,
    reply: Sender<Result<(TensorRequestSession<R>, Credit), VNextError>>,
    credit: Credit,
}
/// Holds the layer's slot until the upload completes, even when its waiting
/// caller is cancelled or unwinds.
pub struct PosePrefetchTicket<R: DeviceRuntime> {
    ready: Option<Receiver<Result<(TensorRequestSession<R>, Credit), VNextError>>>,
}
impl<R: DeviceRuntime> PosePrefetchTicket<R> {
    pub fn wait(mut self) -> Result<TensorRequestSession<R>, VNextError> {
        let (request, _credit) = self
            .ready
            .take()
            .expect("active pose transfer ticket")
            .recv()
            .map_err(invalid)??;
        Ok(request)
    }
    pub fn cancel(self) -> Result<(), VNextError> {
        self.wait()?
            .close()
            .map_err(|e| invalid(format!("cancel completed pose input: {e}")))
    }
}
impl<R: DeviceRuntime> Drop for PosePrefetchTicket<R> {
    fn drop(&mut self) {
        if let Some(ready) = self.ready.take() {
            if let Ok(Ok((request, _credit))) = ready.recv() {
                let _ = request.close();
            }
        }
    }
}
/// Borrows a selected cache window for the lifetime of the transfer worker.
/// Closing the queue before joining drains submitted work before eviction can
/// release a retained cache payload or its page registration.
pub struct PoseWindowUploads<'hit, 'cache, R: DeviceRuntime> {
    hit: &'hit PoseCacheHit<'cache, HostPoseStorage>,
    plan: PoseUploadPlan,
    queue: Option<SyncSender<Upload<R>>>,
    worker: Option<JoinHandle<Result<(), VNextError>>>,
    slots: [Arc<AtomicBool>; 2],
    next: usize,
}

impl<'hit, 'cache, R: DeviceRuntime> PoseWindowUploads<'hit, 'cache, R> {
    pub fn new(
        hit: &'hit PoseCacheHit<'cache, HostPoseStorage>,
        runtime: Arc<R>,
        mut staging: [TensorComponentSession<R>; 2],
    ) -> Result<Self, VNextError> {
        let plan = PoseUploadPlan::new(&hit.window.key, hit.storage.dtype)?;
        let mut actor = TensorSerialActor::new(runtime)
            .map_err(|e| invalid(format!("pose upload lane: {e:?}")))?;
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
                    let result = staging[slot]
                        .execute_initializing_request_on_actor(
                            &mut actor,
                            run,
                            id,
                            inputs,
                            &mut request,
                            &mapping,
                        )
                        .map_err(|e| invalid(format!("pose upload failed: {e:?}")))
                        .and_then(|outputs| {
                            if outputs.is_empty() {
                                Ok((request, credit))
                            } else {
                                Err(invalid("pose upload returned unmapped outputs"))
                            }
                        });
                    let failed = result.is_err();
                    let _ = reply.send(result);
                    if failed {
                        break;
                    }
                }
                drop(actor);
                for stage in staging {
                    let closed = stage.close().map_err(|e| {
                        invalid(format!("pose upload slot retirement: {:?}", e.failure()))
                    })?;
                    if !matches!(closed, PlanRuntimeCloseOutcome::Closed(_)) {
                        return Err(invalid("pose upload slot retained its resource plan"));
                    }
                }
                Ok(())
            })
            .map_err(invalid)?;
        Ok(Self {
            hit,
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
        layer: usize,
        run: RunId,
        id: RequestIdentity,
        request: TensorRequestSession<R>,
    ) -> Result<PosePrefetchTicket<R>, VNextError> {
        let slot = self.next;
        self.slots[slot]
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| invalid("two pose upload slots already in use"))?;
        let credit = Credit(self.slots[slot].clone());
        let inputs = match self.hit.storage.dtype {
            PoseCacheDtype::Bf16 => vec![self.hit.take(layer)?],
            PoseCacheDtype::Int8ConvRot => self.plan.encoded_inputs(self.hit.encoded(layer)?)?,
        };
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
        Ok(PosePrefetchTicket { ready: Some(ready) })
    }
    fn drain(&mut self) -> Result<(), VNextError> {
        self.queue.take();
        if let Some(worker) = self.worker.take() {
            worker
                .join()
                .map_err(|_| invalid("pose transfer worker panicked"))??;
        }
        Ok(())
    }
    pub fn finish(mut self) -> Result<(), VNextError> {
        self.drain()
    }
}
impl<R: DeviceRuntime> Drop for PoseWindowUploads<'_, '_, R> {
    fn drop(&mut self) {
        let _ = self.drain();
    }
}
