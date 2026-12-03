use super::*;
use crate::video_generation::VideoReferenceLimits;
use ferrum_kernels::backend::reference::{ReferenceDeviceRuntime, ReferenceVNextComposition};
use ferrum_runtime::{
    DeviceId, HostMemoryClass, HostMemoryClassLimits, HostMemoryLimits, ManagedHostBytes,
};

struct Cursor {
    id: RequestIdentity,
    remaining: usize,
    backing: Option<ManagedHostBytes>,
}
impl VideoContinuation for Cursor {
    fn request(&self) -> &RequestIdentity {
        &self.id
    }
    fn remaining_evaluations(&self) -> usize {
        self.remaining
    }
    fn is_complete(&self) -> bool {
        self.remaining == 0
    }
}

struct SingleRequestStage {
    resident: bool,
}
impl VideoDenoisingStage<ReferenceDeviceRuntime> for SingleRequestStage {
    type Continuation = Cursor;
    type SuspendReceipt = ();
    fn is_resident(&self) -> bool {
        self.resident
    }
    fn is_suspended(&self) -> bool {
        !self.resident
    }
    fn suspend(&mut self) -> Result<()> {
        self.resident = false;
        Ok(())
    }
    fn release_idle_backing(&mut self) -> Result<()> {
        Ok(())
    }
    fn has_batch_size(&self, n: usize) -> bool {
        n == 1
    }
    fn compatible(&self, cursors: Vec<&mut Cursor>) -> bool {
        cursors.len() == 1
    }
    fn retire_request(
        cursor: &mut Cursor,
        _: &mut TensorSerialActor<ReferenceDeviceRuntime>,
    ) -> std::result::Result<(), GeneratorError> {
        assert!(cursor.backing.take().is_some());
        Ok(())
    }
    fn resident_weights(&self) -> Option<&SharedComponentWeights<ReferenceDeviceRuntime>> {
        None
    }
}

#[test]
fn resident_single_request_stage_recovers_after_consecutive_cancellations() {
    let reference = ReferenceVNextComposition::create_with_capacity(
        DeviceId::new("device.video.test").unwrap(),
        1 << 20,
    )
    .unwrap();
    let actor = TensorSerialActor::new(reference.runtime().clone()).unwrap();
    let host = HostMemoryAccount::new(
        HostMemoryLimits::new(
            1 << 20,
            HostMemoryClassLimits {
                input_preprocess_bytes: 1 << 20,
                output_bytes: 1 << 20,
                weight_backing_bytes: 1 << 20,
                transfer_staging_bytes: 1 << 20,
            },
        )
        .unwrap(),
    );
    let stages: VideoWorkerStages<_, (), (), SingleRequestStage> = VideoWorkerStages {
        maximum_batch_size: 1.try_into().unwrap(),
        references: VideoReferenceLimits {
            minimum_visual: 0,
            maximum_images: 0,
            maximum_videos: 0,
            maximum_audio: 0,
            maximum_total: 0,
        },
        compatible: |_, _| true,
        prepare: Box::new(|_| unreachable!()),
        admit: Box::new(|_, _| unreachable!()),
        needs_auxiliary_model: Box::new(|_| false),
        condition: Box::new(|_, _, _, _| unreachable!()),
        create_stage: Box::new(|_| Ok(SingleRequestStage { resident: false })),
        batch_capacity: Box::new(|_, n, _| Ok(n == 1)),
        extend_stage: Box::new(|_, _, _| Err(rejected("no larger batch plan"))),
        restore: Box::new(|stage, _| {
            stage.resident = true;
            Ok(())
        }),
        batch_scope: Box::new(|requests, scope| {
            *scope = Some(
                requests[0]
                    .host
                    .reserve_scope(&[(HostMemoryClass::InputPreprocess, 4096)])
                    .unwrap(),
            );
            Ok(true)
        }),
        preflight: Box::new(|_, _, _, _| Ok(true)),
        advance: Box::new(|_, _, _, members| {
            members[0].continuation.remaining -= 1;
            Ok(vec![members[0].continuation.is_complete()])
        }),
        can_retain_for_decode: Box::new(|_| Ok(true)),
        decode: Box::new(|_, _, _| unreachable!()),
    };
    let mut worker = IterativeVideoWorker::new(actor, stages);
    for (index, cancel) in [true, true, false].into_iter().enumerate() {
        let cancelled = Arc::new(AtomicBool::new(false));
        let mut ready = DenoisingRequest::new(Ready {
            value: ReadyVideoRequest {
                host: host.clone(),
                context: (),
                continuation: Cursor {
                    id: RequestIdentity::new(format!("request.video.{index}")).unwrap(),
                    remaining: 2,
                    backing: Some(
                        host.allocate_zeroed(HostMemoryClass::InputPreprocess, 32)
                            .unwrap()
                            .freeze(),
                    ),
                },
            },
            cancelled: cancelled.clone(),
        });
        let mut batch = worker
            .try_prepare_batch(&mut [&mut ready], None)
            .unwrap()
            .unwrap();
        assert_eq!(
            worker.advance_batch(&mut batch, &mut [&mut ready]).unwrap(),
            [false]
        );
        if cancel {
            cancelled.store(true, Ordering::Release);
        } else {
            assert_eq!(
                worker.advance_batch(&mut batch, &mut [&mut ready]).unwrap(),
                [true]
            );
        }
        worker.pause_batch(&mut batch, &mut [&mut ready]).unwrap();
        worker.retire_request(&mut ready).unwrap();
        drop(batch);
        assert_eq!(host.usage().unwrap().allocated_bytes(), 0);
        assert_eq!(host.usage().unwrap().committed_bytes(), 0);
        assert!(worker.denoising.as_ref().unwrap().is_resident());
    }
    worker.shutdown().unwrap();
}
