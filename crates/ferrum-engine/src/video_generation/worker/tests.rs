use super::*;
use crate::video_generation::{VideoFrameRate, VideoGenerationParameters, VideoReferenceLimits};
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
    let condition_host = host.clone();
    let stages: VideoWorkerStages<_, (), RequestIdentity, SingleRequestStage> = VideoWorkerStages {
        maximum_batch_size: 1.try_into().unwrap(),
        references: VideoReferenceLimits {
            minimum_visual: 0,
            maximum_images: 0,
            maximum_videos: 0,
            maximum_audio: 0,
            maximum_total: 0,
        },
        compatible: |_, _| true,
        prepare: Box::new(|_| Ok(())),
        admit: Box::new(|_, _| Ok(true)),
        needs_auxiliary_model: Box::new(|_| false),
        condition: Box::new(move |_, request, cancelled, _| {
            if cancelled.load(Ordering::Acquire) {
                return Ok(ConditioningOutcome::Cancelled);
            }
            let id =
                RequestIdentity::new(format!("request.video.{}", request.parameters.seed)).unwrap();
            Ok(ConditioningOutcome::Ready(ReadyVideoRequest {
                host: condition_host.clone(),
                context: id.clone(),
                continuation: Cursor {
                    id,
                    remaining: 2,
                    backing: Some(
                        condition_host
                            .allocate_zeroed(HostMemoryClass::InputPreprocess, 32)
                            .unwrap()
                            .freeze(),
                    ),
                },
            }))
        }),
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
        preflight: Box::new(
            |_, _, _, members| Ok(members[0].context == members[0].continuation.id),
        ),
        advance: Box::new(|_, _, _, members| {
            members[0].continuation.remaining -= 1;
            Ok(vec![members[0].continuation.is_complete()])
        }),
        can_retain_for_decode: Box::new(|_| Ok(true)),
        decode: Box::new(|_, _, _| unreachable!()),
    };
    let mut worker = IterativeVideoWorker::new(actor, stages);
    for (index, cancel_at_step) in [None, Some(true), Some(true), Some(false)]
        .into_iter()
        .enumerate()
    {
        let cancelled = Arc::new(AtomicBool::new(false));
        let request = VideoGenerationRequest {
            parameters: VideoGenerationParameters {
                prompt: "motion".into(),
                width: 2,
                height: 2,
                num_frames: 1,
                frame_rate: VideoFrameRate {
                    numerator: 24,
                    denominator: 1,
                },
                seed: index as u64,
            },
            motion_control: None,
            references: vec![],
        };
        let mut prepared = worker.prepare_request(&request).unwrap();
        worker.bind_request_cancellation(&mut prepared, cancelled.clone());
        assert!(worker
            .try_admit_request_at_boundary(
                &mut prepared,
                PreparationResources {
                    output_credit_bytes: 0
                },
                None,
                &mut []
            )
            .unwrap());
        let Some(cancel) = cancel_at_step else {
            cancelled.store(true, Ordering::Release);
            let InitializationOutcome::Pending(mut init) =
                worker.begin_initialization(prepared, &request).unwrap()
            else {
                panic!("cancelled conditioning produced a denoising request");
            };
            assert!(matches!(
                worker
                    .advance_initialization(&mut init, &request, true, std::task::Waker::noop())
                    .unwrap(),
                InitializationProgress::Cancelled
            ));
            assert_eq!(host.usage().unwrap().committed_bytes(), 0);
            continue;
        };
        let mut ready = worker.start_request(prepared, &request).unwrap();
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
