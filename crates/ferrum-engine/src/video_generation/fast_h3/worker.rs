//! FastH3 denoising and membership policies for the shared video worker.
use super::denoising::{DenoisingStage, DenoisingStageError, DenoisingSuspendReceipt};
use crate::{
    iterative_service::BatchError,
    video_generation::{
        worker::{VideoContinuation, VideoDenoisingStage},
        VideoGenerationRequest,
    },
};
use ferrum_models::fast_h3::FastH3DenoisingRequest;
use ferrum_runtime::{DeviceRuntime, RequestIdentity, SharedComponentWeights};

pub(super) fn compatible(a: &VideoGenerationRequest, b: &VideoGenerationRequest) -> bool {
    // Metadata collection only. The actual model plan separately validates
    // text/tag layout, original sources, numerical profile and region owner.
    a.parameters.width == b.parameters.width
        && a.parameters.height == b.parameters.height
        && a.parameters.num_frames == b.parameters.num_frames
        && a.parameters.frame_rate == b.parameters.frame_rate
        && a.references
            .iter()
            .map(|r| r.kind())
            .eq(b.references.iter().map(|r| r.kind()))
}

impl VideoContinuation for FastH3DenoisingRequest {
    fn request(&self) -> &RequestIdentity {
        self.request()
    }
    fn remaining_evaluations(&self) -> usize {
        self.remaining_evaluations()
    }
    fn is_complete(&self) -> bool {
        self.is_complete()
    }
}

impl<R: DeviceRuntime> VideoDenoisingStage<R> for DenoisingStage<R> {
    type Continuation = FastH3DenoisingRequest;
    type SuspendReceipt = DenoisingSuspendReceipt;
    fn is_resident(&self) -> bool {
        self.is_resident()
    }
    fn is_suspended(&self) -> bool {
        self.is_suspended()
    }
    fn suspend(&mut self) -> Result<Self::SuspendReceipt, BatchError> {
        self.suspend().map_err(fatal)
    }
    fn release_idle_backing(&mut self) -> Result<(), BatchError> {
        self.release_idle_backing().map_err(fatal)
    }
    fn has_batch_size(&self, count: usize) -> bool {
        self.prepared_batch_counts().any(|n| n == count)
    }
    fn compatible(&self, requests: Vec<&mut Self::Continuation>) -> bool {
        self.compatible(requests)
    }
    fn retire_request(
        _: &mut Self::Continuation,
        _: &mut ferrum_execution::TensorSerialActor<R>,
    ) -> Result<(), crate::iterative_service::GeneratorError> {
        // FastH3 commits each step only after its actor fence. Its final latent
        // remains in the continuation for the subsequent decoder handoff.
        Ok(())
    }
    fn resident_weights(&self) -> Option<&SharedComponentWeights<R>> {
        self.resident_weights()
    }
}
fn fatal<R: DeviceRuntime>(error: DenoisingStageError<R>) -> BatchError {
    BatchError::Fatal(Box::new(error))
}
