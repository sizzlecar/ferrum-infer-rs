use super::*;
use ferrum_execution::TensorSerialActor;
use std::collections::VecDeque;

type Lane = PoseUploadLane<CudaDeviceRuntime>;

/// One transfer stream per denoising request. A static window and its
/// causal-anchor variant can each retain their two admitted staging slots.
#[derive(Default)]
pub(super) struct HostUploads {
    stream: Option<Arc<Mutex<TensorSerialActor<CudaDeviceRuntime>>>>,
    lanes: VecDeque<(PoseUploadPlan, Lane)>,
}

impl HostUploads {
    pub(super) fn lane(
        &mut self,
        plan: PoseUploadPlan,
        layer: &WanDitLayer<'_>,
    ) -> Result<&mut Lane> {
        if let Some(index) = self
            .lanes
            .iter()
            .position(|(existing, _)| *existing == plan)
        {
            self.lanes.swap(0, index);
            return Ok(&mut self.lanes.front_mut().expect("matched upload geometry").1);
        }
        if self.lanes.len() == 2 {
            let (_, retired) = self.lanes.pop_back().expect("two cached shapes");
            retired.finish().map_err(|e| retain(e, ()))?;
        }
        let cuda = layer.cuda;
        let device = &cuda.device;
        let stream = match &self.stream {
            Some(stream) => stream.clone(),
            None => {
                let actor = TensorSerialActor::new(device.runtime.clone())
                    .map_err(|e| prep(format!("pose upload stream: {e:?}")))?;
                self.stream.insert(Arc::new(Mutex::new(actor))).clone()
            }
        };
        let (family, options) = plan.prepare().map_err(prep)?;
        let compiled = CompiledTensorComponent::compile(
            family,
            &cuda.registry,
            &cuda.catalog,
            &device.policy,
            &device.materializers,
            &options,
        )
        .map_err(prep)?;
        let stage = || {
            compiled
                .initialize_with_pool_policy(
                    device.runtime.clone(),
                    device.host.clone(),
                    ComponentWeightSource::None,
                    layer.init.clone(),
                    ColdPoolInitializationPolicy::OnExecutionAdmission,
                )
                .map_err(|e| retain(e, ()))
        };
        let first = stage()?;
        let second = match stage() {
            Ok(second) => second,
            Err(e) => {
                if let Err(close) = close_session(first) {
                    return Err(retain(close, e));
                }
                return Err(e);
            }
        };
        let lane = PoseUploadLane::new(plan, stream, [first, second]).map_err(prep)?;
        self.lanes.push_front((plan, lane));
        tracing::debug!(target: "ferrum_engine::wan_pose_cache",
            request = %layer.init.request_id.as_str(), shape = ?plan,
            retained_shapes = self.lanes.len(), "opened pose upload staging");
        Ok(&mut self.lanes.front_mut().expect("installed upload lane").1)
    }

    pub(super) fn close(mut self) -> Result<()> {
        self.stream.take();
        while let Some((_, lane)) = self.lanes.pop_front() {
            if let Err(e) = lane.finish() {
                return Err(retain(e, self));
            }
        }
        Ok(())
    }
}
