use super::{device_pose_mappings, invalid, PoseBlockStorage, PoseCacheDtype, PoseWindowKey};
use crate::wan::animate2::block;
use ferrum_execution::{
    component::TensorComponentSession, TensorExecutionOutput, TensorRequestSession,
};
use ferrum_runtime::{DeviceRuntime, ManagedHostTensor, RequestIdentity, RunId, VNextError};
use std::{
    marker::PhantomData,
    sync::{Arc, Mutex},
};

/// A completed GPU-side handoff into a fixed request. The runtime owns the
/// underlying state allocation together with the original completion fence.
pub struct ResidentPoseBlock<R: DeviceRuntime> {
    key: PoseWindowKey,
    dtype: PoseCacheDtype,
    layer: usize,
    request: Arc<Mutex<TensorRequestSession<R>>>,
}
impl<R: DeviceRuntime> Clone for ResidentPoseBlock<R> {
    fn clone(&self) -> Self {
        Self {
            key: self.key.clone(),
            dtype: self.dtype,
            layer: self.layer,
            request: Arc::clone(&self.request),
        }
    }
}
/// The producer may compute K/V on the cold step while publishing the original
/// BF16 X port. The consumer owns one initialized copy, reusable across steps.
pub struct ResidentPoseHandoff<'a, R: DeviceRuntime> {
    pub producer: &'a mut TensorComponentSession<R>,
    pub consumer: &'a TensorComponentSession<R>,
    pub cold_inputs: Vec<ManagedHostTensor>,
    pub warm_inputs: Vec<ManagedHostTensor>,
    pub run_id: RunId,
    pub request_id: RequestIdentity,
}
impl<R: DeviceRuntime> ResidentPoseBlock<R> {
    pub fn populate(
        key: PoseWindowKey,
        layer: usize,
        handoff: ResidentPoseHandoff<'_, R>,
    ) -> Result<(Self, Vec<TensorExecutionOutput>), VNextError> {
        Self::populate_encoded(key, layer, PoseCacheDtype::Bf16, handoff)
    }
    pub fn populate_encoded(
        key: PoseWindowKey,
        layer: usize,
        dtype: PoseCacheDtype,
        handoff: ResidentPoseHandoff<'_, R>,
    ) -> Result<(Self, Vec<TensorExecutionOutput>), VNextError> {
        let spec = key.bf16_spec()?;
        if !handoff
            .cold_inputs
            .iter()
            .any(|v| v.value_id().as_str() == block::X && v.tensor() == &spec)
        {
            return Err(invalid(
                "cold input does not match the requested pose state",
            ));
        }
        let mut request = handoff
            .consumer
            .begin_request(
                handoff.run_id.clone(),
                handoff.request_id.clone(),
                handoff.warm_inputs,
            )
            .map_err(|e| invalid(format!("pose state admission failed: {e:?}")))?;
        let outputs = handoff
            .producer
            .execute_initializing_request(
                handoff.run_id,
                handoff.request_id,
                handoff.cold_inputs,
                &mut request,
                &device_pose_mappings(dtype)?,
            )
            .map_err(|e| invalid(format!("pose state handoff failed: {e:?}")))?;
        Ok((
            Self {
                key,
                dtype,
                layer,
                request: Arc::new(Mutex::new(request)),
            },
            outputs,
        ))
    }
    /// The X port is absent from the host bindings. All calls use the state
    /// installed by the original producer handoff, including later time steps.
    pub fn reproject(
        &self,
        inputs: Vec<ManagedHostTensor>,
    ) -> Result<Vec<TensorExecutionOutput>, VNextError> {
        self.request
            .lock()
            .map_err(|_| invalid("pose state owner poisoned"))?
            .execute(inputs)
            .map_err(|e| invalid(format!("resident pose projection failed: {e:?}")))
    }
}
pub struct DevicePoseStorage<R: DeviceRuntime>(PoseCacheDtype, PhantomData<fn() -> R>);
impl<R: DeviceRuntime> DevicePoseStorage<R> {
    pub fn new(dtype: PoseCacheDtype) -> Self {
        Self(dtype, PhantomData)
    }
}
impl<R: DeviceRuntime> Default for DevicePoseStorage<R> {
    fn default() -> Self {
        Self::new(PoseCacheDtype::Bf16)
    }
}
impl<R: DeviceRuntime> PoseBlockStorage for DevicePoseStorage<R> {
    type Input = ResidentPoseBlock<R>;
    type Block = ResidentPoseBlock<R>;
    type Read = ResidentPoseBlock<R>;
    fn block_bytes(&self, window: &PoseWindowKey) -> Result<usize, VNextError> {
        self.0.block_bytes(window)
    }
    fn window_bytes(&self, key: &PoseWindowKey, blocks: usize) -> Result<usize, VNextError> {
        self.0
            .encoded_window_bytes(key.rows(), key.hidden(), blocks)
    }
    fn put(
        &self,
        window: &PoseWindowKey,
        layer: usize,
        input: &Self::Input,
    ) -> Result<Self::Block, VNextError> {
        if &input.key != window || input.layer != layer || input.dtype != self.0 {
            return Err(invalid(
                "resident pose state belongs to another window or layer",
            ));
        }
        Ok(input.clone())
    }
    fn take(&self, _window: &PoseWindowKey, block: &Self::Block) -> Result<Self::Read, VNextError> {
        Ok(block.clone())
    }
}
