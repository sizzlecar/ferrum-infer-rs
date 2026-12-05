//! Continuous per-request LCM noise from the same CUDA Philox program used by the reference gate.
use super::cuda::WanCudaComposition;
use crate::video_generation::conditioning::{forward_with_source, ConditioningFailure};
use anyhow::Result;
use ferrum_diffusion::SpatiotemporalLatentShape;
use ferrum_execution::{
    component::{CompiledTensorComponent, ComponentInitializationConfig, ComponentWeightSource},
    TensorSerialActor,
};
use ferrum_kernels::backend::cuda::{
    vnext_ops::{CudaPhiloxDeviceGeometry, CUDA_PHILOX_NORMAL_F32_NUMERICAL_PROFILE_ID},
    vnext_runtime::CudaDeviceRuntime,
};
use ferrum_models::{
    normal_noise::{NormalNoiseConfig, NormalNoiseFamily, NormalNoisePrecision},
    wan::vae::WanLatentBuffer,
};
use ferrum_runtime::*;
use std::sync::Arc;

pub struct WanStepNoise {
    compiled: Arc<CompiledTensorComponent<CudaDeviceRuntime>>,
    shape: SpatiotemporalLatentShape,
    offset_advance: u64,
}
impl WanStepNoise {
    pub fn prepare(cuda: &WanCudaComposition, shape: SpatiotemporalLatentShape) -> Result<Self> {
        let count = u64::try_from(shape.element_count())?;
        let config = NormalNoiseConfig::new_with_precision(1, 1, count, NormalNoisePrecision::F32)?;
        let profile = CUDA_PHILOX_NORMAL_F32_NUMERICAL_PROFILE_ID;
        let provider = NormalNoiseFamily::new_with_precision(NormalNoisePrecision::F32, profile)?;
        let family = TypedFamilyRegistration::new(provider).prepare_with_profile(
            &serde_json::to_value(&config)?,
            &NumericalProfileId::new(profile).map_err(anyhow::Error::msg)?,
        )?;
        let compiled = Arc::new(CompiledTensorComponent::compile(
            family,
            &cuda.registry,
            &cuda.catalog,
            &cuda.device.policy,
            &cuda.device.materializers,
            &config.compile_options()?,
        )?);
        let geometry = CudaPhiloxDeviceGeometry::query(&cuda.device.runtime)?;
        let offset_advance = geometry.launch_f32(count)?.offset_advance();
        Ok(Self {
            compiled,
            shape,
            offset_advance,
        })
    }
    pub fn offset_advance(&self) -> u64 {
        self.offset_advance
    }
    pub fn draw(
        &self,
        cuda: &WanCudaComposition,
        init: &ComponentInitializationConfig,
        lane: &mut TensorSerialActor<CudaDeviceRuntime>,
        state: PhiloxSeedOffset,
    ) -> Result<WanLatentBuffer, ConditioningFailure> {
        let host = &cuda.device.host;
        let prep = |error: VNextError| ConditioningFailure::preparation("LCM noise", error);
        let mut encoded = host
            .allocate_zeroed(HostMemoryClass::InputPreprocess, 16)
            .map_err(|e| ConditioningFailure::preparation("LCM noise input", e))?;
        encoded
            .as_mut()
            .copy_from_slice(&state.little_endian_bytes());
        let input = ManagedHostTensor::new(
            ProgramValueId::new(NormalNoiseFamily::STATE_ID).map_err(prep)?,
            NormalNoiseConfig::state_tensor().map_err(prep)?,
            encoded.freeze(),
        )
        .map_err(prep)?;
        let name = format!("{}.noise.{}", init.run_id.as_str(), state.offset());
        let run = RunId::new(&name).map_err(prep)?;
        let initialization = ComponentInitializationConfig {
            run_id: RunId::new(format!("{name}.init")).map_err(prep)?,
            transaction_id: TransactionId::new(format!(
                "{}.noise.{}",
                init.transaction_id.as_str(),
                state.offset()
            ))
            .map_err(prep)?,
            request_id: init.request_id.clone(),
            static_policy: init.static_policy.clone(),
            executor: init.executor.clone(),
        };
        let output = forward_with_source(
            self.compiled.clone(),
            cuda.device.runtime.clone(),
            host,
            lane,
            initialization,
            run,
            init.request_id.clone(),
            ComponentWeightSource::None,
            state,
            vec![input],
        )?;
        let [output] = output
            .try_into()
            .map_err(|_| ConditioningFailure::preparation("LCM noise", "expected one output"))?;
        WanLatentBuffer::from_noise_output(host, self.shape, &output).map_err(Into::into)
    }
}
