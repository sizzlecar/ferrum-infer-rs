//! UMT5 and OpenCLIP conditioning on the pipeline's shared execution lane.
use super::cuda::WanCudaComposition;
use crate::video_generation::conditioning::{forward, ConditioningFailure};
use ferrum_execution::{
    component::{CompiledTensorComponent, ComponentInitializationConfig},
    TensorExecutionOutput, TensorSerialActor,
};
use ferrum_kernels::backend::cuda::vnext_runtime::CudaDeviceRuntime;
use ferrum_models::{
    clip_vision::{ClipVisionCheckpoint, ClipVisionConfig, ClipVisionFamily},
    image_input::ManagedRgba8Image,
    umt5_text::Umt5XxlCheckpoint,
};
use ferrum_quantization::SafetensorsArchive;
use ferrum_runtime::*;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

fn prep(stage: &'static str, error: impl std::fmt::Display) -> ConditioningFailure {
    ConditioningFailure::preparation(stage, error)
}

impl WanCudaComposition {
    #[allow(clippy::too_many_arguments)]
    fn encoder_forward<P: Send + 'static>(
        &self,
        family: PreparedModelFamily,
        options: &ProgramPlanCompileOptions,
        source: &dyn WeightComponentSource,
        phase: P,
        input: ManagedHostTensor,
        init: &ComponentInitializationConfig,
        lane: &mut TensorSerialActor<CudaDeviceRuntime>,
        label: &str,
    ) -> Result<TensorExecutionOutput, ConditioningFailure> {
        let compiled = CompiledTensorComponent::compile(
            family,
            &self.registry,
            &self.catalog,
            &self.device.policy,
            &self.device.materializers,
            options,
        )
        .map_err(|e| prep("Wan encoder compilation", e))?;
        let initialization = ComponentInitializationConfig {
            request_id: init.request_id.clone(),
            run_id: RunId::new(format!("{}.{}", init.run_id.as_str(), label))
                .map_err(|e| prep("Wan encoder run", e))?,
            transaction_id: TransactionId::new(format!(
                "{}.{}",
                init.transaction_id.as_str(),
                label
            ))
            .map_err(|e| prep("Wan encoder transaction", e))?,
            static_policy: init.static_policy.clone(),
            executor: init.executor.clone(),
        };
        let run = RunId::new(format!("{}.forward", initialization.run_id.as_str()))
            .map_err(|e| prep("Wan encoder forward", e))?;
        let outputs = forward(
            Arc::new(compiled),
            self.device.runtime.clone(),
            &self.device.host,
            lane,
            initialization,
            run,
            init.request_id.clone(),
            source,
            phase,
            vec![input],
        )?;
        let [output] = outputs
            .try_into()
            .map_err(|_| prep("Wan encoder output", "expected one output"))?;
        Ok(output)
    }

    pub fn encode_text(
        &self,
        checkpoint: &Arc<Umt5XxlCheckpoint>,
        prompt: &str,
        init: &ComponentInitializationConfig,
        lane: &mut TensorSerialActor<CudaDeviceRuntime>,
        cancelled: &AtomicBool,
    ) -> Result<(usize, ManagedHostBytes), ConditioningFailure> {
        let host = &self.device.host;
        let tokens = checkpoint
            .tokenizer()
            .encode_text(prompt)
            .map_err(|e| prep("UMT5 tokenizer", e))?;
        let hidden = checkpoint.forward_layers(&tokens, host, |i, plan, input| {
            if cancelled.load(Ordering::Acquire) {
                return Err(prep("UMT5", "request cancelled"));
            }
            let source = plan
                .weight_source(checkpoint, host)
                .map_err(|e| prep("UMT5 weight source", e))?;
            self.encoder_forward(
                plan.family().clone(),
                plan.compile_options(),
                &source,
                checkpoint.clone(),
                input,
                init,
                lane,
                &format!("umt5.{i}"),
            )
        })?;
        Ok((tokens.token_ids.len(), hidden))
    }

    pub fn encode_image(
        &self,
        archive: &Arc<SafetensorsArchive>,
        image: &ManagedRgba8Image,
        init: &ComponentInitializationConfig,
        lane: &mut TensorSerialActor<CudaDeviceRuntime>,
    ) -> Result<ManagedHostTensor, ConditioningFailure> {
        let checkpoint =
            ClipVisionCheckpoint::new(archive).map_err(|e| prep("CLIP checkpoint", e))?;
        let config = ClipVisionConfig::VitH14;
        let profile = NumericalProfileId::new(ClipVisionFamily::PROFILE_ID)
            .map_err(|e| prep("CLIP profile", e))?;
        let model = ClipVisionFamily::new().map_err(|e| prep("CLIP family", e))?;
        let config_json = serde_json::to_value(config).map_err(|e| prep("CLIP config", e))?;
        let family = TypedFamilyRegistration::new(model)
            .prepare_with_profile(&config_json, &profile)
            .map_err(|e| prep("CLIP family", e))?;
        let options = config.compile_options().map_err(|e| prep("CLIP plan", e))?;
        let source = checkpoint
            .weight_source(&self.device.host)
            .map_err(|e| prep("CLIP weights", e))?;
        let input = ClipVisionFamily::image_input(&self.device.host, image)
            .map_err(|e| prep("CLIP input", e))?;
        let output = self.encoder_forward(
            family,
            &options,
            &source,
            archive.clone(),
            input,
            init,
            lane,
            "clip",
        )?;
        ClipVisionFamily::batched_output(&output).map_err(|e| prep("CLIP output", e))
    }
}
