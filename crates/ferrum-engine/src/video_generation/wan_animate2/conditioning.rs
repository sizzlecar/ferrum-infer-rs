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
    umt5_text::Umt5XxlCheckpoint,
    video_input::VideoColorFrame,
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

type CompiledEncoder = Arc<CompiledTensorComponent<CudaDeviceRuntime>>;

#[derive(Default)]
pub(super) struct EncoderPlans {
    // The fixed CLIP profile and one latest row count per original UMT5 layer
    // bound compiled metadata across requests. Weights retire after each use.
    clip: std::sync::Mutex<Option<CompiledEncoder>>,
    text: std::sync::Mutex<
        [Option<(u64, CompiledEncoder)>; ferrum_models::umt5_text::Umt5LayerPlan::LAYERS],
    >,
}

impl WanCudaComposition {
    fn compile_encoder(
        &self,
        family: PreparedModelFamily,
        options: &ProgramPlanCompileOptions,
    ) -> Result<CompiledEncoder, ConditioningFailure> {
        CompiledTensorComponent::compile(
            family,
            &self.registry,
            &self.catalog,
            &self.device.policy,
            &self.device.materializers,
            options,
        )
        .map(Arc::new)
        .map_err(|e| prep("Wan encoder compilation", e))
    }
    fn clip_plan(&self) -> Result<CompiledEncoder, ConditioningFailure> {
        let mut cached = self
            .encoder_plans
            .clip
            .lock()
            .map_err(|e| prep("CLIP plan lock", e))?;
        if let Some(plan) = cached.as_ref() {
            return Ok(plan.clone());
        }
        let config = ClipVisionConfig::VitH14;
        let profile = NumericalProfileId::new(ClipVisionFamily::PROFILE_ID)
            .map_err(|e| prep("CLIP profile", e))?;
        let model = ClipVisionFamily::new().map_err(|e| prep("CLIP family", e))?;
        let config_json = serde_json::to_value(config).map_err(|e| prep("CLIP config", e))?;
        let family = TypedFamilyRegistration::new(model)
            .prepare_with_profile(&config_json, &profile)
            .map_err(|e| prep("CLIP family", e))?;
        let options = config.compile_options().map_err(|e| prep("CLIP plan", e))?;
        let compiled = self.compile_encoder(family, &options)?;
        *cached = Some(compiled.clone());
        Ok(compiled)
    }
    #[allow(clippy::too_many_arguments)]
    fn encoder_forward<P: Send + 'static>(
        &self,
        compiled: CompiledEncoder,
        source: &dyn WeightComponentSource,
        phase: P,
        input: ManagedHostTensor,
        init: &ComponentInitializationConfig,
        lane: &mut TensorSerialActor<CudaDeviceRuntime>,
        label: &str,
    ) -> Result<TensorExecutionOutput, ConditioningFailure> {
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
            compiled,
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
            let rows = input.tensor().dimensions()[0];
            let compiled = {
                let mut slots = self
                    .encoder_plans
                    .text
                    .lock()
                    .map_err(|e| prep("UMT5 plan lock", e))?;
                match &slots[i] {
                    Some((cached_rows, compiled)) if *cached_rows == rows => compiled.clone(),
                    _ => {
                        let compiled =
                            self.compile_encoder(plan.family().clone(), plan.compile_options())?;
                        slots[i] = Some((rows, compiled.clone()));
                        compiled
                    }
                }
            };
            self.encoder_forward(
                compiled,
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
        image: &VideoColorFrame,
        geometry: (u32, u32),
        init: &ComponentInitializationConfig,
        lane: &mut TensorSerialActor<CudaDeviceRuntime>,
    ) -> Result<ManagedHostTensor, ConditioningFailure> {
        let checkpoint =
            ClipVisionCheckpoint::new(archive).map_err(|e| prep("CLIP checkpoint", e))?;
        let compiled = self.clip_plan()?;
        let source = checkpoint
            .weight_source(&self.device.host)
            .map_err(|e| prep("CLIP weights", e))?;
        let input = ClipVisionFamily::fitted_frame_input(
            &self.device.host,
            image,
            geometry.0 as usize,
            geometry.1 as usize,
        )
        .map_err(|e| prep("CLIP input", e))?;
        let output = self.encoder_forward(
            compiled,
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
