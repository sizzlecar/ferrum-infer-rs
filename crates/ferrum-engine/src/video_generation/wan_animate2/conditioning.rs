//! UMT5 and OpenCLIP conditioning on the pipeline's shared execution lane.
use super::cuda::WanCudaComposition;
use crate::video_generation::conditioning::{forward, with_retained_session, ConditioningFailure};
use ferrum_execution::{
    component::{CompiledTensorComponent, ComponentInitializationConfig, ComponentWeightSource},
    TensorExecutionOutput, TensorSerialActor,
};
use ferrum_kernels::backend::cuda::vnext_runtime::CudaDeviceRuntime;
use ferrum_models::{
    clip_vision::{ClipVisionCheckpoint, ClipVisionConfig, ClipVisionFamily},
    umt5_text::{Umt5WeightStorage, Umt5XxlCheckpoint},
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

fn vision_materialization(
    archive: &Arc<SafetensorsArchive>,
) -> Result<Arc<SafetensorsArchive>, ConditioningFailure> {
    Ok(archive
        .materialization_view()
        .map_err(|e| prep("CLIP weight mapping", e))?
        .map(Arc::new)
        .unwrap_or_else(|| Arc::clone(archive)))
}

fn encoder_initialization(
    init: &ComponentInitializationConfig,
    label: &str,
) -> Result<ComponentInitializationConfig, ConditioningFailure> {
    Ok(ComponentInitializationConfig {
        request_id: init.request_id.clone(),
        run_id: RunId::new(format!("{}.{}", init.run_id.as_str(), label))
            .map_err(|e| prep("Wan encoder run", e))?,
        transaction_id: TransactionId::new(format!("{}.{}", init.transaction_id.as_str(), label))
            .map_err(|e| prep("Wan encoder transaction", e))?,
        static_policy: init.static_policy.clone(),
        executor: init.executor.clone(),
    })
}

#[derive(Default)]
pub(super) struct EncoderPlans {
    // The fixed CLIP profile and one latest row count per original UMT5 layer
    // bound compiled metadata across requests. Weights retire after each use.
    clip: std::sync::Mutex<Option<CompiledEncoder>>,
    text: std::sync::Mutex<
        [Option<((u64, Umt5WeightStorage), CompiledEncoder)>;
            ferrum_models::umt5_text::Umt5LayerPlan::LAYERS],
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
        let initialization = encoder_initialization(init, label)?;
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
        self.encode_text_with_storage(
            checkpoint,
            prompt,
            Umt5WeightStorage::default(),
            init,
            lane,
            cancelled,
        )
    }

    pub(super) fn encode_text_with_storage(
        &self,
        checkpoint: &Arc<Umt5XxlCheckpoint>,
        prompt: &str,
        storage: Umt5WeightStorage,
        init: &ComponentInitializationConfig,
        lane: &mut TensorSerialActor<CudaDeviceRuntime>,
        cancelled: &AtomicBool,
    ) -> Result<(usize, ManagedHostBytes), ConditioningFailure> {
        let host = &self.device.host;
        let checkpoint = checkpoint
            .materialization_view()
            .map_err(|e| prep("UMT5 weight mapping", e))?;
        let tokens = checkpoint
            .tokenizer()
            .encode_text(prompt)
            .map_err(|e| prep("UMT5 tokenizer", e))?;
        let hidden = checkpoint.forward_layers_with_weight_storage(
            &tokens,
            host,
            storage,
            |i, plan, input| {
                if cancelled.load(Ordering::Acquire) {
                    return Err(prep("UMT5", "request cancelled"));
                }
                let source = plan
                    .weight_source(&checkpoint, host)
                    .map_err(|e| prep("UMT5 weight source", e))?;
                let key = (input.tensor().dimensions()[0], storage);
                let compiled = {
                    let mut slots = self
                        .encoder_plans
                        .text
                        .lock()
                        .map_err(|e| prep("UMT5 plan lock", e))?;
                    match &slots[i] {
                        Some((cached_key, compiled)) if *cached_key == key => compiled.clone(),
                        _ => {
                            let compiled = self
                                .compile_encoder(plan.family().clone(), plan.compile_options())?;
                            slots[i] = Some((key, compiled.clone()));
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
            },
        )?;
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
        let archive = vision_materialization(archive)?;
        let checkpoint =
            ClipVisionCheckpoint::new(&archive).map_err(|e| prep("CLIP checkpoint", e))?;
        let compiled = self.clip_plan()?;
        let source = checkpoint
            .weight_source(&self.device.host)
            .map_err(|e| prep("CLIP weights", e))?;
        let input = self.clip_image_input(image, geometry)?;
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

    /// Produces one managed patch tensor so the source frame can retire before
    /// reading the next image or installing the vision weights.
    pub fn clip_image_input(
        &self,
        image: &VideoColorFrame,
        geometry: (u32, u32),
    ) -> Result<ManagedHostTensor, ConditioningFailure> {
        ClipVisionFamily::fitted_frame_input(
            &self.device.host,
            image,
            geometry.0 as usize,
            geometry.1 as usize,
        )
        .map_err(|e| prep("CLIP input", e))
    }

    /// Execute two original image graphs on one request-local weight session.
    /// Both patch tensors and the archive are retained on native errors.
    pub fn encode_image_pair(
        &self,
        archive: &Arc<SafetensorsArchive>,
        inputs: [ManagedHostTensor; 2],
        init: &ComponentInitializationConfig,
        lane: &mut TensorSerialActor<CudaDeviceRuntime>,
        cancelled: &AtomicBool,
    ) -> Result<Option<[ManagedHostTensor; 2]>, ConditioningFailure> {
        if cancelled.load(Ordering::Acquire) {
            return Ok(None);
        }
        let initialization = encoder_initialization(init, "clip")?;
        let run = |role: &str| {
            RunId::new(format!("{}.{role}.forward", initialization.run_id))
                .map_err(|e| prep("CLIP forward", e))
        };
        let runs = [run("reference")?, run("driving")?];
        let archive = vision_materialization(archive)?;
        let checkpoint =
            ClipVisionCheckpoint::new(&archive).map_err(|e| prep("CLIP checkpoint", e))?;
        let compiled = self.clip_plan()?;
        let source = checkpoint
            .weight_source(&self.device.host)
            .map_err(|e| prep("CLIP weights", e))?;
        let result = with_retained_session(
            compiled,
            self.device.runtime.clone(),
            &self.device.host,
            initialization,
            ComponentWeightSource::Stored(&source),
            (archive.clone(), inputs.clone()),
            |session| {
                let mut outputs = [Vec::new(), Vec::new()];
                for ((run, input), output) in runs.into_iter().zip(inputs).zip(&mut outputs) {
                    if cancelled.load(Ordering::Acquire) {
                        return Ok(None);
                    }
                    *output = session.execute_on_actor(
                        lane,
                        run,
                        init.request_id.clone(),
                        vec![input],
                    )?;
                }
                Ok(Some(outputs))
            },
        )?;
        let Some([reference, driving]) = result else {
            return Ok(None);
        };
        let hidden = |outputs: Vec<TensorExecutionOutput>| {
            let [output] = outputs.as_slice() else {
                return Err(prep("CLIP output", "expected one hidden state per image"));
            };
            ClipVisionFamily::batched_output(output).map_err(|e| prep("CLIP output", e))
        };
        Ok(Some([hidden(reference)?, hidden(driving)?]))
    }
}
