//! Assemble the same iterative worker for CLI generation and HTTP jobs.
use super::{
    assets::{WanAssets, WanGeometryProfiles, WanPipelineOptions, WanPoseCacheConfig},
    cuda::WanCudaComposition,
    dit::{WanDit, WanDitCache, WanDitContext, WanDitPoseWindow, WanDitWindow, WanTextInput},
    noise::WanStepNoise,
    vae::{decode_output_with_actor, encode_conditioning_with_actor, WanVaeConditioningLatents},
    WanMediaPlan, REFERENCE_LIMITS,
};
use crate::{
    iterative_service::{BatchError, GeneratorError},
    video_generation::{
        conditioning::ConditioningFailure, worker::*, RawVideoOutput, VideoCudaRuntimeConfig,
        VideoGenerationRequest, VideoPipeline, VideoRequestPreflight,
    },
};
use anyhow::{Context, Result};
use ferrum_execution::{
    component::ComponentInitializationConfig, TensorExecutorConfig, TensorSerialActor,
};
use ferrum_kernels::backend::cuda::vnext_runtime::CudaDeviceRuntime as Device;
use ferrum_models::{
    image_input::ImageInputLimits,
    video_input::VideoInputCodec,
    wan::{
        animate2::{sampling::WanSamplingState, BLOCKS},
        vae::WanVaeCheckpoint,
    },
};
use ferrum_runtime::*;
use std::{
    num::NonZeroUsize,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

struct Prepared {
    options: WanPipelineOptions,
    init: ComponentInitializationConfig,
    media: WanMediaPlan,
}
struct ContextData {
    options: WanPipelineOptions,
    media: WanMediaPlan,
    prefetched_audio: Option<ReclaimableHostBuffer>,
    latents: WanVaeConditioningLatents,
    context: WanDitContext,
    init: ComponentInitializationConfig,
    cancelled: Arc<AtomicBool>,
}
struct Continuation {
    id: RequestIdentity,
    timesteps: super::dit::RequestTimestepProjections,
    sampling: WanSamplingState,
    noise: WanStepNoise,
    cache: WanDitCache,
    pose_start: f32,
    pose_end: f32,
    pose_strength: f32,
    reference_strength: f32,
}
impl VideoContinuation for Continuation {
    fn request(&self) -> &RequestIdentity {
        &self.id
    }
    fn remaining_evaluations(&self) -> usize {
        self.sampling.remaining_evaluations()
    }
    fn is_complete(&self) -> bool {
        self.sampling.step().is_none()
    }
}
type Ready = ReadyVideoRequest<ContextData, Continuation>;
struct Stage(WanDit);
impl VideoDenoisingStage<Device> for Stage {
    type Continuation = Continuation;
    type SuspendReceipt = ();
    fn is_resident(&self) -> bool {
        self.0.installed_layers() == BLOCKS
    }
    fn is_suspended(&self) -> bool {
        self.0.installed_layers() == 0
    }
    fn suspend(&mut self) -> Result<(), BatchError> {
        self.0.suspend().map_err(fatal)
    }
    fn release_idle_backing(&mut self) -> Result<(), BatchError> {
        Ok(())
    } // block sessions close after each fenced invocation
    fn has_batch_size(&self, n: usize) -> bool {
        n == 1
    }
    fn compatible(&self, r: Vec<&mut Continuation>) -> bool {
        r.len() == 1
    }
    fn retire_request(
        r: &mut Continuation,
        _: &mut TensorSerialActor<Device>,
    ) -> Result<(), GeneratorError> {
        r.timesteps = Default::default();
        let bytes = r.cache.resident_bytes();
        r.cache
            .retire()
            .map_err(|e| Box::new(e) as GeneratorError)?;
        tracing::debug!(target: "ferrum_engine::request_retirement", model_request = %r.id,
            retired_pose_cache_payload_bytes = bytes, remaining_evaluations = r.remaining_evaluations(),
            "Wan pose cache owners retired at the denoising boundary");
        Ok(())
    }
    fn resident_weights(&self) -> Option<&SharedComponentWeights<Device>> {
        self.0.first_weight()
    }
}
fn fatal(error: ConditioningFailure) -> BatchError {
    BatchError::Fatal(Box::new(error))
}
fn invalid(error: impl std::fmt::Display) -> BatchError {
    BatchError::InvalidInput(error.to_string())
}
fn scope_claims(r: &Ready, host: &HostMemoryAccount) -> Result<[(HostMemoryClass, usize); 1]> {
    let shape = r.continuation.sampling.latent().shape();
    let [_, _, t, h, w] = shape.ncthw_dims();
    let window = r.continuation.sampling.plan().maximum_forward_frames();
    let plane = h.checked_mul(w).context("Wan plane overflow")?;
    // predict holds a full F32 fusion, T weights and a window velocity. The
    // callback holds F32 scratch and both separately rounded 36-channel inputs.
    let extents = [
        shape.byte_len::<f32>()?,
        t * 4,
        window * plane * 16 * 4,
        window * plane * 36 * 4,
        window * plane * 36 * 2,
        (window - 1) * plane * 36 * 2,
    ];
    let mut total = 0usize;
    for size in extents.into_iter().filter(|n| *n > 0) {
        total = total
            .checked_add(host.backing_bytes(size)?)
            .context("Wan batch Host extent overflow")?;
    }
    Ok([(HostMemoryClass::InputPreprocess, total)])
}
mod stages;
pub fn open(
    assets: Arc<WanAssets>,
    config: &VideoCudaRuntimeConfig,
    options: WanPipelineOptions,
    codec: VideoInputCodec,
) -> Result<VideoPipeline, ConditioningFailure> {
    open_with_profiles(
        assets,
        config,
        options,
        WanGeometryProfiles::default(),
        codec,
    )
}

pub fn open_with_profiles(
    assets: Arc<WanAssets>,
    config: &VideoCudaRuntimeConfig,
    options: WanPipelineOptions,
    profiles: WanGeometryProfiles,
    codec: VideoInputCodec,
) -> Result<VideoPipeline, ConditioningFailure> {
    let config = profiles.cuda_config(options, config)?;
    let vae_policies: Vec<_> = profiles
        .vae_policies(options, config.workspace_bytes)
        .into_iter()
        .collect();
    let mut cuda = WanCudaComposition::with_vae_policies(
        &config,
        options.attention,
        options.convrot_output_policy,
        options.vae_spatial_attention,
        &vae_policies,
    )?;
    cuda.feed_forward_chunk_rows = options.feed_forward_chunk_rows;
    cuda.retain_projected_context = options.retain_projected_context;
    cuda.fuse_modulation_layer_norm = options.fuse_modulation_layer_norm;
    let cuda = Arc::new(cuda);
    let actor = TensorSerialActor::new(cuda.device.runtime.clone())
        .map_err(|e| ConditioningFailure::retain("Wan CUDA lane", e, cuda.clone()))?;
    let host = cuda.device.host.clone();
    let memory =
        crate::video_generation::cuda::VideoCudaRuntime::memory_probe(&cuda, |c| &c.device);
    let inspect_codec = codec.clone();
    let maximum_duration = codec.config().maximum_duration;
    let static_profiles = profiles.clone();
    let preflight_host = host.clone();
    let preflight: VideoRequestPreflight = Arc::new(move |p, motion, kinds| {
        static_profiles.preflight(options, p, motion, kinds, maximum_duration, &preflight_host)
    });
    let request_profiles = profiles.clone();
    let inspect_host = host.clone();
    let resolver = Arc::new(move |request: &VideoGenerationRequest| {
        request_profiles.for_request(options, request, &inspect_host)?;
        Ok(WanMediaPlan::inspect(request, &inspect_codec, &AtomicBool::new(false))?.output_spec())
    });
    let worker =
        IterativeVideoWorker::new(actor, stages::build(assets, cuda, codec, options, profiles));
    Ok(VideoPipeline {
        worker: Box::new(worker),
        memory,
        host,
        resolver,
        preflight,
    })
}
