//! Execute the Wan2.1 VAE on the caller's existing Core device and Host ledger.
use super::{
    WanVaeCheckpoint, WanVaeChunk, WanVaeConfig, WanVaeDirection, WanVaeFamily, WanVaeFrame,
    WanVaePhase, WanVaeStream,
};
use anyhow::{ensure, Context, Result};
use ferrum_execution::{
    component::{
        CompiledTensorComponent, ComponentInitializationConfig, ComponentWeightSource,
        RetainedTensorComponentSession, TensorComponentPolicy,
    },
    TensorExecutionOutput,
};
use ferrum_runtime::*;
use serde::Serialize;
use std::sync::Arc;

mod recurrent;
mod retirement;
pub use recurrent::{WanVaeChunkTiming, WanVaeRetirementErrors};
pub use retirement::{WanVaeNativeError, WanVaeRunFailure};

#[derive(Debug, Serialize)]
pub struct WanVaePlanReceipt {
    pub phase: WanVaePhase,
    pub plan_hash: PlanHash,
    pub released_static_resources: usize,
    /// Actual Core close authority for this installed phase.
    pub core: PlanRuntimeCloseReceipt,
}
#[derive(Debug, Default, Serialize)]
pub struct WanVaeRunReport {
    pub sessions: Vec<WanVaePlanReceipt>,
    pub chunks: u64,
    pub max_retained_history_bytes: usize,
    pub chunk_timings: Vec<WanVaeChunkTiming>,
}

/// The pipeline supplies a single already composed runtime, its registered
/// operation providers, and the same Host account used for media and latents.
pub struct WanVaeExecution<'a, R: DeviceRuntime> {
    pub runtime: &'a Arc<R>,
    pub registry: &'a OperationRuntimeRegistry<R>,
    pub catalog: &'a CapabilityCatalog,
    pub policy: &'a TensorComponentPolicy,
    pub materializers: &'a WeightMaterializerRegistry,
    pub host: &'a HostMemoryAccount,
}
struct Session<R: DeviceRuntime> {
    session: RetainedTensorComponentSession<R, WanVaePhase>,
    maps: Vec<ManagedHostTensor>,
    history: Vec<TensorRequestStateMapping>,
    history_bytes: usize,
}
impl<R: DeviceRuntime> WanVaeExecution<'_, R> {
    fn install(
        &self,
        c: &WanVaeConfig,
        weights: &WanVaeCheckpoint<'_>,
        init: &ComponentInitializationConfig,
    ) -> Result<Session<R>> {
        let family = TypedFamilyRegistration::new(WanVaeFamily::new()?).prepare_with_profile(
            &serde_json::to_value(c)?,
            &NumericalProfileId::new(WanVaeFamily::PROFILE_ID).map_err(anyhow::Error::msg)?,
        )?;
        let built = super::program::build(c)?;
        let mut history = Vec::with_capacity(built.cache_outputs.len());
        let mut history_bytes = 0usize;
        for (source_output, spec) in built.cache_outputs {
            let layer = source_output
                .as_str()
                .strip_prefix("value.wan.vae.cache.out.")
                .context("invalid VAE history output")?;
            let destination_state = ProgramValueId::new(format!("value.wan.vae.cache.in.{layer}"))?;
            history.push(TensorRequestStateMapping {
                source_output,
                destination_state,
                selection: TensorOutputSelection::Whole,
            });
            let bytes = ResolvedTensorSpec::new(spec.dimensions, spec.element_type, spec.layout)?
                .minimum_storage_bytes()?;
            history_bytes = history_bytes
                .checked_add(usize::try_from(bytes)?)
                .context("VAE history size overflow")?;
        }
        let compiled = CompiledTensorComponent::compile(
            family,
            self.registry,
            self.catalog,
            self.policy,
            self.materializers,
            &ProgramPlanCompileOptions::new(built.specs)?,
        )?;
        let source = weights.weight_source(c, self.host)?;
        let suffix = match c.phase {
            WanVaePhase::Whole => "whole",
            WanVaePhase::First => "first",
            WanVaePhase::Continue => "tail",
        };
        let init = ComponentInitializationConfig {
            request_id: RequestIdentity::new(format!("{}.{}", init.request_id.as_str(), suffix))?,
            run_id: RunId::new(format!("{}.{}", init.run_id.as_str(), suffix))?,
            transaction_id: TransactionId::new(format!(
                "{}.{}",
                init.transaction_id.as_str(),
                suffix
            ))?,
            static_policy: init.static_policy.clone(),
            executor: init.executor.clone(),
        };
        let maps = built
            .maps
            .into_values()
            .map(|map| map.managed(self.host))
            .collect::<Result<_, _>>()?;
        let session = compiled
            .initialize_retained_with_pool_policy(
                self.runtime.clone(),
                self.host.clone(),
                ComponentWeightSource::Stored(&source),
                init,
                c.phase,
                ferrum_execution::component::ColdPoolInitializationPolicy::OnExecutionAdmission,
            )
            .map_err(WanVaeNativeError::new)
            .with_context(|| format!("initializing Wan VAE {suffix}"))?;
        Ok(Session {
            session,
            maps,
            history,
            history_bytes,
        })
    }
    /// Execute one complete, directly compared graph. The returned primary
    /// tensor owns its managed readback after the device session is closed.
    pub fn execute_whole(
        &self,
        c: &WanVaeConfig,
        weights: &WanVaeCheckpoint<'_>,
        init: &ComponentInitializationConfig,
        input: ManagedHostTensor,
    ) -> Result<(TensorExecutionOutput, WanVaeRunReport)> {
        ensure!(
            c.phase == WanVaePhase::Whole,
            "expected a whole Wan VAE config"
        );
        let mut s = self.install(c, weights, init)?;
        let result = (|| {
            let mut out = s.forward(init, 0, input, &[])?;
            ensure!(
                out.len() == 1 && out[0].value_id().as_str() == c.output_id(),
                "unexpected whole VAE output"
            );
            Ok(out.pop().unwrap())
        })();
        let report = WanVaeRunReport {
            chunks: u64::from(result.is_ok()),
            ..Default::default()
        };
        retirement::finish(result, report, Some(s), Session::close)
    }
    /// Bind one first frame then four pixel frames (or one decoder latent)
    /// per continuation. A phase shares its installed weights across all
    /// steps. Core transfers per-layer histories into one admitted continuation request.
    pub fn execute_stream(
        &self,
        full: &WanVaeConfig,
        weights: &WanVaeCheckpoint<'_>,
        init: &ComponentInitializationConfig,
        mut bind: impl FnMut(WanVaeChunk) -> Result<ManagedHostTensor>,
        mut consume: impl FnMut(WanVaeChunk, &TensorExecutionOutput) -> Result<()>,
    ) -> Result<WanVaeRunReport> {
        ensure!(
            full.phase == WanVaePhase::Whole,
            "stream needs a complete video geometry"
        );
        self.execute_recurrent(full, weights, init, &mut bind, &mut consume)
    }
    /// Write raw posterior means, in [1,16,T,H/8,W/8] order. The frame
    /// provider receives absolute pixel-frame indices within the selected
    /// video segment and may return real RGBA or a model-domain neutral frame.
    pub fn encode_media(
        &self,
        config: &WanVaeConfig,
        weights: &WanVaeCheckpoint<'_>,
        init: &ComponentInitializationConfig,
        mut frame: impl FnMut(usize) -> Result<WanVaeFrame>,
        mu: &mut [f32],
    ) -> Result<WanVaeRunReport> {
        ensure!(
            config.direction == WanVaeDirection::Encode,
            "expected an encoder"
        );
        self.encode_chunks(
            config,
            weights,
            init,
            |chunk| {
                let first = usize::try_from(chunk.video_start)?;
                chunk
                    .config
                    .encoder_media_input(self.host, |i| frame(first + i))
            },
            mu,
        )
    }
    /// Encode model-domain inputs from an existing chunk binder, such as the
    /// motion-reference source with an optional continuation anchor.
    pub fn encode_chunks(
        &self,
        config: &WanVaeConfig,
        weights: &WanVaeCheckpoint<'_>,
        init: &ComponentInitializationConfig,
        bind: impl FnMut(WanVaeChunk) -> Result<ManagedHostTensor>,
        mu: &mut [f32],
    ) -> Result<WanVaeRunReport> {
        ensure!(
            config.direction == WanVaeDirection::Encode,
            "expected an encoder"
        );
        let layout = super::frames::LatentFrames::new(config.output_dims(), mu.len())?;
        self.execute_stream(config, weights, init, bind, |chunk, output| {
            layout.write_mean(chunk.latent_index, output, mu)
        })
    }
    /// Decode raw VAE latents and publish frames in video order as soon as
    /// their chunk completes. No full RGB clip is retained by this executor.
    pub fn decode_latents(
        &self,
        config: &WanVaeConfig,
        weights: &WanVaeCheckpoint<'_>,
        init: &ComponentInitializationConfig,
        mu: &[f32],
        mut frame: impl FnMut(usize, super::WanDecodedFrame<'_>) -> Result<()>,
    ) -> Result<WanVaeRunReport> {
        ensure!(
            config.direction == WanVaeDirection::Decode,
            "expected a decoder"
        );
        let layout = super::frames::LatentFrames::new(config.input_dims(), mu.len())?;
        self.execute_stream(
            config,
            weights,
            init,
            |chunk| layout.input_frame(self.host, chunk.latent_index, mu),
            |chunk, out| {
                let [t, _, h, w] = chunk.config.output_dims();
                let (h, w) = (usize::try_from(h)?, usize::try_from(w)?);
                let frames = out.bytes().bytes().chunks_exact(3 * h * w * 2);
                ensure!(
                    frames.len() == usize::try_from(t)? && frames.remainder().is_empty(),
                    "unexpected Wan RGB readback length"
                );
                let start = usize::try_from(chunk.video_start)?;
                for (i, b) in frames.enumerate() {
                    frame(start + i, super::WanDecodedFrame::new(b, w, h))?
                }
                Ok(())
            },
        )
    }
}
impl<R: DeviceRuntime> Session<R> {
    fn forward(
        &mut self,
        init: &ComponentInitializationConfig,
        step: u64,
        input: ManagedHostTensor,
        history: &[ManagedHostTensor],
    ) -> Result<Vec<TensorExecutionOutput>> {
        let mut inputs = self.maps.clone();
        inputs.push(input);
        inputs.extend_from_slice(history);
        self.session
            .session_mut()
            .execute(
                RunId::new(format!("{}.forward.{step}", init.run_id.as_str()))?,
                RequestIdentity::new(format!("{}.forward.{step}", init.request_id.as_str()))?,
                inputs,
            )
            .map_err(WanVaeNativeError::new)
            .with_context(|| format!("Wan VAE chunk {step}"))
    }
    fn close(self) -> Result<WanVaePlanReceipt> {
        let (phase, core) = self.session.close().map_err(WanVaeNativeError::new)?;
        Ok(WanVaePlanReceipt {
            phase,
            plan_hash: core.evidence().plan_hash().clone(),
            released_static_resources: core.released_static_resources(),
            core,
        })
    }
}
