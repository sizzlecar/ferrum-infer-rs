//! Execute the Wan2.1 VAE on the caller's existing Core device and Host ledger.
use super::{
    WanVaeCheckpoint, WanVaeChunk, WanVaeConfig, WanVaeDirection, WanVaeFamily, WanVaeFrame,
    WanVaePhase, WanVaeStream,
};
use anyhow::{ensure, Context, Result};
use ferrum_execution::{
    component::{
        CompiledTensorComponent, ComponentInitializationConfig, ComponentInitializationReceipt,
        ComponentWeightSource, RetainedTensorComponentSession, TensorComponentPolicy,
    },
    TensorExecutionOutput, TensorSerialActor,
};
use ferrum_runtime::*;
use serde::Serialize;
use std::{sync::Arc, time::Instant};

mod plans;
mod recurrent;
pub use plans::WanVaePlanCache;
mod retirement;
pub use recurrent::{WanVaeChunkTiming, WanVaeRetirementErrors};
pub use retirement::{WanVaeNativeError, WanVaeRunFailure};

fn elapsed(start: Instant) -> u64 {
    start.elapsed().as_micros().try_into().unwrap_or(u64::MAX)
}

#[derive(Debug, Serialize)]
pub struct WanVaePlanReceipt {
    pub phase: WanVaePhase,
    pub plan_hash: PlanHash,
    pub released_static_resources: usize,
    pub plan_cache_hit: bool,
    pub plan_lookup_or_compile_us: u64,
    pub static_initialization_us: u64,
    pub close_us: u64,
    /// Actual Core close authority for this installed phase.
    pub core: PlanRuntimeCloseReceipt,
}
#[derive(Debug, Default, Serialize)]
pub struct WanVaeRunReport {
    pub sessions: Vec<WanVaePlanReceipt>,
    pub chunks: u64,
    pub max_retained_history_bytes: usize,
    pub chunk_timings: Vec<WanVaeChunkTiming>,
    pub continuation_close: Option<SequenceSessionTerminalReceipt>,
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
    pub plans: &'a WanVaePlanCache<R>,
}
struct Session<R: DeviceRuntime> {
    session: RetainedTensorComponentSession<R, WanVaePhase>,
    maps: Vec<ManagedHostTensor>,
    plan: Arc<plans::Prepared<R>>,
    cache_hit: bool,
    plan_us: u64,
    static_us: u64,
}
impl<R: DeviceRuntime> WanVaeExecution<'_, R> {
    fn install(
        &self,
        c: &WanVaeConfig,
        weights: &WanVaeCheckpoint<'_>,
        init: &ComponentInitializationConfig,
    ) -> Result<Session<R>> {
        let start = Instant::now();
        let (plan, cache_hit) = self.plans.get(self, c)?;
        let plan_us = elapsed(start);
        let static_start = Instant::now();
        let trace_decode = c.direction == WanVaeDirection::Decode
            && tracing::enabled!(target: "ferrum_models::wan::vae", tracing::Level::DEBUG);
        let trace_offset_us = || {
            if trace_decode {
                elapsed(static_start)
            } else {
                0
            }
        };
        let source = weights.weight_source(c, self.host)?;
        let weight_source_us = trace_offset_us();
        let suffix = match c.phase {
            WanVaePhase::Whole => "whole",
            WanVaePhase::First => "first",
            WanVaePhase::Continue => "tail",
        };
        let phase_init = ComponentInitializationConfig {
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
        let maps_start_us = trace_offset_us();
        let maps = plan
            .maps
            .iter()
            .copied()
            .map(|map| map.managed(self.host))
            .collect::<Result<_, _>>()?;
        let session_start_us = trace_offset_us();
        let session = plan
            .compiled
            .initialize_retained_with_pool_policy(
                self.runtime.clone(),
                self.host.clone(),
                ComponentWeightSource::Stored(&source),
                phase_init,
                c.phase,
                ferrum_execution::component::ColdPoolInitializationPolicy::OnExecutionAdmission,
            )
            .map_err(WanVaeNativeError::new)
            .with_context(|| format!("initializing Wan VAE {suffix}"))?;
        let static_us = elapsed(static_start);
        if let (true, ComponentInitializationReceipt::Initialized { receipt }) =
            (trace_decode, session.session().initialization_receipt())
        {
            let session_us = static_us - session_start_us;
            tracing::debug!(
                target: "ferrum_models::wan::vae",
                request = %init.request_id,
                phase = ?c.phase,
                plan_cache_hit = cache_hit,
                weight_source_us,
                maps_us = session_start_us - maps_start_us,
                static_initialization_us = static_us,
                session_initialization_us = session_us,
                session_outside_core_static_us = session_us.saturating_sub(receipt.total_duration_us()),
                core_static_us = receipt.total_duration_us(),
                core_setup_us = receipt.setup_duration_us(),
                source_materialization_us = receipt.source_materialization_duration_us(),
                staging_copy_us = receipt.staging_copy_duration_us(),
                device_encode_us = receipt.device_encode_duration_us(),
                submission_wait_us = receipt.submission_wait_duration_us(),
                slowest_component = ?receipt.slowest_component_id(),
                slowest_materialization_us = receipt.slowest_component_materialization_duration_us(),
                uploaded_bytes = receipt.uploaded_bytes(),
                "installed Wan VAE decode phase"
            );
        }
        Ok(Session {
            session,
            maps,
            plan,
            cache_hit,
            plan_us,
            static_us,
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
        self.execute_recurrent(full, weights, init, None, &mut bind, &mut consume)
    }
    /// Write raw posterior means, in [1,16,T,H/8,W/8] order. The frame
    /// provider receives absolute pixel-frame indices within the selected
    /// video segment and may return real RGBA or a model-domain neutral frame.
    pub fn encode_media(
        &self,
        config: &WanVaeConfig,
        weights: &WanVaeCheckpoint<'_>,
        init: &ComponentInitializationConfig,
        frame: impl FnMut(usize) -> Result<WanVaeFrame>,
        mu: &mut [f32],
    ) -> Result<WanVaeRunReport> {
        self.encode_media_with_actor(config, weights, init, None, frame, mu)
    }

    /// Run this input sequence on the caller's serial lane when supplied.
    pub fn encode_media_with_actor(
        &self,
        config: &WanVaeConfig,
        weights: &WanVaeCheckpoint<'_>,
        init: &ComponentInitializationConfig,
        actor: Option<&mut TensorSerialActor<R>>,
        mut frame: impl FnMut(usize) -> Result<WanVaeFrame>,
        mu: &mut [f32],
    ) -> Result<WanVaeRunReport> {
        self.encode_chunks_with_actor(
            config,
            weights,
            init,
            actor,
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
        self.encode_chunks_with_actor(config, weights, init, None, bind, mu)
    }

    /// Encode prebound chunks with a new causal history on the supplied lane.
    pub fn encode_chunks_with_actor(
        &self,
        config: &WanVaeConfig,
        weights: &WanVaeCheckpoint<'_>,
        init: &ComponentInitializationConfig,
        actor: Option<&mut TensorSerialActor<R>>,
        mut bind: impl FnMut(WanVaeChunk) -> Result<ManagedHostTensor>,
        mu: &mut [f32],
    ) -> Result<WanVaeRunReport> {
        ensure!(
            config.direction == WanVaeDirection::Encode,
            "expected an encoder"
        );
        let layout = super::frames::LatentFrames::new(config.output_dims(), mu.len())?;
        self.execute_recurrent(
            config,
            weights,
            init,
            actor,
            &mut bind,
            &mut |chunk, output| layout.write_mean(chunk.latent_index, output, mu),
        )
    }
    /// Decode raw VAE latents and publish frames in video order as soon as
    /// their chunk completes. No full RGB clip is retained by this executor.
    pub fn decode_latents(
        &self,
        config: &WanVaeConfig,
        weights: &WanVaeCheckpoint<'_>,
        init: &ComponentInitializationConfig,
        mu: &[f32],
        frame: impl FnMut(usize, super::WanDecodedFrame<'_>) -> Result<()>,
    ) -> Result<WanVaeRunReport> {
        self.decode_latents_with_actor(config, weights, init, None, mu, frame)
    }

    /// Optionally borrow the worker's existing serial lane for all decoder chunks.
    /// Failed submissions retain the actor's original failure and retirement semantics.
    pub fn decode_latents_with_actor(
        &self,
        config: &WanVaeConfig,
        weights: &WanVaeCheckpoint<'_>,
        init: &ComponentInitializationConfig,
        actor: Option<&mut TensorSerialActor<R>>,
        mu: &[f32],
        mut frame: impl FnMut(usize, super::WanDecodedFrame<'_>) -> Result<()>,
    ) -> Result<WanVaeRunReport> {
        ensure!(
            config.direction == WanVaeDirection::Decode,
            "expected a decoder"
        );
        let layout = super::frames::LatentFrames::new(config.input_dims(), mu.len())?;
        self.execute_recurrent(
            config,
            weights,
            init,
            actor,
            &mut |chunk| layout.input_frame(self.host, chunk.latent_index, mu),
            &mut |chunk, out| {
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
        let start = Instant::now();
        let (phase, core) = self.session.close().map_err(WanVaeNativeError::new)?;
        Ok(WanVaePlanReceipt {
            phase,
            plan_cache_hit: self.cache_hit,
            plan_lookup_or_compile_us: self.plan_us,
            static_initialization_us: self.static_us,
            close_us: elapsed(start),
            plan_hash: core.evidence().plan_hash().clone(),
            released_static_resources: core.released_static_resources(),
            core,
        })
    }
}
