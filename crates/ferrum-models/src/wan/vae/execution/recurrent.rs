use super::*;
use ferrum_execution::{tensor::TensorExecutionProfile, TensorRequestSession};

#[derive(Debug, Serialize)]
pub struct WanVaeChunkTiming {
    pub latent_index: u64,
    pub phase: WanVaePhase,
    /// Measured on the caller thread, including the native completion fence.
    pub input_bind_us: u64,
    pub setup_us: u64,
    pub forward_us: u64,
    pub publish_us: u64,
    pub history_device_bytes: usize,
    pub core: Option<TensorExecutionProfile>,
}
fn ports<R: DeviceRuntime>(
    session: &Session<R>,
    input: ManagedHostTensor,
) -> Vec<ManagedHostTensor> {
    let mut all = session.maps.clone();
    all.push(input);
    all
}

impl<R: DeviceRuntime> WanVaeExecution<'_, R> {
    pub(super) fn execute_recurrent(
        &self,
        full: &WanVaeConfig,
        weights: &WanVaeCheckpoint<'_>,
        init: &ComponentInitializationConfig,
        mut worker: Option<&mut TensorSerialActor<R>>,
        bind: &mut impl FnMut(WanVaeChunk) -> Result<ManagedHostTensor>,
        consume: &mut impl FnMut(WanVaeChunk, &TensorExecutionOutput) -> Result<()>,
    ) -> Result<WanVaeRunReport> {
        ensure!(
            full.phase == WanVaePhase::Whole,
            "stream needs a complete video geometry"
        );
        if let Some(actor) = worker.as_deref() {
            ensure!(
                actor.belongs_to_runtime(self.runtime),
                "Wan VAE actor belongs to another runtime"
            );
            ensure!(
                !actor.is_failed(),
                "Wan VAE actor failed a previous submission"
            );
        }
        let [t, _, h, w] = match full.direction {
            WanVaeDirection::Encode => full.input_dims(),
            WanVaeDirection::Decode => full.output_dims(),
        };
        let mut clock = WanVaeStream::new(full.direction, t, h, w)?;
        let mut first = None;
        let mut tail = None;
        let mut request: Option<TensorRequestSession<R>> = None;
        let mut report = WanVaeRunReport::default();
        let mut private = None;
        let result = (|| {
            while let Some(chunk) = clock.next_chunk() {
                let start = Instant::now();
                let input = bind(chunk)?;
                let bind_us = elapsed(start);
                let start = Instant::now();
                let (outputs, setup_us, forward_us, core, bytes) = if chunk.latent_index == 0 {
                    // A single-frame graph has no observable temporal history.
                    let mut config = if t == 1 { *full } else { chunk.config };
                    config.device_history = t > 1;
                    first = Some(self.install(&config, weights, init)?);
                    let head = first.as_mut().unwrap();
                    let input = ports(head, input);
                    if let Some(pending) = clock.continuation() {
                        let mut config = pending.config;
                        config.device_history = true;
                        tail = Some(self.install(&config, weights, init)?);
                        let consumer = tail.as_ref().unwrap();
                        request = Some(
                            consumer
                                .session
                                .session()
                                .begin_request_from_compiled_shape(
                                    init.run_id.clone(),
                                    init.request_id.clone(),
                                )
                                .map_err(WanVaeNativeError::new)?,
                        );
                    }
                    // Standalone execution admits its private lane after both installations.
                    let lane = match worker.as_deref_mut() {
                        Some(lane) => lane,
                        None => private.insert(
                            TensorSerialActor::new(self.runtime.clone())
                                .map_err(WanVaeNativeError::new)?,
                        ),
                    };
                    let setup = elapsed(start);
                    let forward = Instant::now();
                    let session = head.session.session_mut();
                    let out = if let Some(receiver) = &mut request {
                        session.execute_initializing_request_on_actor(
                            lane,
                            init.run_id.clone(),
                            init.request_id.clone(),
                            input,
                            receiver,
                            &head.plan.history,
                        )
                    } else {
                        session.execute_on_actor(
                            lane,
                            init.run_id.clone(),
                            init.request_id.clone(),
                            input,
                        )
                    }
                    .map_err(WanVaeNativeError::new)?;
                    (
                        out,
                        setup,
                        elapsed(forward),
                        session.take_execution_profile(),
                        head.plan.history_bytes,
                    )
                } else {
                    let tail = tail.as_ref().context("missing Wan continuation")?;
                    let input = ports(tail, input);
                    let fixed = request.as_mut().context("missing recurrent Wan request")?;
                    let setup = elapsed(start);
                    let forward = Instant::now();
                    let out = fixed
                        .execute_recurrent_on_actor(
                            worker
                                .as_deref_mut()
                                .or(private.as_mut())
                                .context("missing Wan execution lane")?,
                            input,
                            &tail.plan.history,
                        )
                        .map_err(WanVaeNativeError::new)?;
                    (
                        out,
                        setup,
                        elapsed(forward),
                        fixed.take_execution_profile(),
                        tail.plan.history_bytes,
                    )
                };
                let publication = Instant::now();
                clock.advance_device(chunk, &outputs)?;
                consume(chunk, &outputs[0])?;
                report.chunks += 1;
                report.max_retained_history_bytes = report.max_retained_history_bytes.max(bytes);
                let publish_us = elapsed(publication);
                tracing::debug!(target: "ferrum_models::wan::vae", request = %init.request_id, direction = ?full.direction,
                    phase = ?chunk.config.phase, latent_index = chunk.latent_index,
                    input_bind_us = bind_us, setup_us, forward_us, publish_us, history_device_bytes = bytes,
                    "completed Wan VAE chunk");
                report.chunk_timings.push(WanVaeChunkTiming {
                    latent_index: chunk.latent_index,
                    phase: chunk.config.phase,
                    input_bind_us: bind_us,
                    setup_us,
                    forward_us,
                    publish_us,
                    history_device_bytes: bytes,
                    core,
                });
                if let Some(head) = first.take() {
                    report.sessions.push(head.close()?);
                }
            }
            Ok(())
        })();
        // First, fixed request, then installed continuation. All three have
        // independent owners and cancellation may arrive at any callback.
        let mut errors = Vec::new();
        if let Some(session) = first.take() {
            match session.close() {
                Ok(receipt) => report.sessions.push(receipt),
                Err(e) => errors.push(e),
            }
        }
        if let Some(fixed) = request.take() {
            let retirement = if result.is_err() {
                fixed.abort_or_confirm()
            } else {
                fixed.close_or_confirm_abort()
            };
            match retirement {
                Ok(receipt) => report.continuation_close = Some(receipt),
                Err(e) => errors.push(WanVaeNativeError::new(e).into()),
            }
        }
        if let Some(session) = tail.take() {
            match session.close() {
                Ok(receipt) => report.sessions.push(receipt),
                Err(e) => errors.push(e),
            }
        }
        let close_error = match errors.len() {
            0 => None,
            1 => errors.pop(),
            _ => Some(anyhow::Error::new(WanVaeRetirementErrors(errors))),
        };
        for phase in &report.sessions {
            tracing::debug!(
                target: "ferrum_models::wan::vae",
                request = %init.request_id,
                direction = ?full.direction,
                phase = ?phase.phase,
                plan_cache_hit = phase.plan_cache_hit,
                plan_lookup_or_compile_us = phase.plan_lookup_or_compile_us,
                static_initialization_us = phase.static_initialization_us,
                close_us = phase.close_us,
                released_static_resources = phase.released_static_resources,
                "retired Wan VAE phase"
            );
        }
        retirement::finish_retired(result, report, close_error).map(|(_, report)| report)
    }
}
#[derive(Debug, thiserror::Error)]
#[error("multiple Wan recurrent owners failed to retire: {0:?}")]
pub struct WanVaeRetirementErrors(pub Vec<anyhow::Error>);
