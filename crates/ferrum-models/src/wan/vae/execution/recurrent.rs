use super::*;
use ferrum_execution::{tensor::TensorExecutionProfile, TensorRequestSession, TensorSerialActor};
use std::time::Instant;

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
fn elapsed(start: Instant) -> u64 {
    start.elapsed().as_micros().try_into().unwrap_or(u64::MAX)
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
        bind: &mut impl FnMut(WanVaeChunk) -> Result<ManagedHostTensor>,
        consume: &mut impl FnMut(WanVaeChunk, &TensorExecutionOutput) -> Result<()>,
    ) -> Result<WanVaeRunReport> {
        let [t, _, h, w] = match full.direction {
            WanVaeDirection::Encode => full.input_dims(),
            WanVaeDirection::Decode => full.output_dims(),
        };
        let mut clock = WanVaeStream::new(full.direction, t, h, w)?;
        let mut first = None;
        let mut tail = None;
        let mut request: Option<TensorRequestSession<R>> = None;
        let mut report = WanVaeRunReport::default();
        let mut actor = None;
        let result = (|| {
            let mut buffered = None;
            while let Some(chunk) = clock.next_chunk() {
                let start = Instant::now();
                let (input, bind_us) = match buffered.take() {
                    Some(bound) => bound,
                    None => (bind(chunk)?, elapsed(start)),
                };
                let start = Instant::now();
                let (outputs, setup_us, forward_us, core, bytes) = if chunk.latent_index == 0 {
                    // A single-frame graph has no observable temporal history.
                    let config = if t == 1 { full } else { &chunk.config };
                    first = Some(self.install(config, weights, init)?);
                    let head = first.as_mut().unwrap();
                    let input = ports(head, input);
                    let mut lookahead_us = 0;
                    if let Some(pending) = clock.continuation() {
                        let mut config = pending.config;
                        config.device_history = true;
                        tail = Some(self.install(&config, weights, init)?);
                        let consumer = tail.as_ref().unwrap();
                        let reading = Instant::now();
                        let next_input = bind(pending)?;
                        let reading_us = elapsed(reading);
                        lookahead_us = reading_us;
                        request = Some(
                            consumer
                                .session
                                .session()
                                .begin_request(
                                    init.run_id.clone(),
                                    init.request_id.clone(),
                                    ports(consumer, next_input.clone()),
                                )
                                .map_err(WanVaeNativeError::new)?,
                        );
                        buffered = Some((next_input, reading_us));
                    }
                    // Both static installations finish before the execution lane is retained.
                    let lane = actor.insert(
                        TensorSerialActor::new(self.runtime.clone())
                            .map_err(WanVaeNativeError::new)?,
                    );
                    let setup = elapsed(start).saturating_sub(lookahead_us);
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
                            actor.as_mut().context("missing Wan execution lane")?,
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
            match fixed.close_or_confirm_abort() {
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
        retirement::finish_retired(result, report, close_error).map(|(_, report)| report)
    }
}
#[derive(Debug, thiserror::Error)]
#[error("multiple Wan recurrent owners failed to retire: {0:?}")]
pub struct WanVaeRetirementErrors(pub Vec<anyhow::Error>);
