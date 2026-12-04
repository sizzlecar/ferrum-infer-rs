use super::super::vae::NeutralMotionCache;
use super::*;
use ferrum_models::wan::vae::{WanVaeDirection, WanVaeRunFailure};

use std::time::Instant;

fn record_stage(request: &RequestIdentity, stage: &'static str, start: &mut Instant) {
    let end = Instant::now();
    tracing::debug!(target: "ferrum_engine::wan_stages", request = %request.as_str(), stage,
        elapsed_us = (end - *start).as_micros() as u64, "Wan stage completed");
    *start = end;
}

fn trace_device_memory(cuda: &WanCudaComposition, request: &RequestIdentity, stage: &'static str) {
    if !tracing::enabled!(target: "ferrum_engine::wan_device_memory", tracing::Level::DEBUG) {
        return;
    }
    use ferrum_runtime::DeviceRuntime;
    match cuda.device.runtime.memory_availability() {
        Ok(Some(memory)) => tracing::debug!(target: "ferrum_engine::wan_device_memory",
            request = %request.as_str(), stage, total_bytes = memory.total_bytes,
            free_bytes = memory.free_bytes, reusable_pool_bytes = memory.reusable_pool_bytes,
            "observed Wan CUDA memory"),
        Ok(None) => {}
        Err(error) => tracing::debug!(target: "ferrum_engine::wan_device_memory",
            request = %request.as_str(), stage, %error, "Wan CUDA memory observation failed"),
    }
}

fn scope_error(host: &HostMemoryAccount, e: HostMemoryError) -> BatchError {
    if e.is_temporary_capacity() {
        BatchError::AwaitHostCapacity {
            account: host.clone(),
            pressure: e,
        }
    } else {
        BatchError::Overloaded(e.to_string())
    }
}
fn make_cache(
    cuda: &WanCudaComposition,
    policy: WanPoseCacheConfig,
) -> Result<WanDitCache, ConditioningFailure> {
    match policy {
        WanPoseCacheConfig::Off => Ok(WanDitCache::off()),
        WanPoseCacheConfig::Cpu {
            dtype,
            capacity_bytes,
            readback_layout,
        } => WanDitCache::host_with_readback_layout(cuda, dtype, capacity_bytes, readback_layout),
        WanPoseCacheConfig::Gpu {
            dtype,
            capacity_bytes,
            forward_residual,
        } => WanDitCache::device_with_residual_policy(dtype, capacity_bytes, forward_residual),
    }
}
fn init(n: u64) -> Result<ComponentInitializationConfig> {
    Ok(ComponentInitializationConfig {
        request_id: RequestIdentity::new(format!("request.wan.animate2.{n}"))?,
        run_id: RunId::new(format!("run.wan.animate2.{n}"))?,
        transaction_id: TransactionId::new(format!("transaction.wan.animate2.{n}"))?,
        static_policy: StaticInitializationPolicy::new(8 << 20, 64)?,
        executor: TensorExecutorConfig::default(),
    })
}
type Outcome = ConditioningOutcome<ContextData, Continuation>;
fn condition(
    neutral_cache: &mut NeutralMotionCache,
    cuda: &WanCudaComposition,
    assets: &WanAssets,
    limits: ImageInputLimits,
    prepared: Prepared,
    request: &VideoGenerationRequest,
    cancelled: &Arc<AtomicBool>,
    lane: &mut TensorSerialActor<Device>,
) -> Result<Outcome, BatchError> {
    if cancelled.load(Ordering::Acquire) {
        return Ok(Outcome::Cancelled);
    }
    trace_device_memory(cuda, &prepared.init.request_id, "before_conditioning");
    let motion = request.motion_control.as_ref();
    let first = prepared
        .options
        .first_pose_window(
            prepared.media.latent_layout(),
            motion.and_then(|m| m.pose_start_percent).unwrap_or(0.0),
            motion.and_then(|m| m.pose_end_percent).unwrap_or(1.0),
        )
        .map_err(invalid)?;
    let Some(first) = first else {
        return condition_inputs(
            neutral_cache,
            cuda,
            assets,
            limits,
            prepared,
            request,
            cancelled,
            lane,
            None,
        );
    };
    let cache = make_cache(cuda, prepared.options.pose_cache).map_err(fatal)?;
    let registration = cache.first_registration(first);
    let request_id = prepared.init.request_id.clone();
    let work = || {
        condition_inputs(
            neutral_cache,
            cuda,
            assets,
            limits,
            prepared,
            request,
            cancelled,
            lane,
            Some(cache),
        )
    };
    match registration {
        None => work(),
        Some(registration) => {
            registration.during_conditioning(request_id.as_str(), work, |outcome| {
                if cancelled.load(Ordering::Acquire) {
                    *outcome = Outcome::Cancelled;
                }
                match outcome {
                    Outcome::Ready(ready) => ready.continuation.cache.prepared_window_slot(),
                    Outcome::Cancelled => None,
                }
            })
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn condition_inputs(
    neutral_cache: &mut NeutralMotionCache,
    cuda: &WanCudaComposition,
    assets: &WanAssets,
    limits: ImageInputLimits,
    prepared: Prepared,
    request: &VideoGenerationRequest,
    cancelled: &Arc<AtomicBool>,
    lane: &mut TensorSerialActor<Device>,
    early_cache: Option<WanDitCache>,
) -> Result<Outcome, BatchError> {
    let Prepared {
        media,
        init,
        options,
    } = prepared;
    let host = &cuda.device.host;
    let motion = request.motion_control.as_ref();
    if cancelled.load(Ordering::Acquire) {
        return Ok(Outcome::Cancelled);
    }
    let mut stage_start = Instant::now();
    let text = match cuda.encode_text_with_storage(
        assets.text_encoder(),
        &request.parameters.prompt,
        options.umt5_weight_storage,
        &init,
        lane,
        cancelled,
    ) {
        Err(e) if cancelled.load(Ordering::Acquire) && !e.has_retirement_owner() => {
            return Ok(Outcome::Cancelled)
        }
        result => result.map_err(fatal)?,
    };
    let pose_init = ComponentInitializationConfig {
        run_id: RunId::new(format!("{}.pose", init.run_id)).map_err(invalid)?,
        transaction_id: TransactionId::new(format!("{}.pose", init.transaction_id))
            .map_err(invalid)?,
        ..init.clone()
    };
    let pose = if let Some(prompt) = motion
        .and_then(|m| m.pose_prompt.as_deref())
        .filter(|p| *p != request.parameters.prompt)
    {
        match cuda.encode_text_with_storage(
            assets.text_encoder(),
            prompt,
            options.umt5_weight_storage,
            &pose_init,
            lane,
            cancelled,
        ) {
            Err(e) if cancelled.load(Ordering::Acquire) && !e.has_retirement_owner() => {
                return Ok(Outcome::Cancelled)
            }
            result => Some(result.map_err(fatal)?),
        }
    } else {
        None
    };
    if cancelled.load(Ordering::Acquire) {
        return Ok(Outcome::Cancelled);
    }
    record_stage(&init.request_id, "umt5", &mut stage_start);
    let geometry = (media.output_spec().width, media.output_spec().height);
    let image = ferrum_models::video_input::VideoColorFrame::Rgba8(
        media.reference_image(host, limits).map_err(invalid)?,
    );
    let reference_patches = cuda.clip_image_input(&image, geometry).map_err(fatal)?;
    drop(image);
    if cancelled.load(Ordering::Acquire) {
        return Ok(Outcome::Cancelled);
    }
    let driving_frame =
        match media
            .driving()
            .with_source_color_frames(1, host, cancelled, |frames| frames.read_color(0))
        {
            Err(e) if cancelled.load(Ordering::Acquire) && clean_cancel(&e) => {
                return Ok(Outcome::Cancelled)
            }
            result => result.map_err(invalid)?,
        };
    let driving_patches = cuda
        .clip_image_input(&driving_frame, geometry)
        .map_err(fatal)?;
    drop(driving_frame);
    let Some([vision, pose_vision]) = cuda
        .encode_image_pair(
            assets.clip_vision(),
            [reference_patches, driving_patches],
            &init,
            lane,
            cancelled,
        )
        .map_err(fatal)?
    else {
        return Ok(Outcome::Cancelled);
    };
    if cancelled.load(Ordering::Acquire) {
        return Ok(Outcome::Cancelled);
    }
    record_stage(&init.request_id, "clip_with_input_decode", &mut stage_start);
    let project = WanDit::new(assets.diffusion_model().clone()).with_attention(options.attention);
    let context = project
        .prepare_context(
            cuda,
            &init,
            lane,
            WanTextInput {
                rows: text.0,
                hidden: &text.1,
            },
            &vision,
            pose.as_ref().map(|(n, h)| WanTextInput {
                rows: *n,
                hidden: h,
            }),
            Some(&pose_vision),
        )
        .map_err(fatal)?
        .with_retained_generation_context(options.retain_projected_context);
    drop((text, pose, vision, pose_vision));
    record_stage(&init.request_id, "context_projection", &mut stage_start);
    if cancelled.load(Ordering::Acquire) {
        return Ok(Outcome::Cancelled);
    }
    let vae = WanVaeCheckpoint::new(assets.vae()).map_err(invalid)?;
    let execution = cuda
        .vae_for(options, WanVaeDirection::Encode)
        .map_err(invalid)?;
    let latents = match encode_conditioning_with_actor(
        &media,
        &execution,
        &vae,
        &init,
        limits,
        cancelled,
        options.reuse_worker_for_vae_encode.then_some(lane),
        Some((neutral_cache, options)),
    ) {
        Ok(v) => v,
        Err(e) if cancelled.load(Ordering::Acquire) && clean_cancel(&e) => {
            return Ok(Outcome::Cancelled)
        }
        Err(e) => return Err(BatchError::Fatal(e.into_boxed_dyn_error())),
    };
    record_stage(
        &init.request_id,
        "vae_encode_with_input_decode",
        &mut stage_start,
    );
    let layout = media.latent_layout();
    let noise = WanStepNoise::prepare(cuda, layout.denoise()).map_err(invalid)?;
    let sampling = WanSamplingState::new(
        options.sampling,
        host,
        layout,
        request.parameters.seed,
        noise.offset_advance(),
    )
    .map_err(invalid)?;
    let cache = match early_cache {
        Some(cache) => cache,
        None => make_cache(cuda, options.pose_cache).map_err(fatal)?,
    };
    record_stage(
        &init.request_id,
        "sampling_and_pose_cache_setup",
        &mut stage_start,
    );
    let continuation = Continuation {
        id: init.request_id.clone(),
        timesteps: Default::default(),
        sampling,
        noise,
        cache,
        pose_start: motion.and_then(|m| m.pose_start_percent).unwrap_or(0.),
        pose_end: motion.and_then(|m| m.pose_end_percent).unwrap_or(1.),
        pose_strength: motion.and_then(|m| m.pose_strength).unwrap_or(1.),
        reference_strength: motion
            .and_then(|m| m.reference_image_strength)
            .unwrap_or(1.),
    };
    Ok(Outcome::Ready(ReadyVideoRequest {
        continuation,
        host: host.clone(),
        context: ContextData {
            prefetched_audio: None,
            options,
            media,
            latents,
            context,
            init,
            cancelled: cancelled.clone(),
        },
    }))
}

fn clean_cancel(error: &anyhow::Error) -> bool {
    let native = error.downcast_ref::<WanVaeRunFailure>();
    matches!(
        error.downcast_ref::<ferrum_models::video_input::VideoInputInterruption>(),
        Some(ferrum_models::video_input::VideoInputInterruption::Cancelled)
    ) && native.is_none_or(|e| e.close_error.is_none())
}

fn advance(
    cuda: &WanCudaComposition,
    stage: &mut Stage,
    lane: &mut TensorSerialActor<Device>,
    scope: &HostMemoryAccount,
    ready: &mut Ready,
) -> Result<bool, BatchError> {
    let first = ready
        .continuation
        .sampling
        .step()
        .is_some_and(|step| step.index() == 0);
    let context = &ready.context;
    if !first
        || !context.options.overlap_driving_audio_with_denoising
        || context.cancelled.load(Ordering::Acquire)
    {
        return advance_denoising(cuda, stage, lane, scope, ready);
    }
    let Some(track) = context.media.output_spec().audio else {
        tracing::debug!(target: "ferrum_engine::wan_stages", request = %context.init.request_id,
            event = "unneeded", "Wan driving audio overlap");
        return advance_denoising(cuda, stage, lane, scope, ready);
    };
    let driving = context.media.driving().clone();
    let host = ready.host.clone();
    let cancelled = context.cancelled.clone();
    let request = context.init.request_id.clone();
    let (done, audio) = super::super::audio_overlap::during_step(
        request.as_str(),
        |abandoned| {
            driving.prefetch_interleaved_audio(
                track.sample_rate,
                usize::try_from(track.sample_frames)?,
                &host,
                &cancelled,
                abandoned,
            )
        },
        || advance_denoising(cuda, stage, lane, scope, ready),
    )?;
    ready.context.prefetched_audio = audio;
    Ok(done)
}

fn advance_denoising(
    cuda: &WanCudaComposition,
    stage: &mut Stage,
    lane: &mut TensorSerialActor<Device>,
    scope: &HostMemoryAccount,
    ready: &mut Ready,
) -> Result<bool, BatchError> {
    let cont = &mut ready.continuation;
    let step = cont
        .sampling
        .step()
        .ok_or_else(|| invalid("Wan request already completed"))?;
    let context = &ready.context;
    if step.index() == 1 {
        trace_device_memory(
            cuda,
            &context.init.request_id,
            "before_second_denoising_step",
        );
    }
    let cond = context
        .latents
        .conditioning(&context.media)
        .map_err(invalid)?;
    let use_pose = context
        .options
        .sampling
        .pose_active(step, cont.pose_start, cont.pose_end);
    let denoised = {
        let mut following_windows = cont.sampling.plan().windows().skip(1);
        cont.sampling
            .predict_denoised::<ConditioningFailure>(scope, |window, latent, out| {
                if context.cancelled.load(Ordering::Acquire) {
                    return Err(ConditioningFailure::preparation(
                        "Wan DiT",
                        "cancelled at window boundary",
                    ));
                }
                let patches = cond.window_patches(scope, latent, window, use_pose)?;
                let frames: Vec<_> = window
                    .offset_conditioning_indices(NonZeroUsize::MIN)
                    .collect();
                let pose = patches.pose().map(|ncthw| WanDitPoseWindow {
                    windowed: window.is_windowed(),
                    frame_indices: &frames,
                    ncthw,
                });
                let window = WanDitWindow {
                    grid: patches.grid,
                    generation: patches.generation(),
                    pose,
                    timestep: step.timestep(),
                    pose_strength: cont.pose_strength,
                    reference_strength: cont.reference_strength,
                };
                stage.0.velocity_with_projections(
                    cuda,
                    &context.init,
                    lane,
                    &context.context,
                    window,
                    &mut cont.cache,
                    out,
                    &context.cancelled,
                    &mut cont.timesteps,
                    following_windows
                        .next()
                        .map(|w| w.offset_conditioning_indices(NonZeroUsize::MIN)),
                )?;
                Ok(())
            })
    };
    let denoised = match denoised {
        Err(e) if context.cancelled.load(Ordering::Acquire) && !e.has_retirement_owner() => {
            return Ok(false)
        }
        result => result.map_err(fatal)?,
    };
    if context.cancelled.load(Ordering::Acquire) {
        return Ok(false);
    }
    let noise = step
        .noise_state()
        .map(|state| cont.noise.draw(cuda, &context.init, lane, state))
        .transpose()
        .map_err(fatal)?;
    cont.sampling
        .advance(
            &ready.host,
            step,
            &denoised,
            noise.as_ref().map(|n| n.values()),
        )
        .map_err(invalid)?;
    let done = cont.is_complete();
    if done {
        let mut retirement_start = Instant::now();
        tracing::debug!(target: "ferrum_engine::wan_stages", request = %context.init.request_id,
            boundary = "final_lcm_complete", "Wan decode boundary");
        let drop_start = Instant::now();
        cont.timesteps = Default::default();
        tracing::debug!(target: "ferrum_engine::wan_stages", request = %context.init.request_id,
            timestep_drop_us = drop_start.elapsed().as_micros() as u64, "Wan final timestep projections retired");
        cont.cache
            .retire_with_timing(Some(&context.init.request_id))
            .map_err(fatal)?;
        record_stage(
            &context.init.request_id,
            "final_timestep_and_pose_cache_retirement",
            &mut retirement_start,
        );
    }
    Ok(done)
}
fn decode(
    cuda: &WanCudaComposition,
    assets: &WanAssets,
    ready: &mut Ready,
    cancelled: &AtomicBool,
    worker: &mut TensorSerialActor<Device>,
) -> Result<Option<RawVideoOutput>, BatchError> {
    if cancelled.load(Ordering::Acquire) {
        return Ok(None);
    }
    let mut stage_start = Instant::now();
    let request = &ready.context.init.request_id;
    tracing::debug!(target: "ferrum_engine::wan_stages", %request,
        boundary = "vae_decode_started", "Wan decode boundary");
    let media = &ready.context.media;
    let spec = media.output_spec();
    let mut rgb = ready
        .host
        .allocate_zeroed(HostMemoryClass::Output, spec.rgb_bytes().map_err(invalid)?)
        .map_err(|e| scope_error(&ready.host, e))?;
    let frame_bytes = spec.width as usize * spec.height as usize * 3;
    let vae = WanVaeCheckpoint::new(assets.vae()).map_err(invalid)?;
    let decoded = decode_output_with_actor(
        media,
        &cuda
            .vae_for(ready.context.options, WanVaeDirection::Decode)
            .map_err(invalid)?,
        &vae,
        &ready.context.init,
        ready.continuation.sampling.latent().values(),
        cancelled,
        ready
            .context
            .options
            .reuse_worker_for_vae_decode
            .then_some(worker),
        |index, frame| {
            let n = index * frame_bytes;
            rgb.as_mut()
                .get_mut(n..n + frame_bytes)
                .context("Wan decoder exceeded output extent")?
                .copy_from_slice(frame);
            if index == 0 {
                tracing::debug!(target: "ferrum_engine::wan_stages", %request,
                    boundary = "first_rgb_frame_copied", "Wan decode boundary");
            }
            Ok(())
        },
    );
    match decoded {
        Err(e) if cancelled.load(Ordering::Acquire) && clean_cancel(&e) => return Ok(None),
        Err(e) => return Err(BatchError::Fatal(e.into_boxed_dyn_error())),
        Ok(report) => {
            if let Some(first) = report.chunk_timings.first() {
                tracing::debug!(target: "ferrum_engine::wan_stages", %request,
                    latent_index = first.latent_index, input_bind_us = first.input_bind_us,
                    setup_us = first.setup_us, forward_us = first.forward_us,
                    publish_us = first.publish_us, "Wan first decoder chunk timing");
            }
        }
    }
    record_stage(
        &ready.context.init.request_id,
        "vae_decode_to_rgb",
        &mut stage_start,
    );
    let prefetched = match ready.context.prefetched_audio.take() {
        Some(slot) => {
            let bytes = slot.claim().map_err(|owner| {
                fatal(ConditioningFailure::retain(
                    "Wan driving audio",
                    "unconfirmed Host release",
                    owner,
                ))
            })?;
            let event = if bytes.is_some() { "used" } else { "withdrawn" };
            tracing::debug!(target: "ferrum_engine::wan_stages", %request, event, "Wan driving audio overlap");
            bytes.map(ManagedHostBuffer::freeze)
        }
        None => None,
    };
    if cancelled.load(Ordering::Acquire) {
        return Ok(None);
    }
    let audio = match (prefetched, spec.audio) {
        (Some(pcm), _) => Some(pcm),
        (None, None) => None,
        (None, Some(track)) => {
            let audio = usize::try_from(track.sample_frames)
                .map_err(anyhow::Error::from)
                .and_then(|samples| {
                    media.driving().prepare_interleaved_audio(
                        track.sample_rate,
                        samples,
                        &ready.host,
                        cancelled,
                    )
                });
            match audio {
                Ok(pcm) => Some(pcm),
                Err(_) if cancelled.load(Ordering::Acquire) => return Ok(None),
                Err(error) => {
                    return Err(match error.downcast::<HostMemoryError>() {
                        Ok(capacity) => scope_error(&ready.host, capacity),
                        Err(error) => invalid(error),
                    })
                }
            }
        }
    };
    record_stage(
        &ready.context.init.request_id,
        "driving_audio",
        &mut stage_start,
    );
    trace_device_memory(
        cuda,
        &ready.context.init.request_id,
        "before_output_encoding",
    );
    RawVideoOutput::new(spec, rgb.freeze(), audio, &ready.host)
        .map(Some)
        .map_err(invalid)
}
pub(super) fn build(
    assets: Arc<WanAssets>,
    cuda: Arc<WanCudaComposition>,
    codec: VideoInputCodec,
    options: WanPipelineOptions,
    profiles: WanGeometryProfiles,
) -> VideoWorkerStages<Device, Prepared, ContextData, Stage> {
    let mut sequence = 0u64;
    let image_limits = codec.config().image;
    let mut neutral_cache = NeutralMotionCache::default();
    let cond_cuda = cuda.clone();
    let cond_assets = assets.clone();
    let dit = assets.diffusion_model().clone();
    let restore_cuda = cuda.clone();
    let step_cuda = cuda.clone();
    let batch_host = cuda.device.host.clone();
    let admit_host = batch_host.clone();
    let request_host = batch_host.clone();
    VideoWorkerStages {
        maximum_batch_size: NonZeroUsize::MIN,
        references: REFERENCE_LIMITS,
        compatible: |_, _| false,
        prepare: Box::new(move |request| {
            let selected = profiles
                .for_request(options, request, &request_host)
                .map_err(invalid)?;
            let media =
                WanMediaPlan::inspect(request, &codec, &AtomicBool::new(false)).map_err(invalid)?;
            sequence = sequence
                .checked_add(1)
                .ok_or_else(|| invalid("Wan request identity exhausted"))?;
            Ok(Prepared {
                options: selected,
                init: init(sequence).map_err(invalid)?,
                media,
            })
        }),
        admit: Box::new(move |p, _| {
            let spec = p.media.output_spec();
            let backing = admit_host
                .backing_bytes(spec.rgb_bytes().map_err(invalid)?)
                .map_err(invalid)?;
            let pcm = spec.pcm_bytes().map_err(invalid)?;
            let output = if pcm > 0 {
                backing
                    .checked_add(admit_host.backing_bytes(pcm).map_err(invalid)?)
                    .ok_or_else(|| invalid("Wan output overflow"))?
            } else {
                backing
            };
            admit_host
                .check_scope_capacity(&[(HostMemoryClass::Output, output)])
                .map_err(|e| scope_error(&admit_host, e))?;
            Ok(true)
        }),
        needs_auxiliary_model: Box::new(|p| !p.options.retain_dit_between_requests),
        condition: Box::new(move |p, r, c, l| {
            condition(
                &mut neutral_cache,
                &cond_cuda,
                &cond_assets,
                image_limits,
                p,
                r,
                c,
                l,
            )
        }),
        create_stage: Box::new(move |_| {
            Ok(Stage(
                WanDit::new(dit.clone()).with_attention(options.attention),
            ))
        }),
        batch_capacity: Box::new(|_, n, _| Ok(n == 1)),
        extend_stage: Box::new(|_, _, _| Err(invalid("Wan supports one active denoising request"))),
        restore: Box::new(move |stage, request| {
            let mut start = Instant::now();
            let init = &request.context.init;
            stage.0.install(&restore_cuda, init).map_err(fatal)?;
            record_stage(&init.request_id, "dit_weight_install", &mut start);
            Ok(())
        }),
        batch_scope: Box::new(move |members, scope| {
            let [r] = members else { return Ok(false) };
            if scope.is_none() {
                *scope = Some(
                    batch_host
                        .reserve_scope(&scope_claims(r, &batch_host).map_err(invalid)?)
                        .map_err(|e| scope_error(&batch_host, e))?,
                );
            }
            Ok(true)
        }),
        preflight: Box::new(|stage, _, _, r| Ok(stage.is_resident() && r.len() == 1)),
        advance: Box::new(move |s, l, h, r| {
            let [r] = r else {
                return Err(invalid("Wan requires one active request"));
            };
            Ok(vec![advance(&step_cuda, s, l, h, r)?])
        }),
        can_retain_for_decode: Box::new(|r| {
            let retain = r.context.options.retain_dit_between_requests;
            tracing::debug!(target: "ferrum_engine::wan_stages", request = %r.context.init.request_id,
                boundary = "dit_retention_decided", retain, "Wan decode boundary");
            Ok(retain)
        }),
        decode: Box::new(move |r, c, worker| decode(&cuda, &assets, r, c, worker)),
    }
}
