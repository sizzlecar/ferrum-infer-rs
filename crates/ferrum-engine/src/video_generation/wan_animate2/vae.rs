//! The Animate-2 VAE media clock, normalized conditioning and RGB publication.
use super::{assets::WanPipelineOptions, WanMediaPlan};
use anyhow::{ensure, Context, Result};
use ferrum_diffusion::SpatiotemporalLatentShape;
use ferrum_execution::{component::ComponentInitializationConfig, TensorSerialActor};
use ferrum_models::{
    image_input::ImageInputLimits,
    video_input::VideoInputInterruption,
    wan::{
        animate2::conditioning::Animate2Conditioning,
        vae::{
            ReclaimableWanLatent, WanLatentBuffer, WanVaeCheckpoint, WanVaeConfig, WanVaeDirection,
            WanVaeExecution, WanVaeFrame, WanVaeRunReport,
        },
    },
};
use ferrum_runtime::{DeviceRuntime, HostMemoryClass, RequestIdentity, RunId, TransactionId};
use std::{
    collections::VecDeque,
    sync::atomic::{AtomicBool, Ordering},
};

/// Denoiser-domain F32 NCTHW latents. Raw posterior means are released once
/// each channel-wise Wan21 transform completes.
pub struct WanVaeConditioningLatents {
    pub reference: WanLatentBuffer,
    pub motion_reference: WanLatentBuffer,
    pub driving: WanLatentBuffer,
    known_continuation: bool,
}
impl WanVaeConditioningLatents {
    pub fn conditioning<'a>(&'a self, media: &WanMediaPlan) -> Result<Animate2Conditioning<'a>> {
        let motion = media.latent_layout().motion();
        let [n, c, _, h, w] = motion.ncthw_dims();
        ensure!(
            self.motion_reference.shape() == motion
                && self.driving.shape() == motion
                && self.reference.shape().ncthw_dims() == [n, c, 1, h, w],
            "Wan conditioning geometry differs from the media plan"
        );
        Animate2Conditioning::new(
            media.latent_layout(),
            self.reference.values(),
            self.motion_reference.values(),
            self.driving.values(),
            self.known_continuation,
        )
    }
}
fn live(cancelled: &AtomicBool) -> Result<()> {
    if cancelled.load(Ordering::Acquire) {
        return Err(VideoInputInterruption::Cancelled.into());
    }
    Ok(())
}
fn ids(base: &ComponentInitializationConfig, role: &str) -> Result<ComponentInitializationConfig> {
    Ok(ComponentInitializationConfig {
        request_id: RequestIdentity::new(format!("{}.vae.{role}", base.request_id.as_str()))?,
        run_id: RunId::new(format!("{}.vae.{role}", base.run_id.as_str()))?,
        transaction_id: TransactionId::new(format!("{}.vae.{role}", base.transaction_id.as_str()))?,
        static_policy: base.static_policy.clone(),
        executor: base.executor.clone(),
    })
}
fn video_geometry(media: &WanMediaPlan) -> Result<(u64, u64, u64)> {
    let out = media.output_spec();
    let range = media
        .driving()
        .source_span()
        .context("missing Wan source interval")?
        .effective_frames();
    ensure!(
        u64::from(range.end - range.start) == out.frames,
        "media trim differs from RGB output length"
    );
    Ok((
        u64::from(range.end),
        u64::from(out.height),
        u64::from(out.width),
    ))
}
/// Owned by one worker with one immutable checkpoint and CUDA composition.
#[derive(Default)]
pub(super) struct NeutralMotionCache {
    entries: VecDeque<(NeutralMotionKey, ReclaimableWanLatent)>,
}
#[derive(Clone, Copy, PartialEq, Eq)]
struct NeutralMotionKey {
    config: WanVaeConfig,
    shape: SpatiotemporalLatentShape,
    spatial_attention: ferrum_types::SpatialAttentionProfile,
    convolution_workspace_bytes: Option<u64>,
    reuse_worker: bool,
}
impl NeutralMotionCache {
    fn get_or_encode(
        &mut self,
        key: NeutralMotionKey,
        has_anchor: bool,
        host: &ferrum_runtime::HostMemoryAccount,
        limit: usize,
        cancelled: &AtomicBool,
        encode: impl FnOnce() -> Result<WanLatentBuffer>,
    ) -> Result<WanLatentBuffer> {
        live(cancelled)?;
        if has_anchor || limit == 0 {
            return encode();
        }
        let cached = match self.entries.iter().position(|(stored, _)| *stored == key) {
            Some(index) => self
                .entries
                .remove(index)
                .expect("matched cache entry")
                .1
                .claim()?,
            None => None,
        };
        let bytes = host.backing_bytes(key.shape.byte_len::<f32>()?)?;
        let mut remaining = limit.checked_sub(bytes).unwrap_or(limit);
        // Keep the most recently used extents first. Host pressure may already have reclaimed some.
        self.entries.retain(|(_, stored)| {
            let retained = stored.retained_bytes();
            if retained == 0 || retained > remaining {
                return false;
            }
            remaining -= retained;
            true
        });
        let hit = cached.is_some();
        let latent = match cached {
            Some(latent) => latent,
            None => encode()?,
        };
        live(cancelled)?;
        let storage = latent.reclaimable_copy(host, bytes.min(limit))?;
        let cached = storage.is_some();
        if let Some(storage) = storage {
            self.entries.push_front((key, storage));
        }
        tracing::debug!(target: "ferrum_engine::wan_stages", cache_hit = hit, cached, "Wan neutral motion-reference VAE");
        Ok(latent)
    }
}
/// Encode reference, motion-reference and driving as three separate sequences
/// whose causal histories start empty. The video reader is advanced one frame
/// at a time on the media plan's original source interval.
pub fn encode_conditioning<R: DeviceRuntime>(
    media: &WanMediaPlan,
    execution: &WanVaeExecution<'_, R>,
    weights: &WanVaeCheckpoint<'_>,
    init: &ComponentInitializationConfig,
    image_limits: ImageInputLimits,
    cancelled: &AtomicBool,
) -> Result<WanVaeConditioningLatents> {
    encode_conditioning_with_actor(
        media,
        execution,
        weights,
        init,
        image_limits,
        cancelled,
        None,
        None,
    )
}

pub(super) fn encode_conditioning_with_actor<R: DeviceRuntime>(
    media: &WanMediaPlan,
    execution: &WanVaeExecution<'_, R>,
    weights: &WanVaeCheckpoint<'_>,
    init: &ComponentInitializationConfig,
    image_limits: ImageInputLimits,
    cancelled: &AtomicBool,
    mut actor: Option<&mut TensorSerialActor<R>>,
    neutral_cache: Option<(&mut NeutralMotionCache, WanPipelineOptions)>,
) -> Result<WanVaeConditioningLatents> {
    live(cancelled)?;
    let (frames, h, w) = video_geometry(media)?;
    let full = WanVaeConfig::new(WanVaeDirection::Encode, frames, h, w)?;
    let one = WanVaeConfig::new(WanVaeDirection::Encode, 1, h, w)?;
    let shape = media.latent_layout().motion();
    let [n, c, _, lh, lw] = shape.ncthw_dims();
    let image_shape = SpatiotemporalLatentShape::new([n, c, 1, lh, lw], shape.patch_dims())?;
    let host = execution.host;
    let original = media.reference_image(host, image_limits)?;
    let reference = WanLatentBuffer::fill(host, image_shape, |mu| {
        execution.encode_media_with_actor(
            &one,
            weights,
            &ids(init, "reference")?,
            actor.as_deref_mut(),
            |_| {
                live(cancelled)?;
                Ok(WanVaeFrame::Image(original.clone()))
            },
            mu,
        )?;
        Ok(())
    })?
    .normalize(host)?;
    drop(original);
    live(cancelled)?;
    let anchor = media.continuation_image(host, image_limits)?;
    let known_continuation = anchor.is_some();
    let mut encode_motion = || {
        WanLatentBuffer::fill(host, shape, |mu| {
            execution.encode_chunks_with_actor(
                &full,
                weights,
                &ids(init, "motion")?,
                actor.as_deref_mut(),
                |chunk| {
                    live(cancelled)?;
                    media.motion_reference_chunk(
                        &chunk.config,
                        host,
                        usize::try_from(chunk.video_start)?,
                        anchor.as_ref(),
                    )
                },
                mu,
            )?;
            Ok(())
        })?
        .normalize(host)
    };
    let motion_reference = match neutral_cache {
        Some((cache, options)) => cache.get_or_encode(
            NeutralMotionKey {
                config: full,
                shape,
                spatial_attention: options.vae_spatial_attention,
                convolution_workspace_bytes: options.vae_convolution_workspace_bytes,
                reuse_worker: options.reuse_worker_for_vae_encode,
            },
            known_continuation,
            host,
            options.neutral_motion_cache_bytes,
            cancelled,
            encode_motion,
        )?,
        _ => encode_motion()?,
    };
    drop(anchor);
    live(cancelled)?;
    let driving = WanLatentBuffer::fill(host, shape, |mu| {
        media.driving().with_source_color_frames(
            usize::try_from(frames)?,
            host,
            cancelled,
            |reader| {
                execution.encode_media_with_actor(
                    &full,
                    weights,
                    &ids(init, "driving")?,
                    actor,
                    |t| {
                        live(cancelled)?;
                        Ok(reader.read_color(t)?.into())
                    },
                    mu,
                )?;
                Ok(())
            },
        )
    })?
    .normalize(host)?;
    Ok(WanVaeConditioningLatents {
        reference,
        motion_reference,
        driving,
        known_continuation,
    })
}

/// Strip one generated reference latent per channel, invert the Wan21
/// transform, then trim the optional continuation overlap on the RGB clock.
/// The callback borrows one reusable accounted RGB24 frame and owns the
/// publication policy. Video and audio both use the same source interval.
pub fn decode_output<R: DeviceRuntime>(
    media: &WanMediaPlan,
    execution: &WanVaeExecution<'_, R>,
    weights: &WanVaeCheckpoint<'_>,
    init: &ComponentInitializationConfig,
    denoised: &[f32],
    cancelled: &AtomicBool,
    emit: impl FnMut(usize, &[u8]) -> Result<()>,
) -> Result<WanVaeRunReport> {
    decode_output_with_actor(
        media, execution, weights, init, denoised, cancelled, None, emit,
    )
}

pub(super) fn decode_output_with_actor<R: DeviceRuntime>(
    media: &WanMediaPlan,
    execution: &WanVaeExecution<'_, R>,
    weights: &WanVaeCheckpoint<'_>,
    init: &ComponentInitializationConfig,
    denoised: &[f32],
    cancelled: &AtomicBool,
    actor: Option<&mut TensorSerialActor<R>>,
    mut emit: impl FnMut(usize, &[u8]) -> Result<()>,
) -> Result<WanVaeRunReport> {
    live(cancelled)?;
    let (frames, h, w) = video_geometry(media)?;
    let layout = media.latent_layout();
    let host = execution.host;
    let raw = WanLatentBuffer::fill(host, layout.motion(), |trimmed| {
        layout.trim_reference_into(denoised, trimmed)
    })?
    .denormalize(host)?;
    let range = media
        .driving()
        .source_span()
        .context("missing Wan decoded interval")?
        .effective_frames();
    let mut rgb = host.allocate_zeroed(HostMemoryClass::Output, usize::try_from(h * w * 3)?)?;
    let config = WanVaeConfig::new(WanVaeDirection::Decode, frames, h, w)?;
    let mut published = 0;
    let report = execution.decode_latents_with_actor(
        &config,
        weights,
        &ids(init, "output")?,
        actor,
        raw.values(),
        |t, frame| {
            live(cancelled)?;
            if range.contains(&u32::try_from(t)?) {
                frame.write_rgb24(rgb.as_mut())?;
                emit(published, rgb.as_mut())?;
                published += 1;
            }
            Ok(())
        },
    )?;
    ensure!(
        u64::try_from(published)? == media.output_spec().frames,
        "decoded RGB frame count differs from media plan"
    );
    Ok(report)
}

#[cfg(test)]
mod neutral_motion_tests;
