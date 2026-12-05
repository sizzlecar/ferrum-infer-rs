//! Interrupt an active continuation through each callback using original GPU
//! weights, check explicit Core close receipts and verify accounting returns.
use super::cuda::{init, Composition, DeviceOptions};
use anyhow::{ensure, Context, Result};
use ferrum_models::{
    video_input::VideoInputInterruption,
    wan::vae::{
        WanVaeCheckpoint, WanVaeConfig, WanVaeDirection, WanVaeFrame, WanVaePhase, WanVaeRunFailure,
    },
};
use ferrum_runtime::{HostMemoryAccount, HostMemoryClassLimits, HostMemoryLimits};
use serde_json::{json, Value};

pub(super) fn check(
    checkpoint: &WanVaeCheckpoint<'_>,
    device: &DeviceOptions,
    bound: usize,
) -> Result<Value> {
    let host = HostMemoryAccount::new(HostMemoryLimits::new(
        bound,
        HostMemoryClassLimits {
            input_preprocess_bytes: bound,
            output_bytes: bound,
            transfer_staging_bytes: bound,
            weight_backing_bytes: bound,
        },
    )?);
    // Three chunks keep the tail session live for the failing input callback.
    let config = WanVaeConfig::new(WanVaeDirection::Encode, 9, 32, 32)?;
    let composition = Composition::new(&[(config, WanVaeDirection::Encode)], device)?;
    let engine = composition.execution(&host);
    let initial = host.usage()?;
    let mut cases = vec![];
    for input_failure in [true, false] {
        let published = std::cell::Cell::new(0u64);
        let err = engine
            .execute_stream(
                &config,
                checkpoint,
                &init(device.timing)?,
                |chunk| {
                    ensure!(
                        chunk.latent_index == published.get(),
                        "VAE read the next chunk before publishing the current output"
                    );
                    if input_failure && chunk.latent_index == 2 {
                        return Err(VideoInputInterruption::Cancelled.into());
                    }
                    chunk
                        .config
                        .encoder_media_input(&host, |_| Ok(WanVaeFrame::Neutral))
                },
                |chunk, _| {
                    if !input_failure && chunk.latent_index == 1 {
                        return Err(VideoInputInterruption::Cancelled.into());
                    }
                    published.set(published.get() + 1);
                    Ok(())
                },
            )
            .expect_err("injected cancellation must abort the stream");
        ensure!(
            matches!(
                err.downcast_ref::<VideoInputInterruption>(),
                Some(VideoInputInterruption::Cancelled)
            ),
            "original cancellation was lost: {err:#}"
        );
        let failed = err
            .downcast_ref::<WanVaeRunFailure>()
            .context("missing Wan VAE retirement evidence")?;
        ensure!(
            failed.close_error.is_none() && failed.report.chunks == published.get(),
            "unretired callback or incorrect publication count: {err:#}"
        );
        ensure!(
            failed
                .report
                .continuation_close
                .as_ref()
                .is_some_and(|receipt| receipt.disposition()
                    == ferrum_runtime::SequenceSessionTerminalDisposition::Aborted),
            "interrupted Wan VAE continuation did not return a proven abort"
        );
        let receipts = &failed.report.sessions;
        ensure!(
            receipts.len() == 2
                && receipts[0].phase == WanVaePhase::First
                && receipts[1].phase == WanVaePhase::Continue,
            "expected first and tail Core close receipts"
        );
        ensure!(
            receipts
                .iter()
                .all(|r| r.plan_cache_hit == !cases.is_empty()),
            "cold and warm VAE compilation evidence differs from actual requests"
        );
        ensure!(
            receipts
                .iter()
                .all(|r| r.core.evidence().plan_hash() == &r.plan_hash
                    && r.core.released_static_resources() > 0),
            "incomplete Core retirement evidence"
        );
        let after = host.usage()?;
        ensure!(
            after.committed_bytes() == initial.committed_bytes()
                && after.allocated_bytes() == initial.allocated_bytes(),
            "aborted Wan VAE retained Host buffers"
        );
        cases.push(json!({"callback":if input_failure {"input"} else {"output"}, "report":failed.report, "committed_host_bytes_after":after.committed_bytes()}));
    }
    Ok(
        json!({"passed":true,"managed_host_capacity_bytes":bound,"frames":9,"width":32,"height":32,"cases":cases}),
    )
}
