use super::cuda::{read, DeviceOptions, Session};
use anyhow::{ensure, Result};
use ferrum_models::wan::vae::{WanVaeCheckpoint, WanVaeConfig, WanVaeDirection, WanVaeStream};
use ferrum_runtime::HostMemoryAccount;
use serde_json::{json, Value};

pub(super) fn execute(
    full: &WanVaeConfig,
    dir: WanVaeDirection,
    checkpoint: &WanVaeCheckpoint<'_>,
    host: &HostMemoryAccount,
    raw: &[f32],
    device: &DeviceOptions,
) -> Result<(Vec<f32>, Value)> {
    let (pixels, latent) = match dir {
        WanVaeDirection::Encode => (full.input_dims(), full.output_dims()),
        WanVaeDirection::Decode => (full.output_dims(), full.input_dims()),
    };
    let [t, _, h, w] = pixels;
    let [latent_t, c, lh, lw] = latent;
    let mut clock = WanVaeStream::new(dir, t, h, w)?;
    let rgb_per_frame = usize::try_from(3 * h * w)?;
    let plane = usize::try_from(lh * lw)?;
    let latent_t = usize::try_from(latent_t)?;
    let c = usize::try_from(c)?;
    let mut actual = vec![0.; usize::try_from(full.output_dims().iter().product::<u64>())?];
    let mut sessions = Vec::new();
    let mut current: Option<Session> = None;
    let mut max_history_bytes = 0usize;
    while let Some(chunk) = clock.next_chunk() {
        if current.is_none() {
            current = Some(Session::open(&chunk.config, checkpoint, host, device)?)
        }
        let i = usize::try_from(chunk.latent_index)?;
        let start = usize::try_from(chunk.video_start)? * rgb_per_frame;
        let frames = match dir {
            WanVaeDirection::Encode => {
                let count = usize::try_from(chunk.config.input_dims()[0])? * rgb_per_frame;
                chunk
                    .config
                    .encoder_rgb_input(host, &raw[start..start + count])?
            }
            WanVaeDirection::Decode => {
                let mut single = Vec::with_capacity(c * plane);
                for ch in 0..c {
                    let p = (ch * latent_t + i) * plane;
                    single.extend_from_slice(&raw[p..p + plane]);
                }
                chunk.config.input_ncthw(host, &single)?
            }
        };
        let outputs = current.as_mut().unwrap().execute(
            chunk.latent_index,
            frames,
            clock.history_inputs(),
        )?;
        let result = read(&chunk.config, dir, &outputs)?;
        match dir {
            WanVaeDirection::Encode => {
                ensure!(result.len() == c * plane, "expected one latent frame");
                for ch in 0..c {
                    let p = (ch * latent_t + i) * plane;
                    actual[p..p + plane].copy_from_slice(&result[ch * plane..(ch + 1) * plane]);
                }
            }
            WanVaeDirection::Decode => actual[start..start + result.len()].copy_from_slice(&result),
        }
        clock.advance(chunk, &outputs)?;
        drop(outputs);
        let history = clock
            .history_inputs()
            .iter()
            .map(|v| v.bytes().len())
            .sum::<usize>();
        max_history_bytes = max_history_bytes.max(history);
        if i == 0 || clock.next_chunk().is_none() {
            sessions.push(current.take().unwrap().close()?);
        }
    }
    Ok((
        actual,
        json!({"sessions":sessions,"chunks":latent_t,"max_retained_history_bytes":max_history_bytes,"history_transfer":"managed_host_output_to_next_core_input"}),
    ))
}
