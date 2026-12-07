//! Sample original frames into a bounded planar RGB tensor for the vision processor.
use anyhow::{ensure, Context, Result};
use ferrum_models::{
    image_input::ImageInputLimits,
    qwen3_vl_vision::Qwen3VLVisionVideoPlan,
    video_input::{VideoInputCodec, VideoInputCodecConfig},
    vnext::qwen4::Qwen4VisionSource,
};
use ferrum_runtime::*;
use std::{path::PathBuf, sync::atomic::AtomicBool, time::Duration};

fn tool(name: &str) -> Result<PathBuf> {
    let path =
        std::env::var_os("PATH").context("FFmpeg tools require an executable search path")?;
    let executable = format!("{name}{}", std::env::consts::EXE_SUFFIX);
    std::env::split_paths(&path)
        .map(|dir| dir.join(&executable))
        .find(|path| path.is_absolute() && path.is_file())
        .with_context(|| format!("video input requires {name} on PATH"))
}

pub(super) fn decode(
    source: &Qwen4VisionSource,
    host: &HostMemoryAccount,
    encoded: &[u8],
) -> Result<(Qwen3VLVisionVideoPlan, ManagedHostTensor, Vec<f64>)> {
    let limits = ImageInputLimits::default();
    ensure!(
        !encoded.is_empty() && encoded.len() <= limits.maximum_encoded_bytes(),
        "encoded video exceeds capacity"
    );
    let codec = VideoInputCodec::new(VideoInputCodecConfig {
        ffmpeg: tool("ffmpeg")?,
        ffprobe: tool("ffprobe")?,
        staging_directory: std::env::temp_dir(),
        threads: 2,
        timeout: Duration::from_secs(120),
        maximum_duration: Duration::from_secs(300),
        maximum_source_duration: Duration::from_secs(300),
        maximum_encoded_bytes: limits.maximum_encoded_bytes(),
        maximum_metadata_bytes: 64 << 10,
        maximum_stderr_bytes: 16 << 10,
        maximum_source_frames: 8192,
        image: limits,
    })?;
    let cancelled = AtomicBool::new(false);
    let mut input = host.allocate_zeroed(HostMemoryClass::InputPreprocess, encoded.len())?;
    input.as_mut().copy_from_slice(encoded);
    let clip = codec.inspect_complete(input.freeze(), &cancelled)?;
    let geometry = clip.geometry();
    let fps = f64::from(geometry.frame_rate_numerator) / f64::from(geometry.frame_rate_denominator);
    let (plan, sampled, timestamps) =
        source.video_plan(geometry.width, geometry.height, geometry.frames, fps)?;
    let plane = (geometry.width as usize)
        .checked_mul(geometry.height as usize)
        .context("video frame extent overflows")?;
    let channels = plane
        .checked_mul(sampled.len())
        .context("video sample extent overflows")?;
    let mut rgb = host.allocate_zeroed(
        HostMemoryClass::InputPreprocess,
        channels
            .checked_mul(3)
            .context("video RGB extent overflows")?,
    )?;
    clip.with_frames(geometry.frames, host, &cancelled, |reader| {
        for (t, &index) in sampled.iter().enumerate() {
            let frame = reader.read(index)?;
            for (i, pixel) in frame.bytes().bytes().chunks_exact(4).enumerate() {
                let offset = t * plane + i;
                for c in 0..3 {
                    rgb.as_mut()[c * channels + offset] = pixel[c];
                }
            }
        }
        Ok(())
    })?;
    let tensor = ManagedHostTensor::new(
        ProgramValueId::new("value.video.rgb")?,
        ResolvedTensorSpec::new(
            vec![
                1,
                3,
                sampled.len() as u64,
                u64::from(geometry.height),
                u64::from(geometry.width),
            ],
            ElementType::U8,
            ResolvedTensorLayout::Contiguous,
        )?,
        rgb.freeze(),
    )?;
    let patches = plan.managed_patches(host, &tensor)?;
    Ok((plan, patches, timestamps))
}
