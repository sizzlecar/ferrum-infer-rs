//! Compare full CPU initial-noise draws and static temporal windows to an
//! external ComfyUI capture. The capture samples [0,0,t,0,0] for every t.
use anyhow::{ensure, Context, Result};
use ferrum_diffusion::{temporal_context::StaticContextPlan, SpatiotemporalLatentShape};
use ferrum_models::normal_noise::cpu_mt19937::{fill_normal_noise, SCRATCH_BYTES};
use serde::{Deserialize, Serialize};
use std::{fs::File, io::BufReader, path::PathBuf};

#[derive(Deserialize)]
struct Capture {
    comfy: String,
    torch: String,
    seed: u64,
    samples: Vec<Case>,
}
#[derive(Deserialize)]
struct Case {
    shape: [usize; 5],
    length: usize,
    overlap: usize,
    output_windows: Vec<Vec<usize>>,
    pyramid: Vec<usize>,
    initial_sample: Vec<f32>,
    freenoise_source: Vec<usize>,
    freenoise_sample: Vec<f32>,
}
#[derive(Serialize)]
struct Comparison {
    shape: [usize; 5],
    length: usize,
    overlap: usize,
    windows: usize,
    samples_per_stage: usize,
    initial_max_abs: f32,
    freenoise_max_abs: f32,
    exact_remapped_elements: usize,
}

/// Torch x86 vectorized log/sincos and Ferrum's scalar platform libm may
/// round differently. Use the scalar normal profile's existing per-cell bound.
fn compare_samples(label: &str, data: &[[u8; 4]], pixels: usize, expected: &[f32]) -> Result<f32> {
    let mut max_abs = 0.0_f32;
    for (t, &reference) in expected.iter().enumerate() {
        let actual = f32::from_le_bytes(data[t * pixels]);
        let abs = (actual - reference).abs();
        ensure!(
            abs <= 1e-6 * reference.abs().max(1.0),
            "{label}[0,0,{t},0,0]: actual={actual} expected={reference} abs={abs}"
        );
        max_abs = max_abs.max(abs);
    }
    Ok(max_abs)
}

fn verify(case: &Case, seed: u64) -> Result<Comparison> {
    let shape = SpatiotemporalLatentShape::new(case.shape, [1, 1, 1])?;
    shape.byte_len::<[u8; 4]>()?;
    let [_, _, time, height, width] = case.shape;
    let pixels = height * width;
    ensure!(
        [
            case.initial_sample.len(),
            case.freenoise_sample.len(),
            case.freenoise_source.len()
        ] == [time; 3],
        "capture must contain one initial sample, output sample and source index per time slot"
    );
    ensure!(
        case.freenoise_source.iter().all(|&i| i < time),
        "source frame exceeds latent time"
    );
    let plan = StaticContextPlan::new(time, case.length, case.overlap, true, &[0], &[])?;
    ensure!(
        plan.window_count() == case.output_windows.len(),
        "window count differs"
    );
    for (i, (window, expected)) in plan.windows().zip(&case.output_windows).enumerate() {
        ensure!(
            window.output_frames().eq(expected.iter().copied()),
            "output window {i} differs"
        );
        ensure!(
            window.pyramid_weights().eq(case.pyramid.iter().copied()),
            "pyramid weights for window {i} differ"
        );
    }

    let mut before = vec![[0u8; 4]; shape.element_count()];
    fill_normal_noise(seed, before.as_flattened_mut(), &mut [0; SCRATCH_BYTES])?;
    let initial_max_abs = compare_samples("initial", &before, pixels, &case.initial_sample)?;
    let mut after = before.clone();
    plan.apply_freenoise(
        seed,
        shape,
        &mut after,
        &mut vec![0; plan.freenoise_scratch_slots()],
    )?;
    let freenoise_max_abs = compare_samples("freenoise", &after, pixels, &case.freenoise_sample)?;

    // The reference's source slots identify the expected bytes of all channels
    // and spatial positions, beyond the single captured pixel in each frame.
    let volume = time * pixels;
    for (nc, (original, transformed)) in before
        .chunks_exact(volume)
        .zip(after.chunks_exact(volume))
        .enumerate()
    {
        for (t, (&source, frame)) in case
            .freenoise_source
            .iter()
            .zip(transformed.chunks_exact(pixels))
            .enumerate()
        {
            ensure!(
                frame == &original[source * pixels..(source + 1) * pixels],
                "FreeNoise frame {t} differs from source {source} at N,C plane {nc}"
            );
        }
    }
    Ok(Comparison {
        shape: case.shape,
        length: case.length,
        overlap: case.overlap,
        windows: plan.window_count(),
        samples_per_stage: time,
        initial_max_abs,
        freenoise_max_abs,
        exact_remapped_elements: shape.element_count(),
    })
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let path = PathBuf::from(
        args.next()
            .context("usage: verify_static_context CAPTURE.json")?,
    );
    ensure!(
        args.next().is_none(),
        "usage: verify_static_context CAPTURE.json"
    );
    let capture: Capture = serde_json::from_reader(BufReader::new(File::open(&path)?))?;
    ensure!(!capture.samples.is_empty(), "capture has no samples");
    let mut cases = Vec::new();
    for case in &capture.samples {
        cases.push(verify(case, capture.seed).with_context(|| {
            format!(
                "NCTHW {:?}, window {}/{}",
                case.shape, case.length, case.overlap
            )
        })?);
    }
    let report = serde_json::json!({"comfy":capture.comfy,"torch":capture.torch,"seed":capture.seed,"cases":cases});
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
