//! Compare crop=none preprocessing with a captured CLIP vision input tensor.
use anyhow::{ensure, Context, Result};
use ferrum_models::{
    clip_vision::preprocess::{preprocess_no_crop, IMAGE_SIZE},
    image_input::{ImageInputLimits, ManagedRgba8Image},
};
use ferrum_quantization::SafetensorsArchive;
use ferrum_runtime::{HostMemoryAccount, HostMemoryClass, HostMemoryClassLimits, HostMemoryLimits};
use std::{fs::File, io::Read, path::Path};

#[cfg(feature = "cuda")]
#[path = "verify_clip_vision_input/cuda.rs"]
mod cuda;

fn open_archive(path: &Path) -> Result<SafetensorsArchive> {
    let path = path.canonicalize()?;
    SafetensorsArchive::open_single_file(
        path.parent().context("missing archive directory")?,
        path.file_name()
            .and_then(|name| name.to_str())
            .context("invalid archive filename")?,
    )
    .map_err(Into::into)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    ensure!(
        (2..=3).contains(&args.len()),
        "usage: verify_clip_vision_input INPUT.png REFERENCE.safetensors [VISION_WEIGHTS.safetensors]"
    );
    let limits = ImageInputLimits::default();
    let capacity = 512 << 20;
    let host = HostMemoryAccount::new(HostMemoryLimits::new(
        capacity,
        HostMemoryClassLimits {
            input_preprocess_bytes: capacity,
            transfer_staging_bytes: 8 << 20,
            output_bytes: 16 << 20,
            weight_backing_bytes: capacity,
        },
    )?);
    let mut file = File::open(&args[0])?;
    let length = usize::try_from(file.metadata()?.len())?;
    ensure!(
        length > 0 && length <= limits.maximum_encoded_bytes(),
        "invalid PNG length"
    );
    let mut bytes = host.allocate_zeroed(HostMemoryClass::InputPreprocess, length)?;
    file.read_exact(bytes.as_mut())?;
    let image = ManagedRgba8Image::decode_png(&host, &bytes.freeze(), limits)?;
    let pixels = preprocess_no_crop(&host, &image)?;
    let archive = open_archive(Path::new(&args[1]))?;
    let reference = archive.tensor("pixel_values")?;
    ensure!(
        reference.dtype() == safetensors::Dtype::F32
            && reference.shape() == [1, 3, IMAGE_SIZE as u64, IMAGE_SIZE as u64]
            && reference.bytes().len() == pixels.len(),
        "reference pixel_values must be F32 NCHW"
    );
    #[allow(unused_mut)] // The CUDA comparison adds the encoder report.
    let mut report = serde_json::json!({"width":image.width(),"height":image.height(),
        "pixel_values":compare_f32(pixels.bytes(),reference.bytes())?});
    if let Some(path) = args.get(2) {
        #[cfg(feature = "cuda")]
        {
            let weights = open_archive(Path::new(path))?;
            report["encoder"] = cuda::compare(&host, &pixels, &weights, &archive)?;
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = path;
            anyhow::bail!("comparing vision weights requires --features cuda");
        }
    }
    println!("{report}");
    if let Some(hidden) = report.pointer("/encoder/hidden") {
        ensure!(
            hidden["cosine"].as_f64().is_some_and(|c| c >= 0.9995)
                && hidden["relative_l2"].as_f64().is_some_and(|e| e <= 0.005),
            "CLIP hidden-state comparison failed"
        );
    }
    Ok(())
}

fn compare_f32(actual: &[u8], reference: &[u8]) -> Result<serde_json::Value> {
    ensure!(
        !actual.is_empty() && actual.len() == reference.len() && actual.len() % 4 == 0,
        "incompatible F32 payloads"
    );
    let mut max_abs = 0.0_f32;
    let mut differing = 0usize;
    let mut above_float_roundoff = 0usize;
    let mut error_sq = 0.0;
    let mut reference_sq = 0.0;
    let mut actual_sq = 0.0;
    let mut dot = 0.0;
    for (actual, expected) in actual.chunks_exact(4).zip(reference.chunks_exact(4)) {
        let actual = f32::from_le_bytes(actual.try_into()?);
        let expected = f32::from_le_bytes(expected.try_into()?);
        ensure!(
            actual.is_finite() && expected.is_finite(),
            "non-finite comparison operand"
        );
        let delta = actual - expected;
        differing += usize::from(delta != 0.0);
        above_float_roundoff += usize::from(delta.abs() > 1e-5);
        max_abs = max_abs.max(delta.abs());
        error_sq += f64::from(delta).powi(2);
        reference_sq += f64::from(expected).powi(2);
        actual_sq += f64::from(actual).powi(2);
        dot += f64::from(actual) * f64::from(expected);
    }
    ensure!(
        reference_sq > 0.0 && actual_sq > 0.0,
        "zero comparison norm"
    );
    Ok(
        serde_json::json!({"elements":actual.len()/4,"differing":differing,"abs_error_above_1e_5":above_float_roundoff,
        "max_abs":max_abs,"relative_l2":(error_sq/reference_sq).sqrt(),"cosine":dot/(actual_sq*reference_sq).sqrt()}),
    )
}
