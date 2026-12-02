//! Compare crop=none preprocessing with a captured CLIP vision input tensor.
use anyhow::{ensure, Context, Result};
use ferrum_models::{
    clip_vision::preprocess::{preprocess_no_crop, IMAGE_SIZE},
    image_input::{ImageInputLimits, ManagedRgba8Image},
};
use ferrum_quantization::SafetensorsArchive;
use ferrum_runtime::{HostMemoryAccount, HostMemoryClass, HostMemoryClassLimits, HostMemoryLimits};
use std::{fs::File, io::Read, path::PathBuf};

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    ensure!(
        args.len() == 2,
        "usage: verify_clip_vision_input INPUT.png REFERENCE.safetensors"
    );
    let limits = ImageInputLimits::default();
    let capacity = 256 << 20;
    let host = HostMemoryAccount::new(HostMemoryLimits::new(
        capacity,
        HostMemoryClassLimits {
            input_preprocess_bytes: capacity,
            transfer_staging_bytes: 0,
            output_bytes: 0,
            weight_backing_bytes: 0,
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
    let path = PathBuf::from(&args[1]).canonicalize()?;
    let archive = SafetensorsArchive::open_single_file(
        path.parent().context("missing reference directory")?,
        path.file_name()
            .and_then(|name| name.to_str())
            .context("invalid reference filename")?,
    )?;
    let reference = archive.tensor("pixel_values")?;
    ensure!(
        reference.dtype() == safetensors::Dtype::F32
            && reference.shape() == [1, 3, IMAGE_SIZE as u64, IMAGE_SIZE as u64]
            && reference.bytes().len() == pixels.len(),
        "reference pixel_values must be F32 NCHW"
    );
    let mut max_abs = 0.0_f32;
    let mut differing = 0usize;
    let mut above_float_roundoff = 0usize;
    let mut error_sq = 0.0;
    let mut reference_sq = 0.0;
    for (actual, expected) in pixels
        .bytes()
        .chunks_exact(4)
        .zip(reference.bytes().chunks_exact(4))
    {
        let actual = f32::from_le_bytes(actual.try_into()?);
        let expected = f32::from_le_bytes(expected.try_into()?);
        ensure!(
            actual.is_finite() && expected.is_finite(),
            "non-finite normalized pixel"
        );
        let delta = actual - expected;
        differing += usize::from(delta != 0.0);
        above_float_roundoff += usize::from(delta.abs() > 1e-5);
        max_abs = max_abs.max(delta.abs());
        error_sq += f64::from(delta).powi(2);
        reference_sq += f64::from(expected).powi(2);
    }
    println!(
        "{}",
        serde_json::json!({"width":image.width(),"height":image.height(),"elements":pixels.len()/4,
        "differing":differing,"abs_error_above_1e_5":above_float_roundoff,"max_abs":max_abs,"relative_l2":(error_sq/reference_sq).sqrt()})
    );
    Ok(())
}
