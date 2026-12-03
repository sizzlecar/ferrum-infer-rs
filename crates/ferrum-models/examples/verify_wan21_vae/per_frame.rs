//! Frame-level RGB checks and observed error in temporal changes at each
//! decoded chunk boundary, compared against the same-latent reconstruction.
use anyhow::{ensure, Context, Result};
use ferrum_quantization::SafetensorsArchive;
use safetensors::Dtype;
use serde_json::{json, Value};
use std::path::Path;

pub(super) fn scan(
    frames: usize,
    frame_len: usize,
    mut pair: impl FnMut(usize) -> (f32, f32),
) -> Result<(bool, Value)> {
    ensure!(
        frames > 0 && frame_len > 0 && frames.checked_mul(frame_len).is_some(),
        "invalid decoded clip shape"
    );
    let mut previous = vec![(0.0f32, 0.0f32); frame_len];
    let mut worst_mse = 0f64;
    let mut worst_mae = 0f64;
    let mut worst_psnr_frame = 0;
    let mut worst_mae_frame = 0;
    let mut max_interior_delta_mae = 0f64;
    let mut boundaries = vec![];
    for t in 0..frames {
        let (mut sq, mut absolute, mut change, mut reference_change, mut change_error) =
            (0f64, 0f64, 0f64, 0f64, 0f64);
        for (p, last) in previous.iter_mut().enumerate() {
            let (a, e) = pair(t * frame_len + p);
            ensure!(
                a.is_finite() && e.is_finite(),
                "nonfinite RGB at frame {t}, value {p}"
            );
            let d = f64::from(a) - f64::from(e);
            sq += d * d;
            absolute += d.abs();
            if t > 0 {
                let da = f64::from(a) - f64::from(last.0);
                let de = f64::from(e) - f64::from(last.1);
                change += da.abs();
                reference_change += de.abs();
                change_error += (da - de).abs();
            }
            *last = (a, e);
        }
        let denom = frame_len as f64;
        let (mse, mae) = (sq / denom, absolute / denom);
        if mse > worst_mse {
            worst_mse = mse;
            worst_psnr_frame = t
        }
        if mae > worst_mae {
            worst_mae = mae;
            worst_mae_frame = t
        }
        if t > 0 {
            if (t - 1) % 4 == 0 {
                boundaries.push(json!({"frame":t,"native_change_mae":change/denom,"reference_change_mae":reference_change/denom,"change_error_mae":change_error/denom}));
            } else {
                max_interior_delta_mae = max_interior_delta_mae.max(change_error / denom)
            }
        }
    }
    let passed = worst_mse <= 10f64.powf(-38. / 10.) && worst_mae <= 2. / 255.;
    Ok((
        passed,
        json!({"passed":passed,"frames":frames,"minimum_psnr_db":(worst_mse>0.).then(||-10.*worst_mse.log10()),"minimum_psnr_frame":worst_psnr_frame,"maximum_mae":worst_mae,"maximum_mae_frame":worst_mae_frame,"all_frames_exact":worst_mse==0.,"max_interior_change_error_mae":max_interior_delta_mae,"boundaries":boundaries}),
    ))
}
pub(super) fn archived(reference: &Path, native: &Path) -> Result<()> {
    fn open(p: &Path) -> Result<SafetensorsArchive> {
        let p = p.canonicalize()?;
        Ok(SafetensorsArchive::open_single_file(
            p.parent().context("archive parent")?,
            p.file_name()
                .and_then(|p| p.to_str())
                .context("archive filename")?,
        )?)
    }
    let a = open(native)?;
    let e = open(reference)?;
    let a = a.tensor("actual_decode_rgb_nthwc")?;
    let e = e.tensor("decode_rgb_nthwc")?;
    let &[1, t, h, w, 3] = e.shape() else {
        anyhow::bail!("expected [1,T,H,W,3] reference")
    };
    ensure!(
        a.shape() == e.shape() && a.dtype() == Dtype::F32 && e.dtype() == Dtype::F32,
        "RGB tensors differ in shape or dtype"
    );
    let read =
        |b: &[u8], i: usize| f32::from_le_bytes(b[4 * i..4 * i + 4].try_into().expect("F32 value"));
    let (passed, value) = scan(usize::try_from(t)?, usize::try_from(h * w * 3)?, |i| {
        (read(a.bytes(), i), read(e.bytes(), i))
    })?;
    println!("{}", serde_json::to_string_pretty(&value)?);
    ensure!(passed, "at least one RGB frame exceeds its error bound");
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn isolated_boundary_error_is_visible_even_when_clip_average_is_small() {
        let (pass, result) =
            scan(25, 2, |i| if i / 2 == 5 { (0.54, 0.5) } else { (0.5, 0.5) }).unwrap();
        assert!(!pass);
        assert_eq!(result["minimum_psnr_frame"], 5);
        assert_eq!(result["boundaries"][1]["frame"], 5);
        assert!(
            result["boundaries"][1]["change_error_mae"]
                .as_f64()
                .unwrap()
                > 0.039
        );
    }
}
