use anyhow::{ensure, Context, Result};

/// Apply Comfy's symmetric center crop and PyTorch adaptive area bins in RGB order.
pub(crate) fn centered_area_rgb(
    sw: usize,
    sh: usize,
    width: usize,
    height: usize,
    pixel: impl Fn(usize) -> [f32; 3],
    mut store: impl FnMut(usize, [f32; 3]) -> Result<()>,
) -> Result<()> {
    ensure!(
        sw > 0 && sh > 0 && width > 0 && height > 0,
        "empty area resize dimension"
    );
    let old = sw as f64 / sh as f64;
    let new = width as f64 / height as f64;
    let (left, top) = if old > new {
        (
            ((sw as f64 - sw as f64 * (new / old)) * 0.5).round_ties_even() as usize,
            0,
        )
    } else {
        (
            0,
            ((sh as f64 - sh as f64 * (old / new)) * 0.5).round_ties_even() as usize,
        )
    };
    let cw = sw
        .checked_sub(2 * left)
        .filter(|w| *w > 0)
        .context("empty center crop width")?;
    let ch = sh
        .checked_sub(2 * top)
        .filter(|h| *h > 0)
        .context("empty center crop height")?;
    // PyTorch adaptive_avg_pool2d uses floor at the start and ceil at the end.
    // Nonintegral scale factors can share edge pixels between output cells.
    for y in 0..height {
        let y0 = top + bin_start(y, ch, height);
        let y1 = top + bin_end(y, ch, height);
        for x in 0..width {
            let x0 = left + bin_start(x, cw, width);
            let x1 = left + bin_end(x, cw, width);
            let mut sum = [0f32; 3];
            for sy in y0..y1 {
                for sx in x0..x1 {
                    let color = pixel(sy * sw + sx);
                    for (s, v) in sum.iter_mut().zip(color) {
                        *s += v;
                    }
                }
            }
            // RGB uses the scalar channel tail of ATen's adaptive average pool.
            // Its per-axis divisions each round in F32.
            let kh = (y1 - y0) as f32;
            let kw = (x1 - x0) as f32;
            store(y * width + x, sum.map(|v| v / kh / kw))?;
        }
    }
    Ok(())
}
// Dimensions originate from checked image/plan storage. Widen the index
// products because a long thin image can still fit in the host byte budget.
fn bin_start(i: usize, src: usize, dst: usize) -> usize {
    ((i as u128 * src as u128) / dst as u128) as usize
}
fn bin_end(i: usize, src: usize, dst: usize) -> usize {
    (((i as u128 + 1) * src as u128).div_ceil(dst as u128)) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgb_area_pool_rounds_each_axis_division() {
        let mut result = [0.; 3];
        centered_area_rgb(
            3,
            3,
            1,
            1,
            |p| if p == 0 { [5.0 / 255.0; 3] } else { [0.; 3] },
            |_, rgb| {
                result = rgb;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(result, [((5.0_f32 / 255.0) / 3.0) / 3.0; 3]);
    }
}
