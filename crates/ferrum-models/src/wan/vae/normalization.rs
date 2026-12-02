use anyhow::Result;
use ferrum_diffusion::{
    denormalize_latent_f32_into, normalize_latent_f32_into, SingleFrameLatentShape,
    SpatiotemporalLatentShape,
};

pub const WAN21_LATENT_MEAN: [f32; 16] = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517,
    -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
];
pub const WAN21_LATENT_STD: [f32; 16] = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652, 1.5579,
    1.6382, 1.1253, 2.8251, 1.9160,
];

fn channel_runs(shape: SpatiotemporalLatentShape) -> Result<SingleFrameLatentShape> {
    let [n, c, t, h, w] = shape.ncthw_dims();
    // NCTHW stores one complete THW run per channel. Shape construction has
    // already checked the full product and every extent is nonzero.
    Ok(SingleFrameLatentShape::new(n, c, t * h, w)?)
}

/// Convert the raw VAE posterior mean to the diffusion latent, in NCTHW order.
pub fn normalize_latent(
    shape: SpatiotemporalLatentShape,
    input: &[f32],
    output: &mut [f32],
) -> Result<()> {
    Ok(normalize_latent_f32_into(
        channel_runs(shape)?,
        input,
        &WAN21_LATENT_MEAN,
        &WAN21_LATENT_STD,
        output,
    )?)
}

/// Convert an NCTHW diffusion latent to raw VAE decoder input.
pub fn denormalize_latent(
    shape: SpatiotemporalLatentShape,
    input: &[f32],
    output: &mut [f32],
) -> Result<()> {
    Ok(denormalize_latent_f32_into(
        channel_runs(shape)?,
        input,
        &WAN21_LATENT_MEAN,
        &WAN21_LATENT_STD,
        output,
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn statistics_follow_channels_across_time_and_batch() {
        let shape = SpatiotemporalLatentShape::new([2, 16, 3, 2, 1], [1; 3]).unwrap();
        let raw: Vec<_> = WAN21_LATENT_MEAN
            .iter()
            .flat_map(|&m| [m; 6])
            .cycle()
            .take(shape.element_count())
            .collect();
        let mut normalized = vec![f32::NAN; raw.len()];
        normalize_latent(shape, &raw, &mut normalized).unwrap();
        assert!(normalized.iter().all(|&x| x == 0.));
        let mut decoded = normalized.clone();
        denormalize_latent(shape, &normalized, &mut decoded).unwrap();
        assert_eq!(raw, decoded);
    }
}
