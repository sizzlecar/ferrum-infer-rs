use anyhow::{ensure, Result};
use serde_json::{json, Value};

pub(super) struct Comparison {
    mse: f64,
    relative_l2: f64,
    mae: f64,
    max_error: f64,
    count: usize,
}
impl Comparison {
    pub fn new(actual: &[f32], reference: &[f32]) -> Result<Self> {
        ensure!(
            !actual.is_empty() && actual.len() == reference.len(),
            "comparison length differs"
        );
        let (mut squared, mut norm, mut absolute, mut maximum) = (0., 0., 0., 0f64);
        for (i, (&x, &y)) in actual.iter().zip(reference).enumerate() {
            ensure!(
                x.is_finite() && y.is_finite(),
                "nonfinite actual/reference at element {i}"
            );
            let d = f64::from(x) - f64::from(y);
            squared += d * d;
            norm += f64::from(y).powi(2);
            absolute += d.abs();
            maximum = maximum.max(d.abs());
        }
        let n = actual.len() as f64;
        Ok(Self {
            mse: squared / n,
            relative_l2: if norm > 0. {
                (squared / norm).sqrt()
            } else if squared == 0. {
                0.
            } else {
                f64::INFINITY
            },
            mae: absolute / n,
            max_error: maximum,
            count: actual.len(),
        })
    }
    pub fn encoder_pass(&self) -> bool {
        self.relative_l2 <= 0.01
    }
    pub fn decoder_pass(&self) -> bool {
        self.mse <= 10_f64.powf(-38. / 10.) && self.mae <= 2. / 255.
    }
    pub fn report(&self) -> Value {
        json!({"elements":self.count,"relative_l2":self.relative_l2,"mae":self.mae,"mse":self.mse,"max_abs":self.max_error,
            "exact":self.mse==0.,"psnr_db_peak_one":(self.mse>0.).then(||-10.*self.mse.log10())})
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checks_all_samples_and_uses_unit_rgb_peak() {
        let good = Comparison::new(&[0.5, 0.5], &[0.5, 0.5]).unwrap();
        assert!(good.encoder_pass() && good.decoder_pass());
        let tail = Comparison::new(&[1., 1., 1., 0.96], &[1.; 4]).unwrap();
        assert!(!tail.encoder_pass() && !tail.decoder_pass());
        assert!((tail.report()["psnr_db_peak_one"].as_f64().unwrap() - 33.9794).abs() < 1e-4);
        assert!(Comparison::new(&[1., f32::NAN], &[1., 1.]).is_err());
    }
}
