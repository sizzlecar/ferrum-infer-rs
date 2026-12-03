//! Accounted host F32 storage for the NCTHW diffusion/VAE boundary.
use anyhow::{Context, Result};
use ferrum_diffusion::SpatiotemporalLatentShape;
use ferrum_runtime::{HostMemoryAccount, HostMemoryClass, ManagedHostBytes};

pub struct WanLatentBuffer {
    shape: SpatiotemporalLatentShape,
    bytes: ManagedHostBytes,
}
impl WanLatentBuffer {
    pub fn fill(
        host: &HostMemoryAccount,
        shape: SpatiotemporalLatentShape,
        write: impl FnOnce(&mut [f32]) -> Result<()>,
    ) -> Result<Self> {
        let mut storage =
            host.allocate_zeroed(HostMemoryClass::InputPreprocess, shape.byte_len::<f32>()?)?;
        let values = bytemuck::try_cast_slice_mut(storage.as_mut())
            .map_err(|_| anyhow::anyhow!("Wan F32 latent storage alignment"))?;
        write(values)?;
        Ok(Self {
            shape,
            bytes: storage.freeze(),
        })
    }
    pub fn shape(&self) -> SpatiotemporalLatentShape {
        self.shape
    }
    pub fn values(&self) -> &[f32] {
        // fill validated the complete backing alignment before freezing it.
        bytemuck::cast_slice(self.bytes.bytes())
    }
    pub fn normalize(&self, host: &HostMemoryAccount) -> Result<Self> {
        Self::fill(host, self.shape, |dst| {
            super::normalize_latent(self.shape, self.values(), dst)
        })
        .context("normalizing Wan raw posterior")
    }
    pub fn denormalize(&self, host: &HostMemoryAccount) -> Result<Self> {
        Self::fill(host, self.shape, |dst| {
            super::denormalize_latent(self.shape, self.values(), dst)
        })
        .context("denormalizing Wan diffusion latent")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrum_runtime::{HostMemoryClassLimits, HostMemoryLimits};
    #[test]
    fn accounted_posteriors_normalize_then_return_to_the_same_channel_mean() {
        let limit = 4096;
        let host = HostMemoryAccount::new(
            HostMemoryLimits::new(
                limit,
                HostMemoryClassLimits {
                    input_preprocess_bytes: limit,
                    transfer_staging_bytes: limit,
                    output_bytes: limit,
                    weight_backing_bytes: limit,
                },
            )
            .unwrap(),
        );
        let shape = SpatiotemporalLatentShape::new([1, 16, 3, 1, 2], [1, 1, 1]).unwrap();
        let raw = WanLatentBuffer::fill(&host, shape, |s| {
            for (c, run) in s.chunks_exact_mut(6).enumerate() {
                run.fill(super::super::WAN21_LATENT_MEAN[c]);
            }
            Ok(())
        })
        .unwrap();
        let diffusion = raw.normalize(&host).unwrap();
        assert_eq!(diffusion.shape(), shape);
        assert!(diffusion.values().iter().all(|&v| v == 0.));
        let decoded = diffusion.denormalize(&host).unwrap();
        assert_eq!(raw.values(), decoded.values());
        drop((raw, decoded, diffusion));
        assert_eq!(host.usage().unwrap().allocated_bytes(), 0);
    }
}
