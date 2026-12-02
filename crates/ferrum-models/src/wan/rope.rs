//! Three-axis rotary frequencies in temporal, height, width token order.
use anyhow::{ensure, Result};
use ferrum_runtime::{HostMemoryAccount, HostMemoryClass, ManagedHostBytes};
use half::bf16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WanPatchGrid {
    pub frames: u32,
    pub height: u32,
    pub width: u32,
}
impl WanPatchGrid {
    pub fn rows(self) -> Result<u64> {
        ensure!(
            self.frames != 0 && self.height != 0 && self.width != 0,
            "empty Wan patch grid"
        );
        u64::from(self.frames)
            .checked_mul(u64::from(self.height))
            .and_then(|n| n.checked_mul(u64::from(self.width)))
            .ok_or_else(|| anyhow::anyhow!("Wan patch grid rows overflow"))
    }
    /// Compact cosine/sine pairs for Comfy's [44,42,42] head dimensions,
    /// theta=10000. The upstream coordinate tensor uses the model's BF16 dtype.
    pub fn frequencies(
        self,
        host: &HostMemoryAccount,
        time_offset: u32,
        width_offset: u32,
    ) -> Result<ManagedHostBytes> {
        let rows = usize::try_from(self.rows()?)?;
        let bytes = rows
            .checked_mul(64 * 2 * 4)
            .ok_or_else(|| anyhow::anyhow!("Wan rotary table size overflow"))?;
        let mut out = host.allocate_zeroed(HostMemoryClass::InputPreprocess, bytes)?;
        let mut slots = out.as_mut().chunks_exact_mut(8);
        for frame in 0..self.frames {
            for y in 0..self.height {
                for x in 0..self.width {
                    for (coord, pairs) in [
                        (u64::from(frame) + u64::from(time_offset), 22u32),
                        (u64::from(y), 21),
                        (u64::from(x) + u64::from(width_offset), 21),
                    ] {
                        let pos = f64::from(bf16::from_f32(coord as f32).to_f32());
                        for k in 0..pairs {
                            let omega = 1.0 / 10_000f64.powf(f64::from(k) / f64::from(pairs));
                            let (s, c) = (pos * omega).sin_cos();
                            let slot = slots.next().expect("checked grid length");
                            slot[..4].copy_from_slice(&(c as f32).to_le_bytes());
                            slot[4..].copy_from_slice(&(s as f32).to_le_bytes());
                        }
                    }
                }
            }
        }
        Ok(out.freeze())
    }
}
