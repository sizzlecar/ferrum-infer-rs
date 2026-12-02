use super::*;
use crate::wan::animate2::WanAnimate2Checkpoint;
use anyhow::{ensure, Result};
use half::bf16;

impl WanBlockPlan {
    /// Assemble the ordinary single-sample current/cached block-entrance ports.
    /// The archive modulation is combined with the upstream time projection
    /// in BF16, including the small-shape addcmul factor's BF16 rounding.
    pub fn pose_inputs(
        &self,
        checkpoint: &WanAnimate2Checkpoint,
        host: &HostMemoryAccount,
        x: ManagedHostBytes,
        time_projection: &[bf16],
    ) -> Result<Vec<ManagedHostTensor>> {
        let grid = self.config.grid;
        let rows = grid.rows()?;
        ensure!(
            host.owns(&x),
            "Wan pose input belongs to a different host account"
        );
        let modulation = checkpoint
            .weight_source()
            .archive()
            .tensor(&format!("blocks.{}.modulation", self.config.layer))?;
        ensure!(
            time_projection.len() == 6 * WIDTH as usize,
            "Wan time projection requires six full-width vectors"
        );
        let mut table =
            host.allocate_zeroed(HostMemoryClass::InputPreprocess, modulation.bytes().len())?;
        for (i, ((raw, t), target)) in modulation
            .bytes()
            .chunks_exact(2)
            .zip(time_projection)
            .zip(table.as_mut().chunks_exact_mut(2))
            .enumerate()
        {
            let m = bf16::from_le_bytes(raw.try_into()?).to_f32();
            let mut value = bf16::from_f32(m + t.to_f32());
            if matches!(i / WIDTH as usize, 1 | 4) {
                value = bf16::from_f32(1.0 + value.to_f32());
            }
            target.copy_from_slice(&value.to_le_bytes());
        }
        let f = grid.frequencies(host, 1, grid.width)?;
        let mut ones =
            host.allocate_zeroed(HostMemoryClass::InputPreprocess, WIDTH as usize * 2)?;
        for pair in ones.as_mut().chunks_exact_mut(2) {
            pair.copy_from_slice(&bf16::ONE.to_le_bytes())
        }
        let zeros = host
            .allocate_zeroed(HostMemoryClass::InputPreprocess, WIDTH as usize * 2)?
            .freeze();
        let mut ports = Vec::new();
        for (id, dims, ty, bytes) in [
            (X, vec![rows, WIDTH], ElementType::Bf16, x),
            (PARAMS, vec![6, WIDTH], ElementType::Bf16, table.freeze()),
            (ROPE, vec![rows, HEAD_DIM / 2, 2], ElementType::F32, f),
            (ONES, vec![WIDTH], ElementType::Bf16, ones.freeze()),
            (ZEROS, vec![WIDTH], ElementType::Bf16, zeros),
        ] {
            let spec = ResolvedTensorSpec::new(dims, ty, ResolvedTensorLayout::Contiguous)?;
            let id = ProgramValueId::new(id)?;
            let value = if bytes.class() == HostMemoryClass::Output {
                ManagedHostTensor::from_retained_output(id, spec, bytes)?
            } else {
                ManagedHostTensor::new(id, spec, bytes)?
            };
            ports.push(value)
        }
        Ok(ports)
    }
}
