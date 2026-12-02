use super::*;
use crate::wan::animate2::WanAnimate2Checkpoint;
use anyhow::{ensure, Context, Result};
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
        ensure!(
            matches!(self.config.branch, Branch::Reproject)
                && self.config.cache_phase != DevicePosePhase::Reproject,
            "pose_inputs requires the cache reprojection plan"
        );
        self.common_inputs(checkpoint, host, Some(x), time_projection)
    }
    /// Projected context concatenates the image and text rows, in that order.
    pub fn pose_forward_inputs(
        &self,
        checkpoint: &WanAnimate2Checkpoint,
        host: &HostMemoryAccount,
        x: ManagedHostBytes,
        time_projection: &[bf16],
        context: ManagedHostBytes,
    ) -> Result<Vec<ManagedHostTensor>> {
        let Branch::Pose { context: lengths } = self.config.branch else {
            anyhow::bail!("expected pose-forward plan")
        };
        let mut inputs = self.common_inputs(checkpoint, host, Some(x), time_projection)?;
        inputs.push(port(
            host,
            CONTEXT,
            vec![u64::from(lengths.image) + u64::from(lengths.text), WIDTH],
            ElementType::Bf16,
            context,
        )?);
        Ok(inputs)
    }
    /// Pose inputs are the unscaled output ports of the pose K/V projection.
    /// The reference strength is applied only to the generation reference slot.
    pub fn generation_inputs(
        &self,
        checkpoint: &WanAnimate2Checkpoint,
        host: &HostMemoryAccount,
        x: ManagedHostBytes,
        time_projection: &[bf16],
        context: ManagedHostBytes,
        pose_kv: Option<(ManagedHostBytes, ManagedHostBytes)>,
        pose_strength: f32,
    ) -> Result<Vec<ManagedHostTensor>> {
        let Branch::Generation {
            context: lengths,
            pose,
            reference_strength,
        } = self.config.branch
        else {
            anyhow::bail!("expected generation plan")
        };
        ensure!(
            pose == pose_kv.is_some()
                && pose_strength.is_finite()
                && (0.0..=10.0).contains(&pose_strength),
            "unexpected generation pose inputs or strength"
        );
        let grid = self.config.grid;
        let hw = u64::from(grid.height) * u64::from(grid.width);
        let mut inputs = self.common_inputs(checkpoint, host, Some(x), time_projection)?;
        inputs.push(port(
            host,
            CONTEXT,
            vec![u64::from(lengths.image) + u64::from(lengths.text), WIDTH],
            ElementType::Bf16,
            context,
        )?);
        if let Some((k, v)) = pose_kv {
            let dims = vec![grid.rows()? - hw, WIDTH];
            inputs.push(port(host, POSE_K, dims.clone(), ElementType::Bf16, k)?);
            ensure!(
                host.owns(&v)
                    && v.len()
                        == usize::try_from(
                            dims[0]
                                .checked_mul(WIDTH * 2)
                                .context("pose V size overflow")?
                        )?,
                "unexpected pose V owner or shape"
            );
            let v = if pose_strength == 1.0 {
                v
            } else {
                let mut scaled = host.allocate_zeroed(HostMemoryClass::InputPreprocess, v.len())?;
                for (src, dst) in v
                    .bytes()
                    .chunks_exact(2)
                    .zip(scaled.as_mut().chunks_exact_mut(2))
                {
                    dst.copy_from_slice(
                        &bf16::from_f32(
                            bf16::from_le_bytes([src[0], src[1]]).to_f32() * pose_strength,
                        )
                        .to_le_bytes(),
                    );
                }
                scaled.freeze()
            };
            inputs.push(port(host, POSE_V, dims, ElementType::Bf16, v)?);
        }
        if reference_strength != 1.0 {
            let bytes = usize::try_from(
                hw.checked_mul(WIDTH * 4)
                    .context("reference scale overflow")?,
            )?;
            let mut scale = host.allocate_zeroed(HostMemoryClass::InputPreprocess, bytes)?;
            for target in scale.as_mut().chunks_exact_mut(4) {
                target.copy_from_slice(&reference_strength.to_le_bytes());
            }
            inputs.push(port(
                host,
                REF_SCALE,
                vec![hw, WIDTH],
                ElementType::F32,
                scale.freeze(),
            )?);
        }
        Ok(inputs)
    }
    /// Bind all per-step ports. X is already initialized in device request state.
    pub fn resident_pose_inputs(
        &self,
        checkpoint: &WanAnimate2Checkpoint,
        host: &HostMemoryAccount,
        time_projection: &[bf16],
    ) -> Result<Vec<ManagedHostTensor>> {
        ensure!(
            matches!(self.config.branch, Branch::Reproject)
                && self.config.cache_phase == DevicePosePhase::Reproject,
            "resident inputs require a device-state pose projection"
        );
        self.common_inputs(checkpoint, host, None, time_projection)
    }
    fn common_inputs(
        &self,
        checkpoint: &WanAnimate2Checkpoint,
        host: &HostMemoryAccount,
        x: Option<ManagedHostBytes>,
        time_projection: &[bf16],
    ) -> Result<Vec<ManagedHostTensor>> {
        let grid = self.config.grid;
        let rows = grid.rows()?;
        if let Some(x) = &x {
            ensure!(
                host.owns(x),
                "Wan pose input belongs to a different host account"
            );
        }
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
        let pose = !matches!(self.config.branch, Branch::Generation { .. });
        let f = grid.frequencies(host, u32::from(pose), if pose { grid.width } else { 0 })?;
        let mut ones =
            host.allocate_zeroed(HostMemoryClass::InputPreprocess, WIDTH as usize * 2)?;
        for pair in ones.as_mut().chunks_exact_mut(2) {
            pair.copy_from_slice(&bf16::ONE.to_le_bytes())
        }
        let zeros = host
            .allocate_zeroed(HostMemoryClass::InputPreprocess, WIDTH as usize * 2)?
            .freeze();
        let mut ports = Vec::new();
        let x = x.map(|bytes| (X, vec![rows, WIDTH], ElementType::Bf16, bytes));
        for (id, dims, ty, bytes) in x.into_iter().chain([
            (PARAMS, vec![6, WIDTH], ElementType::Bf16, table.freeze()),
            (ROPE, vec![rows, HEAD_DIM / 2, 2], ElementType::F32, f),
            (ONES, vec![WIDTH], ElementType::Bf16, ones.freeze()),
            (ZEROS, vec![WIDTH], ElementType::Bf16, zeros),
        ]) {
            ports.push(port(host, id, dims, ty, bytes)?);
        }
        Ok(ports)
    }
}

fn port(
    host: &HostMemoryAccount,
    id: &str,
    dims: Vec<u64>,
    ty: ElementType,
    bytes: ManagedHostBytes,
) -> Result<ManagedHostTensor> {
    ensure!(
        host.owns(&bytes),
        "Wan input {id} belongs to a different host account"
    );
    let spec = ResolvedTensorSpec::new(dims, ty, ResolvedTensorLayout::Contiguous)?;
    let id = ProgramValueId::new(id)?;
    Ok(if bytes.class() == HostMemoryClass::Output {
        ManagedHostTensor::from_retained_output(id, spec, bytes)?
    } else {
        ManagedHostTensor::new(id, spec, bytes)?
    })
}
