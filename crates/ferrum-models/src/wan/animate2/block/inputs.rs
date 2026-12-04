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
                && !self.config.cache_phase.reprojects()
                && self.config.cache_phase != DevicePosePhase::UploadedInt8
                && !self.config.pose_residual_state,
            "pose_inputs requires the cache reprojection plan"
        );
        self.common_inputs(checkpoint, host.into(), Some(x), time_projection)
    }
    /// Projected context concatenates the image and text rows, in that order.
    pub fn pose_forward_inputs<'a>(
        &self,
        checkpoint: &WanAnimate2Checkpoint,
        input_host: impl Into<WanBlockInputHost<'a>>,
        x: impl Into<Option<ManagedHostBytes>>,
        time_projection: &[bf16],
        context: ManagedHostBytes,
    ) -> Result<Vec<ManagedHostTensor>> {
        let input_host = input_host.into();
        let host = input_host.host;
        let Branch::Pose { context: lengths } = self.config.branch else {
            anyhow::bail!("expected pose-forward plan")
        };
        let x = x.into();
        ensure!(
            x.is_none() == self.config.pose_residual_state,
            "pose residual binding differs from the selected plan"
        );
        let mut inputs = self.common_inputs(checkpoint, input_host, x, time_projection)?;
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
    pub fn generation_inputs<'a>(
        &self,
        checkpoint: &WanAnimate2Checkpoint,
        input_host: impl Into<WanBlockInputHost<'a>>,
        x: impl Into<Option<ManagedHostBytes>>,
        time_projection: &[bf16],
        context: impl Into<Option<ManagedHostBytes>>,
        pose_kv: Option<(ManagedHostBytes, ManagedHostBytes)>,
        pose_strength: f32,
    ) -> Result<Vec<ManagedHostTensor>> {
        let input_host = input_host.into();
        let host = input_host.host;
        let Branch::Generation {
            context: lengths,
            pose,
            reference_strength,
        } = self.config.branch
        else {
            anyhow::bail!("expected generation plan")
        };
        ensure!(
            pose_kv.is_some() == (pose && !self.config.generation_pose_state)
                && (!self.config.generation_pose_state || pose_strength == 1.0)
                && CONDITIONING_STRENGTH_RANGE.contains(&pose_strength),
            "unexpected generation pose inputs or strength"
        );
        let x = x.into();
        ensure!(
            x.is_none() == self.config.generation_state,
            "generation residual binding differs from the selected plan"
        );
        let grid = self.config.grid;
        let hw = u64::from(grid.height) * u64::from(grid.width);
        let mut inputs = self.common_inputs(checkpoint, input_host, x, time_projection)?;
        let context = context.into();
        ensure!(
            context.is_none() == self.config.reads_context_state(),
            "projected context binding differs from the selected generation plan"
        );
        if let Some(context) = context {
            inputs.push(port(
                host,
                CONTEXT,
                vec![u64::from(lengths.image) + u64::from(lengths.text), WIDTH],
                ElementType::Bf16,
                context,
            )?);
        }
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
    /// Upload only the retained I8 data and token scales. The graph decodes
    /// these ports on the device directly before modulation and reprojection.
    pub fn uploaded_pose_inputs(
        &self,
        checkpoint: &WanAnimate2Checkpoint,
        host: &HostMemoryAccount,
        encoded: crate::wan::animate2::pose_cache::EncodedHostPose,
        time_projection: &[bf16],
    ) -> Result<Vec<ManagedHostTensor>> {
        use crate::wan::animate2::pose_cache::{CODES, SCALES};
        ensure!(
            self.config.cache_phase == DevicePosePhase::UploadedInt8
                && matches!(self.config.branch, Branch::Reproject),
            "uploaded INT8 data requires a host-cache reprojection"
        );
        let rows = self.config.grid.rows()?;
        ensure!(
            encoded.rows() == rows && encoded.width() == WIDTH,
            "encoded cache input geometry differs"
        );
        let mut ports = self.common_inputs(checkpoint, host.into(), None, time_projection)?;
        ports.push(port(
            host,
            CODES,
            vec![rows, WIDTH],
            ElementType::I8,
            encoded.codes().clone(),
        )?);
        ports.push(port(
            host,
            SCALES,
            vec![rows],
            ElementType::F32,
            encoded.scales().clone(),
        )?);
        Ok(ports)
    }
    /// Bind all per-step ports. X is already initialized in device request state.
    pub fn resident_pose_inputs<'a>(
        &self,
        checkpoint: &WanAnimate2Checkpoint,
        input_host: impl Into<WanBlockInputHost<'a>>,
        time_projection: &[bf16],
    ) -> Result<Vec<ManagedHostTensor>> {
        ensure!(
            matches!(self.config.branch, Branch::Reproject)
                && (self.config.cache_phase.reprojects() || self.config.pose_residual_state),
            "resident inputs require a device-state pose projection"
        );
        self.common_inputs(checkpoint, input_host.into(), None, time_projection)
    }
    fn common_inputs(
        &self,
        checkpoint: &WanAnimate2Checkpoint,
        input_host: WanBlockInputHost<'_>,
        x: Option<ManagedHostBytes>,
        time_projection: &[bf16],
    ) -> Result<Vec<ManagedHostTensor>> {
        let host = input_host.host;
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
        let fp32_modulation = use_fp32_modulation(rows);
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
            if !fp32_modulation && matches!(i / WIDTH as usize, 1 | 4) {
                value = bf16::from_f32(1.0 + value.to_f32());
            }
            target.copy_from_slice(&value.to_le_bytes());
        }
        let pose = !matches!(self.config.branch, Branch::Generation { .. });
        let layout = self.config.rotary_frequency_layout;
        let f = input_host.frequencies(grid, pose, layout)?;
        let table = table.freeze();
        let mut ports = Vec::new();
        if let Some(x) = x {
            ports.push(port(host, X, vec![rows, WIDTH], ElementType::Bf16, x)?);
        }
        ports.push(port(
            host,
            ROPE,
            vec![layout.table_rows(grid, rows), HEAD_DIM / 2, 2],
            ElementType::F32,
            f,
        )?);
        let reproject = matches!(self.config.branch, Branch::Reproject);
        if fp32_modulation {
            for (site, (shift, factor)) in MODULATION_PORTS.into_iter().enumerate() {
                if reproject && site != 0 {
                    break;
                }
                for (offset, id) in [(0, shift), (1, factor)] {
                    let width = WIDTH as usize;
                    let row = 3 * site + offset;
                    let source = &table.bytes()[row * width * 2..(row + 1) * width * 2];
                    let mut values =
                        host.allocate_zeroed(HostMemoryClass::InputPreprocess, width * 4)?;
                    for (src, dst) in source
                        .chunks_exact(2)
                        .zip(values.as_mut().chunks_exact_mut(4))
                    {
                        let v = bf16::from_le_bytes([src[0], src[1]]).to_f32();
                        let v = if offset == 1 { 1.0 + v } else { v };
                        dst.copy_from_slice(&v.to_le_bytes());
                    }
                    ports.push(port(
                        host,
                        id,
                        vec![WIDTH],
                        ElementType::F32,
                        values.freeze(),
                    )?);
                }
            }
        } else {
            let mut ones =
                host.allocate_zeroed(HostMemoryClass::InputPreprocess, WIDTH as usize * 2)?;
            for pair in ones.as_mut().chunks_exact_mut(2) {
                pair.copy_from_slice(&bf16::ONE.to_le_bytes());
            }
            let zeros = host
                .allocate_zeroed(HostMemoryClass::InputPreprocess, WIDTH as usize * 2)?
                .freeze();
            ports.push(port(
                host,
                ONES,
                vec![WIDTH],
                ElementType::Bf16,
                ones.freeze(),
            )?);
            ports.push(port(host, ZEROS, vec![WIDTH], ElementType::Bf16, zeros)?);
        }
        if !reproject || !fp32_modulation {
            ports.push(port(
                host,
                PARAMS,
                vec![6, WIDTH],
                ElementType::Bf16,
                table,
            )?);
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
