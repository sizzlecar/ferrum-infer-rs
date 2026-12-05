//! Execute the checkpoint's original stems and velocity head around the block runner.
use super::*;
use ferrum_models::wan::animate2::projections::{self as proj, io, WanProjection};

pub(super) struct Stems {
    pub pose: ManagedHostBytes,
    pub gen: ManagedHostBytes,
    pub pose_context: ManagedHostBytes,
    pub gen_context: ManagedHostBytes,
    pub pose_time: Vec<bf16>,
    pub gen_time: Vec<bf16>,
    pub head_time: Vec<bf16>,
}
fn bf16_values(bytes: &[u8]) -> Vec<bf16> {
    bytes
        .chunks_exact(2)
        .map(|p| bf16::from_le_bytes([p[0], p[1]]))
        .collect()
}
fn input_values(a: &SafetensorsArchive, key: &str, dims: &[u64]) -> Result<Vec<bf16>> {
    let t = a.tensor(key)?;
    ensure!(t.shape() == dims, "unexpected {key} shape {:?}", t.shape());
    Ok(match t.dtype() {
        safetensors::Dtype::BF16 => bf16_values(t.bytes()),
        safetensors::Dtype::F32 => t
            .bytes()
            .chunks_exact(4)
            .map(|b| bf16::from_f32(f32::from_le_bytes([b[0], b[1], b[2], b[3]])))
            .collect(),
        _ => anyhow::bail!("unexpected {key} dtype {:?}", t.dtype()),
    })
}
fn timestep(a: &SafetensorsArchive) -> Result<f32> {
    let t = a.tensor("dit.t")?;
    ensure!(
        t.shape().iter().product::<u64>() == 1,
        "expected scalar model timestep"
    );
    match t.dtype() {
        safetensors::Dtype::BF16 => Ok(bf16::from_le_bytes(t.bytes().try_into()?).to_f32()),
        safetensors::Dtype::F32 => Ok(f32::from_le_bytes(t.bytes().try_into()?)),
        _ => anyhow::bail!("unexpected model timestep type {:?}", t.dtype()),
    }
}
fn context_port(
    a: &SafetensorsArchive,
    key: &str,
    id: &str,
    rows: u64,
    width: u64,
    host: &HostMemoryAccount,
) -> Result<ManagedHostTensor> {
    let values = input_values(a, key, &[1, rows, width])?;
    let mut data = host.allocate_zeroed(HostMemoryClass::InputPreprocess, values.len() * 2)?;
    for (v, b) in values.iter().zip(data.as_mut().chunks_exact_mut(2)) {
        b.copy_from_slice(&v.to_le_bytes());
    }
    Ok(ManagedHostTensor::new(
        ProgramValueId::new(id)?,
        ResolvedTensorSpec::new(
            vec![rows, width],
            ElementType::Bf16,
            ResolvedTensorLayout::Contiguous,
        )?,
        data.freeze(),
    )?)
}
impl Runner {
    fn projection(
        &self,
        c: WanProjection,
        cp: &WanAnimate2Checkpoint,
        host: &HostMemoryAccount,
        inputs: Vec<ManagedHostTensor>,
    ) -> Result<Vec<TensorExecutionOutput>> {
        let (f, o) = c.prepare()?;
        let src = c.weight_source(cp, host)?;
        self.component(f, &o, &src, host, inputs)
    }
}
pub(super) fn project(
    r: &Runner,
    cp: &WanAnimate2Checkpoint,
    host: &HostMemoryAccount,
    a: &SafetensorsArchive,
    g: WanPatchGrid,
    p: WanPatchGrid,
    l: ContextLengths,
    report: &mut Value,
) -> Result<Stems> {
    let gh = u64::from(g.height) * 2;
    let gw = u64::from(g.width) * 2;
    let gen = input_values(a, "dit.x", &[1, 36, u64::from(g.frames), gh, gw])?;
    let pose = input_values(a, "dit.pose_latents", &[1, 16, u64::from(p.frames), gh, gw])?;
    let mut pose36 = Vec::with_capacity(36 * (pose.len() / 16));
    pose36.extend_from_slice(&pose);
    pose36.resize(pose.len() + 4 * (pose.len() / 16), bf16::ONE);
    pose36.extend_from_slice(&pose);
    let patch = |grid, values: &[bf16]| -> Result<_> {
        let out = r.projection(
            WanProjection::Patch { grid },
            cp,
            host,
            vec![io::patch_input(grid, host, values)?],
        )?;
        read(&out, proj::PATCH_OUTPUT)
    };
    let gen = patch(g, &gen)?;
    let pose = patch(p, &pose36)?;
    let time = |t| -> Result<_> {
        let out = r.projection(
            WanProjection::Timestep,
            cp,
            host,
            vec![io::timestep_input(host, t)?],
        )?;
        Ok((
            read(&out, proj::TIME_EMBEDDING)?,
            read(&out, proj::TIME_OUTPUT)?,
        ))
    };
    let (head_time, gen_time) = time(timestep(a)?)?;
    let (_, pose_time) = time(1.)?;
    let text_rows = u64::from(l.text);
    let image_rows = u64::from(l.image);
    let context = |text: &str, image: &str| -> Result<_> {
        let ports = vec![
            context_port(a, text, proj::TEXT, text_rows, 4096, host)?,
            context_port(a, image, proj::IMAGE, image_rows, 1280, host)?,
        ];
        read(
            &r.projection(
                WanProjection::Context { text_rows: l.text },
                cp,
                host,
                ports,
            )?,
            proj::CONTEXT_OUTPUT,
        )
    };
    let gen_context = context("dit.context", "dit.clip_fea")?;
    let has = |key: &str| a.tensor_names().any(|n| n == key);
    let pose_context = if !has("dit.context_pose") && !has("dit.clip_fea_pose") {
        gen_context.clone()
    } else {
        context(
            if has("dit.context_pose") {
                "dit.context_pose"
            } else {
                "dit.context"
            },
            if has("dit.clip_fea_pose") {
                "dit.clip_fea_pose"
            } else {
                "dit.clip_fea"
            },
        )?
    };
    for (key, data) in [
        ("block0.gen.input", &gen),
        ("block0.pose.input", &pose),
        ("block0.gen.time_projection", &gen_time),
        ("block0.pose.time_projection", &pose_time),
        ("block0.gen.context", &gen_context),
        ("block0.pose.context", &pose_context),
    ] {
        if has(key) {
            report["stage_comparisons"][key] = measure(data, a.tensor(key)?.bytes())?;
        }
    }
    Ok(Stems {
        pose,
        gen,
        pose_context,
        gen_context,
        pose_time: bf16_values(pose_time.bytes()),
        gen_time: bf16_values(gen_time.bytes()),
        head_time: bf16_values(head_time.bytes()),
    })
}
pub(super) fn velocity(
    r: &Runner,
    cp: &WanAnimate2Checkpoint,
    host: &HostMemoryAccount,
    a: &SafetensorsArchive,
    grid: WanPatchGrid,
    g: ManagedHostBytes,
    e: &[bf16],
) -> Result<Value> {
    let reference = a.tensor("velocity")?;
    ensure!(
        reference.shape()
            == [
                1,
                16,
                u64::from(grid.frames),
                2 * u64::from(grid.height),
                2 * u64::from(grid.width)
            ]
            && reference.dtype() == safetensors::Dtype::BF16,
        "unexpected velocity dimensions or dtype"
    );
    measure(
        &velocity_output(r, cp, host, grid, g, e)?,
        reference.bytes(),
    )
}
pub(super) fn velocity_output(
    r: &Runner,
    cp: &WanAnimate2Checkpoint,
    host: &HostMemoryAccount,
    grid: WanPatchGrid,
    g: ManagedHostBytes,
    e: &[bf16],
) -> Result<ManagedHostBytes> {
    let ports = io::head_inputs(grid, cp, host, g, e)?;
    let out = r.projection(WanProjection::Head { grid }, cp, host, ports)?;
    let data = read(&out, proj::HEAD_OUTPUT)?;
    let rows = bf16_values(data.bytes());
    let mut velocity = vec![0.; rows.len()];
    io::unpack_velocity(grid, &rows, &mut velocity)?;
    let mut result = host.allocate_zeroed(HostMemoryClass::InputPreprocess, rows.len() * 2)?;
    for (v, b) in velocity
        .into_iter()
        .zip(result.as_mut().chunks_exact_mut(2))
    {
        b.copy_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    Ok(result.freeze())
}
