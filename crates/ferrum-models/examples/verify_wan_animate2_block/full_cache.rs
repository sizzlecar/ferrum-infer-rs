//! One cold fill, followed by three forwards from the same second-step latent
//! and actual second timestep. All original forty layers and the velocity head
//! run in each measured route.
use super::*;
use ferrum_models::wan::animate2::{
    kv_from_input,
    pose_cache::{
        HostPoseStorage, PoseBranchCache, PoseCacheDtype, PoseCacheSelection, PoseWindowKey,
    },
};
use sha2::{Digest, Sha256};

pub(crate) fn run(
    cp: &WanAnimate2Checkpoint,
    cold: &SafetensorsArchive,
    hot: &SafetensorsArchive,
    cudnn: &Path,
) -> Result<Value> {
    let (gen, pose, lengths, key) = geometry(cold, hot)?;
    let (t, h, w) = (
        u64::from(gen.frames),
        2 * u64::from(gen.height),
        2 * u64::from(gen.width),
    );
    let ceiling = 4 << 30;
    let host = HostMemoryAccount::with_allocation_alignment(
        HostMemoryLimits::new(
            ceiling,
            HostMemoryClassLimits {
                input_preprocess_bytes: ceiling,
                output_bytes: ceiling,
                transfer_staging_bytes: 64 << 20,
                weight_backing_bytes: ceiling,
            },
        )?,
        CudaDeviceRuntime::pinned_weight_upload_alignment()?,
    )?;
    let bf_bytes = host.backing_bytes(PoseCacheDtype::Bf16.block_bytes(&key)?)?;
    let i8_bytes = host.backing_bytes(PoseCacheDtype::Int8ConvRot.block_bytes(&key)?)?;
    // Register the cache explicitly and bound any eligible weight
    // registrations with the same overall host ceiling.
    let max = bf_bytes.max(i8_bytes);
    let options = CudaTensorRuntimeOptions {
        pinned_weight_upload: Some(CudaPinnedWeightUploadConfig {
            minimum_allocation_bytes: max,
            maximum_allocation_bytes: max.try_into()?,
            maximum_registered_bytes: ceiling.try_into()?,
        }),
        ..Default::default()
    };
    let runner = Runner::with_options(cudnn, options)?;
    let mut report = json!({"cache_hit":false,"layers":BLOCKS,"grid":gen,"stage_comparisons":{}});
    let first = full_inputs::project(&runner, cp, &host, cold, gen, pose, lengths, &mut report)?;
    let port = ProgramValueId::new(block::X)?;
    let build_cache = |dtype: PoseCacheDtype| -> Result<_> {
        Ok(PoseBranchCache::new(
            HostPoseStorage::new(host.clone(), port.clone(), dtype)
                .with_cuda_pinning(runner.runtime.clone())?,
            BLOCKS,
            host.backing_bytes(dtype.block_bytes(&key)?)?
                .checked_mul(BLOCKS)
                .context("cache byte extent")?,
        )?)
    };
    let mut bf = build_cache(PoseCacheDtype::Bf16)?;
    let mut i8 = build_cache(PoseCacheDtype::Int8ConvRot)?;
    let (PoseCacheSelection::Miss(mut bf_fill), PoseCacheSelection::Miss(mut i8_fill)) =
        (bf.select(key.clone())?, i8.select(key.clone())?)
    else {
        anyhow::bail!("first pose selection unexpectedly hit");
    };
    let mut x = first.pose;
    for i in 0..BLOCKS {
        let source = match x.class() {
            HostMemoryClass::Output => {
                ManagedHostTensor::from_retained_output(port.clone(), key.bf16_spec()?, x.clone())?
            }
            _ => ManagedHostTensor::new(port.clone(), key.bf16_spec()?, x.clone())?,
        };
        bf_fill.put(i, &source)?;
        i8_fill.put(i, &source)?;
        let plan = forward_pose(i, pose, lengths)?;
        x = read(
            &runner.execute(
                cp,
                &plan,
                &host,
                plan.pose_forward_inputs(
                    cp,
                    &host,
                    x,
                    &first.pose_time,
                    first.pose_context.clone(),
                )?,
            )?,
            block::OUTPUT,
        )?;
    }
    bf_fill.commit()?;
    i8_fill.commit()?;
    let (PoseCacheSelection::Hit(bf_hit), PoseCacheSelection::Hit(i8_hit)) =
        (bf.select(key.clone())?, i8.select(key)?)
    else {
        anyhow::bail!("second pose selection missed");
    };
    report["cache_hit"] = json!(true);
    // All three branches use the recomputed hot stems, including the live
    // no-cache forward and its true time/context-dependent modulation.
    let next = full_inputs::project(&runner, cp, &host, hot, gen, pose, lengths, &mut report)?;
    let mut x = next.pose;
    let mut generation = [next.gen.clone(), next.gen.clone(), next.gen];
    for i in 0..BLOCKS {
        let p = forward_pose(i, pose, lengths)?;
        let live = runner.execute(
            cp,
            &p,
            &host,
            p.pose_forward_inputs(cp, &host, x, &next.pose_time, next.pose_context.clone())?,
        )?;
        x = read(&live, block::OUTPUT)?;
        let project = kv_from_input(i, pose)?;
        let cached = |value: ManagedHostTensor| -> Result<_> {
            runner.execute(
                cp,
                &project,
                &host,
                project.pose_inputs(cp, &host, value.bytes().clone(), &next.pose_time)?,
            )
        };
        let bf_kv = cached(bf_hit.take(i)?)?;
        let uploaded = block::kv_with_device_cache(
            i,
            pose,
            ferrum_models::wan::animate2::pose_cache::DevicePosePhase::UploadedInt8,
        )?;
        let i8_kv = runner.execute(
            cp,
            &uploaded,
            &host,
            uploaded.uploaded_pose_inputs(cp, &host, i8_hit.encoded(i)?, &next.pose_time)?,
        )?;
        let g = forward_gen(i, gen, lengths, true, 1.0)?;
        for (current, kv) in generation.iter_mut().zip([&live, &bf_kv, &i8_kv]) {
            let ports = g.generation_inputs(
                cp,
                &host,
                current.clone(),
                &next.gen_time,
                next.gen_context.clone(),
                Some((read(kv, block::K)?, read(kv, block::V)?)),
                1.0,
            )?;
            *current = read(&runner.execute(cp, &g, &host, ports)?, block::OUTPUT)?;
        }
        eprintln!("completed cache-hit and live generation block {i}");
    }
    let [baseline, bf16, int8] = generation;
    let velocity = |g| full_inputs::velocity_output(&runner, cp, &host, gen, g, &next.head_time);
    let live = velocity(baseline)?;
    let bf16 = velocity(bf16)?;
    let int8 = velocity(int8)?;
    let reference = hot.tensor("velocity")?;
    ensure!(
        reference.dtype() == safetensors::Dtype::BF16 && reference.shape() == [1, 16, t, h, w],
        "unexpected reference velocity"
    );
    report["cache_bytes"] = json!({"bf16":bf.resident_bytes(),"int8":i8.resident_bytes()});
    report["uncached_vs_frozen"] = measure(&live, reference.bytes())?;
    report["bf16_vs_uncached"] = measure(&bf16, live.bytes())?;
    report["int8_vs_bf16"] = measure(&int8, bf16.bytes())?;
    report["bf16_vs_frozen"] = measure(&bf16, reference.bytes())?;
    // Absolute/relative error is identically zero for a lossless return. For
    // zero reference elements, any nonzero disagreement fails the equivalence.
    let mut max_rel = 0f64;
    let mut unequal = 0;
    for (a, b) in bf16
        .bytes()
        .chunks_exact(2)
        .zip(live.bytes().chunks_exact(2))
    {
        let decode = |p: &[u8]| f64::from(bf16::from_le_bytes([p[0], p[1]]).to_f32());
        let (a, b) = (decode(a), decode(b));
        if a != b {
            unequal += 1;
            ensure!(
                b != 0.,
                "BF16 cache changed an exactly zero velocity element"
            );
            max_rel = max_rel.max((a - b).abs() / b.abs());
        }
    }
    report["bf16_vs_uncached"]["max_relative_error"] = json!(max_rel);
    report["bf16_vs_uncached"]["unequal_elements"] = json!(unequal);
    Ok(report)
}

pub(super) fn geometry(
    cold: &SafetensorsArchive,
    hot: &SafetensorsArchive,
) -> Result<(WanPatchGrid, WanPatchGrid, ContextLengths, PoseWindowKey)> {
    let shape = cold.tensor("dit.x")?;
    let [1, 36, t, h, w] = *shape.shape() else {
        anyhow::bail!("invalid source clip")
    };
    ensure!(
        hot.tensor("dit.x")?.shape() == shape.shape() && t >= 2 && h % 2 == 0 && w % 2 == 0,
        "cache verifier requires matching adjacent steps"
    );
    let gen = WanPatchGrid {
        frames: t.try_into()?,
        height: (h / 2).try_into()?,
        width: (w / 2).try_into()?,
    };
    let pose = WanPatchGrid {
        frames: gen.frames - 1,
        ..gen
    };
    let lengths = ContextLengths {
        image: cold.tensor("dit.clip_fea")?.shape()[1].try_into()?,
        text: cold.tensor("dit.context")?.shape()[1].try_into()?,
    };
    let source = cold.tensor("dit.pose_latents")?;
    let next = hot.tensor("dit.pose_latents")?;
    ensure!(
        source.shape() == next.shape()
            && source.dtype() == next.dtype()
            && source.bytes() == next.bytes(),
        "pose source changes between selected steps"
    );
    let key = PoseWindowKey::new(
        Sha256::digest(source.bytes()).into(),
        (0..pose.frames as usize).collect(),
        usize::try_from(pose.rows()? / u64::from(pose.frames))?,
        WIDTH as usize,
    )?;
    Ok((gen, pose, lengths, key))
}
