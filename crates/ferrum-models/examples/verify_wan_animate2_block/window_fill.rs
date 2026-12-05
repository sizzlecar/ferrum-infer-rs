use super::*;
use ferrum_models::wan::animate2::pose_cache::{
    DevicePosePhase, HostPoseStorage, PoseBranchCache, PoseCacheDtype, PoseCacheSelection,
    PoseWindowKey, ResidentPoseBlock, ResidentPoseHandoff,
};

/// A live pose capture checks residual preservation. A hit on that same pose
/// independently supplies the K/V a windowed INT8 prepass must publish.
pub(crate) fn run(
    cp: &WanAnimate2Checkpoint,
    cold: &SafetensorsArchive,
    hot: &SafetensorsArchive,
    cudnn: &Path,
) -> Result<Value> {
    for key in ["dit.pose_latents", "dit.context_pose", "dit.clip_fea_pose"] {
        let a = cold.tensor(key)?;
        let b = hot.tensor(key)?;
        ensure!(
            a.dtype() == b.dtype() && a.shape() == b.shape() && a.bytes() == b.bytes(),
            "changed {key}"
        );
    }
    let pose = cold.tensor("dit.pose_latents")?;
    let [1, 16, frames, h, w] = *pose.shape() else {
        anyhow::bail!("invalid pose NCTHW")
    };
    ensure!(h % 2 == 0 && w % 2 == 0, "unaligned patch grid");
    let grid = WanPatchGrid {
        frames: frames.try_into()?,
        height: (h / 2).try_into()?,
        width: (w / 2).try_into()?,
    };
    let rows = grid.rows()?;
    let lengths = ContextLengths {
        image: cold.tensor("dit.clip_fea_pose")?.shape()[1].try_into()?,
        text: cold.tensor("dit.context_pose")?.shape()[1].try_into()?,
    };
    let cap = 4usize << 30;
    let host = HostMemoryAccount::new(HostMemoryLimits::new(
        cap,
        HostMemoryClassLimits {
            input_preprocess_bytes: cap,
            output_bytes: cap,
            weight_backing_bytes: cap,
            transfer_staging_bytes: 64 << 20,
        },
    )?);
    let runner = Runner::with_budget(cudnn, CudaTensorRuntimeOptions::default(), 28u64 << 30)?;
    let x = owned(&host, cold, "block0.pose.input", &[1, rows, WIDTH])?;
    let t = time(cold, "block0.pose.time_projection")?;
    ensure!(
        t == time(hot, "block0.hit.time_projection")?,
        "changed pose time projection"
    );
    let ctx = owned(
        &host,
        cold,
        "block0.pose.context",
        &[1, u64::from(lengths.image) + u64::from(lengths.text), WIDTH],
    )?;
    let forward = |phase| -> Result<_> {
        let plan = block::WanBlockSpec::pose(0, grid, lengths, phase).prepare()?;
        let ports = plan.pose_forward_inputs(cp, &host, x.clone(), &t, ctx.clone())?;
        runner.execute(cp, &plan, &host, ports)
    };
    let original = forward(DevicePosePhase::PopulateInt8)?;
    let mut window = forward(DevicePosePhase::PopulateWindowInt8)?;
    // Reuse the layer-0 capture to exercise the K/V-only lowering with actual
    // weights. Earlier layers' residuals still follow the full pose graph.
    for (phase, full) in [
        (DevicePosePhase::PopulateInt8, &original),
        (DevicePosePhase::PopulateWindowInt8, &window),
    ] {
        let plan = block::WanBlockSpec::reproject(0, grid, phase).prepare()?;
        let ports = plan.pose_inputs(cp, &host, x.clone(), &t)?;
        let terminal = runner.execute(cp, &plan, &host, ports)?;
        for output in &terminal {
            let port = output.value_id().as_str();
            ensure!(
                output.bytes().bytes() == read(full, port)?.bytes(),
                "terminal pose {port} changed for {phase:?}"
            );
        }
        ensure!(
            terminal.len() + 1 == full.len()
                && terminal
                    .iter()
                    .all(|out| out.value_id().as_str() != block::OUTPUT),
            "terminal pose output contract"
        );
    }
    let dtype = PoseCacheDtype::Int8ConvRot;
    let key = crate::cache::window_key(
        &crate::cache::CacheProbe {
            cold,
            dtype,
            device: false,
        },
        hot,
        grid,
    )?;
    let store = HostPoseStorage::new(host.clone(), ProgramValueId::new(block::X)?, dtype)
        .retain_packed_readbacks();
    let mut cache = PoseBranchCache::new(store, 1, dtype.block_bytes(&key)?)?;
    let PoseCacheSelection::Miss(mut fill) = cache.select(key.clone())? else {
        anyhow::bail!("unexpected initial hit")
    };
    fill.adopt_packed_outputs(0, &mut window)?;
    fill.commit()?;
    let PoseCacheSelection::Hit(hit) = cache.select(key.clone())? else {
        anyhow::bail!("window missing after fill")
    };
    let warm = block::kv_with_device_cache(0, grid, DevicePosePhase::UploadedInt8)?;
    let encoded = hit.encoded(0)?;
    ensure!(
        read(&original, "value.wan.block.cache_codes")?.bytes() == encoded.codes().bytes()
            && read(&original, "value.wan.block.cache_scales")?.bytes() == encoded.scales().bytes(),
        "adopted producer codes or scales changed"
    );
    let ports = warm.uploaded_pose_inputs(cp, &host, encoded, &t)?;
    let reopened = runner.execute(cp, &warm, &host, ports)?;
    ensure!(
        read(&original, block::OUTPUT)?.bytes() == read(&window, block::OUTPUT)?.bytes(),
        "live residual changed"
    );
    let mut report = json!({"grid":grid,"live_residual_exact":true,"packed_cache_exact":true, "terminal_pose_kv_and_cache_exact":true});
    for (id, name) in [(block::K, "k"), (block::V, "v")] {
        let target = hot.tensor(&format!("block0.hit.{name}"))?;
        let actual = read(&window, id)?;
        ensure!(
            actual.bytes() == read(&reopened, id)?.bytes(),
            "cold/warm published {name} differs"
        );
        report[name] = json!({"cold_warm_exact":true,"old_vs_frozen_hit":measure(&read(&original,id)?,target.bytes())?,"window_vs_frozen_hit":measure(&actual,target.bytes())?});
    }
    let gen_grid = WanPatchGrid {
        frames: grid.frames + 1,
        ..grid
    };
    let gen = block::WanBlockSpec::generation(0, gen_grid, lengths, true, 1.0)
        .with_generation_state()
        .prepare()?;
    let k = read(&window, block::K)?;
    let v = read(&window, block::V)?;
    let inputs = gen.generation_inputs(
        cp,
        &host,
        None,
        &t,
        ctx.clone(),
        Some((k.clone(), v.clone())),
        0.75,
    )?;
    let port = |id: &str| {
        inputs
            .iter()
            .find(|p| p.value_id().as_str() == id)
            .context("missing generation K/V")
    };
    ensure!(
        port(block::POSE_K)?.bytes().bytes() == k.bytes(),
        "pose strength altered K"
    );
    let scaled = port(block::POSE_V)?.bytes();
    ensure!(
        v.bytes()
            .chunks_exact(2)
            .zip(scaled.bytes().chunks_exact(2))
            .all(|(a, b)| {
                let value = bf16::from_le_bytes([a[0], a[1]]).to_f32();
                bf16::from_f32(value * 0.75).to_le_bytes() == b
            }),
        "published V was not scaled exactly once"
    );
    report["pose_strength_0_75_exact"] = json!(true);
    drop(inputs);
    let replacement = PoseWindowKey::new(
        [0; 32],
        (0..grid.frames as usize).collect(),
        (rows / u64::from(grid.frames)).try_into()?,
        WIDTH.try_into()?,
    )?;
    drop(cache.take_evictions(&replacement)?);
    ensure!(
        matches!(cache.select(key.clone())?, PoseCacheSelection::Miss(_)),
        "evicted pose incorrectly selected as a hit"
    );
    report["evicted_window_requires_fill"] = json!(true);
    let fixed = block::kv_with_device_cache(0, grid, DevicePosePhase::ReprojectInt8)?;
    let producer = block::WanBlockSpec::pose(0, grid, lengths, DevicePosePhase::PopulateWindowInt8)
        .prepare()?;
    let open = |p: &WanBlockPlan| {
        runner.open(
            p.family().clone(),
            p.compile_options(),
            ComponentWeightSource::Stored(cp.weight_source()),
            &host,
            ferrum_execution::component::ColdPoolInitializationPolicy::OnExecutionAdmission,
        )
    };
    let mut producer_session = open(&producer)?;
    let consumer_session = open(&fixed)?;
    let handoff = ResidentPoseHandoff {
        producer: &mut producer_session,
        consumer: &consumer_session,
        cold_inputs: producer.pose_forward_inputs(cp, &host, x, &t, ctx)?,
        warm_inputs: fixed.resident_pose_inputs(cp, &host, &t)?,
        run_id: RunId::new("run.wan.window.fill")?,
        request_id: RequestIdentity::new("request.wan.window.fill")?,
    };
    let (state, cold_ports) = ResidentPoseBlock::populate_encoded(key, 0, dtype, handoff)?;
    ensure!(
        cold_ports.len() == 3
            && cold_ports
                .iter()
                .all(|o| [block::OUTPUT, block::K, block::V].contains(&o.value_id().as_str())),
        "resident codes/scales unexpectedly crossed Host"
    );
    let hot_ports = state.reproject(fixed.resident_pose_inputs(cp, &host, &t)?)?;
    for id in [block::K, block::V] {
        ensure!(
            read(&cold_ports, id)?.bytes() == read(&hot_ports, id)?.bytes()
                && read(&hot_ports, id)?.bytes() == read(&window, id)?.bytes(),
            "device vs host window publication differs at {id}"
        );
    }
    drop(state);
    crate::cuda::close(producer_session)?;
    crate::cuda::close(consumer_session)?;
    report["device_resident_cold_warm_exact"] = json!(true);
    Ok(report)
}
