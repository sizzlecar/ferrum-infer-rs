use super::*;
use ferrum_execution::component::ColdPoolInitializationPolicy;
use ferrum_models::wan::animate2::pose_cache::{
    DevicePosePhase, HostPoseStorage, PoseBranchCache, PoseCacheDtype, PoseCacheSelection,
    PoseWindowKey,
};
use ferrum_models::wan::animate2::pose_cache::{PoseUploadPlan, PoseWindowUploads};
pub(crate) fn run(
    cp: &WanAnimate2Checkpoint,
    frozen: &SafetensorsArchive,
    cudnn: &Path,
    repeats: usize,
    adopt: bool,
) -> Result<Value> {
    ensure!(repeats > 0, "positive repetition count required");
    let latent = frozen.tensor("dit.pose_latents")?;
    let [1, 16, frames, h, w] = *latent.shape() else {
        anyhow::bail!("invalid NCTHW pose crop")
    };
    ensure!(h % 2 == 0 && w % 2 == 0, "unaligned pose crop");
    let grid = WanPatchGrid {
        frames: frames.try_into()?,
        height: (h / 2).try_into()?,
        width: (w / 2).try_into()?,
    };
    let rows = grid.rows()?;
    let dtype = PoseCacheDtype::Int8ConvRot;
    let patch_rows = (rows / frames).try_into()?;
    let columns = WIDTH.try_into()?;
    let key = |i: usize| {
        PoseWindowKey::new(
            sha2::Sha256::digest(i.to_le_bytes()).into(),
            (0..frames as usize).collect(),
            patch_rows,
            columns,
        )
    };
    use sha2::Digest;
    let align = CudaDeviceRuntime::pinned_weight_upload_alignment()?;
    let ceiling = 6usize << 30;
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
        align,
    )?;
    let size = dtype.block_bytes(&key(0)?)?;
    use ferrum_models::wan::animate2::pose_cache::PoseBlockStorage;
    let mut store = HostPoseStorage::new(host.clone(), ProgramValueId::new(block::X)?, dtype);
    if adopt {
        store = store.retain_packed_readbacks();
    }
    let registered = store
        .block_bytes(&key(0)?)?
        .checked_mul(repeats)
        .context("pin limit")?;
    ensure!(
        registered < ceiling,
        "too many windows for the host profile"
    );
    let runner = Runner::with_streams(
        cudnn,
        CudaTensorRuntimeOptions {
            pinned_weight_upload: Some(CudaPinnedWeightUploadConfig {
                minimum_allocation_bytes: align,
                maximum_allocation_bytes: align.try_into()?,
                maximum_registered_bytes: (2 * align).try_into()?,
            }),
            pinned_tensor_input_bytes: Some(registered.try_into()?),
            ..Default::default()
        },
        28u64 << 30,
        2,
    )?;
    let store = store.with_cuda_pinning(runner.runtime.clone())?;
    let mut cache = PoseBranchCache::new(store, 1, registered)?;
    let x = owned(&host, frozen, "block0.pose.input", &[1, rows, WIDTH])?;
    let t = time(frozen, "block0.pose.time_projection")?;
    let pp = block::kv_with_device_cache(0, grid, DevicePosePhase::PopulateInt8)?;
    let mut points = vec![];
    for i in 0..repeats {
        let before_forward = pressure();
        let started = std::time::Instant::now();
        let ports = pp.pose_inputs(cp, &host, x.clone(), &t)?;
        let mut outputs = runner.execute(cp, &pp, &host, ports)?;
        let returned = std::time::Instant::now();
        let before_archive = pressure();
        let start_archive = std::time::Instant::now();
        let PoseCacheSelection::Miss(mut fill) = cache.select(key(i)?)? else {
            anyhow::bail!("duplicate probe window")
        };
        if adopt {
            fill.adopt_packed_outputs(0, &mut outputs)?;
        } else {
            fill.put_packed_outputs(0, &outputs)?;
        }
        fill.commit()?;
        let archive_ms = start_archive.elapsed().as_secs_f64() * 1e3;
        points.push(json!({"index":i,"forward_and_readback_ms":(returned-started).as_secs_f64()*1e3,"archive_ms":archive_ms,"registered_bytes":runner.runtime.pinned_host_registered_bytes(),"before_forward":before_forward,"before_archive":before_archive,"after_archive":pressure()}));
    }
    let warm = block::kv_with_device_cache(0, grid, DevicePosePhase::Reproject)?;
    let warm_ports = warm.resident_pose_inputs(cp, &host, &t)?;
    let consumer = runner.open(
        warm.family().clone(),
        warm.compile_options(),
        ComponentWeightSource::Stored(cp.weight_source()),
        &host,
        ColdPoolInitializationPolicy::OnExecutionAdmission,
    )?;
    let mut first_upload = Vec::new();
    for i in 0..repeats {
        let key = key(i)?;
        let PoseCacheSelection::Hit(hit) = cache.select(key.clone())? else {
            anyhow::bail!("missing packed window")
        };
        let (family, options) = PoseUploadPlan::new(&key, dtype)?.prepare()?;
        let stage = || {
            runner.open(
                family.clone(),
                &options,
                ComponentWeightSource::None,
                &host,
                ColdPoolInitializationPolicy::OnExecutionAdmission,
            )
        };
        let mut uploads =
            PoseWindowUploads::new(&hit, runner.runtime.clone(), [stage()?, stage()?])?;
        for j in 0..3 {
            let run = RunId::new(format!("run.pose.timing.window.{i}.pass.{j}"))?;
            let id = RequestIdentity::new(format!("request.pose.timing.{i}.{j}"))?;
            let request = consumer.begin_request(run.clone(), id.clone(), warm_ports.clone())?;
            let before = pressure();
            let (request, timing) = uploads.submit(0, run, id, request)?.wait_with_timing()?;
            let after = pressure();
            request
                .close()
                .map_err(|e| anyhow::anyhow!("close upload target: {e:?}"))?;
            first_upload.push(json!({"window":i,"pass":j,"worker_ms":timing.worker.as_secs_f64()*1000.,"consumer_wait_ms":timing.consumer_wait.as_secs_f64()*1000.,"before":before,"after":after}));
        }
        uploads.finish()?;
    }
    crate::cuda::close(consumer)?;
    drop(cache);
    ensure!(
        runner.runtime.pinned_host_registered_bytes() == Some(0),
        "cache registration retained after retirement"
    );
    Ok(
        json!({"pose_grid":grid,"layer":0,"payload_bytes":size,"repeats":points,"fresh_staging_uploads":first_upload,"registered_after_drop":0}),
    )
}
fn pressure() -> Value {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let values: Vec<_> = stat
        .rsplit_once(')')
        .map(|(_, v)| v.split_ascii_whitespace().collect())
        .unwrap_or_default();
    let mut s = json!({"process_minor_faults":values.get(7).and_then(|x|x.parse::<u64>().ok()),"process_major_faults":values.get(9).and_then(|x|x.parse::<u64>().ok())});
    let vm = std::fs::read_to_string("/proc/vmstat").unwrap_or_default();
    for l in vm.lines() {
        if let Some((name, v)) = l.split_once(' ') {
            if [
                "pgmajfault",
                "pswpin",
                "pswpout",
                "pgscan_direct",
                "pgscan_kswapd",
                "pgsteal_direct",
                "pgsteal_kswapd",
                "workingset_refault_file",
            ]
            .contains(&name)
            {
                s[name] = json!(v.parse::<u64>().ok());
            }
        }
    }
    for kind in ["cpu", "memory", "io"] {
        if let Ok(v) = std::fs::read_to_string(format!("/proc/pressure/{kind}")) {
            for l in v.lines() {
                if let (Some(t), Some((_, n))) =
                    (l.split_ascii_whitespace().next(), l.rsplit_once("total="))
                {
                    s[format!("{kind}_{t}_stall_us")] = json!(n.parse::<u64>().ok());
                }
            }
        }
    }
    s
}
