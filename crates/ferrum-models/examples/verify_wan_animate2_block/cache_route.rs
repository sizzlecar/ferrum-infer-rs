use super::full_cache::geometry;
use super::*;
use ferrum_execution::component::{ColdPoolInitializationPolicy, TensorComponentSession};
use ferrum_models::wan::animate2::pose_cache::{
    DevicePosePhase, HostPoseStorage, PoseBranchCache, PoseCacheDtype, PoseCacheSelection,
    PosePrefetchTicket, PoseUploadPlan, PoseWindowUploads,
};
use std::io::Write;

/// Run one of the three velocity routes in its own process. Only this route's
/// payload and the current generation/pose residuals stay live.
pub(crate) fn run(
    cp: &WanAnimate2Checkpoint,
    cold: &SafetensorsArchive,
    hot: &SafetensorsArchive,
    cudnn: &Path,
    route: &str,
    output: &Path,
    device_budget: u64,
) -> Result<Value> {
    use safetensors::tensor::{serialize, TensorView};
    let dtype = match route {
        "live" => None,
        "bf16" => Some(PoseCacheDtype::Bf16),
        "int8" => Some(PoseCacheDtype::Int8ConvRot),
        _ => anyhow::bail!("expected live, bf16 or int8 cache route"),
    };
    let (gen, pose, lengths, key) = geometry(cold, hot)?;
    let align = CudaDeviceRuntime::pinned_weight_upload_alignment()?;
    let encoded = dtype.map(|d| d.block_bytes(&key)).transpose()?.unwrap_or(0);
    // Include page alignment and original backing padding on all forty owners.
    let cache_ceiling = encoded
        .checked_add(2 * align)
        .and_then(|n| n.checked_mul(BLOCKS))
        .context("cache extent overflow")?;
    let host_budget = cache_ceiling
        .checked_add(8usize << 30)
        .context("host extent overflow")?;
    let host = HostMemoryAccount::with_allocation_alignment(
        HostMemoryLimits::new(
            host_budget,
            HostMemoryClassLimits {
                input_preprocess_bytes: host_budget,
                output_bytes: host_budget,
                weight_backing_bytes: host_budget,
                transfer_staging_bytes: 256 << 20,
            },
        )?,
        align,
    )?;
    let options = if dtype.is_some() {
        let block_bytes = host.backing_bytes(encoded)?;
        CudaTensorRuntimeOptions {
            pinned_weight_upload: Some(CudaPinnedWeightUploadConfig {
                minimum_allocation_bytes: block_bytes,
                maximum_allocation_bytes: block_bytes.try_into()?,
                maximum_registered_bytes: host_budget.try_into()?,
            }),
            ..Default::default()
        }
    } else {
        CudaTensorRuntimeOptions::default()
    };
    // One upload actor and one ordinary execution/initialization lane.
    let runner = Runner::with_streams(
        cudnn,
        options,
        device_budget,
        if dtype.is_some() { 2 } else { 1 },
    )?;
    let mut report = json!({"cache_hit":false,"route":route,"layers":BLOCKS,"grid":gen,"device_budget":device_budget,"stage_comparisons":{}});
    let mut cache = None;
    if let Some(dtype) = dtype {
        let first =
            full_inputs::project(&runner, cp, &host, cold, gen, pose, lengths, &mut report)?;
        let port = ProgramValueId::new(block::X)?;
        let mut store = PoseBranchCache::new(
            HostPoseStorage::new(host.clone(), port.clone(), dtype)
                .with_cuda_pinning(runner.runtime.clone())?,
            BLOCKS,
            cache_ceiling,
        )?;
        let PoseCacheSelection::Miss(mut fill) = store.select(key.clone())? else {
            anyhow::bail!("unexpected cold cache hit")
        };
        let mut px = first.pose;
        for i in 0..BLOCKS {
            let packed = dtype == PoseCacheDtype::Int8ConvRot;
            if !packed {
                let input = if px.class() == HostMemoryClass::Output {
                    ManagedHostTensor::from_retained_output(
                        port.clone(),
                        key.bf16_spec()?,
                        px.clone(),
                    )?
                } else {
                    ManagedHostTensor::new(port.clone(), key.bf16_spec()?, px.clone())?
                };
                fill.put(i, &input)?;
            }
            if packed || i + 1 < BLOCKS {
                let mut plan = forward_pose(i, pose, lengths)?;
                if packed {
                    plan = plan.with_device_cache(DevicePosePhase::PopulateInt8)?;
                }
                let ports = plan.pose_forward_inputs(
                    cp,
                    &host,
                    px,
                    &first.pose_time,
                    first.pose_context.clone(),
                )?;
                let outputs = runner.execute(cp, &plan, &host, ports)?;
                if packed {
                    fill.put_packed_outputs(i, &outputs)?;
                }
                px = read(&outputs, block::OUTPUT)?;
            }
            eprintln!("filled {route} pose block {i}");
        }
        fill.commit()?;
        report["resident_bytes"] = json!(store.resident_bytes());
        cache = Some(store);
    }
    let hit = match cache.as_mut() {
        None => None,
        Some(c) => match c.select(key.clone())? {
            PoseCacheSelection::Hit(hit) => Some(hit),
            PoseCacheSelection::Miss(_) => anyhow::bail!("completed window missed on warm step"),
        },
    };
    report["cache_hit"] = json!(hit.is_some());
    let next = full_inputs::project(&runner, cp, &host, hot, gen, pose, lengths, &mut report)?;
    let mut px = next.pose;
    let mut gx = next.gen;
    let mut uploads = match (hit.as_ref(), dtype) {
        (Some(h), Some(d)) => {
            let (f, o) = PoseUploadPlan::new(&key, d)?.prepare()?;
            let open = || {
                runner.open(
                    f.clone(),
                    &o,
                    ComponentWeightSource::None,
                    &host,
                    ColdPoolInitializationPolicy::OnExecutionAdmission,
                )
            };
            Some(PoseWindowUploads::new(
                h,
                runner.runtime.clone(),
                [open()?, open()?],
            )?)
        }
        _ => None,
    };
    let submit =
        |i: usize, u: &mut PoseWindowUploads<'_, CudaDeviceRuntime>| -> Result<PrefetchedLayer> {
            let plan = block::kv_with_device_cache(i, pose, DevicePosePhase::Reproject)?;
            let ports = plan.resident_pose_inputs(cp, &host, &next.pose_time)?;
            let component = runner.open(
                plan.family().clone(),
                plan.compile_options(),
                ComponentWeightSource::Stored(cp.weight_source()),
                &host,
                ColdPoolInitializationPolicy::OnExecutionAdmission,
            )?;
            let run = RunId::new("run.wan.pose.upload")?;
            let id = RequestIdentity::new(format!("request.wan.pose.upload.{i}"))?;
            let receiver = component.begin_request(run.clone(), id.clone(), ports.clone())?;
            let transfer = u.submit(i, run, id, receiver)?;
            Ok(PrefetchedLayer {
                component,
                ports,
                transfer,
            })
        };
    let mut pending = uploads.as_mut().map(|u| submit(0, u)).transpose()?;
    for i in 0..BLOCKS {
        let outputs = if let Some(u) = uploads.as_mut() {
            let out = pending
                .take()
                .context("absent pose prefetch")?
                .reproject()?;
            if i + 1 < BLOCKS {
                pending = Some(submit(i + 1, u)?);
            }
            out
        } else {
            let p = forward_pose(i, pose, lengths)?;
            let out = runner.execute(
                cp,
                &p,
                &host,
                p.pose_forward_inputs(cp, &host, px, &next.pose_time, next.pose_context.clone())?,
            )?;
            px = read(&out, block::OUTPUT)?;
            out
        };
        let g = forward_gen(i, gen, lengths, true, 1.0)?;
        let ports = g.generation_inputs(
            cp,
            &host,
            gx,
            &next.gen_time,
            next.gen_context.clone(),
            Some((read(&outputs, block::K)?, read(&outputs, block::V)?)),
            1.0,
        )?;
        gx = read(&runner.execute(cp, &g, &host, ports)?, block::OUTPUT)?;
        eprintln!("completed {route} generation block {i}");
    }
    if let Some(uploads) = uploads {
        uploads.finish()?;
        report["prefetched_layers"] = json!(BLOCKS);
        report["upload_slots"] = json!(2);
    }
    let data = full_inputs::velocity_output(&runner, cp, &host, gen, gx, &next.head_time)?;
    let expected = hot.tensor("velocity")?;
    let shape = vec![
        1,
        16,
        gen.frames as usize,
        gen.height as usize * 2,
        gen.width as usize * 2,
    ];
    ensure!(
        expected.dtype() == safetensors::Dtype::BF16
            && expected
                .shape()
                .iter()
                .copied()
                .eq(shape.iter().map(|n| *n as u64)),
        "unexpected hot velocity"
    );
    report["vs_frozen"] = measure(&data, expected.bytes())?;
    let view = TensorView::new(safetensors::Dtype::BF16, shape, data.bytes())?;
    let bytes = serialize([("velocity", view)], &None)?;
    let mut f = std::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(output)?;
    f.write_all(&bytes)?;
    f.sync_all()?;
    Ok(report)
}

struct PrefetchedLayer {
    transfer: PosePrefetchTicket<CudaDeviceRuntime>,
    component: TensorComponentSession<CudaDeviceRuntime>,
    ports: Vec<ManagedHostTensor>,
}
impl PrefetchedLayer {
    fn reproject(self) -> Result<Vec<TensorExecutionOutput>> {
        let Self {
            component,
            ports,
            transfer,
        } = self;
        let mut request = transfer.wait()?;
        let out = request.execute(ports)?;
        request.close()?;
        let closed = component
            .close()
            .map_err(|e| anyhow::anyhow!("close cached K/V: {:?}", e.failure()))?;
        ensure!(
            matches!(closed, PlanRuntimeCloseOutcome::Closed(_)),
            "cache consumer retains device owners"
        );
        Ok(out)
    }
}
