//! Exercise two outstanding host uploads, cancellation and eviction under an
//! exact pinned-byte ceiling. A replacement window must reuse the same budget.
use super::*;
use ferrum_execution::component::ColdPoolInitializationPolicy;
use ferrum_models::wan::animate2::pose_cache::{
    DevicePosePhase, HostPoseStorage, PoseBranchCache, PoseCacheDtype, PoseCacheHit,
    PoseCacheSelection, PoseUploadLane, PoseUploadPlan, PoseWindowKey,
};
pub(crate) fn run(
    cp: &WanAnimate2Checkpoint,
    source: &SafetensorsArchive,
    cudnn: &Path,
    dtype: PoseCacheDtype,
) -> Result<Value> {
    let (_, pose, _, key) = full_cache::geometry(source, source)?;
    let align = CudaDeviceRuntime::pinned_weight_upload_alignment()?;
    let ceiling = 2usize << 30;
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
    let physical = host.backing_bytes(dtype.block_bytes(&key)?)?;
    let two = physical.checked_mul(2).context("two cache slots")?;
    let runner = Runner::with_streams(
        cudnn,
        CudaTensorRuntimeOptions {
            pinned_weight_upload: Some(CudaPinnedWeightUploadConfig {
                minimum_allocation_bytes: align,
                maximum_allocation_bytes: align.try_into()?,
                maximum_registered_bytes: (align * 2).try_into()?,
            }),
            pinned_tensor_input_bytes: Some(two.try_into()?),
            ..Default::default()
        },
        8u64 << 30,
        2,
    )?;
    let x = owned(
        &host,
        source,
        "block0.pose.input",
        &[1, pose.rows()?, WIDTH],
    )?;
    let xid = ProgramValueId::new(block::X)?;
    let sample = ManagedHostTensor::new(xid.clone(), key.bf16_spec()?, x)?;
    let t = time(source, "block0.pose.time_projection")?;
    let k = block::kv_with_device_cache(0, pose, DevicePosePhase::Reproject)?;
    let open_kv = || {
        runner.open(
            k.family().clone(),
            k.compile_options(),
            ComponentWeightSource::Stored(cp.weight_source()),
            &host,
            ColdPoolInitializationPolicy::OnExecutionAdmission,
        )
    };
    // Each live layer has its own single-request component in the product.
    let kv = [open_kv()?, open_kv()?];
    let inputs = k.resident_pose_inputs(cp, &host, &t)?;
    let base = host.usage()?.allocated_bytes();
    let storage =
        HostPoseStorage::new(host.clone(), xid, dtype).with_cuda_pinning(runner.runtime.clone())?;
    let mut cache = PoseBranchCache::new(storage, 2, two)?;
    let PoseCacheSelection::Miss(mut fill) = cache.select(key.clone())? else {
        anyhow::bail!("initial cache hit")
    };
    fill.put(0, &sample)?;
    fill.put(1, &sample)?;
    fill.commit()?;
    let filled = runner.runtime.pinned_host_registered_bytes();
    ensure!(
        filled == Some(two),
        "expected exactly two registered cache payloads"
    );
    let PoseCacheSelection::Hit(hit) = cache.select(key.clone())? else {
        anyhow::bail!("cache miss")
    };
    let upload_plan = PoseUploadPlan::new(&key, dtype)?;
    let (f, o) = upload_plan.prepare()?;
    let stage = || {
        runner.open(
            f.clone(),
            &o,
            ComponentWeightSource::None,
            &host,
            ColdPoolInitializationPolicy::OnExecutionAdmission,
        )
    };
    let stream = ferrum_execution::TensorSerialActor::new(runner.runtime.clone())
        .map_err(|e| anyhow::anyhow!("cache upload stream: {e:?}"))?;
    let mut uploads = PoseUploadLane::new(
        upload_plan,
        std::sync::Arc::new(std::sync::Mutex::new(stream)),
        [stage()?, stage()?],
    )?;
    let enqueue = |layer: usize,
                   window: &PoseCacheHit<'_, HostPoseStorage>,
                   uploads: &mut PoseUploadLane<CudaDeviceRuntime>|
     -> Result<_> {
        let run = RunId::new("run.wan.pose.cancel")?;
        let id = RequestIdentity::new(format!("request.wan.pose.cancel.{layer}"))?;
        let target = kv[layer].begin_request(run.clone(), id.clone(), inputs.clone())?;
        Ok(uploads.submit(window, layer, run, id, target)?)
    };
    let project = |layer,
                   window: &PoseCacheHit<'_, HostPoseStorage>,
                   uploads: &mut PoseUploadLane<CudaDeviceRuntime>|
     -> Result<_> {
        use sha2::{Digest, Sha256};
        let mut request = enqueue(layer, window, uploads)?.wait()?;
        let outputs = request.execute(inputs.clone())?;
        let hashes: Vec<_> = outputs
            .iter()
            .map(|v| Sha256::digest(v.bytes().bytes()))
            .collect();
        ensure!(hashes.len() == 2, "pose reprojection must expose K and V");
        request.close()?;
        Ok(hashes)
    };
    let first = enqueue(0, &hit, &mut uploads)?;
    let second = enqueue(1, &hit, &mut uploads)?;
    first.cancel()?;
    drop(second);
    let original = project(0, &hit, &mut uploads)?;
    ensure!(
        runner.runtime.pinned_host_registered_bytes() == Some(two),
        "cancelling a read changed live cache storage"
    );
    let next = PoseWindowKey::new(
        [0x5a; 32],
        (0..pose.frames as usize).collect(),
        key.rows() / pose.frames as usize,
        key.hidden(),
    )?;
    let PoseCacheSelection::Miss(mut replacement) = cache.select(next.clone())? else {
        anyhow::bail!("replacement window unexpectedly hit")
    };
    let after_evict = runner.runtime.pinned_host_registered_bytes();
    ensure!(
        after_evict == Some(0) && host.usage()?.allocated_bytes() == base,
        "evicted owners remain charged"
    );
    replacement.put(0, &sample)?;
    let zeros = host
        .allocate_zeroed(HostMemoryClass::InputPreprocess, sample.bytes().len())?
        .freeze();
    let zero_input =
        ManagedHostTensor::new(ProgramValueId::new(block::X)?, key.bf16_spec()?, zeros)?;
    replacement.put(1, &zero_input)?;
    drop(zero_input);
    replacement.commit()?;
    ensure!(
        runner.runtime.pinned_host_registered_bytes() == Some(two),
        "replacement did not reclaim both registrations"
    );
    let PoseCacheSelection::Hit(replaced) = cache.select(next)? else {
        anyhow::bail!("replacement was not committed")
    };
    ensure!(
        original == project(0, &replaced, &mut uploads)?,
        "same cache bytes produced different K/V after eviction"
    );
    ensure!(
        original != project(1, &replaced, &mut uploads)?,
        "upload lane reused evicted cache bytes"
    );
    uploads.finish()?;
    drop(cache);
    ensure!(
        runner.runtime.pinned_host_registered_bytes() == Some(0)
            && host.usage()?.allocated_bytes() == base,
        "teardown left charged cache storage"
    );
    for session in kv {
        ensure!(
            matches!(
                session.close().map_err(|e| anyhow::anyhow!(
                    "close cancellation verifier: {:?}",
                    e.failure()
                ))?,
                PlanRuntimeCloseOutcome::Closed(_)
            ),
            "consumer retained after cancel"
        );
    }
    Ok(
        json!({"dtype":dtype,"cancelled_transfers":2,"registered_after_fill":filled,"registered_after_evict":after_evict,"registered_after_drop":runner.runtime.pinned_host_registered_bytes(),"host_cache_bytes_after_drop":host.usage()?.allocated_bytes().saturating_sub(base)}),
    )
}
