use anyhow::{ensure, Context, Result};
use ferrum_execution::{
    component::{
        CompiledTensorComponent, ComponentInitializationConfig, ComponentWeightSource,
        TensorComponentPolicy, TensorComponentSession,
    },
    TensorExecutionOutput, TensorExecutorConfig,
};
use ferrum_kernels::backend::cuda::{
    vnext_ops::{
        cuda_tensor_runtime_config, cuda_vnext_tensor_providers, CudaTensorOperation as Op,
    },
    vnext_runtime::{CudaDeviceRuntime, CudaTensorRuntimeConfig},
};
use ferrum_models::wan::{
    animate2::{
        block,
        pose_cache::{
            DevicePosePhase, DevicePoseStorage, PoseBranchCache, PoseCacheSelection,
            ResidentPoseBlock, ResidentPoseHandoff,
        },
        WanAnimate2Checkpoint, WanBlockPlan, HEADS, HEAD_DIM, WIDTH,
    },
    rope::WanPatchGrid,
};
use ferrum_quantization::SafetensorsArchive;
use ferrum_runtime::*;
use half::bf16;
use serde_json::{json, Value};
use std::sync::Arc;

pub(super) fn compare(
    cp: &WanAnimate2Checkpoint,
    reference: &SafetensorsArchive,
    probe: Option<&super::cache::CacheProbe<'_>>,
) -> Result<Value> {
    let src = reference.tensor("dit.x")?;
    let [1, 36, frames, height, width] = *src.shape() else {
        anyhow::bail!("expected a single [1,36,T,H,W] DiT input")
    };
    ensure!(
        frames >= 2 && height % 2 == 0 && width % 2 == 0,
        "invalid capture patch grid"
    );
    let grid = WanPatchGrid {
        frames: (frames - 1).try_into()?,
        height: (height / 2).try_into()?,
        width: (width / 2).try_into()?,
    };
    let rows = grid.rows()?;
    let layer = 0;
    let branch = if reference.tensor_names().any(|n| n == "block0.hit.input") {
        "block0.hit"
    } else {
        "block0.pose"
    };
    let host = HostMemoryAccount::new(HostMemoryLimits::new(
        3 << 30,
        HostMemoryClassLimits {
            input_preprocess_bytes: 2 << 30,
            transfer_staging_bytes: 64 << 20,
            output_bytes: 1 << 30,
            weight_backing_bytes: 1 << 30,
        },
    )?);
    let input = reference.tensor(&format!("{branch}.input"))?;
    ensure!(
        input.dtype() == safetensors::Dtype::BF16 && input.shape() == [1, rows, WIDTH],
        "invalid reference pose input"
    );
    let device_cache = probe.filter(|p| p.device);
    let phase = if let Some(probe) = device_cache {
        DevicePosePhase::reproject_for(probe.dtype)
    } else {
        DevicePosePhase::Direct
    };
    let plan = block::kv_with_device_cache(layer, grid, phase)?;
    let time = time_projection(reference, branch)?;
    let budget = 4u64 << 30;
    let runtime = Arc::new(CudaDeviceRuntime::new_tensor_eager(
        CudaTensorRuntimeConfig {
            device: cuda_tensor_runtime_config(0, DeviceId::new("device.cuda.0")?)?,
            usable_memory_bytes: budget,
            bootstrap_memory_bytes: 256 << 20,
            stream_memory_bytes: 32 << 20,
            maximum_streams: if device_cache.is_some() { 3 } else { 1 },
            maximum_in_flight_per_stream: 1,
            maximum_commands_per_submission: 256,
            opaque_memory_profile: "wan.animate2.block.verification".into(),
        },
    )?);
    let providers = cuda_vnext_tensor_providers(
        &runtime,
        &[
            Op::AffineLayerNorm,
            Op::RowGather,
            Op::AddcmulFma,
            Op::RowRmsNormSingleRound,
            Op::LayerNormF32,
            Op::CastBf16ToF32,
            Op::CastF32ToBf16,
            Op::AdjacentRope,
            Op::ComfyConvRotW8A8Bias,
            Op::ComfyPackRows,
            Op::ComfyUnpackRows,
        ],
    )?;
    let registry = OperationRuntimeRegistry::new(
        vec![
            Box::new(affine_layer_norm_bf16_contract()?),
            Box::new(row_gather_bf16_contract()?),
            Box::new(addcmul_fma_bf16_contract()?),
            Box::new(row_rms_norm_single_round_bf16_contract()?),
            Box::new(layer_norm_f32_contract()?),
            Box::new(cast_bf16_to_f32_contract()?),
            Box::new(cast_f32_to_bf16_contract()?),
            Box::new(adjacent_rope_bf16_contract()?),
            Box::new(comfy_convrot_w8a8_bias_bf16_contract()?),
            Box::new(ComfyConvRotRowOperation::Pack.contract()?),
            Box::new(ComfyConvRotRowOperation::Unpack.contract()?),
        ],
        providers,
    )?;
    let mat = WeightMaterializerRegistry::identity_only()?;
    let desc = runtime.descriptor();
    let engine = EngineProviderDescriptor::new(
        ProviderId::new("provider.engine.wan.block")?,
        ContractVersion::new(1, 0),
        desc.runtime_implementation_fingerprint.clone(),
        desc.id.clone(),
        desc.capabilities.clone(),
    )?;
    let catalog = mat.augment_catalog(registry.capability_catalog(desc.clone(), vec![engine])?)?;
    let policy = TensorComponentPolicy::new(
        budget,
        desc.dynamic_storage_profiles.iter().copied().collect(),
    )?;
    let initialize = |plan: &WanBlockPlan| -> Result<TensorComponentSession<CudaDeviceRuntime>> {
        let compiled = CompiledTensorComponent::compile(
            plan.family().clone(),
            &registry,
            &catalog,
            &policy,
            &mat,
            plan.compile_options(),
        )?;
        compiled
            .initialize(
                runtime.clone(),
                host.clone(),
                ComponentWeightSource::Stored(cp.weight_source()),
                ComponentInitializationConfig {
                    run_id: RunId::new("run.wan.block.init")?,
                    request_id: RequestIdentity::new("request.wan.block.init")?,
                    transaction_id: TransactionId::new("transaction.wan.block.init")?,
                    static_policy: StaticInitializationPolicy::new(8 << 20, 64)?,
                    executor: TensorExecutorConfig::default(),
                },
            )
            .map_err(|e| anyhow::anyhow!("initialize Wan block: {e:?}"))
    };
    let mut session = initialize(&plan)?;
    let (outputs, cache_report) = if let Some(probe) = device_cache {
        let key = super::cache::window_key(probe, reference, grid)?;
        let bytes = probe.dtype.block_bytes(&key)?;
        let mut cache = PoseBranchCache::new(DevicePoseStorage::new(probe.dtype), 1, bytes)?;
        let cold_plan =
            block::kv_with_device_cache(layer, grid, DevicePosePhase::populate_for(probe.dtype))?;
        let mut producer = initialize(&cold_plan)?;
        let cold = probe.cold.tensor("block0.pose.input")?;
        ensure!(
            cold.dtype() == safetensors::Dtype::BF16 && cold.shape() == [1, rows, WIDTH],
            "invalid cold pose input"
        );
        let mut x = host.allocate_zeroed(HostMemoryClass::InputPreprocess, cold.bytes().len())?;
        x.as_mut().copy_from_slice(cold.bytes());
        let cold_inputs = cold_plan.pose_inputs(
            cp,
            &host,
            x.freeze(),
            &time_projection(probe.cold, "block0.pose")?,
        )?;
        let warm = || plan.resident_pose_inputs(cp, &host, &time);
        let PoseCacheSelection::Miss(mut fill) = cache.select(key.clone())? else {
            anyhow::bail!("unexpected initial hit")
        };
        let (state, cold_kv) = ResidentPoseBlock::populate_encoded(
            key.clone(),
            layer,
            probe.dtype,
            ResidentPoseHandoff {
                producer: &mut producer,
                consumer: &session,
                cold_inputs,
                warm_inputs: warm()?,
                run_id: RunId::new("run.wan.block.cache")?,
                request_id: RequestIdentity::new("request.wan.block.cache")?,
            },
        )?;
        ensure!(
            cold_kv.len() == 2,
            "cold D2D pose payload crossed a host output boundary"
        );
        fill.put(layer, &state)?;
        fill.commit()?;
        drop((state, cold_kv));
        close(producer)?;
        let PoseCacheSelection::Hit(hit) = cache.select(key)? else {
            anyhow::bail!("resident state missing")
        };
        let outputs = hit.take(layer)?.reproject(warm()?)?;
        (
            outputs,
            Some(
                json!({"storage":"gpu","dtype":format!("{:?}",probe.dtype),"resident_bytes":cache.resident_bytes(),"state_mappings":ferrum_models::wan::animate2::pose_cache::device_pose_mappings(probe.dtype)?.len()}),
            ),
        )
    } else {
        let (x, cache) = match probe {
            Some(probe) => {
                let (x, report) = super::cache::read(probe, reference, &host, grid)?;
                (x, Some(report))
            }
            None => {
                let mut x =
                    host.allocate_zeroed(HostMemoryClass::InputPreprocess, input.bytes().len())?;
                x.as_mut().copy_from_slice(input.bytes());
                (x.freeze(), None)
            }
        };
        let inputs = plan.pose_inputs(cp, &host, x, &time)?;
        let outputs = session
            .execute(
                RunId::new("run.wan.block.forward")?,
                RequestIdentity::new("request.wan.block.forward")?,
                inputs,
            )
            .map_err(|e| anyhow::anyhow!("execute Wan block: {e:?}"))?;
        (outputs, cache)
    };
    let mut report = json!({"layer":layer,"branch":branch,"grid":grid,"plan_hash":session.executable().execution_plan().plan_hash()});
    if let Some(cache) = cache_report {
        report["cache"] = cache;
    }
    for (id, suffix) in [(block::K, "k"), (block::V, "v")] {
        let got = outputs
            .iter()
            .find(|o| o.value_id().as_str() == id)
            .context("missing K/V port")?;
        let want = reference.tensor(&format!("{branch}.{suffix}"))?;
        ensure!(
            want.dtype() == safetensors::Dtype::BF16 && want.shape() == [1, rows, HEADS, HEAD_DIM],
            "unexpected {suffix} capture axes or type"
        );
        report[suffix] = metrics(got, rows, want.bytes())?;
    }
    close(session)?;
    Ok(report)
}
fn time_projection(reference: &SafetensorsArchive, branch: &str) -> Result<Vec<bf16>> {
    let e = reference.tensor(&format!("{branch}.time_projection"))?;
    ensure!(
        e.dtype() == safetensors::Dtype::BF16 && e.shape() == [1, 1, 6, WIDTH],
        "invalid pose time projection"
    );
    Ok(e.bytes()
        .chunks_exact(2)
        .map(|b| bf16::from_le_bytes([b[0], b[1]]))
        .collect())
}
pub(super) fn close(session: TensorComponentSession<CudaDeviceRuntime>) -> Result<()> {
    ensure!(
        matches!(
            session
                .close()
                .map_err(|e| anyhow::anyhow!("close Wan block: {:?}", e.failure()))?,
            PlanRuntimeCloseOutcome::Closed(_)
        ),
        "Wan block retained device owners"
    );
    Ok(())
}
fn metrics(got: &TensorExecutionOutput, rows: u64, want: &[u8]) -> Result<Value> {
    ensure!(
        got.tensor().element_type() == ElementType::Bf16
            && got.tensor().dimensions() == [rows, WIDTH]
            && got.bytes().len() == want.len(),
        "wrong Wan readback extent"
    );
    let mut d = 0.;
    let mut xx = 0.;
    let mut yy = 0.;
    let mut xy = 0.;
    let mut max = 0f64;
    for (a, b) in got
        .bytes()
        .bytes()
        .chunks_exact(2)
        .zip(want.chunks_exact(2))
    {
        let x = f64::from(bf16::from_le_bytes(a.try_into()?).to_f32());
        let y = f64::from(bf16::from_le_bytes(b.try_into()?).to_f32());
        ensure!(x.is_finite() && y.is_finite(), "nonfinite Wan hidden state");
        d += (x - y).powi(2);
        xx += x * x;
        yy += y * y;
        xy += x * y;
        max = max.max((x - y).abs());
    }
    ensure!(xx > 0. && yy > 0., "zero Wan hidden state");
    Ok(
        json!({"elements":want.len()/2,"max_abs":max,"relative_l2":(d/yy).sqrt(),"cosine":xy/(xx*yy).sqrt()}),
    )
}
