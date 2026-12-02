use anyhow::{bail, ensure, Result};
use ferrum_execution::{
    component::{
        CompiledTensorComponent, ComponentInitializationConfig, ComponentWeightSource,
        TensorComponentPolicy, TensorComponentSession,
    },
    TensorExecutionOutput, TensorExecutorConfig,
};
use ferrum_kernels::backend::cuda::{
    vnext_ops::{
        cuda_tensor_runtime_config, cuda_vnext_tensor_providers_with_cudnn_selection,
        CudaCudnnOperation, CudaTensorOperation as Op,
    },
    vnext_runtime::{CudaCudnnConfig, CudaDeviceRuntime, CudaTensorRuntimeConfig},
};
use ferrum_models::wan::vae::{WanVaeCheckpoint, WanVaeConfig, WanVaeDirection, WanVaeFamily};
use ferrum_runtime::*;
use serde_json::{json, Value};
use std::{path::PathBuf, sync::Arc};

pub(super) struct DeviceOptions {
    pub lib: PathBuf,
    pub deps: Vec<PathBuf>,
    pub bytes: u64,
}
pub(super) struct Session {
    session: TensorComponentSession<CudaDeviceRuntime>,
    plan_hash: Value,
    maps: Vec<ManagedHostTensor>,
}
impl Session {
    pub(super) fn open(
        config: &WanVaeConfig,
        checkpoint: &WanVaeCheckpoint<'_>,
        host: &HostMemoryAccount,
        device: &DeviceOptions,
    ) -> Result<Self> {
        let family = TypedFamilyRegistration::new(WanVaeFamily::new()?).prepare_with_profile(
            &serde_json::to_value(config)?,
            &NumericalProfileId::new(WanVaeFamily::PROFILE_ID).map_err(anyhow::Error::msg)?,
        )?;
        let commands = family
            .program()
            .blocks()
            .iter()
            .map(|b| b.nodes.len())
            .sum::<usize>()
            .checked_mul(3)
            .and_then(|v| v.checked_add(32))
            .ok_or_else(|| anyhow::anyhow!("CUDA command count overflow"))?;
        let runtime = Arc::new(CudaDeviceRuntime::new_tensor_eager(
            CudaTensorRuntimeConfig {
                device: cuda_tensor_runtime_config(
                    0,
                    DeviceId::try_from("device.cuda.0".to_owned())?,
                )?,
                usable_memory_bytes: device.bytes,
                bootstrap_memory_bytes: 384 << 20,
                stream_memory_bytes: 32 << 20,
                maximum_streams: 1,
                maximum_in_flight_per_stream: 1,
                maximum_commands_per_submission: commands,
                opaque_memory_profile: "wan.vae.bf16.validation".into(),
            },
        )?);
        let cudnn = CudaCudnnConfig {
            library_path: device.lib.clone(),
            dependency_libraries: device.deps.clone(),
            opaque_memory_bytes: 256 << 20,
            workspace_limit_bytes: 256 << 20,
            opaque_memory_profile: "wan.vae.conv2d.bf16.validation".into(),
        };
        let ops = [
            Op::ChannelL2Norm,
            Op::ChannelL2NormImage,
            Op::SiluNchw,
            Op::PlainResidualAddNchw,
            Op::SpatialAttention,
            Op::SpatialUpsampleGather,
            Op::RowIndexGather,
            Op::BatchedRowConcat,
            Op::MergeLeadingBatch,
            Op::SplitLeadingBatch,
            Op::NchwToPlaneRows,
            Op::PlaneRowsToNchw,
        ];
        let registry = OperationRuntimeRegistry::new(
            vec![
                Box::new(conv2d_bf16_contract()?),
                Box::new(channel_l2_norm_bf16_contract()?),
                Box::new(channel_l2_norm_image_bf16_contract()?),
                Box::new(silu_nchw_bf16_contract()?),
                Box::new(plain_residual_add_nchw_bf16_contract()?),
                Box::new(spatial_attention_bf16_contract()?),
                Box::new(spatial_upsample_gather_bf16_contract()?),
                Box::new(row_index_gather_or_zero_bf16_contract()?),
                Box::new(batched_row_concat_bf16_contract()?),
                Box::new(LeadingBatchBf16Kind::Merge.contract()?),
                Box::new(LeadingBatchBf16Kind::Split.contract()?),
                Box::new(nchw_to_plane_rows_bf16_contract()?),
                Box::new(plane_rows_to_nchw_bf16_contract()?),
            ],
            cuda_vnext_tensor_providers_with_cudnn_selection(
                &runtime,
                &cudnn,
                None,
                &[CudaCudnnOperation::Conv2dBf16],
                &ops,
            )?,
        )?;
        let d = runtime.descriptor();
        let mat = WeightMaterializerRegistry::identity_only()?;
        let engine = EngineProviderDescriptor::new(
            "provider.engine.cuda.wan.vae".to_owned().try_into()?,
            ContractVersion::new(1, 0),
            d.runtime_implementation_fingerprint.clone(),
            d.id.clone(),
            d.capabilities.clone(),
        )?;
        let catalog = mat.augment_catalog(registry.capability_catalog(d.clone(), vec![engine])?)?;
        let compiled = CompiledTensorComponent::compile(
            family,
            &registry,
            &catalog,
            &TensorComponentPolicy::new(
                device.bytes,
                d.dynamic_storage_profiles.iter().copied().collect(),
            )?,
            &mat,
            &config.compile_options()?,
        )?;
        let source = checkpoint.weight_source(config, host)?;
        let maps = config.temporal_inputs(host)?;
        let session = compiled
            .initialize(
                runtime,
                host.clone(),
                ComponentWeightSource::Stored(&source),
                ComponentInitializationConfig {
                    run_id: "run.wan.vae.init".to_owned().try_into()?,
                    request_id: "request.wan.vae.init".to_owned().try_into()?,
                    transaction_id: "transaction.wan.vae.init".to_owned().try_into()?,
                    static_policy: StaticInitializationPolicy::new(16 << 20, 128)?,
                    executor: TensorExecutorConfig::default(),
                },
            )
            .map_err(|e| anyhow::anyhow!("initializing Wan VAE: {e:?}"))?;
        Ok(Self {
            session,
            plan_hash: json!(compiled.executable().execution_plan().plan_hash()),
            maps,
        })
    }
    pub(super) fn execute(
        &mut self,
        chunk: u64,
        frames: ManagedHostTensor,
        history: &[ManagedHostTensor],
    ) -> Result<Vec<TensorExecutionOutput>> {
        let mut inputs = self.maps.clone();
        inputs.push(frames);
        inputs.extend_from_slice(history);
        self.session
            .execute(
                format!("run.wan.vae.forward.{chunk}").try_into()?,
                format!("request.wan.vae.forward.{chunk}").try_into()?,
                inputs,
            )
            .map_err(|e| anyhow::anyhow!("executing Wan VAE: {e}"))
    }
    pub(super) fn close(self) -> Result<Value> {
        let released = match self
            .session
            .close()
            .map_err(|e| anyhow::anyhow!("closing Wan VAE: {:?}", e.failure()))?
        {
            PlanRuntimeCloseOutcome::Closed(r) => r.released_static_resources(),
            PlanRuntimeCloseOutcome::Referenced { strong_count, .. } => {
                bail!("Wan VAE retains {strong_count} device owners")
            }
        };
        Ok(json!({"released_static_resources":released,"plan_hash":self.plan_hash}))
    }
}

pub(super) fn read(
    config: &WanVaeConfig,
    dir: WanVaeDirection,
    output: &[TensorExecutionOutput],
) -> Result<Vec<f32>> {
    let primary = output
        .iter()
        .find(|o| o.value_id().as_str() == config.output_id())
        .ok_or_else(|| anyhow::anyhow!("missing primary VAE output"))?;
    let n = usize::try_from(config.output_dims().iter().product::<u64>())?;
    let mut actual = vec![0.; n];
    match dir {
        WanVaeDirection::Encode => config.output_ncthw(primary, &mut actual)?,
        WanVaeDirection::Decode => config.decoder_rgb_output(primary, &mut actual)?,
    }
    Ok(actual)
}
pub(super) fn execute(
    config: &WanVaeConfig,
    dir: WanVaeDirection,
    checkpoint: &WanVaeCheckpoint<'_>,
    host: &HostMemoryAccount,
    frames: ManagedHostTensor,
    device: &DeviceOptions,
) -> Result<(Vec<f32>, Value)> {
    let mut session = Session::open(config, checkpoint, host, device)?;
    let outputs = session.execute(0, frames, &[])?;
    ensure!(outputs.len() == 1, "expected one whole-clip output");
    let actual = read(config, dir, &outputs)?;
    drop(outputs);
    Ok((actual, session.close()?))
}
