use anyhow::Result;
use ferrum_execution::{
    component::{ComponentInitializationConfig, TensorComponentPolicy},
    TensorExecutorConfig,
};
use ferrum_kernels::backend::cuda::{
    vnext_ops::{
        cuda_tensor_runtime_config, cuda_vnext_cutlass_spatial_bf16_provider,
        cuda_vnext_providers_with_policies, CudaCudnnOperation, CudaTensorOperation as Op,
        CudaTensorProviderPolicies,
    },
    vnext_runtime::{CudaCudnnConfig, CudaDeviceRuntime, CudaTensorRuntimeConfig},
};
use ferrum_models::wan::vae::WanVaePlanCache;
use ferrum_models::wan::vae::{
    WanVaeConfig, WanVaeDirection, WanVaeExecution, WanVaeFamily, WanVaePhase,
};
use ferrum_runtime::*;

use std::{path::PathBuf, sync::Arc};

pub(super) struct DeviceOptions {
    pub lib: PathBuf,
    pub deps: Vec<PathBuf>,
    pub bytes: u64,
    pub timing: DeviceTimingMode,
    pub workspace_bytes: u64,
    pub spatial_attention: ferrum_types::SpatialAttentionProfile,
}
pub(super) struct Composition {
    runtime: Arc<CudaDeviceRuntime>,
    plans: WanVaePlanCache<CudaDeviceRuntime>,
    registry: OperationRuntimeRegistry<CudaDeviceRuntime>,
    catalog: CapabilityCatalog,
    policy: TensorComponentPolicy,
    materializers: WeightMaterializerRegistry,
}
impl Composition {
    pub fn new(
        directions: &[(WanVaeConfig, WanVaeDirection)],
        device: &DeviceOptions,
    ) -> Result<Self> {
        let mut commands = 0;
        for &(config, dir) in directions {
            let extent = match dir {
                WanVaeDirection::Encode => config.input_dims(),
                WanVaeDirection::Decode => config.output_dims(),
            };
            for c in [
                config,
                WanVaeConfig::stream_chunk(dir, WanVaePhase::First, extent[2], extent[3])?,
                WanVaeConfig::stream_chunk(dir, WanVaePhase::Continue, extent[2], extent[3])?,
            ] {
                let f = TypedFamilyRegistration::new(WanVaeFamily::new()?).prepare_with_profile(
                    &serde_json::to_value(c)?,
                    &NumericalProfileId::new(WanVaeFamily::PROFILE_ID)
                        .map_err(anyhow::Error::msg)?,
                )?;
                let count = f
                    .program()
                    .blocks()
                    .iter()
                    .map(|b| b.nodes.len())
                    .sum::<usize>();
                commands = commands.max(
                    count
                        .checked_mul(3)
                        .and_then(|n| n.checked_add(32))
                        .ok_or_else(|| anyhow::anyhow!("VAE command count overflow"))?,
                );
            }
        }
        let fused = device.spatial_attention == ferrum_types::SpatialAttentionProfile::CutlassBf16;
        let mut runtime_config =
            cuda_tensor_runtime_config(0, DeviceId::try_from("device.cuda.0".to_owned())?)?;
        if fused {
            runtime_config.capabilities.insert(CapabilityId::new(
                SPATIAL_ATTENTION_FUSED_BF16_CAPABILITY_ID,
            )?);
        }
        let runtime = Arc::new(CudaDeviceRuntime::new_tensor_eager(
            CudaTensorRuntimeConfig {
                device: runtime_config,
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
            workspace_limit_bytes: device.workspace_bytes,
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
            Op::MergeLeadingBatchView,
            Op::SplitLeadingBatch,
            Op::SplitLeadingBatchView,
            Op::NchwToPlaneRows,
            Op::PlaneRowsToNchw,
        ];
        let mut contracts: Vec<Box<dyn OperationContract>> = vec![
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
            Box::new(LeadingBatchBf16Kind::Merge.view_contract()?),
            Box::new(LeadingBatchBf16Kind::Split.contract()?),
            Box::new(LeadingBatchBf16Kind::Split.view_contract()?),
            Box::new(nchw_to_plane_rows_bf16_contract()?),
            Box::new(plane_rows_to_nchw_bf16_contract()?),
        ];
        let (mut providers, _) = cuda_vnext_providers_with_policies(
            &runtime,
            (&cudnn).into(),
            None,
            &[CudaCudnnOperation::Conv2dBf16],
            &ops,
            CudaTensorProviderPolicies {
                spatial_attention: device
                    .spatial_attention
                    .strict_profile()
                    .unwrap_or_default(),
                ..Default::default()
            },
        )?;
        if fused {
            contracts.push(Box::new(spatial_attention_fused_bf16_contract()?));
            providers.push(cuda_vnext_cutlass_spatial_bf16_provider(
                &runtime,
                32 << 20,
            )?);
        }
        let registry = OperationRuntimeRegistry::new(contracts, providers)?;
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
        let policy = TensorComponentPolicy::new(
            device.bytes,
            d.dynamic_storage_profiles.iter().copied().collect(),
        )?;
        let plans = WanVaePlanCache::new(&runtime, &catalog, &policy);
        let plans = if fused {
            plans.with_fused_spatial_attention()
        } else {
            plans
        };
        Ok(Self {
            plans,
            runtime,
            registry,
            catalog,
            policy,
            materializers: mat,
        })
    }
    pub fn execution<'a>(
        &'a self,
        host: &'a HostMemoryAccount,
    ) -> WanVaeExecution<'a, CudaDeviceRuntime> {
        WanVaeExecution {
            runtime: &self.runtime,
            registry: &self.registry,
            catalog: &self.catalog,
            policy: &self.policy,
            materializers: &self.materializers,
            host,
            plans: &self.plans,
        }
    }
}
pub(super) fn init(timing: DeviceTimingMode) -> Result<ComponentInitializationConfig> {
    Ok(ComponentInitializationConfig {
        run_id: "run.wan.vae.init".to_owned().try_into()?,
        request_id: "request.wan.vae.init".to_owned().try_into()?,
        transaction_id: "transaction.wan.vae.init".to_owned().try_into()?,
        static_policy: StaticInitializationPolicy::new(16 << 20, 128)?,
        executor: TensorExecutorConfig {
            device_timing_mode: timing,
            ..Default::default()
        },
    })
}
