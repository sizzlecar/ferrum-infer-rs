use anyhow::{ensure, Context, Result};
use ferrum_execution::{
    component::{
        CompiledTensorComponent, ComponentInitializationConfig, ComponentWeightSource,
        TensorComponentPolicy,
    },
    TensorExecutionOutput, TensorExecutorConfig,
};
use ferrum_kernels::backend::cuda::{
    vnext_ops::{
        cuda_tensor_runtime_config, cuda_tensor_runtime_config_enable_cutlass_int8_fused_output,
        cuda_vnext_sage_dense_provider, cuda_vnext_sage_dense_shared_prefix_provider,
        cuda_vnext_tensor_providers_with_cudnn_and_fused_convrot, CudaConvRotFusedOutputConfig,
        CudaCudnnOperation, CudaSageDenseConfig, CudaTensorOperation as Op,
    },
    vnext_runtime::{
        CudaCudnnConfig, CudaDeviceRuntime, CudaPinnedWeightUploadConfig, CudaTensorRuntimeConfig,
        CudaTensorRuntimeOptions, CudnnSdpaPlanPolicy,
    },
};
use ferrum_models::wan::{
    animate2::{
        block, forward_gen, forward_pose, ContextLengths, WanAnimate2Checkpoint, WanBlockPlan,
        BLOCKS, WIDTH,
    },
    rope::WanPatchGrid,
};
use ferrum_quantization::SafetensorsArchive;
use ferrum_runtime::*;
use ferrum_types::WanAttentionProfile;
use half::bf16;
use serde_json::{json, Value};
use std::{path::Path, sync::Arc};
#[path = "full_cache.rs"]
mod full_cache;
#[path = "full_inputs.rs"]
mod full_inputs;
pub(super) use full_cache::run as run_cache;
#[path = "cache_route.rs"]
mod cache_route;
pub(super) use cache_route::run as run_cache_route;
#[path = "cache_memory.rs"]
mod cache_memory;
pub(super) use cache_memory::run as describe_cache_plans;
#[path = "cache_retirement.rs"]
mod cache_retirement;
pub(super) use cache_retirement::run as verify_cache_retirement;
#[path = "window_fill.rs"]
mod window_fill;
pub(super) use window_fill::run as verify_window_fill;
#[path = "archive_timing.rs"]
mod archive_timing;
pub(super) use archive_timing::run as profile_archive;
struct Runner {
    runtime: Arc<CudaDeviceRuntime>,
    registry: OperationRuntimeRegistry<CudaDeviceRuntime>,
    catalog: CapabilityCatalog,
    mat: WeightMaterializerRegistry,
    policy: TensorComponentPolicy,
}
impl Runner {
    fn new(cudnn: &Path) -> Result<Self> {
        Self::with_options(cudnn, CudaTensorRuntimeOptions::default())
    }
    fn with_options(cudnn: &Path, options: CudaTensorRuntimeOptions) -> Result<Self> {
        Self::with_budget(cudnn, options, 8u64 << 30)
    }
    fn with_budget(cudnn: &Path, options: CudaTensorRuntimeOptions, budget: u64) -> Result<Self> {
        Self::with_streams(cudnn, options, budget, 1)
    }
    fn with_streams(
        cudnn: &Path,
        options: CudaTensorRuntimeOptions,
        budget: u64,
        maximum_streams: usize,
    ) -> Result<Self> {
        Self::for_attention(
            cudnn,
            options,
            budget,
            maximum_streams,
            WanAttentionProfile::Bf16Sdpa,
            false,
        )
    }
    fn for_attention(
        cudnn: &Path,
        options: CudaTensorRuntimeOptions,
        budget: u64,
        maximum_streams: usize,
        attention: WanAttentionProfile,
        fused_w8: bool,
    ) -> Result<Self> {
        let mut device = cuda_tensor_runtime_config(0, DeviceId::new("device.cuda.0")?)?;
        if fused_w8 {
            ensure!(
                ferrum_kernels::backend::cuda::vnext_ops::cuda_cutlass_int8_fused_output_has_bias(),
                "cutlass_fused requires the locked ConvRot bias ABI"
            );
            cuda_tensor_runtime_config_enable_cutlass_int8_fused_output(&mut device)?;
        }
        if attention == WanAttentionProfile::SageDenseV1 {
            device
                .capabilities
                .insert(CapabilityId::new(SAGE_DENSE_ATTENTION_BF16_CAPABILITY_ID)?);
            device.capabilities.insert(CapabilityId::new(
                SAGE_DENSE_SHARED_PREFIX_ATTENTION_BF16_CAPABILITY_ID,
            )?);
        }
        let runtime = Arc::new(CudaDeviceRuntime::new_tensor_eager_with_options(
            CudaTensorRuntimeConfig {
                device,
                usable_memory_bytes: budget,
                bootstrap_memory_bytes: 384 << 20,
                stream_memory_bytes: 64 << 20,
                maximum_streams,
                maximum_in_flight_per_stream: 1,
                maximum_commands_per_submission: 2048,
                opaque_memory_profile: "wan.animate2.dual_block.verification".into(),
            },
            options,
        )?);
        let config = CudaCudnnConfig {
            library_path: cudnn.canonicalize()?,
            dependency_libraries: vec![],
            opaque_memory_bytes: 256 << 20,
            workspace_limit_bytes: 512 << 20,
            opaque_memory_profile: "wan.block.cudnn".into(),
        };
        let sdpa = CudnnSdpaPlanPolicy {
            maximum_plans: 64,
            maximum_live_bindings: 512,
            opaque_memory_bytes: 256 << 20,
            workspace_limit_bytes: 512 << 20,
        };
        let mut providers = cuda_vnext_tensor_providers_with_cudnn_and_fused_convrot(
            &runtime,
            &config,
            Some(sdpa),
            &[
                CudaCudnnOperation::CrossAttentionBf16,
                CudaCudnnOperation::SharedPrefixAttentionBf16,
            ],
            &[
                Op::AffineLayerNorm,
                Op::LayerNormF32,
                Op::RowGather,
                Op::BatchedRowConcat,
                Op::AddcmulFma,
                Op::RowRmsNormSingleRound,
                Op::AdjacentRope,
                Op::ComfyConvRotW8A8Bias,
                Op::ComfyUnpackRows,
                Op::ComfyPackRows,
                Op::ComfyConvRotGeluTanhW8A8Bias,
                Op::PlainResidualAdd,
                Op::CastBf16ToF32,
                Op::CastF32ToBf16,
                Op::MultiplyF32,
                Op::AffineLinear,
                Op::AffineLinearF32ToBf16,
                Op::GeluErf,
                Op::GeluTanhF32,
                Op::SiluF32,
            ],
            fused_w8
                .then(|| CudaConvRotFusedOutputConfig {
                    opaque_memory_bytes: 64 << 20,
                    opaque_memory_profile: "cutlass_int8_fused_output_v1".into(),
                })
                .as_ref(),
        )?;
        let mut contracts: Vec<Box<dyn OperationContract>> = vec![
            Box::new(affine_layer_norm_bf16_contract()?),
            Box::new(layer_norm_f32_contract()?),
            Box::new(row_gather_bf16_contract()?),
            Box::new(batched_row_concat_bf16_contract()?),
            Box::new(addcmul_fma_bf16_contract()?),
            Box::new(row_rms_norm_single_round_bf16_contract()?),
            Box::new(adjacent_rope_bf16_contract()?),
            Box::new(comfy_convrot_w8a8_bias_bf16_contract()?),
            Box::new(ComfyConvRotRowOperation::Unpack.contract()?),
            Box::new(ComfyConvRotRowOperation::Pack.contract()?),
            Box::new(cross_attention_fused_bf16_contract()?),
            Box::new(shared_prefix_attention_bf16_contract()?),
            Box::new(comfy_convrot_gelu_tanh_w8a8_bias_bf16_contract()?),
            Box::new(plain_residual_add_bf16_contract()?),
            Box::new(cast_bf16_to_f32_contract()?),
            Box::new(cast_f32_to_bf16_contract()?),
            Box::new(multiply_f32_contract()?),
            Box::new(affine_linear_bf16_contract()?),
            Box::new(affine_linear_f32_to_bf16_contract()?),
            Box::new(gelu_erf_bf16_contract()?),
            Box::new(gelu_tanh_f32_contract()?),
            Box::new(silu_f32_contract()?),
        ];
        if attention == WanAttentionProfile::SageDenseV1 {
            let config = CudaSageDenseConfig {
                opaque_memory_bytes: 64 << 20,
                opaque_memory_profile: "wan.animate2.sage_dense_v1".into(),
            };
            providers.push(cuda_vnext_sage_dense_provider(&runtime, &config)?);
            providers.push(cuda_vnext_sage_dense_shared_prefix_provider(
                &runtime, &config,
            )?);
            contracts.push(Box::new(sage_dense_attention_bf16_contract()?));
            contracts.push(Box::new(sage_dense_shared_prefix_attention_bf16_contract()?));
        }
        let registry = OperationRuntimeRegistry::new(contracts, providers)?;
        let desc = runtime.descriptor();
        let engine = EngineProviderDescriptor::new(
            ProviderId::new("provider.engine.wan.full")?,
            ContractVersion::new(1, 0),
            desc.runtime_implementation_fingerprint.clone(),
            desc.id.clone(),
            desc.capabilities.clone(),
        )?;
        let mat = WeightMaterializerRegistry::identity_only()?;
        let catalog =
            mat.augment_catalog(registry.capability_catalog(desc.clone(), vec![engine])?)?;
        let policy = TensorComponentPolicy::new(
            budget,
            desc.dynamic_storage_profiles.iter().copied().collect(),
        )?
        .with_execution_order(PlanExecutionOrder::Serial);
        Ok(Self {
            runtime,
            registry,
            catalog,
            mat,
            policy,
        })
    }
    fn execute(
        &self,
        cp: &WanAnimate2Checkpoint,
        plan: &WanBlockPlan,
        host: &HostMemoryAccount,
        inputs: Vec<ManagedHostTensor>,
    ) -> Result<Vec<TensorExecutionOutput>> {
        self.component(
            plan.family().clone(),
            plan.compile_options(),
            cp.weight_source(),
            host,
            inputs,
        )
    }
    fn component(
        &self,
        family: PreparedModelFamily,
        options: &ProgramPlanCompileOptions,
        source: &dyn WeightComponentSource,
        host: &HostMemoryAccount,
        inputs: Vec<ManagedHostTensor>,
    ) -> Result<Vec<TensorExecutionOutput>> {
        let session = self.open(
            family,
            options,
            ComponentWeightSource::Stored(source),
            host,
            ferrum_execution::component::ColdPoolInitializationPolicy::BeforeStaticUpload,
        )?;
        Self::run_session(session, inputs)
    }
    fn open(
        &self,
        family: PreparedModelFamily,
        options: &ProgramPlanCompileOptions,
        source: ComponentWeightSource<'_>,
        host: &HostMemoryAccount,
        pools: ferrum_execution::component::ColdPoolInitializationPolicy,
    ) -> Result<ferrum_execution::component::TensorComponentSession<CudaDeviceRuntime>> {
        let name = family.family_id().as_str().to_owned();
        let profile = family.numerical_profile().id.as_str().to_owned();
        let compiled = CompiledTensorComponent::compile(
            family,
            &self.registry,
            &self.catalog,
            &self.policy,
            &self.mat,
            options,
        )
        .with_context(|| format!("compile {name} with {profile}"))?;
        compiled
            .initialize_with_pool_policy(
                self.runtime.clone(),
                host.clone(),
                source,
                initialization()?,
                pools,
            )
            .map_err(|e| anyhow::anyhow!("initialize {name} with {profile}: {e:?}"))
    }
    fn execute_layer(
        &self,
        cp: &WanAnimate2Checkpoint,
        plan: WanBlockPlan,
        host: &HostMemoryAccount,
        inputs: Vec<ManagedHostTensor>,
        owner: Option<&mut Option<SharedComponentWeights<CudaDeviceRuntime>>>,
    ) -> Result<Vec<TensorExecutionOutput>> {
        let Some(owner) = owner else {
            return self.execute(cp, &plan, host, inputs);
        };
        let plan = plan.with_shared_layer_weights()?;
        let compiled = CompiledTensorComponent::compile(
            plan.family().clone(),
            &self.registry,
            &self.catalog,
            &self.policy,
            &self.mat,
            plan.compile_options(),
        )?;
        let session = if let Some(weights) = owner {
            compiled
                .initialize_with_shared_weights(
                    self.runtime.clone(),
                    host.clone(),
                    weights,
                    initialization()?,
                )
                .map_err(|e| anyhow::anyhow!("attach resident Wan layer: {e:?}"))?
        } else {
            let (session, weights) = compiled
                .initialize_shared_weights_with_pool_policy(
                    self.runtime.clone(),
                    host.clone(),
                    ComponentWeightSource::Stored(cp.weight_source()),
                    initialization()?,
                    ferrum_execution::component::ColdPoolInitializationPolicy::OnExecutionAdmission,
                )
                .map_err(|e| anyhow::anyhow!("install resident Wan layer: {e:?}"))?;
            *owner = Some(weights);
            session
        };
        Self::run_session(session, inputs)
    }
    fn run_session(
        mut session: ferrum_execution::component::TensorComponentSession<CudaDeviceRuntime>,
        inputs: Vec<ManagedHostTensor>,
    ) -> Result<Vec<TensorExecutionOutput>> {
        let outputs = session
            .execute(
                RunId::new("run.wan.full.execute")?,
                RequestIdentity::new("request.wan.full.execute")?,
                inputs,
            )
            .map_err(|e| anyhow::anyhow!("execute Wan full block: {e:?}"))?;
        ensure!(
            matches!(
                session
                    .close()
                    .map_err(|e| anyhow::anyhow!("close Wan full block: {:?}", e.failure()))?,
                PlanRuntimeCloseOutcome::Closed(_)
            ),
            "Wan block retains device owners"
        );
        Ok(outputs)
    }
}
fn initialization() -> Result<ComponentInitializationConfig> {
    Ok(ComponentInitializationConfig {
        run_id: RunId::new("run.wan.full.init")?,
        request_id: RequestIdentity::new("request.wan.full.init")?,
        transaction_id: TransactionId::new("transaction.wan.full.init")?,
        static_policy: StaticInitializationPolicy::new(8 << 20, 64)?,
        executor: TensorExecutorConfig::default(),
    })
}
fn owned(
    host: &HostMemoryAccount,
    a: &SafetensorsArchive,
    name: &str,
    shape: &[u64],
) -> Result<ManagedHostBytes> {
    let t = a.tensor(name)?;
    ensure!(
        t.shape() == shape && t.dtype() == safetensors::Dtype::BF16,
        "unexpected dtype or shape for {name}"
    );
    let mut bytes = host.allocate_zeroed(HostMemoryClass::InputPreprocess, t.bytes().len())?;
    bytes.as_mut().copy_from_slice(t.bytes());
    Ok(bytes.freeze())
}
fn time(a: &SafetensorsArchive, name: &str) -> Result<Vec<bf16>> {
    let t = a.tensor(name)?;
    ensure!(
        t.shape() == [1, 1, 6, WIDTH] && t.dtype() == safetensors::Dtype::BF16,
        "unexpected time projection for {name}"
    );
    Ok(t.bytes()
        .chunks_exact(2)
        .map(|b| bf16::from_le_bytes([b[0], b[1]]))
        .collect())
}
fn read(out: &[TensorExecutionOutput], id: &str) -> Result<ManagedHostBytes> {
    Ok(out
        .iter()
        .find(|o| o.value_id().as_str() == id)
        .with_context(|| format!("missing output {id}"))?
        .bytes()
        .clone())
}
fn measure(a: &ManagedHostBytes, b: &[u8]) -> Result<Value> {
    ensure!(
        a.len() == b.len() && a.len() % 2 == 0,
        "incompatible BF16 capture"
    );
    let mut xx = 0.;
    let mut yy = 0.;
    let mut xy = 0.;
    let mut error = 0.;
    let mut max = 0f64;
    for (x, y) in a.bytes().chunks_exact(2).zip(b.chunks_exact(2)) {
        let x = f64::from(bf16::from_le_bytes([x[0], x[1]]).to_f32());
        let y = f64::from(bf16::from_le_bytes([y[0], y[1]]).to_f32());
        ensure!(x.is_finite() && y.is_finite(), "nonfinite block residual");
        xx += x * x;
        yy += y * y;
        xy += x * y;
        error += (x - y).powi(2);
        max = max.max((x - y).abs());
    }
    ensure!(xx > 0. && yy > 0., "zero block residual");
    Ok(
        json!({"elements":a.len()/2,"cosine":xy/(xx*yy).sqrt(),"relative_l2":(error/yy).sqrt(),"max_abs":max}),
    )
}
pub(super) struct BlockRunOptions {
    pub(super) layers: usize,
    pub(super) from_inputs: bool,
    pub(super) resident: bool,
    pub(super) shared_prefix: bool,
    pub(super) chunk_rows: Option<std::num::NonZeroU32>,
    pub(super) attention: WanAttentionProfile,
    pub(super) fused_w8: bool,
}
pub(super) fn run(
    cp: &WanAnimate2Checkpoint,
    a: &SafetensorsArchive,
    cudnn: &Path,
    options: BlockRunOptions,
) -> Result<Value> {
    let BlockRunOptions {
        layers,
        from_inputs,
        resident,
        shared_prefix,
        chunk_rows,
        attention,
        fused_w8,
    } = options;
    ensure!(
        (1..=BLOCKS).contains(&layers),
        "expected 1..40 original blocks"
    );
    let src = a.tensor("dit.x")?;
    let [1, 36, t, h, w] = *src.shape() else {
        anyhow::bail!("invalid source clip");
    };
    ensure!(t >= 2 && h % 2 == 0 && w % 2 == 0, "invalid patch grid");
    let gen = WanPatchGrid {
        frames: t.try_into()?,
        height: (h / 2).try_into()?,
        width: (w / 2).try_into()?,
    };
    let pose = WanPatchGrid {
        frames: gen.frames - 1,
        ..gen
    };
    let capacity = 4usize << 30;
    let host = HostMemoryAccount::new(HostMemoryLimits::new(
        capacity,
        HostMemoryClassLimits {
            input_preprocess_bytes: capacity,
            output_bytes: capacity,
            transfer_staging_bytes: 64 << 20,
            weight_backing_bytes: capacity,
        },
    )?);
    let lengths = ContextLengths {
        image: a.tensor("dit.clip_fea")?.shape()[1].try_into()?,
        text: a.tensor("dit.context")?.shape()[1].try_into()?,
    };
    let context_rows = u64::from(lengths.image) + u64::from(lengths.text);
    let runner = Runner::for_attention(
        cudnn,
        CudaTensorRuntimeOptions::default(),
        28u64 << 30,
        1,
        attention,
        fused_w8,
    )?;
    let mut weights: Vec<_> = (0..layers).map(|_| None).collect();
    let mut report = json!({"executed_blocks":layers,"grid":gen,"from_model_inputs":from_inputs,"attention":attention,"cutlass_fused_w8":fused_w8,"shared_prefix":shared_prefix,"stage_comparisons":{}});
    let (mut p, mut g, ep, eg, pc, gc, head_time) = if from_inputs {
        let stems = full_inputs::project(&runner, cp, &host, a, gen, pose, lengths, &mut report)?;
        (
            stems.pose,
            stems.gen,
            stems.pose_time,
            stems.gen_time,
            stems.pose_context,
            stems.gen_context,
            Some(stems.head_time),
        )
    } else {
        (
            owned(&host, a, "block0.pose.input", &[1, pose.rows()?, WIDTH])?,
            owned(&host, a, "block0.gen.input", &[1, gen.rows()?, WIDTH])?,
            time(a, "block0.pose.time_projection")?,
            time(a, "block0.gen.time_projection")?,
            owned(&host, a, "block0.pose.context", &[1, context_rows, WIDTH])?,
            owned(&host, a, "block0.gen.context", &[1, context_rows, WIDTH])?,
            None,
        )
    };
    for i in 0..layers {
        let pp = block::WanBlockSpec::pose(
            i,
            pose,
            lengths,
            ferrum_models::wan::animate2::pose_cache::DevicePosePhase::Direct,
        )
        .with_feed_forward_chunk_rows(chunk_rows)
        .prepare()?
        .with_attention(attention)?;
        let inputs = pp.pose_forward_inputs(cp, &host, p, &ep, pc.clone())?;
        let mut out =
            runner.execute_layer(cp, pp, &host, inputs, resident.then(|| &mut weights[i]))?;
        p = read(&out, block::OUTPUT)?;
        let pk = read(&out, block::K)?;
        let pv = read(&out, block::V)?;
        out.clear();
        let gp = block::WanBlockSpec::generation(i, gen, lengths, true, 1.0)
            .with_feed_forward_chunk_rows(chunk_rows)
            .prepare()?
            .with_attention(attention)?;
        let gp = if shared_prefix {
            gp.with_shared_prefix_attention()?
        } else {
            gp
        };
        let inputs = gp.generation_inputs(cp, &host, g, &eg, gc.clone(), Some((pk, pv)), 1.0)?;
        let out = runner.execute_layer(cp, gp, &host, inputs, resident.then(|| &mut weights[i]))?;
        g = read(&out, block::OUTPUT)?;
        for (tag, bytes) in [("pose", &p), ("gen", &g)] {
            let name = format!("block{i}.{tag}.output");
            if a.tensor_names().any(|n| n == name) {
                let t = a.tensor(&name)?;
                ensure!(
                    t.dtype() == safetensors::Dtype::BF16
                        && t.shape()
                            == [
                                1,
                                if tag == "pose" {
                                    pose.rows()?
                                } else {
                                    gen.rows()?
                                },
                                WIDTH
                            ],
                    "bad {name} reference"
                );
                report["stage_comparisons"][&name] = measure(bytes, t.bytes())?;
            }
        }
        eprintln!("completed Wan pose and generation block {i}");
    }
    use sha2::Digest;
    report["last_generation_sha256"] = format!("{:x}", sha2::Sha256::digest(g.bytes())).into();
    report["last_pose_sha256"] = format!("{:x}", sha2::Sha256::digest(p.bytes())).into();
    if layers == BLOCKS {
        if let Some(e) = head_time {
            report["velocity"] = full_inputs::velocity(&runner, cp, &host, a, gen, g, &e)?;
        }
    }
    if resident {
        let mut installed = 0u64;
        for weight in weights.into_iter().flatten() {
            installed = installed
                .checked_add(weight.evidence().physical_bytes())
                .context("weight bytes overflow")?;
            ensure!(
                matches!(
                    weight
                        .close()
                        .map_err(|e| anyhow::anyhow!("close Wan weights: {:?}", e.failure()))?,
                    SharedComponentWeightsCloseOutcome::Closed(_)
                ),
                "resident Wan layer still in use"
            );
        }
        report["shared_weight_bytes"] = json!(installed);
    }
    Ok(report)
}
