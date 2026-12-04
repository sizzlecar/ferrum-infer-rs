use super::Failure;
use ferrum_execution::{
    component::{
        CompiledTensorComponent, ComponentInitializationConfig, ComponentWeightSource,
        TensorComponentPolicy,
    },
    TensorExecutionOutput, TensorExecutorConfig,
};
use ferrum_kernels::backend::cuda::{
    vnext_ops::{
        cuda_tensor_runtime_config, cuda_vnext_dense_f32_provider, cuda_vnext_tensor_providers,
        CudaTensorOperation as Op,
    },
    vnext_runtime::{CudaDeviceRuntime, CudaTensorRuntimeConfig},
};
use ferrum_models::umt5_text::{Umt5LayerPlan, Umt5XxlCheckpoint};
use ferrum_runtime::*;
use std::sync::Arc;

pub(super) const DEVICE_BYTES: u64 = 2 << 30;
fn fail(e: impl std::fmt::Display + 'static) -> Failure {
    Failure::retain("prepare", e, ())
}

pub(super) struct Runner {
    static_policy: StaticInitializationPolicy,
    runtime: Arc<CudaDeviceRuntime>,
    registry: OperationRuntimeRegistry<CudaDeviceRuntime>,
    catalog: CapabilityCatalog,
    policy: TensorComponentPolicy,
    materializers: WeightMaterializerRegistry,
}
impl Runner {
    pub fn new(static_policy: StaticInitializationPolicy) -> Result<Self, Failure> {
        let runtime = Arc::new(
            CudaDeviceRuntime::new_tensor_eager(CudaTensorRuntimeConfig {
                device: cuda_tensor_runtime_config(
                    0,
                    DeviceId::new("device.cuda.0").map_err(fail)?,
                )
                .map_err(fail)?,
                usable_memory_bytes: DEVICE_BYTES,
                bootstrap_memory_bytes: 256 << 20,
                stream_memory_bytes: 8 << 20,
                maximum_streams: 1,
                maximum_in_flight_per_stream: 1,
                maximum_commands_per_submission: 128,
                opaque_memory_profile: "umt5.xxl.layer.f32".into(),
            })
            .map_err(fail)?,
        );
        let mut providers = cuda_vnext_tensor_providers(
            &runtime,
            &[
                Op::RelativeBiasGqaF32,
                Op::ByteLookupF32,
                Op::HeadRmsNormF32,
                Op::GeluTanhF32,
                Op::MultiplyF32,
                Op::PlainResidualAddF32,
            ],
        )
        .map_err(fail)?;
        providers.push(cuda_vnext_dense_f32_provider(&runtime).map_err(fail)?);
        let registry = OperationRuntimeRegistry::new(
            vec![
                Box::new(byte_lookup_f32_contract().map_err(fail)?),
                Box::new(dense_linear_f32_contract().map_err(fail)?),
                Box::new(relative_bias_gqa_f32_contract().map_err(fail)?),
                Box::new(head_rms_norm_f32_contract().map_err(fail)?),
                Box::new(gelu_tanh_f32_contract().map_err(fail)?),
                Box::new(multiply_f32_contract().map_err(fail)?),
                Box::new(plain_residual_add_f32_contract().map_err(fail)?),
            ],
            providers,
        )
        .map_err(fail)?;
        let descriptor = runtime.descriptor();
        let engine = EngineProviderDescriptor::new(
            ProviderId::new("provider.engine.umt5").map_err(fail)?,
            ContractVersion::new(1, 0),
            descriptor.runtime_implementation_fingerprint.clone(),
            descriptor.id.clone(),
            descriptor.capabilities.clone(),
        )
        .map_err(fail)?;
        let materializers = WeightMaterializerRegistry::identity_only().map_err(fail)?;
        let catalog = materializers
            .augment_catalog(
                registry
                    .capability_catalog(descriptor.clone(), vec![engine])
                    .map_err(fail)?,
            )
            .map_err(fail)?;
        let policy = TensorComponentPolicy::new(
            DEVICE_BYTES,
            descriptor
                .dynamic_storage_profiles
                .iter()
                .copied()
                .collect(),
        )
        .map_err(fail)?;
        Ok(Self {
            static_policy,
            runtime,
            registry,
            catalog,
            policy,
            materializers,
        })
    }
    pub fn run_layer(
        &self,
        layer: usize,
        plan: &Umt5LayerPlan,
        checkpoint: &Umt5XxlCheckpoint,
        host: &HostMemoryAccount,
        input: ManagedHostTensor,
    ) -> Result<TensorExecutionOutput, Failure> {
        let compiled = Arc::new(
            CompiledTensorComponent::compile(
                plan.family().clone(),
                &self.registry,
                &self.catalog,
                &self.policy,
                &self.materializers,
                plan.compile_options(),
            )
            .map_err(fail)?,
        );
        let source = plan.weight_source(checkpoint, host).map_err(fail)?;
        let phase = (compiled.clone(), input.clone());
        let mut state = compiled
            .initialize_retained(
                self.runtime.clone(),
                host.clone(),
                ComponentWeightSource::Stored(&source),
                ComponentInitializationConfig {
                    run_id: RunId::new(format!("run.umt5.init.{layer}")).map_err(fail)?,
                    request_id: RequestIdentity::new(format!("request.umt5.init.{layer}"))
                        .map_err(fail)?,
                    transaction_id: TransactionId::new(format!("transaction.umt5.{layer}"))
                        .map_err(fail)?,
                    static_policy: self.static_policy,
                    executor: TensorExecutorConfig::default(),
                },
                phase,
            )
            .map_err(|e| Failure::retain("initialize", e, compiled.clone()))?;
        eprintln!(
            "umt5_static_receipt {}",
            serde_json::json!({
                "layer": layer,
                "initialization": state.session_mut().initialization_receipt(),
            })
        );
        let outputs = state.session_mut().execute(
            RunId::new(format!("run.umt5.forward.{layer}")).map_err(fail)?,
            RequestIdentity::new(format!("request.umt5.forward.{layer}")).map_err(fail)?,
            vec![input],
        );
        let outputs = match outputs {
            Ok(o) => o,
            Err(e) => return Err(Failure::retain("execute", e, state)),
        };
        let (_, receipt) = state
            .close()
            .map_err(|e| Failure::retain("close", e, compiled))?;
        eprintln!(
            "completed and retired UMT5 layer {layer}, static resources {}",
            receipt.released_static_resources()
        );
        let [out]: [TensorExecutionOutput; 1] = outputs
            .try_into()
            .map_err(|_| fail("UMT5 layer requires one output"))?;
        Ok(out)
    }
}
