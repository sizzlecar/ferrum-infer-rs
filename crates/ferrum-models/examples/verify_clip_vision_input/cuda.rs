use anyhow::{bail, ensure, Result};
use ferrum_execution::{
    component::{
        CompiledTensorComponent, ComponentInitializationConfig, ComponentWeightSource,
        TensorComponentPolicy,
    },
    TensorExecutorConfig,
};
use ferrum_kernels::backend::cuda::{
    vnext_ops::{
        cuda_tensor_runtime_config, cuda_vnext_affine_linear_f32_provider,
        cuda_vnext_dense_f32_provider, cuda_vnext_tensor_providers, CudaTensorOperation as Op,
    },
    vnext_runtime::{CudaDeviceRuntime, CudaTensorRuntimeConfig},
};
use ferrum_models::clip_vision::{ClipVisionCheckpoint, ClipVisionConfig, ClipVisionFamily};
use ferrum_quantization::SafetensorsArchive;
use ferrum_runtime::*;
use serde_json::{json, Value};
use std::sync::Arc;

pub(super) fn compare(
    host: &HostMemoryAccount,
    pixels: &ManagedHostBytes,
    weights: &SafetensorsArchive,
    reference: &SafetensorsArchive,
) -> Result<Value> {
    let checkpoint = ClipVisionCheckpoint::new(weights)?;
    let config = ClipVisionConfig::VitH14;
    let prepared = TypedFamilyRegistration::new(ClipVisionFamily::new()?).prepare_with_profile(
        &serde_json::to_value(&config)?,
        &NumericalProfileId::new(ClipVisionFamily::PROFILE_ID).map_err(anyhow::Error::msg)?,
    )?;
    let command_limit = prepared
        .program()
        .blocks()
        .iter()
        .map(|block| block.nodes.len())
        .sum::<usize>()
        .checked_mul(2)
        .and_then(|n| n.checked_add(16))
        .ok_or_else(|| anyhow::anyhow!("CLIP command count overflow"))?;
    let device_bytes = 8u64 << 30;
    let runtime = Arc::new(CudaDeviceRuntime::new_tensor_eager(
        CudaTensorRuntimeConfig {
            device: cuda_tensor_runtime_config(0, DeviceId::try_from("device.cuda.0".to_owned())?)?,
            usable_memory_bytes: device_bytes,
            bootstrap_memory_bytes: 384 << 20,
            stream_memory_bytes: 32 << 20,
            maximum_streams: 1,
            maximum_in_flight_per_stream: 1,
            maximum_commands_per_submission: command_limit,
            opaque_memory_profile: "clip_vision.h14.component.verification".into(),
        },
    )?);
    let mut providers = cuda_vnext_tensor_providers(
        &runtime,
        &[
            Op::BatchedSuffixAppendF32,
            Op::PlainResidualAddF32,
            Op::LayerNormF32,
            Op::StructuredGqaAttentionF32,
            Op::GeluErfF32,
        ],
    )?;
    providers.push(cuda_vnext_dense_f32_provider(&runtime)?);
    providers.push(cuda_vnext_affine_linear_f32_provider(&runtime)?);
    let registry = OperationRuntimeRegistry::new(
        vec![
            Box::new(dense_linear_f32_contract()?),
            Box::new(batched_suffix_append_f32_contract()?),
            Box::new(plain_residual_add_f32_contract()?),
            Box::new(layer_norm_f32_contract()?),
            Box::new(affine_linear_f32_contract()?),
            Box::new(structured_gqa_attention_f32_contract()?),
            Box::new(gelu_erf_f32_contract()?),
        ],
        providers,
    )?;
    let descriptor = runtime.descriptor();
    let materializers = WeightMaterializerRegistry::identity_only()?;
    let engine = EngineProviderDescriptor::new(
        "provider.engine.cuda.clip_vision".to_owned().try_into()?,
        ContractVersion::new(1, 0),
        descriptor.runtime_implementation_fingerprint.clone(),
        descriptor.id.clone(),
        descriptor.capabilities.clone(),
    )?;
    let catalog = materializers
        .augment_catalog(registry.capability_catalog(descriptor.clone(), vec![engine])?)?;
    let compiled = CompiledTensorComponent::compile(
        prepared,
        &registry,
        &catalog,
        &TensorComponentPolicy::new(
            device_bytes,
            descriptor
                .dynamic_storage_profiles
                .iter()
                .copied()
                .collect(),
        )?,
        &materializers,
        &config.compile_options()?,
    )?;
    let source = checkpoint.weight_source(host)?;
    let mut session = compiled
        .initialize(
            runtime,
            host.clone(),
            ComponentWeightSource::Stored(&source),
            ComponentInitializationConfig {
                run_id: "run.clip.init".to_owned().try_into()?,
                request_id: "request.clip.init".to_owned().try_into()?,
                transaction_id: "transaction.clip.init".to_owned().try_into()?,
                static_policy: StaticInitializationPolicy::new(8 << 20, 64)?,
                executor: TensorExecutorConfig::default(),
            },
        )
        .map_err(|e| anyhow::anyhow!("initializing CLIP: {e:?}"))?;
    let values = bytemuck::try_cast_slice::<u8, f32>(pixels.bytes())
        .map_err(|_| anyhow::anyhow!("unaligned CLIP input"))?;
    let patches = ClipVisionFamily::patch_input(host, values)?;
    let outputs = session
        .execute(
            "run.clip.forward".to_owned().try_into()?,
            "request.clip.forward".to_owned().try_into()?,
            vec![patches],
        )
        .map_err(|e| anyhow::anyhow!("CLIP forward: {e}"))?;
    ensure!(
        outputs.len() == 1,
        "CLIP must produce a single penultimate hidden state"
    );
    let actual = ClipVisionFamily::batched_output(&outputs[0])?;
    ensure!(
        actual.tensor().dimensions() == [1, 257, 1280]
            && actual.tensor().element_type() == ElementType::F32,
        "unexpected hidden state"
    );
    let expected = reference.tensor("penultimate_hidden_states")?;
    ensure!(
        expected.dtype() == safetensors::Dtype::F32 && expected.shape() == [1, 257, 1280],
        "unexpected reference hidden state"
    );
    let metrics = super::compare_f32(actual.bytes().bytes(), expected.bytes())?;
    drop((actual, outputs));
    let released = match session
        .close()
        .map_err(|e| anyhow::anyhow!("closing CLIP: {:?}", e.failure()))?
    {
        PlanRuntimeCloseOutcome::Closed(receipt) => receipt.released_static_resources(),
        PlanRuntimeCloseOutcome::Referenced { strong_count, .. } => {
            bail!("CLIP retains {strong_count} device owners")
        }
    };
    Ok(
        json!({"hidden":metrics, "shape":[1,257,1280], "released_static_resources":released,
        "plan_hash":compiled.executable().execution_plan().plan_hash()}),
    )
}
