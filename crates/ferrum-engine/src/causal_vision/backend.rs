use super::*;

pub(super) fn composition<R: DeviceRuntime>(
    runtime: Arc<R>,
    providers: Vec<Box<dyn OperationProvider<R>>>,
) -> Result<RuntimeComposition<R>> {
    let contracts: Vec<Box<dyn OperationContract>> = vec![
        Box::new(affine_linear_bf16_contract().map_err(device_error)?),
        Box::new(patch_projection_bf16_contract().map_err(device_error)?),
        Box::new(affine_layer_norm_bf16_contract().map_err(device_error)?),
        Box::new(gelu_erf_bf16_contract().map_err(device_error)?),
        Box::new(gelu_tanh_bf16_contract().map_err(device_error)?),
        Box::new(half_rotary_bf16_contract().map_err(device_error)?),
        Box::new(reshape_copy_bf16_contract().map_err(device_error)?),
        Box::new(segmented_attention_bf16_contract().map_err(device_error)?),
        Box::new(row_gather_bf16_contract().map_err(device_error)?),
        Box::new(plain_residual_add_bf16_contract().map_err(device_error)?),
    ];
    let registry = OperationRuntimeRegistry::new(contracts, providers).map_err(device_error)?;
    let materializers = WeightMaterializerRegistry::identity_only().map_err(device_error)?;
    let device = runtime.descriptor();
    let engine = EngineProviderDescriptor::new(
        ProviderId::new("provider.engine.causal.image").map_err(device_error)?,
        ContractVersion::new(1, 0),
        device.runtime_implementation_fingerprint.clone(),
        device.id.clone(),
        device.capabilities.clone(),
    )
    .map_err(device_error)?;
    let catalog = materializers
        .augment_catalog(
            registry
                .capability_catalog(device.clone(), vec![engine])
                .map_err(device_error)?,
        )
        .map_err(device_error)?;
    Ok(RuntimeComposition::new(
        runtime,
        registry,
        materializers,
        catalog,
    ))
}

pub(crate) fn create(
    source: Arc<Qwen4VisionSource>,
    device: &ferrum_types::Device,
    device_bytes: u64,
    parent: DeviceDescriptor,
) -> Result<Arc<dyn CausalVisionEncoder>> {
    match device {
        #[cfg(feature = "cuda")]
        ferrum_types::Device::CUDA(ordinal) => {
            use ferrum_kernels::backend::cuda::{
                vnext_ops::{
                    cuda_tensor_runtime_config, cuda_vnext_tensor_providers,
                    CudaTensorOperation as Op,
                },
                vnext_runtime::{CudaDeviceRuntime, CudaTensorRuntimeConfig},
            };
            let ordinal = *ordinal;
            Ok(Arc::new(Encoder::new(
                source,
                Qwen3VLVisionFamily::CUDA_PROFILE_ID,
                device_bytes,
                1,
                Box::new(move || {
                    let id =
                        DeviceId::new(format!("device.cuda.{ordinal}")).map_err(device_error)?;
                    let runtime = Arc::new(
                        CudaDeviceRuntime::new_tensor_component(
                            CudaTensorRuntimeConfig {
                                device: cuda_tensor_runtime_config(ordinal, id)
                                    .map_err(device_error)?,
                                usable_memory_bytes: device_bytes,
                                bootstrap_memory_bytes: 64 << 20,
                                stream_memory_bytes: 4 << 20,
                                maximum_streams: 1,
                                maximum_in_flight_per_stream: 1,
                                maximum_commands_per_submission: 4096,
                                opaque_memory_profile: "qwen.vl.bf16.image.v1".into(),
                            },
                            &parent,
                        )
                        .map_err(device_error)?,
                    );
                    let providers = cuda_vnext_tensor_providers(
                        &runtime,
                        &[
                            Op::AffineLinear,
                            Op::PatchProjection,
                            Op::AffineLayerNorm,
                            Op::GeluErf,
                            Op::GeluTanh,
                            Op::HalfRotary,
                            Op::ReshapeCopy,
                            Op::SegmentedAttention,
                            Op::RowGather,
                            Op::PlainResidualAdd,
                        ],
                    )
                    .map_err(device_error)?;
                    composition(runtime, providers)
                }),
            )?))
        }
        #[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
        ferrum_types::Device::Metal => {
            use ferrum_kernels::backend::metal::{
                vnext_ops::tensor::{
                    metal_tensor_providers, metal_tensor_runtime_config, MetalTensorOperation as Op,
                },
                vnext_runtime::{MetalDeviceRuntime, MetalTensorRuntimeConfig},
            };
            Ok(Arc::new(Encoder::new(
                source,
                Qwen3VLVisionFamily::METAL_PROFILE_ID,
                device_bytes,
                ferrum_kernels::backend::metal::retained_host_alignment()?,
                Box::new(move || {
                    let id = DeviceId::new("device.metal.0").map_err(device_error)?;
                    let runtime = Arc::new(
                        MetalDeviceRuntime::new_tensor_component(
                            MetalTensorRuntimeConfig {
                                device: metal_tensor_runtime_config(id).map_err(device_error)?,
                                usable_memory_bytes: device_bytes,
                                bootstrap_memory_bytes: 64 << 20,
                                stream_memory_bytes: 4 << 20,
                                maximum_streams: 1,
                                maximum_in_flight_per_stream: 1,
                                maximum_commands_per_submission: 4096,
                                opaque_memory_profile: "qwen.vl.bf16.image.v1".into(),
                            },
                            &parent,
                        )
                        .map_err(device_error)?,
                    );
                    let providers = metal_tensor_providers(
                        &runtime,
                        &[
                            Op::AffineLinear,
                            Op::PatchProjection,
                            Op::AffineLayerNorm,
                            Op::GeluErf,
                            Op::GeluTanh,
                            Op::HalfRotary,
                            Op::ReshapeCopy,
                            Op::SegmentedAttention,
                            Op::RowGather,
                            Op::PlainResidualAdd,
                        ],
                    )
                    .map_err(device_error)?;
                    composition(runtime, providers)
                }),
            )?))
        }
        _ => Err(FerrumError::unsupported(
            "visual encoder requires CUDA or Metal",
        )),
    }
}
