//! Exact F32 affine LayerNorm with BF16 activation ports and a locked native CUDA module.
use super::super::tensor_storage;
use super::*;
use crate::backend::cuda::vnext_runtime::CudaOptionalModuleRetention;
use crate::native_ops::layer_norm_f32_affine_bf16_io as native;
use ferrum_native_ops::layer_norm_f32_affine_bf16_io::{Bindings, Request, Span, OPERATOR};
use ferrum_runtime::LayerNormF32Geometry;

pub fn cuda_vnext_layer_norm_f32_affine_bf16_io_provider(
    runtime: &CudaDeviceRuntime,
    opaque_bytes: u64,
) -> Result<Box<dyn OperationProvider<CudaDeviceRuntime>>, CudaDeviceRuntimeError> {
    let descriptor = native::provider_descriptor(runtime.descriptor()).map_err(contract_error)?;
    let mut artifacts = crate::native_ops::compiled_native_operator_artifacts()
        .iter()
        .filter(|a| a.operator == OPERATOR);
    let artifact = artifacts.next().ok_or_else(|| {
        CudaDeviceRuntimeError::contract("missing locked BF16-I/O LayerNorm artifact")
    })?;
    if artifacts.next().is_some() {
        return Err(CudaDeviceRuntimeError::contract(
            "ambiguous BF16-I/O LayerNorm artifact",
        ));
    }
    let inventory = serde_json::to_vec(artifact)
        .map_err(|e| CudaDeviceRuntimeError::contract(e.to_string()))?;
    let identity = implementation_fingerprint(&[
        &inventory,
        descriptor.provider_implementation_fingerprint().as_bytes(),
    ]);
    let owner = runtime.retain_layer_norm_module(&identity, opaque_bytes)?;
    Ok(Box::new(Provider {
        descriptor,
        owner,
        identity,
    }))
}

struct Provider {
    descriptor: OperationProviderDescriptor,
    owner: Arc<CudaOptionalModuleRetention>,
    identity: String,
}

impl Provider {
    fn fingerprint(&self, g: LayerNormF32Geometry) -> String {
        implementation_fingerprint(&[
            self.identity.as_bytes(),
            &g.rows().to_le_bytes(),
            &g.columns().to_le_bytes(),
            &g.effective_epsilon().to_bits().to_le_bytes(),
        ])
    }

    fn encode(
        &self,
        i: TensorOperationInvocation<'_, CudaDeviceBuffer>,
    ) -> Result<CudaDeviceCommand, String> {
        let [participant] = i.participants() else {
            return Err("BF16-I/O LayerNorm requires one participant".into());
        };
        if i.operation().id != *self.descriptor.operation_id()
            || !matches!(participant.work(), NodeWorkContract::Fixed)
            || !i.resource_work_shape().resource_work().is_tensor()
        {
            return Err("BF16-I/O LayerNorm requires its fixed tensor contract".into());
        }
        let g = layer_norm_f32::geometry(
            participant.bindings(),
            participant.attributes(),
            ElementType::Bf16,
        )?;
        if i.prepared_implementation_fingerprint() != Some(self.fingerprint(g).as_str()) {
            return Err("BF16-I/O LayerNorm differs from the admitted implementation".into());
        }
        let request = Request::new(g.rows(), g.columns(), g.effective_epsilon())?;
        let mut regions = Vec::with_capacity(4);
        for (role, index) in [
            (ResolvedValueRole::Input, 0),
            (ResolvedValueRole::Input, 1),
            (ResolvedValueRole::Input, 2),
            (ResolvedValueRole::Output, 0),
        ] {
            let value = binding(participant.bindings(), role, index)?;
            let region = tensor_storage::single_component(participant, value, 16)?;
            if !Arc::ptr_eq(region.context(), self.owner.context()) {
                return Err(
                    "BF16-I/O LayerNorm received a range from a different CUDA context".into(),
                );
            }
            regions.push(region);
        }
        let output = &regions[3];
        for input in &regions[..3] {
            nonoverlapping_ranges(
                input.device_ptr(),
                input.length_bytes(),
                output.device_ptr(),
                output.length_bytes(),
            )?;
        }
        let owner = Arc::clone(&self.owner);
        CudaDeviceCommand::operation(OPERATOR, regions, move |stream, regions| {
            owner
                .context()
                .bind_to_thread()
                .map_err(|e| CudaDeviceRuntimeError::driver("BF16-I/O LayerNorm context", e))?;
            let span = |n: usize| Span {
                address: regions[n].device_ptr(),
                bytes: regions[n].length_bytes(),
            };
            let bindings = Bindings {
                input: span(0),
                scale: span(1),
                bias: span(2),
                output: span(3),
            };
            // The command owns the context and all four checked ranges until completion.
            unsafe { native::launch(&request, &bindings, stream.cu_stream().cast()) }.map_err(
                |status| {
                    CudaDeviceRuntimeError::contract(format!(
                        "BF16-I/O LayerNorm native status {status}"
                    ))
                },
            )
        })
        .and_then(|c| c.with_tensor_work(g.elements(), g.logical_arithmetic_operations(), 1, 0))
        .map_err(|e| e.to_string())
    }
}
impl OperationResourceEstimator for Provider {
    fn descriptor(&self) -> &OperationProviderDescriptor {
        &self.descriptor
    }

    fn estimate_resources(
        &self,
        r: OperationResourceEstimateRequest<'_>,
    ) -> Result<OperationResourceEstimate, VNextError> {
        if r.operation().id != *self.descriptor.operation_id()
            || r.operation().fingerprint()? != self.descriptor.operation_fingerprint()
        {
            return Err(invalid_plan(
                "BF16-I/O LayerNorm estimator received another operation",
            ));
        }
        let g = layer_norm_f32::geometry(r.values(), r.attributes(), ElementType::Bf16)
            .map_err(invalid_plan)?;
        Request::new(g.rows(), g.columns(), g.effective_epsilon()).map_err(invalid_plan)?;
        OperationResourceEstimate::new(
            self.descriptor.resource_estimator_id(),
            self.descriptor.resource_estimator_version(),
            self.descriptor
                .resource_estimator_implementation_fingerprint(),
            r.input_fingerprint(),
            16,
            None,
            None,
        )
        .with_prepared_implementation_fingerprint(self.fingerprint(g))
    }
}
impl OperationProvider<CudaDeviceRuntime> for Provider {
    fn reusable_execution_topology(
        &self,
        _: ReusableExecutionTopologyRequest<'_>,
    ) -> Result<ReusableExecutionTopology, VNextError> {
        Ok(ReusableExecutionTopology::EagerBoundary)
    }

    fn encode_selected(
        &self,
        i: BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    ) -> Result<EncodedDeviceOperation<CudaDeviceCommand>, OperationFailure> {
        Err(provider_failure(
            i.participants()[0].identity().clone(),
            "cuda.layer_norm_f32_affine_bf16_io",
            "requires fixed tensor work".into(),
        ))
    }

    fn encode_tensor_selected(
        &self,
        i: TensorOperationInvocation<'_, CudaDeviceBuffer>,
    ) -> Result<Option<EncodedDeviceOperation<CudaDeviceCommand>>, OperationFailure> {
        let identity = i.participants()[0].identity().clone();
        self.encode(i)
            .map(EncodedDeviceOperation::compute)
            .map(Some)
            .map_err(|e| provider_failure(identity, "cuda.layer_norm_f32_affine_bf16_io", e))
    }
}
