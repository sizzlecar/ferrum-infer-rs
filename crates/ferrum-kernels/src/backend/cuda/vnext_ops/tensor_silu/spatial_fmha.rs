//! Native single-head BF16 spatial attention over the original contiguous NCHW port.
use super::*;
use crate::backend::cuda::vnext_runtime::CudaOptionalModuleRetention;
use crate::native_ops::cutlass_spatial_bf16 as declaration;
use ferrum_native_ops::cutlass_spatial_bf16::{Bindings, Info, Request, Span, OPERATOR};
use ferrum_runtime::{
    DynamicStorageRequirement, ProviderWorkspaceRequirement, ProviderWorkspaceReusePolicy,
    ProviderWorkspaceScope, ProviderWorkspaceSizeFormula, SpatialAttentionBf16Geometry,
};

const ALIGN: u64 = 256;

pub fn cuda_vnext_cutlass_spatial_bf16_provider(
    runtime: &CudaDeviceRuntime,
    opaque_bytes: u64,
) -> Result<Box<dyn OperationProvider<CudaDeviceRuntime>>, CudaDeviceRuntimeError> {
    if !cfg!(feature = "cuda-cutlass-spatial-bf16-attention") {
        return Err(CudaDeviceRuntimeError::contract(
            "cutlass_bf16 spatial attention requires its locked native feature",
        ));
    }
    let descriptor =
        declaration::provider_descriptor(runtime.descriptor()).map_err(contract_error)?;
    let mut artifacts = crate::native_ops::compiled_native_operator_artifacts()
        .iter()
        .filter(|a| a.operator == OPERATOR);
    let artifact = artifacts
        .next()
        .ok_or_else(|| CudaDeviceRuntimeError::contract("CUTLASS spatial BF16 artifact missing"))?;
    if artifacts.next().is_some() {
        return Err(CudaDeviceRuntimeError::contract(
            "ambiguous CUTLASS spatial BF16 artifact",
        ));
    }
    let inventory = serde_json::to_vec(artifact)
        .map_err(|e| CudaDeviceRuntimeError::contract(e.to_string()))?;
    let identity = implementation_fingerprint(&[
        &inventory,
        descriptor.provider_implementation_fingerprint().as_bytes(),
        &opaque_bytes.to_le_bytes(),
    ]);
    let owner = runtime.retain_spatial_fmha_module(&identity, opaque_bytes)?;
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
struct Shape {
    request: Request,
    image_bytes: u64,
    operations: u64,
}
fn shape(
    bindings: &[ResolvedValueBinding],
    attrs: &BTreeMap<AttributeId, SemanticValue>,
) -> Result<Shape, String> {
    if bindings.len() != 2 {
        return Err("spatial FMHA requires QKV and an output".into());
    }
    let g = SpatialAttentionBf16Geometry::new(
        binding(bindings, ResolvedValueRole::Input, 0)?.tensor(),
        binding(bindings, ResolvedValueRole::Output, 0)?.tensor(),
        attrs,
    )
    .map_err(|e| e.to_string())?;
    let request = Request::new(g.batch(), g.spatial(), g.channels(), g.effective_scale())?;
    Ok(Shape {
        request,
        image_bytes: g.element_count() * 2,
        operations: g.logical_arithmetic_operations(),
    })
}
impl Provider {
    fn fingerprint(&self, r: Request) -> String {
        implementation_fingerprint(&[
            self.identity.as_bytes(),
            &r.batches.to_le_bytes(),
            &r.spatial.to_le_bytes(),
            &r.channels.to_le_bytes(),
            &r.scale.to_bits().to_le_bytes(),
            &r.workspace_bytes().to_le_bytes(),
        ])
    }
    fn encode(
        &self,
        inv: TensorOperationInvocation<'_, CudaDeviceBuffer>,
    ) -> Result<CudaDeviceCommand, String> {
        let [p] = inv.participants() else {
            return Err("spatial FMHA requires one participant".into());
        };
        if inv.operation().id != *self.descriptor.operation_id()
            || !matches!(p.work(), NodeWorkContract::Fixed)
            || !inv.resource_work_shape().resource_work().is_tensor()
        {
            return Err("spatial FMHA requires fixed tensor work".into());
        }
        let s = shape(p.bindings(), p.attributes())?;
        let r = s.request;
        if inv.prepared_implementation_fingerprint() != Some(self.fingerprint(r).as_str()) {
            return Err("spatial FMHA changed after admission".into());
        }
        let mut regions = vec![
            retained_region(
                p,
                binding(p.bindings(), ResolvedValueRole::Input, 0)?,
                3 * s.image_bytes,
            )?,
            retained_region(
                p,
                binding(p.bindings(), ResolvedValueRole::Output, 0)?,
                s.image_bytes,
            )?,
        ];
        let scratch = p
            .scratch_view()
            .ok_or("spatial FMHA needs admitted scratch")?;
        let pieces = scratch
            .translate(0, r.workspace_bytes())
            .map_err(|e| e.to_string())?;
        let mut spans = pieces.iter();
        let part = spans.next().ok_or("empty spatial FMHA scratch")?;
        if spans.next().is_some() {
            return Err("fragmented spatial FMHA scratch".into());
        }
        let (buf, range, retention) = part.buffer_and_physical_range();
        let space = buf
            .retained_region(range, retention)
            .map_err(|e| e.to_string())?;
        if space.element_type() != ElementType::U8
            || space.length_bytes() != r.workspace_bytes()
            || space.device_ptr() % ALIGN != 0
        {
            return Err("invalid spatial FMHA scratch type, extent or alignment".into());
        }
        regions.push(space);
        for (i, region) in regions.iter().enumerate() {
            if !Arc::ptr_eq(region.context(), self.owner.context()) || region.device_ptr() % 16 != 0
            {
                return Err("spatial FMHA context or alignment mismatch".into());
            }
            for prev in &regions[..i] {
                nonoverlapping_ranges(
                    prev.device_ptr(),
                    prev.length_bytes(),
                    region.device_ptr(),
                    region.length_bytes(),
                )?;
            }
        }
        let owner = Arc::clone(&self.owner);
        CudaDeviceCommand::operation(OPERATOR, regions, move |stream, regions| {
            owner
                .context()
                .bind_to_thread()
                .map_err(|e| CudaDeviceRuntimeError::driver("spatial FMHA context", e))?;
            let span = |i: usize| Span {
                address: regions[i].device_ptr(),
                bytes: regions[i].length_bytes(),
            };
            run_native(
                &r,
                &Bindings {
                    qkv: span(0),
                    output: span(1),
                    workspace: span(2),
                },
                stream.cu_stream().cast(),
            )
        })
        .and_then(|c| {
            c.with_tensor_work(s.image_bytes / 2, s.operations, 3 * u64::from(r.batches), 0)
        })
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
                "spatial FMHA estimator received another operation",
            ));
        }
        let s = shape(r.values(), r.attributes()).map_err(invalid_plan)?;
        self.owner
            .context()
            .bind_to_thread()
            .map_err(|e| invalid_plan(e.to_string()))?;
        prepare_native(&s.request).map_err(invalid_plan)?;
        let scratch = ProviderWorkspaceRequirement::from_formula(
            ProviderWorkspaceSizeFormula::fixed(s.request.workspace_bytes())?,
            ALIGN,
            ProviderWorkspaceScope::Invocation,
            ProviderWorkspaceReusePolicy::OverwriteBeforeRead,
            DynamicStorageRequirement::contiguous(),
        )?;
        OperationResourceEstimate::new(
            self.descriptor.resource_estimator_id(),
            self.descriptor.resource_estimator_version(),
            self.descriptor
                .resource_estimator_implementation_fingerprint(),
            r.input_fingerprint(),
            ALIGN,
            Some(scratch),
            None,
        )
        .with_prepared_implementation_fingerprint(self.fingerprint(s.request))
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
        inv: BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    ) -> Result<EncodedDeviceOperation<CudaDeviceCommand>, OperationFailure> {
        Err(provider_failure(
            inv.participants()[0].identity().clone(),
            "cuda.cutlass_spatial_attention.bf16.encode",
            "requires fixed tensor work".into(),
        ))
    }
    fn encode_tensor_selected(
        &self,
        inv: TensorOperationInvocation<'_, CudaDeviceBuffer>,
    ) -> Result<Option<EncodedDeviceOperation<CudaDeviceCommand>>, OperationFailure> {
        let who = inv.participants()[0].identity().clone();
        self.encode(inv)
            .map(EncodedDeviceOperation::compute)
            .map(Some)
            .map_err(|e| provider_failure(who, "cuda.cutlass_spatial_attention.bf16.encode", e))
    }
}

fn prepare_native(r: &Request) -> Result<(), String> {
    #[cfg(feature = "cuda-cutlass-spatial-bf16-attention")]
    {
        let mut info = Info::default();
        let status = unsafe { ferrum_cutlass_spatial_bf16_prepare_v1(r, &mut info) };
        if status != 0
            || info.abi != 1
            || info.size as usize != size_of::<Info>()
            || info.workspace_bytes != r.workspace_bytes()
        {
            return Err(format!(
                "spatial FMHA native preparation status {status} or workspace disagreement"
            ));
        }
        Ok(())
    }
    #[cfg(not(feature = "cuda-cutlass-spatial-bf16-attention"))]
    {
        let _ = r;
        Err("spatial FMHA feature absent".into())
    }
}
fn run_native(
    r: &Request,
    b: &Bindings,
    stream: *mut std::ffi::c_void,
) -> Result<(), CudaDeviceRuntimeError> {
    #[cfg(feature = "cuda-cutlass-spatial-bf16-attention")]
    {
        let status = unsafe { ferrum_cutlass_spatial_bf16_run_v1(r, b, stream) };
        if status != 0 {
            return Err(CudaDeviceRuntimeError::contract(format!(
                "spatial FMHA native status {status}"
            )));
        }
        Ok(())
    }
    #[cfg(not(feature = "cuda-cutlass-spatial-bf16-attention"))]
    {
        let _ = (r, b, stream);
        Err(CudaDeviceRuntimeError::contract(
            "spatial FMHA feature absent",
        ))
    }
}
#[cfg(feature = "cuda-cutlass-spatial-bf16-attention")]
unsafe extern "C" {
    fn ferrum_cutlass_spatial_bf16_prepare_v1(
        r: *const Request,
        info: *mut Info,
    ) -> std::ffi::c_int;
    fn ferrum_cutlass_spatial_bf16_run_v1(
        r: *const Request,
        b: *const Bindings,
        stream: *mut std::ffi::c_void,
    ) -> std::ffi::c_int;
}
