//! Explicit native INT8 QK / FP16 PV SageAttention selected by its own operation.
use super::*;
use crate::backend::cuda::vnext_runtime::CudaOptionalModuleRetention;
use crate::native_ops::sage_dense::{self as declaration, SageDenseOperation};
use ferrum_native_ops::sage_dense::{
    Bindings, GroupBindings, GroupRequest, Info, Request, Span, OPERATOR,
};
use ferrum_runtime::{
    CrossAttentionBf16Geometry, DynamicStorageRequirement, ProviderWorkspaceRequirement,
    ProviderWorkspaceReusePolicy, ProviderWorkspaceScope, ProviderWorkspaceSizeFormula,
    SharedPrefixAttentionBf16Geometry,
};

const ALIGN: u64 = 256;
#[derive(Debug, Clone)]
pub struct CudaSageDenseConfig {
    pub opaque_memory_bytes: u64,
    pub opaque_memory_profile: String,
}

pub fn cuda_vnext_sage_dense_provider(
    runtime: &CudaDeviceRuntime,
    config: &CudaSageDenseConfig,
) -> Result<Box<dyn OperationProvider<CudaDeviceRuntime>>, CudaDeviceRuntimeError> {
    provider(runtime, config, SageDenseOperation::Rectangular)
}
pub fn cuda_vnext_sage_dense_shared_prefix_provider(
    runtime: &CudaDeviceRuntime,
    config: &CudaSageDenseConfig,
) -> Result<Box<dyn OperationProvider<CudaDeviceRuntime>>, CudaDeviceRuntimeError> {
    provider(runtime, config, SageDenseOperation::SharedPrefix)
}
fn provider(
    runtime: &CudaDeviceRuntime,
    config: &CudaSageDenseConfig,
    operation: SageDenseOperation,
) -> Result<Box<dyn OperationProvider<CudaDeviceRuntime>>, CudaDeviceRuntimeError> {
    if !cfg!(feature = "cuda-sage-dense-attention") {
        return Err(CudaDeviceRuntimeError::contract(
            "dense SageAttention requires the locked cuda-sage-dense-attention feature",
        ));
    }
    if config.opaque_memory_bytes == 0
        || config.opaque_memory_profile.trim().is_empty()
        || config.opaque_memory_profile.len() > 256
        || !config
            .opaque_memory_profile
            .bytes()
            .all(|x| x.is_ascii() && !x.is_ascii_control())
    {
        return Err(CudaDeviceRuntimeError::contract(
            "dense SageAttention requires a positive static module allowance and an ASCII profile",
        ));
    }
    let descriptor = declaration::provider_descriptor(runtime.descriptor(), operation)
        .map_err(contract_error)?;
    let mut artifacts = crate::native_ops::compiled_native_operator_artifacts()
        .iter()
        .filter(|a| a.operator == OPERATOR);
    let artifact = artifacts.next().ok_or_else(|| {
        CudaDeviceRuntimeError::contract(
            "dense SageAttention artifact missing from native operator lock",
        )
    })?;
    if artifacts.next().is_some() {
        return Err(CudaDeviceRuntimeError::contract(
            "ambiguous dense SageAttention artifact",
        ));
    }
    let identity = serde_json::to_vec(artifact)
        .map_err(|e| CudaDeviceRuntimeError::contract(e.to_string()))?;
    let identity = implementation_fingerprint(&[
        &identity,
        descriptor.provider_implementation_fingerprint().as_bytes(),
        config.opaque_memory_profile.as_bytes(),
        &config.opaque_memory_bytes.to_le_bytes(),
    ]);
    let owner = runtime.retain_dense_sage_module(&identity, config.opaque_memory_bytes)?;
    owner
        .context()
        .bind_to_thread()
        .map_err(|e| CudaDeviceRuntimeError::driver("dense SageAttention context", e))?;
    Ok(Box::new(Provider {
        descriptor,
        operation,
        owner,
        identity,
    }))
}
struct Provider {
    descriptor: OperationProviderDescriptor,
    operation: SageDenseOperation,
    owner: Arc<CudaOptionalModuleRetention>,
    identity: String,
}
#[derive(Clone, Copy)]
enum NativeRequest {
    Rectangular(Request),
    Grouped(GroupRequest),
}
struct Shape {
    request: NativeRequest,
    scratch: u64,
    input_bytes: Vec<u64>,
    operations: u64,
}
fn shape(
    operation: SageDenseOperation,
    values: &[ResolvedValueBinding],
    attrs: &BTreeMap<AttributeId, SemanticValue>,
) -> Result<Shape, String> {
    let input = |i| binding(values, ResolvedValueRole::Input, i).map(|b| b.tensor());
    let y = binding(values, ResolvedValueRole::Output, 0)?.tensor();
    if matches!(operation, SageDenseOperation::SharedPrefix) {
        if values.len() != 6 {
            return Err("shared prefix SageAttention requires five inputs".into());
        }
        let g = SharedPrefixAttentionBf16Geometry::new(
            input(0)?,
            input(1)?,
            input(2)?,
            input(3)?,
            input(4)?,
            y,
            attrs,
        )
        .map_err(|e| e.to_string())?;
        let request = GroupRequest::new(
            g.groups(),
            u32::try_from(g.heads()).map_err(|_| "SageAttention heads exceed native ABI")?,
            g.query_per_group(),
            g.prefix_rows(),
            g.suffix_per_group(),
            u32::try_from(g.head_dim())
                .map_err(|_| "SageAttention head dimension exceeds native ABI")?,
            g.effective_scale(),
        )?;
        let input_bytes = (0..5)
            .map(|i| input(i)?.minimum_storage_bytes().map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(Shape {
            request: NativeRequest::Grouped(request),
            scratch: request.workspace_bytes()?,
            input_bytes,
            operations: g.logical_arithmetic_operations(),
        });
    }
    if values.len() != 4 {
        return Err("dense SageAttention requires Q,K,V and Y".into());
    }
    let g = CrossAttentionBf16Geometry::new(
        binding(values, ResolvedValueRole::Input, 0)?.tensor(),
        binding(values, ResolvedValueRole::Input, 1)?.tensor(),
        binding(values, ResolvedValueRole::Input, 2)?.tensor(),
        binding(values, ResolvedValueRole::Output, 0)?.tensor(),
        attrs,
    )
    .map_err(|e| e.to_string())?;
    for b in 0..g.batch() {
        if g.valid_keys(b as usize).map(u64::from) != Some(g.key_value_length()) {
            return Err("dense SageAttention requires entirely visible keys".into());
        }
    }
    let u = |n| u32::try_from(n).map_err(|_| "dense SageAttention geometry exceeds the native ABI");
    let request = Request::new(
        u(g.batch())?,
        u(g.heads())?,
        u(g.query_length())?,
        u(g.key_value_length())?,
        u(g.head_dim())?,
        g.effective_scale(),
    )?;
    let scratch = request.workspace_bytes()?;
    Ok(Shape {
        request: NativeRequest::Rectangular(request),
        scratch,
        input_bytes: vec![g.query_bytes(), g.key_value_bytes(), g.key_value_bytes()],
        operations: g.logical_arithmetic_operations(),
    })
}
impl Provider {
    fn fingerprint(&self, s: &Shape) -> String {
        let material = match s.request {
            NativeRequest::Rectangular(r) => [
                0,
                r.batches,
                r.heads,
                r.queries,
                r.keys,
                0,
                r.dimension,
                r.scale.to_bits(),
            ],
            NativeRequest::Grouped(r) => [
                1,
                r.groups,
                r.heads,
                r.queries,
                r.prefix,
                r.suffix,
                r.dimension,
                r.scale.to_bits(),
            ],
        };
        let shape = material
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        implementation_fingerprint(&[self.identity.as_bytes(), &shape, &s.scratch.to_le_bytes()])
    }
    fn encode(
        &self,
        inv: TensorOperationInvocation<'_, CudaDeviceBuffer>,
    ) -> Result<CudaDeviceCommand, String> {
        let [p] = inv.participants() else {
            return Err("dense SageAttention expects one participant".into());
        };
        if inv.operation().id != *self.descriptor.operation_id()
            || !matches!(p.work(), NodeWorkContract::Fixed)
            || !inv.resource_work_shape().resource_work().is_tensor()
        {
            return Err("dense SageAttention fixed work required".into());
        }
        let s = shape(self.operation, p.bindings(), p.attributes())?;
        if inv.prepared_implementation_fingerprint() != Some(self.fingerprint(&s).as_str()) {
            return Err("dense SageAttention native preparation mismatch".into());
        }
        let inputs = s.input_bytes.len();
        let q_bytes = s.input_bytes[0];
        let mut regions = Vec::with_capacity(inputs + 2);
        for (index, &bytes) in s.input_bytes.iter().enumerate() {
            regions.push(retained_region(
                p,
                binding(p.bindings(), ResolvedValueRole::Input, index as u32)?,
                bytes,
            )?);
        }
        regions.push(retained_region(
            p,
            binding(p.bindings(), ResolvedValueRole::Output, 0)?,
            q_bytes,
        )?);
        let scratch = p
            .scratch_view()
            .ok_or("dense SageAttention workspace missing")?;
        let pieces = scratch.translate(0, s.scratch).map_err(|e| e.to_string())?;
        let mut pieces = pieces.iter();
        let piece = pieces.next().ok_or("empty dense SageAttention workspace")?;
        if pieces.next().is_some() {
            return Err("dense SageAttention requires contiguous workspace".into());
        }
        let (buffer, range, retention) = piece.buffer_and_physical_range();
        let workspace = buffer
            .retained_region(range, retention)
            .map_err(|e| e.to_string())?;
        if workspace.element_type() != ElementType::U8
            || workspace.length_bytes() != s.scratch
            || workspace.device_ptr() % ALIGN != 0
        {
            return Err("dense SageAttention workspace extent/type/alignment mismatch".into());
        }
        regions.push(workspace);
        if regions
            .iter()
            .any(|r| !Arc::ptr_eq(r.context(), self.owner.context()))
        {
            return Err("dense SageAttention bindings use multiple contexts".into());
        }
        if regions.iter().any(|region| region.device_ptr() % 16 != 0) {
            return Err("misaligned dense SageAttention binding".into());
        }
        for (index, write) in regions.iter().enumerate().skip(inputs) {
            for previous in &regions[..index] {
                nonoverlapping_ranges(
                    previous.device_ptr(),
                    previous.length_bytes(),
                    write.device_ptr(),
                    write.length_bytes(),
                )?;
            }
        }
        let owner = self.owner.clone();
        let req = s.request;
        CudaDeviceCommand::operation(OPERATOR, regions, move |stream, regions| {
            owner
                .context()
                .bind_to_thread()
                .map_err(|e| CudaDeviceRuntimeError::driver("dense SageAttention context", e))?;
            let span = |i: usize| Span {
                address: regions[i].device_ptr(),
                bytes: regions[i].length_bytes(),
            };
            run_native(req, span, stream.cu_stream().cast())
        })
        .and_then(|c| {
            c.with_tensor_work(
                q_bytes / 2,
                s.operations,
                match req {
                    NativeRequest::Rectangular(_) => 3,
                    NativeRequest::Grouped(_) => 4,
                },
                0,
            )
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
                "dense SageAttention estimator received another operation",
            ));
        }
        let s = shape(self.operation, r.values(), r.attributes()).map_err(invalid_plan)?;
        prepare_native(s.request, s.scratch).map_err(invalid_plan)?;
        let scratch = ProviderWorkspaceRequirement::from_formula(
            ProviderWorkspaceSizeFormula::fixed(s.scratch)?,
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
        .with_prepared_implementation_fingerprint(self.fingerprint(&s))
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
            "cuda.sage_dense_attention.bf16.encode",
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
            .map_err(|e| provider_failure(who, "cuda.sage_dense_attention.bf16.encode", e))
    }
}

fn prepare_native(r: NativeRequest, expected: u64) -> Result<(), String> {
    #[cfg(feature = "cuda-sage-dense-attention")]
    {
        let mut info = Info::default();
        let status = unsafe {
            match r {
                NativeRequest::Rectangular(r) => ferrum_sage_dense_prepare_v1(&r, &mut info),
                NativeRequest::Grouped(r) => ferrum_sage_dense_group_prepare_v1(&r, &mut info),
            }
        };
        if status != 0
            || info.abi != 1
            || info.size as usize != std::mem::size_of::<Info>()
            || info.workspace_bytes != expected
        {
            return Err(format!("dense SageAttention native preparation disagrees with admitted geometry ({status})"));
        }
        Ok(())
    }
    #[cfg(not(feature = "cuda-sage-dense-attention"))]
    {
        let _ = (r, expected);
        Err("dense SageAttention lock feature absent".into())
    }
}
fn run_native(
    r: NativeRequest,
    span: impl Fn(usize) -> Span,
    stream: *mut std::ffi::c_void,
) -> Result<(), CudaDeviceRuntimeError> {
    #[cfg(feature = "cuda-sage-dense-attention")]
    {
        let status = unsafe {
            match r {
                NativeRequest::Rectangular(r) => ferrum_sage_dense_run_v1(
                    &r,
                    &Bindings {
                        q: span(0),
                        k: span(1),
                        v: span(2),
                        y: span(3),
                        workspace: span(4),
                    },
                    stream,
                ),
                NativeRequest::Grouped(r) => ferrum_sage_dense_group_run_v1(
                    &r,
                    &GroupBindings {
                        q: span(0),
                        prefix_k: span(1),
                        prefix_v: span(2),
                        suffix_k: span(3),
                        suffix_v: span(4),
                        y: span(5),
                        workspace: span(6),
                    },
                    stream,
                ),
            }
        };
        if status != 0 {
            return Err(CudaDeviceRuntimeError::contract(format!(
                "dense SageAttention native status {status}"
            )));
        }
        Ok(())
    }
    #[cfg(not(feature = "cuda-sage-dense-attention"))]
    {
        let _ = (r, span, stream);
        Err(CudaDeviceRuntimeError::contract(
            "dense SageAttention lock feature absent",
        ))
    }
}
#[cfg(feature = "cuda-sage-dense-attention")]
unsafe extern "C" {
    fn ferrum_sage_dense_group_prepare_v1(request: *const GroupRequest, out: *mut Info) -> i32;
    fn ferrum_sage_dense_group_run_v1(
        request: *const GroupRequest,
        bindings: *const GroupBindings,
        stream: *mut std::ffi::c_void,
    ) -> i32;
    fn ferrum_sage_dense_prepare_v1(request: *const Request, out: *mut Info) -> i32;
    fn ferrum_sage_dense_run_v1(
        request: *const Request,
        bindings: *const Bindings,
        stream: *mut std::ffi::c_void,
    ) -> i32;
}
