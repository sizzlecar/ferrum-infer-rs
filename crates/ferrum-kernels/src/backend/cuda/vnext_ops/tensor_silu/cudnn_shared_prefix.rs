//! All-valid noncausal query groups with one common prefix. cuDNN receives the
//! same per-group Q/K/V bytes and dimensions as separate rectangular invocations.
use super::cudnn_attention::layout::{ScratchLayout, SCRATCH_ALIGNMENT};
use super::*;
use crate::backend::cuda::vnext_runtime::{
    CudaCudnnSdpaCache, CudnnSdpaBindings, CudnnSdpaPlan, CudnnSdpaSignature,
};
use ferrum_runtime::{
    shared_prefix_attention_bf16_contract, DynamicStorageRequirement, ProviderWorkspaceRequirement,
    ProviderWorkspaceReusePolicy, ProviderWorkspaceScope, ProviderWorkspaceSizeFormula,
    SharedPrefixAttentionBf16Geometry as Geometry, SHARED_PREFIX_ATTENTION_BF16_CAPABILITY_ID,
    SHARED_PREFIX_ATTENTION_BF16_OPERATION_ID,
};
use sha2::{Digest, Sha256};
const NUMERICAL_PROFILE_ID: &str = "cuda.cudnn920.shared_prefix_attention.bf16.v1";
const PROVIDER: &str = "provider.cuda.shared_prefix_attention.bf16.cudnn920";
const ESTIMATOR: &str = "resource-estimator.cuda.shared_prefix_attention.bf16.cudnn920";
pub(super) fn provider(
    device: &DeviceDescriptor,
    kernels: &Arc<RetainedFunctions>,
    cache: Arc<CudaCudnnSdpaCache>,
) -> Result<Box<dyn OperationProvider<CudaDeviceRuntime>>, CudaDeviceRuntimeError> {
    let capability =
        CapabilityId::new(SHARED_PREFIX_ATTENTION_BF16_CAPABILITY_ID).map_err(contract_error)?;
    if !device.capabilities.contains(&capability) {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA runtime lacks shared-prefix attention capability",
        ));
    }
    let contract = shared_prefix_attention_bf16_contract().map_err(contract_error)?;
    let implementation = implementation_fingerprint(&[
        numerical_fingerprint().as_bytes(),
        NUMERICAL_PROFILE_ID.as_bytes(),
        cache.fingerprint().as_bytes(),
        include_bytes!("cudnn_shared_prefix.rs"),
    ]);
    let estimator = implementation_fingerprint(&[ESTIMATOR.as_bytes(), implementation.as_bytes()]);
    let descriptor = OperationProviderDescriptor::new(
        ProviderId::new(PROVIDER).map_err(contract_error)?,
        contract.descriptor().id.clone(),
        contract
            .descriptor()
            .fingerprint()
            .map_err(contract_error)?,
        implementation,
        ProviderExecutionSemantics::bitwise_eager_only(),
        contract.descriptor().version,
        device.id.clone(),
        BTreeSet::from([capability]),
        BTreeSet::new(),
        BTreeSet::new(),
        super::super::transformer::contiguous_bindings(5),
        ESTIMATOR,
        ContractVersion::new(1, 0),
        estimator,
    )
    .map_err(contract_error)?
    .with_fixed_tensor_work(true);
    Ok(Box::new(Provider {
        descriptor,
        kernels: Arc::clone(kernels),
        cache,
    }))
}

struct Provider {
    descriptor: OperationProviderDescriptor,
    kernels: Arc<RetainedFunctions>,
    cache: Arc<CudaCudnnSdpaCache>,
}

fn geometry(
    bindings: &[ResolvedValueBinding],
    attrs: &BTreeMap<AttributeId, SemanticValue>,
) -> Result<Geometry, String> {
    if bindings.len() != 6 {
        return Err("shared-prefix attention requires Q, two K/V pairs and Y".into());
    }
    let input = |n| binding(bindings, ResolvedValueRole::Input, n).map(|v| v.tensor());
    Geometry::new(
        input(0)?,
        input(1)?,
        input(2)?,
        input(3)?,
        input(4)?,
        binding(bindings, ResolvedValueRole::Output, 0)?.tensor(),
        attrs,
    )
    .map_err(|e| e.to_string())
}
struct Prepared {
    prefix: Arc<CudnnSdpaPlan>,
    extended: Arc<CudnnSdpaPlan>,
    scratch: ScratchLayout,
}
impl Prepared {
    fn fingerprint(&self) -> String {
        let mut digest = Sha256::new();
        digest.update(b"ferrum.cuda.shared-prefix-attention.prepared.v1\0");
        digest.update(self.prefix.fingerprint().as_bytes());
        digest.update(self.extended.fingerprint().as_bytes());
        format!("{:x}", digest.finalize())
    }
}
impl Provider {
    fn plans(&self, g: Geometry, prepare: bool) -> Result<Prepared, String> {
        let get = |keys: u32| {
            let cols = i64::try_from(g.columns()).map_err(|_| "attention width exceeds i64")?;
            let stride = |rows| {
                cols.checked_mul(i64::from(rows))
                    .ok_or("attention stride overflow")
            };
            let signature = CudnnSdpaSignature {
                batch: 1,
                heads: g.heads() as i64,
                key_value_heads: g.heads() as i64,
                causal: false,
                query_length: i64::from(g.query_per_group()),
                key_value_length: i64::from(keys),
                head_dim: g.head_dim() as i64,
                query_batch_stride: stride(g.query_per_group())?,
                key_value_batch_stride: stride(keys)?,
                output_batch_stride: stride(g.query_per_group())?,
                scale_bits: g.effective_scale().to_bits(),
            };
            signature.validate()?;
            if prepare {
                self.cache.prepare(signature)
            } else {
                self.cache.lookup(&signature)
            }
            .map_err(|e| e.to_string())
        };
        let keys = g.prefix_rows() + g.suffix_per_group();
        let prefix = get(g.prefix_rows())?;
        let extended = get(keys)?;
        let scratch = ScratchLayout::new(
            1,
            keys,
            g.columns(),
            prefix.workspace_bytes().max(extended.workspace_bytes()),
        )?;
        Ok(Prepared {
            prefix,
            extended,
            scratch,
        })
    }
}

impl OperationResourceEstimator for Provider {
    fn descriptor(&self) -> &OperationProviderDescriptor {
        &self.descriptor
    }
    fn estimate_resources(
        &self,
        request: OperationResourceEstimateRequest<'_>,
    ) -> Result<OperationResourceEstimate, VNextError> {
        if request.operation().id != *self.descriptor.operation_id()
            || request.operation().fingerprint()? != self.descriptor.operation_fingerprint()
        {
            return Err(invalid_plan("shared-prefix estimator operation mismatch"));
        }
        let g = geometry(request.values(), request.attributes()).map_err(invalid_plan)?;
        let p = self.plans(g, true).map_err(invalid_plan)?;
        let scratch = ProviderWorkspaceRequirement::from_formula(
            ProviderWorkspaceSizeFormula::fixed(p.scratch.bytes)?,
            SCRATCH_ALIGNMENT,
            ProviderWorkspaceScope::Invocation,
            ProviderWorkspaceReusePolicy::OverwriteBeforeRead,
            DynamicStorageRequirement::contiguous(),
        )?;
        OperationResourceEstimate::new(
            self.descriptor.resource_estimator_id(),
            self.descriptor.resource_estimator_version(),
            self.descriptor
                .resource_estimator_implementation_fingerprint(),
            request.input_fingerprint(),
            SCRATCH_ALIGNMENT,
            Some(scratch),
            None,
        )
        .with_prepared_implementation_fingerprint(p.fingerprint())?
        .with_prepared_implementation_retention(Arc::new(p))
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
        invocation: BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    ) -> Result<EncodedDeviceOperation<CudaDeviceCommand>, OperationFailure> {
        Err(provider_failure(
            invocation.participants()[0].identity().clone(),
            "cuda.shared_prefix_attention.bf16.encode",
            "fixed tensor work is required".into(),
        ))
    }

    fn encode_tensor_selected(
        &self,
        invocation: TensorOperationInvocation<'_, CudaDeviceBuffer>,
    ) -> Result<Option<EncodedDeviceOperation<CudaDeviceCommand>>, OperationFailure> {
        let identity = invocation.participants()[0].identity().clone();
        self.encode(invocation)
            .map(EncodedDeviceOperation::compute)
            .map(Some)
            .map_err(|e| provider_failure(identity, "cuda.shared_prefix_attention.bf16.encode", e))
    }
}

impl Provider {
    fn encode(
        &self,
        invocation: TensorOperationInvocation<'_, CudaDeviceBuffer>,
    ) -> Result<CudaDeviceCommand, String> {
        let [part] = invocation.participants() else {
            return Err("shared-prefix attention requires one participant".into());
        };
        if invocation.operation().id.as_str() != SHARED_PREFIX_ATTENTION_BF16_OPERATION_ID
            || !matches!(part.work(), NodeWorkContract::Fixed)
            || !invocation.resource_work_shape().resource_work().is_tensor()
        {
            return Err("shared-prefix attention requires its fixed tensor contract".into());
        }
        let g = geometry(part.bindings(), part.attributes())?;
        let p = self.plans(g, false)?;
        if invocation.prepared_implementation_fingerprint() != Some(p.fingerprint().as_str()) {
            return Err("shared-prefix native plans changed after admission".into());
        }
        let mut regions = Vec::with_capacity(7);
        for ordinal in 0..6 {
            let (role, index) = if ordinal == 5 {
                (ResolvedValueRole::Output, 0)
            } else {
                (ResolvedValueRole::Input, ordinal)
            };
            let b = binding(part.bindings(), role, index)?;
            regions.push(super::super::tensor_storage::single_component(part, b, 16)?);
        }
        let scratch =
            super::super::tensor_storage::scratch(part, p.scratch.bytes, SCRATCH_ALIGNMENT)?;
        for (i, r) in regions.iter().enumerate() {
            nonoverlapping_ranges(
                r.device_ptr(),
                r.length_bytes(),
                scratch.device_ptr(),
                scratch.length_bytes(),
            )?;
            if i < 5 {
                nonoverlapping_ranges(
                    r.device_ptr(),
                    r.length_bytes(),
                    regions[5].device_ptr(),
                    regions[5].length_bytes(),
                )?;
            }
        }
        let base = scratch.device_ptr();
        let value_base = base + p.scratch.value_offset;
        let q_lengths = base + p.scratch.query_lengths_offset;
        let k_lengths = base + p.scratch.key_lengths_offset;
        let columns = g.columns();
        let row_bytes = columns * 2;
        let query_step = u64::from(g.query_per_group()) * row_bytes;
        let prefix_bytes = u64::from(g.prefix_rows()) * row_bytes;
        let suffix_bytes = u64::from(g.suffix_per_group()) * row_bytes;
        let bind = |group: u32| {
            let (plan, k, v) = if group == 0 {
                (&p.prefix, regions[1].device_ptr(), regions[2].device_ptr())
            } else {
                (&p.extended, base, value_base)
            };
            let offset = u64::from(group) * query_step;
            plan.bind(CudnnSdpaBindings {
                q: regions[0].device_ptr() + offset,
                k,
                v,
                o: regions[5].device_ptr() + offset,
                seq_len_q: q_lengths,
                seq_len_kv: k_lengths,
                workspace: if plan.workspace_bytes() > 0 {
                    base + p.scratch.workspace_offset
                } else {
                    0
                },
                workspace_bytes: plan.workspace_bytes(),
            })
            .map_err(|e| e.to_string())
        };
        let mut calls = Vec::new();
        calls
            .try_reserve_exact(g.groups() as usize)
            .map_err(|e| e.to_string())?;
        for group in 0..g.groups() {
            calls.push(bind(group)?);
        }
        let first_mask = attention::NativeMask::isolated_sequences(g.prefix_rows(), 1)?;
        let extended_keys = g.prefix_rows() + g.suffix_per_group();
        let extended_mask = attention::NativeMask::isolated_sequences(extended_keys, 1)?;
        regions.push(scratch);
        let kernels = self.kernels.clone();
        let elements = u64::from(g.groups()) * query_step / 2;
        CudaDeviceCommand::operation(
            "vnext_cudnn_shared_prefix_attention_bf16",
            regions,
            move |stream, views| {
                let set_lengths = |keys: u32, mask: &attention::NativeMask| {
                    let one = 1u32;
                    let zero = 0u32;
                    let query = g.query_per_group();
                    let mut launch = stream.launch_builder(kernels.fused_attention_function(1));
                    launch
                        .arg(&base)
                        .arg(&value_base)
                        .arg(&base)
                        .arg(&value_base)
                        .arg(&q_lengths)
                        .arg(&k_lengths)
                        .arg(&columns)
                        .arg(&keys)
                        .arg(&zero)
                        .arg(&one)
                        .arg(&query)
                        .arg(&keys)
                        .arg(&keys)
                        .arg(&zero)
                        .arg(mask);
                    unsafe {
                        launch.launch(LaunchConfig {
                            grid_dim: (1, 1, 1),
                            block_dim: (THREADS, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }
                    .map_err(|e| CudaDeviceRuntimeError::driver("shared-prefix lengths", e))?;
                    Ok::<_, CudaDeviceRuntimeError>(())
                };
                let copy = |dst, src, bytes: u64| {
                    // Source, destination and stream are retained through this admitted Core command.
                    unsafe {
                        cudarc::driver::result::memcpy_dtod_async(
                            dst,
                            src,
                            bytes as usize,
                            stream.cu_stream(),
                        )
                    }
                    .map_err(|e| CudaDeviceRuntimeError::driver("shared-prefix payload copy", e))
                };
                set_lengths(g.prefix_rows(), &first_mask)?;
                calls[0].execute(stream)?;
                copy(base, views[1].device_ptr(), prefix_bytes)?;
                copy(value_base, views[2].device_ptr(), prefix_bytes)?;
                set_lengths(extended_keys, &extended_mask)?;
                for (i, call) in calls[1..].iter().enumerate() {
                    let offset = i as u64 * suffix_bytes;
                    copy(
                        base + prefix_bytes,
                        views[3].device_ptr() + offset,
                        suffix_bytes,
                    )?;
                    copy(
                        value_base + prefix_bytes,
                        views[4].device_ptr() + offset,
                        suffix_bytes,
                    )?;
                    call.execute(stream)?;
                }
                Ok(())
            },
        )
        .and_then(|c| {
            c.with_tensor_work(
                elements,
                g.logical_arithmetic_operations(),
                u64::from(g.groups()) + 2,
                2 * u64::from(g.groups()),
            )
        })
        .map_err(|e| e.to_string())
    }
}
