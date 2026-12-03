//! cuDNN BF16 NCHW convolution with explicitly admitted padding/workspace.
//! PyTorch v2.13 Convolution.cpp:1502-1509 writes convolution BF16 before
//! separately adding BF16 bias. No fused bias/activation entrypoint is used.

use super::*;
use crate::backend::cuda::vnext_runtime::{
    CudaCudnnConfig, CudaCudnnOwner, CudaCudnnSdpaCache, CudnnConv2dDescriptor,
    CudnnSdpaPlanPolicy, PreparedConv,
};
use ferrum_runtime::{
    conv2d_bf16_contract, Conv2dBf16Geometry, Conv2dPaddingMode, DynamicStorageRequirement,
    PhysicalWeightLayout, ProviderWorkspaceRequirement, ProviderWorkspaceReusePolicy,
    ProviderWorkspaceScope, ProviderWorkspaceSizeFormula, WeightFormatId,
    CONV2D_BF16_CAPABILITY_ID, CONV2D_BF16_OPERATION_ID,
};

pub const NUMERICAL_PROFILE_ID: &str = "cuda.cudnn9.conv2d.bf16_f32.separate_bias.v1";
pub const NUMERICAL_IDENTITY: &str = concat!(
    "NCHW/OIHW-cross-correlation;BF16-input-weight-output;FP32-compute;",
    "padding-mode-is-a-plan-attribute:explicit-materialized-zero-or-implicit-symmetric-cuDNN-descriptor;",
    "implicit-mode-has-no-materialized-padding-scratch;deterministic-v7-heuristic-within-admitted-workspace;",
    "prepare-selects-algorithm-and-actual-workspace;compiled-plan-retains-selection;",
    "math=DEFAULT-or-TENSOR_OP;no-ALLOW_CONVERSION;no-find-or-unbudgeted-workspace;",
    "B(convolution)-then-B(RN32(output+bias));nonfinite-padding-paths-not-asserted-equivalent;",
    "no-Torch-or-Reference-bitwise-claim;",
    "logical-work=nominal-2*output-elements*reduction-extent"
);
const PROVIDER: &str = "provider.cuda.conv2d.bf16.cudnn9";
const ESTIMATOR: &str = "resource-estimator.cuda.conv2d.bf16.cudnn9";
const SCRATCH_ALIGNMENT: u64 = 256;

/// One shared native module plus one separately charged cuDNN owner. Each
/// requested native operation must be advertised by the runtime descriptor.
pub(crate) fn providers(
    runtime: &CudaDeviceRuntime,
    config: &CudaCudnnConfig,
    selected: &[CudaTensorOperation],
) -> Result<Vec<Box<dyn OperationProvider<CudaDeviceRuntime>>>, CudaDeviceRuntimeError> {
    providers_impl(runtime, config, selected, None, false, false)
}

pub(crate) fn providers_with_sdpa(
    runtime: &CudaDeviceRuntime,
    config: &CudaCudnnConfig,
    policy: CudnnSdpaPlanPolicy,
    selected: &[CudaTensorOperation],
) -> Result<Vec<Box<dyn OperationProvider<CudaDeviceRuntime>>>, CudaDeviceRuntimeError> {
    providers_impl(runtime, config, selected, Some(policy), false, false)
}

pub(crate) fn providers_with_cross_attention(
    runtime: &CudaDeviceRuntime,
    config: &CudaCudnnConfig,
    policy: CudnnSdpaPlanPolicy,
    selected: &[CudaTensorOperation],
) -> Result<Vec<Box<dyn OperationProvider<CudaDeviceRuntime>>>, CudaDeviceRuntimeError> {
    providers_impl(runtime, config, selected, Some(policy), true, false)
}

pub(crate) fn providers_with_causal_gqa(
    runtime: &CudaDeviceRuntime,
    config: &CudaCudnnConfig,
    policy: CudnnSdpaPlanPolicy,
    selected: &[CudaTensorOperation],
) -> Result<Vec<Box<dyn OperationProvider<CudaDeviceRuntime>>>, CudaDeviceRuntimeError> {
    providers_impl(runtime, config, selected, Some(policy), false, true)
}

fn providers_impl(
    runtime: &CudaDeviceRuntime,
    config: &CudaCudnnConfig,
    selected: &[CudaTensorOperation],
    sdpa_policy: Option<CudnnSdpaPlanPolicy>,
    cross_attention: bool,
    causal_gqa: bool,
) -> Result<Vec<Box<dyn OperationProvider<CudaDeviceRuntime>>>, CudaDeviceRuntimeError> {
    if cross_attention
        && !runtime.descriptor().capabilities.contains(
            &CapabilityId::new(ferrum_runtime::CROSS_ATTENTION_FUSED_BF16_CAPABILITY_ID)
                .map_err(contract_error)?,
        )
    {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA runtime lacks fused cross attention capability",
        ));
    }
    let capability = CapabilityId::new(CONV2D_BF16_CAPABILITY_ID).map_err(contract_error)?;
    if !runtime.descriptor().capabilities.contains(&capability) {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA runtime lacks BF16 convolution capability",
        ));
    }
    if sdpa_policy.is_some()
        && !runtime.descriptor().capabilities.contains(
            &CapabilityId::new(ferrum_runtime::STRUCTURED_ATTENTION_FUSED_BF16_CAPABILITY_ID)
                .map_err(contract_error)?,
        )
    {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA runtime lacks fused attention capability",
        ));
    }
    let mut descriptors = if selected.is_empty() {
        Vec::new()
    } else {
        selection::runtime_descriptors(runtime, selected)?
    };
    let owner = CudaCudnnOwner::new(runtime, config)?;
    let sdpa = sdpa_policy
        .map(|policy| CudaCudnnSdpaCache::new(runtime, Arc::clone(&owner), policy).map(Arc::new))
        .transpose()?;
    let segmented_sdpa =
        sdpa.is_some() && selected.contains(&CudaTensorOperation::SegmentedAttention);
    let spatial_matmul =
        sdpa.is_some() && selected.contains(&CudaTensorOperation::SpatialAttention);
    if spatial_matmul {
        descriptors.retain(|descriptor| {
            !matches!(
                descriptor,
                selection::SelectedDescriptor::Fixed(CudaTensorOperation::SpatialAttention, _)
            )
        });
    }
    if segmented_sdpa {
        // Replace the selected implementation only in this explicit vendor
        // composition; never register two providers for implicit selection.
        descriptors.retain(|d| {
            !matches!(
                d,
                selection::SelectedDescriptor::Fixed(CudaTensorOperation::SegmentedAttention, _)
            )
        });
    }
    let kernels = RetainedFunctions::load(runtime)?;
    let mut providers = selection::providers_from_descriptors(descriptors, &kernels);
    if spatial_matmul {
        providers.push(spatial_matmul::provider(runtime, &kernels)?);
    }
    if let Some(cache) = sdpa {
        if causal_gqa {
            providers.push(cudnn_gqa::provider(
                runtime.descriptor(),
                Arc::clone(&cache),
            )?);
        }
        if cross_attention {
            providers.push(cudnn_cross_attention::provider(
                runtime.descriptor(),
                &kernels,
                Arc::clone(&cache),
            )?);
        }
        if segmented_sdpa {
            providers.push(cudnn_segmented::provider(
                runtime.descriptor(),
                &kernels,
                Arc::clone(&cache),
            )?);
        }
        providers.push(cudnn_attention::provider(
            runtime.descriptor(),
            &kernels,
            cache,
        )?);
    }
    providers.push(provider(runtime, kernels, owner)?);
    Ok(providers)
}

pub(super) fn provider(
    runtime: &CudaDeviceRuntime,
    kernels: Arc<RetainedFunctions>,
    owner: Arc<CudaCudnnOwner>,
) -> Result<Box<dyn OperationProvider<CudaDeviceRuntime>>, CudaDeviceRuntimeError> {
    let limit = owner.workspace_limit_bytes();
    provider_with_limit(runtime, kernels, owner, limit)
}

pub(super) fn provider_with_limit(
    runtime: &CudaDeviceRuntime,
    kernels: Arc<RetainedFunctions>,
    owner: Arc<CudaCudnnOwner>,
    workspace_limit_bytes: u64,
) -> Result<Box<dyn OperationProvider<CudaDeviceRuntime>>, CudaDeviceRuntimeError> {
    if workspace_limit_bytes >= isize::MAX as u64 {
        return Err(CudaDeviceRuntimeError::contract(
            "invalid BF16 convolution workspace limit",
        ));
    }
    let capability = CapabilityId::new(CONV2D_BF16_CAPABILITY_ID).map_err(contract_error)?;
    if !runtime.descriptor().capabilities.contains(&capability) {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA runtime lacks BF16 convolution capability",
        ));
    }
    let contract = conv2d_bf16_contract().map_err(contract_error)?;
    let implementation = implementation_fingerprint(&[
        numerical_fingerprint().as_bytes(),
        NUMERICAL_PROFILE_ID.as_bytes(),
        NUMERICAL_IDENTITY.as_bytes(),
        owner.fingerprint().as_bytes(),
    ]);
    let implementation = if workspace_limit_bytes == owner.workspace_limit_bytes() {
        implementation
    } else {
        implementation_fingerprint(&[
            implementation.as_bytes(),
            &workspace_limit_bytes.to_le_bytes(),
        ])
    };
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
        runtime.descriptor().id.clone(),
        BTreeSet::from([capability]),
        BTreeSet::from([
            WeightFormatId::new(super::super::DENSE_SAFETENSORS_FORMAT_ID)
                .map_err(contract_error)?,
        ]),
        BTreeSet::new(),
        super::super::transformer::contiguous_bindings(3),
        ESTIMATOR,
        ContractVersion::new(1, 0),
        estimator,
    )
    .map_err(contract_error)?
    .with_fixed_tensor_work(true);
    Ok(Box::new(ConvProvider {
        descriptor,
        kernels,
        owner,
        workspace_limit_bytes,
    }))
}

struct ConvProvider {
    workspace_limit_bytes: u64,
    descriptor: OperationProviderDescriptor,
    kernels: Arc<RetainedFunctions>,
    owner: Arc<CudaCudnnOwner>,
}
impl OperationResourceEstimator for ConvProvider {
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
            return Err(invalid_plan(
                "CUDA convolution estimator received another operation",
            ));
        }
        let s = geometry(request.values(), request.attributes(), 0).map_err(invalid_plan)?;
        let prepared = self
            .owner
            .prepare_convolution_with_limit(s.native, self.workspace_limit_bytes)
            .map_err(|e| invalid_plan(e.to_string()))?;
        let s = s
            .with_workspace(prepared.workspace_bytes())
            .map_err(invalid_plan)?;
        let scratch = if s.scratch_bytes == 0 {
            None
        } else {
            Some(ProviderWorkspaceRequirement::from_formula(
                ProviderWorkspaceSizeFormula::fixed(s.scratch_bytes)?,
                SCRATCH_ALIGNMENT,
                ProviderWorkspaceScope::Invocation,
                ProviderWorkspaceReusePolicy::OverwriteBeforeRead,
                DynamicStorageRequirement::contiguous(),
            )?)
        };
        OperationResourceEstimate::new(
            self.descriptor.resource_estimator_id(),
            self.descriptor.resource_estimator_version(),
            self.descriptor
                .resource_estimator_implementation_fingerprint(),
            request.input_fingerprint(),
            SCRATCH_ALIGNMENT,
            scratch,
            None,
        )
        .with_prepared_implementation_fingerprint(prepared.fingerprint().to_owned())?
        .with_prepared_implementation_retention(prepared)
    }
}
impl OperationProvider<CudaDeviceRuntime> for ConvProvider {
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
            "cuda.conv2d.bf16.encode",
            "CUDA convolution requires fixed tensor work".into(),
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
            .map_err(|e| provider_failure(identity, "cuda.conv2d.bf16.encode", e))
    }
}
impl ConvProvider {
    fn encode(
        &self,
        invocation: TensorOperationInvocation<'_, CudaDeviceBuffer>,
    ) -> Result<CudaDeviceCommand, String> {
        let [p] = invocation.participants() else {
            return Err("CUDA convolution requires one participant".into());
        };
        if invocation.operation().id.as_str() != CONV2D_BF16_OPERATION_ID
            || !matches!(p.work(), NodeWorkContract::Fixed)
            || !invocation.resource_work_shape().resource_work().is_tensor()
        {
            return Err("CUDA convolution requires its fixed tensor contract".into());
        }
        let prepared = invocation
            .prepared_implementation::<PreparedConv>()
            .ok_or("CUDA convolution has no retained prepared implementation")?;
        let s = geometry(p.bindings(), p.attributes(), prepared.workspace_bytes())?;
        prepared.validate_invocation(
            &self.owner,
            s.native,
            invocation.prepared_implementation_fingerprint(),
        )?;
        let mut regions = Vec::with_capacity(5);
        for (ordinal, bytes) in [s.input_bytes, s.weight_bytes, s.bias_bytes]
            .into_iter()
            .enumerate()
        {
            regions.push(retained_region(
                p,
                binding(p.bindings(), ResolvedValueRole::Input, ordinal as u32)?,
                bytes,
            )?);
        }
        let output = retained_region(
            p,
            binding(p.bindings(), ResolvedValueRole::Output, 0)?,
            s.output_bytes,
        )?;
        for input in &regions {
            nonoverlapping_ranges(
                input.device_ptr(),
                input.length_bytes(),
                output.device_ptr(),
                output.length_bytes(),
            )?;
        }
        regions.push(output);
        if s.scratch_bytes != 0 {
            let view = p
                .scratch_view()
                .ok_or("CUDA convolution has no admitted scratch")?;
            let translated = view
                .translate(0, s.scratch_bytes)
                .map_err(|e| e.to_string())?;
            let mut pieces = translated.iter();
            let piece = pieces.next().ok_or("CUDA convolution scratch is empty")?;
            if pieces.next().is_some() {
                return Err("CUDA convolution scratch must be contiguous".into());
            }
            let (buffer, range, retention) = piece.buffer_and_physical_range();
            let scratch = buffer
                .retained_region(range, retention)
                .map_err(|e| e.to_string())?;
            if scratch.element_type() != ElementType::U8
                || scratch.length_bytes() != s.scratch_bytes
                || scratch.device_ptr() % SCRATCH_ALIGNMENT != 0
            {
                return Err("CUDA convolution scratch dtype/extent/alignment mismatch".into());
            }
            for r in &regions {
                nonoverlapping_ranges(
                    r.device_ptr(),
                    r.length_bytes(),
                    scratch.device_ptr(),
                    scratch.length_bytes(),
                )?;
            }
            regions.push(scratch);
        } else if p.scratch_view().is_some() {
            return Err("CUDA convolution received unexpected scratch".into());
        }
        let kernels = Arc::clone(&self.kernels);
        CudaDeviceCommand::operation(
            "vnext_conv2d_bf16_cudnn9",
            regions,
            move |stream, regions| {
                let scratch = if s.scratch_bytes == 0 {
                    0
                } else {
                    regions[4].device_ptr()
                };
                let mut input = regions[0].device_ptr();
                if s.padding_bytes != 0 {
                    let elements = s.padding_bytes / 2;
                    let mut launch = stream.launch_builder(kernels.spatial_function(0));
                    launch
                        .arg(&input)
                        .arg(&scratch)
                        .arg(&elements)
                        .arg(&s.height)
                        .arg(&s.width)
                        .arg(&s.padded_height)
                        .arg(&s.padded_width)
                        .arg(&s.top)
                        .arg(&s.left);
                    unsafe { launch.launch(flat_launch(elements)) }.map_err(|e| {
                        CudaDeviceRuntimeError::driver("BF16 convolution external padding", e)
                    })?;
                    input = scratch;
                }
                let workspace = if s.workspace_bytes == 0 {
                    0
                } else {
                    scratch.checked_add(s.workspace_offset).ok_or_else(|| {
                        CudaDeviceRuntimeError::contract("cuDNN scratch address overflows")
                    })?
                };
                prepared.convolution(
                    stream,
                    input,
                    regions[1].device_ptr(),
                    regions[3].device_ptr(),
                    workspace,
                    s.workspace_bytes,
                )?;
                let output = regions[3].device_ptr();
                let bias = regions[2].device_ptr();
                let mut launch = stream.launch_builder(kernels.spatial_function(1));
                launch
                    .arg(&output)
                    .arg(&bias)
                    .arg(&s.elements)
                    .arg(&s.output_channels)
                    .arg(&s.output_spatial);
                unsafe { launch.launch(flat_launch(s.elements)) }
                    .map(|_| ())
                    .map_err(|e| CudaDeviceRuntimeError::driver("BF16 convolution bias", e))
            },
        )
        .and_then(|c| {
            c.with_tensor_work(
                s.elements,
                s.operations,
                2 + u64::from(s.padding_bytes != 0),
                0,
            )
        })
        .map_err(|e| e.to_string())
    }
}

fn flat_launch(elements: u64) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (
            elements.div_ceil(THREADS as u64).min(MAX_BLOCKS) as u32,
            1,
            1,
        ),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
    }
}

#[derive(Clone, Copy, Debug)]
struct Shape {
    native: CudnnConv2dDescriptor,
    input_bytes: u64,
    weight_bytes: u64,
    bias_bytes: u64,
    output_bytes: u64,
    padding_bytes: u64,
    workspace_offset: u64,
    workspace_bytes: u64,
    scratch_bytes: u64,
    height: u64,
    width: u64,
    padded_height: u64,
    padded_width: u64,
    top: u64,
    left: u64,
    output_channels: u64,
    output_spatial: u64,
    elements: u64,
    operations: u64,
}
impl Shape {
    fn with_workspace(mut self, actual_bytes: u64) -> Result<Self, String> {
        let (offset, bytes) = scratch_layout(self.padding_bytes, actual_bytes)?;
        self.workspace_bytes = actual_bytes;
        self.workspace_offset = offset;
        self.scratch_bytes = bytes;
        Ok(self)
    }

    fn new(g: Conv2dBf16Geometry, workspace_bytes: u64) -> Result<Self, String> {
        let explicit = g.padding_mode() == Conv2dPaddingMode::ExplicitZero;
        let dim = |x: u64| {
            i32::try_from(x)
                .ok()
                .filter(|&x| x > 0)
                .ok_or_else(|| "CUDA convolution dimensions must be positive i32".to_owned())
        };
        let bytes = |a: &[u64]| {
            a.iter()
                .try_fold(2_u64, |n, x| n.checked_mul(*x))
                .filter(|&n| n <= isize::MAX as u64)
                .ok_or_else(|| "CUDA convolution byte extent exceeds address space".to_owned())
        };
        let pad = g.padding();
        if !explicit && (pad[0] != pad[1] || pad[2] != pad[3]) {
            return Err(
                "cuDNN implicit_zero padding must be symmetric on each spatial axis".into(),
            );
        }
        let ph = g
            .input_height()
            .checked_add(pad[0])
            .and_then(|x| x.checked_add(pad[1]))
            .ok_or("padded height overflows")?;
        let pw = g
            .input_width()
            .checked_add(pad[2])
            .and_then(|x| x.checked_add(pad[3]))
            .ok_or("padded width overflows")?;
        let native_height = if explicit { ph } else { g.input_height() };
        let native_width = if explicit { pw } else { g.input_width() };
        let native_padding = if explicit {
            [0, 0]
        } else {
            [
                i32::try_from(pad[0]).map_err(|_| "cuDNN height padding exceeds i32")?,
                i32::try_from(pad[2]).map_err(|_| "cuDNN width padding exceeds i32")?,
            ]
        };
        for dimensions in [
            [g.batch(), g.input_channels(), native_height, native_width],
            [
                g.batch(),
                g.output_channels(),
                g.output_height(),
                g.output_width(),
            ],
            [
                g.output_channels(),
                g.input_channels() / g.groups(),
                g.kernel_height(),
                g.kernel_width(),
            ],
        ] {
            let elements = dimensions
                .into_iter()
                .try_fold(1_u64, |n, d| n.checked_mul(d))
                .ok_or("cuDNN tensor element count overflows")?;
            if elements > i32::MAX as u64 {
                return Err(
                    "cuDNN NCHW slice supports at most i32::MAX elements per native descriptor"
                        .into(),
                );
            }
        }
        let padding_bytes = if !explicit || pad == [0; 4] {
            0
        } else {
            bytes(&[g.batch(), g.input_channels(), ph, pw])?
        };
        let (workspace_offset, scratch_bytes) = scratch_layout(padding_bytes, workspace_bytes)?;
        Ok(Self {
            native: CudnnConv2dDescriptor {
                scalar: crate::backend::cuda::vnext_runtime::CudnnConvScalar::Bf16,
                input: [
                    dim(g.batch())?,
                    dim(g.input_channels())?,
                    dim(native_height)?,
                    dim(native_width)?,
                ],
                filter: [
                    dim(g.output_channels())?,
                    dim(g.input_channels() / g.groups())?,
                    dim(g.kernel_height())?,
                    dim(g.kernel_width())?,
                ],
                output: [
                    dim(g.batch())?,
                    dim(g.output_channels())?,
                    dim(g.output_height())?,
                    dim(g.output_width())?,
                ],
                padding: native_padding,
                stride: [dim(g.stride()[0])?, dim(g.stride()[1])?],
                dilation: [dim(g.dilation()[0])?, dim(g.dilation()[1])?],
                groups: dim(g.groups())?,
            },
            input_bytes: bytes(&[
                g.batch(),
                g.input_channels(),
                g.input_height(),
                g.input_width(),
            ])?,
            weight_bytes: bytes(&[
                g.output_channels(),
                g.input_channels() / g.groups(),
                g.kernel_height(),
                g.kernel_width(),
            ])?,
            bias_bytes: bytes(&[g.output_channels()])?,
            output_bytes: bytes(&[g.element_count()])?,
            padding_bytes,
            workspace_offset,
            workspace_bytes,
            scratch_bytes,
            height: g.input_height(),
            width: g.input_width(),
            padded_height: ph,
            padded_width: pw,
            top: pad[0],
            left: pad[2],
            output_channels: g.output_channels(),
            output_spatial: g.output_height() * g.output_width(),
            elements: g.element_count(),
            operations: g.logical_arithmetic_operations(),
        })
    }
}
fn scratch_layout(pad: u64, workspace: u64) -> Result<(u64, u64), String> {
    let offset = pad
        .checked_add(SCRATCH_ALIGNMENT - 1)
        .map(|v| v / SCRATCH_ALIGNMENT * SCRATCH_ALIGNMENT)
        .ok_or("CUDA convolution scratch alignment overflows")?;
    let bytes = offset
        .checked_add(workspace)
        .filter(|&v| v <= isize::MAX as u64)
        .ok_or("CUDA convolution scratch exceeds address space")?;
    Ok((offset, bytes))
}
fn geometry(
    values: &[ResolvedValueBinding],
    attrs: &BTreeMap<AttributeId, SemanticValue>,
    workspace: u64,
) -> Result<Shape, String> {
    if values.len() != 4 {
        return Err("CUDA convolution requires three inputs and one output".into());
    }
    let x = binding(values, ResolvedValueRole::Input, 0)?;
    let w = binding(values, ResolvedValueRole::Input, 1)?;
    let b = binding(values, ResolvedValueRole::Input, 2)?;
    let y = binding(values, ResolvedValueRole::Output, 0)?;
    for v in [x, w, b, y] {
        if v.weight()
            .is_some_and(|w| !matches!(w.physical_layout(), PhysicalWeightLayout::Dense { .. }))
        {
            return Err("CUDA convolution requires dense weight storage".into());
        }
    }
    Shape::new(
        Conv2dBf16Geometry::new(x.tensor(), w.tensor(), b.tensor(), y.tensor(), attrs)
            .map_err(|e| e.to_string())?,
        workspace,
    )
}

#[cfg(test)]
mod tests;
