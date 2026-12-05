//! Adjacent-pair BF16 rotary operation with explicit F32 frequency storage.
//! All source values and frequencies remain in their admitted allocations.

use super::*;
use ferrum_runtime::{
    adjacent_rope_bf16_contract, axial_adjacent_rope_bf16_contract, AdjacentRopeBf16Geometry,
    AxialAdjacentRopeBf16Geometry, AxialRopeAxes, ResolvedTensorSpec,
    ADJACENT_ROPE_BF16_CAPABILITY_ID, AXIAL_ADJACENT_ROPE_BF16_CAPABILITY_ID,
};

pub const NUMERICAL_PROFILE_ID: &str = "cuda.ieee.adjacent_rope.bf16.fma.v1";
pub const NUMERICAL_IDENTITY: &str = concat!(
    "adjacent-pairs;input-output-BF16;frequency-F32[S,D/2,2];",
    "row-mod-sequence;heads-and-batches-share-frequency;",
    "real=B(FMA_RN(a,c,-MUL_RN(b,s)));imag=B(FMA_RN(b,c,MUL_RN(a,s)));",
    "explicit-fmaf-rn;explicit-fmul-rn;integer-BF16-RNE;gradual-underflow;",
    "fmad=false-for-implicit-contraction;NaN-class-only;NoAlias;",
    "no-frequency-generation-or-unit-magnitude-assumption;zero-global-scratch;",
    "logical-work=7-per-pair(two-mul,two-fma-as-four-arithmetic,one-negation);",
    "target-validation-required;no-full-model-or-Torch-parity-claim"
);
pub const AXIAL_PROFILE_ID: &str = "cuda.ieee.axial_adjacent_rope.bf16.fma.v1";
pub const AXIAL_IDENTITY: &str = concat!(
    "BF16 adjacent FMA with integer BF16-RNE and gradual underflow;",
    "real=B(FMA_RN(a,c,-MUL_RN(b,s)));imag=B(FMA_RN(b,c,MUL_RN(a,s)));",
    "frequency-F32[max(T,H,W),D/2,2];THW row-major, repeated across batches;",
    "each head's T/H/W pair groups index the matching axis row and original head pair;",
    "NaN-class-only;NoAlias;zero-global-scratch;seven-logical-operations-per-pair"
);
pub(super) const FUNCTION: &str = "ferrum_vnext_adjacent_rope_bf16";
pub(super) const AXIAL_FUNCTION: &str = "ferrum_vnext_axial_adjacent_rope_bf16";
pub(super) const AXIAL_128_FUNCTION: &str = "ferrum_vnext_axial_adjacent_rope_128_bf16";

#[derive(Clone, Copy)]
pub(super) enum Layout {
    PerToken,
    PerAxis,
}

pub(super) fn descriptor(
    device: &DeviceDescriptor,
    layout: Layout,
) -> Result<OperationProviderDescriptor, CudaDeviceRuntimeError> {
    let (capability, contract, profile, identity, provider, estimator) = match layout {
        Layout::PerToken => (
            ADJACENT_ROPE_BF16_CAPABILITY_ID,
            adjacent_rope_bf16_contract(),
            NUMERICAL_PROFILE_ID,
            NUMERICAL_IDENTITY,
            "provider.cuda.adjacent_rope.bf16.fma",
            "resource-estimator.cuda.adjacent_rope.bf16.fma",
        ),
        Layout::PerAxis => (
            AXIAL_ADJACENT_ROPE_BF16_CAPABILITY_ID,
            axial_adjacent_rope_bf16_contract(),
            AXIAL_PROFILE_ID,
            AXIAL_IDENTITY,
            "provider.cuda.axial_adjacent_rope.bf16.fma",
            "resource-estimator.cuda.axial_adjacent_rope.bf16.fma",
        ),
    };
    let capability = CapabilityId::new(capability).map_err(contract_error)?;
    if !device.capabilities.contains(&capability) {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA runtime lacks the selected adjacent BF16 RoPE capability",
        ));
    }
    let contract = contract.map_err(contract_error)?;
    let implementation = implementation_fingerprint(&[
        numerical_fingerprint().as_bytes(),
        profile.as_bytes(),
        identity.as_bytes(),
        provider.as_bytes(),
    ]);
    let estimator_fingerprint =
        implementation_fingerprint(&[estimator.as_bytes(), implementation.as_bytes()]);
    OperationProviderDescriptor::new(
        ProviderId::new(provider).map_err(contract_error)?,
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
        super::super::transformer::contiguous_bindings(2),
        estimator,
        ContractVersion::new(1, 0),
        estimator_fingerprint,
    )
    .map_err(contract_error)
    .map(|d| d.with_fixed_tensor_work(true))
}

pub(super) fn provider(
    descriptor: OperationProviderDescriptor,
    kernels: &Arc<RetainedFunctions>,
    layout: Layout,
) -> Box<dyn OperationProvider<CudaDeviceRuntime>> {
    Box::new(RopeProvider {
        descriptor,
        layout,
        kernels: Arc::clone(kernels),
    })
}

struct RopeProvider {
    layout: Layout,
    descriptor: OperationProviderDescriptor,
    kernels: Arc<RetainedFunctions>,
}

impl OperationResourceEstimator for RopeProvider {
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
                "CUDA adjacent RoPE estimator received another operation",
            ));
        }
        geometry(self.layout, request.values(), request.attributes()).map_err(invalid_plan)?;
        Ok(OperationResourceEstimate::new(
            self.descriptor.resource_estimator_id(),
            self.descriptor.resource_estimator_version(),
            self.descriptor
                .resource_estimator_implementation_fingerprint(),
            request.input_fingerprint(),
            ALIGNMENT,
            None,
            None,
        ))
    }
}

impl OperationProvider<CudaDeviceRuntime> for RopeProvider {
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
            "cuda.adjacent_rope.bf16.encode",
            "CUDA adjacent RoPE requires fixed tensor work".into(),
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
            .map_err(|message| {
                provider_failure(identity, "cuda.adjacent_rope.bf16.encode", message)
            })
    }
}

impl RopeProvider {
    fn encode(
        &self,
        invocation: TensorOperationInvocation<'_, CudaDeviceBuffer>,
    ) -> Result<CudaDeviceCommand, String> {
        let [participant] = invocation.participants() else {
            return Err("CUDA adjacent RoPE requires one tensor participant".into());
        };
        if invocation.operation().id != *self.descriptor.operation_id()
            || !matches!(participant.work(), NodeWorkContract::Fixed)
            || !invocation.resource_work_shape().resource_work().is_tensor()
        {
            return Err("CUDA adjacent RoPE requires its fixed tensor contract".into());
        }
        let shape = geometry(
            self.layout,
            participant.bindings(),
            participant.attributes(),
        )?;
        let input = retained_typed_region(
            participant,
            binding(participant.bindings(), ResolvedValueRole::Input, 0)?,
            shape.bytes,
            ElementType::Bf16,
        )?;
        let frequencies = retained_typed_region(
            participant,
            binding(participant.bindings(), ResolvedValueRole::Input, 1)?,
            shape.frequency_bytes,
            ElementType::F32,
        )?;
        let output = retained_typed_region(
            participant,
            binding(participant.bindings(), ResolvedValueRole::Output, 0)?,
            shape.bytes,
            ElementType::Bf16,
        )?;
        for read in [&input, &frequencies] {
            nonoverlapping_ranges(
                read.device_ptr(),
                read.length_bytes(),
                output.device_ptr(),
                output.length_bytes(),
            )?;
        }
        let kernels = Arc::clone(&self.kernels);
        CudaDeviceCommand::operation(
            shape.launch.name(),
            vec![input, frequencies, output],
            move |stream, regions| {
                let input = regions[0].device_ptr();
                let frequencies = regions[1].device_ptr();
                let output = regions[2].device_ptr();
                let (function, blocks) = match shape.launch {
                    Launch::PerToken => (
                        kernels.rope_function(),
                        shape.pairs.div_ceil(u64::from(THREADS)),
                    ),
                    Launch::PerAxis(_) => (kernels.axial_rope_function(), shape.rows),
                    Launch::PerAxis128 { .. } => (kernels.axial_rope_128_function(), shape.rows),
                };
                let config = LaunchConfig {
                    grid_dim: (blocks.min(MAX_BLOCKS) as u32, 1, 1),
                    block_dim: (THREADS, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut builder = stream.launch_builder(function);
                builder.arg(&input).arg(&frequencies).arg(&output);
                unsafe {
                    match &shape.launch {
                        Launch::PerToken => builder
                            .arg(&shape.pairs)
                            .arg(&shape.columns)
                            .arg(&shape.sequence)
                            .arg(&shape.head_dim)
                            .launch(config),
                        Launch::PerAxis(a) => builder
                            .arg(&shape.rows)
                            .arg(&shape.columns)
                            .arg(&a.frames)
                            .arg(&a.height)
                            .arg(&a.width)
                            .arg(&shape.head_dim)
                            .arg(&a.temporal_pairs)
                            .arg(&a.vertical_pairs)
                            .launch(config),
                        Launch::PerAxis128 {
                            rows,
                            columns,
                            height,
                            width,
                        } => builder
                            .arg(rows)
                            .arg(columns)
                            .arg(height)
                            .arg(width)
                            .launch(config),
                    }
                }
                .map(|_| ())
                .map_err(|error| CudaDeviceRuntimeError::driver("BF16 adjacent RoPE launch", error))
            },
        )
        .and_then(|command| command.with_tensor_work(shape.elements, shape.operations, 1, 0))
        .map_err(|error| error.to_string())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Launch {
    PerToken,
    PerAxis(AxialRopeAxes),
    PerAxis128 {
        rows: u32,
        columns: u32,
        height: u32,
        width: u32,
    },
}

impl Launch {
    fn name(self) -> &'static str {
        match self {
            Self::PerToken => FUNCTION,
            Self::PerAxis(_) => AXIAL_FUNCTION,
            Self::PerAxis128 { .. } => AXIAL_128_FUNCTION,
        }
    }

    fn axial(g: AxialAdjacentRopeBf16Geometry) -> Self {
        let a = g.axes();
        let rows = g.rows();
        let largest_axis = a.frames.max(a.height).max(a.width);
        // The specialized kernel omits batch modulo, uses 32-bit row strides
        // and table indices, and keeps the wide activation address in u64.
        if g.head_dim() == 128
            && a.temporal_pairs == 22
            && a.vertical_pairs == 21
            && rows == g.sequence()
            && rows <= u64::from(u32::MAX) - MAX_BLOCKS
            && g.columns() <= u64::from(u32::MAX)
            && largest_axis <= (1u64 << 32) / 128
        {
            Self::PerAxis128 {
                rows: rows as u32,
                columns: g.columns() as u32,
                height: a.height as u32,
                width: a.width as u32,
            }
        } else {
            Self::PerAxis(a)
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Shape {
    launch: Launch,
    rows: u64,
    columns: u64,
    sequence: u64,
    head_dim: u64,
    elements: u64,
    pairs: u64,
    bytes: u64,
    frequency_bytes: u64,
    operations: u64,
}

impl Shape {
    fn new(
        rows: u64,
        columns: u64,
        sequence: u64,
        head_dim: u64,
        frequency_rows: u64,
        launch: Launch,
    ) -> Result<Self, String> {
        let elements = rows
            .checked_mul(columns)
            .ok_or("RoPE element count overflows")?;
        let bytes = elements
            .checked_mul(2)
            .filter(|&bytes| bytes <= isize::MAX as u64)
            .ok_or("RoPE BF16 byte extent exceeds address space")?;
        let frequency_bytes = frequency_rows
            .checked_mul(head_dim)
            .and_then(|n| n.checked_mul(4))
            .filter(|&bytes| bytes <= isize::MAX as u64)
            .ok_or("RoPE F32 frequency byte extent exceeds address space")?;
        let pairs = elements / 2;
        let operations = pairs
            .checked_mul(7)
            .ok_or("RoPE logical arithmetic work overflows")?;
        Ok(Self {
            rows,
            columns,
            sequence,
            head_dim,
            launch,
            elements,
            pairs,
            bytes,
            frequency_bytes,
            operations,
        })
    }
}

fn geometry(
    layout: Layout,
    bindings: &[ResolvedValueBinding],
    attributes: &BTreeMap<AttributeId, SemanticValue>,
) -> Result<Shape, String> {
    let count = match layout {
        Layout::PerToken => 1,
        Layout::PerAxis => 6,
    };
    if bindings.len() != 3 || attributes.len() != count {
        return Err("CUDA adjacent RoPE requires two inputs, one output and the selected layout's attributes".into());
    }
    let unsigned = |name: &str| match attributes
        .iter()
        .find(|(key, _)| key.as_str() == name)
        .map(|(_, value)| value)
    {
        Some(SemanticValue::Unsigned(n)) => Ok(*n),
        _ => Err(format!("CUDA adjacent RoPE requires unsigned {name}")),
    };
    let input = binding(bindings, ResolvedValueRole::Input, 0)?.tensor();
    let frequencies = binding(bindings, ResolvedValueRole::Input, 1)?.tensor();
    let output = binding(bindings, ResolvedValueRole::Output, 0)?.tensor();
    let head_dim = unsigned("head_dim")?;
    match layout {
        Layout::PerToken => validate_specs(input, frequencies, output, head_dim),
        Layout::PerAxis => {
            let axes = AxialRopeAxes {
                frames: unsigned("frames")?,
                height: unsigned("height")?,
                width: unsigned("width")?,
                temporal_pairs: unsigned("temporal_pairs")?,
                vertical_pairs: unsigned("vertical_pairs")?,
            };
            let g = AxialAdjacentRopeBf16Geometry::new(input, frequencies, output, head_dim, axes)
                .map_err(|e| e.to_string())?;
            Shape::new(
                g.rows(),
                g.columns(),
                g.sequence(),
                g.head_dim(),
                axes.frames.max(axes.height).max(axes.width),
                Launch::axial(g),
            )
        }
    }
}

fn validate_specs(
    input: &ResolvedTensorSpec,
    frequencies: &ResolvedTensorSpec,
    output: &ResolvedTensorSpec,
    head_dim: u64,
) -> Result<Shape, String> {
    let g = AdjacentRopeBf16Geometry::new(input, frequencies, output, head_dim)
        .map_err(|e| e.to_string())?;
    Shape::new(
        g.rows(),
        g.columns(),
        g.sequence(),
        g.head_dim(),
        g.sequence(),
        Launch::PerToken,
    )
}

#[cfg(test)]
mod tests;
