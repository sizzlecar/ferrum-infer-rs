use super::super::{tensor_dense_bf16 as dense, tensor_storage};
use super::*;
use ferrum_runtime::{
    ComfyConvRotRowOperation as Op, DynamicStorageRequirement, ProviderStorageBindingRequirement,
    ResolvedTensorLayout, WeightFormatId,
};

const ESTIMATOR: &str = "resource-estimator.cuda.comfy_convrot.rows";
pub(super) fn descriptor(
    device: &DeviceDescriptor,
    op: Op,
) -> Result<OperationProviderDescriptor, CudaDeviceRuntimeError> {
    let cap = CapabilityId::new(op.capability()).map_err(contract_error)?;
    if !device.capabilities.contains(&cap) {
        return Err(CudaDeviceRuntimeError::contract(
            "missing ConvRot row codec capability",
        ));
    }
    let contract = op.contract().map_err(contract_error)?;
    let implementation = implementation_fingerprint(&[
        op.id().as_bytes(),
        numerical_fingerprint().as_bytes(),
        include_bytes!("comfy_convrot_rows.rs"),
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/vnext_comfy_convrot_rows.cuh"
        )),
    ]);
    let estimator = implementation_fingerprint(&[ESTIMATOR.as_bytes(), implementation.as_bytes()]);
    let mut bindings =
        super::super::transformer::contiguous_bindings(if op == Op::Pack { 1 } else { 2 });
    if op == Op::Pack {
        bindings.push(ProviderStorageBindingRequirement::new(
            ResolvedValueRole::Output,
            1,
            DynamicStorageRequirement::contiguous(),
        ));
    }
    OperationProviderDescriptor::new(
        ProviderId::new(match op {
            Op::Pack => "provider.cuda.comfy_convrot.pack_rows",
            Op::Unpack => "provider.cuda.comfy_convrot.unpack_rows",
        })
        .map_err(contract_error)?,
        contract.descriptor().id.clone(),
        contract
            .descriptor()
            .fingerprint()
            .map_err(contract_error)?,
        implementation,
        ProviderExecutionSemantics::bitwise_eager_only(),
        ContractVersion::new(1, 0),
        device.id.clone(),
        BTreeSet::from([cap]),
        BTreeSet::from([
            WeightFormatId::new(super::super::DENSE_SAFETENSORS_FORMAT_ID)
                .map_err(contract_error)?,
        ]),
        BTreeSet::new(),
        bindings,
        ESTIMATOR,
        ContractVersion::new(1, 0),
        estimator,
    )
    .map(|d| d.with_fixed_tensor_work(true))
    .map_err(contract_error)
}
pub(super) fn provider(
    descriptor: OperationProviderDescriptor,
    kernels: &Arc<RetainedFunctions>,
    op: Op,
) -> Box<dyn OperationProvider<CudaDeviceRuntime>> {
    Box::new(Provider {
        descriptor,
        kernels: kernels.clone(),
        op,
    })
}
struct Provider {
    descriptor: OperationProviderDescriptor,
    kernels: Arc<RetainedFunctions>,
    op: Op,
}
fn ordered(
    bindings: &[ResolvedValueBinding],
    op: Op,
) -> Result<[&ResolvedValueBinding; 3], String> {
    if bindings.len() != 3 {
        return Err("ConvRot row codec requires three ports".into());
    }
    let (plain, encoded) = if op == Op::Pack {
        (ResolvedValueRole::Input, ResolvedValueRole::Output)
    } else {
        (ResolvedValueRole::Output, ResolvedValueRole::Input)
    };
    let x = binding(bindings, plain, 0)?;
    let q = binding(bindings, encoded, 0)?;
    let s = binding(bindings, encoded, 1)?;
    let [rows, width] = x.tensor().dimensions() else {
        return Err("ConvRot row codec requires a matrix".into());
    };
    if *rows == 0
        || *width == 0
        || width % 256 != 0
        || x.tensor().element_type() != ElementType::Bf16
        || q.tensor().element_type() != ElementType::I8
        || q.tensor().dimensions() != [*rows, *width]
        || s.tensor().element_type() != ElementType::F32
        || s.tensor().dimensions() != [*rows]
        || [x, q, s].iter().any(|b| {
            b.tensor().layout() != &ResolvedTensorLayout::Contiguous || b.weight().is_some()
        })
    {
        return Err("ConvRot row codec requires contiguous BF16[M,K], I8[M,K] and scales F32[M], K divisible by 256".into());
    }
    rows.checked_mul(*width)
        .and_then(|n| n.checked_mul(2))
        .ok_or("ConvRot row extent overflow")?;
    Ok([x, q, s])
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
            return Err(invalid_plan("ConvRot codec received another operation"));
        }
        ordered(r.values(), self.op).map_err(invalid_plan)?;
        Ok(OperationResourceEstimate::new(
            self.descriptor.resource_estimator_id(),
            self.descriptor.resource_estimator_version(),
            self.descriptor
                .resource_estimator_implementation_fingerprint(),
            r.input_fingerprint(),
            16,
            None,
            None,
        ))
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
            "cuda.comfy_convrot_rows.encode",
            "requires fixed tensor execution".into(),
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
            .map_err(|e| provider_failure(identity, "cuda.comfy_convrot_rows.encode", e))
    }
}
impl Provider {
    fn encode(
        &self,
        i: TensorOperationInvocation<'_, CudaDeviceBuffer>,
    ) -> Result<CudaDeviceCommand, String> {
        let [p] = i.participants() else {
            return Err("ConvRot rows requires one tensor participant".into());
        };
        if i.operation().id != *self.descriptor.operation_id()
            || !matches!(p.work(), NodeWorkContract::Fixed)
            || !i.resource_work_shape().resource_work().is_tensor()
        {
            return Err("ConvRot rows requires fixed tensor execution".into());
        }
        let [x, q, s] = ordered(p.bindings(), self.op)?;
        let rows = x.tensor().dimensions()[0];
        let width = x.tensor().dimensions()[1];
        let mut regions = Vec::with_capacity(3);
        for (b, size) in [(x, rows * width * 2), (q, rows * width), (s, rows * 4)] {
            let [c] = b.storage().components() else {
                return Err("ConvRot row port requires one contiguous component".into());
            };
            if c.element_type() != b.tensor().element_type() || c.length_bytes() != size {
                return Err("ConvRot row component extent differs".into());
            }
            regions.push(tensor_storage::component(p, c, 16)?);
        }
        for (a, b) in [(0, 1), (0, 2), (1, 2)] {
            dense::disjoint(
                regions[a].device_ptr(),
                regions[a].length_bytes(),
                regions[b].device_ptr(),
                regions[b].length_bytes(),
            )?;
        }
        let kernels = self.kernels.clone();
        let op = self.op;
        let elements = rows * width;
        // Four H4 stages each perform three additions and one scaling per lane.
        // Pack rotates twice and divides once. Unpack multiplies before rotating.
        let arithmetic = elements
            .checked_mul(if op == Op::Pack { 33 } else { 17 })
            .ok_or("ConvRot row work extent overflow")?;
        CudaDeviceCommand::operation(op.id(), regions, move |stream, regions| {
            let x = regions[0].device_ptr();
            let q = regions[1].device_ptr();
            let s = regions[2].device_ptr();
            let (index, grid, args) = match op {
                Op::Pack => (10, rows, [x, q, s]),
                Op::Unpack => (11, rows * (width / 256), [q, s, x]),
            };
            let mut launch = stream.launch_builder(kernels.comfy_convrot_function(index));
            for ptr in &args {
                launch.arg(ptr);
            }
            launch.arg(&rows).arg(&width);
            unsafe {
                launch.launch(LaunchConfig {
                    grid_dim: (grid.min(65535) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map(|_| ())
            .map_err(|e| CudaDeviceRuntimeError::driver("ConvRot row codec launch", e))
        })
        .and_then(|command| command.with_tensor_work(elements, arithmetic, 1, 0))
        .map_err(|e| e.to_string())
    }
}
