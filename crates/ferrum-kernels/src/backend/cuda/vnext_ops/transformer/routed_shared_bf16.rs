//! Device-side expert selection. Both weight formats share the BF16 router
//! and shared expert; the packed profile performs group-16 W4A4 projection.
use super::*;
use ferrum_runtime::{
    routed_shared_nvfp4_moe_bf16_contract, routed_shared_swiglu_moe_bf16_contract,
    Nvfp4GateUpCalibration, ROUTED_SHARED_NVFP4_MOE_BF16_CAPABILITY_ID,
    ROUTED_SHARED_NVFP4_MOE_BF16_OPERATION_ID, ROUTED_SHARED_SWIGLU_MOE_BF16_CAPABILITY_ID,
    ROUTED_SHARED_SWIGLU_MOE_BF16_OPERATION_ID,
};
use std::sync::Arc;
mod launch;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Weights {
    Dense,
    Packed,
}
impl Weights {
    fn id(self) -> &'static str {
        match self {
            Self::Dense => ROUTED_SHARED_SWIGLU_MOE_BF16_OPERATION_ID,
            Self::Packed => ROUTED_SHARED_NVFP4_MOE_BF16_OPERATION_ID,
        }
    }
    fn shared_gate(self) -> u32 {
        match self {
            Self::Dense => 4,
            Self::Packed => 14,
        }
    }
    fn dtype(self, index: u32) -> ElementType {
        if self == Self::Packed && (2..14).contains(&index) {
            if (index - 2) % 4 < 2 {
                ElementType::U8
            } else {
                ElementType::F32
            }
        } else {
            ElementType::Bf16
        }
    }
}

struct NativeProjection {
    quant_raw_vector: CudaFunction,
    row_major: CudaFunction,
    fragments: CudaFunction,
    fragments16: CudaFunction,
    token_fragments: CudaFunction,
    gate_up_swiglu: CudaFunction,
    gate_up16_swiglu: CudaFunction,
}

struct Kernels {
    topk: CudaFunction,
    swiglu: CudaFunction,
    quant: CudaFunction,
    project: CudaFunction,
    scalar_gate_up: CudaFunction,
    group_routes: CudaFunction,
    project_grouped: CudaFunction,
    group_pairs: CudaFunction,
    project_pairs: CudaFunction,
    group_native: CudaFunction,
    quant_raw: CudaFunction,
    native: Option<NativeProjection>,
    combine: CudaFunction,
}
struct Provider {
    weights: Weights,
    descriptor: OperationProviderDescriptor,
    kernels: Arc<Kernels>,
}

pub(in crate::backend::cuda::vnext_ops) fn providers(
    runtime: &CudaDeviceRuntime,
) -> Result<Vec<Box<dyn OperationProvider<CudaDeviceRuntime>>>, CudaDeviceRuntimeError> {
    let module = runtime
        .context()
        .load_module(Ptx::from_src(crate::ptx::ROUTED_SHARED_BF16.to_owned()))
        .map_err(|e| CudaDeviceRuntimeError::driver("load routed MoE module", e))?;
    let load = |name| {
        module
            .load_function(name)
            .map_err(|e| CudaDeviceRuntimeError::driver("load routed MoE kernel", e))
    };
    // Architecture-specific PTX can run only on its matching device. The
    // generic module supplies the portable projection for every other build.
    let native = if super::super::native_routed_nvfp4_supported(runtime)? {
        let module = runtime
            .context()
            .load_module(Ptx::from_src(crate::ptx::ROUTED_GROUPED_NVFP4))
            .map_err(|e| CudaDeviceRuntimeError::driver("load native routed NVFP4 module", e))?;
        let load = |name| {
            module.load_function(name).map_err(|e| {
                CudaDeviceRuntimeError::driver("load native routed NVFP4 projection", e)
            })
        };
        Some(NativeProjection {
            quant_raw_vector: load("qmoe_quant_raw_vector")?,
            row_major: load("qmoe_nvfp4_grouped")?,
            fragments: load("qmoe_nvfp4_fragments")?,
            fragments16: load("qmoe_nvfp4_fragments16")?,
            token_fragments: load("qmoe_nvfp4_token_fragments")?,
            gate_up_swiglu: load("qmoe_gate_up_token_swiglu")?,
            gate_up16_swiglu: load("qmoe_gate_up16_token_swiglu")?,
        })
    } else {
        None
    };
    let kernels = Arc::new(Kernels {
        topk: load("qmoe_topk")?,
        swiglu: load("qmoe_swiglu")?,
        quant: load("qmoe_quant")?,
        project: load("qmoe_project")?,
        scalar_gate_up: load("qmoe_gate_up_scalar_swiglu")?,
        group_routes: load("qmoe_group_routes")?,
        project_grouped: load("qmoe_project_grouped")?,
        group_pairs: load("qmoe_group_routes2")?,
        project_pairs: load("qmoe_project_pairs")?,
        group_native: load("qmoe_group_routes8")?,
        quant_raw: load("qmoe_quant_raw")?,
        native,
        combine: load("qmoe_combine")?,
    });
    [
        (
            Weights::Dense,
            routed_shared_swiglu_moe_bf16_contract(),
            ROUTED_SHARED_SWIGLU_MOE_BF16_CAPABILITY_ID,
        ),
        (
            Weights::Packed,
            routed_shared_nvfp4_moe_bf16_contract(),
            ROUTED_SHARED_NVFP4_MOE_BF16_CAPABILITY_ID,
        ),
    ]
    .into_iter()
    .map(|(weights, contract, cap)| {
        let contract = contract.map_err(contract_error)?;
        let suffix = weights.id().trim_start_matches("operation.");
        let desc = provider_descriptor(
            runtime,
            &contract,
            &format!("provider.cuda.{suffix}"),
            cap,
            &format!("resource-estimator.cuda.{suffix}"),
            contiguous_bindings(weights.shared_gate() + 3),
            implementation_fingerprint(&[
                include_bytes!("routed_shared_bf16.rs"),
                include_bytes!("routed_shared_bf16/launch.rs"),
                crate::ptx::ROUTED_SHARED_BF16.as_bytes(),
                crate::ptx::ROUTED_GROUPED_NVFP4.as_bytes(),
                weights.id().as_bytes(),
            ]),
        )?
        .with_candidate_state_effects(
            ferrum_runtime::ProviderCandidateStateEffects::PrefixCausal { ports: vec![] },
        );
        Ok(Box::new(Provider {
            weights,
            descriptor: desc,
            kernels: kernels.clone(),
        }) as Box<dyn OperationProvider<CudaDeviceRuntime>>)
    })
    .collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Geometry {
    h: i32,
    e: i32,
    k: i32,
    i: i32,
    s: i32,
    normalize: bool,
    shared_gate_up: Option<Nvfp4GateUpCalibration>,
    weights: Weights,
    fragments: bool,
}

fn fragment_bindings(values: &[ResolvedValueBinding]) -> Result<bool, String> {
    use ferrum_runtime::{Nvfp4MmaFragment, PhysicalStorageLayout, PhysicalWeightLayout};
    let mut layout = None;
    for (port, expected) in [
        (2, Nvfp4MmaFragment::Values),
        (3, Nvfp4MmaFragment::GroupScales),
        (6, Nvfp4MmaFragment::Values),
        (7, Nvfp4MmaFragment::GroupScales),
        (10, Nvfp4MmaFragment::Values),
        (11, Nvfp4MmaFragment::GroupScales),
    ] {
        let weight = binding(values, ResolvedValueRole::Input, port)?.weight();
        let fragment = match weight.map(|w| w.physical_layout()) {
            Some(PhysicalWeightLayout::Stored { component }) => match component.storage {
                PhysicalStorageLayout::Nvfp4Mma16x64 { fragment } => {
                    if fragment != expected {
                        return Err("wrong NVFP4 fragment operand".into());
                    }
                    true
                }
                _ => false,
            },
            _ => false,
        };
        if layout
            .replace(fragment)
            .is_some_and(|other| other != fragment)
        {
            return Err("mixed NVFP4 expert fragment layouts".into());
        }
    }
    Ok(layout.unwrap_or(false))
}

impl Geometry {
    fn new(
        weights: Weights,
        attrs: &BTreeMap<AttributeId, SemanticValue>,
        values: &[ResolvedValueBinding],
    ) -> Result<Self, String> {
        let dimension = |name| {
            let n = unsigned_attribute(attrs, name)?;
            if n == 0 {
                return Err(format!("zero MoE dimension {name}"));
            }
            checked_i32(n, name)
        };
        let normalize =
            match attrs.get(&AttributeId::new("normalize_topk").map_err(|e| e.to_string())?) {
                Some(SemanticValue::Bool(v)) => *v,
                _ => return Err("missing normalize_topk".into()),
            };
        let fragments = if weights == Weights::Packed {
            fragment_bindings(values)?
        } else {
            false
        };
        let shared_gate_up = match attrs
            .get(&AttributeId::new(Nvfp4GateUpCalibration::ATTRIBUTE).map_err(|e| e.to_string())?)
        {
            None => None,
            Some(SemanticValue::Text(mode)) if weights == Weights::Packed => Some(
                Nvfp4GateUpCalibration::parse(mode)
                    .ok_or("unknown gate/up input calibration layout")?,
            ),
            _ => return Err("invalid gate/up input calibration attribute".into()),
        };
        let g = Self {
            shared_gate_up,
            fragments,
            h: dimension("hidden_size")?,
            e: dimension("expert_count")?,
            k: dimension("experts_per_token")?,
            i: dimension("routed_intermediate_size")?,
            s: dimension("shared_intermediate_size")?,
            normalize,
            weights,
        };
        if g.k > g.e
            || g.s.checked_mul(2).is_none()
            || (weights == Weights::Packed && (g.h % 16 != 0 || g.i % 16 != 0))
        {
            return Err("invalid routed or shared expert dimensions".into());
        }
        let (e, h, i, s) = (g.e as u64, g.h as u64, g.i as u64, g.s as u64);
        use ResolvedValueRole::{Input, Output};
        let rows = *binding(values, Input, 0)?
            .tensor()
            .dimensions()
            .first()
            .ok_or("missing token count")?;
        let check = |role, index, expected: &[u64]| {
            let b = binding(values, role, index)?;
            if !typed_contiguous(b, weights.dtype(index)) || b.tensor().dimensions() != expected {
                return Err(format!(
                    "invalid MoE {role:?}[{index}] expected {expected:?} {:?}",
                    weights.dtype(index)
                ));
            }
            Ok(())
        };
        check(Input, 0, &[rows, h])?;
        check(Output, 0, &[rows, h])?;
        check(Input, 1, &[e, h])?;
        match weights {
            Weights::Dense => {
                check(Input, 2, &[e, 2, i, h])?;
                check(Input, 3, &[e, h, i])?;
            }
            Weights::Packed => {
                for (index, rows, width) in [(2, i, h), (6, i, h), (10, h, i)] {
                    check(Input, index, &[e, rows, width / 2])?;
                    check(Input, index + 1, &[e, rows, width / 16])?;
                    check(Input, index + 2, &[e])?;
                    check(Input, index + 3, &[e])?;
                }
            }
        }
        let b = weights.shared_gate();
        check(Input, b, &[1, h])?;
        check(Input, b + 1, &[2, s, h])?;
        check(Input, b + 2, &[h, s])?;
        Ok(g)
    }
    // The raw-scale native and scalar layouts have different activation-scale
    // encodings. Only share when the pair is guaranteed to use the same ABI.
    fn shared_pack(self, group: Option<RouteGroup>) -> Option<Nvfp4GateUpCalibration> {
        match group {
            None => self.shared_gate_up,
            Some(layout) if layout.is_native() && self.fragments => self.shared_gate_up,
            Some(RouteGroup::Mma16) => self
                .shared_gate_up
                .map(|_| Nvfp4GateUpCalibration::PerExpert),
            _ => None,
        }
    }
    fn fused_gate_up(self, group: Option<RouteGroup>, rows: i32) -> bool {
        self.fragments
            && self.shared_gate_up == Some(Nvfp4GateUpCalibration::Uniform)
            // The fused DP4A path consistently reduces latency through four
            // token rows. Larger scalar batches retain separate projections.
            && group.map_or(rows <= 4, RouteGroup::is_native)
    }
    fn bytes_per_token(self) -> Result<u64, String> {
        Ok(launch::Scratch::new(self, 1, 0)?.end)
    }
    fn grouped_tiles(self, tokens: i32, native: bool) -> Option<(RouteGroup, i32)> {
        let routes = i64::from(tokens) * i64::from(self.k);
        let experts = i64::from(self.e);
        if self.weights != Weights::Packed
            || experts > 256
            || tokens < 2
            || routes < (experts + 3) / 4
        {
            return None;
        }
        let layout = if self.fragments {
            if !native || tokens < 8 {
                return None;
            }
            // With at least sixteen routes per expert on average, a second
            // octet amortizes the packed weights loaded by the first one.
            if self.shared_gate_up == Some(Nvfp4GateUpCalibration::Uniform)
                && routes >= 16 * experts
            {
                RouteGroup::Native16
            } else {
                RouteGroup::Native8
            }
        } else if routes < 4 * experts {
            RouteGroup::Pairs
        } else if native && self.h % 64 == 0 && self.i % 64 == 0 {
            RouteGroup::Native8
        } else {
            RouteGroup::Mma16
        };
        let size = match layout {
            RouteGroup::Pairs => 2,
            RouteGroup::Native8 => 8,
            RouteGroup::Native16 | RouteGroup::Mma16 => 16,
        };
        // Reuse the dead router logits for the directory. Only a nonempty
        // expert adds padding, with at most size-1 slots per expert.
        let slots = routes.checked_add((size - 1) * experts.min(routes))?;
        let tiles = slots / size;
        let router_bytes = i64::from(tokens) * ((experts * 2 + 15) & !15);
        if slots > i64::from(i32::MAX) - 256 || tiles * (size + 1) * 4 > router_bytes {
            return None;
        }
        Some((layout, i32::try_from(tiles).ok()?))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RouteGroup {
    Pairs,
    Native8,
    Native16,
    Mma16,
}

impl RouteGroup {
    fn is_native(self) -> bool {
        matches!(self, Self::Native8 | Self::Native16)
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
        ensure_estimator_request(&self.descriptor, &r, self.weights.id())?;
        let g = Geometry::new(self.weights, r.attributes(), r.values()).map_err(invalid_plan)?;
        let scratch = ProviderWorkspaceRequirement::from_formula(
            ProviderWorkspaceSizeFormula::tokens(g.bytes_per_token().map_err(invalid_plan)?)?,
            VALUE_ALIGNMENT_BYTES,
            ProviderWorkspaceScope::Invocation,
            ProviderWorkspaceReusePolicy::OverwriteBeforeRead,
            DynamicStorageRequirement::contiguous(),
        )?;
        Ok(estimate(
            &self.descriptor,
            r.input_fingerprint(),
            Some(scratch),
        ))
    }
}

impl OperationProvider<CudaDeviceRuntime> for Provider {
    fn reusable_execution_topology(
        &self,
        r: ReusableExecutionTopologyRequest<'_>,
    ) -> Result<ReusableExecutionTopology, VNextError> {
        let vals = r
            .bindings()
            .iter()
            .map(|v| ReusableExecutionValueAddress::captured(v.role(), v.ordinal()))
            .collect::<Vec<_>>();
        Ok(
            if r.reusable_address_scope(&vals, &[ReusableExecutionWorkspaceAddress::Scratch])?
                .is_some()
            {
                ReusableExecutionTopology::Static
            } else {
                ReusableExecutionTopology::EagerBoundary
            },
        )
    }
    fn encode_selected(
        &self,
        inv: BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    ) -> Result<EncodedDeviceOperation<CudaDeviceCommand>, OperationFailure> {
        let identity = inv.participants()[0].identity().clone();
        self.encode(inv)
            .map(EncodedDeviceOperation::compute)
            .map_err(|m| provider_failure(identity, "cuda.routed_shared_bf16.encode", m))
    }
}

impl Provider {
    fn encode(
        &self,
        inv: BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    ) -> Result<CudaDeviceCommand, String> {
        use ResolvedValueRole::{Input, Output};
        ensure_invocation(&inv, self.weights.id())?;
        let participants = inv.participants();
        let first = &participants[0];
        let g = Geometry::new(self.weights, first.attributes(), first.bindings())?;
        for p in &participants[1..] {
            if Geometry::new(self.weights, p.attributes(), p.bindings())? != g {
                return Err("participants disagree on MoE geometry".into());
            }
        }
        let n = inv.work_shape().immediate_tokens();
        let count = checked_u32(participants.len() as u64, "MoE participants")?;
        let per_token = g.bytes_per_token()?;
        let scratch_size =
            |tokens: u64| per_token.checked_mul(tokens).ok_or("MoE scratch overflow");
        let last = self.weights.shared_gate() + 2;
        let mut regions = Vec::new();
        for idx in 1..=last {
            regions.push(shared_full_region(
                &inv,
                Input,
                idx,
                self.weights.dtype(idx),
            )?);
        }
        let input_packed = token_binding_is_packed(&inv, Input, 0)?;
        let output_packed = token_binding_is_packed(&inv, Output, 0)?;
        let scratch = if input_packed && output_packed {
            shared_scratch_region(&inv, scratch_size(n)?).ok()
        } else {
            None
        };
        let packed = scratch.is_some();
        let mut rows = Vec::new();
        let mut key = CudaCommandReplayKeyBuilder::new(
            self.descriptor.provider_implementation_fingerprint(),
            self.weights.id(),
        )
        .i32(g.h)
        .i32(g.e)
        .i32(g.k)
        .i32(g.i)
        .i32(g.s)
        .boolean(g.fragments)
        .bytes(
            g.shared_gate_up
                .map_or("", Nvfp4GateUpCalibration::as_str)
                .as_bytes(),
        )
        .boolean(g.normalize)
        .boolean(input_packed)
        .boolean(output_packed)
        .boolean(packed);
        if let Some(scratch) = scratch {
            rows.push(checked_i32(n, "MoE batch rows")?);
            regions.extend([
                shared_token_region(&inv, Input, 0, ElementType::Bf16, n)?,
                shared_token_region(&inv, Output, 0, ElementType::Bf16, n)?,
                scratch,
            ]);
            key = key.u64(n);
        } else {
            let ranges = inv.participant_token_ranges();
            if ranges.len() != participants.len() {
                return Err("missing MoE participant token ranges".into());
            }
            for (p, range) in participants.iter().zip(ranges) {
                let tokens = range.immediate_tokens();
                rows.push(checked_i32(tokens, "MoE participant rows")?);
                let source = range.source_token_range().start;
                let batch = range.immediate_token_range().start;
                let input_start = if input_packed { batch } else { source };
                let output_start = if output_packed { batch } else { source };
                regions.extend([
                    contiguous_token_region(
                        p,
                        binding(p.bindings(), Input, 0)?,
                        ElementType::Bf16,
                        input_start,
                        tokens,
                    )?,
                    contiguous_token_region(
                        p,
                        binding(p.bindings(), Output, 0)?,
                        ElementType::Bf16,
                        output_start,
                        tokens,
                    )?,
                    contiguous_scratch_region(p, scratch_size(tokens)?)?,
                ]);
                key = key.u64(input_start).u64(output_start).u64(tokens);
            }
        }
        let form = if count == 1 {
            DeviceBatchingForm::Scalar
        } else if packed {
            DeviceBatchingForm::Packed
        } else {
            DeviceBatchingForm::ParticipantLoop
        };
        let kernels = self.kernels.clone();
        let dispatches = rows
            .iter()
            .map(|&n| {
                let base = if self.weights == Weights::Packed {
                    14
                } else {
                    11
                };
                let grouped = g.grouped_tiles(n, self.kernels.native.is_some());
                let layout = grouped.map(|(layout, _)| layout);
                base + u64::from(grouped.is_some())
                    - u64::from(g.shared_pack(layout).is_some())
                    - 2 * u64::from(g.fused_gate_up(layout, n))
            })
            .sum();
        CudaDeviceCommand::replayable_operation_with_blas(
            self.weights.id(),
            regions,
            key.finish(),
            move |stream, blas, b| {
                // Slots match the operation input ordinals; slot zero is the token input.
                let mut weights = [0u64; 17];
                for (index, region) in b[..last as usize].iter().enumerate() {
                    weights[index + 1] = region.device_ptr();
                }
                for (triplet, rows) in b[last as usize..].chunks_exact(3).zip(&rows) {
                    let ports = launch::Ports {
                        input: triplet[0].device_ptr(),
                        output: triplet[1].device_ptr(),
                        scratch: triplet[2].device_ptr(),
                        scratch_bytes: triplet[2].length_bytes(),
                    };
                    launch::run(&kernels, stream, blas, &weights, ports, g, *rows)?;
                }
                Ok(())
            },
        )
        .and_then(|c| c.with_work_attribution(form, count, n, dispatches, 0))
        .map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests;
