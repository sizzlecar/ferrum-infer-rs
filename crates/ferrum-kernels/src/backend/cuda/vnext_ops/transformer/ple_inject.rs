//! BF16 lexical projection and stateful per-sequence residual injection.
use super::*;
use ferrum_runtime::{PLE_INJECT_BF16_CAPABILITY_ID, PLE_INJECT_BF16_OPERATION_ID};
mod launch;

#[derive(Clone)]
struct Kernels {
    gate: CudaFunction,
    convolve: CudaFunction,
    commit: CudaFunction,
}

pub(in crate::backend::cuda::vnext_ops) struct Provider {
    descriptor: OperationProviderDescriptor,
    kernels: Kernels,
}

#[derive(Clone, Copy, PartialEq)]
struct Geometry {
    width: i32,
    streams: i32,
    hyper: i32,
    embed: i32,
    taps: i32,
    dilation: i32,
    history: i32,
    eps: f32,
}

impl Geometry {
    fn resolve(
        attrs: &BTreeMap<AttributeId, SemanticValue>,
        values: &[ResolvedValueBinding],
    ) -> Result<Self, String> {
        let dim = |name| {
            let n = unsigned_attribute(attrs, name)?;
            if n == 0 {
                return Err(format!("PLE dimension {name} is zero"));
            }
            checked_i32(n, name)
        };
        let g = Self {
            width: dim("hidden_size")?,
            streams: dim("stream_count")?,
            hyper: dim("hyper_size")?,
            embed: dim("embedding_width")?,
            taps: dim("conv_kernel")?,
            dilation: dim("dilation")?,
            history: dim("history_length")?,
            eps: rational_attribute(attrs, "epsilon")?,
        };
        if g.width.checked_mul(g.streams) != Some(g.hyper)
            || (g.taps - 1).checked_mul(g.dilation) != Some(g.history)
        {
            return Err("inconsistent PLE residual-stream or convolution dimensions".into());
        }
        use ResolvedValueRole::{Input, Output};
        let rows = *binding(values, Input, 0)?
            .tensor()
            .dimensions()
            .first()
            .ok_or("missing PLE token dimension")?;
        let h = g.hyper as u64;
        let w = g.width as u64;
        let e = g.embed as u64;
        let expected: &[(ResolvedValueRole, u32, &[u64])] = &[
            (Input, 0, &[rows, h]),
            (Input, 1, &[rows, e]),
            (Input, 2, &[h, e]),
            (Input, 3, &[w, e]),
            (Input, 4, &[h]),
            (Input, 5, &[h]),
            (Input, 6, &[h]),
            (Input, 7, &[h, g.taps as u64]),
            (Input, 8, &[h, g.history as u64]),
            (Output, 0, &[rows, h]),
        ];
        for &(role, ordinal, dims) in expected {
            let value = binding(values, role, ordinal)?;
            if !typed_contiguous(value, ElementType::Bf16) || value.tensor().dimensions() != dims {
                return Err(format!(
                    "PLE {role:?}[{ordinal}] requires contiguous BF16 {dims:?}"
                ));
            }
        }
        ProjectionWeightSupport::DenseBf16.validate_values(values, &[2, 3, 4, 5, 6, 7])?;
        Ok(g)
    }
    fn scratch_per_row(self) -> u64 {
        (2 * self.hyper as u64 + self.width as u64) * 2
    }
}

impl Provider {
    pub(in crate::backend::cuda::vnext_ops) fn new(
        runtime: &CudaDeviceRuntime,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        let contract = ferrum_runtime::ple_inject_bf16_contract().map_err(contract_error)?;
        let descriptor = provider_descriptor(
            runtime,
            &contract,
            "provider.cuda.ple.inject.bf16",
            PLE_INJECT_BF16_CAPABILITY_ID,
            "resource-estimator.cuda.ple.inject.bf16",
            contiguous_bindings(9),
            implementation_fingerprint(&[
                include_bytes!("ple_inject.rs"),
                include_bytes!("ple_inject/launch.rs"),
                crate::ptx::PLE_INJECT.as_bytes(),
            ]),
        )?;
        let module = runtime
            .context()
            .load_module(Ptx::from_src(crate::ptx::PLE_INJECT.to_owned()))
            .map_err(|e| CudaDeviceRuntimeError::driver("load PLE module", e))?;
        let fun = |name| {
            module
                .load_function(name)
                .map_err(|e| CudaDeviceRuntimeError::driver("load PLE kernel", e))
        };
        Ok(Self {
            descriptor,
            kernels: Kernels {
                gate: fun("ple_gate")?,
                convolve: fun("ple_convolve")?,
                commit: fun("ple_commit")?,
            },
        })
    }

    fn encode(
        &self,
        invocation: BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    ) -> Result<CudaDeviceCommand, String> {
        use ResolvedValueRole::{Input, Output};
        ensure_invocation(&invocation, PLE_INJECT_BF16_OPERATION_ID)?;
        let first = &invocation.participants()[0];
        let g = Geometry::resolve(first.attributes(), first.bindings())?;
        let tokens = invocation.work_shape().immediate_tokens();
        let total = checked_i32(tokens, "PLE token count")?;
        let count = checked_u32(
            invocation.participants().len() as u64,
            "PLE participant count",
        )?;
        let bytes = g
            .scratch_per_row()
            .checked_mul(tokens)
            .ok_or("PLE scratch overflows")?;
        let mut regions = (2..=7)
            .map(|i| shared_full_region(&invocation, Input, i, ElementType::Bf16))
            .collect::<Result<Vec<_>, _>>()?;
        regions.push(shared_scratch_region(&invocation, bytes)?);
        let coordinates = [(Input, 0), (Input, 1), (Output, 0)];
        let packed =
            coordinates.map(|(role, ordinal)| token_binding_is_packed(&invocation, role, ordinal));
        let [pr, pe, po] = packed;
        let packed = [pr?, pe?, po?];
        // Both GEMMs can operate on the whole batch whenever their operands
        // share token coordinates. Convolution always respects sequence boundaries.
        let batched = packed[0] && packed[1];
        if batched {
            for i in 0..=1 {
                regions.push(shared_token_region(
                    &invocation,
                    Input,
                    i,
                    ElementType::Bf16,
                    tokens,
                )?);
            }
        }
        let mut seqs = Vec::with_capacity(count as usize);
        let mut key = CudaCommandReplayKeyBuilder::new(
            self.descriptor.provider_implementation_fingerprint(),
            PLE_INJECT_BF16_OPERATION_ID,
        )
        .i32(g.width)
        .i32(g.hyper)
        .i32(g.streams)
        .i32(g.embed)
        .i32(g.taps)
        .i32(g.history)
        .i32(g.dilation)
        .f32(g.eps)
        .boolean(batched);
        let mut cursor = 0;
        for (p, range) in invocation
            .participants()
            .iter()
            .zip(invocation.participant_token_ranges())
        {
            if Geometry::resolve(p.attributes(), p.bindings())? != g {
                return Err("PLE geometry differs between participants".into());
            }
            let rows = range.immediate_tokens();
            if rows == 0 || cursor != range.immediate_token_range().start {
                return Err("PLE received a noncanonical immediate token range".into());
            }
            let start = regions.len();
            for (i, &(role, ordinal)) in coordinates.iter().enumerate() {
                let offset = if packed[i] {
                    cursor
                } else {
                    range.source_token_range().start
                };
                regions.push(contiguous_token_region(
                    p,
                    binding(p.bindings(), role, ordinal)?,
                    ElementType::Bf16,
                    offset,
                    rows,
                )?);
            }
            regions.push(contiguous_region(
                p,
                binding(p.bindings(), Input, 8)?,
                ElementType::Bf16,
            )?);
            seqs.push(Sequence {
                region: start,
                offset: cursor,
                rows: checked_i32(rows, "PLE participant token count")?,
            });
            key = key.u64(rows);
            cursor = cursor
                .checked_add(rows)
                .ok_or("PLE token ranges overflow")?;
        }
        if cursor != tokens || seqs.len() != count as usize {
            return Err("PLE participant token ranges incomplete".into());
        }
        let kernels = self.kernels.clone();
        let dispatches = if batched {
            3 + 2 * u64::from(count)
        } else {
            5 * u64::from(count)
        };
        CudaDeviceCommand::replayable_operation_with_blas(
            PLE_INJECT_BF16_OPERATION_ID,
            regions,
            key.finish(),
            move |stream, blas, buffers| {
                launch::batch(&kernels, stream, blas, buffers, g, total, batched, &seqs)
            },
        )
        .and_then(|c| {
            c.with_work_attribution(
                if batched {
                    DeviceBatchingForm::Packed
                } else {
                    DeviceBatchingForm::ParticipantLoop
                },
                count,
                tokens,
                dispatches,
                0,
            )
        })
        .map_err(|e| e.to_string())
    }
}

#[derive(Clone, Copy)]
struct Sequence {
    region: usize,
    offset: u64,
    rows: i32,
}

impl OperationResourceEstimator for Provider {
    fn descriptor(&self) -> &OperationProviderDescriptor {
        &self.descriptor
    }
    fn estimate_resources(
        &self,
        r: OperationResourceEstimateRequest<'_>,
    ) -> Result<OperationResourceEstimate, VNextError> {
        ensure_estimator_request(&self.descriptor, &r, PLE_INJECT_BF16_OPERATION_ID)?;
        let geometry = Geometry::resolve(r.attributes(), r.values()).map_err(invalid_plan)?;
        let scratch = ProviderWorkspaceRequirement::from_formula(
            ProviderWorkspaceSizeFormula::tokens(geometry.scratch_per_row())?,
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
        let addresses = r
            .bindings()
            .iter()
            .map(|v| ReusableExecutionValueAddress::captured(v.role(), v.ordinal()))
            .collect::<Vec<_>>();
        Ok(
            if r.reusable_address_scope(&addresses, &[ReusableExecutionWorkspaceAddress::Scratch])?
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
        i: BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    ) -> Result<EncodedDeviceOperation<CudaDeviceCommand>, OperationFailure> {
        let identity = i.participants()[0].identity().clone();
        self.encode(i)
            .map(EncodedDeviceOperation::compute)
            .map_err(|e| provider_failure(identity, "cuda.ple.inject", e))
    }
}
