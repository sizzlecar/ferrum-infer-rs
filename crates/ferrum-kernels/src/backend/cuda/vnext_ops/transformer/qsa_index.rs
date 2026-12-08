//! Per-request BF16 sparse-attention index for unpadded text.
use super::*;
use ferrum_runtime::{
    QsaMropeOp, QSA_INDEX_SELECT_BF16_CAPABILITY_ID, QSA_INDEX_SELECT_BF16_OPERATION_ID,
};
mod launch;

#[derive(Clone, Copy, PartialEq)]
struct Geometry {
    hidden: i32,
    heads: i32,
    dim: i32,
    features: i32,
    ratio: i32,
    budget: i32,
    groups: i32,
    words: i32,
    context: i32,
    rope: i32,
    eps: f32,
    theta: f32,
    mrope: Option<[i32; 2]>,
}

impl Geometry {
    fn resolve(
        attrs: &BTreeMap<AttributeId, SemanticValue>,
        values: &[ResolvedValueBinding],
        multimodal: bool,
    ) -> Result<Self, String> {
        let dim = |k| checked_i32(unsigned_attribute(attrs, k)?, k);
        let context = dim("maximum_context_tokens")?;
        let ratio = dim("indexer_compress_ratio")?;
        if context <= 0 || ratio <= 0 {
            return Err("indexer context and compression must be positive".into());
        }
        let groups = ((context as u64).div_ceil(ratio as u64)) as i32;
        let g = Self {
            hidden: dim("hidden_size")?,
            features: dim("indexer_qk_features")?,
            heads: dim("indexer_n_heads")?,
            dim: dim("indexer_head_dim")?,
            budget: dim("indexer_budget")?,
            words: dim("indexer_mask_words")?,
            rope: dim("rope_dim")?,
            eps: rational_attribute(attrs, "epsilon")?,
            theta: rational_attribute(attrs, "rope_theta")?,
            mrope: multimodal
                .then(|| Ok::<_, String>([dim("mrope_height_pairs")?, dim("mrope_width_pairs")?]))
                .transpose()?,
            groups,
            ratio,
            context,
        };
        let cache_rows = dim("indexer_cache_rows")?;
        if !(1..=256).contains(&g.dim)
            || g.heads <= 0
            || g.hidden <= 0
            || g.rope <= 0
            || g.rope > g.dim
            || g.rope % 2 != 0
            || g.budget < ratio
            || g.budget % ratio != 0
            || g.words != ((groups as u64).div_ceil(32)) as i32
            || g.heads.checked_add(1).and_then(|h| h.checked_mul(g.dim)) != Some(g.features)
            || groups.checked_add(ratio) != Some(cache_rows)
            || g.eps <= 0.0
            || g.theta <= 0.0
        {
            return Err(
                "inconsistent QSA index geometry or head wider than the 256-thread normalization"
                    .into(),
            );
        }
        use ResolvedValueRole::{Input, Output};
        let rows = *binding(values, Input, 0)?
            .tensor()
            .dimensions()
            .first()
            .ok_or("QSA index input lacks rows")?;
        let (h, d) = (g.hidden as u64, g.dim as u64);
        let bf = ElementType::Bf16;
        let shapes: &[(ResolvedValueRole, u32, ElementType, &[u64])] = &[
            (Input, 0, bf, &[rows, h]),
            (Input, 1, bf, &[g.features as u64, h]),
            (Input, 2, bf, &[d]),
            (Input, 3, bf, &[d]),
            (Input, 4, bf, &[cache_rows as u64, d]),
            (Output, 0, ElementType::U32, &[rows, g.words as u64]),
        ];
        for &(role, i, ty, dims) in shapes {
            let b = binding(values, role, i)?;
            if !typed_contiguous(b, ty) || b.tensor().dimensions() != dims {
                return Err(format!(
                    "QSA index {role:?}[{i}] requires contiguous {ty:?} {dims:?}"
                ));
            }
        }
        if multimodal {
            for (port, dimensions) in [(5, vec![rows, 3]), (6, vec![3])] {
                let value = binding(values, Input, port)?;
                if !typed_contiguous(value, ElementType::I32)
                    || value.tensor().dimensions() != dimensions
                {
                    return Err(
                        "QSA M-RoPE offsets and group anchor must have three I32 coordinates"
                            .into(),
                    );
                }
            }
        }
        ProjectionWeightSupport::DenseBf16.validate_values(values, &[1, 2, 3])?;
        Ok(g)
    }
    fn scratch_per_row(self) -> u64 {
        4 * self.groups as u64 + 2 * self.features as u64
    }
}

#[derive(Clone)]
struct Kernels {
    queries: CudaFunction,
    compress: CudaFunction,
    tail: CudaFunction,
    scores: CudaFunction,
    select: CudaFunction,
}

pub(in crate::backend::cuda::vnext_ops) struct Provider {
    descriptor: OperationProviderDescriptor,
    kernels: Kernels,
    operation: &'static str,
    multimodal: bool,
}

#[derive(Clone, Copy)]
struct Sequence {
    buffers: usize,
    offset: u64,
    start: i32,
    rows: i32,
}
impl Sequence {
    fn complete(self, g: Geometry) -> i32 {
        (self.start + self.rows) / g.ratio
    }
    fn new_groups(self, g: Geometry) -> i32 {
        self.complete(g) - self.start / g.ratio
    }
    fn tail_rows(self, g: Geometry) -> i32 {
        ((self.start + self.rows) % g.ratio).min(self.rows)
    }
    fn scored_rows(self, g: Geometry) -> i32 {
        // First score at the last token of the first group that exceeds the budget.
        let first = (i64::from(g.budget) + i64::from(g.ratio) - 1 - i64::from(self.start))
            .clamp(0, i64::from(self.rows));
        self.rows - first as i32
    }
}

impl Provider {
    pub(in crate::backend::cuda::vnext_ops) fn new(
        runtime: &CudaDeviceRuntime,
        multimodal: bool,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        let (contract, operation, capability, provider, estimator) = if multimodal {
            let op = QsaMropeOp::SelectGroups;
            (
                op.contract(),
                op.operation_id(),
                op.capability_id(),
                "provider.cuda.qsa.index_select.mrope.bf16",
                "resource-estimator.cuda.qsa.index_select.mrope.bf16",
            )
        } else {
            (
                ferrum_runtime::qsa_index_select_bf16_contract(),
                QSA_INDEX_SELECT_BF16_OPERATION_ID,
                QSA_INDEX_SELECT_BF16_CAPABILITY_ID,
                "provider.cuda.qsa.index_select.bf16",
                "resource-estimator.cuda.qsa.index_select.bf16",
            )
        };
        let contract = contract.map_err(contract_error)?;
        let descriptor = provider_descriptor(
            runtime,
            &contract,
            provider,
            capability,
            estimator,
            contiguous_bindings(if multimodal { 7 } else { 5 }),
            implementation_fingerprint(&[
                include_bytes!("qsa_index.rs"),
                include_bytes!("qsa_index/launch.rs"),
                crate::ptx::QSA_INDEX.as_bytes(),
            ]),
        )?;
        let module = runtime
            .context()
            .load_module(Ptx::from_src(crate::ptx::QSA_INDEX.to_owned()))
            .map_err(|e| CudaDeviceRuntimeError::driver("load QSA index module", e))?;
        let fun = |n| {
            module
                .load_function(n)
                .map_err(|e| CudaDeviceRuntimeError::driver("load QSA index kernel", e))
        };
        Ok(Self {
            descriptor,
            operation,
            multimodal,
            kernels: Kernels {
                queries: fun(if multimodal {
                    "qsa_index_queries_mrope"
                } else {
                    "qsa_index_queries"
                })?,
                compress: fun(if multimodal {
                    "qsa_index_compress_mrope"
                } else {
                    "qsa_index_compress"
                })?,
                tail: fun(if multimodal {
                    "qsa_index_commit_tail_mrope"
                } else {
                    "qsa_index_commit_tail"
                })?,
                scores: fun("qsa_index_scores")?,
                select: fun("qsa_index_select")?,
            },
        })
    }

    fn encode(
        &self,
        i: BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    ) -> Result<CudaDeviceCommand, String> {
        use ResolvedValueRole::{Input, Output};
        ensure_invocation(&i, self.operation)?;
        let first = &i.participants()[0];
        let g = Geometry::resolve(first.attributes(), first.bindings(), self.multimodal)?;
        let tokens = i.work_shape().immediate_tokens();
        let total = checked_i32(tokens, "QSA index token count")?;
        let count = checked_u32(i.participants().len() as u64, "QSA index request count")?;
        let needed = tokens
            .checked_mul(g.scratch_per_row())
            .ok_or("QSA index scratch overflow")?;
        let bf = ElementType::Bf16;
        let mut regions = (1..=3)
            .map(|n| shared_full_region(&i, Input, n, bf))
            .collect::<Result<Vec<_>, _>>()?;
        regions.push(shared_scratch_region(&i, needed)?);
        let packed = token_binding_is_packed(&i, Input, 0)?;
        let packed_mask = token_binding_is_packed(&i, Output, 0)?;
        let packed_offsets = self.multimodal && token_binding_is_packed(&i, Input, 5)?;
        if packed {
            regions.push(shared_token_region(&i, Input, 0, bf, tokens)?);
        }
        let mut seqs = Vec::with_capacity(count as usize);
        let mut cursor = 0;
        let mut key = CudaCommandReplayKeyBuilder::new(
            self.descriptor.provider_implementation_fingerprint(),
            self.operation,
        )
        .i32(g.hidden)
        .i32(g.heads)
        .i32(g.dim)
        .i32(g.context)
        .i32(g.ratio)
        .i32(g.budget)
        .i32(g.rope)
        .f32(g.theta)
        .f32(g.eps)
        .boolean(packed);
        if let Some([height, width]) = g.mrope {
            key = key.i32(height).i32(width).boolean(packed_offsets);
        }
        let mut dispatches = if packed { 1 } else { 0 };
        for (p, r) in i.participants().iter().zip(i.participant_token_ranges()) {
            let src = r.source_token_range();
            let n = r.immediate_tokens();
            if Geometry::resolve(p.attributes(), p.bindings(), self.multimodal)? != g
                || n == 0
                || r.immediate_token_range().start != cursor
                || src.end > g.context as u64
                || src.end.checked_sub(src.start) != Some(n)
            {
                return Err(
                    "invalid QSA index sequence range or mismatched participant geometry".into(),
                );
            }
            let seq = Sequence {
                buffers: regions.len(),
                offset: cursor,
                start: checked_i32(src.start, "QSA index position")?,
                rows: checked_i32(n, "QSA index sequence rows")?,
            };
            regions.push(contiguous_token_region(
                p,
                binding(p.bindings(), Input, 0)?,
                bf,
                if packed { cursor } else { src.start },
                n,
            )?);
            regions.push(contiguous_region(p, binding(p.bindings(), Input, 4)?, bf)?);
            regions.push(contiguous_token_region(
                p,
                binding(p.bindings(), Output, 0)?,
                ElementType::U32,
                if packed_mask { cursor } else { src.start },
                n,
            )?);
            if self.multimodal {
                regions.push(contiguous_token_region(
                    p,
                    binding(p.bindings(), Input, 5)?,
                    ElementType::I32,
                    if packed_offsets { cursor } else { src.start },
                    n,
                )?);
                regions.push(contiguous_region(
                    p,
                    binding(p.bindings(), Input, 6)?,
                    ElementType::I32,
                )?);
            }
            key = key.i32(seq.start).i32(seq.rows);
            dispatches += 1
                + u64::from(!packed)
                + u64::from(seq.scored_rows(g) > 0) * 2
                + u64::from(seq.new_groups(g) > 0)
                + u64::from(seq.tail_rows(g) > 0);
            seqs.push(seq);
            cursor = cursor
                .checked_add(n)
                .ok_or("QSA index token range overflow")?;
        }
        if cursor != tokens {
            return Err("QSA index token ranges incomplete".into());
        }
        let kernels = self.kernels.clone();
        CudaDeviceCommand::replayable_operation_with_blas(
            self.operation,
            regions,
            key.finish(),
            move |stream, blas, buffers| {
                launch::batch(&kernels, stream, blas, buffers, g, total, packed, &seqs)
            },
        )
        .and_then(|c| {
            c.with_work_attribution(
                if packed {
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

impl OperationResourceEstimator for Provider {
    fn descriptor(&self) -> &OperationProviderDescriptor {
        &self.descriptor
    }
    fn estimate_resources(
        &self,
        r: OperationResourceEstimateRequest<'_>,
    ) -> Result<OperationResourceEstimate, VNextError> {
        ensure_estimator_request(&self.descriptor, &r, self.operation)?;
        let g =
            Geometry::resolve(r.attributes(), r.values(), self.multimodal).map_err(invalid_plan)?;
        let scratch = ProviderWorkspaceRequirement::from_formula(
            ProviderWorkspaceSizeFormula::tokens(g.scratch_per_row())?,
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
        _: ReusableExecutionTopologyRequest<'_>,
    ) -> Result<ReusableExecutionTopology, VNextError> {
        // The encoded position and group boundaries change at every decode step.
        Ok(ReusableExecutionTopology::EagerBoundary)
    }
    fn encode_selected(
        &self,
        i: BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    ) -> Result<EncodedDeviceOperation<CudaDeviceCommand>, OperationFailure> {
        let identity = i.participants()[0].identity().clone();
        self.encode(i)
            .map(EncodedDeviceOperation::compute)
            .map_err(|e| provider_failure(identity, "cuda.qsa.index_select", e))
    }
}
