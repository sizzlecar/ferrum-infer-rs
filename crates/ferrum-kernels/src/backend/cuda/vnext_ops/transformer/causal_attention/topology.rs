//! Choose the attention kernel and the safe envelope for replay across sequence lengths.

use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CausalAttentionKernelPath {
    TokenMajorFallback,
    VllmAddressedFallback,
    QsaDecode256,
    QsaIndexedSplit256,
    QsaIndexedPrefill256,
    QsaPrefill256,
    VllmAddressedVarlen,
    VllmAddressedVarlenTiled,
    VllmAddressedDecodeV1,
    VllmAddressedDecodeV2,
}

impl CausalAttentionKernelPath {
    pub(super) fn select(
        attention_policy: AttentionExecutionPolicy,
        shape: CausalAttentionShape,
        active_tokens: u64,
        sequence_tokens: u64,
    ) -> Result<Self, String> {
        if shape.int8_kv && attention_policy != AttentionExecutionPolicy::Portable {
            return Err("INT8 causal attention requires resolved portable execution".to_owned());
        }
        if matches!(shape.kv_layout()?, CausalKvLayout::TokenMajorPages) {
            return Ok(Self::TokenMajorFallback);
        }
        if shape.group_mask.is_some() {
            return Ok(indexed_qsa::select(shape, active_tokens, sequence_tokens));
        }
        if attention_policy == AttentionExecutionPolicy::Portable
            && shape.qsa
            && shape.head_dim == 256
            && shape.sliding_window_tokens == 0
            && active_tokens == 1
            && sequence_tokens <= QSA_DECODE_256_MAX_TOKENS
        {
            return Ok(Self::QsaDecode256);
        }
        if active_tokens == 1 && shape.tiled_vllm_supported()? {
            return match attention_policy {
                AttentionExecutionPolicy::Portable => Ok(Self::VllmAddressedFallback),
                AttentionExecutionPolicy::NativeAdaptive => {
                    #[cfg(feature = "vllm-paged-attn-v2")]
                    {
                        Ok(
                            match VnextAddressedPagedAttentionKernel::for_sequence_length(
                                sequence_tokens,
                            ) {
                                VnextAddressedPagedAttentionKernel::V1 => {
                                    Self::VllmAddressedDecodeV1
                                }
                                VnextAddressedPagedAttentionKernel::V2 => {
                                    Self::VllmAddressedDecodeV2
                                }
                            },
                        )
                    }
                    #[cfg(not(feature = "vllm-paged-attn-v2"))]
                    {
                        Err(
                            "native-adaptive causal attention requires the compiled vLLM paged-attention provider"
                                .to_owned(),
                        )
                    }
                }
                AttentionExecutionPolicy::Auto => {
                    Err("causal attention received an unresolved auto policy".to_owned())
                }
            };
        }
        // The addressed varlen kernels currently support arbitrary scale but
        // only head dimensions through 256 and full-prefix attention. Gemma 4
        // local layers and 512-wide full layers therefore stay on the generic
        // addressed fallback; this also keeps them away from the vLLM decode
        // kernels whose scale and head-size ABI are fixed.
        if !shape.addressed_varlen_supported() {
            return Ok(Self::VllmAddressedFallback);
        }
        if shape.qsa_prefill
            && shape.head_dim == 256
            && active_tokens >= 8
            && sequence_tokens >= if active_tokens >= 16 { 64 } else { 256 }
        {
            return Ok(Self::QsaPrefill256);
        }
        let score_bytes = sequence_tokens
            .checked_mul(std::mem::size_of::<f32>() as u64)
            .ok_or_else(|| "causal attention varlen score bytes overflow".to_owned())?;
        if active_tokens >= VARLEN_TILED_QUERY_TOKENS
            && score_bytes
                .checked_mul(VARLEN_TILED_QUERY_TOKENS)
                .is_some_and(|bytes| bytes <= VARLEN_DYNAMIC_SHARED_BUDGET_BYTES)
        {
            Ok(Self::VllmAddressedVarlenTiled)
        } else if score_bytes <= VARLEN_DYNAMIC_SHARED_BUDGET_BYTES {
            Ok(Self::VllmAddressedVarlen)
        } else {
            Ok(Self::VllmAddressedFallback)
        }
    }

    pub(super) fn operation(self) -> &'static str {
        match self {
            Self::TokenMajorFallback => COMPUTE_TOKEN_MAJOR_OPERATION,
            Self::VllmAddressedFallback => COMPUTE_VLLM_FALLBACK_OPERATION,
            Self::QsaIndexedSplit256 => "vnext.qsa.indexed_decode_256",
            Self::QsaIndexedPrefill256 => "vnext.qsa.indexed_prefill_256",
            Self::QsaDecode256 => "vnext.qsa.decode_256_addressed",
            Self::QsaPrefill256 => "vnext.qsa.prefill_256_addressed",
            Self::VllmAddressedVarlen => COMPUTE_VLLM_VARLEN_OPERATION,
            Self::VllmAddressedVarlenTiled => COMPUTE_VLLM_VARLEN_TILED_OPERATION,
            Self::VllmAddressedDecodeV1 => COMPUTE_VLLM_DECODE_V1_OPERATION,
            Self::VllmAddressedDecodeV2 => COMPUTE_VLLM_DECODE_V2_OPERATION,
        }
    }

    pub(super) fn native_kernel_id(self) -> &'static str {
        match self {
            Self::TokenMajorFallback => "ferrum.vnext_causal_attention.token_major",
            Self::VllmAddressedFallback => "ferrum.vnext_causal_attention.vllm_addressed",
            Self::QsaIndexedSplit256 => "ferrum.qsa.indexed_split_256.bf16",
            Self::QsaIndexedPrefill256 => "ferrum.qsa.indexed_prefill_256.bf16",
            Self::QsaDecode256 => "ferrum.paged_decode_256_addressed.bf16",
            Self::QsaPrefill256 => "ferrum.paged_prefill_256_addressed.bf16",
            Self::VllmAddressedVarlen => "ferrum.paged_varlen_attention.vllm_addressed",
            Self::VllmAddressedVarlenTiled => "ferrum.paged_varlen_attention.vllm_q4_addressed",
            Self::VllmAddressedDecodeV1 => "vllm.paged_attention_v1.addressed",
            Self::VllmAddressedDecodeV2 => "vllm.paged_attention_v2.addressed",
        }
    }

    pub(super) fn replay_id(self) -> u64 {
        match self {
            Self::TokenMajorFallback => 0,
            Self::VllmAddressedFallback => 1,
            Self::QsaDecode256 => 6,
            Self::QsaIndexedSplit256 => 8,
            Self::QsaIndexedPrefill256 => 9,
            Self::QsaPrefill256 => 7,
            Self::VllmAddressedVarlen => 2,
            Self::VllmAddressedVarlenTiled => 3,
            Self::VllmAddressedDecodeV1 => 4,
            Self::VllmAddressedDecodeV2 => 5,
        }
    }

    pub(super) fn attention_dispatch_count(self) -> u64 {
        match self {
            Self::QsaIndexedSplit256 | Self::VllmAddressedDecodeV2 => 2,
            _ => 1,
        }
    }

    pub(super) fn uses_vllm_layout(self) -> bool {
        !matches!(self, Self::TokenMajorFallback)
    }

    pub(super) fn supports_packed_portable(self) -> bool {
        self.is_fallback() || self == Self::QsaDecode256
    }

    pub(super) fn is_fallback(self) -> bool {
        matches!(self, Self::TokenMajorFallback | Self::VllmAddressedFallback)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CausalAttentionReplayEnvelope {
    pub(super) sequence_capacity_tokens: u64,
    pub(super) table_capacity_entries: i32,
}

impl CausalAttentionReplayEnvelope {
    pub(super) fn new(
        shape: CausalAttentionShape,
        path: CausalAttentionKernelPath,
        sequence_tokens: u64,
    ) -> Result<Self, String> {
        let sequence_capacity_tokens = match path {
            CausalAttentionKernelPath::QsaIndexedSplit256 => sequence_tokens
                .next_multiple_of(indexed_qsa::PARTITION)
                .min(shape.maximum_context_tokens),
            CausalAttentionKernelPath::VllmAddressedDecodeV1 => {
                VLLM_PARTITION_TOKENS.min(shape.maximum_context_tokens)
            }
            CausalAttentionKernelPath::VllmAddressedDecodeV2 => sequence_tokens
                .div_ceil(VLLM_PARTITION_TOKENS)
                .checked_mul(VLLM_PARTITION_TOKENS)
                .map(|capacity| capacity.min(shape.maximum_context_tokens))
                .ok_or_else(|| "causal attention replay sequence capacity overflows".to_owned())?,
            CausalAttentionKernelPath::TokenMajorFallback
            | CausalAttentionKernelPath::VllmAddressedFallback => shape.maximum_context_tokens,
            CausalAttentionKernelPath::QsaDecode256 => shape.qsa_decode_capacity(),
            CausalAttentionKernelPath::QsaIndexedPrefill256
            | CausalAttentionKernelPath::QsaPrefill256
            | CausalAttentionKernelPath::VllmAddressedVarlen
            | CausalAttentionKernelPath::VllmAddressedVarlenTiled => sequence_tokens,
        };
        if sequence_tokens == 0
            || sequence_tokens > sequence_capacity_tokens
            || sequence_capacity_tokens > shape.maximum_context_tokens
        {
            return Err("causal attention replay sequence capacity is invalid".to_owned());
        }
        Ok(Self {
            sequence_capacity_tokens,
            table_capacity_entries: checked_i32(
                shape.table_entries(sequence_capacity_tokens)?,
                "causal attention replay table capacity",
            )?,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CausalAttentionReplayTopology {
    PartitionStable(CausalAttentionReplayEnvelope),
    ExactShapeEager(CausalAttentionReplayEnvelope),
}

impl CausalAttentionReplayTopology {
    pub(super) fn new(
        shape: CausalAttentionShape,
        path: CausalAttentionKernelPath,
        sequence_tokens: u64,
    ) -> Result<Self, String> {
        let envelope = CausalAttentionReplayEnvelope::new(shape, path, sequence_tokens)?;
        Ok(match path {
            CausalAttentionKernelPath::TokenMajorFallback
            | CausalAttentionKernelPath::VllmAddressedFallback
            | CausalAttentionKernelPath::VllmAddressedDecodeV1
            | CausalAttentionKernelPath::QsaIndexedSplit256
            | CausalAttentionKernelPath::VllmAddressedDecodeV2
            | CausalAttentionKernelPath::QsaDecode256 => Self::PartitionStable(envelope),
            CausalAttentionKernelPath::QsaIndexedPrefill256
            | CausalAttentionKernelPath::QsaPrefill256
            | CausalAttentionKernelPath::VllmAddressedVarlen
            | CausalAttentionKernelPath::VllmAddressedVarlenTiled => {
                Self::ExactShapeEager(envelope)
            }
        })
    }

    pub(super) const fn envelope(self) -> CausalAttentionReplayEnvelope {
        match self {
            Self::PartitionStable(envelope) | Self::ExactShapeEager(envelope) => envelope,
        }
    }

    pub(super) const fn is_partition_stable(self) -> bool {
        matches!(self, Self::PartitionStable(_))
    }
}

/// The native launch geometry captured by the ordinary encoder. A fixed
/// packed launch already contains both native paths at full capacity;
/// ordinary per-row launches retain their selected path and partition count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ResidentCausalReplayTopology {
    FixedCapacity,
    CapturedRow {
        path: CausalAttentionKernelPath,
        topology: CausalAttentionReplayTopology,
    },
}

impl ResidentCausalReplayTopology {
    pub(super) fn accepts(
        self,
        policy: AttentionExecutionPolicy,
        shape: CausalAttentionShape,
        active_tokens: u64,
        sequence_tokens: u64,
    ) -> Result<bool, String> {
        if active_tokens != 1 {
            return Ok(false);
        }
        let path =
            CausalAttentionKernelPath::select(policy, shape, active_tokens, sequence_tokens)?;
        let topology = CausalAttentionReplayTopology::new(shape, path, sequence_tokens)?;
        Ok(match self {
            Self::FixedCapacity => matches!(
                path,
                CausalAttentionKernelPath::VllmAddressedDecodeV1
                    | CausalAttentionKernelPath::VllmAddressedDecodeV2
            ),
            Self::CapturedRow {
                path: captured_path,
                topology: captured_topology,
            } => path == captured_path && topology == captured_topology,
        })
    }
}

pub(super) fn execution_context_identity(limit: Option<usize>) -> [u8; 9] {
    let mut identity = [0_u8; 9];
    if let Some(limit) = limit {
        identity[0] = 1;
        identity[1..].copy_from_slice(&(limit as u64).to_le_bytes());
    }
    identity
}

// A single row extending its existing prefix uses the fixed-capacity, unmasked
// QSA kernel. Its logical sequence length and page table are read from the
// refreshed device binding, while the three-axis offsets live in packed row 0.
pub(super) fn single_mrope_decode(
    path: CausalAttentionKernelPath,
    source: std::ops::Range<u64>,
    full_input: u64,
) -> bool {
    path == CausalAttentionKernelPath::QsaDecode256
        && source.start > 0
        && source.end == full_input
        && source.end.checked_sub(source.start) == Some(1)
}

pub(super) fn reusable_attention_topology(
    request: &ReusableExecutionTopologyRequest<'_>,
    attention_policy: AttentionExecutionPolicy,
    semantics: CausalAttentionSemantics,
    grouping: CausalDecodeAttentionGrouping,
    execution_context_limit: Option<usize>,
    qsa_prefill: bool,
) -> Result<ReusableExecutionTopology, String> {
    let shape = CausalAttentionShape::from_attributes_for_execution(
        request.attributes(),
        semantics,
        grouping,
        execution_context_limit,
        qsa_prefill,
    )?;
    let ranges = request.work_shape().participant_token_ranges();
    if ranges.is_empty() {
        return Err("CUDA causal topology has no participant token ranges".to_owned());
    }

    // Every row has one token. Only the portable fallback uses a fixed
    // launch shape with the current frontier supplied entirely by the slot.
    if semantics == CausalAttentionSemantics::ExplicitRope {
        for range in ranges {
            if !CausalAttentionKernelPath::select(
                attention_policy,
                shape,
                range.immediate_tokens(),
                range.source_token_range().end,
            )?
            .is_fallback()
            {
                return Ok(ReusableExecutionTopology::EagerBoundary);
            }
        }
    }

    if semantics == CausalAttentionSemantics::QsaWithinBudgetMrope {
        // Reuse only the stable, shared offsets owner. Local slices move with
        // the request's source position and must be rebound on each step.
        let shared = |role, port| {
            request
                .binding_uses_packed_batch_coordinates(role, port)
                .map_err(|e| e.to_string())
        };
        if !shared(ResolvedValueRole::Input, 0)?
            || !shared(ResolvedValueRole::Output, 0)?
            || !shared(ResolvedValueRole::Input, semantics.input_count() - 1)?
        {
            return Ok(ReusableExecutionTopology::EagerBoundary);
        }
        for range in ranges {
            let path = CausalAttentionKernelPath::select(
                attention_policy,
                shape,
                range.immediate_tokens(),
                range.source_token_range().end,
            )?;
            if !path.supports_packed_portable()
                || (ranges.len() == 1
                    && !single_mrope_decode(
                        path,
                        range.source_token_range(),
                        range.full_input_tokens(),
                    ))
            {
                return Ok(ReusableExecutionTopology::EagerBoundary);
            }
        }
    }

    if matches!(
        grouping,
        CausalDecodeAttentionGrouping::FixedCapacity
            | CausalDecodeAttentionGrouping::FixedExecutionCapacity
    ) && !semantics.uses_sequence_local_attention()
        && cfg!(feature = "cuda-indexed-causal-attention")
        && !shape.int8_kv
        && request
            .binding_uses_packed_batch_coordinates(ResolvedValueRole::Input, 0)
            .map_err(|error| error.to_string())?
        && request
            .binding_uses_packed_batch_coordinates(ResolvedValueRole::Output, 0)
            .map_err(|error| error.to_string())?
    {
        let rows = ranges
            .iter()
            .map(|range| {
                let source = range.source_token_range();
                if source.end > range.full_input_tokens()
                    || range.full_input_tokens() > shape.maximum_context_tokens
                {
                    return Err(
                        "causal topology token range exceeds its admitted context".to_owned()
                    );
                }
                Ok(CausalAttentionTopologyRow {
                    active_tokens: range.immediate_tokens(),
                    sequence_tokens: source.end,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        if let Some(topology) =
            reusable_fixed_attention_topology_from_rows(attention_policy, shape, &rows)?
        {
            return Ok(topology);
        }
    }
    reusable_attention_topology_from_rows(
        attention_policy,
        shape,
        ranges.len(),
        ranges.iter().map(|range| {
            let source = range.source_token_range();
            if source.end > range.full_input_tokens()
                || range.full_input_tokens() > shape.maximum_context_tokens
            {
                return Err("causal topology token range exceeds its admitted context".to_owned());
            }
            Ok(CausalAttentionTopologyRow {
                active_tokens: range.immediate_tokens(),
                sequence_tokens: source.end,
            })
        }),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CausalAttentionTopologyRow {
    pub(super) active_tokens: u64,
    pub(super) sequence_tokens: u64,
}

pub(super) fn reusable_fixed_attention_topology_from_rows(
    attention_policy: AttentionExecutionPolicy,
    shape: CausalAttentionShape,
    rows: &[CausalAttentionTopologyRow],
) -> Result<Option<ReusableExecutionTopology>, String> {
    if rows.is_empty() || shape.int8_kv {
        return Ok(None);
    }
    for row in rows {
        if row.active_tokens != 1 {
            return Ok(None);
        }
        let path = CausalAttentionKernelPath::select(
            attention_policy,
            shape,
            row.active_tokens,
            row.sequence_tokens,
        )?;
        if !matches!(
            path,
            CausalAttentionKernelPath::VllmAddressedDecodeV1
                | CausalAttentionKernelPath::VllmAddressedDecodeV2
        ) {
            return Ok(None);
        }
        CausalAttentionReplayTopology::new(shape, path, row.sequence_tokens)?;
    }
    let binding = BindingLayout::new(shape, rows.len())?;
    let v1_capacity = VLLM_PARTITION_TOKENS.min(shape.maximum_context_tokens);
    batch_decode::BatchDecode::dimensions(
        rows.len(),
        binding,
        v1_capacity,
        shape.query_heads,
        shape.head_dim,
    )?;
    if shape.maximum_context_tokens > VLLM_PARTITION_TOKENS {
        batch_decode::BatchDecode::dimensions(
            rows.len(),
            binding,
            shape.maximum_context_tokens,
            shape.query_heads,
            shape.head_dim,
        )?;
    }
    let mut digest = Sha256::new();
    digest.update(b"ferrum.cuda.causal-attention.fixed-capacity-topology.v1\0");
    digest.update((rows.len() as u64).to_le_bytes());
    digest.update(v1_capacity.to_le_bytes());
    digest.update(shape.maximum_context_tokens.to_le_bytes());
    digest.update(binding.slot_bytes.to_le_bytes());
    Ok(Some(ReusableExecutionTopology::Dynamic(
        DeviceReusableExecutionTopologyFingerprint::from_sha256(digest.finalize().into()),
    )))
}

pub(super) fn reusable_attention_topology_from_rows<I>(
    attention_policy: AttentionExecutionPolicy,
    shape: CausalAttentionShape,
    row_count: usize,
    rows: I,
) -> Result<ReusableExecutionTopology, String>
where
    I: IntoIterator<Item = Result<CausalAttentionTopologyRow, String>>,
{
    if row_count == 0 {
        return Err("CUDA causal topology has no participants".to_owned());
    }

    const DOMAIN: &[u8] = b"ferrum.cuda.causal-attention.reusable-topology.v1\0";
    let mut digest = Sha256::new();
    digest.update(DOMAIN);
    digest.update([u8::from(shape.int8_kv)]);
    digest.update((row_count as u64).to_le_bytes());
    let mut observed_rows = 0_usize;
    let mut total_tokens = 0_u64;
    let mut partition_stable = true;
    for row in rows {
        let row = row?;
        observed_rows = observed_rows
            .checked_add(1)
            .ok_or_else(|| "CUDA causal topology participant count overflows".to_owned())?;
        total_tokens = total_tokens
            .checked_add(row.active_tokens)
            .ok_or_else(|| "CUDA causal topology token count overflows".to_owned())?;
        let path = CausalAttentionKernelPath::select(
            attention_policy,
            shape,
            row.active_tokens,
            row.sequence_tokens,
        )?;
        let topology = CausalAttentionReplayTopology::new(shape, path, row.sequence_tokens)?;
        partition_stable &= topology.is_partition_stable();
        let envelope = topology.envelope();
        digest.update(row.active_tokens.to_le_bytes());
        digest.update(path.replay_id().to_le_bytes());
        digest.update(envelope.sequence_capacity_tokens.to_le_bytes());
        digest.update(envelope.table_capacity_entries.to_le_bytes());
        digest.update([u8::from(topology.is_partition_stable())]);
    }
    if observed_rows != row_count {
        return Err("CUDA causal topology participant count changed while hashing".to_owned());
    }
    if !partition_stable {
        return Ok(ReusableExecutionTopology::EagerBoundary);
    }
    digest.update(total_tokens.to_le_bytes());
    Ok(ReusableExecutionTopology::Dynamic(
        DeviceReusableExecutionTopologyFingerprint::from_sha256(digest.finalize().into()),
    ))
}
