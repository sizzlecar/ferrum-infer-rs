//! Size and align attention scratch space and the per-participant binding slots.

use super::*;

#[derive(Debug, Clone, Copy)]
pub(super) struct ScratchLayout {
    pub(super) required_bytes: u64,
    pub(super) mxfp8_workspace: Option<u64>,
    pub(super) transform_workspace: Option<u64>,
    pub(super) projection_workspace: Option<u64>,
    pub(super) normalized: u64,
    pub(super) query_raw: u64,
    pub(super) key_raw: u64,
    pub(super) value_raw: u64,
    pub(super) query: u64,
    pub(super) context: u64,
    pub(super) projected: u64,
    pub(super) vllm: Option<VllmScratchLayout>,
    pub(super) indexed_partials: Option<u64>,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct VllmScratchLayout {
    pub(super) exp_sums: u64,
    pub(super) max_logits: u64,
    pub(super) temporary_output: u64,
    pub(super) sequence_lengths: u64,
    pub(super) row_indices: u64,
    pub(super) participants: u64,
}

impl ScratchLayout {
    #[cfg(test)]
    pub(super) fn new(
        shape: CausalAttentionShape,
        total_tokens: u64,
        projection: CausalProjection,
        attention_policy: AttentionExecutionPolicy,
    ) -> Result<Self, String> {
        Self::for_participants(shape, total_tokens, 1, projection, attention_policy)
    }

    pub(super) fn for_participants(
        shape: CausalAttentionShape,
        total_tokens: u64,
        participant_count: usize,
        projection: CausalProjection,
        attention_policy: AttentionExecutionPolicy,
    ) -> Result<Self, String> {
        if total_tokens == 0 {
            return Err("causal attention scratch cannot be sized for empty work".to_owned());
        }
        if participant_count == 0 || participant_count as u64 > total_tokens {
            return Err("causal attention scratch has an invalid participant count".into());
        }
        let participants = u64::try_from(participant_count)
            .map_err(|_| "causal attention scratch participant count exceeds u64")?;
        let mut offset = 0;
        let projection_workspace_bytes = projection.workspace_bytes()?;
        let projection_workspace_reservation_bytes = projection.workspace_reservation_bytes()?;
        let projection_workspace = (projection_workspace_bytes > 0)
            .then(|| reserve_elements(&mut offset, projection_workspace_bytes, 1))
            .transpose()?;
        let transform_bytes = projection
            .transform_bytes_per_token()
            .checked_mul(total_tokens)
            .ok_or("causal Hadamard scratch size overflows")?;
        let transform_workspace = (transform_bytes > 0)
            .then(|| reserve_elements(&mut offset, transform_bytes, 1))
            .transpose()?;
        let (mx_fixed, mx_per_row) = projection.mxfp8_scratch()?;
        let mx_bytes = mx_per_row
            .checked_mul(total_tokens)
            .and_then(|v| v.checked_add(mx_fixed))
            .ok_or("MXFP8 scratch size overflows")?;
        let mxfp8_workspace = (mx_bytes > 0)
            .then(|| reserve_elements(&mut offset, mx_bytes, 1))
            .transpose()?;
        let normalized = reserve_tokens(&mut offset, shape.hidden_size, total_tokens)?;
        let query_raw = reserve_tokens(&mut offset, shape.query_projection_features, total_tokens)?;
        let key_raw = reserve_tokens(&mut offset, shape.kv_features, total_tokens)?;
        let value_raw = reserve_tokens(&mut offset, shape.kv_features, total_tokens)?;
        let query = reserve_tokens(&mut offset, shape.query_features, total_tokens)?;
        let context = reserve_tokens(&mut offset, shape.query_features, total_tokens)?;
        let projected = reserve_tokens(&mut offset, shape.hidden_size, total_tokens)?;
        let attention_policy_scratch_bytes = shape
            .attention_policy_scratch_bytes(attention_policy)?
            .checked_mul(participants)
            .ok_or("causal attention batch scratch size overflows")?;
        let vllm = if attention_policy_scratch_bytes == 0 {
            None
        } else {
            let partitions = shape.maximum_context_tokens.div_ceil(VLLM_PARTITION_TOKENS);
            let rows = shape
                .query_heads
                .checked_mul(partitions)
                .ok_or_else(|| "causal attention vLLM partition rows overflow".to_owned())?;
            // Reserve per-owner aligned capacities; the native batched ABI
            // writes dense arrays using the selected common partition count.
            let statistics = aligned_bytes(rows, 4)?
                .checked_mul(participants)
                .ok_or("causal attention batch statistics overflow")?;
            let temporary = aligned_bytes(
                rows.checked_mul(shape.head_dim)
                    .ok_or("causal attention vLLM temporary rows overflow")?,
                2,
            )?
            .checked_mul(participants)
            .ok_or("causal attention batch temporary overflow")?;
            let exp_sums = reserve_elements(&mut offset, statistics, 1)?;
            let max_logits = reserve_elements(&mut offset, statistics, 1)?;
            let temporary_output = reserve_elements(&mut offset, temporary, 1)?;
            let sequence_lengths = reserve_elements(
                &mut offset,
                participants
                    .checked_mul(SCRATCH_ALIGNMENT)
                    .ok_or("causal attention batch lengths overflow")?,
                1,
            )?;
            // The admitted length reservation contains 16 bytes per owner.
            // Two disjoint dense i32 arrays use eight: current lengths, then
            // the stable original-row permutation regenerated each submission.
            let row_indices = sequence_lengths
                .checked_add(
                    participants
                        .checked_mul(4)
                        .ok_or("row-map size overflows")?,
                )
                .ok_or("row-map offset overflows")?;
            if row_indices
                .checked_add(
                    participants
                        .checked_mul(4)
                        .ok_or("row-map size overflows")?,
                )
                .is_none_or(|end| end > offset)
            {
                return Err("causal row map escapes admitted length reservation".into());
            }
            Some(VllmScratchLayout {
                exp_sums,
                max_logits,
                temporary_output,
                sequence_lengths,
                row_indices,
                participants,
            })
        };
        let indexed_bytes = indexed_qsa::scratch_bytes(shape)?;
        // Participant-local attention launches share the same CUDA stream. Each
        // merge consumes this single reservation before the next owner writes it.
        let indexed_partials = (indexed_bytes > 0)
            .then(|| reserve_elements(&mut offset, indexed_bytes, 1))
            .transpose()?;
        let token_bytes = shape
            .scratch_bytes_per_token()?
            .checked_mul(total_tokens)
            .ok_or_else(|| "causal attention scratch size overflows".to_owned())?;
        let expected = token_bytes
            .checked_add(attention_policy_scratch_bytes)
            .and_then(|bytes| bytes.checked_add(projection_workspace_reservation_bytes))
            .and_then(|bytes| bytes.checked_add(transform_bytes))
            .and_then(|bytes| bytes.checked_add(mx_bytes))
            .and_then(|bytes| bytes.checked_add(indexed_bytes))
            .ok_or_else(|| "causal attention scratch size overflows".to_owned())?;
        if offset != expected {
            return Err("causal attention scratch layout differs from its estimate".to_owned());
        }
        Ok(Self {
            required_bytes: offset,
            mxfp8_workspace,
            transform_workspace,
            projection_workspace,
            normalized,
            query_raw,
            key_raw,
            value_raw,
            query,
            context,
            projected,
            vllm,
            indexed_partials,
        })
    }

    pub(super) fn mxfp8_pointers(
        self,
        base: u64,
        rows: i32,
        width: i32,
    ) -> Result<[u64; 2], CudaDeviceRuntimeError> {
        let offset = self
            .mxfp8_workspace
            .ok_or_else(|| CudaDeviceRuntimeError::contract("missing QSA MXFP8 workspace"))?;
        let data = scratch_pointer(base, offset)?;
        if rows <= 0 || width <= 0 {
            return Err(CudaDeviceRuntimeError::contract(
                "invalid MXFP8 activation dimensions",
            ));
        }
        let bytes = rows as u64 * width as u64;
        Ok([data, scratch_pointer(data, bytes)?])
    }

    pub(super) fn token_offset(
        self,
        base: u64,
        token_start: u64,
        width: u64,
    ) -> Result<u64, String> {
        base.checked_add(
            width
                .checked_mul(ElementType::F16.size_bytes())
                .ok_or_else(|| "causal attention token scratch stride overflows".to_owned())?
                .checked_mul(token_start)
                .ok_or_else(|| "causal attention token scratch offset overflows".to_owned())?,
        )
        .filter(|offset| *offset < self.required_bytes)
        .ok_or_else(|| "causal attention token scratch range is invalid".to_owned())
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct BindingLayout {
    pub(super) required_bytes: u64,
    pub(super) slot_bytes: u64,
}

impl BindingLayout {
    pub(super) fn new(
        shape: CausalAttentionShape,
        participant_count: usize,
    ) -> Result<Self, String> {
        if participant_count == 0 {
            return Err("causal attention binding cannot be sized for empty work".to_owned());
        }
        let participant_count = u64::try_from(participant_count)
            .map_err(|_| "causal attention participant count exceeds u64".to_owned())?;
        let slot_bytes = shape.binding_slot_bytes()?;
        let required_bytes = slot_bytes
            .checked_mul(participant_count)
            .ok_or_else(|| "causal attention binding workspace size overflows".to_owned())?;
        Ok(Self {
            required_bytes,
            slot_bytes,
        })
    }

    pub(super) fn binding_offset(self, participant: usize) -> Result<u64, String> {
        self.slot_bytes
            .checked_mul(
                u64::try_from(participant)
                    .map_err(|_| "causal attention participant index exceeds u64".to_owned())?,
            )
            .filter(|offset| *offset < self.required_bytes)
            .ok_or_else(|| "causal attention binding offset exceeds its workspace".to_owned())
    }
}

fn reserve_tokens(offset: &mut u64, elements: u64, tokens: u64) -> Result<u64, String> {
    let start = *offset;
    let stride = aligned_bytes(elements, ElementType::F16.size_bytes())?;
    *offset = offset
        .checked_add(
            stride
                .checked_mul(tokens)
                .ok_or_else(|| "causal attention scratch span overflows".to_owned())?,
        )
        .ok_or_else(|| "causal attention scratch offset overflows".to_owned())?;
    Ok(start)
}

fn reserve_elements(offset: &mut u64, elements: u64, element_bytes: u64) -> Result<u64, String> {
    let start = *offset;
    *offset = offset
        .checked_add(aligned_bytes(elements, element_bytes)?)
        .ok_or_else(|| "causal attention scratch offset overflows".to_owned())?;
    Ok(start)
}

pub(super) fn aligned_bytes(elements: u64, element_bytes: u64) -> Result<u64, String> {
    let bytes = elements
        .checked_mul(element_bytes)
        .ok_or_else(|| "causal attention byte count overflows".to_owned())?;
    align_up(bytes, SCRATCH_ALIGNMENT)
}

pub(super) fn align_up(bytes: u64, alignment: u64) -> Result<u64, String> {
    bytes
        .checked_add(alignment - 1)
        .map(|value| value & !(alignment - 1))
        .filter(|value| *value > 0)
        .ok_or_else(|| "causal attention alignment overflows".to_owned())
}

pub(super) fn scratch_pointer(base: u64, offset: u64) -> Result<u64, CudaDeviceRuntimeError> {
    base.checked_add(offset).ok_or_else(|| {
        CudaDeviceRuntimeError::contract("causal attention scratch pointer overflows")
    })
}
