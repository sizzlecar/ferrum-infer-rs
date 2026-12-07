use super::*;

pub(super) const PARTITION: u64 = 256;
// Unpartitioned prefill keeps one f32 score per live key in CTA shared memory.
const MAXIMUM_TOKENS: u64 = 8192;

pub(super) fn supported(shape: CausalAttentionShape) -> bool {
    shape.qsa
        && shape.group_mask.is_some_and(|mask| mask.group_size == 4)
        && shape.head_dim == 256
        && !shape.int8_kv
        && shape.sliding_window_tokens == 0
}

pub(super) fn select(
    shape: CausalAttentionShape,
    tokens: u64,
    total: u64,
) -> CausalAttentionKernelPath {
    if supported(shape) && total <= MAXIMUM_TOKENS && tokens <= u64::from(u16::MAX) {
        if tokens == 1 && total > PARTITION {
            return CausalAttentionKernelPath::QsaIndexedSplit256;
        }
        if tokens > 1 {
            return CausalAttentionKernelPath::QsaIndexedPrefill256;
        }
    }
    CausalAttentionKernelPath::VllmAddressedFallback
}

pub(super) fn scratch_bytes(shape: CausalAttentionShape) -> Result<u64, String> {
    if !supported(shape)
        || shape.maximum_context_tokens <= PARTITION
        || matches!(shape.kv_layout()?, CausalKvLayout::TokenMajorPages)
    {
        return Ok(0);
    }
    let partitions = shape
        .maximum_context_tokens
        .min(MAXIMUM_TOKENS)
        .div_ceil(PARTITION);
    let values = shape
        .query_heads
        .checked_mul(partitions)
        .and_then(|count| count.checked_mul(shape.head_dim + 2))
        .ok_or("indexed QSA partition scratch overflows")?;
    aligned_bytes(values, 4)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch(
    stream: &CudaStream,
    functions: &CausalAttentionFunctions,
    query: u64,
    control: u64,
    pages: u64,
    mask: (u64, QsaGroupMask),
    output: u64,
    launch: CausalAttentionLaunch,
    shape: CudaCausalAttentionShape,
    layout: ScratchLayout,
    scratch_base: u64,
) -> Result<(), CudaDeviceRuntimeError> {
    let split = launch.path == CausalAttentionKernelPath::QsaIndexedSplit256;
    let capacity = launch.replay_topology.envelope().sequence_capacity_tokens;
    let partitions = if split {
        capacity.div_ceil(PARTITION)
    } else {
        1
    };
    let shared_scores = if split {
        PARTITION
    } else {
        capacity.next_multiple_of(VLLM_BLOCK_TOKENS)
    };
    let partials = if split {
        scratch_pointer(
            scratch_base,
            layout.indexed_partials.ok_or_else(|| {
                CudaDeviceRuntimeError::contract(
                    "indexed QSA split decode requires partition scratch",
                )
            })?,
        )?
    } else {
        0
    };
    let heads = shape.query_heads as u32;
    let rows = checked_u32_runtime(launch.tokens, "indexed QSA query rows")?;
    let partitions = checked_u32_runtime(partitions, "indexed QSA partitions")?;
    let mut command = stream.launch_builder(&functions.indexed_256_bf16);
    command
        .arg(&query)
        .arg(&control)
        .arg(&pages)
        .arg(&mask.0)
        .arg(&output)
        .arg(&partials)
        .arg(&shape.query_heads)
        .arg(&shape.key_value_heads)
        .arg(&mask.1.words)
        .arg(&shape.attention_scale);
    unsafe {
        command.launch(LaunchConfig {
            grid_dim: (heads, rows, partitions),
            block_dim: (128, 1, 1),
            shared_mem_bytes: checked_u32_runtime(shared_scores * 4, "indexed QSA shared scores")?,
        })
    }
    .map_err(|e| CudaDeviceRuntimeError::driver("indexed paged BF16 QSA", e))?;
    if split {
        let mut merge = stream.launch_builder(&functions.indexed_merge_256_bf16);
        let parts = partitions as i32;
        merge.arg(&partials).arg(&output).arg(&parts);
        unsafe {
            merge.launch(LaunchConfig {
                grid_dim: (heads, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| CudaDeviceRuntimeError::driver("merge indexed QSA partitions", e))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexed_decode_reuses_partition_geometry_and_accounts_for_fp32_merge() {
        let mut shape = super::super::tests::goal_shape(16, 2, 256, 4224);
        shape.qsa = true;
        shape.group_mask = Some(QsaGroupMask {
            group_size: 4,
            words: 33,
        });
        let split = CausalAttentionKernelPath::QsaIndexedSplit256;
        let decode = |capacity| CausalAttentionReplayTopology::new(shape, split, capacity).unwrap();
        assert_eq!(select(shape, 1, 4202), split);
        assert_eq!(decode(4202), decode(4224));
        assert_ne!(decode(4096), decode(4097));
        assert_eq!(
            scratch_bytes(shape).unwrap(),
            aligned_bytes(16 * 17 * 258, 4).unwrap()
        );
        assert_eq!(
            select(shape, 128, 3828),
            CausalAttentionKernelPath::QsaIndexedPrefill256
        );
        shape.group_mask.as_mut().unwrap().group_size = 8;
        assert_eq!(
            select(shape, 1, 4202),
            CausalAttentionKernelPath::VllmAddressedFallback
        );
        assert_eq!(scratch_bytes(shape).unwrap(), 0);
    }
}
