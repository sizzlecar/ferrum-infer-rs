//! Launch rotary preparation, paged attention, gating, normalization and residual kernels.

use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_prepare(
    stream: &CudaStream,
    function: &CudaFunction,
    query_raw: u64,
    key_raw: u64,
    value_raw: u64,
    query_norm: u64,
    key_norm: u64,
    query: u64,
    control: u64,
    page_table: u64,
    launch: CausalAttentionLaunch,
    shape: CudaCausalAttentionShape,
    kv_layout: i32,
    packed: Option<PackedPrepareLaunch>,
) -> Result<(), CudaDeviceRuntimeError> {
    launch_prepare_with_rope(
        stream, function, query_raw, key_raw, value_raw, query_norm, key_norm, query, control,
        page_table, launch, shape, kv_layout, packed, None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_prepare_with_rope(
    stream: &CudaStream,
    function: &CudaFunction,
    query_raw: u64,
    key_raw: u64,
    value_raw: u64,
    query_norm: u64,
    key_norm: u64,
    query: u64,
    control: u64,
    page_table: u64,
    launch: CausalAttentionLaunch,
    shape: CudaCausalAttentionShape,
    kv_layout: i32,
    packed: Option<PackedPrepareLaunch>,
    rotary: Option<RotarySource<u64>>,
) -> Result<(), CudaDeviceRuntimeError> {
    let page_elements = checked_i32_runtime(
        VNEXT_KV_PAGE_BYTES
            / if shape.int8_kv {
                ElementType::I8
            } else {
                ElementType::F16
            }
            .size_bytes(),
        "causal page elements",
    )?;
    let query_head_stride = shape
        .head_dim
        .checked_mul(if shape.output_gate != 0 { 2 } else { 1 })
        .ok_or_else(|| CudaDeviceRuntimeError::contract("causal query head stride overflows"))?;
    let combined_heads = shape
        .key_value_heads
        .checked_mul(2)
        .and_then(|heads| heads.checked_add(shape.query_heads))
        .ok_or_else(|| CudaDeviceRuntimeError::contract("causal prepare head count overflows"))?;
    let mut builder = stream.launch_builder(function);
    let pointers = [
        query_raw, key_raw, value_raw, query_norm, key_norm, query, control, page_table,
    ];
    for pointer in &pointers {
        builder.arg(pointer);
    }
    let dimensions = [
        page_elements,
        kv_layout,
        shape.query_heads,
        shape.key_value_heads,
        shape.head_dim,
        shape.rope_dim,
        shape.rope_frequency_denominator,
        shape.rope_pair_offset,
        shape.query_projection_features,
        query_head_stride,
        shape.kv_features,
    ];
    for dimension in &dimensions {
        builder.arg(dimension);
    }
    builder.arg(&shape.epsilon);
    builder.arg(&shape.rope_theta);
    builder.arg(&shape.rope_interleaved);
    builder.arg(&shape.value_rms_norm);
    let binding_slot_bytes = packed.map_or(0, |packed| packed.binding_slot_bytes);
    builder.arg(&binding_slot_bytes);
    let ([explicit_cos, explicit_sin], offsets, height_pairs, width_pairs) = match rotary {
        Some(RotarySource::Tables(tables)) => (tables, 0, 0, 0),
        Some(RotarySource::ThreeAxis {
            offsets,
            height,
            width,
        }) => ([0, 0], offsets, height, width),
        None => ([0, 0], 0, 0, 0),
    };
    if !shape.int8_kv {
        builder.arg(&explicit_cos);
        builder.arg(&explicit_sin);
        builder.arg(&shape.qsa);
        if matches!(rotary, Some(RotarySource::ThreeAxis { .. })) {
            builder.arg(&offsets).arg(&height_pairs).arg(&width_pairs);
        }
    }
    let token_grid = packed.map_or(launch.tokens, |packed| packed.token_grid);
    let participant_grid = packed.map_or(1, |packed| packed.participant_grid);
    unsafe {
        builder.launch(LaunchConfig {
            grid_dim: (
                checked_u32_runtime(token_grid, "causal prepare token grid")?,
                u32::try_from(combined_heads).map_err(|_| {
                    CudaDeviceRuntimeError::contract("causal prepare head grid exceeds u32")
                })?,
                participant_grid,
            ),
            block_dim: (WARP_THREADS, 1, 1),
            shared_mem_bytes: 0,
        })
    }
    .map(|_| ())
    .map_err(|error| CudaDeviceRuntimeError::driver("causal attention prepare launch", error))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_selected_attention(
    stream: &CudaStream,
    functions: &CausalAttentionFunctions,
    query: u64,
    query_raw: u64,
    control: u64,
    page_table: u64,
    output: u64,
    launch: CausalAttentionLaunch,
    shape: CudaCausalAttentionShape,
    layout: ScratchLayout,
    scratch_base: u64,
    regions: &[CudaBufferRegion],
) -> Result<(), CudaDeviceRuntimeError> {
    let selection = launch
        .group_mask
        .map(|(index, mask)| (regions[index].device_ptr(), mask));
    let indexed = matches!(
        launch.path,
        CausalAttentionKernelPath::QsaIndexedSplit256
            | CausalAttentionKernelPath::QsaIndexedPrefill256
    );
    if selection.is_some() && !(launch.path.is_fallback() || indexed) {
        return Err(CudaDeviceRuntimeError::contract(
            "QSA group masks require the indexed attention kernel",
        ));
    }
    match launch.path {
        CausalAttentionKernelPath::QsaIndexedSplit256
        | CausalAttentionKernelPath::QsaIndexedPrefill256 => indexed_qsa::launch(
            stream,
            functions,
            query,
            control,
            page_table,
            selection.ok_or_else(|| {
                CudaDeviceRuntimeError::contract("indexed QSA requires a group mask")
            })?,
            output,
            launch,
            shape,
            layout,
            scratch_base,
        ),
        CausalAttentionKernelPath::QsaPrefill256 => qsa_prefill::launch(
            stream,
            functions.qsa_prefill.as_ref().ok_or_else(|| {
                CudaDeviceRuntimeError::contract("QSA prefill kernel is unavailable")
            })?,
            query,
            control,
            page_table,
            output,
            launch.tokens,
            shape,
        ),
        CausalAttentionKernelPath::QsaDecode256 => launch_qsa_decode_256(
            stream,
            functions,
            query,
            control,
            page_table,
            output,
            shape,
            launch.replay_topology.envelope().sequence_capacity_tokens,
            1,
            0,
        ),
        CausalAttentionKernelPath::TokenMajorFallback => launch_attention_scan(
            stream, functions, query, query_raw, control, page_table, output, launch, shape, 0,
            None, selection,
        ),
        CausalAttentionKernelPath::VllmAddressedFallback => launch_attention_scan(
            stream, functions, query, query_raw, control, page_table, output, launch, shape, 1,
            None, selection,
        ),
        CausalAttentionKernelPath::VllmAddressedVarlen => launch_addressed_varlen_attention(
            stream,
            &functions.varlen_addressed,
            query,
            control,
            page_table,
            output,
            launch,
            shape,
            false,
        ),
        CausalAttentionKernelPath::VllmAddressedVarlenTiled => launch_addressed_varlen_attention(
            stream,
            &functions.varlen_tiled_addressed,
            query,
            control,
            page_table,
            output,
            launch,
            shape,
            true,
        ),
        CausalAttentionKernelPath::VllmAddressedDecodeV1
        | CausalAttentionKernelPath::VllmAddressedDecodeV2 => {
            #[cfg(feature = "vllm-paged-attn-v2")]
            {
                let scratch = layout.vllm.ok_or_else(|| {
                    CudaDeviceRuntimeError::contract(
                        "vLLM addressed decode has no caller-owned scratch layout",
                    )
                })?;
                let expected = match launch.path {
                    CausalAttentionKernelPath::VllmAddressedDecodeV1 => {
                        VnextAddressedPagedAttentionKernel::V1
                    }
                    CausalAttentionKernelPath::VllmAddressedDecodeV2 => {
                        VnextAddressedPagedAttentionKernel::V2
                    }
                    _ => unreachable!(),
                };
                let sequence_length_device = control
                    .checked_add(BINDING_SEQUENCE_LENGTH_OFFSET)
                    .ok_or_else(|| {
                        CudaDeviceRuntimeError::contract(
                            "causal attention sequence-length pointer overflows",
                        )
                    })?;
                let actual = unsafe {
                    dispatch_vnext_addressed_paged_attention_raw(
                        stream,
                        output,
                        query,
                        page_table,
                        sequence_length_device,
                        launch.replay_topology.envelope().sequence_capacity_tokens,
                        Some(scratch_pointer(scratch_base, scratch.exp_sums)?),
                        Some(scratch_pointer(scratch_base, scratch.max_logits)?),
                        Some(scratch_pointer(scratch_base, scratch.temporary_output)?),
                        shape.query_heads,
                        shape.key_value_heads,
                        shape.head_dim,
                        launch.replay_topology.envelope().table_capacity_entries,
                    )
                }
                .map_err(|error| CudaDeviceRuntimeError::contract(error.to_string()))?;
                if actual != expected || actual.native_kernel_id() != launch.path.native_kernel_id()
                {
                    return Err(CudaDeviceRuntimeError::contract(
                        "vLLM addressed decode selected a different native kernel",
                    ));
                }
                Ok(())
            }
            #[cfg(not(feature = "vllm-paged-attn-v2"))]
            {
                let _ = layout;
                Err(CudaDeviceRuntimeError::contract(
                    "vLLM addressed decode path was selected without its compiled feature",
                ))
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_qsa_decode_256(
    stream: &CudaStream,
    functions: &CausalAttentionFunctions,
    query: u64,
    control: u64,
    pages: u64,
    output: u64,
    shape: CudaCausalAttentionShape,
    capacity_tokens: u64,
    rows: u32,
    slot_bytes: u64,
) -> Result<(), CudaDeviceRuntimeError> {
    // The captured launch reserves scores for the whole envelope. The kernel
    // reads each row's current length and page addresses from its live bindings.
    let capacity = u32::try_from(capacity_tokens)
        .map_err(|_| CudaDeviceRuntimeError::contract("invalid QSA decode capacity"))?;
    let mut builder = stream.launch_builder(&functions.decode_256_bf16);
    builder
        .arg(&query)
        .arg(&control)
        .arg(&pages)
        .arg(&output)
        .arg(&shape.query_heads)
        .arg(&shape.key_value_heads)
        .arg(&shape.attention_scale)
        .arg(&slot_bytes);
    unsafe {
        builder.launch(LaunchConfig {
            grid_dim: (shape.query_heads as u32, 1, rows),
            block_dim: (128, 1, 1),
            shared_mem_bytes: capacity.next_multiple_of(VLLM_BLOCK_TOKENS as u32) * 4,
        })
    }
    .map(|_| ())
    .map_err(|e| CudaDeviceRuntimeError::driver("BF16 addressed decode", e))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_addressed_varlen_attention(
    stream: &CudaStream,
    function: &CudaFunction,
    query: u64,
    control: u64,
    page_table: u64,
    output: u64,
    launch: CausalAttentionLaunch,
    shape: CudaCausalAttentionShape,
    tiled: bool,
) -> Result<(), CudaDeviceRuntimeError> {
    if shape.sliding_window_tokens != 0 {
        return Err(CudaDeviceRuntimeError::contract(
            "addressed varlen attention does not admit a sliding window",
        ));
    }
    let scale = shape.attention_scale;
    let score_rows = if tiled { VARLEN_TILED_QUERY_TOKENS } else { 1 };
    let shared_mem_bytes = launch
        .sequence_tokens
        .checked_mul(score_rows)
        .and_then(|values| values.checked_mul(std::mem::size_of::<f32>() as u64))
        .and_then(|bytes| u32::try_from(bytes).ok())
        .ok_or_else(|| CudaDeviceRuntimeError::contract("varlen shared memory size overflows"))?;
    if u64::from(shared_mem_bytes) > VARLEN_DYNAMIC_SHARED_BUDGET_BYTES {
        return Err(CudaDeviceRuntimeError::contract(
            "varlen shared memory exceeds the selected kernel path",
        ));
    }
    let grid_y = if tiled {
        launch.tokens.div_ceil(VARLEN_TILED_QUERY_TOKENS)
    } else {
        launch.tokens
    };
    let mut builder = stream.launch_builder(function);
    let pointers = [query, control, page_table, output];
    for pointer in &pointers {
        builder.arg(pointer);
    }
    let dimensions = [shape.query_heads, shape.key_value_heads, shape.head_dim];
    for dimension in &dimensions {
        builder.arg(dimension);
    }
    if tiled {
        builder.arg(&launch.sequence_tokens_i32);
    }
    builder.arg(&scale);
    unsafe {
        builder.launch(LaunchConfig {
            grid_dim: (
                u32::try_from(shape.query_heads).map_err(|_| {
                    CudaDeviceRuntimeError::contract("varlen query-head grid exceeds u32")
                })?,
                checked_u32_runtime(grid_y, "varlen query-token grid")?,
                1,
            ),
            block_dim: (128, 1, 1),
            shared_mem_bytes,
        })
    }
    .map(|_| ())
    .map_err(|error| {
        CudaDeviceRuntimeError::driver("causal attention addressed varlen launch", error)
    })
}

pub(super) fn launch_attention_gate(
    stream: &CudaStream,
    function: &CudaFunction,
    context: u64,
    query_raw: u64,
    tokens: u64,
    shape: CudaCausalAttentionShape,
) -> Result<(), CudaDeviceRuntimeError> {
    let elements = tokens
        .checked_mul(shape.query_features as u64)
        .ok_or_else(|| CudaDeviceRuntimeError::contract("attention gate size overflows"))?;
    let grid = checked_u32_runtime(
        elements.div_ceil(u64::from(THREADS_PER_BLOCK)),
        "attention gate grid",
    )?;
    let mut builder = stream.launch_builder(function);
    let pointers = [context, query_raw];
    for pointer in &pointers {
        builder.arg(pointer);
    }
    let dimensions = [
        checked_i32_runtime(tokens, "attention gate token count")?,
        shape.query_features,
        shape.query_projection_features,
        shape.head_dim,
    ];
    for dimension in &dimensions {
        builder.arg(dimension);
    }
    unsafe {
        builder.launch(LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (THREADS_PER_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        })
    }
    .map(|_| ())
    .map_err(|error| CudaDeviceRuntimeError::driver("causal attention gate launch", error))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_fallback_attention(
    stream: &CudaStream,
    functions: &CausalAttentionFunctions,
    query: u64,
    query_raw: u64,
    control: u64,
    page_table: u64,
    output: u64,
    launch: CausalAttentionLaunch,
    shape: CudaCausalAttentionShape,
    kv_layout: i32,
    packed: Option<PackedFallbackLaunch>,
) -> Result<(), CudaDeviceRuntimeError> {
    launch_attention_scan(
        stream, functions, query, query_raw, control, page_table, output, launch, shape, kv_layout,
        packed, None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_attention_scan(
    stream: &CudaStream,
    functions: &CausalAttentionFunctions,
    query: u64,
    query_raw: u64,
    control: u64,
    page_table: u64,
    output: u64,
    launch: CausalAttentionLaunch,
    shape: CudaCausalAttentionShape,
    kv_layout: i32,
    packed: Option<PackedFallbackLaunch>,
    selection: Option<(u64, QsaGroupMask)>,
) -> Result<(), CudaDeviceRuntimeError> {
    // A scalar launch already exposes its Q heads as independent blocks and
    // has no cross-request dispatch overhead to amortize. Keep that latency
    // path unchanged; group Q heads only when multiple packed participants can
    // fill the wider KV-head grid and reuse each loaded K/V tile.
    // Packed explicit RoPE must match independent decoding. At 256 live
    // keys the per-head kernel changes to a parallel softmax reduction,
    // while the grouped kernel continues to accumulate keys in series.
    if packed.is_some() && !shape.int8_kv && !matches!(launch.rotary, Some(RotarySource::Tables(_)))
    {
        if let Some(block_threads) = grouped_fallback_block_threads(shape) {
            return launch_grouped_fallback_attention(
                stream,
                &functions.grouped_attention,
                query,
                query_raw,
                control,
                page_table,
                output,
                launch,
                shape,
                kv_layout,
                packed,
                block_threads,
            );
        }
    }

    let page_elements = checked_i32_runtime(
        VNEXT_KV_PAGE_BYTES
            / if shape.int8_kv {
                ElementType::I8
            } else {
                ElementType::F16
            }
            .size_bytes(),
        "causal page elements",
    )?;
    let mut builder = stream.launch_builder(&functions.attention);
    let pointers = [query, query_raw, control, page_table, output];
    for pointer in &pointers {
        builder.arg(pointer);
    }
    let dimensions = [
        page_elements,
        kv_layout,
        shape.query_heads,
        shape.key_value_heads,
        shape.head_dim,
        shape.query_projection_features,
        0,
    ];
    for dimension in &dimensions {
        builder.arg(dimension);
    }
    builder.arg(&shape.attention_scale);
    builder.arg(&shape.sliding_window_tokens);
    let binding_slot_bytes = packed.map_or(0, |packed| packed.binding_slot_bytes);
    builder.arg(&binding_slot_bytes);
    // The masked BF16 export extends the original portable kernel ABI.
    if let Some((pointer, mask)) = selection.as_ref() {
        builder.arg(pointer).arg(&mask.group_size).arg(&mask.words);
    }

    let token_grid = packed.map_or(launch.tokens, |packed| packed.token_grid);
    let participant_grid = packed.map_or(1, |packed| packed.participant_grid);
    // Decode's small head grid benefits from parallel KV scans within each CTA.
    // The kernel keeps its serial path below 256 live keys, including sliding
    // windows. F32 partials use only CTA shared memory, with no device allocation
    // or change to the original page-table/fence owners and captured ABI.
    let parallel_warps =
        if !shape.int8_kv && token_grid == 1 && matches!(shape.head_dim, 64 | 128 | 256) {
            16
        } else {
            1
        };
    let shared_mem_bytes = if parallel_warps > 1 {
        parallel_warps * (shape.head_dim as u32 + 2) * 4
    } else {
        0
    };
    unsafe {
        builder.launch(LaunchConfig {
            grid_dim: (
                checked_u32_runtime(token_grid, "causal attention token grid")?,
                u32::try_from(shape.query_heads).map_err(|_| {
                    CudaDeviceRuntimeError::contract("causal attention head grid exceeds u32")
                })?,
                participant_grid,
            ),
            block_dim: (parallel_warps * WARP_THREADS, 1, 1),
            shared_mem_bytes,
        })
    }
    .map(|_| ())
    .map_err(|error| CudaDeviceRuntimeError::driver("causal attention launch", error))
}

pub(super) fn grouped_fallback_block_threads(shape: CudaCausalAttentionShape) -> Option<u32> {
    if shape.query_heads <= 0
        || shape.key_value_heads <= 0
        || shape.query_heads % shape.key_value_heads != 0
    {
        return None;
    }
    let queries_per_kv = u32::try_from(shape.query_heads / shape.key_value_heads).ok()?;
    if queries_per_kv == 0 || queries_per_kv > MAXIMUM_GROUPED_QUERY_HEADS_PER_KV {
        return None;
    }
    queries_per_kv.checked_mul(WARP_THREADS)
}

#[allow(clippy::too_many_arguments)]
fn launch_grouped_fallback_attention(
    stream: &CudaStream,
    function: &CudaFunction,
    query: u64,
    query_raw: u64,
    control: u64,
    page_table: u64,
    output: u64,
    launch: CausalAttentionLaunch,
    shape: CudaCausalAttentionShape,
    kv_layout: i32,
    packed: Option<PackedFallbackLaunch>,
    block_threads: u32,
) -> Result<(), CudaDeviceRuntimeError> {
    let page_elements = checked_i32_runtime(
        VNEXT_KV_PAGE_BYTES / ElementType::F16.size_bytes(),
        "causal grouped-query page elements",
    )?;
    let mut builder = stream.launch_builder(function);
    let pointers = [query, query_raw, control, page_table, output];
    for pointer in &pointers {
        builder.arg(pointer);
    }
    let dimensions = [
        page_elements,
        kv_layout,
        shape.query_heads,
        shape.key_value_heads,
        shape.head_dim,
        shape.query_projection_features,
        0,
    ];
    for dimension in &dimensions {
        builder.arg(dimension);
    }
    builder.arg(&shape.attention_scale);
    builder.arg(&shape.sliding_window_tokens);
    let binding_slot_bytes = packed.map_or(0, |packed| packed.binding_slot_bytes);
    let participant_count = packed.map_or(1, |packed| packed.participant_count_i32);
    builder.arg(&binding_slot_bytes);
    builder.arg(&participant_count);

    let token_grid = packed.map_or(launch.tokens, |packed| packed.packed_token_grid);
    let head_dim = u64::try_from(shape.head_dim).map_err(|_| {
        CudaDeviceRuntimeError::contract("causal grouped-query head dimension is negative")
    })?;
    let kv_tile_tokens = if shape.head_dim == 256 && shape.sliding_window_tokens == 1_024 {
        GROUPED_FALLBACK_GEMMA_LOCAL_KV_TILE_TOKENS
    } else {
        GROUPED_FALLBACK_DEFAULT_KV_TILE_TOKENS
    };
    let shared_mem_bytes = kv_tile_tokens
        .checked_mul(head_dim)
        .and_then(|elements| elements.checked_mul(ElementType::F16.size_bytes()))
        .and_then(|bytes| bytes.checked_mul(2))
        .ok_or_else(|| {
            CudaDeviceRuntimeError::contract(
                "causal grouped-query attention shared memory overflows",
            )
        })?;
    unsafe {
        builder.launch(LaunchConfig {
            grid_dim: (
                checked_u32_runtime(token_grid, "causal grouped-query token grid")?,
                u32::try_from(shape.key_value_heads).map_err(|_| {
                    CudaDeviceRuntimeError::contract(
                        "causal grouped-query KV-head grid exceeds u32",
                    )
                })?,
                1,
            ),
            block_dim: (block_threads, 1, 1),
            shared_mem_bytes: checked_u32_runtime(
                shared_mem_bytes,
                "causal grouped-query shared memory",
            )?,
        })
    }
    .map(|_| ())
    .map_err(|error| CudaDeviceRuntimeError::driver("causal grouped-query attention launch", error))
}

pub(super) fn launch_rms_norm(
    stream: &CudaStream,
    function: &CudaFunction,
    input: u64,
    weight: u64,
    output: u64,
    tokens: u64,
    hidden_size: i32,
    epsilon: f32,
) -> Result<(), CudaDeviceRuntimeError> {
    let rows = checked_u32_runtime(tokens, "causal RMSNorm rows")?;
    let mut builder = stream.launch_builder(function);
    builder.arg(&input);
    builder.arg(&weight);
    builder.arg(&output);
    builder.arg(&hidden_size);
    builder.arg(&epsilon);
    unsafe {
        builder.launch(LaunchConfig {
            grid_dim: (rows, 1, 1),
            block_dim: (super::super::rms_norm_threads(hidden_size), 1, 1),
            shared_mem_bytes: 0,
        })
    }
    .map(|_| ())
    .map_err(|error| CudaDeviceRuntimeError::driver("causal attention RMSNorm launch", error))
}

pub(super) fn launch_residual(
    stream: &CudaStream,
    function: &CudaFunction,
    inplace_function: Option<&CudaFunction>,
    input: u64,
    branch: u64,
    output: u64,
    elements: u64,
) -> Result<(), CudaDeviceRuntimeError> {
    let elements_i32 = checked_i32_runtime(elements, "causal residual elements")?;
    let grid = checked_u32_runtime(
        elements.div_ceil(u64::from(THREADS_PER_BLOCK)),
        "causal residual grid",
    )?;
    let config = LaunchConfig {
        grid_dim: (grid, 1, 1),
        block_dim: (THREADS_PER_BLOCK, 1, 1),
        shared_mem_bytes: 0,
    };
    let result = if let Some(inplace_function) = inplace_function.filter(|_| input == output) {
        let mut builder = stream.launch_builder(inplace_function);
        builder.arg(&output);
        builder.arg(&branch);
        builder.arg(&elements_i32);
        unsafe { builder.launch(config) }
    } else {
        let mut builder = stream.launch_builder(function);
        builder.arg(&input);
        builder.arg(&branch);
        builder.arg(&output);
        builder.arg(&elements_i32);
        unsafe { builder.launch(config) }
    };
    result
        .map(|_| ())
        .map_err(|error| CudaDeviceRuntimeError::driver("causal attention residual launch", error))
}
