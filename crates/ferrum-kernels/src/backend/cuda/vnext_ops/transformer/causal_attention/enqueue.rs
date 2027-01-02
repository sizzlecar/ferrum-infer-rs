//! Enqueue the packed wave or a single sequence using the selected launch geometry.

use super::*;

#[cfg(feature = "vllm-marlin")]
fn marlin_workspace_for_invocation<'a>(
    projection: CausalProjection,
    stream: &'a CudaStream,
    scratch: &'a CudaBufferRegion,
    layout: ScratchLayout,
) -> Result<Option<super::super::MarlinInvocationWorkspace<'a>>, CudaDeviceRuntimeError> {
    match projection {
        CausalProjection::MarlinFp8 { runtime } | CausalProjection::MarlinInt4 { runtime } => {
            let offset = layout.projection_workspace.ok_or_else(|| {
                CudaDeviceRuntimeError::contract("causal attention lacks its Marlin workspace")
            })?;
            runtime
                .invocation_workspace(stream, scratch, offset)
                .map(Some)
        }
        _ => Ok(None),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn enqueue_packed_attention(
    row_parts: &super::super::ProjectionRows,
    stream: &CudaStream,
    blas: &CudaBlas,
    functions: &CausalAttentionFunctions,
    projection: CausalProjection,
    logical: CausalAttentionShape,
    cuda: CudaCausalAttentionShape,
    layout: ScratchLayout,
    binding_layout: BindingLayout,
    shared: &SharedRegions,
    q8act: Option<&PreparedAttentionProjections>,
    packed: PackedCausalAttentionLaunch,
    batch_decode: Option<&batch_decode::PreparedBatchDecode>,
    explicit_decode: Option<&explicit_decode::PreparedExplicitDecode>,
    launches: &[CausalAttentionLaunch],
    regions: &[CudaBufferRegion],
) -> Result<(), CudaDeviceRuntimeError> {
    let scratch = &regions[shared.scratch];
    #[cfg(feature = "vllm-marlin")]
    let marlin_workspace = marlin_workspace_for_invocation(projection, stream, scratch, layout)?;
    if scratch.length_bytes() < layout.required_bytes {
        return Err(CudaDeviceRuntimeError::contract(
            "packed causal attention scratch is smaller than its admitted estimate",
        ));
    }
    let scratch_base = scratch.device_ptr();
    let binding = &regions[shared.binding];
    let input = regions[packed.input_region].device_ptr();
    let output = regions[packed.output_region].device_ptr();
    let normalized = scratch_pointer(scratch_base, layout.normalized)?;
    let query_raw = scratch_pointer(scratch_base, layout.query_raw)?;
    let key_raw = scratch_pointer(scratch_base, layout.key_raw)?;
    let value_raw = scratch_pointer(scratch_base, layout.value_raw)?;
    let context = scratch_pointer(scratch_base, layout.context)?;
    let projected = scratch_pointer(scratch_base, layout.projected)?;

    let qkv_input = if let Some(norm) = shared.input_norm {
        launch_rms_norm(
            stream,
            &functions.rms_norm,
            input,
            regions[norm].device_ptr(),
            normalized,
            packed.tokens,
            cuda.hidden_size,
            cuda.epsilon,
        )?;
        normalized
    } else if logical.mxfp8 {
        prepare_mxfp8(
            stream,
            functions,
            layout,
            scratch_base,
            input,
            normalized,
            packed.tokens_i32,
            cuda.hidden_size,
            &projection.compact()[..3],
        )?
    } else {
        input
    };
    launch_causal_qkv(
        row_parts,
        stream,
        blas,
        functions,
        projection,
        shared,
        q8act,
        qkv_input,
        [query_raw, key_raw, value_raw],
        scratch,
        #[cfg(feature = "vllm-marlin")]
        marlin_workspace.as_ref(),
        layout,
        regions,
        packed.tokens_i32,
        cuda,
    )?;

    // Decode runs share preparation, attention and gating. Packed kernels read
    // the absolute token row from each participant's binding control[4].
    // Prompt rows keep their own kernel and rotary/cache ownership.
    let mut remaining = launches;
    while let Some(first) = remaining.first() {
        let count = if !packed.group_mixed_qsa_decode {
            remaining.len()
        } else if first.path == CausalAttentionKernelPath::QsaDecode256 {
            remaining
                .iter()
                .take_while(|row| row.path == first.path)
                .count()
        } else {
            1
        };
        let (launches, tail) = remaining.split_at(count);
        remaining = tail;
        if let Some(batch_decode) = batch_decode {
            batch_decode.enqueue(
                stream,
                functions,
                launches,
                binding.device_ptr(),
                binding_layout,
                cuda,
                layout,
                scratch_base,
                regions[shared.query_norm].device_ptr(),
                regions[shared.key_norm].device_ptr(),
                logical.output_gate,
            )?;
        } else if let Some(batch) = explicit_decode {
            batch.enqueue(
                stream,
                functions,
                launches,
                binding.device_ptr(),
                cuda,
                layout,
                scratch_base,
                regions[shared.query_norm].device_ptr(),
                regions[shared.key_norm].device_ptr(),
                regions,
                logical.output_gate,
            )?;
        } else if let Some(packed_fallback) = packed_fallback_launch(launches, binding_layout)
            .map_err(CudaDeviceRuntimeError::contract)?
            .filter(|_| packed.parallel_attention)
        {
            let launch = launches[0];
            let control = scratch_pointer(binding.device_ptr(), launch.binding_offset)?;
            let page_table = control.checked_add(BINDING_CONTROL_BYTES).ok_or_else(|| {
                CudaDeviceRuntimeError::contract(
                    "packed causal attention page-table pointer overflows",
                )
            })?;
            if launch.rotary.is_some() && packed.shared_rotary.is_none() {
                // Independent offset buffers are sliced for each participant. Q/K
                // rotation remains local; the attention below still consumes one batch.
                for &row in launches {
                    let local_control = scratch_pointer(binding.device_ptr(), row.binding_offset)?;
                    launch_prepare_with_rope(
                        stream,
                        &functions.prepare,
                        scratch_pointer(scratch_base, row.packed_query_raw)?,
                        scratch_pointer(scratch_base, row.packed_key_raw)?,
                        scratch_pointer(scratch_base, row.packed_value_raw)?,
                        regions[shared.query_norm].device_ptr(),
                        regions[shared.key_norm].device_ptr(),
                        scratch_pointer(scratch_base, row.packed_query)?,
                        local_control,
                        scratch_pointer(local_control, BINDING_CONTROL_BYTES)?,
                        row,
                        cuda,
                        i32::from(row.path.uses_vllm_layout()),
                        None,
                        row.rotary.map(|r| r.pointers(regions)),
                    )?;
                }
            } else {
                launch_prepare_with_rope(
                    stream,
                    &functions.prepare,
                    query_raw,
                    key_raw,
                    value_raw,
                    regions[shared.query_norm].device_ptr(),
                    regions[shared.key_norm].device_ptr(),
                    scratch_pointer(scratch_base, layout.query)?,
                    control,
                    page_table,
                    launch,
                    cuda,
                    i32::from(packed_fallback.path.uses_vllm_layout()),
                    Some(packed_fallback.prepare_geometry()),
                    packed.shared_rotary.map(|r| r.pointers(regions)),
                )?;
            }
            if packed_fallback.path == CausalAttentionKernelPath::QsaDecode256 {
                launch_qsa_decode_256(
                    stream,
                    functions,
                    scratch_pointer(scratch_base, layout.query)?,
                    control,
                    page_table,
                    context,
                    cuda,
                    logical.qsa_decode_capacity(),
                    packed_fallback.participant_grid,
                    packed_fallback.binding_slot_bytes,
                )?;
                if logical.output_gate {
                    launch_attention_gate(
                        stream,
                        &functions.attention_gate,
                        scratch_pointer(scratch_base, launch.packed_context)?,
                        scratch_pointer(scratch_base, launch.packed_query_raw)?,
                        packed_fallback.packed_token_grid,
                        cuda,
                    )?;
                }
            } else {
                launch_fallback_attention(
                    stream,
                    functions,
                    scratch_pointer(scratch_base, layout.query)?,
                    query_raw,
                    control,
                    page_table,
                    context,
                    launch,
                    cuda,
                    i32::from(packed_fallback.path.uses_vllm_layout()),
                    Some(packed_fallback),
                )?;
                if logical.output_gate {
                    for launch in launches {
                        launch_attention_gate(
                            stream,
                            &functions.attention_gate,
                            scratch_pointer(scratch_base, launch.packed_context)?,
                            scratch_pointer(scratch_base, launch.packed_query_raw)?,
                            launch.tokens,
                            cuda,
                        )?;
                    }
                }
            }
        } else {
            for launch in launches {
                let control = scratch_pointer(binding.device_ptr(), launch.binding_offset)?;
                let page_table = control.checked_add(BINDING_CONTROL_BYTES).ok_or_else(|| {
                    CudaDeviceRuntimeError::contract(
                        "packed causal attention page-table pointer overflows",
                    )
                })?;
                let participant_query_raw = scratch_pointer(scratch_base, launch.packed_query_raw)?;
                let participant_key_raw = scratch_pointer(scratch_base, launch.packed_key_raw)?;
                let participant_value_raw = scratch_pointer(scratch_base, launch.packed_value_raw)?;
                let participant_query = scratch_pointer(scratch_base, launch.packed_query)?;
                let participant_context = scratch_pointer(scratch_base, launch.packed_context)?;

                launch_prepare_with_rope(
                    stream,
                    &functions.prepare,
                    participant_query_raw,
                    participant_key_raw,
                    participant_value_raw,
                    regions[shared.query_norm].device_ptr(),
                    regions[shared.key_norm].device_ptr(),
                    participant_query,
                    control,
                    page_table,
                    *launch,
                    cuda,
                    i32::from(launch.path.uses_vllm_layout()),
                    None,
                    launch.rotary.map(|table| table.pointers(regions)),
                )?;
                launch_selected_attention(
                    stream,
                    functions,
                    participant_query,
                    participant_query_raw,
                    control,
                    page_table,
                    participant_context,
                    *launch,
                    cuda,
                    layout,
                    scratch_base,
                    regions,
                )?;
                if logical.output_gate {
                    launch_attention_gate(
                        stream,
                        &functions.attention_gate,
                        participant_context,
                        participant_query_raw,
                        launch.tokens,
                        cuda,
                    )?;
                }
            }
        }
    }

    if logical.mxfp8 {
        prepare_mxfp8(
            stream,
            functions,
            layout,
            scratch_base,
            context,
            context,
            packed.tokens_i32,
            cuda.query_features,
            &projection.compact()[3..],
        )?;
    }
    launch_causal_projection(
        row_parts,
        stream,
        blas,
        projection,
        &shared.output_weight,
        functions,
        context,
        if logical.qsa { output } else { projected },
        scratch,
        #[cfg(feature = "vllm-marlin")]
        marlin_workspace.as_ref(),
        layout,
        regions,
        packed.tokens_i32,
        cuda.hidden_size,
        cuda.query_features,
        "packed causal attention output GEMM",
        q8act.map(|plan| (plan, ProjectionRole::CausalOutput, None)),
        functions.q8act.as_ref(),
    )?;
    if logical.qsa {
        return Ok(());
    }
    let residual_branch = if logical.post_attention_norm {
        let norm_region = shared.post_attention_norm.ok_or_else(|| {
            CudaDeviceRuntimeError::contract(
                "packed Gemma4 causal attention lacks post-attention RMSNorm weight",
            )
        })?;
        launch_rms_norm(
            stream,
            &functions.rms_norm,
            projected,
            regions[norm_region].device_ptr(),
            normalized,
            packed.tokens,
            cuda.hidden_size,
            cuda.epsilon,
        )?;
        normalized
    } else {
        projected
    };
    let elements = packed
        .tokens
        .checked_mul(logical.hidden_size)
        .ok_or_else(|| CudaDeviceRuntimeError::contract("packed causal residual size overflows"))?;
    launch_residual(
        stream,
        &functions.residual_add,
        functions.residual_add_inplace.as_ref(),
        input,
        residual_branch,
        output,
        elements,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn enqueue_attention(
    stream: &CudaStream,
    blas: &CudaBlas,
    functions: &CausalAttentionFunctions,
    projection: CausalProjection,
    logical: CausalAttentionShape,
    cuda: CudaCausalAttentionShape,
    layout: ScratchLayout,
    shared: &SharedRegions,
    q8act: Option<&PreparedAttentionProjections>,
    launch: CausalAttentionLaunch,
    regions: &[CudaBufferRegion],
) -> Result<(), CudaDeviceRuntimeError> {
    let scratch = &regions[shared.scratch];
    #[cfg(feature = "vllm-marlin")]
    let marlin_workspace = marlin_workspace_for_invocation(projection, stream, scratch, layout)?;
    if scratch.length_bytes() < layout.required_bytes {
        return Err(CudaDeviceRuntimeError::contract(
            "causal attention scratch is smaller than its admitted estimate",
        ));
    }
    let scratch_base = scratch.device_ptr();
    let binding = &regions[shared.binding];
    let control = scratch_pointer(binding.device_ptr(), launch.binding_offset)?;
    let page_table = control.checked_add(BINDING_CONTROL_BYTES).ok_or_else(|| {
        CudaDeviceRuntimeError::contract("causal attention page-table pointer overflows")
    })?;

    let input = regions[launch.input_region].device_ptr();
    let output = regions[launch.output_region].device_ptr();
    let normalized = scratch_pointer(scratch_base, layout.normalized)?;
    let query_raw = scratch_pointer(scratch_base, layout.query_raw)?;
    let key_raw = scratch_pointer(scratch_base, layout.key_raw)?;
    let value_raw = scratch_pointer(scratch_base, layout.value_raw)?;
    let query = scratch_pointer(scratch_base, layout.query)?;
    let context = scratch_pointer(scratch_base, layout.context)?;
    let projected = scratch_pointer(scratch_base, layout.projected)?;

    let qkv_input = if let Some(norm) = shared.input_norm {
        launch_rms_norm(
            stream,
            &functions.rms_norm,
            input,
            regions[norm].device_ptr(),
            normalized,
            launch.tokens,
            cuda.hidden_size,
            cuda.epsilon,
        )?;
        normalized
    } else if logical.mxfp8 {
        prepare_mxfp8(
            stream,
            functions,
            layout,
            scratch_base,
            input,
            normalized,
            launch.tokens_i32,
            cuda.hidden_size,
            &projection.compact()[..3],
        )?
    } else {
        input
    };
    let individual = super::super::ProjectionRows::default();
    launch_causal_qkv(
        &individual,
        stream,
        blas,
        functions,
        projection,
        shared,
        q8act,
        qkv_input,
        [query_raw, key_raw, value_raw],
        scratch,
        #[cfg(feature = "vllm-marlin")]
        marlin_workspace.as_ref(),
        layout,
        regions,
        launch.tokens_i32,
        cuda,
    )?;
    launch_prepare_with_rope(
        stream,
        &functions.prepare,
        query_raw,
        key_raw,
        value_raw,
        regions[shared.query_norm].device_ptr(),
        regions[shared.key_norm].device_ptr(),
        query,
        control,
        page_table,
        launch,
        cuda,
        i32::from(launch.path.uses_vllm_layout()),
        None,
        launch.rotary.map(|table| table.pointers(regions)),
    )?;
    launch_selected_attention(
        stream,
        functions,
        query,
        query_raw,
        control,
        page_table,
        context,
        launch,
        cuda,
        layout,
        scratch_base,
        regions,
    )?;
    if logical.output_gate {
        launch_attention_gate(
            stream,
            &functions.attention_gate,
            context,
            query_raw,
            launch.tokens,
            cuda,
        )?;
    }
    if logical.mxfp8 {
        prepare_mxfp8(
            stream,
            functions,
            layout,
            scratch_base,
            context,
            context,
            launch.tokens_i32,
            cuda.query_features,
            &projection.compact()[3..],
        )?;
    }
    launch_causal_projection(
        &individual,
        stream,
        blas,
        projection,
        &shared.output_weight,
        functions,
        context,
        if logical.qsa { output } else { projected },
        scratch,
        #[cfg(feature = "vllm-marlin")]
        marlin_workspace.as_ref(),
        layout,
        regions,
        launch.tokens_i32,
        cuda.hidden_size,
        cuda.query_features,
        "causal attention output GEMM",
        q8act.map(|plan| (plan, ProjectionRole::CausalOutput, None)),
        functions.q8act.as_ref(),
    )?;
    if logical.qsa {
        return Ok(());
    }
    let residual_branch = if logical.post_attention_norm {
        let norm_region = shared.post_attention_norm.ok_or_else(|| {
            CudaDeviceRuntimeError::contract(
                "Gemma4 causal attention lacks post-attention RMSNorm weight",
            )
        })?;
        launch_rms_norm(
            stream,
            &functions.rms_norm,
            projected,
            regions[norm_region].device_ptr(),
            normalized,
            launch.tokens,
            cuda.hidden_size,
            cuda.epsilon,
        )?;
        normalized
    } else {
        projected
    };
    let elements = launch
        .tokens
        .checked_mul(logical.hidden_size)
        .ok_or_else(|| CudaDeviceRuntimeError::contract("causal residual size overflows"))?;
    launch_residual(
        stream,
        &functions.residual_add,
        functions.residual_add_inplace.as_ref(),
        input,
        residual_branch,
        output,
        elements,
    )
}
