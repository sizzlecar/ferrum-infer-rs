//! Validate page ownership and encode live KV and scale addresses for device bindings.

use super::*;

#[derive(Debug, Clone, Copy)]
pub(super) struct CausalAttentionBinding {
    pub(super) first_page_region: usize,
    pub(super) page_count: usize,
    pub(super) payload_page_count: usize,
    pub(super) payload_element_type: ElementType,
    pub(super) host_binding: usize,
    pub(super) binding_offset: u64,
}

// This provider owns the logical row tail. Preserve all actual control words
// and addresses, including any scale addresses, and equalize only the complete
// live prefix across this node's current participants. No stride, slot gap or
// physical capacity is changed; consumers still read their actual counts.
pub(super) fn prepare_causal_program_binding_writes(
    strategy: ProgramBindingUploadStrategy,
    writes: &mut [super::super::CudaProgramBindingWrite],
    logical_row_bytes: u64,
) -> Result<(), String> {
    match strategy {
        ProgramBindingUploadStrategy::Sparse | ProgramBindingUploadStrategy::CompactScatter => {
            Ok(())
        }
        ProgramBindingUploadStrategy::UniformLivePrefix => {
            super::super::CudaProgramBindingWrite::uniform_live_prefix(writes, logical_row_bytes)
                .map_err(|error| error.to_string())
        }
    }
}

pub(super) fn encode_reusable_attention_bindings(
    invocation: BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    semantics: CausalAttentionSemantics,
    precision: CausalPrecision,
    grouping: CausalDecodeAttentionGrouping,
    execution_context_limit: Option<usize>,
    qsa_prefill: bool,
    program_binding_upload_strategy: ProgramBindingUploadStrategy,
    operation_id: &str,
) -> Result<EncodedReusableExecutionBindings<CudaDeviceCommand>, String> {
    if invocation.participants().is_empty() || invocation.operation().id.as_str() != operation_id {
        return Err("CUDA causal attention received another or empty operation".to_owned());
    }
    let program_binding = invocation.program_binding().cloned().ok_or_else(|| {
        "CUDA causal direct execution requires a compiled program binding".to_owned()
    })?;
    let shape = CausalAttentionShape::from_attributes_for_execution(
        invocation.participants()[0].attributes(),
        semantics,
        grouping,
        execution_context_limit,
        qsa_prefill,
    )?;
    let total_tokens = invocation.work_shape().immediate_tokens();
    let participant_count = u32::try_from(invocation.participants().len())
        .map_err(|_| "CUDA causal attention participant count exceeds u32".to_owned())?;
    let binding_layout = BindingLayout::new(shape, invocation.participants().len())?;
    let token_ranges = invocation.participant_token_ranges();
    if token_ranges.len() != invocation.participants().len() {
        return Err("CUDA causal attention participant ranges are incomplete".to_owned());
    }
    let destination =
        super::super::shared_binding_region(&invocation, binding_layout.required_bytes)?;
    let kv_layout = shape.kv_layout()?;
    let maximum_pages = shape.maximum_pages()?;
    let maximum_table_entries = shape.table_entries(shape.maximum_context_tokens)?;
    let mut writes = Vec::with_capacity(invocation.participants().len());
    let mut fence_dependencies = Vec::new();

    // Static weights, scratch, kernel selection, and replay topology are
    // sealed into the exact program identity. Only the current KV page table
    // and sequence frontier belong on this hot path.
    for (participant_index, (participant, token_range)) in invocation
        .participants()
        .iter()
        .zip(token_ranges)
        .enumerate()
    {
        let tokens = token_range.immediate_tokens();
        let source = token_range.source_token_range();
        let packed_range = token_range.immediate_token_range();
        if source.end > token_range.full_input_tokens()
            || token_range.full_input_tokens() > shape.maximum_context_tokens
        {
            return Err("causal attention token range exceeds its admitted context".to_owned());
        }
        let state = binding(
            participant.bindings(),
            ResolvedValueRole::Input,
            semantics.kv_port(),
        )?;
        let pages = paged_state_regions(
            participant,
            state,
            shape.physical_state_bytes_for_source_frontier(
                source.end,
                token_range.full_input_tokens(),
            )?,
            shape.kv_element_type_for(precision),
        )?;
        let scale_pages = scale_state_regions(participant, shape, source.end)?;
        let page_count = u64::try_from(pages.len())
            .map_err(|_| "causal attention page count exceeds u64".to_owned())?;
        if page_count > maximum_pages {
            return Err("causal attention page table exceeds its admitted maximum".to_owned());
        }
        let table_entries = shape.table_entries(source.end)?;
        if table_entries > maximum_table_entries {
            return Err("causal attention address table exceeds its admitted maximum".to_owned());
        }
        let payload = binding_payload(
            kv_layout,
            checked_i32(table_entries, "causal attention address-table entry count")?,
            checked_i32(source.start, "causal attention source position")?,
            checked_i32(tokens, "causal attention participant token count")?,
            checked_i32(source.end, "causal attention sequence token count")?,
            checked_i32(packed_range.start, "causal attention packed token start")?,
            &pages,
            &scale_pages,
        )?;
        writes.push(
            super::super::CudaProgramBindingWrite::new(
                binding_layout.binding_offset(participant_index)?,
                payload,
            )
            .map_err(|error| error.to_string())?,
        );
        fence_dependencies.extend(pages);
        fence_dependencies.extend(scale_pages);
    }

    prepare_causal_program_binding_writes(
        program_binding_upload_strategy,
        &mut writes,
        binding_layout.slot_bytes,
    )?;
    let numerical_status = shape.int8_kv.then(|| {
        (
            destination.clone(),
            (0..invocation.participants().len())
                .map(|index| {
                    binding_layout
                        .binding_offset(index)
                        .map(|offset| offset + BINDING_NUMERICAL_STATUS_OFFSET)
                })
                .collect::<Result<Vec<_>, _>>(),
        )
    });
    let binding_command = CudaDeviceCommand::program_binding_patch(
        "vnext_causal_paged_attention_bindings",
        program_binding,
        destination,
        writes,
        fence_dependencies,
    )
    .and_then(|command| {
        if let Some((source, offsets)) = numerical_status {
            return command.with_numerical_status(
                source,
                offsets.map_err(CudaDeviceRuntimeError::contract)?,
                INT8_NUMERICAL_FAILURE_MASK,
                true,
            );
        }
        Ok(command)
    })
    .and_then(|command| {
        command.with_work_attribution(
            DeviceBatchingForm::ParticipantLoop,
            participant_count,
            total_tokens,
            0,
            u64::from(participant_count),
        )
    })
    .map_err(|error| error.to_string())?;
    Ok(EncodedReusableExecutionBindings::empty().with_program_binding(binding_command))
}

pub(super) fn enqueue_bindings(
    stream: &CudaStream,
    layout: BindingLayout,
    bindings: &[CausalAttentionBinding],
    regions: &[CudaBufferRegion],
    host_storage: &[Box<[u8]>],
) -> Result<(), CudaDeviceRuntimeError> {
    let binding_workspace = &regions[0];
    if binding_workspace.length_bytes() < layout.required_bytes {
        return Err(CudaDeviceRuntimeError::contract(
            "causal attention binding workspace is smaller than its admitted estimate",
        ));
    }
    for binding in bindings {
        let page_region_end = binding
            .first_page_region
            .checked_add(binding.page_count)
            .ok_or_else(|| {
                CudaDeviceRuntimeError::contract("causal attention page region range overflows")
            })?;
        if regions
            .get(binding.first_page_region..page_region_end)
            .is_none_or(|pages| {
                pages.iter().enumerate().any(|(index, page)| {
                    page.length_bytes() != VNEXT_KV_PAGE_BYTES
                        || page.element_type()
                            != if index < binding.payload_page_count {
                                binding.payload_element_type
                            } else {
                                ElementType::F32
                            }
                })
            })
        {
            return Err(CudaDeviceRuntimeError::contract(
                "causal attention page regions changed after encoding",
            ));
        }
        let payload = host_storage.get(binding.host_binding).ok_or_else(|| {
            CudaDeviceRuntimeError::contract("causal attention binding payload is missing")
        })?;
        if payload.len() as u64 > layout.slot_bytes {
            return Err(CudaDeviceRuntimeError::contract(
                "causal attention binding payload exceeds its admitted slot",
            ));
        }
        let destination = scratch_pointer(binding_workspace.device_ptr(), binding.binding_offset)?;
        unsafe {
            cudarc::driver::result::memcpy_htod_async(
                destination,
                payload.as_ref(),
                stream.cu_stream(),
            )
        }
        .map_err(|error| {
            CudaDeviceRuntimeError::driver("causal attention binding upload", error)
        })?;
    }
    Ok(())
}

// Core constructs Sequence views from this participant's exact current backing
// snapshot after checking sequence/frame/session authority. Distinct admitted
// session slots own disjoint live claims, including when ranges share a buffer.
// Request/Step lifetimes do not establish this cross-participant independence.
pub(super) fn state_is_sequence_owned(
    participant: &OperationInvocation<'_, CudaDeviceBuffer>,
    state: &ResolvedValueBinding,
) -> bool {
    let [component] = state.storage().components() else {
        return false;
    };
    participant.views().iter().any(|view| {
        view.resource_id() == component.resource_id()
            && view.allocation_lifetime() == AllocationLifetime::Sequence
    })
}

pub(super) fn paged_state_regions(
    participant: &OperationInvocation<'_, CudaDeviceBuffer>,
    state: &ResolvedValueBinding,
    expected_physical_bytes: u64,
    element_type: ElementType,
) -> Result<Vec<CudaBufferRegion>, String> {
    let [component] = state.storage().components() else {
        return Err("causal attention state requires one logical storage component".to_owned());
    };
    let view = participant
        .views()
        .iter()
        .find(|view| view.resource_id() == component.resource_id())
        .ok_or_else(|| "causal attention state has no resource view".to_owned())?;
    if component.offset_bytes() != 0
        || component.element_type() != element_type
        || view.descriptor().element_type != element_type
        || view.storage_kind() != OperationBufferStorageKind::DynamicPaged
        || view.descriptor().size_bytes != expected_physical_bytes
        || expected_physical_bytes == 0
        || expected_physical_bytes % VNEXT_KV_PAGE_BYTES != 0
    {
        return Err("causal attention state is not its admitted fixed-block paged view".to_owned());
    }
    let translated = view
        .translate(0, expected_physical_bytes)
        .map_err(|error| error.to_string())?;
    let page_capacity = usize::try_from(expected_physical_bytes / VNEXT_KV_PAGE_BYTES)
        .map_err(|_| "causal attention page capacity exceeds usize".to_owned())?;
    let mut pages = Vec::with_capacity(page_capacity);
    let mut next_logical = 0_u64;
    for physical in translated.iter() {
        if physical.logical_offset_bytes() != next_logical
            || physical.length_bytes() == 0
            || physical.length_bytes() % VNEXT_KV_PAGE_BYTES != 0
        {
            return Err("causal attention paged translation lost block geometry".to_owned());
        }
        let (buffer, range, retention) = physical.buffer_and_physical_range();
        let mut offset = 0_u64;
        while offset < physical.length_bytes() {
            let start = range
                .start
                .checked_add(offset)
                .ok_or_else(|| "causal attention page offset overflows".to_owned())?;
            let end = start
                .checked_add(VNEXT_KV_PAGE_BYTES)
                .ok_or_else(|| "causal attention page range overflows".to_owned())?;
            let page = buffer
                .retained_region(start..end, retention.clone())
                .map_err(|error| error.to_string())?;
            if page.length_bytes() != VNEXT_KV_PAGE_BYTES || page.element_type() != element_type {
                return Err("causal attention physical page differs from its contract".to_owned());
            }
            pages.push(page);
            offset += VNEXT_KV_PAGE_BYTES;
        }
        next_logical = next_logical
            .checked_add(physical.length_bytes())
            .ok_or_else(|| "causal attention logical page coverage overflows".to_owned())?;
    }
    if next_logical != expected_physical_bytes || pages.is_empty() {
        return Err("causal attention pages do not cover the admitted state".to_owned());
    }
    Ok(pages)
}

pub(super) fn scale_state_regions(
    participant: &OperationInvocation<'_, CudaDeviceBuffer>,
    shape: CausalAttentionShape,
    tokens: u64,
) -> Result<Vec<CudaBufferRegion>, String> {
    if !shape.int8_kv {
        return Ok(Vec::new());
    }
    paged_state_regions(
        participant,
        binding(participant.bindings(), ResolvedValueRole::Input, 9)?,
        shape.scale_state_bytes(tokens)?,
        ElementType::F32,
    )
}

pub(super) fn binding_payload(
    layout: CausalKvLayout,
    table_entries: i32,
    position_start: i32,
    active_tokens: i32,
    sequence_tokens: i32,
    packed_token_start: i32,
    pages: &[CudaBufferRegion],
    scale_pages: &[CudaBufferRegion],
) -> Result<Box<[u8]>, String> {
    let page_addresses = pages
        .iter()
        .map(CudaBufferRegion::device_ptr)
        .collect::<Vec<_>>();
    let mut addresses = binding_addresses(layout, table_entries, &page_addresses)?;
    addresses.extend(scale_pages.iter().map(CudaBufferRegion::device_ptr));
    let mut payload = Vec::with_capacity(
        BINDING_CONTROL_BYTES as usize + addresses.len() * std::mem::size_of::<u64>(),
    );
    for value in [
        table_entries,
        position_start,
        active_tokens,
        sequence_tokens,
        packed_token_start,
        0,
    ] {
        payload.extend_from_slice(&value.to_ne_bytes());
    }
    for address in addresses {
        payload.extend_from_slice(&address.to_ne_bytes());
    }
    Ok(payload.into_boxed_slice())
}

pub(super) fn binding_addresses(
    layout: CausalKvLayout,
    table_entries: i32,
    page_addresses: &[u64],
) -> Result<Vec<u64>, String> {
    let table_entries_usize = usize::try_from(table_entries)
        .map_err(|_| "causal attention address-table count is negative".to_owned())?;
    let mut addresses = Vec::with_capacity(table_entries_usize);
    visit_binding_addresses(
        layout,
        table_entries,
        page_addresses.len(),
        |index| {
            page_addresses.get(index).copied().ok_or_else(|| {
                "causal attention vLLM address table exceeds retained pages".to_owned()
            })
        },
        |address| addresses.push(address),
    )?;
    Ok(addresses)
}

pub(super) fn visit_binding_addresses(
    layout: CausalKvLayout,
    table_entries: i32,
    page_count: usize,
    mut page_address: impl FnMut(usize) -> Result<u64, String>,
    mut emit: impl FnMut(u64),
) -> Result<(), String> {
    let table_entries_usize = usize::try_from(table_entries)
        .map_err(|_| "causal attention address-table count is negative".to_owned())?;
    match layout {
        CausalKvLayout::TokenMajorPages => {
            if table_entries_usize != page_count {
                return Err(
                    "token-major causal attention table does not match its retained pages"
                        .to_owned(),
                );
            }
            for index in 0..page_count {
                emit(page_address(index)?);
            }
        }
        CausalKvLayout::VllmBlocks16 {
            combined_block_bytes,
            blocks_per_page,
        } => {
            let blocks_per_page = usize::try_from(blocks_per_page)
                .map_err(|_| "causal attention blocks per page exceed usize".to_owned())?;
            if blocks_per_page == 0
                || combined_block_bytes == 0
                || combined_block_bytes > VNEXT_KV_PAGE_BYTES
            {
                return Err("causal attention vLLM block geometry is invalid".to_owned());
            }
            for logical_block in 0..table_entries_usize {
                let page_index = logical_block / blocks_per_page;
                if page_index >= page_count {
                    return Err(
                        "causal attention vLLM address table exceeds retained pages".to_owned()
                    );
                }
                let page = page_address(page_index)?;
                let offset = u64::try_from(logical_block % blocks_per_page)
                    .ok()
                    .and_then(|block| block.checked_mul(combined_block_bytes))
                    .filter(|offset| {
                        offset
                            .checked_add(combined_block_bytes)
                            .is_some_and(|end| end <= VNEXT_KV_PAGE_BYTES)
                    })
                    .ok_or_else(|| "causal attention vLLM block offset overflows".to_owned())?;
                emit(
                    page.checked_add(offset).ok_or_else(|| {
                        "causal attention vLLM block address overflows".to_owned()
                    })?,
                );
            }
        }
    }
    Ok(())
}
