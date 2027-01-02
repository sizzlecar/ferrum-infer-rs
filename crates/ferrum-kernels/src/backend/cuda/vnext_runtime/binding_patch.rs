//! Validate and coalesce typed or opaque program binding patches for a submission.

use super::*;

pub(crate) struct CudaProgramBindingWrite {
    pub(super) destination_offset_bytes: u64,
    pub(super) payload: Box<[u8]>,
    pub(super) live_payload_bytes: u64,
}

impl CudaProgramBindingWrite {
    pub(crate) fn new(
        destination_offset_bytes: u64,
        payload: Box<[u8]>,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        if payload.is_empty() {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA program binding write payload is empty",
            ));
        }
        let live_payload_bytes = u64::try_from(payload.len()).map_err(|_| {
            CudaDeviceRuntimeError::contract("CUDA program binding payload exceeds u64")
        })?;
        Ok(Self {
            destination_offset_bytes,
            payload,
            live_payload_bytes,
        })
    }

    /// Only the causal provider calls this after establishing writable logical
    /// tails. The shared width is the largest complete live payload in this
    /// node, never the logical row capacity or the physical arena capacity.
    pub(crate) fn uniform_live_prefix(
        writes: &mut [Self],
        logical_row_bytes: u64,
    ) -> Result<(), CudaDeviceRuntimeError> {
        let width = crate::backend::program_binding_rows::uniform_live_prefix_width(
            writes.iter().map(|write| write.payload.len()),
            logical_row_bytes,
        )
        .map_err(CudaDeviceRuntimeError::contract)?;
        for write in writes {
            if write.payload.len() != width {
                write.payload = crate::backend::program_binding_rows::pad_live_prefix(
                    std::mem::take(&mut write.payload),
                    width,
                )
                .map_err(CudaDeviceRuntimeError::contract)?;
            }
        }
        Ok(())
    }
}

pub(super) struct CudaProgramBindingPatch {
    pub(super) binding: ProgramBindingNodeBinding,
    pub(super) destination: CudaBufferRegion,
    pub(super) writes: Vec<CudaProgramBindingWrite>,
    pub(super) retention: CudaProgramBindingRetention,
}

pub(super) struct CudaProgramBindingTransfer {
    pub(super) destination_offset_bytes: u64,
    pub(super) destination_stride_bytes: u64,
    pub(super) row_bytes: usize,
    pub(super) row_count: usize,
    pub(super) payload: Box<[u8]>,
}

pub(super) fn coalesce_program_binding_transfers(
    mut writes: Vec<CudaProgramBindingWrite>,
    arena_size_bytes: u64,
) -> Result<Vec<CudaProgramBindingTransfer>, CudaDeviceRuntimeError> {
    use binding_transfers::{coalesce_sorted_writes, BindingWrite};
    writes.sort_by_key(|write| write.destination_offset_bytes);
    let spans = writes
        .iter()
        .map(|write| {
            let length = u64::try_from(write.payload.len()).map_err(|_| {
                CudaDeviceRuntimeError::contract("CUDA program binding payload exceeds u64")
            })?;
            BindingWrite::new(write.destination_offset_bytes, length)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let layouts = coalesce_sorted_writes(&spans, arena_size_bytes)?;
    layouts
        .into_iter()
        .map(|layout| {
            let row_bytes = checked_usize(layout.row_bytes, "binding row")?;
            let packed_bytes = row_bytes
                .checked_mul(layout.row_count)
                .ok_or_else(|| CudaDeviceRuntimeError::contract("binding payload overflows"))?;
            let payload = if layout.source_write_ranges.len() == 1
                && layout.source_write_ranges[0].len() == 1
            {
                std::mem::take(&mut writes[layout.source_write_ranges[0].start].payload)
            } else {
                let mut payload = Vec::new();
                payload.try_reserve_exact(packed_bytes).map_err(|error| {
                    CudaDeviceRuntimeError::contract(format!(
                        "program binding packed payload allocation failed: {error}"
                    ))
                })?;
                for range in layout.source_write_ranges {
                    for write in &writes[range] {
                        payload.extend_from_slice(&write.payload);
                    }
                }
                payload.into_boxed_slice()
            };
            debug_assert_eq!(payload.len(), packed_bytes);
            Ok(CudaProgramBindingTransfer {
                destination_offset_bytes: layout.destination_offset_bytes,
                destination_stride_bytes: layout.destination_stride_bytes,
                row_bytes,
                row_count: layout.row_count,
                payload,
            })
        })
        .collect()
}

impl CudaDeviceCommand {
    pub(crate) fn program_binding_patch(
        operation: &'static str,
        binding: ProgramBindingNodeBinding,
        destination: CudaBufferRegion,
        writes: Vec<CudaProgramBindingWrite>,
        fence_dependencies: Vec<CudaBufferRegion>,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        let runtime_instance = destination.runtime_instance;
        validate_fence_dependencies(runtime_instance, &fence_dependencies)?;
        Self::program_binding_patch_with_retention(
            operation,
            binding,
            destination,
            writes,
            CudaProgramBindingRetention::Legacy(fence_dependencies),
        )
    }

    pub(crate) fn indexed_program_binding_patch(
        operation: &'static str,
        binding: ProgramBindingNodeBinding,
        destination: CudaBufferRegion,
        writes: Vec<CudaProgramBindingWrite>,
        owners: Arc<CudaSegmentOwnerTable>,
        ranges: Vec<CudaSegmentRange>,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        for range in &ranges {
            if owners.region(range)?.runtime_instance != destination.runtime_instance {
                return Err(CudaDeviceRuntimeError::contract(
                    "segment owner belongs to another CUDA runtime",
                ));
            }
        }
        Self::program_binding_patch_with_retention(
            operation,
            binding,
            destination,
            writes,
            CudaProgramBindingRetention::Indexed { owners, ranges },
        )
    }

    fn program_binding_patch_with_retention(
        operation: &'static str,
        binding: ProgramBindingNodeBinding,
        destination: CudaBufferRegion,
        mut writes: Vec<CudaProgramBindingWrite>,
        retention: CudaProgramBindingRetention,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        let runtime_instance = destination.runtime_instance;
        let slot = binding.slot();
        if destination.element_type != ElementType::U8
            || destination.length_bytes == 0
            || destination.length_bytes > slot.capacity_size_bytes()
            || writes.is_empty()
        {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA program binding destination differs from its compiled slot",
            ));
        }
        writes.sort_by_key(|write| write.destination_offset_bytes);
        let mut prior_end = 0_u64;
        for write in &writes {
            let payload_bytes = u64::try_from(write.payload.len()).map_err(|_| {
                CudaDeviceRuntimeError::contract("CUDA program binding payload exceeds u64")
            })?;
            let end = write
                .destination_offset_bytes
                .checked_add(payload_bytes)
                .ok_or_else(|| {
                    CudaDeviceRuntimeError::contract(
                        "CUDA program binding write range overflows u64",
                    )
                })?;
            if write.destination_offset_bytes < prior_end || end > destination.length_bytes {
                return Err(CudaDeviceRuntimeError::contract(
                    "CUDA program binding writes overlap or exceed the logical slot",
                ));
            }
            prior_end = end;
        }
        Ok(Self {
            runtime_instance,
            operation,
            batching_form: DeviceBatchingForm::Scalar,
            participant_start: 0,
            participant_count: 0,
            token_count: 0,
            compute_dispatch_count: 0,
            transfer_command_count: 0,
            executable: None,
            fence_dependencies: Vec::new(),
            binding_owner_tables: Vec::new(),
            replay_key: None,
            reusable_address_scope: None,
            replay_gap_reason: None,
            binding_program: None,
            program_binding_patch: Some(CudaProgramBindingPatch {
                binding,
                destination,
                writes,
                retention,
            }),
            reusable_execution: None,
            tensor_work: None,
            tensor_transfer: None,
            tensor_flight: None,
            execution_facts: None,
            completion_checks: Vec::new(),
        })
    }

    pub(super) fn coalesced_program_bindings(
        mut commands: Vec<Self>,
        upload_counters: Arc<ProgramBindingUploadCounters>,
        scatter: Option<(&binding_scatter::BindingScatter, &Arc<CudaStream>)>,
    ) -> Result<Vec<Self>, CudaDeviceRuntimeError> {
        if commands.is_empty() {
            return Ok(commands);
        }
        let typed_patch_count = commands
            .iter()
            .filter(|command| command.program_binding_patch.is_some())
            .count();
        if typed_patch_count == 0 {
            if commands.len() == 1 {
                return Ok(commands);
            }
            return Self::coalesced_opaque_program_bindings(commands);
        }
        if typed_patch_count != commands.len() {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA program binding prelude mixes typed and opaque patches",
            ));
        }

        let runtime_instance = commands[0].runtime_instance;
        let participant_start = commands[0].participant_start;
        let participant_count = commands[0].participant_count;
        let token_count = commands[0].token_count;
        if participant_count == 0
            || commands.iter().any(|command| {
                command.runtime_instance != runtime_instance
                    || command.participant_start != participant_start
                    || command.participant_count != participant_count
                    || command.token_count != token_count
                    || command.compute_dispatch_count != 0
                    || command.transfer_command_count == 0
                    || command.replay_key.is_some()
                    || command.reusable_address_scope.is_some()
            })
        {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA typed program bindings are not one compatible prelude",
            ));
        }

        let completion_checks = commands
            .iter_mut()
            .flat_map(|command| std::mem::take(&mut command.completion_checks))
            .collect::<Vec<_>>();
        if completion_checks.iter().any(|check| !check.deferred) {
            return Err(CudaDeviceRuntimeError::contract(
                "program-binding prelude has eager numerical checks",
            ));
        }
        let mut patches = commands
            .iter_mut()
            .map(|command| {
                command.program_binding_patch.take().ok_or_else(|| {
                    CudaDeviceRuntimeError::contract(
                        "CUDA typed program binding patch disappeared during coalescing",
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        patches.sort_by_key(|patch| patch.binding.node_index());
        let first = patches.first().expect("non-empty typed patch set");
        let layout = first.binding.layout();
        let lane_slot = first.binding.lane_slot_identity();
        let plan_hash = first.binding.plan_hash();
        if patches.len() != layout.slots().len()
            || patches.iter().zip(layout.slots()).any(|(patch, slot)| {
                patch.binding.node_index() != slot.node_index()
                    || patch.binding.plan_hash() != plan_hash
                    || patch.binding.layout().fingerprint() != layout.fingerprint()
                    || patch.binding.lane_slot_identity() != lane_slot
                    || patch.binding.slot() != slot
            })
        {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA typed program bindings do not cover one compiled layout exactly",
            ));
        }

        let layout_physical_size_bytes = layout.physical_size_bytes();
        let first_destination = first.destination.clone();
        let first_slot_offset_bytes = first.binding.slot().physical_offset_bytes();
        let arena_device_ptr = first_destination
            .device_ptr
            .checked_sub(first_slot_offset_bytes)
            .ok_or_else(|| {
                CudaDeviceRuntimeError::contract(
                    "CUDA program binding arena base pointer underflows",
                )
            })?;
        let allocation_end = first_destination
            ._allocation
            .aligned_ptr
            .checked_add(first_destination._allocation.requested_bytes)
            .ok_or_else(|| {
                CudaDeviceRuntimeError::contract("CUDA program binding allocation end overflows")
            })?;
        let arena_end = arena_device_ptr
            .checked_add(layout_physical_size_bytes)
            .ok_or_else(|| {
                CudaDeviceRuntimeError::contract("CUDA program binding arena end overflows")
            })?;
        if arena_device_ptr < first_destination._allocation.aligned_ptr
            || arena_end > allocation_end
        {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA compiled program binding arena exceeds its admitted allocation",
            ));
        }

        let mut fence_dependencies = Vec::new();
        let mut binding_owner_tables = commands
            .iter_mut()
            .flat_map(|command| std::mem::take(&mut command.binding_owner_tables))
            .collect::<Vec<_>>();
        let mut arena_writes = Vec::new();
        let mut upload_plan = DeviceProgramBindingUploadSnapshot {
            physical_arena_bytes: layout_physical_size_bytes,
            ..Default::default()
        };
        for patch in patches {
            let slot = patch.binding.slot();
            let expected_device_ptr = arena_device_ptr
                .checked_add(slot.physical_offset_bytes())
                .ok_or_else(|| {
                    CudaDeviceRuntimeError::contract("CUDA program binding slot pointer overflows")
                })?;
            if patch.destination.runtime_instance != runtime_instance
                || patch.destination.device_ptr != expected_device_ptr
                || patch.destination.element_type != ElementType::U8
                || !Arc::ptr_eq(
                    &patch.destination._allocation,
                    &first_destination._allocation,
                )
            {
                return Err(CudaDeviceRuntimeError::contract(
                    "CUDA program binding patch destination differs from its arena slot",
                ));
            }
            upload_plan.logical_arena_bytes = upload_plan
                .logical_arena_bytes
                .checked_add(patch.destination.length_bytes)
                .ok_or_else(|| {
                    CudaDeviceRuntimeError::contract("program binding logical byte count overflows")
                })?;
            for mut write in patch.writes {
                upload_plan.live_payload_bytes = upload_plan
                    .live_payload_bytes
                    .checked_add(write.live_payload_bytes)
                    .ok_or_else(|| {
                        CudaDeviceRuntimeError::contract(
                            "program binding live byte count overflows",
                        )
                    })?;
                let bytes = u64::try_from(write.payload.len()).map_err(|_| {
                    CudaDeviceRuntimeError::contract("program binding upload exceeds u64")
                })?;
                upload_plan.planned_upload_bytes = upload_plan
                    .planned_upload_bytes
                    .checked_add(bytes)
                    .ok_or_else(|| {
                        CudaDeviceRuntimeError::contract(
                            "program binding upload byte count overflows",
                        )
                    })?;
                write.destination_offset_bytes = slot
                    .physical_offset_bytes()
                    .checked_add(write.destination_offset_bytes)
                    .ok_or_else(|| {
                        CudaDeviceRuntimeError::contract(
                            "CUDA sparse program binding write offset overflows",
                        )
                    })?;
                arena_writes.push(write);
            }
            match patch.retention {
                CudaProgramBindingRetention::Legacy(regions) => fence_dependencies.extend(regions),
                CudaProgramBindingRetention::Indexed { owners, .. } => {
                    binding_owner_tables.push(owners)
                }
            }
        }

        let transfers =
            coalesce_program_binding_transfers(arena_writes, layout_physical_size_bytes)?;
        let transfer_command_count = u64::try_from(transfers.len()).map_err(|_| {
            CudaDeviceRuntimeError::contract(
                "CUDA sparse program binding transfer count exceeds u64",
            )
        })?;
        let mut regions = Vec::with_capacity(transfers.len());
        let mut transfer_shapes = Vec::with_capacity(transfers.len());
        for transfer in &transfers {
            let row_bytes_u64 = u64::try_from(transfer.row_bytes).map_err(|_| {
                CudaDeviceRuntimeError::contract("CUDA sparse program binding row size exceeds u64")
            })?;
            let trailing_rows =
                u64::try_from(transfer.row_count.saturating_sub(1)).map_err(|_| {
                    CudaDeviceRuntimeError::contract(
                        "CUDA sparse program binding row count exceeds u64",
                    )
                })?;
            let destination_span_bytes = transfer
                .destination_stride_bytes
                .checked_mul(trailing_rows)
                .and_then(|span| span.checked_add(row_bytes_u64))
                .ok_or_else(|| {
                    CudaDeviceRuntimeError::contract(
                        "CUDA sparse program binding destination span overflows",
                    )
                })?;
            let destination_end = transfer
                .destination_offset_bytes
                .checked_add(destination_span_bytes)
                .ok_or_else(|| {
                    CudaDeviceRuntimeError::contract(
                        "CUDA sparse program binding destination end overflows",
                    )
                })?;
            if destination_end > layout_physical_size_bytes {
                return Err(CudaDeviceRuntimeError::contract(
                    "CUDA sparse program binding transfer exceeds its arena",
                ));
            }
            let device_ptr = arena_device_ptr
                .checked_add(transfer.destination_offset_bytes)
                .ok_or_else(|| {
                    CudaDeviceRuntimeError::contract(
                        "CUDA sparse program binding destination pointer overflows",
                    )
                })?;
            regions.push(CudaBufferRegion {
                _allocation: Arc::clone(&first_destination._allocation),
                _core_retention: first_destination._core_retention.clone(),
                reusable_address_scope: first_destination.reusable_address_scope,
                runtime_instance,
                device_ptr,
                length_bytes: destination_span_bytes,
                element_type: ElementType::U8,
            });
            transfer_shapes.push((
                checked_usize(
                    transfer.destination_stride_bytes,
                    "CUDA sparse program binding destination stride",
                )?,
                transfer.row_bytes,
                transfer.row_count,
            ));
        }
        // Every original authority, layout, exact-allocation and range check
        // above also applies to scatter. Opaque commands never reach this path.
        let compact = match scatter {
            Some((scatter, allocation_stream)) => {
                scatter.prepare(allocation_stream, &transfers, layout_physical_size_bytes)?
            }
            None => None,
        };
        if let Some(binding_scatter::PreparedScatter { bytes, owner }) = compact {
            upload_plan.compact_scatter_preludes = 1;
            upload_plan.planned_upload_bytes = u64::try_from(bytes.len()).map_err(|_| {
                CudaDeviceRuntimeError::contract("compact program binding packet exceeds u64")
            })?;
            let executable = Arc::new(CudaCommandExecutable::static_work(
                regions,
                vec![bytes],
                Box::new(move |stream, _blas, _regions, host_storage| {
                    let mut upload_attempt = upload_counters.attempt(upload_plan);
                    let [payload] = host_storage else {
                        return Err(CudaDeviceRuntimeError::contract(
                            "compact program binding prelude requires exactly one packet",
                        ));
                    };
                    owner.upload(stream, payload)?;
                    upload_attempt.copied(payload.len() as u64, false);
                    owner.scatter(stream, arena_device_ptr)?;
                    upload_attempt.scatter_dispatched();
                    upload_attempt.succeeded();
                    Ok(())
                }),
            ));
            return Ok(vec![Self {
                runtime_instance,
                operation: "vnext_program_binding_compact_scatter_v1",
                batching_form: DeviceBatchingForm::ParticipantLoop,
                participant_start,
                participant_count,
                token_count,
                compute_dispatch_count: 1,
                transfer_command_count: 1,
                executable: Some(executable),
                fence_dependencies,
                binding_owner_tables,
                replay_key: None,
                reusable_address_scope: None,
                replay_gap_reason: None,
                binding_program: None,
                program_binding_patch: None,
                reusable_execution: None,
                tensor_work: None,
                tensor_transfer: None,
                tensor_flight: None,
                execution_facts: None,
                completion_checks,
            }]);
        }
        if scatter.is_some() {
            upload_plan.compact_scatter_sparse_fallback_preludes = 1;
        }
        let host_storage = transfers
            .into_iter()
            .map(|transfer| transfer.payload)
            .collect();
        let executable = Arc::new(CudaCommandExecutable::static_work(
            regions,
            host_storage,
            Box::new(move |stream, _blas, regions, host_storage| {
                let mut upload_attempt = upload_counters.attempt(upload_plan);
                if regions.len() != host_storage.len() || regions.len() != transfer_shapes.len() {
                    return Err(CudaDeviceRuntimeError::contract(
                        "CUDA sparse program binding transfer storage differs from its shape",
                    ));
                }
                for ((region, payload), &(destination_pitch, row_bytes, row_count)) in
                    regions.iter().zip(host_storage).zip(&transfer_shapes)
                {
                    if row_count == 1 {
                        unsafe {
                            cudarc::driver::result::memcpy_htod_async(
                                region.device_ptr,
                                payload.as_ref(),
                                stream.cu_stream(),
                            )
                        }
                        .map_err(|error| {
                            CudaDeviceRuntimeError::driver("sparse program binding upload", error)
                        })?;
                        upload_attempt.copied(payload.len() as u64, false);
                        continue;
                    }
                    let copy = cudarc::driver::sys::CUDA_MEMCPY2D {
                        srcXInBytes: 0,
                        srcY: 0,
                        srcMemoryType: cudarc::driver::sys::CUmemorytype::CU_MEMORYTYPE_HOST,
                        srcHost: payload.as_ptr().cast(),
                        srcDevice: 0,
                        srcArray: std::ptr::null_mut(),
                        srcPitch: row_bytes,
                        dstXInBytes: 0,
                        dstY: 0,
                        dstMemoryType: cudarc::driver::sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
                        dstHost: std::ptr::null_mut(),
                        dstDevice: region.device_ptr,
                        dstArray: std::ptr::null_mut(),
                        dstPitch: destination_pitch,
                        WidthInBytes: row_bytes,
                        Height: row_count,
                    };
                    unsafe { cudarc::driver::sys::cuMemcpy2DAsync_v2(&copy, stream.cu_stream()) }
                        .result()
                        .map_err(|error| {
                            CudaDeviceRuntimeError::driver(
                                "strided sparse program binding upload",
                                error,
                            )
                        })?;
                    upload_attempt.copied(payload.len() as u64, true);
                }
                upload_attempt.succeeded();
                Ok(())
            }),
        ));
        Ok(vec![Self {
            runtime_instance,
            operation: "vnext_program_binding_prelude",
            batching_form: DeviceBatchingForm::ParticipantLoop,
            participant_start,
            participant_count,
            token_count,
            compute_dispatch_count: 0,
            transfer_command_count,
            executable: Some(executable),
            fence_dependencies,
            binding_owner_tables,
            replay_key: None,
            reusable_address_scope: None,
            replay_gap_reason: None,
            binding_program: None,
            program_binding_patch: None,
            reusable_execution: None,
            tensor_work: None,
            tensor_transfer: None,
            tensor_flight: None,
            execution_facts: None,
            completion_checks,
        }])
    }

    fn coalesced_opaque_program_bindings(
        mut commands: Vec<Self>,
    ) -> Result<Vec<Self>, CudaDeviceRuntimeError> {
        let runtime_instance = commands[0].runtime_instance;
        let participant_start = commands[0].participant_start;
        let participant_count = commands[0].participant_count;
        let token_count = commands[0].token_count;
        if participant_count == 0
            || commands.iter().any(|command| {
                command.runtime_instance != runtime_instance
                    || command.participant_start != participant_start
                    || command.participant_count != participant_count
                    || command.token_count != token_count
                    || command.compute_dispatch_count != 0
                    || command.transfer_command_count == 0
                    || command.replay_key.is_some()
                    || command.reusable_address_scope.is_some()
                    || !command.completion_checks.is_empty()
            })
        {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA program bindings are not one compatible eager prelude",
            ));
        }
        let transfer_command_count = commands.iter().try_fold(0_u64, |total, command| {
            total
                .checked_add(command.transfer_command_count)
                .ok_or_else(|| {
                    CudaDeviceRuntimeError::contract(
                        "CUDA program binding transfer count overflows u64",
                    )
                })
        })?;
        let binding_owner_tables = commands
            .iter_mut()
            .flat_map(|command| std::mem::take(&mut command.binding_owner_tables))
            .collect();
        let executable = Arc::new(CudaCommandExecutable::static_work(
            Vec::new(),
            Vec::new(),
            Box::new(move |stream, blas, _regions, _host_storage| {
                commands
                    .iter()
                    .try_for_each(|command| command.enqueue(stream, blas).map(|_| ()))
            }),
        ));
        Ok(vec![Self {
            runtime_instance,
            operation: "vnext_program_binding_prelude",
            batching_form: DeviceBatchingForm::ParticipantLoop,
            participant_start,
            participant_count,
            token_count,
            compute_dispatch_count: 0,
            transfer_command_count,
            executable: Some(executable),
            fence_dependencies: Vec::new(),
            binding_owner_tables,
            replay_key: None,
            reusable_address_scope: None,
            replay_gap_reason: None,
            binding_program: None,
            program_binding_patch: None,
            reusable_execution: None,
            tensor_work: None,
            tensor_transfer: None,
            tensor_flight: None,
            execution_facts: None,
            completion_checks: Vec::new(),
        }])
    }
}
