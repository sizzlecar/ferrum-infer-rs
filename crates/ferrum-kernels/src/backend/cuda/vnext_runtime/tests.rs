use super::*;
#[cfg(feature = "vllm-marlin")]
use crate::marlin_repack::repack_gptq_to_marlin;
#[cfg(feature = "vllm-marlin")]
use crate::mxfp4_marlin_materializer::{
    prepare_mxfp4_expert_scales_for_marlin, transpose_mxfp4_expert_blocks_to_gptq_words,
};
#[cfg(feature = "vllm-marlin")]
use cudarc::driver::DevicePtrMut;
use ferrum_runtime::DeviceCommandPhase;

#[test]
#[ignore = "requires an actual CUDA device"]
fn numerical_status_snapshot_survives_eager_scratch_reuse_and_keeps_stream_usable() {
    let runtime = CudaDeviceRuntime::new(
        crate::backend::cuda::vnext_ops::cuda_vnext_runtime_config(
            0,
            DeviceId::new("device.test.numerical-status").unwrap(),
            AttentionExecutionPolicy::Portable,
        )
        .unwrap(),
    )
    .unwrap();
    let stream = runtime.create_stream().unwrap();
    let base = stream.stream.alloc_zeros::<u8>(4).unwrap();
    let pointer = base.device_ptr(&stream.stream).0;
    let region = CudaBufferRegion {
        _allocation: Arc::new(CudaAllocation {
            _base: Some(base),
            idle_allocation_return: None,
            aligned_ptr: pointer,
            requested_bytes: 4,
            _tensor_owner: None,
        }),
        _core_retention: None,
        reusable_address_scope: None,
        runtime_instance: runtime.runtime_instance,
        device_ptr: pointer,
        length_bytes: 4,
        element_type: ElementType::U8,
    };
    for should_fail in [true, false] {
        let command = CudaDeviceCommand::operation(
            "test.numerical_status",
            vec![region.clone()],
            move |stream, regions| {
                unsafe {
                    cudarc::driver::result::memset_d8_async(
                        regions[0].device_ptr,
                        if should_fail { 0xff } else { 0 },
                        4,
                        stream.cu_stream(),
                    )
                }
                .map_err(|error| CudaDeviceRuntimeError::driver("test status write", error))
            },
        )
        .unwrap()
        .with_numerical_status(region.clone(), vec![0], 1 << 31, false)
        .unwrap();
        stream.state.begin_submission().unwrap();
        stream.enqueue_command(&command).unwrap();
        // A following operation overwrites the entire scratch word. Its
        // value must not erase the earlier operation's failure snapshot.
        unsafe {
            cudarc::driver::result::memset_d8_async(pointer, 0, 4, stream.stream.cu_stream())
        }
        .unwrap();
        let event = stream.stream.record_event(None).unwrap();
        stream.state.submission_recorded().unwrap();
        let fence = CudaDeviceFence {
            event,
            timing: CudaFenceTiming::NotRequested,
            command_timing: CudaFenceCommandTiming::NotRequested,
            attribution: None,
            execution_facts: None,
            stream_state: stream.state.clone(),
            terminal_accounted: AtomicBool::new(false),
            _stream: stream.stream.clone(),
            _blas: stream.blas.clone(),
            _commands: vec![command],
        };
        fence.event.synchronize().unwrap();
        assert_eq!(fence.numerical_terminal().is_succeeded(), !should_fail);
        assert!(matches!(
            runtime.query_fence(&fence),
            FenceQuery::Terminal(_)
        ));
        assert!(!stream.state.failed.load(Ordering::Acquire));
    }
}

fn program_binding_write(offset: u64, payload: Vec<u8>) -> CudaProgramBindingWrite {
    CudaProgramBindingWrite::new(offset, payload.into_boxed_slice()).unwrap()
}

#[test]
fn uniform_live_prefixes_coalesce_without_rewriting_capacity_or_slot_gaps() {
    // Two active causal rows plus a dense GDN slot, with an unused-capacity
    // gap before that slot. The gap is not part of either upload strategy.
    let sparse = vec![
        program_binding_write(16, vec![1; 32]),
        program_binding_write(80, vec![2; 40]),
        program_binding_write(192, vec![3; 16]),
    ];
    let mut complete = vec![
        program_binding_write(16, vec![1; 32]),
        program_binding_write(80, vec![2; 40]),
    ];
    CudaProgramBindingWrite::uniform_live_prefix(&mut complete, 64).unwrap();
    complete.push(program_binding_write(192, vec![3; 16]));
    assert_eq!(
        complete
            .iter()
            .map(|write| write.live_payload_bytes)
            .sum::<u64>(),
        88
    );
    let sparse = coalesce_program_binding_transfers(sparse, 256).unwrap();
    let complete = coalesce_program_binding_transfers(complete, 256).unwrap();
    assert_eq!(sparse.len(), 3);
    assert_eq!(complete.len(), 2);
    assert_eq!(complete[0].destination_offset_bytes, 16);
    assert_eq!(complete[0].row_count, 2);
    assert_eq!(complete[0].row_bytes, 40);
    assert_eq!(complete[0].payload.len(), 80);
    let mut actual = vec![0xa5; 256];
    for transfer in complete {
        for row in 0..transfer.row_count {
            let offset = usize::try_from(transfer.destination_offset_bytes).unwrap()
                + row * usize::try_from(transfer.destination_stride_bytes).unwrap();
            actual[offset..offset + transfer.row_bytes].copy_from_slice(
                &transfer.payload[row * transfer.row_bytes..(row + 1) * transfer.row_bytes],
            );
        }
    }
    assert!(actual[..16].iter().all(|&byte| byte == 0xa5));
    assert_eq!(&actual[16..48], &[1; 32]);
    assert!(actual[48..56].iter().all(|&byte| byte == 0));
    assert!(actual[56..80].iter().all(|&byte| byte == 0xa5));
    assert_eq!(&actual[80..120], &[2; 40]);
    assert!(actual[120..192].iter().all(|&byte| byte == 0xa5));
    assert_eq!(&actual[192..208], &[3; 16]);
    assert!(actual[208..].iter().all(|&byte| byte == 0xa5));
}

#[test]
#[ignore = "requires an sm89 CUDA host and the vLLM Marlin repack artifact"]
#[cfg(feature = "vllm-marlin")]
fn gpt_oss_mxfp4_runtime_materializer_two_expert_padding_matches_cpu_layout() {
    const EXPERTS: usize = 2;
    const N: usize = 2880;
    const LOGICAL_K: usize = 2880;
    const PHYSICAL_K: usize = 2944;

    let logical_packed = N * LOGICAL_K / 2;
    let physical_packed = N * PHYSICAL_K / 2;
    let logical_scales = N * LOGICAL_K / 32;
    let physical_scales = N * PHYSICAL_K / 32;
    let blocks = (0..EXPERTS * logical_packed)
        .map(|index| ((index * 13 + index / logical_packed * 97) & 0xff) as u8)
        .collect::<Vec<_>>();
    let scales = (0..EXPERTS * logical_scales)
        .map(|index| 119 + ((index * 3 + index / logical_scales * 11) % 17) as u8)
        .collect::<Vec<_>>();

    let context = CudaContext::new(0).unwrap();
    let stream = context.default_stream();
    let functions = Mxfp4MarlinPrepareFunctions::load(&context).unwrap();
    let mut packed_device: CudaSlice<u8> = stream.alloc_zeros(EXPERTS * physical_packed).unwrap();
    let mut scales_device: CudaSlice<u8> = stream.alloc_zeros(EXPERTS * physical_scales).unwrap();
    let mut scratch_device: CudaSlice<u8> = stream.alloc_zeros(physical_packed).unwrap();
    let n = N as i32;
    let logical_k = LOGICAL_K as i32;
    let physical_k = PHYSICAL_K as i32;
    {
        let (packed, _packed_guard) = packed_device.device_ptr_mut(&stream);
        let (prepared_scales, _scales_guard) = scales_device.device_ptr_mut(&stream);
        let (scratch, _scratch_guard) = scratch_device.device_ptr_mut(&stream);
        for expert in 0..EXPERTS {
            let expert_packed = packed + (expert * physical_packed) as u64;
            let expert_scales = prepared_scales + (expert * physical_scales) as u64;
            unsafe {
                cudarc::driver::result::memcpy_htod_async(
                    expert_packed,
                    &blocks[expert * logical_packed..(expert + 1) * logical_packed],
                    stream.cu_stream(),
                )
            }
            .unwrap();
            let mut transpose = stream.launch_builder(&functions.blocks_to_gptq_words);
            transpose.arg(&expert_packed);
            transpose.arg(&scratch);
            transpose.arg(&n);
            transpose.arg(&logical_k);
            transpose.arg(&physical_k);
            unsafe {
                transpose.launch(LaunchConfig {
                    grid_dim: (((physical_packed / 4) as u32).div_ceil(256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .unwrap();
            unsafe {
                crate::backend::cuda::vllm_marlin::vllm_gptq_marlin_repack_raw(
                    &stream,
                    scratch,
                    expert_packed,
                    physical_k,
                    n,
                )
            }
            .unwrap();
            unsafe {
                cudarc::driver::result::memcpy_htod_async(
                    scratch,
                    &scales[expert * logical_scales..(expert + 1) * logical_scales],
                    stream.cu_stream(),
                )
            }
            .unwrap();
            let mut prepare = stream.launch_builder(&functions.scales_to_marlin);
            prepare.arg(&scratch);
            prepare.arg(&expert_scales);
            prepare.arg(&n);
            prepare.arg(&logical_k);
            prepare.arg(&physical_k);
            unsafe {
                prepare.launch(LaunchConfig {
                    grid_dim: ((physical_scales as u32).div_ceil(256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .unwrap();
        }
        stream.synchronize().unwrap();
    }

    let actual_packed = stream.clone_dtoh(&packed_device).unwrap();
    let actual_scales = stream.clone_dtoh(&scales_device).unwrap();
    for expert in 0..EXPERTS {
        let mut padded_blocks = vec![0_u8; physical_packed];
        let mut padded_scales = vec![0_u8; physical_scales];
        for row in 0..N {
            padded_blocks[row * PHYSICAL_K / 2..row * PHYSICAL_K / 2 + LOGICAL_K / 2]
                .copy_from_slice(
                    &blocks[expert * logical_packed + row * LOGICAL_K / 2
                        ..expert * logical_packed + (row + 1) * LOGICAL_K / 2],
                );
            padded_scales[row * PHYSICAL_K / 32..row * PHYSICAL_K / 32 + LOGICAL_K / 32]
                .copy_from_slice(
                    &scales[expert * logical_scales + row * LOGICAL_K / 32
                        ..expert * logical_scales + (row + 1) * LOGICAL_K / 32],
                );
        }
        let words =
            transpose_mxfp4_expert_blocks_to_gptq_words(&padded_blocks, N, PHYSICAL_K).unwrap();
        let expected_packed = repack_gptq_to_marlin(&words, PHYSICAL_K, N)
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect::<Vec<_>>();
        let expected_scales =
            prepare_mxfp4_expert_scales_for_marlin(&padded_scales, N, PHYSICAL_K).unwrap();
        assert_eq!(
            &actual_packed[expert * physical_packed..(expert + 1) * physical_packed],
            expected_packed.as_slice()
        );
        assert_eq!(
            &actual_scales[expert * physical_scales..(expert + 1) * physical_scales],
            expected_scales.as_slice()
        );
    }
}

#[test]
fn sparse_program_binding_transfers_preserve_live_bytes_and_destination_offsets() {
    let transfers = coalesce_program_binding_transfers(
        vec![
            program_binding_write(16, vec![9, 10]),
            program_binding_write(2, vec![3]),
            program_binding_write(0, vec![1, 2]),
        ],
        32,
    )
    .unwrap();

    assert_eq!(transfers.len(), 2);
    assert_eq!(transfers[0].destination_offset_bytes, 0);
    assert_eq!(transfers[0].destination_stride_bytes, 3);
    assert_eq!(transfers[0].row_bytes, 3);
    assert_eq!(transfers[0].row_count, 1);
    assert_eq!(transfers[0].payload.as_ref(), &[1, 2, 3]);
    assert_eq!(transfers[1].destination_offset_bytes, 16);
    assert_eq!(transfers[1].payload.as_ref(), &[9, 10]);
    assert_eq!(
        transfers
            .iter()
            .map(|transfer| transfer.payload.len())
            .sum::<usize>(),
        5,
        "sparse planning must not materialize the unwritten arena gap",
    );
}

#[test]
fn sparse_program_binding_transfers_reject_overlap_and_arena_overflow() {
    let overlap = coalesce_program_binding_transfers(
        vec![
            program_binding_write(0, vec![1, 2, 3, 4]),
            program_binding_write(3, vec![5, 6]),
        ],
        8,
    );
    assert!(matches!(overlap, Err(CudaDeviceRuntimeError::Contract(_))));

    let overflow =
        coalesce_program_binding_transfers(vec![program_binding_write(7, vec![1, 2])], 8);
    assert!(matches!(overflow, Err(CudaDeviceRuntimeError::Contract(_))));
}

#[test]
fn sparse_program_binding_transfers_pack_thirty_two_fixed_stride_rows() {
    let row_bytes = 80_usize;
    let stride = 131_088_u64;
    let writes = (0_u8..32)
        .map(|row| program_binding_write(128 + u64::from(row) * stride, vec![row; row_bytes]))
        .collect();
    let transfers = coalesce_program_binding_transfers(writes, 5_000_000).unwrap();

    assert_eq!(transfers.len(), 1);
    let transfer = &transfers[0];
    assert_eq!(transfer.destination_offset_bytes, 128);
    assert_eq!(transfer.destination_stride_bytes, stride);
    assert_eq!(transfer.row_bytes, row_bytes);
    assert_eq!(transfer.row_count, 32);
    assert_eq!(transfer.payload.len(), 32 * row_bytes);
    for row in 0_u8..32 {
        let start = usize::from(row) * row_bytes;
        assert!(transfer.payload[start..start + row_bytes]
            .iter()
            .all(|byte| *byte == row));
    }
}

#[test]
fn sparse_program_binding_transfers_split_when_row_length_changes() {
    let transfers = coalesce_program_binding_transfers(
        vec![
            program_binding_write(0, vec![1; 8]),
            program_binding_write(64, vec![2; 8]),
            program_binding_write(128, vec![3; 16]),
            program_binding_write(256, vec![4; 16]),
            program_binding_write(384, vec![5; 8]),
        ],
        512,
    )
    .unwrap();

    assert_eq!(transfers.len(), 3);
    assert_eq!(
        transfers
            .iter()
            .map(|transfer| (transfer.row_bytes, transfer.row_count))
            .collect::<Vec<_>>(),
        vec![(8, 2), (16, 2), (8, 1)],
    );
    assert_eq!(
        transfers
            .iter()
            .map(|transfer| transfer.destination_stride_bytes)
            .collect::<Vec<_>>(),
        vec![64, 128, 8],
    );
}

#[test]
fn sparse_program_binding_transfers_join_interleaved_equal_width_rows() {
    let transfers = coalesce_program_binding_transfers(
        vec![
            program_binding_write(0, vec![1; 2]),
            program_binding_write(2, vec![2; 2]),
            program_binding_write(16, vec![3; 8]),
            program_binding_write(64, vec![4; 1]),
            program_binding_write(65, vec![5; 3]),
            program_binding_write(80, vec![6; 8]),
            program_binding_write(128, vec![7; 4]),
            program_binding_write(144, vec![8; 8]),
        ],
        152,
    )
    .unwrap();
    assert_eq!(transfers.len(), 2);
    assert_eq!(transfers[0].destination_offset_bytes, 0);
    assert_eq!(transfers[0].destination_stride_bytes, 64);
    assert_eq!(transfers[0].row_bytes, 4);
    assert_eq!(transfers[0].row_count, 3);
    assert_eq!(
        transfers[0].payload.as_ref(),
        &[1, 1, 2, 2, 4, 5, 5, 5, 7, 7, 7, 7]
    );
    assert_eq!(transfers[1].destination_offset_bytes, 16);
    assert_eq!(transfers[1].destination_stride_bytes, 64);
    assert_eq!(transfers[1].row_bytes, 8);
    assert_eq!(transfers[1].row_count, 3);
    assert_eq!(
        transfers[1].payload.as_ref(),
        [vec![3; 8], vec![6; 8], vec![8; 8]].concat()
    );
}

#[test]
fn uniform_live_prefix_qwen_layout_limits_uploads_to_current_batch() {
    const PARTICIPANTS: u64 = 32;
    const LOGICAL_CAUSAL_ROW: u64 = 24 + 262_144 / 16 * 8;
    let recurrent_slot = PARTICIPANTS * 16;
    let group_capacity = 3 * recurrent_slot + PARTICIPANTS * LOGICAL_CAUSAL_ROW;
    let arena_size = 16 * group_capacity;
    let make_writes = |uniform: bool| {
        let mut writes = Vec::new();
        for group in 0..16 {
            let base = group * group_capacity;
            for recurrent in 0..3 {
                for participant in 0..PARTICIPANTS {
                    writes.push(program_binding_write(
                        base + recurrent * recurrent_slot + participant * 16,
                        vec![1; 16],
                    ));
                }
            }
            let mut causal = (0..PARTICIPANTS)
                .map(|participant| {
                    program_binding_write(
                        base + 3 * recurrent_slot + participant * LOGICAL_CAUSAL_ROW,
                        vec![2; (24 + (participant + 1) * 8) as usize],
                    )
                })
                .collect::<Vec<_>>();
            if uniform {
                CudaProgramBindingWrite::uniform_live_prefix(&mut causal, LOGICAL_CAUSAL_ROW)
                    .unwrap();
            }
            writes.extend(causal);
        }
        writes
    };
    let sparse = make_writes(false);
    let uniform = make_writes(true);
    let live = |writes: &[CudaProgramBindingWrite]| {
        writes
            .iter()
            .map(|write| write.live_payload_bytes)
            .sum::<u64>()
    };
    assert_eq!(live(&sparse), live(&uniform));
    let expected_upload = 48 * PARTICIPANTS * 16 + 16 * PARTICIPANTS * (24 + PARTICIPANTS * 8);
    let mut expected = std::collections::BTreeMap::new();
    for write in &uniform {
        for (index, byte) in write.payload.iter().enumerate() {
            assert!(expected
                .insert(write.destination_offset_bytes + index as u64, *byte)
                .is_none());
        }
    }
    let sparse = coalesce_program_binding_transfers(sparse, arena_size).unwrap();
    let uniform = coalesce_program_binding_transfers(uniform, arena_size).unwrap();
    assert_eq!(sparse.len(), 32);
    assert_eq!(uniform.len(), 17);
    assert_eq!(
        uniform
            .iter()
            .map(|transfer| transfer.payload.len() as u64)
            .sum::<u64>(),
        expected_upload
    );
    assert!(expected_upload < arena_size);
    let mut actual = std::collections::BTreeMap::new();
    for transfer in &uniform {
        for row in 0..transfer.row_count {
            let offset =
                transfer.destination_offset_bytes + row as u64 * transfer.destination_stride_bytes;
            for byte in 0..transfer.row_bytes {
                assert!(actual
                    .insert(
                        offset + byte as u64,
                        transfer.payload[row * transfer.row_bytes + byte]
                    )
                    .is_none());
            }
        }
    }
    assert_eq!(
        actual, expected,
        "all and only authorized live prefixes were copied"
    );
    eprintln!("uniform_live_prefix_layout sparse_calls={} uniform_calls={} sparse_bytes={} uniform_bytes={} arena_bytes={}", sparse.len(), uniform.len(), sparse.iter().map(|transfer| transfer.payload.len()).sum::<usize>(), expected_upload, arena_size);
}

#[test]
fn qwen_max_context_sixty_four_patches_keep_only_live_binding_payload() {
    const PARTICIPANTS: u64 = 32;
    const RECURRENT_ROW_BYTES: u64 = 16;
    const CAUSAL_ROW_BYTES: usize = 80;
    const MAXIMUM_CONTEXT_TOKENS: u64 = 262_144;
    const PAGE_TOKENS: u64 = 16;
    const ADDRESS_BYTES: u64 = 8;
    const CONTROL_BYTES: u64 = 16;

    let causal_row_capacity =
        CONTROL_BYTES + MAXIMUM_CONTEXT_TOKENS.div_ceil(PAGE_TOKENS) * ADDRESS_BYTES;
    let recurrent_slot_capacity = PARTICIPANTS * RECURRENT_ROW_BYTES;
    let causal_slot_capacity = PARTICIPANTS * causal_row_capacity;
    let group_capacity = 3 * recurrent_slot_capacity + causal_slot_capacity;
    let arena_size = 16 * group_capacity;
    assert_eq!(arena_size, 67_141_632);

    let mut logical_patches = Vec::with_capacity(64);
    for group in 0_u64..16 {
        let group_offset = group * group_capacity;
        for recurrent in 0_u64..3 {
            let slot_offset = group_offset + recurrent * recurrent_slot_capacity;
            logical_patches.push(
                (0_u64..PARTICIPANTS)
                    .map(|participant| {
                        program_binding_write(
                            slot_offset + participant * RECURRENT_ROW_BYTES,
                            vec![
                                u8::try_from(recurrent).unwrap();
                                usize::try_from(RECURRENT_ROW_BYTES).unwrap()
                            ],
                        )
                    })
                    .collect::<Vec<_>>(),
            );
        }
        let causal_slot_offset = group_offset + 3 * recurrent_slot_capacity;
        logical_patches.push(
            (0_u64..PARTICIPANTS)
                .map(|participant| {
                    program_binding_write(
                        causal_slot_offset + participant * causal_row_capacity,
                        vec![u8::try_from(group).unwrap(); CAUSAL_ROW_BYTES],
                    )
                })
                .collect::<Vec<_>>(),
        );
    }
    assert_eq!(logical_patches.len(), 64);

    let writes = logical_patches.into_iter().flatten().collect::<Vec<_>>();
    let mut expected = std::collections::BTreeMap::new();
    for write in &writes {
        for (byte, value) in write.payload.iter().copied().enumerate() {
            assert!(expected
                .insert(write.destination_offset_bytes + byte as u64, value)
                .is_none());
        }
    }
    let transfers = coalesce_program_binding_transfers(writes, arena_size).unwrap();
    let live_payload_bytes = transfers
        .iter()
        .map(|transfer| transfer.payload.len())
        .sum::<usize>();
    assert_eq!(live_payload_bytes, 65_536);
    assert_eq!(transfers.len(), 17);
    assert_eq!(transfers[0].destination_offset_bytes, 0);
    assert_eq!(transfers[0].row_bytes, 1_616);
    assert_eq!(transfers[0].row_count, 16);
    assert_eq!(transfers[0].destination_stride_bytes, group_capacity);
    assert_eq!(
        transfers[1].destination_offset_bytes,
        3 * recurrent_slot_capacity + causal_row_capacity,
    );
    assert_eq!(transfers[1].destination_stride_bytes, causal_row_capacity);
    assert_eq!(transfers[1].row_bytes, CAUSAL_ROW_BYTES);
    assert_eq!(transfers[1].row_count, 31);
    assert_eq!(
        transfers[2].destination_offset_bytes,
        group_capacity + 3 * recurrent_slot_capacity + causal_row_capacity
    );
    let mut actual = std::collections::BTreeMap::new();
    for transfer in &transfers {
        assert_eq!(
            transfer.payload.len(),
            transfer.row_bytes * transfer.row_count
        );
        for row in 0..transfer.row_count {
            let destination =
                transfer.destination_offset_bytes + row as u64 * transfer.destination_stride_bytes;
            for byte in 0..transfer.row_bytes {
                let address = destination + byte as u64;
                assert!(address < arena_size);
                assert!(
                    actual
                        .insert(address, transfer.payload[row * transfer.row_bytes + byte])
                        .is_none(),
                    "live destination byte may be written only once"
                );
            }
        }
    }
    assert_eq!(
        actual, expected,
        "exact live bytes; no arena hole is written"
    );
}

pub(super) fn command(operation: &'static str) -> CudaDeviceCommand {
    CudaDeviceCommand {
        runtime_instance: 1,
        operation,
        batching_form: DeviceBatchingForm::Scalar,
        participant_start: 0,
        participant_count: 1,
        token_count: 1,
        compute_dispatch_count: 1,
        transfer_command_count: 0,
        executable: Some(Arc::new(CudaCommandExecutable::static_work(
            Vec::new(),
            Vec::new(),
            Box::new(|_, _, _, _| Ok(())),
        ))),
        fence_dependencies: Vec::new(),
        binding_owner_tables: Vec::new(),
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
    }
}

#[test]
fn kernel_attribution_retains_core_identity_and_cuda_work_shape() {
    let compute = command("test_compute")
        .with_work_attribution(DeviceBatchingForm::Packed, 2, 8, 3, 0)
        .unwrap();
    let binding = command("test_binding")
        .with_work_attribution(DeviceBatchingForm::ParticipantLoop, 2, 8, 0, 2)
        .unwrap();
    let attribution = cuda_submission_attribution(
        &[
            DeviceCommandPhase::Compute,
            DeviceCommandPhase::DynamicBinding,
        ],
        &[Some(0), Some(0)],
        &[compute, binding],
        &[DeviceExecutionPath::Eager, DeviceExecutionPath::Replayed],
        Some(&[None, Some(2)]),
        Vec::new(),
        None,
    )
    .unwrap();

    let [compute, binding] = attribution.commands() else {
        panic!("expected two CUDA attribution rows")
    };
    assert_eq!(compute.command_index(), 0);
    assert_eq!(compute.node_index(), Some(0));
    assert_eq!(compute.command_phase(), DeviceCommandPhase::Compute);
    assert_eq!(compute.native_op_id(), "test_compute");
    assert_eq!(compute.execution_path(), DeviceExecutionPath::Eager);
    assert_eq!(compute.batching_form(), DeviceBatchingForm::Packed);
    assert_eq!(compute.participant_count(), 2);
    assert_eq!(compute.token_count(), Some(8));
    assert_eq!(compute.compute_dispatch_count(), 3);
    assert_eq!(compute.transfer_command_count(), 0);

    assert_eq!(binding.command_index(), 1);
    assert_eq!(binding.command_phase(), DeviceCommandPhase::DynamicBinding);
    assert_eq!(binding.execution_path(), DeviceExecutionPath::Replayed);
    assert_eq!(binding.reusable_graph_node_count(), Some(2));
    assert_eq!(binding.compute_dispatch_count(), 0);
    assert_eq!(binding.transfer_command_count(), 2);
}

fn conditional_dependency_command() -> CudaDeviceCommand {
    let mut command = command("test.retained_dependency");
    command.participant_count = 0;
    command.token_count = 0;
    command.compute_dispatch_count = 0;
    let executable = Arc::get_mut(command.executable.as_mut().unwrap()).unwrap();
    executable.work_declaration = CudaWorkDeclaration::ConditionalDependency;
    executable.enqueue = Mutex::new(CudaEnqueueAction::ConditionalDependency(Box::new(
        |_, _, _, _| panic!("metadata preflight must not enqueue"),
    )));
    command
}

#[test]
fn cuda_conditional_dependency_requires_observed_work_and_keeps_cold_warm_counts() {
    let commands = [conditional_dependency_command()];
    let phases = [DeviceCommandPhase::DynamicBinding];
    let nodes = [None];
    let paths = [DeviceExecutionPath::Eager];
    validate_cuda_submission_attribution(&phases, &nodes, &commands, &paths, None).unwrap();
    assert!(
        cuda_submission_attribution(&phases, &nodes, &commands, &paths, None, Vec::new(), None,)
            .is_err(),
        "a declaration is not an observed receipt"
    );
    for (work, counts, interval) in [
        (
            CudaDependencyWork::ScanAndWait,
            (1, 1, 1),
            DeviceExecutionIntervalKind::Compute,
        ),
        (
            CudaDependencyWork::Wait,
            (0, 0, 1),
            DeviceExecutionIntervalKind::Dependency,
        ),
        (
            CudaDependencyWork::Batch {
                compute: 2,
                transfer: 2,
                waits: 5,
            },
            (2, 2, 5),
            DeviceExecutionIntervalKind::Compute,
        ),
        (
            CudaDependencyWork::Batch {
                compute: 0,
                transfer: 0,
                waits: 5,
            },
            (0, 0, 5),
            DeviceExecutionIntervalKind::Dependency,
        ),
    ] {
        let attribution = cuda_submission_attribution(
            &phases,
            &nodes,
            &commands,
            &paths,
            None,
            Vec::new(),
            Some(&[Some(work)]),
        )
        .unwrap();
        let row = &attribution.commands()[0];
        assert_eq!(
            (
                row.compute_dispatch_count(),
                row.transfer_command_count(),
                row.dependency_wait_count()
            ),
            counts
        );
        assert_eq!(
            commands[0].interval_kind(CudaEnqueuedWork::Dependency(work)),
            interval
        );
    }
    // Independent submission storage remains valid when a newer warm
    // receipt is materialized before the earlier cold receipt.
    let cold = [Some(CudaDependencyWork::ScanAndWait)];
    let warm = [Some(CudaDependencyWork::Wait)];
    let b = cuda_submission_attribution(
        &phases,
        &nodes,
        &commands,
        &paths,
        None,
        Vec::new(),
        Some(&warm),
    )
    .unwrap();
    let a = cuda_submission_attribution(
        &phases,
        &nodes,
        &commands,
        &paths,
        None,
        Vec::new(),
        Some(&cold),
    )
    .unwrap();
    assert_eq!(a.commands()[0].compute_dispatch_count(), 1);
    assert_eq!(b.commands()[0].compute_dispatch_count(), 0);
}

#[test]
fn cuda_conditional_dependency_rejects_capture_logical_work_and_untyped_zero_work() {
    for (phase, node, path) in [
        (
            DeviceCommandPhase::Compute,
            None,
            DeviceExecutionPath::Eager,
        ),
        (
            DeviceCommandPhase::DynamicBinding,
            Some(0),
            DeviceExecutionPath::Eager,
        ),
        (
            DeviceCommandPhase::DynamicBinding,
            None,
            DeviceExecutionPath::Replayed,
        ),
    ] {
        assert!(validate_cuda_submission_attribution(
            &[phase],
            &[node],
            &[conditional_dependency_command()],
            &[path],
            None
        )
        .is_err());
    }
    let check = |command| {
        validate_cuda_submission_attribution(
            &[DeviceCommandPhase::DynamicBinding],
            &[None],
            &[command],
            &[DeviceExecutionPath::Eager],
            None,
        )
    };
    let mut logical = conditional_dependency_command();
    logical.participant_count = 1;
    assert!(check(logical).is_err());
    let mut packed = conditional_dependency_command();
    packed.batching_form = DeviceBatchingForm::Packed;
    assert!(check(packed).is_err());
    let mut untyped = command("test.zero");
    untyped.compute_dispatch_count = 0;
    assert!(check(untyped).is_err());
    let static_command = [command("test.static")];
    assert!(
        cuda_submission_attribution(
            &[DeviceCommandPhase::Compute],
            &[Some(0)],
            &static_command,
            &[DeviceExecutionPath::Eager],
            None,
            Vec::new(),
            Some(&[Some(CudaDependencyWork::Wait)]),
        )
        .is_err(),
        "a conditional receipt cannot replace static work"
    );
}

#[test]
fn core_logical_work_binds_node_workspace_zero_attribution() {
    let zero = || {
        CudaDeviceCommand::transfer(
            1,
            DEVICE_ZERO_NATIVE_OPERATION_ID.as_str(),
            Vec::new(),
            Vec::new(),
            Box::new(|_, _, _, _| Ok(())),
        )
    };
    let error = cuda_submission_attribution(
        &[DeviceCommandPhase::Initialization],
        &[Some(0)],
        &[zero()],
        &[DeviceExecutionPath::Eager],
        Some(&[None]),
        Vec::new(),
        None,
    )
    .unwrap_err();
    assert!(error.to_string().contains("invalid native work metadata"));

    let logical_work = DeviceCommandLogicalWork::new(DeviceBatchingForm::Packed, 1, 164).unwrap();
    let bound = zero().bind_core_logical_work(logical_work).unwrap();
    let attribution = cuda_submission_attribution(
        &[DeviceCommandPhase::Initialization],
        &[Some(0)],
        &[bound],
        &[DeviceExecutionPath::Eager],
        Some(&[None]),
        Vec::new(),
        None,
    )
    .unwrap();
    let [command] = attribution.commands() else {
        panic!("expected one node workspace initialization row")
    };
    assert_eq!(command.node_index(), Some(0));
    assert_eq!(command.command_phase(), DeviceCommandPhase::Initialization);
    assert_eq!(command.batching_form(), DeviceBatchingForm::Packed);
    assert_eq!(command.participant_count(), 1);
    assert_eq!(command.token_count(), Some(164));
    assert_eq!(command.compute_dispatch_count(), 0);
    assert_eq!(command.transfer_command_count(), 1);
}

#[test]
fn cuda_work_attribution_rejects_empty_native_work() {
    let error = command("test_invalid")
        .with_work_attribution(DeviceBatchingForm::Scalar, 1, 1, 0, 0)
        .unwrap_err();
    assert!(error.to_string().contains("no participants or native work"));
}

#[test]
fn cuda_work_attribution_rejects_non_portable_native_operation_identity() {
    let invalid = command("human readable label")
        .with_work_attribution(DeviceBatchingForm::Scalar, 1, 1, 1, 0)
        .unwrap();
    let error = cuda_submission_attribution(
        &[DeviceCommandPhase::Compute],
        &[Some(0)],
        &[invalid],
        &[DeviceExecutionPath::Eager],
        Some(&[None]),
        Vec::new(),
        None,
    )
    .unwrap_err();
    assert!(error
        .to_string()
        .contains("non-portable native operation identity"));
}
