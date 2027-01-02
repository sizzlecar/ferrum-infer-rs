//! Bind each row's tokens, live pages and rotary inputs. The compute fence
//! retains the page owners while the binding command uploads their addresses.

use super::*;

impl AttentionPlan {
    pub(super) fn bind_participants(
        &self,
        invocation: &BatchedOperationInvocation<'_, CudaDeviceBuffer>,
        compute_regions: &mut Vec<CudaBufferRegion>,
        shared: &SharedRegions,
        packed: Option<PackedCausalAttentionLaunch>,
    ) -> Result<Participants, String> {
        let Self {
            shape,
            precision,
            semantics,
            input_packed,
            output_packed,
            packed_decode_prepare_gate,
            attention_policy,
            binding_layout,
            layout,
            total_tokens,
            ..
        } = *self;
        let token_ranges = invocation.participant_token_ranges();
        let mut binding_regions = vec![compute_regions[shared.binding].clone()];
        let mut compute_fence_dependencies = Vec::new();
        let mut host_storage = Vec::with_capacity(invocation.participants().len());
        let mut launches = Vec::with_capacity(invocation.participants().len());
        let mut bindings = Vec::with_capacity(invocation.participants().len());
        let mut independent_sequence_kv = true;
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
            let input_region = if let Some(packed) = packed {
                packed.input_region
            } else {
                let input_region = compute_regions.len();
                compute_regions.push(contiguous_token_region(
                    participant,
                    binding(participant.bindings(), ResolvedValueRole::Input, 0)?,
                    precision.hidden(),
                    if input_packed {
                        packed_range.start
                    } else {
                        source.start
                    },
                    tokens,
                )?);
                input_region
            };
            let output_region = if let Some(packed) = packed {
                packed.output_region
            } else {
                let output_region = compute_regions.len();
                compute_regions.push(contiguous_token_region(
                    participant,
                    binding(participant.bindings(), ResolvedValueRole::Output, 0)?,
                    precision.hidden(),
                    if output_packed {
                        packed_range.start
                    } else {
                        source.start
                    },
                    tokens,
                )?);
                output_region
            };

            let first_page_region = binding_regions.len();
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
            if packed_decode_prepare_gate
                || semantics == CausalAttentionSemantics::ExplicitRope
                || semantics.is_mrope()
            {
                independent_sequence_kv &= state_is_sequence_owned(participant, state);
            }
            let scale_pages = scale_state_regions(participant, shape, source.end)?;
            if packed_decode_prepare_gate && shape.int8_kv {
                independent_sequence_kv &= state_is_sequence_owned(
                    participant,
                    binding(participant.bindings(), ResolvedValueRole::Input, 9)?,
                );
            }
            let page_count = u64::try_from(pages.len())
                .map_err(|_| "causal attention page count exceeds u64".to_owned())?;
            if page_count > shape.maximum_pages()? {
                return Err("causal attention page table exceeds its admitted maximum".to_owned());
            }
            let table_entries = shape.table_entries(source.end)?;
            if table_entries > shape.table_entries(shape.maximum_context_tokens)? {
                return Err(
                    "causal attention address table exceeds its admitted maximum".to_owned(),
                );
            }
            let tokens_i32 = checked_i32(tokens, "causal attention participant token count")?;
            let position_start = checked_i32(source.start, "causal attention source position")?;
            let sequence_tokens_i32 =
                checked_i32(source.end, "causal attention sequence token count")?;
            let table_entries_i32 =
                checked_i32(table_entries, "causal attention address-table entry count")?;
            let mut path =
                CausalAttentionKernelPath::select(attention_policy, shape, tokens, source.end)?;
            if path == CausalAttentionKernelPath::QsaDecode256
                && packed.is_some()
                && !state_is_sequence_owned(participant, state)
            {
                // A preparation launch may only update independently owned sequences in parallel.
                path = CausalAttentionKernelPath::VllmAddressedVarlen;
            }
            let replay_topology = CausalAttentionReplayTopology::new(shape, path, source.end)?;
            let host_binding = host_storage.len();
            host_storage.push(binding_payload(
                shape.kv_layout()?,
                table_entries_i32,
                position_start,
                tokens_i32,
                sequence_tokens_i32,
                checked_i32(packed_range.start, "causal attention packed token start")?,
                &pages,
                &scale_pages,
            )?);
            let payload_page_count = pages.len();
            let page_count = payload_page_count + scale_pages.len();
            compute_fence_dependencies.extend(pages.iter().cloned());
            compute_fence_dependencies.extend(scale_pages.iter().cloned());
            binding_regions.extend(pages);
            binding_regions.extend(scale_pages);
            let binding_offset = binding_layout.binding_offset(participant_index)?;
            bindings.push(CausalAttentionBinding {
                first_page_region,
                page_count,
                payload_page_count,
                payload_element_type: shape.kv_element_type_for(precision),
                host_binding,
                binding_offset,
            });
            let rotary = if semantics == CausalAttentionSemantics::ExplicitRope {
                if shape.rope_interleaved
                    || unsigned_attribute(participant.attributes(), "rope_pairs")?.checked_mul(2)
                        != Some(shape.rope_dim)
                {
                    return Err("explicit F16 RoPE requires matching half-split pairs".into());
                }
                let mut indices = [0; 2];
                for (slot, ordinal) in indices.iter_mut().zip([9, 10]) {
                    let packed_table = transformer::token_binding_is_packed(
                        invocation,
                        ResolvedValueRole::Input,
                        ordinal,
                    )?;
                    let region = contiguous_token_region(
                        participant,
                        binding(participant.bindings(), ResolvedValueRole::Input, ordinal)?,
                        precision.storage(),
                        if packed_table {
                            packed_range.start
                        } else {
                            source.start
                        },
                        tokens,
                    )?;
                    if tokens.checked_mul(shape.rope_dim) != Some(region.length_bytes()) {
                        return Err("explicit F16 RoPE table extent differs from token work".into());
                    }
                    *slot = compute_regions.len();
                    compute_regions.push(region);
                }
                Some(RotarySource::Tables(indices))
            } else if semantics.is_mrope() {
                let port = semantics.input_count() - 1;
                let packed_offsets = transformer::token_binding_is_packed(
                    invocation,
                    ResolvedValueRole::Input,
                    port,
                )?;
                let offsets = compute_regions.len();
                compute_regions.push(contiguous_token_region(
                    participant,
                    binding(participant.bindings(), ResolvedValueRole::Input, port)?,
                    ElementType::I32,
                    if packed_offsets {
                        packed_range.start
                    } else {
                        source.start
                    },
                    tokens,
                )?);
                let pairs =
                    |name| checked_i32(unsigned_attribute(participant.attributes(), name)?, name);
                Some(RotarySource::ThreeAxis {
                    offsets,
                    height: pairs("mrope_height_pairs")?,
                    width: pairs("mrope_width_pairs")?,
                })
            } else {
                None
            };
            let group_mask = if let Some(mask) = shape.group_mask {
                let packed =
                    transformer::token_binding_is_packed(invocation, ResolvedValueRole::Input, 8)?;
                let region = contiguous_token_region(
                    participant,
                    binding(participant.bindings(), ResolvedValueRole::Input, 8)?,
                    ElementType::U32,
                    if packed {
                        packed_range.start
                    } else {
                        source.start
                    },
                    tokens,
                )?;
                let index = compute_regions.len();
                compute_regions.push(region);
                Some((index, mask))
            } else {
                None
            };
            launches.push(CausalAttentionLaunch {
                group_mask,
                input_region,
                output_region,
                binding_offset,
                packed_token_start: packed_range.start,
                packed_query_raw: layout.token_offset(
                    layout.query_raw,
                    packed_range.start,
                    shape.query_projection_features,
                )?,
                packed_key_raw: layout.token_offset(
                    layout.key_raw,
                    packed_range.start,
                    shape.kv_features,
                )?,
                packed_value_raw: layout.token_offset(
                    layout.value_raw,
                    packed_range.start,
                    shape.kv_features,
                )?,
                packed_query: layout.token_offset(
                    layout.query,
                    packed_range.start,
                    shape.query_features,
                )?,
                packed_context: layout.token_offset(
                    layout.context,
                    packed_range.start,
                    shape.query_features,
                )?,
                tokens,
                tokens_i32,
                sequence_tokens: source.end,
                sequence_tokens_i32,
                table_entries_i32,
                replay_topology,
                path,
                rotary,
            });
        }
        if packed.is_some() {
            validate_packed_token_ranges(
                launches
                    .iter()
                    .map(|launch| (launch.packed_token_start, launch.tokens)),
                total_tokens,
            )?;
        }
        Ok(Participants {
            launches,
            compute_fence_dependencies,
            independent_sequence_kv,
            payloads: BindingPayloads {
                binding_regions,
                host_storage,
                bindings,
            },
        })
    }

    pub(super) fn binding_command(
        &self,
        program_binding: Option<ferrum_runtime::ProgramBindingNodeBinding>,
        program_binding_upload_strategy: ProgramBindingUploadStrategy,
        payloads: BindingPayloads,
        launches: &[CausalAttentionLaunch],
        binding_region: &CudaBufferRegion,
    ) -> Result<BindingCommand, String> {
        let Self {
            shape,
            binding_layout,
            participant_count,
            total_tokens,
            ..
        } = *self;
        let BindingPayloads {
            binding_regions,
            host_storage,
            bindings,
        } = payloads;
        let (binding_command, has_compiled_program_slot) = if let Some(program_binding) =
            program_binding
        {
            let mut regions = binding_regions.into_iter();
            let destination = regions
                .next()
                .ok_or_else(|| "CUDA causal binding destination is missing".to_owned())?;
            let fence_dependencies = regions.collect::<Vec<_>>();
            let mut writes = Vec::with_capacity(bindings.len());
            for (index, (binding, payload)) in bindings.into_iter().zip(host_storage).enumerate() {
                if binding.host_binding != index {
                    return Err("CUDA causal binding payload order is not canonical".to_owned());
                }
                writes.push(
                    transformer::CudaProgramBindingWrite::new(binding.binding_offset, payload)
                        .map_err(|error| error.to_string())?,
                );
            }
            prepare_causal_program_binding_writes(
                program_binding_upload_strategy,
                &mut writes,
                binding_layout.slot_bytes,
            )?;
            (
                CudaDeviceCommand::program_binding_patch(
                    "vnext_causal_paged_attention_bindings",
                    program_binding,
                    destination,
                    writes,
                    fence_dependencies,
                ),
                true,
            )
        } else {
            (
                CudaDeviceCommand::operation_with_host_storage_and_blas(
                    "vnext_causal_paged_attention_bindings",
                    binding_regions,
                    host_storage,
                    move |stream, _blas, regions, host_storage| {
                        enqueue_bindings(stream, binding_layout, &bindings, regions, host_storage)
                    },
                ),
                false,
            )
        };
        let numerical_status = shape.int8_kv.then(|| {
            let offsets = launches
                .iter()
                .map(|launch| launch.binding_offset + BINDING_NUMERICAL_STATUS_OFFSET)
                .collect::<Vec<_>>();
            (binding_region.clone(), offsets)
        });
        let binding_command = binding_command
            .and_then(|command| {
                if has_compiled_program_slot {
                    if let Some((source, offsets)) = &numerical_status {
                        return command.with_numerical_status(
                            source.clone(),
                            offsets.clone(),
                            INT8_NUMERICAL_FAILURE_MASK,
                            true,
                        );
                    }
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
        Ok(BindingCommand {
            binding_command,
            has_compiled_program_slot,
            numerical_status,
        })
    }
}
