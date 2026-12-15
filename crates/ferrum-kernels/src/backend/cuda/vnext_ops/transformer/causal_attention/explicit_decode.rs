//! Batch independent explicit-position decode CTAs without changing their math.
use super::*;
use std::ops::Range;

/// Packed inputs are rewritten at the same row on every wave. An unbound
/// table would instead capture a slice at a moving source position.
pub(super) fn can_capture<E>(
    rows: &[ferrum_runtime::BatchParticipantTokenRange],
    packed: impl FnMut(ResolvedValueRole, u32) -> Result<bool, E>,
) -> Result<bool, E> {
    if !(2..=usize::from(u16::MAX)).contains(&rows.len())
        || !rows.iter().enumerate().all(|(index, row)| {
            continuation(
                index as u64,
                row.immediate_token_range(),
                row.source_token_range(),
                row.full_input_tokens(),
            )
        })
    {
        return Ok(false);
    }
    packed_operands(packed)
}

fn continuation(row: u64, packed: Range<u64>, source: Range<u64>, full: u64) -> bool {
    source.start > 0
        && source.end == full
        && source.end.checked_sub(source.start) == Some(1)
        && packed.start == row
        && packed.end.checked_sub(packed.start) == Some(1)
}

fn packed_operands<E>(
    mut packed: impl FnMut(ResolvedValueRole, u32) -> Result<bool, E>,
) -> Result<bool, E> {
    Ok(packed(ResolvedValueRole::Input, 0)?
        && packed(ResolvedValueRole::Input, 9)?
        && packed(ResolvedValueRole::Input, 10)?
        && packed(ResolvedValueRole::Output, 0)?)
}

pub(super) struct PreparedExplicitDecode(PackedFallbackLaunch);

impl PreparedExplicitDecode {
    pub(super) fn for_launches(
        launches: &[CausalAttentionLaunch],
        binding: BindingLayout,
        independent_sequence_kv: bool,
    ) -> Result<Option<Self>, String> {
        // Preparing all rows before attention is valid only when their writes
        // target independently owned KV. Each row retains its own RoPE tables.
        if !independent_sequence_kv
            || launches.len() > u16::MAX as usize
            || binding.slot_bytes < BINDING_CONTROL_BYTES
            || launches.iter().enumerate().any(|(index, launch)| {
                launch.tokens != 1
                    || launch.rotary.is_none()
                    || launch.packed_token_start != index as u64
                    || Some(launch.binding_offset) != (index as u64).checked_mul(binding.slot_bytes)
            })
        {
            return Ok(None);
        }
        packed_fallback_geometry(launches, binding).map(|geometry| geometry.map(Self))
    }

    pub(super) fn dispatch_count(&self, output_gate: bool, post_attention_norm: bool) -> u64 {
        // Shared norm/QKV/projection/residual, local preparation, one attention
        // grid, then the unchanged per-request output gates.
        7 + u64::from(post_attention_norm)
            + u64::from(self.0.participant_grid) * (1 + u64::from(output_gate))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn enqueue(
        &self,
        stream: &CudaStream,
        functions: &CausalAttentionFunctions,
        launches: &[CausalAttentionLaunch],
        binding: u64,
        shape: CudaCausalAttentionShape,
        layout: ScratchLayout,
        scratch: u64,
        query_norm: u64,
        key_norm: u64,
        regions: &[CudaBufferRegion],
        output_gate: bool,
    ) -> Result<(), CudaDeviceRuntimeError> {
        for launch in launches {
            let control = scratch_pointer(binding, launch.binding_offset)?;
            let rotary = launch.rotary.ok_or_else(|| {
                CudaDeviceRuntimeError::contract("explicit decode lost its rotary tables")
            })?;
            launch_prepare_with_rope(
                stream,
                &functions.prepare,
                scratch_pointer(scratch, launch.packed_query_raw)?,
                scratch_pointer(scratch, launch.packed_key_raw)?,
                scratch_pointer(scratch, launch.packed_value_raw)?,
                query_norm,
                key_norm,
                scratch_pointer(scratch, launch.packed_query)?,
                control,
                scratch_pointer(control, BINDING_CONTROL_BYTES)?,
                *launch,
                shape,
                i32::from(launch.path.uses_vllm_layout()),
                None,
                Some(rotary.pointers(regions)),
            )?;
        }
        // Each z slice reads its row's control slot and page table while
        // keeping the same per-head reduction as independent decoding.
        launch_fallback_attention(
            stream,
            functions,
            scratch_pointer(scratch, layout.query)?,
            scratch_pointer(scratch, layout.query_raw)?,
            binding,
            scratch_pointer(binding, BINDING_CONTROL_BYTES)?,
            scratch_pointer(scratch, layout.context)?,
            launches[0],
            shape,
            i32::from(self.0.path.uses_vllm_layout()),
            Some(self.0),
        )?;
        if output_gate {
            for launch in launches {
                launch_attention_gate(
                    stream,
                    &functions.attention_gate,
                    scratch_pointer(scratch, launch.packed_context)?,
                    scratch_pointer(scratch, launch.packed_query_raw)?,
                    launch.tokens,
                    shape,
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_decode_capture_requires_stable_rows_at_the_current_frontier() {
        assert!(continuation(0, 0..1, 15..16, 16));
        assert!(continuation(1, 1..2, 1024..1025, 1025));
        assert!(!continuation(0, 0..1, 0..1, 1));
        assert!(!continuation(1, 0..1, 1024..1025, 1025));
        assert!(!continuation(0, 0..2, 15..17, 17));
        assert!(!continuation(0, 0..1, 15..16, 17));
    }

    #[test]
    fn explicit_decode_capture_rejects_either_local_table_or_local_hidden_rows() {
        use ResolvedValueRole::{Input, Output};
        assert!(packed_operands::<()>(|_, _| Ok(true)).unwrap());
        for local in [(Input, 0), (Input, 9), (Input, 10), (Output, 0)] {
            assert!(!packed_operands::<()>(|role, port| Ok((role, port) != local)).unwrap());
        }
        assert!(packed_operands::<()>(|_, _| Err(())).is_err());
    }

    fn launch(index: u64) -> CausalAttentionLaunch {
        CausalAttentionLaunch {
            input_region: 0,
            output_region: 1,
            binding_offset: index * 256,
            packed_token_start: index,
            packed_query_raw: index * 1024,
            packed_key_raw: index * 256,
            packed_value_raw: index * 256,
            packed_query: index * 512,
            packed_context: index * 512,
            tokens: 1,
            tokens_i32: 1,
            sequence_tokens: 1024 + index,
            sequence_tokens_i32: 1024 + index as i32,
            table_entries_i32: 65,
            replay_topology: CausalAttentionReplayTopology::PartitionStable(
                CausalAttentionReplayEnvelope {
                    sequence_capacity_tokens: 2048,
                    table_capacity_entries: 128,
                },
            ),
            path: CausalAttentionKernelPath::VllmAddressedFallback,
            rotary: Some(RotarySource::Tables([
                2 + index as usize * 2,
                3 + index as usize * 2,
            ])),
            group_mask: None,
        }
    }

    #[test]
    fn explicit_decode_requires_independent_single_rows_and_canonical_binding_slots() {
        let layout = BindingLayout {
            required_bytes: 512,
            slot_bytes: 256,
        };
        let rows = [launch(0), launch(1)];
        let prepared = PreparedExplicitDecode::for_launches(&rows, layout, true)
            .unwrap()
            .unwrap();
        assert_eq!(prepared.0.participant_grid, 2);
        assert_eq!(prepared.0.binding_slot_bytes, 256);
        assert_eq!(prepared.dispatch_count(true, false), 11);
        assert!(PreparedExplicitDecode::for_launches(&rows, layout, false)
            .unwrap()
            .is_none());
        assert!(
            PreparedExplicitDecode::for_launches(&rows[..1], layout, true)
                .unwrap()
                .is_none()
        );
        let invalidations: [fn(&mut CausalAttentionLaunch); 5] = [
            |row: &mut CausalAttentionLaunch| row.tokens = 2,
            |row: &mut CausalAttentionLaunch| row.rotary = None,
            |row: &mut CausalAttentionLaunch| row.binding_offset = 0,
            |row: &mut CausalAttentionLaunch| row.packed_token_start = 0,
            |row: &mut CausalAttentionLaunch| {
                row.path = CausalAttentionKernelPath::TokenMajorFallback
            },
        ];
        for change in invalidations {
            let mut invalid = rows;
            change(&mut invalid[1]);
            assert!(PreparedExplicitDecode::for_launches(&invalid, layout, true)
                .unwrap()
                .is_none());
        }
    }

    #[test]
    fn explicit_decode_never_exceeds_cuda_grid_z_capacity() {
        let rows = (0..=u16::MAX)
            .map(|index| launch(u64::from(index)))
            .collect::<Vec<_>>();
        let layout = BindingLayout {
            required_bytes: rows.len() as u64 * 256,
            slot_bytes: 256,
        };
        assert!(PreparedExplicitDecode::for_launches(&rows, layout, true)
            .unwrap()
            .is_none());
        assert!(
            PreparedExplicitDecode::for_launches(&rows[..u16::MAX as usize], layout, true)
                .unwrap()
                .is_some()
        );
    }
}
