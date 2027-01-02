//! Qualify replay and bind the stable projection, workspace and partition geometry.

use super::*;
use crate::backend::cuda::vnext_replay::CudaCommandReplayKey;

impl AttentionPlan {
    pub(super) fn replay_key(
        &self,
        provider_fingerprint: &str,
        invocation: &BatchedOperationInvocation<'_, CudaDeviceBuffer>,
        shared: &SharedRegions,
        launches: &[CausalAttentionLaunch],
        has_compiled_program_slot: bool,
        decode: &DecodePlan,
        dispatch: &DispatchPlan,
        q8act: Option<&PreparedAttentionProjections<'_>>,
    ) -> Result<Option<CudaCommandReplayKey>, String> {
        let Self {
            shape,
            semantics,
            precision,
            attention_policy,
            projection,
            total_tokens,
            layout,
            binding_layout,
            input_packed,
            output_packed,
            required_bytes,
            tile_offset,
            tile_bytes,
            ..
        } = *self;
        let token_ranges = invocation.participant_token_ranges();
        let packed = decode.packed;
        let packed_enabled = packed.is_some();
        let independent_sequence_kv = decode.independent_sequence_kv;
        let compute_operation = decode.compute_operation;
        let batch_decode = &decode.batch_decode;
        let row_parts = &dispatch.row_parts;
        let tile_prepares = dispatch.tile_prepares;
        let q8_replay_bytes = q8act.map(|plan| plan.replay_bytes()).transpose()?;
        // Keep the original single-row prepare/attention launches. Unlike a local
        // source-position slice, row zero of a packed offsets buffer stays put as
        // the frontier advances. Seal its actual rotary ABI into the compute key.
        let replay_rotary = match (semantics, launches, token_ranges) {
            (CausalAttentionSemantics::QsaWithinBudgetMrope, [row], [range])
                if has_compiled_program_slot
                    && input_packed
                    && output_packed
                    && single_mrope_decode(
                        row.path,
                        range.source_token_range(),
                        range.full_input_tokens(),
                    )
                    && transformer::token_binding_is_packed(
                        invocation,
                        ResolvedValueRole::Input,
                        semantics.input_count() - 1,
                    )? =>
            {
                row.rotary
            }
            _ => packed.and_then(|p| p.shared_rotary),
        };
        // A single row still runs enqueue_attention. Only the fixed addresses and
        // device-updated control slot are shared with packed decode replay.
        let explicit_replay = semantics == CausalAttentionSemantics::ExplicitRope
            && has_compiled_program_slot
            && explicit_decode::replayable_launches(
                launches,
                binding_layout,
                independent_sequence_kv,
                decode.explicit_decode.as_ref(),
            )
            && explicit_decode::can_capture(
                precision,
                attention_policy,
                token_ranges,
                |role, port| transformer::token_binding_is_packed(invocation, role, port),
            )?;
        let replay_key = (!shape.int8_kv || has_compiled_program_slot)
            .then_some(())
            .filter(|_| {
                !semantics.uses_sequence_local_attention()
                    || explicit_replay
                    || (semantics == CausalAttentionSemantics::QsaWithinBudgetMrope
                        && independent_sequence_kv
                        && matches!(replay_rotary, Some(RotarySource::ThreeAxis { .. }))
                        && launches.iter().all(|l| l.path.supports_packed_portable()))
            })
            .filter(|_| {
                launches
                    .iter()
                    .all(|launch| launch.replay_topology.is_partition_stable())
            })
            .map(|_| {
                let replay_key =
                    CudaCommandReplayKeyBuilder::new(provider_fingerprint, compute_operation)
                        .bytes(projection.replay_tag().as_bytes());
                let replay_key = if let Some(bytes) = &q8_replay_bytes {
                    replay_key.bytes(bytes).u64(required_bytes)
                } else {
                    replay_key
                };
                let replay_key = shared.query_weight.bind_replay_abi(replay_key);
                let replay_key = shared.key_weight.bind_replay_abi(replay_key);
                let replay_key = shared.value_weight.bind_replay_abi(replay_key);
                let mut replay_key = shared
                    .output_weight
                    .bind_replay_abi(replay_key)
                    .u64(shape.hidden_size)
                    .u64(shape.query_heads)
                    .u64(shape.key_value_heads)
                    .u64(shape.head_dim)
                    .u64(shape.query_features)
                    .u64(shape.query_projection_features)
                    .u64(shape.kv_features)
                    .u64(shape.rope_dim)
                    .u64(shape.rope_frequency_denominator)
                    .u64(shape.rope_pair_offset)
                    .u64(shape.maximum_context_tokens)
                    .f32(shape.epsilon)
                    .f32(shape.rope_theta)
                    .f32(shape.attention_scale)
                    .u64(shape.sliding_window_tokens)
                    .boolean(shape.rope_interleaved)
                    .boolean(shape.output_gate)
                    .boolean(shape.value_rms_norm)
                    .boolean(shape.attention_k_eq_v)
                    .boolean(shape.post_attention_norm)
                    .boolean(shape.mxfp8)
                    .boolean(shape.int8_kv)
                    .u64(total_tokens)
                    .boolean(packed_enabled)
                    .boolean(packed.is_some_and(|p| p.group_mixed_qsa_decode))
                    .u64(
                        packed
                            .map(|launch| launch.input_region as u64)
                            .unwrap_or(u64::MAX),
                    )
                    .u64(
                        packed
                            .map(|launch| launch.output_region as u64)
                            .unwrap_or(u64::MAX),
                    )
                    .u64(layout.required_bytes)
                    .u64(layout.projection_workspace.unwrap_or(u64::MAX))
                    .u64(layout.normalized)
                    .u64(layout.mxfp8_workspace.unwrap_or(u64::MAX))
                    .u64(layout.query_raw)
                    .u64(layout.key_raw)
                    .u64(layout.value_raw)
                    .u64(layout.query)
                    .u64(layout.context)
                    .u64(layout.projected)
                    .u64(layout.vllm.map_or(0, |vllm| vllm.exp_sums))
                    .u64(layout.vllm.map_or(0, |vllm| vllm.max_logits))
                    .u64(layout.vllm.map_or(0, |vllm| vllm.temporary_output))
                    .u64(layout.vllm.map_or(0, |vllm| vllm.sequence_lengths))
                    .u64(layout.vllm.map_or(0, |vllm| vllm.row_indices))
                    .u64(layout.vllm.map_or(0, |vllm| vllm.participants))
                    .u64(binding_layout.required_bytes)
                    .u64(binding_layout.slot_bytes)
                    .u64(launches.len() as u64);
                replay_key = batch_decode::bind_prepare_gate_replay(
                    replay_key,
                    batch_decode.as_ref().and_then(|batch| batch.packed_work()),
                    shape.output_gate,
                );
                if let Some(batch) = batch_decode {
                    replay_key = batch.bind_replay(replay_key);
                }
                if let Some(RotarySource::ThreeAxis {
                    offsets,
                    height,
                    width,
                }) = replay_rotary
                {
                    replay_key = replay_key
                        .bytes(b"packed_three_axis")
                        .u64(offsets as u64)
                        .i32(height)
                        .i32(width);
                }
                for launch in launches {
                    let replay_envelope = launch.replay_topology.envelope();
                    if let Some(RotarySource::Tables([cos, sin])) = launch.rotary {
                        replay_key = replay_key
                            .bytes(b"explicit_packed_decode_f16")
                            .u64(cos as u64)
                            .u64(sin as u64);
                    }
                    replay_key = replay_key
                        .u64(launch.input_region as u64)
                        .u64(launch.output_region as u64)
                        .u64(launch.binding_offset)
                        .u64(launch.packed_token_start)
                        .u64(launch.packed_query_raw)
                        .u64(launch.packed_key_raw)
                        .u64(launch.packed_value_raw)
                        .u64(launch.packed_query)
                        .u64(launch.packed_context)
                        .u64(launch.tokens)
                        .i32(launch.tokens_i32);
                    if !batch_decode.as_ref().is_some_and(|batch| batch.is_fixed()) {
                        replay_key = replay_key
                            .u64(replay_envelope.sequence_capacity_tokens)
                            .i32(replay_envelope.table_capacity_entries)
                            .u64(launch.path.replay_id());
                    }
                }
                replay_key = replay_key.boolean(row_parts.ordered.is_some());
                if row_parts.tiled() {
                    replay_key = replay_key
                        .bytes(b"ordered_tile")
                        .u64(tile_offset)
                        .u64(tile_bytes)
                        .u64(tile_prepares);
                }
                for &(first, count) in &row_parts.parts {
                    replay_key = replay_key.u64(first).i32(count);
                }
                replay_key.finish()
            });
        Ok(replay_key)
    }
}
