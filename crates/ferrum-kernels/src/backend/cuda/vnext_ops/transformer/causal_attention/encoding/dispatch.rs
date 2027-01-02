//! Select independent, packed or fixed-capacity decode and account for physical work.

use super::*;

impl AttentionPlan {
    pub(super) fn upstream_work(
        &self,
        q8act: Option<&PreparedAttentionProjections<'_>>,
        packed: Option<PackedCausalAttentionLaunch>,
        launches: &[CausalAttentionLaunch],
    ) -> Result<(u64, u64, u64), String> {
        let total_tokens = self.total_tokens;
        let rows = if packed.is_some() {
            vec![total_tokens]
        } else {
            launches.iter().map(|l| l.tokens).collect()
        };
        rows.into_iter()
            .try_fold((0u64, 0u64, 0u64), |(d, t, r), rows| {
                let (extra, transfers, reduction) = q8act
                    .map(|p| p.upstream_work(rows as u32))
                    .transpose()?
                    .unwrap_or_default();
                Ok::<_, String>((
                    d.checked_add(extra)
                        .ok_or("causal upstream dispatch overflow")?,
                    t.checked_add(transfers)
                        .ok_or("causal upstream transfers overflow")?,
                    r.checked_add(reduction)
                        .ok_or("causal upstream dispatch reduction overflow")?,
                ))
            })
    }

    pub(super) fn decode(
        &self,
        launches: &[CausalAttentionLaunch],
        mut packed: Option<PackedCausalAttentionLaunch>,
        independent_sequence_kv: bool,
    ) -> Result<DecodePlan, String> {
        let Self {
            semantics,
            precision,
            shape,
            total_tokens,
            binding_layout,
            layout,
            packed_decode_prepare_gate,
            decode_attention_grouping,
            causal_decode_kv_reuse,
            ..
        } = *self;
        let compute_operation = launches
            .first()
            .map(|launch| launch.path)
            .filter(|path| launches.iter().all(|launch| launch.path == *path))
            .map(CausalAttentionKernelPath::operation)
            .unwrap_or(COMPUTE_MIXED_OPERATION);
        let adjacent_qsa_decodes = if semantics == CausalAttentionSemantics::QsaWithinBudgetMrope
            && independent_sequence_kv
            && packed.is_some_and(|p| p.shared_rotary.is_some())
            && launches.len() <= u16::MAX as usize
            && total_tokens > launches.len() as u64
        {
            launches
                .windows(2)
                .filter(|p| adjacent_qsa_decode(&p[0], &p[1]))
                .count() as u64
        } else {
            0
        };
        if let Some(packed) = &mut packed {
            packed.parallel_attention = !semantics.is_mrope() || independent_sequence_kv;
            packed.group_mixed_qsa_decode = adjacent_qsa_decodes > 0;
        }
        let packed_enabled = packed.is_some();
        let batch_decode = if semantics.uses_sequence_local_attention() {
            None
        } else {
            batch_decode::PreparedBatchDecode::for_launches(
                launches,
                packed_enabled,
                binding_layout,
                shape,
                layout,
                packed_decode_prepare_gate,
                independent_sequence_kv,
                decode_attention_grouping,
                causal_decode_kv_reuse,
            )?
        };
        let explicit_decode = if packed_enabled
            && semantics == CausalAttentionSemantics::ExplicitRope
            && precision == CausalPrecision::F16
        {
            explicit_decode::PreparedExplicitDecode::for_launches(
                launches,
                binding_layout,
                independent_sequence_kv,
            )?
        } else {
            None
        };
        let compute_operation = if batch_decode.as_ref().is_some_and(|batch| batch.is_fixed()) {
            COMPUTE_FIXED_OPERATION
        } else {
            compute_operation
        };
        Ok(DecodePlan {
            packed,
            independent_sequence_kv,
            adjacent_qsa_decodes,
            batch_decode,
            explicit_decode,
            compute_operation,
        })
    }

    pub(super) fn dispatch(
        &self,
        functions: &CausalAttentionFunctions,
        invocation: &BatchedOperationInvocation<'_, CudaDeviceBuffer>,
        shared: &SharedRegions,
        launches: &[CausalAttentionLaunch],
        decode: &DecodePlan,
        q8act: Option<&PreparedAttentionProjections<'_>>,
        upstream_work: (u64, u64, u64),
    ) -> Result<DispatchPlan, String> {
        let Self {
            shape,
            semantics,
            projection,
            total_tokens,
            binding_layout,
            participant_count,
            ..
        } = *self;
        let token_ranges = invocation.participant_token_ranges();
        let packed = decode.packed;
        let packed_enabled = packed.is_some();
        let independent_sequence_kv = decode.independent_sequence_kv;
        let adjacent_qsa_decodes = decode.adjacent_qsa_decodes;
        let compute_dispatch_count = if let Some(batch) = &decode.batch_decode {
            batch.dispatch_count(launches, shape.output_gate, shape.post_attention_norm)
        } else if let Some(batch) = &decode.explicit_decode {
            batch.dispatch_count(shape.output_gate, shape.post_attention_norm)
        } else if semantics == CausalAttentionSemantics::QsaWithinBudgetMrope
            && packed_enabled
            && independent_sequence_kv
            && packed_fallback_launch(launches, binding_layout)?.is_some()
        {
            physical_dispatch_count(
                launches.iter().map(|l| l.path),
                shape.output_gate,
                shape.post_attention_norm,
                true,
                None,
            ) + if packed.and_then(|p| p.shared_rotary).is_none() {
                launches.len() as u64 - 1
            } else {
                0
            }
        } else if semantics.uses_sequence_local_attention() {
            let local = sequence_local_dispatch_count(
                launches.iter().map(|l| l.path),
                shape.output_gate,
                shape.post_attention_norm,
                packed_enabled,
            );
            if packed.is_some_and(|p| p.group_mixed_qsa_decode) {
                local - adjacent_qsa_decodes * (2 + u64::from(shape.output_gate))
            } else {
                local
            }
        } else {
            physical_dispatch_count(
                launches.iter().map(|launch| launch.path),
                shape.output_gate,
                shape.post_attention_norm,
                packed_enabled,
                None,
            )
        };
        let compute_dispatch_count = if shape.qsa && !shape.mxfp8 {
            // QSA omits input RMS and residual. With MXFP8, two dynamic input
            // conversions replace those dispatches (once per packed batch or sequence).
            compute_dispatch_count
                .checked_sub(
                    2 * if packed_enabled {
                        1
                    } else {
                        launches.len() as u64
                    },
                )
                .ok_or_else(|| "QSA dispatch count underflow".to_owned())?
        } else {
            compute_dispatch_count
        };
        let compact = projection.compact();
        let extra_rounds = if compact[..3].contains(&true) && compact[..3].contains(&false) {
            if packed_enabled {
                1
            } else {
                launches.len() as u64
            }
        } else {
            0
        };
        let compute_dispatch_count = compute_dispatch_count
            .checked_add(extra_rounds)
            .ok_or("MXFP8 dispatch count overflow")?;
        let projection_extra = if packed_enabled {
            native_projection_extra_dispatches(shared, total_tokens)?
        } else {
            launches.iter().try_fold(0_u64, |total, launch| {
                total
                    .checked_add(native_projection_extra_dispatches(shared, launch.tokens)?)
                    .ok_or_else(|| "causal projection dispatch count overflows".to_owned())
            })?
        };
        let pack_dispatches = if packed_enabled {
            q8act.map_or(Ok(0), |p| p.pack_count(total_tokens as u32))?
        } else {
            launches.iter().try_fold(0_u64, |n, launch| {
                n.checked_add(q8act.map_or(Ok(0), |p| p.pack_count(launch.tokens as u32))?)
                    .ok_or_else(|| "causal Q8act pack dispatch count overflows".to_owned())
            })?
        };
        let compute_dispatch_count = compute_dispatch_count
            .checked_add(projection_extra)
            .and_then(|count| count.checked_add(pack_dispatches))
            .ok_or_else(|| "causal compute dispatch count overflows".to_owned())?;

        let compute_dispatch_count = PreparedAttentionProjections::adjust_upstream_dispatch_count(
            compute_dispatch_count,
            upstream_work.0,
            upstream_work.2,
        )?;
        let dense = [
            (
                &shared.query_weight,
                shape.query_projection_features,
                shape.hidden_size,
            ),
            (&shared.key_weight, shape.kv_features, shape.hidden_size),
            (&shared.value_weight, shape.kv_features, shape.hidden_size),
            (
                &shared.output_weight,
                shape.hidden_size,
                shape.query_features,
            ),
        ]
        .into_iter()
        .filter(|(weight, _, _)| matches!(weight, SharedProjectionWeight::F16 { .. }));
        let dense_projections = dense.clone().count() as u64;
        let row_parts = transformer::ProjectionRows::new(
            &functions.ordered_rows,
            functions.participant_prefill && packed_enabled && dense_projections > 0,
            total_tokens,
            participant_count,
            token_ranges.iter().map(|r| r.immediate_token_range()),
        )?;
        let tile_prepares = dense
            .filter(|(_, outputs, inputs)| {
                row_parts.tiled() && transformer::ordered_rows::supports_shape(*outputs, *inputs)
            })
            .count() as u64;
        let compute_dispatch_count = compute_dispatch_count
            .checked_add(dense_projections * row_parts.parts.len().saturating_sub(1) as u64)
            .and_then(|count| count.checked_add(tile_prepares))
            .ok_or("causal projection dispatch count overflow")?;
        Ok(DispatchPlan {
            compute_dispatch_count,
            row_parts,
            tile_prepares,
        })
    }
}
