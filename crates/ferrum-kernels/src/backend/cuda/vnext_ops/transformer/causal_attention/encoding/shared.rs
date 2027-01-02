//! Validate the batch ABI, size workspace and bind regions shared by the wave.

use super::*;

pub(super) fn validate_batch(
    invocation: &BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    functions: &CausalAttentionFunctions,
    semantics: CausalAttentionSemantics,
    precision: CausalPrecision,
    decode_attention_grouping: CausalDecodeAttentionGrouping,
    execution_context_limit: Option<usize>,
    #[cfg(feature = "vllm-marlin")] projection_runtime: Option<MarlinProjectionRuntime>,
) -> Result<(CausalAttentionShape, CausalProjection), String> {
    let first = &invocation.participants()[0];
    let shape = CausalAttentionShape::from_attributes_for_execution(
        first.attributes(),
        semantics,
        decode_attention_grouping,
        execution_context_limit,
        functions.qsa_prefill.is_some(),
    )?;
    let projection = CausalProjection::for_operation(
        first.bindings(),
        semantics.projection_ports(),
        functions.weight_support,
        shape.qsa && shape.mxfp8,
        #[cfg(feature = "vllm-marlin")]
        projection_runtime,
    )?;
    validate_signature(first, shape, semantics, precision)?;
    for participant in &invocation.participants()[1..] {
        if CausalAttentionShape::from_attributes_for_execution(
            participant.attributes(),
            semantics,
            decode_attention_grouping,
            execution_context_limit,
            functions.qsa_prefill.is_some(),
        )? != shape
        {
            return Err("CUDA causal attention participant attributes disagree".to_owned());
        }
        let other = CausalProjection::for_operation(
            participant.bindings(),
            semantics.projection_ports(),
            functions.weight_support,
            shape.qsa && shape.mxfp8,
            #[cfg(feature = "vllm-marlin")]
            projection_runtime,
        )?;
        if other.replay_tag() != projection.replay_tag() || other.compact() != projection.compact()
        {
            return Err("CUDA causal attention participants use different projection ABIs".into());
        }
        validate_signature(participant, shape, semantics, precision)?;
    }
    Ok((shape, projection))
}

impl AttentionPlan {
    pub(super) fn new(
        invocation: &BatchedOperationInvocation<'_, CudaDeviceBuffer>,
        functions: &CausalAttentionFunctions,
        semantics: CausalAttentionSemantics,
        precision: CausalPrecision,
        shape: CausalAttentionShape,
        projection: CausalProjection,
        attention_policy: AttentionExecutionPolicy,
        packed_decode_prepare_gate: bool,
        decode_attention_grouping: CausalDecodeAttentionGrouping,
        causal_decode_kv_reuse: ferrum_types::CausalDecodeKvReuse,
        q8act: Option<&PreparedAttentionProjections<'_>>,
    ) -> Result<Self, String> {
        let total_tokens = invocation.work_shape().immediate_tokens();
        let layout = ScratchLayout::for_participants(
            shape,
            total_tokens,
            invocation.participants().len(),
            projection,
            attention_policy,
        )?;
        let binding_layout = BindingLayout::new(shape, invocation.participants().len())?;
        let required_bytes = q8act.map_or(Ok(layout.required_bytes), |plan| {
            plan.required_bytes(layout.required_bytes, total_tokens)
        })?;
        let cuda = shape.cuda_shape()?;
        let token_ranges = invocation.participant_token_ranges();
        if token_ranges.len() != invocation.participants().len() {
            return Err("CUDA causal attention participant ranges are incomplete".to_owned());
        }
        let input_packed =
            transformer::token_binding_is_packed(invocation, ResolvedValueRole::Input, 0)?;
        let output_packed =
            transformer::token_binding_is_packed(invocation, ResolvedValueRole::Output, 0)?;
        let participant_count = u32::try_from(invocation.participants().len())
            .map_err(|_| "CUDA causal attention participant count exceeds u32".to_owned())?;
        let tile_bytes = shape.tile_bytes(
            input_packed
                && output_packed
                && total_tokens == u64::from(participant_count)
                && functions.ordered_rows.tiled(participant_count),
        );
        let (tile_offset, required_bytes) =
            transformer::ordered_rows::tile_layout(required_bytes, tile_bytes)?;
        Ok(Self {
            semantics,
            precision,
            shape,
            projection,
            attention_policy,
            packed_decode_prepare_gate,
            decode_attention_grouping,
            causal_decode_kv_reuse,
            total_tokens,
            participant_count,
            layout,
            binding_layout,
            cuda,
            input_packed,
            output_packed,
            tile_offset,
            tile_bytes,
            required_bytes,
        })
    }

    pub(super) fn shared_work(
        &self,
        invocation: &BatchedOperationInvocation<'_, CudaDeviceBuffer>,
        q8act: Option<&PreparedAttentionProjections<'_>>,
    ) -> Result<SharedWork, String> {
        let Self {
            shape,
            semantics,
            precision,
            binding_layout,
            input_packed,
            output_packed,
            required_bytes,
            total_tokens,
            decode_attention_grouping,
            ..
        } = *self;
        let token_ranges = invocation.participant_token_ranges();
        let mut compute_regions = Vec::new();
        let [q, k, v, o] = semantics.projection_ports();
        let shared = SharedRegions {
            input_norm: (!shape.qsa)
                .then(|| push_shared_weight(&mut compute_regions, invocation, 1))
                .transpose()?,
            query_weight: push_shared_projection_weight(
                &mut compute_regions,
                invocation,
                q,
                &[shape.query_projection_features, shape.hidden_size],
            )?,
            key_weight: push_shared_projection_weight(
                &mut compute_regions,
                invocation,
                k,
                &[shape.kv_features, shape.hidden_size],
            )?,
            value_weight: push_shared_projection_weight(
                &mut compute_regions,
                invocation,
                v,
                &[shape.kv_features, shape.hidden_size],
            )?,
            output_weight: push_shared_projection_weight(
                &mut compute_regions,
                invocation,
                o,
                &[shape.hidden_size, shape.query_features],
            )?,
            query_norm: push_shared_weight(&mut compute_regions, invocation, o + 1)?,
            key_norm: push_shared_weight(&mut compute_regions, invocation, o + 2)?,
            post_attention_norm: semantics
                .has_post_attention_norm()
                .then(|| push_shared_weight(&mut compute_regions, invocation, 9))
                .transpose()?,
            scratch: {
                let index = compute_regions.len();
                compute_regions.push(transformer::shared_scratch_region(
                    invocation,
                    required_bytes,
                )?);
                index
            },
            binding: {
                let index = compute_regions.len();
                compute_regions.push(transformer::shared_binding_region(
                    invocation,
                    binding_layout.required_bytes,
                )?);
                index
            },
        };

        if let Some(plan) = q8act {
            for (role, weight) in [
                (ProjectionRole::CausalQuery, &shared.query_weight),
                (ProjectionRole::CausalKey, &shared.key_weight),
                (ProjectionRole::CausalValue, &shared.value_weight),
                (ProjectionRole::CausalOutput, &shared.output_weight),
            ] {
                if let SharedProjectionWeight::Native(matrix) = weight {
                    plan.validate_parts(role, &matrix.parts)?;
                } else if plan.projection(role)?.has_staged_leaf() {
                    return Err("staged causal projection is not a native matrix".into());
                }
            }
        }

        // Fixed-capacity replay also applies to a single decode row. Its current
        // length must select V1/V2 through device bindings, just as it does for a
        // larger batch, without replacing the program at a partition boundary.
        let fixed_decode = matches!(
            decode_attention_grouping,
            CausalDecodeAttentionGrouping::FixedCapacity
                | CausalDecodeAttentionGrouping::FixedExecutionCapacity
        ) && !semantics.uses_sequence_local_attention()
            && !shape.int8_kv
            && token_ranges
                .iter()
                .all(|range| range.immediate_tokens() == 1);
        let packed = if input_packed
            && output_packed
            && (invocation.participants().len() > 1 || fixed_decode)
        {
            let input_region = compute_regions.len();
            compute_regions.push(transformer::shared_token_region(
                invocation,
                ResolvedValueRole::Input,
                0,
                precision.hidden(),
                total_tokens,
            )?);
            let output_region = compute_regions.len();
            compute_regions.push(transformer::shared_token_region(
                invocation,
                ResolvedValueRole::Output,
                0,
                precision.hidden(),
                total_tokens,
            )?);
            let shared_rotary = if semantics == CausalAttentionSemantics::QsaWithinBudgetMrope
                && transformer::token_binding_is_packed(
                    invocation,
                    ResolvedValueRole::Input,
                    semantics.input_count() - 1,
                )? {
                let offsets = compute_regions.len();
                compute_regions.push(transformer::shared_token_region(
                    invocation,
                    ResolvedValueRole::Input,
                    semantics.input_count() - 1,
                    ElementType::I32,
                    total_tokens,
                )?);
                let attrs = invocation.participants()[0].attributes();
                let pairs = |name| checked_i32(unsigned_attribute(attrs, name)?, name);
                Some(RotarySource::ThreeAxis {
                    offsets,
                    height: pairs("mrope_height_pairs")?,
                    width: pairs("mrope_width_pairs")?,
                })
            } else {
                None
            };
            Some(PackedCausalAttentionLaunch {
                parallel_attention: true,
                group_mixed_qsa_decode: false,
                shared_rotary,
                input_region,
                output_region,
                tokens: total_tokens,
                tokens_i32: checked_i32(total_tokens, "packed causal attention token count")?,
            })
        } else {
            None
        };
        Ok(SharedWork {
            compute_regions,
            shared,
            packed,
        })
    }

    pub(super) fn prepare_upstream(
        &self,
        invocation: &BatchedOperationInvocation<'_, CudaDeviceBuffer>,
        q8act: Option<&mut PreparedAttentionProjections<'_>>,
        compute_regions: &[CudaBufferRegion],
        shared: &SharedRegions,
        packed: Option<PackedCausalAttentionLaunch>,
        launches: &[CausalAttentionLaunch],
    ) -> Result<(), String> {
        let Self {
            total_tokens,
            layout,
            ..
        } = *self;
        if let Some(plan) = q8act.filter(|p| p.is_upstream()) {
            let rows = if packed.is_some() {
                vec![total_tokens]
            } else {
                launches.iter().map(|l| l.tokens).collect()
            };
            for rows in rows {
                for (role, weight, input, output) in [
                    (
                        ProjectionRole::CausalQuery,
                        &shared.query_weight,
                        layout.normalized,
                        layout.query_raw,
                    ),
                    (
                        ProjectionRole::CausalKey,
                        &shared.key_weight,
                        layout.normalized,
                        layout.key_raw,
                    ),
                    (
                        ProjectionRole::CausalValue,
                        &shared.value_weight,
                        layout.normalized,
                        layout.value_raw,
                    ),
                    (
                        ProjectionRole::CausalOutput,
                        &shared.output_weight,
                        layout.context,
                        layout.projected,
                    ),
                ] {
                    if let SharedProjectionWeight::Native(matrix) = weight {
                        plan.prepare_upstream_projection(
                            invocation,
                            role,
                            &matrix.parts,
                            &compute_regions[matrix.first_region
                                ..matrix.first_region + weights::region_count(&matrix.parts)],
                            &compute_regions[shared.scratch],
                            input,
                            output,
                            u32::try_from(rows).map_err(|_| "causal rows exceed u32")?,
                        )?;
                    } else if plan.projection(role)?.has_staged_leaf() {
                        return Err(
                            "upstream causal attention requires native physical projections".into(),
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
