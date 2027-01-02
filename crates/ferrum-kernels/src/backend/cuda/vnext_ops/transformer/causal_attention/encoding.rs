//! Encode one validated wave. Bindings-only submissions stop before compute planning.

use super::*;
use crate::backend::cuda::vnext_ops::transformer;

mod dispatch;
mod participants;
mod replay;
mod shared;

/// Geometry and policies shared by region selection, dispatch accounting and replay.
struct AttentionPlan {
    semantics: CausalAttentionSemantics,
    precision: CausalPrecision,
    shape: CausalAttentionShape,
    projection: CausalProjection,
    attention_policy: AttentionExecutionPolicy,
    packed_decode_prepare_gate: bool,
    decode_attention_grouping: CausalDecodeAttentionGrouping,
    causal_decode_kv_reuse: ferrum_types::CausalDecodeKvReuse,
    total_tokens: u64,
    participant_count: u32,
    layout: ScratchLayout,
    binding_layout: BindingLayout,
    cuda: CudaCausalAttentionShape,
    input_packed: bool,
    output_packed: bool,
    tile_offset: u64,
    tile_bytes: u64,
    required_bytes: u64,
}

struct SharedWork {
    compute_regions: Vec<CudaBufferRegion>,
    shared: SharedRegions,
    packed: Option<PackedCausalAttentionLaunch>,
}

struct Participants {
    launches: Vec<CausalAttentionLaunch>,
    compute_fence_dependencies: Vec<CudaBufferRegion>,
    independent_sequence_kv: bool,
    payloads: BindingPayloads,
}

struct BindingPayloads {
    binding_regions: Vec<CudaBufferRegion>,
    host_storage: Vec<Box<[u8]>>,
    bindings: Vec<CausalAttentionBinding>,
}

struct BindingCommand {
    binding_command: CudaDeviceCommand,
    has_compiled_program_slot: bool,
    numerical_status: Option<(CudaBufferRegion, Vec<u64>)>,
}

struct DecodePlan {
    packed: Option<PackedCausalAttentionLaunch>,
    independent_sequence_kv: bool,
    adjacent_qsa_decodes: u64,
    batch_decode: Option<batch_decode::PreparedBatchDecode>,
    explicit_decode: Option<explicit_decode::PreparedExplicitDecode>,
    compute_operation: &'static str,
}

struct DispatchPlan {
    compute_dispatch_count: u64,
    row_parts: transformer::ProjectionRows,
    tile_prepares: u64,
}

pub(super) fn encode_attention(
    functions: &CausalAttentionFunctions,
    provider_fingerprint: &str,
    attention_policy: AttentionExecutionPolicy,
    program_binding_upload_strategy: ProgramBindingUploadStrategy,
    packed_decode_prepare_gate: bool,
    decode_attention_grouping: CausalDecodeAttentionGrouping,
    causal_decode_kv_reuse: ferrum_types::CausalDecodeKvReuse,
    execution_context_limit: Option<usize>,
    semantics: CausalAttentionSemantics,
    precision: CausalPrecision,
    operation_id: &str,
    #[cfg(feature = "vllm-marlin")] projection_runtime: Option<MarlinProjectionRuntime>,
    invocation: BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    target: EncodingTarget,
    segment_declaration: Option<&mut Option<ferrum_runtime::SegmentBindingDeclaration>>,
) -> Result<Encoding<CudaDeviceCommand>, String> {
    let mut segment_validations = segment_declaration.as_ref().map(|_| Vec::new());
    if invocation.participants().is_empty() || invocation.operation().id.as_str() != operation_id {
        return Err("CUDA causal attention received another or empty operation".to_owned());
    }
    let q8act = functions
        .q8act
        .as_ref()
        .filter(|_| functions.upstream.is_none())
        .map(|_| {
            PreparedAttentionProjections::from_invocation(
                Q8ActAttentionProfile::Causal,
                &invocation,
            )
        })
        .transpose()?;

    let q8act = if let Some(runtime) = &functions.upstream {
        Some(PreparedAttentionProjections::from_upstream_invocation(
            Q8ActAttentionProfile::Causal,
            &invocation,
            runtime.clone(),
            target.projection_preparation(),
        )?)
    } else {
        q8act
    };
    let mut q8act = q8act;
    let (shape, projection) = shared::validate_batch(
        &invocation,
        functions,
        semantics,
        precision,
        decode_attention_grouping,
        execution_context_limit,
        #[cfg(feature = "vllm-marlin")]
        projection_runtime,
    )?;
    let program_binding = invocation.program_binding().cloned();
    let plan = AttentionPlan::new(
        &invocation,
        functions,
        semantics,
        precision,
        shape,
        projection,
        attention_policy,
        packed_decode_prepare_gate,
        decode_attention_grouping,
        causal_decode_kv_reuse,
        q8act.as_ref(),
    )?;
    let SharedWork {
        mut compute_regions,
        shared,
        packed,
    } = plan.shared_work(&invocation, q8act.as_ref())?;
    let Participants {
        launches,
        compute_fence_dependencies,
        independent_sequence_kv,
        payloads,
    } = plan.bind_participants(&invocation, &mut compute_regions, &shared, packed)?;
    let BindingCommand {
        binding_command,
        has_compiled_program_slot,
        numerical_status,
    } = plan.binding_command(
        program_binding,
        program_binding_upload_strategy,
        payloads,
        &launches,
        &compute_regions[shared.binding],
    )?;
    plan.prepare_upstream(
        &invocation,
        q8act.as_mut(),
        &compute_regions,
        &shared,
        packed,
        &launches,
    )?;

    let upstream_bindings = q8act
        .as_ref()
        .map(|projections| projections.upstream_bindings(&invocation, segment_validations.as_mut()))
        .transpose()?
        .unwrap_or_default();
    if target == EncodingTarget::BindingsOnly {
        if !has_compiled_program_slot {
            return Err("binding-only attention encoding requires a compiled slot".into());
        }
        let bindings = upstream_bindings.into_iter().fold(
            EncodedReusableExecutionBindings::empty().with_program_binding(binding_command),
            |encoded, dependency| encoded.with_retained_plan_dependency(dependency),
        );
        return Ok(Encoding::Bindings(bindings));
    }

    let q8act = q8act.map(PreparedAttentionProjections::into_owned);
    let upstream_work = plan.upstream_work(q8act.as_ref(), packed, &launches)?;
    let decode = plan.decode(&launches, packed, independent_sequence_kv)?;
    if let Some(declaration) = segment_declaration {
        *declaration = segment_bindings::declare(
            &invocation,
            shape,
            precision,
            attention_policy,
            &launches,
            decode
                .batch_decode
                .as_ref()
                .is_some_and(|batch| batch.is_fixed()),
            program_binding_upload_strategy,
            segment_validations.unwrap_or_default(),
        )?;
    }
    let dispatch = plan.dispatch(
        functions,
        &invocation,
        &shared,
        &launches,
        &decode,
        q8act.as_ref(),
        upstream_work,
    )?;
    let replay_key = plan.replay_key(
        provider_fingerprint,
        &invocation,
        &shared,
        &launches,
        has_compiled_program_slot,
        &decode,
        &dispatch,
        q8act.as_ref(),
    )?;
    let DecodePlan {
        packed,
        batch_decode,
        explicit_decode,
        compute_operation,
        ..
    } = decode;
    let DispatchPlan {
        compute_dispatch_count,
        row_parts,
        ..
    } = dispatch;
    let AttentionPlan {
        total_tokens,
        participant_count,
        layout,
        binding_layout,
        cuda,
        tile_offset,
        tile_bytes,
        ..
    } = plan;
    let packed_enabled = packed.is_some();
    let split_prefill = !row_parts.parts.is_empty();
    let marlin_workspace_resets = if projection.workspace_bytes()? != 0 {
        if packed_enabled {
            1
        } else {
            launches.len() as u64
        }
    } else {
        0
    };
    let transfer_commands = upstream_work
        .1
        .checked_add(marlin_workspace_resets)
        .ok_or("causal workspace transfer count overflows")?;

    let functions = functions.clone();
    let enqueue_compute =
        move |stream: &CudaStream, blas: &CudaBlas, regions: &[CudaBufferRegion]| {
            if let Some(packed) = packed {
                let tiled = row_parts
                    .tiled()
                    .then(|| row_parts.with_tile(&regions[shared.scratch], tile_offset, tile_bytes))
                    .transpose()?;
                enqueue_packed_attention(
                    tiled.as_ref().unwrap_or(&row_parts),
                    stream,
                    blas,
                    &functions,
                    projection,
                    shape,
                    cuda,
                    layout,
                    binding_layout,
                    &shared,
                    q8act.as_ref(),
                    packed,
                    batch_decode.as_ref(),
                    explicit_decode.as_ref(),
                    &launches,
                    regions,
                )?;
            } else {
                for launch in &launches {
                    enqueue_attention(
                        stream,
                        blas,
                        &functions,
                        projection,
                        shape,
                        cuda,
                        layout,
                        &shared,
                        q8act.as_ref(),
                        *launch,
                        regions,
                    )?;
                }
            }
            Ok(())
        };
    let compute_command = match replay_key {
        Some(replay_key) => {
            CudaDeviceCommand::replayable_operation_with_blas_and_fence_dependencies(
                compute_operation,
                compute_regions,
                compute_fence_dependencies,
                replay_key,
                enqueue_compute,
            )
        }
        None => CudaDeviceCommand::operation_with_blas_and_fence_dependencies(
            compute_operation,
            compute_regions,
            compute_fence_dependencies,
            enqueue_compute,
        ),
    }
    .and_then(|command| {
        if !has_compiled_program_slot {
            if let Some((source, offsets)) = numerical_status {
                return command.with_numerical_status(
                    source,
                    offsets,
                    INT8_NUMERICAL_FAILURE_MASK,
                    false,
                );
            }
        }
        Ok(command)
    })
    .and_then(|command| {
        command.with_work_attribution(
            if packed_enabled && !split_prefill {
                DeviceBatchingForm::Packed
            } else if participant_count == 1 {
                DeviceBatchingForm::Scalar
            } else {
                DeviceBatchingForm::ParticipantLoop
            },
            participant_count,
            total_tokens,
            compute_dispatch_count,
            transfer_commands,
        )
    })
    .map_err(|error| error.to_string())?;

    let operation = attach_invocation_binding(
        EncodedDeviceOperation::compute(compute_command),
        binding_command,
        has_compiled_program_slot,
    );

    let operation = upstream_bindings
        .into_iter()
        .fold(operation, |op, binding| {
            op.with_retained_plan_dependency(binding)
        });
    Ok(Encoding::Full(operation))
}
