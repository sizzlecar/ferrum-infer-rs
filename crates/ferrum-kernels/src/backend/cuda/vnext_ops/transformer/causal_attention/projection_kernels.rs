//! Launch projection kernels using the declared weight representation and precision.

use super::*;

/// Keep an independently rounded BF16 copy for any fallback projection. The
/// compact and dense representations are both derived from the original input.
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_mxfp8(
    stream: &CudaStream,
    functions: &CausalAttentionFunctions,
    layout: ScratchLayout,
    scratch: u64,
    input: u64,
    rounded: u64,
    rows: i32,
    width: i32,
    compact: &[bool],
) -> Result<u64, CudaDeviceRuntimeError> {
    let mx = functions
        .mxfp8
        .as_ref()
        .ok_or_else(|| CudaDeviceRuntimeError::contract("QSA has no MXFP8 activation kernel"))?;
    if compact.contains(&true) {
        mx.pack(
            stream,
            input,
            layout.mxfp8_pointers(scratch, rows, width)?,
            rows,
            width,
        )?;
    }
    if compact.contains(&false) {
        mx.round(stream, input, rounded, rows, width)?;
        return Ok(rounded);
    }
    Ok(input)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_causal_qkv(
    row_parts: &super::super::ProjectionRows,
    stream: &CudaStream,
    blas: &CudaBlas,
    functions: &CausalAttentionFunctions,
    projection: CausalProjection,
    shared: &SharedRegions,
    q8act: Option<&PreparedAttentionProjections>,
    input: u64,
    outputs: [u64; 3],
    scratch: &CudaBufferRegion,
    #[cfg(feature = "vllm-marlin")] marlin_workspace: Option<
        &super::super::MarlinInvocationWorkspace<'_>,
    >,
    layout: ScratchLayout,
    regions: &[CudaBufferRegion],
    rows: i32,
    cuda: CudaCausalAttentionShape,
) -> Result<(), CudaDeviceRuntimeError> {
    let consume = |packed: Option<&PackedActivation>| {
        for (index, (role, weight, width, label)) in [
            (
                ProjectionRole::CausalQuery,
                &shared.query_weight,
                cuda.query_projection_features,
                "causal attention Q GEMM",
            ),
            (
                ProjectionRole::CausalKey,
                &shared.key_weight,
                cuda.kv_features,
                "causal attention K GEMM",
            ),
            (
                ProjectionRole::CausalValue,
                &shared.value_weight,
                cuda.kv_features,
                "causal attention V GEMM",
            ),
        ]
        .into_iter()
        .enumerate()
        {
            launch_causal_projection(
                row_parts,
                stream,
                blas,
                projection,
                weight,
                functions,
                input,
                outputs[index],
                scratch,
                #[cfg(feature = "vllm-marlin")]
                marlin_workspace,
                layout,
                regions,
                rows,
                width,
                cuda.hidden_size,
                label,
                q8act.map(|plan| (plan, role, packed)),
                functions.q8act.as_ref(),
            )?;
        }
        Ok(())
    };
    if let Some(plan) = q8act.filter(|p| !p.is_upstream_for_rows(rows as u32)) {
        let kernels = functions
            .q8act
            .as_ref()
            .ok_or_else(|| CudaDeviceRuntimeError::contract("Q8act QKV plan has no kernels"))?;
        let rows = u32::try_from(rows)
            .map_err(|_| CudaDeviceRuntimeError::contract("invalid QKV rows"))?;
        let k = u32::try_from(cuda.hidden_size)
            .map_err(|_| CudaDeviceRuntimeError::contract("invalid QKV K"))?;
        let required = plan
            .needs_pack(&[
                ProjectionRole::CausalQuery,
                ProjectionRole::CausalKey,
                ProjectionRole::CausalValue,
            ])
            .map_err(CudaDeviceRuntimeError::contract)?;
        let (workspace, bytes) = plan.workspace(scratch, layout.required_bytes, u64::from(rows))?;
        kernels.with_packed_input(stream, required, input, rows, k, workspace, bytes, consume)
    } else {
        consume(None)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_causal_projection(
    row_parts: &super::super::ProjectionRows,
    stream: &CudaStream,
    blas: &CudaBlas,
    projection: CausalProjection,
    weight: &SharedProjectionWeight,
    functions: &CausalAttentionFunctions,
    input: u64,
    output: u64,
    scratch: &CudaBufferRegion,
    #[cfg(feature = "vllm-marlin")] marlin_workspace: Option<
        &super::super::MarlinInvocationWorkspace<'_>,
    >,
    layout: ScratchLayout,
    regions: &[CudaBufferRegion],
    rows: i32,
    output_features: i32,
    input_features: i32,
    operation: &'static str,
    q8act: Option<(
        &PreparedAttentionProjections,
        ProjectionRole,
        Option<&PackedActivation>,
    )>,
    q8_kernels: Option<&Q8ActKernels>,
) -> Result<(), CudaDeviceRuntimeError> {
    let native = &functions.native;
    if let Some((plan, role, packed)) = q8act {
        if plan.is_upstream_for_rows(rows as u32)
            && matches!(weight, SharedProjectionWeight::Native(_))
        {
            return plan.launch_upstream(
                native,
                stream,
                role,
                input,
                output,
                u32::try_from(rows).map_err(|_| {
                    CudaDeviceRuntimeError::contract("invalid upstream causal rows")
                })?,
                u32::try_from(output_features).map_err(|_| {
                    CudaDeviceRuntimeError::contract("invalid upstream causal stride")
                })?,
                scratch,
                layout.required_bytes,
                layout
                    .transform_workspace
                    .map(|offset| scratch_pointer(scratch.device_ptr(), offset))
                    .transpose()?
                    .unwrap_or(0),
            );
        }
        let retained = plan
            .projection(role)
            .map_err(CudaDeviceRuntimeError::contract)?;
        if let SharedProjectionWeight::Native(matrix) = weight {
            let kernels = q8_kernels.ok_or_else(|| {
                CudaDeviceRuntimeError::contract("retained causal Q8act plan has no implementation")
            })?;
            let rows = u32::try_from(rows)
                .map_err(|_| CudaDeviceRuntimeError::contract("invalid causal projection rows"))?;
            let stride = u32::try_from(output_features)
                .map_err(|_| CudaDeviceRuntimeError::contract("invalid causal projection width"))?;
            let pointers = regions
                [matrix.first_region..matrix.first_region + weights::region_count(&matrix.parts)]
                .iter()
                .map(CudaBufferRegion::device_ptr)
                .collect::<Vec<_>>();
            let transform = layout
                .transform_workspace
                .map(|offset| scratch_pointer(scratch.device_ptr(), offset))
                .transpose()?
                .unwrap_or(0);
            return if let Some(packed) = packed {
                kernels.launch_with_packed(
                    native,
                    stream,
                    retained,
                    &matrix.parts,
                    &pointers,
                    input,
                    output,
                    rows,
                    stride,
                    Some(packed),
                    transform,
                )
            } else {
                let (workspace, bytes) =
                    plan.workspace(scratch, layout.required_bytes, u64::from(rows))?;
                kernels.launch(
                    native,
                    stream,
                    retained,
                    &matrix.parts,
                    &pointers,
                    input,
                    output,
                    rows,
                    stride,
                    workspace,
                    bytes,
                    transform,
                )
            };
        }
        if retained.has_staged_leaf() {
            return Err(CudaDeviceRuntimeError::contract(
                "staged causal leaf has no native physical projection",
            ));
        }
    }
    match *weight {
        SharedProjectionWeight::Mxfp8 { values, scales } => {
            let packed = layout.mxfp8_pointers(scratch.device_ptr(), rows, input_features)?;
            functions
                .mxfp8
                .as_ref()
                .ok_or_else(|| {
                    CudaDeviceRuntimeError::contract("native QSA weight has no MXFP8 projector")
                })?
                .project_packed(
                    stream,
                    [regions[values].device_ptr(), regions[scales].device_ptr()],
                    packed,
                    output,
                    [rows, output_features, input_features],
                    output_features,
                )
        }
        SharedProjectionWeight::Native(ref matrix) => native_matrix::launch(
            stream,
            native,
            &matrix.parts,
            &regions
                [matrix.first_region..matrix.first_region + weights::region_count(&matrix.parts)],
            input,
            output,
            rows,
            output_features,
            input_features,
            layout
                .transform_workspace
                .map(|offset| scratch_pointer(scratch.device_ptr(), offset))
                .transpose()?
                .unwrap_or(0),
        ),
        SharedProjectionWeight::F16 { region } => row_parts.launch(
            stream,
            blas,
            input,
            regions[region].device_ptr(),
            output,
            rows,
            output_features,
            input_features,
            operation,
        ),
        SharedProjectionWeight::Bf16 { region } => launch_gemm_bf16(
            blas,
            input,
            regions[region].device_ptr(),
            output,
            rows,
            output_features,
            input_features,
            operation,
        ),
        #[cfg(feature = "vllm-marlin")]
        SharedProjectionWeight::Marlin {
            packed_region,
            scales_region,
            zero_points_region,
            group_size,
            weight_type,
        } => {
            let runtime = match (projection, weight_type) {
                (CausalProjection::MarlinFp8 { runtime }, MarlinF16WeightType::E4M3Fn)
                | (CausalProjection::MarlinInt4 { runtime }, MarlinF16WeightType::U4)
                | (CausalProjection::MarlinInt4 { runtime }, MarlinF16WeightType::U4B8) => runtime,
                _ => {
                    return Err(CudaDeviceRuntimeError::contract(format!(
                        "{operation} Marlin weight type differs from its admitted projection ABI"
                    )))
                }
            };
            let workspace_offset = layout.projection_workspace.ok_or_else(|| {
                CudaDeviceRuntimeError::contract(format!(
                    "{operation} lacks its admitted Marlin lock workspace"
                ))
            })?;
            let workspace_bytes = runtime
                .workspace_bytes()
                .map_err(CudaDeviceRuntimeError::contract)?;
            let workspace_end = workspace_offset
                .checked_add(workspace_bytes)
                .ok_or_else(|| {
                    CudaDeviceRuntimeError::contract(format!(
                        "{operation} Marlin workspace range overflows"
                    ))
                })?;
            if workspace_end > scratch.length_bytes() {
                return Err(CudaDeviceRuntimeError::contract(format!(
                    "{operation} Marlin workspace exceeds causal-attention scratch"
                )));
            }
            marlin_workspace
                .ok_or_else(|| {
                    CudaDeviceRuntimeError::contract("missing invocation Marlin workspace")
                })?
                .launch(
                    weight_type,
                    input,
                    regions[packed_region].device_ptr(),
                    regions[scales_region].device_ptr(),
                    zero_points_region.map(|region| regions[region].device_ptr()),
                    output,
                    rows,
                    output_features,
                    input_features,
                    group_size,
                    operation,
                )
        }
    }
}
