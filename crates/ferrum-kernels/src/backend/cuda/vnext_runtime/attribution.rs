//! Validate declared work and attribute actual dispatch and dependency counts.

use super::*;

pub(super) fn cuda_submission_attribution(
    command_phases: &[ferrum_runtime::DeviceCommandPhase],
    command_node_indices: &[Option<u32>],
    commands: &[CudaDeviceCommand],
    execution_paths: &[DeviceExecutionPath],
    reusable_graph_node_counts: Option<&[Option<u64>]>,
    replayed_segments: Vec<DeviceReplayedSegmentAttribution>,
    observed_dependencies: Option<&[Option<CudaDependencyWork>]>,
) -> Result<DeviceSubmissionAttribution, CudaDeviceRuntimeError> {
    if command_phases.len() != commands.len()
        || command_node_indices.len() != commands.len()
        || execution_paths.len() != commands.len()
        || reusable_graph_node_counts.is_some_and(|counts| counts.len() != commands.len())
        || observed_dependencies.is_some_and(|work| work.len() != commands.len())
    {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA command attribution differs from its submitted batch",
        ));
    }
    let rows = commands
        .iter()
        .enumerate()
        .map(|(command_index, command)| {
            let command_index = u32::try_from(command_index)
                .map_err(|_| CudaDeviceRuntimeError::contract("CUDA command index exceeds u32"))?;
            let native_op_id =
                DeviceNativeOperationId::new(command.operation).ok_or_else(|| {
                    CudaDeviceRuntimeError::contract(
                        "CUDA command attribution has a non-portable native operation identity",
                    )
                })?;
            let observed = observed_dependencies.and_then(|work| work[command_index as usize]);
            let (compute, transfer, dependency) = match (command.work_declaration(), observed) {
                (CudaWorkDeclaration::Static, None) => (
                    command.compute_dispatch_count,
                    command.transfer_command_count,
                    0,
                ),
                (CudaWorkDeclaration::ConditionalDependency, Some(work)) => {
                    validate_conditional_dependency(
                        command,
                        command_phases[command_index as usize],
                        command_node_indices[command_index as usize],
                        execution_paths[command_index as usize],
                        reusable_graph_node_counts
                            .and_then(|counts| counts[command_index as usize]),
                    )?;
                    work.counts()
                }
                _ => {
                    return Err(CudaDeviceRuntimeError::contract(
                        "CUDA observed dependency work differs from its declaration",
                    ))
                }
            };
            if let Some(work) = command.tensor_work {
                validate_tensor_command(command)?;
                if execution_paths[command_index as usize] != DeviceExecutionPath::Eager
                    || reusable_graph_node_counts
                        .and_then(|counts| counts[command_index as usize])
                        .is_some()
                    || dependency != 0
                {
                    return Err(CudaDeviceRuntimeError::contract(
                        "CUDA tensor work cannot use token replay attribution",
                    ));
                }
                return DeviceNativeWorkAttribution::with_logical_work(
                    command_index,
                    command_node_indices[command_index as usize],
                    command_phases[command_index as usize],
                    native_op_id,
                    DeviceExecutionPath::Eager,
                    work,
                    compute,
                    transfer,
                )
                .ok_or_else(|| {
                    CudaDeviceRuntimeError::contract("invalid CUDA tensor attribution")
                });
            }
            DeviceNativeWorkAttribution::with_participant_range_and_dependencies(
                command_index,
                command_node_indices[command_index as usize],
                command_phases[command_index as usize],
                native_op_id,
                execution_paths[command_index as usize],
                command.batching_form,
                command.participant_start,
                command.participant_count,
                command.token_count,
                compute,
                transfer,
                reusable_graph_node_counts.and_then(|counts| counts[command_index as usize]),
                dependency,
            )
            .ok_or_else(|| {
                CudaDeviceRuntimeError::contract(
                    "CUDA command attribution has invalid native work metadata",
                )
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    DeviceSubmissionAttribution::with_replayed_segments(rows, replayed_segments).ok_or_else(|| {
        CudaDeviceRuntimeError::contract("CUDA submission attribution is empty or unordered")
    })
}

pub(super) fn validate_conditional_dependency(
    command: &CudaDeviceCommand,
    phase: ferrum_runtime::DeviceCommandPhase,
    node_index: Option<u32>,
    execution_path: DeviceExecutionPath,
    graph_nodes: Option<u64>,
) -> Result<(), CudaDeviceRuntimeError> {
    use ferrum_runtime::DeviceCommandPhase;
    if command.tensor_work.is_some()
        || command.tensor_transfer.is_some()
        || phase != DeviceCommandPhase::DynamicBinding
        || node_index.is_some()
        || execution_path != DeviceExecutionPath::Eager
        || graph_nodes.is_some()
        || command.batching_form != DeviceBatchingForm::Scalar
        || command.participant_start != 0
        || command.participant_count != 0
        || command.token_count != 0
        || command.compute_dispatch_count != 0
        || command.transfer_command_count != 0
        || command.replay_key.is_some()
        || command.reusable_address_scope.is_some()
        || command.reusable_execution.is_some()
        || command.program_binding_patch.is_some()
        || !command.completion_checks.is_empty()
    {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA conditional dependency must remain an eager retained-plan prefix",
        ));
    }
    Ok(())
}

/// Validate encoded metadata before any enqueue. A conditional declaration
/// authorizes its eager dependency, but does not claim that a scan occurred.
pub(super) fn validate_cuda_submission_attribution(
    phases: &[ferrum_runtime::DeviceCommandPhase],
    node_indices: &[Option<u32>],
    commands: &[CudaDeviceCommand],
    paths: &[DeviceExecutionPath],
    graph_counts: Option<&[Option<u64>]>,
) -> Result<(), CudaDeviceRuntimeError> {
    if phases.len() != commands.len()
        || node_indices.len() != commands.len()
        || paths.len() != commands.len()
        || graph_counts.is_some_and(|counts| counts.len() != commands.len())
        || commands.is_empty()
    {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA command attribution differs from its submitted batch",
        ));
    }
    for (index, command) in commands.iter().enumerate() {
        let native_op_id = DeviceNativeOperationId::new(command.operation).ok_or_else(|| {
            CudaDeviceRuntimeError::contract(
                "CUDA command attribution has a non-portable native operation identity",
            )
        })?;
        let command_index = u32::try_from(index)
            .map_err(|_| CudaDeviceRuntimeError::contract("CUDA command index exceeds u32"))?;
        let graph_nodes = graph_counts.and_then(|counts| counts[index]);
        if command.work_declaration() == CudaWorkDeclaration::ConditionalDependency {
            validate_conditional_dependency(
                command,
                phases[index],
                node_indices[index],
                paths[index],
                graph_nodes,
            )?;
        } else if let Some(work) = command.tensor_work {
            validate_tensor_command(command)?;
            if paths[index] != DeviceExecutionPath::Eager
                || graph_nodes.is_some()
                || DeviceNativeWorkAttribution::with_logical_work(
                    command_index,
                    node_indices[index],
                    phases[index],
                    native_op_id,
                    paths[index],
                    work,
                    command.compute_dispatch_count,
                    command.transfer_command_count,
                )
                .is_none()
            {
                return Err(CudaDeviceRuntimeError::contract(
                    "invalid CUDA eager tensor attribution",
                ));
            }
        } else if DeviceNativeWorkAttribution::with_participant_range(
            command_index,
            node_indices[index],
            phases[index],
            native_op_id,
            paths[index],
            command.batching_form,
            command.participant_start,
            command.participant_count,
            command.token_count,
            command.compute_dispatch_count,
            command.transfer_command_count,
            graph_nodes,
        )
        .is_none()
        {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA command attribution has invalid native work metadata",
            ));
        }
    }
    Ok(())
}
