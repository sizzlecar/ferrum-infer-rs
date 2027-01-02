//! Bind token, history, conditioning and output values to the compiled program.

use super::*;

#[derive(Debug, Clone)]
pub(super) struct VNextLanguageIoIds {
    pub(super) history_inputs: Vec<TokenHistoryInput>,
    pub(super) causal_inputs: Option<CausalInputSchema>,
    pub(super) token_input: ProgramValueId,
    pub(super) token_mask_input: ProgramValueId,
    pub(super) repetition_token_ids_input: ProgramValueId,
    pub(super) repetition_offsets_input: ProgramValueId,
    pub(super) repetition_penalty_input: ProgramValueId,
    logits_output: ProgramValueId,
    greedy_token_output: ProgramValueId,
}

pub(super) fn is_language_token_embedding_operation(operation_id: &str) -> bool {
    operation_id == TOKEN_EMBEDDING_OPERATION_ID
        || operation_id == TOKEN_EMBEDDING_F32_MASTER_OPERATION_ID
        || operation_id == ferrum_runtime::TOKEN_EMBEDDING_BF16_OPERATION_ID
}

pub(super) fn is_language_masked_argmax_operation(operation_id: &str) -> bool {
    operation_id == LAST_TOKEN_MASKED_ARGMAX_OPERATION_ID
        || operation_id == LAST_TOKEN_MASKED_ARGMAX_F32_OPERATION_ID
        || operation_id == ferrum_runtime::LAST_TOKEN_MASKED_ARGMAX_BF16_OPERATION_ID
}

#[derive(Debug, Clone)]
pub(super) struct VNextIoBinding {
    pub(super) history_inputs: Vec<BoundTokenHistoryInput>,
    pub(super) causal_inputs: Option<causal_inputs::ResolvedInputs>,
    pub(super) input_node_id: NodeId,
    pub(super) input_ordinal: u32,
    pub(super) token_mask_input_node_id: NodeId,
    pub(super) token_mask_input_ordinal: u32,
    pub(super) token_mask_residency_eligible: bool,
    pub(super) repetition_token_ids_input_node_id: NodeId,
    pub(super) repetition_token_ids_input_ordinal: u32,
    pub(super) repetition_offsets_input_node_id: NodeId,
    pub(super) repetition_offsets_input_ordinal: u32,
    pub(super) repetition_penalty_input_node_id: NodeId,
    pub(super) repetition_penalty_input_ordinal: u32,
    pub(super) repetition_capacity: usize,
    pub(super) output_node_id: NodeId,
    pub(super) output_resource_id: ResourceId,
    pub(super) output_offset_bytes: u64,
    pub(super) output_layout: HostTransferLayout,
    pub(super) output_element_type: ElementType,
    pub(super) output_elements: usize,
    pub(super) greedy_token_output_node_id: NodeId,
    pub(super) greedy_token_output_resource_id: ResourceId,
    pub(super) greedy_token_output_offset_bytes: u64,
    pub(super) greedy_token_output_layout: HostTransferLayout,
}

impl<R: DeviceRuntime> ProgramExecutor<R> {
    pub(super) fn resolve_language_io_ids_with_inputs(
        program: &ModelProgram,
        causal_inputs: Option<&CausalInputSchema>,
        history_inputs: &[TokenHistoryInput],
    ) -> Result<VNextLanguageIoIds> {
        let embedding_nodes = program
            .blocks()
            .iter()
            .flat_map(|block| &block.nodes)
            .filter(|node| is_language_token_embedding_operation(node.operation_id.as_str()))
            .collect::<Vec<_>>();
        let [embedding] = embedding_nodes.as_slice() else {
            return Err(FerrumError::model(format!(
                "vNext language program requires exactly one token embedding operation, got {}",
                embedding_nodes.len()
            )));
        };
        let token_input = embedding.inputs.first().cloned().ok_or_else(|| {
            FerrumError::model("vNext token embedding operation has no token input")
        })?;

        let argmax_nodes = program
            .blocks()
            .iter()
            .flat_map(|block| &block.nodes)
            .filter(|node| is_language_masked_argmax_operation(node.operation_id.as_str()))
            .collect::<Vec<_>>();
        let [argmax] = argmax_nodes.as_slice() else {
            return Err(FerrumError::model(format!(
                "vNext language program requires exactly one masked argmax operation, got {}",
                argmax_nodes.len()
            )));
        };
        let [logits_output, token_mask_input, repetition_token_ids_input, repetition_offsets_input, repetition_penalty_input] =
            argmax.inputs.as_slice()
        else {
            return Err(FerrumError::model(
                "vNext masked argmax operation must consume logits, a token mask, and typed sparse repetition policy",
            ));
        };
        let [greedy_token_output] = argmax.outputs.as_slice() else {
            return Err(FerrumError::model(
                "vNext masked argmax operation must produce one token",
            ));
        };
        let mut expected_inputs = vec![
            &token_input,
            token_mask_input,
            repetition_token_ids_input,
            repetition_offsets_input,
            repetition_penalty_input,
        ];
        let extra_inputs = causal_inputs
            .into_iter()
            .flat_map(CausalInputSchema::specs)
            .chain(history_inputs.iter().map(|i| &i.spec))
            .map(|s| &s.value_id)
            .collect::<Vec<_>>();
        if !extra_inputs.is_empty() {
            let checkpoint = program.checkpoint_inputs().ok_or_else(|| {
                FerrumError::model("extra causal inputs require declared conditioning roles")
            })?;
            let declared = extra_inputs.iter().copied().collect::<BTreeSet<_>>();
            if extra_inputs.len() != declared.len()
                || declared.iter().any(|id| expected_inputs.contains(id))
                || declared
                    != checkpoint
                        .conditioning_inputs()
                        .iter()
                        .collect::<BTreeSet<_>>()
            {
                return Err(FerrumError::model(
                    "causal input schema differs from exact non-token conditioning roles",
                ));
            }
            expected_inputs.extend(extra_inputs);
        }
        if program.inputs().len() != expected_inputs.len()
            || expected_inputs
                .iter()
                .any(|expected| !program.inputs().contains(expected))
        {
            return Err(FerrumError::model(
                "vNext language program inputs must expose token ids plus typed selection and repetition policy",
            ));
        }
        let expected_outputs = [logits_output, greedy_token_output];
        if program.outputs().len() != expected_outputs.len()
            || expected_outputs
                .iter()
                .any(|expected| !program.outputs().contains(expected))
        {
            return Err(FerrumError::model(
                "vNext language program outputs must expose full logits and the selected token",
            ));
        }
        Ok(VNextLanguageIoIds {
            history_inputs: history_inputs.to_vec(),
            causal_inputs: causal_inputs.cloned(),
            token_input,
            token_mask_input: token_mask_input.clone(),
            repetition_token_ids_input: repetition_token_ids_input.clone(),
            repetition_offsets_input: repetition_offsets_input.clone(),
            repetition_penalty_input: repetition_penalty_input.clone(),
            logits_output: logits_output.clone(),
            greedy_token_output: greedy_token_output.clone(),
        })
    }

    pub(super) fn token_mask_residency_eligible(
        executable: &impl ExecutablePlanView,
        token_mask_input: &ResolvedValueBinding,
    ) -> bool {
        let [component] = token_mask_input.storage().components() else {
            return false;
        };
        let memory = executable.execution_plan().payload().memory();
        let Some(descriptor) = memory
            .dynamic_descriptors()
            .iter()
            .find(|descriptor| descriptor.base_resource_id() == component.resource_id())
        else {
            return false;
        };
        if token_mask_input.usage() != BufferUsage::Activations
            || descriptor.lifetime() != AllocationLifetime::Step
            || descriptor.kind() != &AllocationKind::Value
            || descriptor.usage() != BufferUsage::Activations
            || descriptor.element_type() != ElementType::U8
            || descriptor.initialization() != StateInitialization::None
            || !matches!(
                descriptor.demand(),
                DynamicResourceDemand::ActualSequences { .. }
            )
        {
            return false;
        }
        let mut matching_slots = memory
            .dynamic_pools()
            .iter()
            .flat_map(DynamicBackingPoolSpec::step_resource_slots)
            .filter(|slot| slot.resource_ids().contains(&component.resource_id()));
        let Some(slot) = matching_slots.next() else {
            return false;
        };
        matching_slots.next().is_none()
            && slot.kind() == StepResourceSlotKind::Dedicated
            && slot.resource_ids() == std::slice::from_ref(component.resource_id())
    }

    pub(super) fn resolve_io(
        executable: &impl ExecutablePlanView,
        language_io: &VNextLanguageIoIds,
        expected_vocab: usize,
        expected_repetition_capacity: usize,
    ) -> Result<VNextIoBinding> {
        let nodes = executable.execution_plan().payload().nodes();
        let input_matches = nodes
            .iter()
            .flat_map(|node| node.values().iter().map(move |value| (node.id(), value)))
            .filter(|(_, value)| {
                value.value_id() == &language_io.token_input
                    && value.role() == ResolvedValueRole::Input
            })
            .collect::<Vec<_>>();
        let token_mask_input_matches = nodes
            .iter()
            .flat_map(|node| node.values().iter().map(move |value| (node.id(), value)))
            .filter(|(_, value)| {
                value.value_id() == &language_io.token_mask_input
                    && value.role() == ResolvedValueRole::Input
            })
            .collect::<Vec<_>>();
        let repetition_token_ids_input_matches = nodes
            .iter()
            .flat_map(|node| node.values().iter().map(move |value| (node.id(), value)))
            .filter(|(_, value)| {
                value.value_id() == &language_io.repetition_token_ids_input
                    && value.role() == ResolvedValueRole::Input
            })
            .collect::<Vec<_>>();
        let repetition_offsets_input_matches = nodes
            .iter()
            .flat_map(|node| node.values().iter().map(move |value| (node.id(), value)))
            .filter(|(_, value)| {
                value.value_id() == &language_io.repetition_offsets_input
                    && value.role() == ResolvedValueRole::Input
            })
            .collect::<Vec<_>>();
        let repetition_penalty_input_matches = nodes
            .iter()
            .flat_map(|node| node.values().iter().map(move |value| (node.id(), value)))
            .filter(|(_, value)| {
                value.value_id() == &language_io.repetition_penalty_input
                    && value.role() == ResolvedValueRole::Input
            })
            .collect::<Vec<_>>();
        let logits_output_matches = nodes
            .iter()
            .flat_map(|node| node.values().iter().map(move |value| (node.id(), value)))
            .filter(|(_, value)| {
                value.value_id() == &language_io.logits_output
                    && value.role() == ResolvedValueRole::Output
            })
            .collect::<Vec<_>>();
        let greedy_token_output_matches = nodes
            .iter()
            .flat_map(|node| node.values().iter().map(move |value| (node.id(), value)))
            .filter(|(_, value)| {
                value.value_id() == &language_io.greedy_token_output
                    && value.role() == ResolvedValueRole::Output
            })
            .collect::<Vec<_>>();
        let [(input_node_id, input)] = input_matches.as_slice() else {
            return Err(FerrumError::model(
                "compiled vNext plan must bind the token input exactly once",
            ));
        };
        let [(token_mask_input_node_id, token_mask_input)] = token_mask_input_matches.as_slice()
        else {
            return Err(FerrumError::model(
                "compiled vNext plan must bind the token-selection mask exactly once",
            ));
        };
        let [(repetition_token_ids_input_node_id, repetition_token_ids_input)] =
            repetition_token_ids_input_matches.as_slice()
        else {
            return Err(FerrumError::model(
                "compiled vNext plan must bind sparse repetition token ids exactly once",
            ));
        };
        let [(repetition_offsets_input_node_id, repetition_offsets_input)] =
            repetition_offsets_input_matches.as_slice()
        else {
            return Err(FerrumError::model(
                "compiled vNext plan must bind sparse repetition offsets exactly once",
            ));
        };
        let [(repetition_penalty_input_node_id, repetition_penalty_input)] =
            repetition_penalty_input_matches.as_slice()
        else {
            return Err(FerrumError::model(
                "compiled vNext plan must bind sparse repetition penalty exactly once",
            ));
        };
        let [(output_node_id, output)] = logits_output_matches.as_slice() else {
            return Err(FerrumError::model(
                "compiled vNext plan must bind the logits output exactly once",
            ));
        };
        let [(greedy_token_output_node_id, greedy_token_output)] =
            greedy_token_output_matches.as_slice()
        else {
            return Err(FerrumError::model(
                "compiled vNext plan must bind the selected-token output exactly once",
            ));
        };
        if input.tensor().element_type() != ElementType::U32 {
            return Err(FerrumError::model(
                "compiled vNext token input must use U32 elements",
            ));
        }
        let expected_vocab_u64 = u64::try_from(expected_vocab)
            .map_err(|_| FerrumError::model("vNext vocabulary exceeds u64"))?;
        if token_mask_input.tensor().element_type() != ElementType::U8
            || token_mask_input.tensor().dimensions() != [expected_vocab_u64]
            || !matches!(
                token_mask_input.tensor().layout(),
                ResolvedTensorLayout::Contiguous
            )
        {
            return Err(FerrumError::model(
                "compiled vNext token-selection mask must be contiguous U8[vocab]",
            ));
        }
        let expected_repetition_capacity_u64 = u64::try_from(expected_repetition_capacity)
            .map_err(|_| FerrumError::model("vNext repetition capacity exceeds u64"))?;
        let contiguous = |value: &ResolvedValueBinding| {
            matches!(value.tensor().layout(), ResolvedTensorLayout::Contiguous)
        };
        if repetition_token_ids_input.tensor().element_type() != ElementType::U32
            || repetition_token_ids_input.tensor().dimensions()
                != [expected_repetition_capacity_u64]
            || !contiguous(repetition_token_ids_input)
        {
            return Err(FerrumError::model(
                "compiled vNext sparse repetition ids must be contiguous U32[capacity]",
            ));
        }
        if repetition_offsets_input.tensor().element_type() != ElementType::U32
            || repetition_offsets_input.tensor().dimensions() != [2]
            || !contiguous(repetition_offsets_input)
        {
            return Err(FerrumError::model(
                "compiled vNext sparse repetition offsets must be contiguous U32[2]",
            ));
        }
        if repetition_penalty_input.tensor().element_type() != ElementType::F32
            || repetition_penalty_input.tensor().dimensions() != [1]
            || !contiguous(repetition_penalty_input)
        {
            return Err(FerrumError::model(
                "compiled vNext sparse repetition penalty must be contiguous F32[1]",
            ));
        }
        let [component] = output.storage().components() else {
            return Err(FerrumError::model(
                "compiled vNext logits output must use one physical component",
            ));
        };
        let output_elements_u64 = output
            .tensor()
            .dimensions()
            .iter()
            .try_fold(1_u64, |total, extent| total.checked_mul(*extent))
            .ok_or_else(|| FerrumError::model("vNext logits element count overflows u64"))?;
        let output_elements = usize::try_from(output_elements_u64)
            .map_err(|_| FerrumError::model("vNext logits exceed host address space"))?;
        if output_elements != expected_vocab {
            return Err(FerrumError::model(format!(
                "compiled vNext logits contain {output_elements} elements, expected vocabulary {expected_vocab}"
            )));
        }
        let output_element_type = output.tensor().element_type();
        if !matches!(
            output_element_type,
            ElementType::F16 | ElementType::Bf16 | ElementType::F32
        ) {
            return Err(FerrumError::model(format!(
                "compiled vNext logits use unsupported element type {output_element_type:?}"
            )));
        }
        let output_layout = HostTransferLayout::new(output_element_type, output_elements_u64)
            .map_err(|error| FerrumError::model(error.to_string()))?;
        let [greedy_token_component] = greedy_token_output.storage().components() else {
            return Err(FerrumError::model(
                "compiled vNext selected-token output must use one physical component",
            ));
        };
        if greedy_token_output.tensor().element_type() != ElementType::U32
            || greedy_token_output.tensor().dimensions() != [1]
        {
            return Err(FerrumError::model(
                "compiled vNext selected-token output must be U32[1]",
            ));
        }
        let greedy_token_output_layout = HostTransferLayout::new(ElementType::U32, 1)
            .map_err(|error| FerrumError::model(error.to_string()))?;
        let token_mask_residency_eligible =
            Self::token_mask_residency_eligible(executable, token_mask_input);
        Ok(VNextIoBinding {
            history_inputs: language_io
                .history_inputs
                .iter()
                .map(|input| BoundTokenHistoryInput::resolve(executable, input))
                .collect::<Result<_>>()?,
            causal_inputs: language_io
                .causal_inputs
                .as_ref()
                .map(|schema| causal_inputs::ResolvedInputs::resolve(executable, schema))
                .transpose()?,
            input_node_id: (*input_node_id).clone(),
            input_ordinal: input.ordinal(),
            token_mask_input_node_id: (*token_mask_input_node_id).clone(),
            token_mask_input_ordinal: token_mask_input.ordinal(),
            token_mask_residency_eligible,
            repetition_token_ids_input_node_id: (*repetition_token_ids_input_node_id).clone(),
            repetition_token_ids_input_ordinal: repetition_token_ids_input.ordinal(),
            repetition_offsets_input_node_id: (*repetition_offsets_input_node_id).clone(),
            repetition_offsets_input_ordinal: repetition_offsets_input.ordinal(),
            repetition_penalty_input_node_id: (*repetition_penalty_input_node_id).clone(),
            repetition_penalty_input_ordinal: repetition_penalty_input.ordinal(),
            repetition_capacity: expected_repetition_capacity,
            output_node_id: (*output_node_id).clone(),
            output_resource_id: component.resource_id().clone(),
            output_offset_bytes: component.offset_bytes(),
            output_layout,
            output_element_type,
            output_elements,
            greedy_token_output_node_id: (*greedy_token_output_node_id).clone(),
            greedy_token_output_resource_id: greedy_token_component.resource_id().clone(),
            greedy_token_output_offset_bytes: greedy_token_component.offset_bytes(),
            greedy_token_output_layout,
        })
    }
}
