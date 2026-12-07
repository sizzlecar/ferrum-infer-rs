//! Closed recurrent-state address rule consumed by the whole-segment encoder.
use super::super::segment_bindings as segment;
use super::super::{
    binding, contiguous_region, BatchedOperationInvocation, CudaDeviceBuffer, CudaDeviceCommand,
    CudaProgramBindingWrite, DeviceBatchingForm, ElementType, ResolvedValueRole,
};
use super::{DynamicRecipe, ValidationRecipe};
use ferrum_runtime::{
    EncodedReusableExecutionBindings, PreparedSegmentBindingNode, SegmentBindingDeclaration,
    SegmentBindingRegionExtent, SegmentBindingRegionRequest, SegmentBindingRegionSelector,
};

#[derive(Clone)]
pub(in crate::backend::cuda::vnext_ops) struct StateAddressRecipe {
    operation: &'static str,
    participants: usize,
    states: Vec<(ElementType, u64)>,
}
impl StateAddressRecipe {
    fn row_bytes(&self) -> usize {
        self.states.len() * size_of::<u64>()
    }
    fn offset(&self, participant: usize) -> Result<u64, String> {
        participant
            .checked_mul(self.row_bytes())
            .and_then(|n| u64::try_from(n).ok())
            .ok_or_else(|| "state pointer table offset overflows".to_owned())
    }
    fn check(&self, index: usize, element: ElementType, bytes: u64) -> Result<(), String> {
        if self.states[index] != (element, bytes) {
            return Err("segment recurrent state differs from admitted geometry".into());
        }
        Ok(())
    }
}

pub(in crate::backend::cuda::vnext_ops) fn declare(
    invocation: &BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    operation: &'static str,
    ports: &[(u32, ElementType, u64)],
    validations: Vec<ValidationRecipe>,
) -> Result<Option<SegmentBindingDeclaration>, String> {
    if invocation.program_binding().is_none() {
        return Ok(None);
    }
    if !(1..=2).contains(&ports.len()) {
        return Err("recurrent address recipe requires one or two state inputs".into());
    }
    let first = &invocation.participants()[0];
    let mut states = Vec::with_capacity(ports.len());
    let mut regions = Vec::with_capacity(ports.len() + 1);
    for &(ordinal, element_type, alignment_bytes) in ports {
        let state = contiguous_region(
            first,
            binding(first.bindings(), ResolvedValueRole::Input, ordinal)?,
            element_type,
        )?;
        states.push((element_type, state.length_bytes()));
        regions.push(SegmentBindingRegionRequest {
            selector: SegmentBindingRegionSelector::Value {
                role: ResolvedValueRole::Input,
                ordinal,
                component: None,
            },
            offset_bytes: 0,
            extent: SegmentBindingRegionExtent::Exact(state.length_bytes()),
            element_type,
            alignment_bytes,
        });
    }
    let recipe = StateAddressRecipe {
        operation,
        participants: invocation.participants().len(),
        states,
    };
    regions.push(SegmentBindingRegionRequest {
        selector: SegmentBindingRegionSelector::ProgramBinding,
        offset_bytes: 0,
        extent: SegmentBindingRegionExtent::Exact(recipe.offset(recipe.participants)?),
        element_type: ElementType::U8,
        alignment_bytes: 1,
    });
    segment::declaration(DynamicRecipe::StateAddresses(recipe), regions, validations).map(Some)
}

pub(in crate::backend::cuda::vnext_ops) fn write_program(
    node: &ferrum_runtime::PreparedSegmentBindingNodeView<'_, '_, CudaDeviceBuffer>,
    recipe: &StateAddressRecipe,
    owners: &mut crate::backend::cuda::vnext_runtime::CudaSegmentOwnerBuilder<'_>,
    sink: &mut crate::backend::cuda::vnext_runtime::CudaBindingProgramSink,
) -> Result<(), String> {
    if node.participant_count() != recipe.participants || recipe.participants == 0 {
        return Err("segment recurrent participant shape differs from cold geometry".into());
    }
    let destination = segment::shared_program_region(node, recipe.states.len())?;
    sink.begin_node(
        recipe.operation,
        node.program_binding()
            .ok_or("segment recurrent binding slot is absent")?
            .clone(),
        destination,
        u32::try_from(recipe.participants).map_err(|_| "segment participant count exceeds u32")?,
        node.work_shape().immediate_tokens(),
    )
    .map_err(|e| e.to_string())?;
    let mut ranges = Vec::with_capacity(recipe.participants.saturating_mul(recipe.states.len()));
    for participant in 0..recipe.participants {
        let offset = recipe.offset(participant)?;
        let mut addresses = [0u64; 2];
        for i in 0..recipe.states.len() {
            let range = segment::program_contiguous_region(node, participant, i, owners)?;
            let view = owners.region(&range).map_err(|e| e.to_string())?;
            recipe.check(i, view.element_type(), view.length_bytes())?;
            addresses[i] = view.device_ptr();
            ranges.push(range);
        }
        sink.write(offset, recipe.row_bytes(), |payload| {
            for address in &addresses[..recipe.states.len()] {
                payload.extend_from_slice(&address.to_le_bytes());
            }
            Ok(())
        })
        .map_err(|e| e.to_string())?;
    }
    sink.end_node(ranges, None).map_err(|e| e.to_string())
}

pub(in crate::backend::cuda::vnext_ops) fn write_physical_program(
    node: &ferrum_runtime::PreparedPhysicalSegmentNodeView<'_, '_, CudaDeviceBuffer>,
    recipe: &StateAddressRecipe,
    owners: &mut crate::backend::cuda::vnext_runtime::CudaPhysicalOwnerBuilder,
    sink: &mut crate::backend::cuda::vnext_runtime::CudaBindingProgramSink,
) -> Result<(), String> {
    if node.participant_count() != recipe.participants || recipe.participants == 0 {
        return Err("segment recurrent participant shape differs from cold geometry".into());
    }
    let destination = segment::shared_physical_program_region(node, recipe.states.len())?;
    sink.begin_node(
        recipe.operation,
        node.program_binding()
            .ok_or("segment recurrent binding slot is absent")?
            .clone(),
        destination,
        u32::try_from(recipe.participants).map_err(|_| "segment participant count exceeds u32")?,
        node.work_shape().immediate_tokens(),
    )
    .map_err(|e| e.to_string())?;
    let mut ranges = Vec::with_capacity(recipe.participants.saturating_mul(recipe.states.len()));
    for participant in 0..recipe.participants {
        let offset = recipe.offset(participant)?;
        let mut addresses = [0u64; 2];
        for (i, &(element, bytes)) in recipe.states.iter().enumerate() {
            let range = segment::physical_program_window(
                node,
                participant,
                i,
                bytes,
                element,
                None,
                owners,
            )?;
            let view = owners.region(&range, 0).map_err(|e| e.to_string())?;
            recipe.check(i, view.element_type(), view.length_bytes())?;
            addresses[i] = view.device_ptr();
            ranges.push(range);
        }
        sink.write(offset, recipe.row_bytes(), |payload| {
            for address in &addresses[..recipe.states.len()] {
                payload.extend_from_slice(&address.to_le_bytes());
            }
            Ok(())
        })
        .map_err(|e| e.to_string())?;
    }
    sink.end_physical_node(ranges, None)
        .map_err(|e| e.to_string())
}

pub(in crate::backend::cuda::vnext_ops) fn encode(
    node: &PreparedSegmentBindingNode<'_, CudaDeviceBuffer>,
    recipe: &StateAddressRecipe,
) -> Result<EncodedReusableExecutionBindings<CudaDeviceCommand>, String> {
    if node.participant_count() != recipe.participants || recipe.participants == 0 {
        return Err("segment recurrent participant shape differs from cold geometry".into());
    }
    let destination = segment::shared_region(node, recipe.states.len())?;
    let mut writes = Vec::with_capacity(recipe.participants);
    let mut retained = Vec::with_capacity(recipe.participants.saturating_mul(recipe.states.len()));
    for participant in 0..recipe.participants {
        let offset = recipe.offset(participant)?;
        let mut payload = Vec::with_capacity(recipe.row_bytes());
        for i in 0..recipe.states.len() {
            let range = segment::contiguous_region(node, participant, i)?;
            let view = &range;
            recipe.check(i, view.element_type(), view.length_bytes())?;
            payload.extend_from_slice(&view.device_ptr().to_le_bytes());
            retained.push(range);
        }
        writes.push(
            CudaProgramBindingWrite::new(offset, payload.into_boxed_slice())
                .map_err(|e| e.to_string())?,
        );
    }
    let participants =
        u32::try_from(recipe.participants).map_err(|_| "segment participant count exceeds u32")?;
    let binding = node
        .program_binding()
        .ok_or("segment recurrent binding slot is absent")?
        .clone();
    let command = CudaDeviceCommand::program_binding_patch(
        recipe.operation,
        binding,
        destination,
        writes,
        retained,
    )
    .and_then(|c| {
        c.with_work_attribution(
            DeviceBatchingForm::ParticipantLoop,
            participants,
            node.work_shape().immediate_tokens(),
            0,
            u64::from(participants),
        )
    })
    .map_err(|e| e.to_string())?;
    Ok(EncodedReusableExecutionBindings::empty().with_program_binding(command))
}

pub(in crate::backend::cuda::vnext_ops) fn prepare_indexed(
    node: &PreparedSegmentBindingNode<'_, CudaDeviceBuffer>,
    recipe: &StateAddressRecipe,
    owners: &mut crate::backend::cuda::vnext_runtime::CudaSegmentOwnerBuilder<'_>,
) -> Result<segment::PendingBinding, String> {
    if node.participant_count() != recipe.participants || recipe.participants == 0 {
        return Err("segment recurrent participant shape differs from cold geometry".into());
    }
    let destination = segment::shared_borrowed_region(node, recipe.states.len())?;
    let mut writes = Vec::with_capacity(recipe.participants);
    let mut ranges = Vec::with_capacity(recipe.participants.saturating_mul(recipe.states.len()));
    for participant in 0..recipe.participants {
        let offset = recipe.offset(participant)?;
        let mut payload = Vec::with_capacity(recipe.row_bytes());
        for i in 0..recipe.states.len() {
            let range = segment::indexed_contiguous_region(node, participant, i, owners)?;
            let view = owners.region(&range).map_err(|e| e.to_string())?;
            recipe.check(i, view.element_type(), view.length_bytes())?;
            payload.extend_from_slice(&view.device_ptr().to_le_bytes());
            ranges.push(range);
        }
        writes.push(
            CudaProgramBindingWrite::new(offset, payload.into_boxed_slice())
                .map_err(|e| e.to_string())?,
        );
    }
    Ok(segment::PendingBinding {
        operation: recipe.operation,
        binding: node
            .program_binding()
            .ok_or("segment recurrent binding slot is absent")?
            .clone(),
        destination,
        writes,
        ranges,
        numerical_status: None,
        participants: u32::try_from(recipe.participants)
            .map_err(|_| "segment participant count exceeds u32")?,
        tokens: node.work_shape().immediate_tokens(),
    })
}
