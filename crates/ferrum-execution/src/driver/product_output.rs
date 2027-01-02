//! Select participant output modes, prepare terminal readbacks and decode sampling results.

use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum VNextProductOutputMode {
    FullLogits,
    GreedyToken,
}

/// Product consumption is distinct from the complete device plan. An
/// intermediate prefill advances state without authorizing token sampling.
#[derive(Debug, Clone)]
pub(super) enum VNextParticipantOutputRole {
    IntermediatePrefill,
    FinalPrefill(LogitsReturnPolicy),
    Decode(LogitsReturnPolicy),
}

impl VNextParticipantOutputRole {
    pub(super) fn prefill(chunk: PrefillChunk, policy: LogitsReturnPolicy) -> Self {
        if chunk.is_final() {
            Self::FinalPrefill(policy)
        } else {
            Self::IntermediatePrefill
        }
    }

    pub(super) fn logits_policy(&self) -> Option<&LogitsReturnPolicy> {
        match self {
            Self::Decode(policy) | Self::FinalPrefill(policy) => Some(policy),
            Self::IntermediatePrefill => None,
        }
    }

    pub(super) fn matches_frontier(
        &self,
        kind: VNextExecutionWaveKind,
        span: &TokenSpanWork,
        token_count: usize,
    ) -> bool {
        let end = span.immediate_token_range().end;
        match self {
            Self::IntermediatePrefill => {
                kind != VNextExecutionWaveKind::Decode && end < token_count as u64
            }
            Self::FinalPrefill(_) => {
                kind != VNextExecutionWaveKind::Decode && end == token_count as u64
            }
            Self::Decode(_) => {
                kind != VNextExecutionWaveKind::Prefill
                    && span.immediate_tokens() == 1
                    && end == token_count as u64
            }
        }
    }
}

impl VNextProductOutputMode {
    pub(super) const fn checkpoint_mode(self) -> VNextCheckpointProductOutputMode {
        match self {
            Self::FullLogits => VNextCheckpointProductOutputMode::FullLogits,
            Self::GreedyToken => VNextCheckpointProductOutputMode::GreedyToken,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct VNextProductRepetitionInput<'a> {
    pub(super) token_ids: &'a [u32],
    pub(super) penalty: f32,
}

impl VNextProductRepetitionInput<'_> {
    const NONE: Self = Self {
        token_ids: &[],
        penalty: 1.0,
    };

    pub(super) fn is_active(self) -> bool {
        !self.token_ids.is_empty() && self.penalty != 1.0
    }
}

pub(super) fn product_output_mode_for_roles<'a>(
    kind: VNextExecutionWaveKind,
    roles: impl IntoIterator<Item = &'a VNextParticipantOutputRole>,
) -> VNextProductOutputMode {
    let mut has_sampling = false;
    for role in roles {
        match role {
            VNextParticipantOutputRole::IntermediatePrefill
                if kind != VNextExecutionWaveKind::Decode => {}
            VNextParticipantOutputRole::Decode(LogitsReturnPolicy::GreedyArgmax { .. })
                if kind != VNextExecutionWaveKind::Prefill =>
            {
                has_sampling = true;
            }
            VNextParticipantOutputRole::FinalPrefill(LogitsReturnPolicy::GreedyArgmax {
                ..
            }) if kind != VNextExecutionWaveKind::Decode => {
                has_sampling = true;
            }
            _ => return VNextProductOutputMode::FullLogits,
        }
    }
    if has_sampling {
        VNextProductOutputMode::GreedyToken
    } else {
        VNextProductOutputMode::FullLogits
    }
}

pub(super) fn product_repetition_input(
    policy: Option<&LogitsReturnPolicy>,
    output_mode: VNextProductOutputMode,
) -> VNextProductRepetitionInput<'_> {
    if output_mode != VNextProductOutputMode::GreedyToken {
        return VNextProductRepetitionInput::NONE;
    }
    let Some(LogitsReturnPolicy::GreedyArgmax {
        repetition_penalty: Some(repetition),
        ..
    }) = policy
    else {
        return VNextProductRepetitionInput::NONE;
    };
    if repetition.is_empty() {
        VNextProductRepetitionInput::NONE
    } else {
        VNextProductRepetitionInput {
            token_ids: repetition.token_ids(),
            penalty: repetition.penalty(),
        }
    }
}

pub(super) fn padded_repetition_token_id_bytes(
    token_ids: &[u32],
    capacity: usize,
) -> Result<Vec<u8>> {
    if token_ids.len() > capacity {
        return Err(FerrumError::backend(format!(
            "vNext sparse repetition input contains {} ids, capacity is {capacity}",
            token_ids.len()
        )));
    }
    let byte_capacity = capacity
        .checked_mul(std::mem::size_of::<u32>())
        .ok_or_else(|| FerrumError::backend("vNext repetition token-id bytes overflow usize"))?;
    let mut bytes = vec![0_u8; byte_capacity];
    for (destination, token_id) in bytes
        .chunks_exact_mut(std::mem::size_of::<u32>())
        .zip(token_ids)
    {
        destination.copy_from_slice(&token_id.to_le_bytes());
    }
    Ok(bytes)
}

pub(super) fn decode_selected_token(bytes: &[u8], vocabulary_size: usize) -> Result<TokenId> {
    let token_bytes: [u8; 4] = bytes.try_into().map_err(|_| {
        FerrumError::backend(format!(
            "vNext selected-token readback contains {} bytes, expected 4",
            bytes.len()
        ))
    })?;
    let token = u32::from_le_bytes(token_bytes);
    if usize::try_from(token)
        .ok()
        .is_none_or(|token| token >= vocabulary_size)
    {
        return Err(FerrumError::backend(format!(
            "vNext masked argmax returned invalid token {token} for vocabulary {vocabulary_size}"
        )));
    }
    Ok(TokenId::new(token))
}

pub(super) fn apply_teacher_forced_decision(
    outputs: &mut [ExecutorSamplingOutput],
    decision: VNextTeacherForcedDecision,
) -> Result<()> {
    let [output] = outputs else {
        return Err(FerrumError::internal(format!(
            "vNext teacher-forced decision requires one output, got {}",
            outputs.len()
        )));
    };
    let ExecutorSamplingOutput::FullLogits(logits) = output else {
        return Err(FerrumError::internal(
            "vNext teacher-forced decision requires full logits",
        ));
    };
    let token_index = usize::try_from(decision.token_id().get())
        .map_err(|_| FerrumError::internal("vNext teacher-forced token id exceeds usize"))?;
    let selected = logits.get(token_index).copied().ok_or_else(|| {
        FerrumError::internal(format!(
            "vNext teacher-forced token {} at decision {} exceeds logits width {}",
            decision.token_id().get(),
            decision.token_index(),
            logits.len()
        ))
    })?;
    if !selected.is_finite() {
        return Err(FerrumError::model(format!(
            "vNext teacher-forced token {} at decision {} has a non-finite raw logit",
            decision.token_id().get(),
            decision.token_index()
        )));
    }
    logits.fill(f32::NEG_INFINITY);
    logits[token_index] = 0.0;
    Ok(())
}

pub(super) fn nonterminal_completion_message(
    observation: &CompletionReadbackBatchObservation,
) -> String {
    format!("vNext completion did not reach a quiescent terminal: {observation:?}")
}

pub(super) enum VNextTerminalReadbacks {
    Batch(CompletionReadbackBatchRequest),
    Collection(CompletionReadbackCollectionRequest),
    Selection(CompletionReadbackSelectionRequest),
}

impl VNextTerminalReadbacks {
    pub(super) fn terminal_packet_request(
        &self,
        policy: ferrum_types::CompletionReadbackPolicy,
        output_mode: VNextProductOutputMode,
        checkpoint_capture: bool,
    ) -> Option<&CompletionReadbackBatchRequest> {
        if policy != ferrum_types::CompletionReadbackPolicy::BatchedU32
            || output_mode != VNextProductOutputMode::GreedyToken
            || checkpoint_capture
        {
            return None;
        }
        let Self::Batch(batch) = self else {
            return None;
        };
        // The batch constructor establishes canonical order and one typed
        // node/resource group. Core validates its exact fresh wave authority.
        ((1..=32).contains(&batch.len())
            && batch.requests().iter().all(|request| {
                let layout = request.output_layout();
                layout.element_type() == ElementType::U32 && layout.element_count() == 1
            }))
        .then_some(batch)
    }
}

impl<R: DeviceRuntime> ProgramExecutor<R> {
    pub(super) fn prepare_terminal_readbacks(
        &self,
        participants: &[VNextExecutionParticipant<'_, R>],
        capture_claim: Option<VNextCheckpointClaim>,
        output_modes: &ProductReadbackModes,
    ) -> Result<VNextTerminalReadbacks> {
        if output_modes.len() != participants.len() {
            return Err(FerrumError::internal(
                "vNext readback decisions must cover every submitted participant",
            ));
        }
        let Some(output_mode) = output_modes.uniform() else {
            if capture_claim.is_some() {
                return Err(FerrumError::internal(
                    "vNext participant readbacks cannot replace checkpoint capture",
                ));
            }
            let alternatives = [
                VNextProductOutputMode::FullLogits,
                VNextProductOutputMode::GreedyToken,
            ]
            .into_iter()
            .map(|mode| self.product_readback_batch(participants.len(), mode))
            .collect::<Result<Vec<_>>>()?;
            let selected = output_modes
                .iter()
                .map(|mode| match mode {
                    VNextProductOutputMode::FullLogits => 0,
                    VNextProductOutputMode::GreedyToken => 1,
                })
                .collect();
            return CompletionReadbackSelectionRequest::new(alternatives, selected)
                .map(VNextTerminalReadbacks::Selection)
                .map_err(|error| FerrumError::backend(error.to_string()));
        };
        let product_readbacks = self.product_readback_batch(participants.len(), output_mode)?;
        let mut readback_batches = vec![product_readbacks.clone()];
        if capture_claim.is_some() {
            let capture = self.checkpoint_capture.as_ref().ok_or_else(|| {
                FerrumError::internal("vNext checkpoint capture index has no capture owner")
            })?;
            let token_spans = participants
                .iter()
                .map(|participant| participant.span)
                .collect::<Vec<_>>();
            for batch in
                capture.readback_batches(self.resolved_plan.execution_plan(), &token_spans)?
            {
                let first = &batch.requests()[0];
                let product_first = &product_readbacks.requests()[0];
                if first.node_id() == product_first.node_id()
                    && first.resource_id() == product_first.resource_id()
                    && first.logical_offset_bytes() == product_first.logical_offset_bytes()
                {
                    if batch != product_readbacks {
                        return Err(FerrumError::internal(
                            "retained output readback differs from the product output layout",
                        ));
                    }
                    continue;
                }
                readback_batches.push(batch);
            }
        }
        if readback_batches.len() == 1 {
            return Ok(VNextTerminalReadbacks::Batch(
                readback_batches.pop().ok_or_else(|| {
                    FerrumError::internal("vNext terminal readback batch disappeared")
                })?,
            ));
        }
        CompletionReadbackCollectionRequest::new(readback_batches)
            .map(VNextTerminalReadbacks::Collection)
            .map_err(|error| FerrumError::backend(error.to_string()))
    }

    pub(super) fn product_readback_batch(
        &self,
        participant_count: usize,
        output_mode: VNextProductOutputMode,
    ) -> Result<CompletionReadbackBatchRequest> {
        let (output_node_id, output_resource_id, output_offset_bytes, output_layout) =
            match output_mode {
                VNextProductOutputMode::FullLogits => (
                    &self.io.output_node_id,
                    &self.io.output_resource_id,
                    self.io.output_offset_bytes,
                    self.io.output_layout,
                ),
                VNextProductOutputMode::GreedyToken => (
                    &self.io.greedy_token_output_node_id,
                    &self.io.greedy_token_output_resource_id,
                    self.io.greedy_token_output_offset_bytes,
                    self.io.greedy_token_output_layout,
                ),
            };
        let product_readbacks = (0..participant_count)
            .map(|participant_index| {
                CompletionReadbackRequest::new(
                    output_node_id.clone(),
                    u32::try_from(participant_index).map_err(|_| {
                        FerrumError::backend("vNext readback participant index exceeds u32")
                    })?,
                    output_resource_id.clone(),
                    output_offset_bytes,
                    output_layout,
                )
                .map_err(|error| FerrumError::backend(error.to_string()))
            })
            .collect::<Result<Vec<_>>>()?;
        CompletionReadbackBatchRequest::new(product_readbacks)
            .map_err(|error| FerrumError::backend(error.to_string()))
    }

    fn decode_logits(bytes: &[u8], element_type: ElementType) -> Result<Vec<f32>> {
        match element_type {
            ElementType::F16 => Ok(bytes
                .chunks_exact(2)
                .map(|chunk| {
                    half::f16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f32()
                })
                .collect()),
            ElementType::Bf16 => Ok(bytes
                .chunks_exact(2)
                .map(|chunk| {
                    half::bf16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f32()
                })
                .collect()),
            ElementType::F32 => Ok(bytes
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect()),
            other => Err(FerrumError::backend(format!(
                "unsupported vNext logits element type {other:?}"
            ))),
        }
    }

    pub(super) fn decode_product_output(
        &self,
        bytes: &[u8],
        output_mode: VNextProductOutputMode,
    ) -> Result<ExecutorSamplingOutput> {
        match output_mode {
            VNextProductOutputMode::FullLogits => ExecutorSamplingOutput::full_logits(
                Self::decode_logits(bytes, self.io.output_element_type)?,
            ),
            VNextProductOutputMode::GreedyToken => Ok(ExecutorSamplingOutput::greedy_token(
                decode_selected_token(bytes, self.io.output_elements)?,
            )),
        }
    }
}
