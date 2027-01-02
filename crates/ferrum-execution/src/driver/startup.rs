//! Resolve the bounded reusable program inventory and warm up temporary sequences.

use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(tag = "topology", rename_all = "snake_case")]
pub(super) enum VNextReusableExecutionDescriptor {
    UniformDecode {
        query_tokens_per_sequence: usize,
        token_capacity: usize,
        request_capacity: usize,
    },
    Prefill {
        tokens_processed: usize,
        token_capacity: usize,
        total_prompt_tokens: usize,
        request_capacity: usize,
    },
}

impl VNextReusableExecutionDescriptor {
    const fn uniform_decode(width: usize) -> Self {
        Self::UniformDecode {
            query_tokens_per_sequence: 1,
            token_capacity: width,
            request_capacity: width,
        }
    }

    pub(super) const fn prefill(chunk: PrefillChunk) -> Self {
        Self::Prefill {
            tokens_processed: chunk.tokens_processed(),
            token_capacity: chunk.tokens_to_process(),
            total_prompt_tokens: chunk.total_prompt_tokens(),
            request_capacity: 1,
        }
    }

    fn from_program_shape(shape: ReusableExecutionProgramShape) -> Result<Self> {
        match shape {
            ReusableExecutionProgramShape::UniformDecode {
                query_tokens_per_sequence,
                token_capacity,
                request_capacity,
            } => Ok(Self::UniformDecode {
                query_tokens_per_sequence: usize::try_from(query_tokens_per_sequence)
                    .map_err(|_| FerrumError::config("vNext decode query width exceeds usize"))?,
                token_capacity: usize::try_from(token_capacity).map_err(|_| {
                    FerrumError::config("vNext decode token capacity exceeds usize")
                })?,
                request_capacity: usize::try_from(request_capacity).map_err(|_| {
                    FerrumError::config("vNext decode request capacity exceeds usize")
                })?,
            }),
            ReusableExecutionProgramShape::Prefill {
                tokens_processed,
                token_capacity,
                total_prompt_tokens,
            } => Ok(Self::Prefill {
                tokens_processed: usize::try_from(tokens_processed)
                    .map_err(|_| FerrumError::config("vNext prefill frontier exceeds usize"))?,
                token_capacity: usize::try_from(token_capacity)
                    .map_err(|_| FerrumError::config("vNext prefill capacity exceeds usize"))?,
                total_prompt_tokens: usize::try_from(total_prompt_tokens)
                    .map_err(|_| FerrumError::config("vNext prefill prompt exceeds usize"))?,
                request_capacity: 1,
            }),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(super) struct VNextReusableExecutionStartupPlan {
    pub(super) descriptors: Vec<VNextReusableExecutionDescriptor>,
    prefill_chunks: Vec<PrefillChunk>,
    pub(super) maximum_decode_sequence_tokens: usize,
    warmup_passes: usize,
    capture_passes: usize,
    replay_validation_passes: usize,
    pub(super) program_policy: ReusableExecutionProgramPolicy,
    pub(super) capture_resolution: VNextReusableExecutionCaptureResolution,
    pub(super) device_plan: DeviceReusableExecutionPlan,
}

impl VNextReusableExecutionStartupPlan {
    pub(super) fn resolve(
        program_policy: &ReusableExecutionProgramPolicy,
        capture_resolution: VNextReusableExecutionCaptureResolution,
        maximum_model_tokens: usize,
        prefill_chunks: &[PrefillChunk],
        maximum_device_executables: u64,
    ) -> Result<Self> {
        let mut prefill_chunks = prefill_chunks.iter().copied().collect::<Vec<_>>();
        if prefill_chunks
            .iter()
            .any(|chunk| !chunk.is_final() || chunk.total_prompt_tokens() > maximum_model_tokens)
        {
            return Err(FerrumError::config(
                "vNext reusable execution prefill chunk exceeds its immutable startup limits",
            ));
        }
        prefill_chunks.sort_unstable_by(|left, right| {
            right
                .tokens_to_process()
                .cmp(&left.tokens_to_process())
                .then_with(|| left.tokens_processed().cmp(&right.tokens_processed()))
                .then_with(|| left.total_prompt_tokens().cmp(&right.total_prompt_tokens()))
        });
        prefill_chunks.dedup();

        let mut descriptors = program_policy
            .programs()
            .iter()
            .map(|program| {
                let shape = program.shape();
                let expected_class = match shape {
                    ReusableExecutionProgramShape::UniformDecode { .. } => {
                        UNIFORM_QUERY_REUSABLE_CLASS
                    }
                    ReusableExecutionProgramShape::Prefill { .. } => {
                        PACKED_TOKEN_REUSABLE_CLASS
                    }
                };
                if program.class_id().as_str() != expected_class {
                    return Err(FerrumError::config(format!(
                        "vNext reusable {:?} program is bound to workspace class `{}`, expected `{expected_class}`",
                        shape,
                        program.class_id().as_str()
                    )));
                }
                VNextReusableExecutionDescriptor::from_program_shape(shape)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut decode_widths = descriptors
            .iter()
            .filter_map(|descriptor| match descriptor {
                VNextReusableExecutionDescriptor::UniformDecode {
                    query_tokens_per_sequence,
                    token_capacity,
                    request_capacity,
                } if *query_tokens_per_sequence == 1 && token_capacity == request_capacity => {
                    Some(*request_capacity)
                }
                VNextReusableExecutionDescriptor::UniformDecode { .. } => None,
                VNextReusableExecutionDescriptor::Prefill { .. } => None,
            })
            .collect::<Vec<_>>();
        decode_widths.sort_unstable();
        if decode_widths.is_empty()
            || decode_widths
                .iter()
                .any(|width| *width > MAXIMUM_REUSABLE_EXECUTION_STARTUP_CAPTURE_WIDTH)
        {
            return Err(FerrumError::config(format!(
                "vNext reusable startup decode widths must be non-empty and within the independent hard bound 1..={MAXIMUM_REUSABLE_EXECUTION_STARTUP_CAPTURE_WIDTH}"
            )));
        }
        if decode_widths != capture_resolution.effective_decode_widths {
            return Err(FerrumError::config(
                "vNext reusable startup widths differ from the resolved program policy",
            ));
        }
        decode_widths.sort_unstable_by(|left, right| right.cmp(left));

        let warmup_passes = usize::try_from(program_policy.warmup_passes())
            .map_err(|_| FerrumError::config("vNext reusable warmup passes exceed usize"))?;
        let capture_passes = usize::try_from(program_policy.capture_passes())
            .map_err(|_| FerrumError::config("vNext reusable capture passes exceed usize"))?;
        let replay_validation_passes = usize::try_from(program_policy.replay_validation_passes())
            .map_err(|_| {
            FerrumError::config("vNext reusable replay validation passes exceed usize")
        })?;
        let passes_per_width = warmup_passes
            .checked_add(capture_passes)
            .and_then(|passes| passes.checked_add(replay_validation_passes))
            .ok_or_else(|| FerrumError::config("vNext reusable startup passes overflow usize"))?;
        let maximum_decode_sequence_tokens = if !program_policy.prepares_before_readiness() {
            0
        } else {
            decode_widths
                .len()
                .checked_mul(passes_per_width)
                .and_then(|decode_tokens| decode_tokens.checked_add(1))
                .ok_or_else(|| FerrumError::config("vNext startup token ceiling overflowed"))?
        };
        if maximum_decode_sequence_tokens > maximum_model_tokens {
            return Err(FerrumError::config(format!(
                "vNext model length {maximum_model_tokens} cannot cover reusable execution startup ceiling {maximum_decode_sequence_tokens}"
            )));
        }

        let expected_prefill_descriptors = prefill_chunks
            .iter()
            .copied()
            .flat_map(|chunk| {
                let prefix = (chunk.tokens_processed() > 0).then(|| {
                    VNextReusableExecutionDescriptor::Prefill {
                        tokens_processed: 0,
                        token_capacity: chunk.tokens_processed(),
                        total_prompt_tokens: chunk.total_prompt_tokens(),
                        request_capacity: 1,
                    }
                });
                prefix
                    .into_iter()
                    .chain([Self::descriptor_for_chunk(chunk)])
            })
            .collect::<BTreeSet<_>>();
        let resolved_prefill_descriptors = descriptors
            .iter()
            .copied()
            .filter(|descriptor| {
                matches!(descriptor, VNextReusableExecutionDescriptor::Prefill { .. })
            })
            .collect::<BTreeSet<_>>();
        if expected_prefill_descriptors != resolved_prefill_descriptors {
            return Err(FerrumError::config(
                "vNext reusable prefill startup work differs from the resolved program policy",
            ));
        }
        descriptors.sort_unstable();
        let decode_descriptor_count = descriptors
            .iter()
            .take_while(|descriptor| {
                matches!(
                    descriptor,
                    VNextReusableExecutionDescriptor::UniformDecode { .. }
                )
            })
            .count();
        descriptors[..decode_descriptor_count].reverse();

        let maximum_executables = usize::try_from(maximum_device_executables)
            .map_err(|_| FerrumError::config("vNext reusable executable capacity exceeds usize"))?;
        let device_plan = if program_policy.catalog_lifetime()
            == ReusableExecutionCatalogLifetime::OnDemandBounded
        {
            if program_policy.prepares_before_readiness() {
                DeviceReusableExecutionPlan::startup_and_on_demand(maximum_executables)
            } else {
                DeviceReusableExecutionPlan::on_demand(maximum_executables)
            }
        } else {
            DeviceReusableExecutionPlan::new(maximum_executables)
        }
        .and_then(|plan| plan.with_on_demand_admission(program_policy.on_demand_admission()))
        .map_err(|error| FerrumError::config(error.to_string()))?;
        Ok(Self {
            descriptors,
            prefill_chunks,
            maximum_decode_sequence_tokens,
            warmup_passes,
            capture_passes,
            replay_validation_passes,
            program_policy: program_policy.clone(),
            capture_resolution,
            device_plan,
        })
    }

    const fn descriptor_for_chunk(chunk: PrefillChunk) -> VNextReusableExecutionDescriptor {
        VNextReusableExecutionDescriptor::prefill(chunk)
    }

    pub(super) fn decode_widths(&self) -> Vec<usize> {
        self.descriptors
            .iter()
            .filter_map(|descriptor| match descriptor {
                VNextReusableExecutionDescriptor::UniformDecode {
                    request_capacity, ..
                } => Some(*request_capacity),
                VNextReusableExecutionDescriptor::Prefill { .. } => None,
            })
            .collect()
    }

    pub(super) fn prefill_chunks(&self) -> Vec<PrefillChunk> {
        self.prefill_chunks.clone()
    }

    pub(super) fn prefill_token_counts(&self) -> Vec<usize> {
        let mut token_counts = self
            .prefill_chunks()
            .into_iter()
            .map(PrefillChunk::tokens_to_process)
            .collect::<Vec<_>>();
        token_counts.sort_unstable_by(|left, right| right.cmp(left));
        token_counts.dedup();
        token_counts
    }

    pub(super) fn prefill_wave_shapes(&self) -> usize {
        self.prefill_chunks()
            .iter()
            .map(|chunk| usize::from(chunk.tokens_processed() > 0) + 1)
            .sum()
    }

    pub(super) fn decode_catalog_omits_admitted_widths(&self) -> bool {
        self.capture_resolution
            .effective_decode_widths
            .iter()
            .copied()
            .ne(1..=self.capture_resolution.admission_maximum_decode_width)
    }
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct VNextReusableExecutionCatalogProgramReceipt {
    program_id: DeviceReusableExecutionProgramId,
    program_fingerprint: String,
    state: DeviceReusableExecutionProgramState,
    node_count: u32,
    eager_boundary_node_indices: Vec<u32>,
    resident_segments: Vec<DeviceReusableExecutionSegment>,
    per_wave_binding_node_indices: Vec<u32>,
    gaps: Vec<DeviceReusableExecutionProgramGap>,
}

impl VNextReusableExecutionCatalogProgramReceipt {
    fn from_program(program: &DeviceReusableExecutionProgram) -> Self {
        Self {
            program_id: program.program_id().clone(),
            program_fingerprint: program.program_id().fingerprint(),
            state: program.state(),
            node_count: program.node_count(),
            eager_boundary_node_indices: program.eager_boundary_node_indices().to_vec(),
            resident_segments: program.segments().to_vec(),
            per_wave_binding_node_indices: program.per_wave_binding_node_indices().to_vec(),
            gaps: program.gaps().to_vec(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct VNextReusableExecutionCaptureCaseReceipt {
    pub(super) descriptor: VNextReusableExecutionDescriptor,
    pub(super) observed_program_fingerprints: Vec<String>,
    pub(super) resident_program_fingerprints: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct VNextReusableExecutionStartupReport {
    pub(super) enabled: bool,
    pub(super) supported: bool,
    pub(super) eager_fallback_required: bool,
    pub(super) resolved_runtime_policy_fingerprint: String,
    pub(super) resolved_program_policy: Option<ReusableExecutionProgramPolicy>,
    pub(super) decode_width_resolution: Option<VNextReusableExecutionCaptureResolution>,
    pub(super) maximum_device_executables: usize,
    pub(super) requested_descriptors: Vec<VNextReusableExecutionDescriptor>,
    pub(super) prepared_descriptors: Vec<VNextReusableExecutionDescriptor>,
    pub(super) capture_case_receipts: Vec<VNextReusableExecutionCaptureCaseReceipt>,
    pub(super) catalog_programs: Vec<VNextReusableExecutionCatalogProgramReceipt>,
    pub(super) requested_decode_widths: Vec<usize>,
    pub(super) prepared_decode_widths: Vec<usize>,
    pub(super) requested_prefill_token_counts: Vec<usize>,
    pub(super) prepared_prefill_token_counts: Vec<usize>,
    pub(super) requested_prefill_chunks: Vec<PrefillChunk>,
    pub(super) prepared_prefill_chunks: Vec<PrefillChunk>,
    /// Concurrent decode cohort width, not the cumulative number of synthetic
    /// incarnations or the separately admitted prefill requests.
    pub(super) synthetic_sequences: usize,
    pub(super) eager_warmup_waves: usize,
    pub(super) capture_waves: usize,
    pub(super) replay_inventory_check_waves: usize,
    pub(super) prepared_programs: usize,
    pub(super) device_preparation: DeviceReusableExecutionPreparation,
    pub(super) elapsed_ms: u64,
}

pub(super) fn reusable_executable_inventory_matches(
    before: DeviceReusableExecutionPreparation,
    after: DeviceReusableExecutionPreparation,
) -> bool {
    before.maximum_executables() == after.maximum_executables()
        && before.resident_executables() == after.resident_executables()
        && before.rejected_executables() == after.rejected_executables()
        && before.captured_executables() == after.captured_executables()
        && before.uploaded_executables() == after.uploaded_executables()
}

pub(super) fn reusable_execution_requires_eager_fallback(
    preparation: DeviceReusableExecutionPreparation,
) -> bool {
    preparation.resident_executables() == 0
        || preparation.rejected_executables() != 0
        || preparation.capacity_deferred_executables() != 0
}

pub(super) fn reusable_execution_program_catalog_is_usable(
    preparation: DeviceReusableExecutionPreparation,
    prepared_programs: usize,
) -> bool {
    preparation.resident_executables() == 0 || prepared_programs != 0
}

pub(super) fn reusable_startup_case_budget_violation<'a, D: Ord, P: Ord>(
    requested_cases: &BTreeSet<D>,
    observed_programs: &'a BTreeMap<D, BTreeSet<P>>,
) -> Option<(&'a D, usize)> {
    observed_programs
        .iter()
        .find(|(case, programs)| !requested_cases.contains(*case) || programs.len() > 1)
        .map(|(case, programs)| (case, programs.len()))
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub(super) enum VNextStartupPreparationState {
    Pending,
    Preparing,
    Ready {
        report: VNextReusableExecutionStartupReport,
    },
    Failed {
        message: String,
    },
}

impl VNextStartupPreparationState {
    pub(super) const fn is_ready(&self) -> bool {
        matches!(self, Self::Ready { .. })
    }
}

pub(super) struct VNextStartupSequence<R: DeviceRuntime> {
    pub(super) sequence: Arc<VNextSequence<R>>,
    pub(super) frontier: ExecutionFrontier,
}

/// Startup owns the same admitted incarnations as ordinary token execution.
/// Keep the actual owner immediately after admission, including intermediate
/// prerequisite prefill; neither request IDs nor copied cache handles authorize
/// cleanup of a later incarnation.
pub(super) struct VNextStartupSequenceGuard<'executor, R: DeviceRuntime> {
    executor: &'executor ProgramExecutor<R>,
    pending: Option<Arc<VNextPrefillSlot<R>>>,
    pub(super) sequences: Vec<VNextStartupSequence<R>>,
}

impl<'executor, R: DeviceRuntime> VNextStartupSequenceGuard<'executor, R> {
    pub(super) fn new(executor: &'executor ProgramExecutor<R>) -> Self {
        Self {
            executor,
            pending: None,
            sequences: Vec::new(),
        }
    }

    fn track_pending(&mut self, request_id: &RequestId) {
        self.pending = self
            .executor
            .sequences
            .lock()
            .prefills
            .get(request_id)
            .cloned();
    }

    fn activate(&mut self, frontier: ExecutionFrontier) -> Result<usize> {
        let sequence = self.executor.sequence_for_token(frontier.sequence())?;
        if sequence.request_origin != ExecutorRequestOrigin::Startup
            || !self.pending.as_ref().is_some_and(|slot| {
                slot.request_id == *sequence.request_id()
                    && matches!(&*slot.state.lock(), VNextPrefillSlotState::Ready(current)
                        if Arc::ptr_eq(current, &sequence))
            })
        {
            return Err(FerrumError::internal(
                "startup admission lost its original sequence owner",
            ));
        }
        let index = self.sequences.len();
        self.sequences
            .push(VNextStartupSequence { sequence, frontier });
        self.pending = None;
        Ok(index)
    }

    pub(super) fn complete(mut self) -> Result<()> {
        self.cancel_pending();
        for startup in &self.sequences {
            let sequence = &startup.sequence;
            if sequence.token_identity != *startup.frontier.sequence()
                || sequence.request_origin != ExecutorRequestOrigin::Startup
            {
                return Err(FerrumError::internal(
                    "startup completion changed its admitted incarnation",
                ));
            }
            // This emits the original Startup accounting, without product
            // usage or optional product-prefix retention. A journal error may
            // coexist with actual Ended and must still be returned.
            let result = sequence.complete_startup();
            self.executor.sequences.lock().remove_ended_exact(sequence);
            result.map_err(|error| {
                FerrumError::backend(format!("vNext startup sequence completion: {error}"))
            })?;
            if sequence.settlement.lock().terminal.is_none() {
                return Err(FerrumError::backend(
                    "startup completion has no native terminal receipt",
                ));
            }
        }
        self.sequences.clear();
        Ok(())
    }

    fn cancel_pending(&mut self) {
        if let Some(slot) = self.pending.take() {
            let mut registry = self.executor.sequences.lock();
            if registry
                .prefills
                .get(&slot.request_id)
                .is_some_and(|current| Arc::ptr_eq(current, &slot))
            {
                registry.cancel_prefill(&slot.request_id);
            }
        }
    }
}

impl<R: DeviceRuntime> Drop for VNextStartupSequenceGuard<'_, R> {
    fn drop(&mut self) {
        self.cancel_pending();
        for startup in &self.sequences {
            startup.sequence.abort();
            self.executor
                .sequences
                .lock()
                .remove_ended_exact(&startup.sequence);
        }
        // A nonterminal owner remains in the original registry/reaper. Drop
        // initiates cancellation; it does not assert that held work is released.
    }
}

impl<R: DeviceRuntime> ProgramExecutor<R> {
    pub(super) async fn admit_startup_sequence(
        &self,
        resources: &mut VNextStartupSequenceGuard<'_, R>,
        input_tokens: Arc<[TokenId]>,
        maximum_sequence_tokens: usize,
    ) -> Result<bool> {
        let Some(index) =
            self.reserve_startup_sequence(resources, &input_tokens, maximum_sequence_tokens)?
        else {
            return Ok(false);
        };
        let chunk = PrefillChunk::new(0, input_tokens.len(), input_tokens.len())?;
        if !self
            .execute_startup_prefill_chunk(resources, index, chunk, "decode-sequence admission")
            .await?
        {
            return Err(FerrumError::resource_exhausted(
                "vNext startup decode-sequence prefill was not submitted; refusing an unprepared capture participant",
            ));
        }
        Ok(true)
    }

    pub(super) fn reserve_startup_sequence(
        &self,
        resources: &mut VNextStartupSequenceGuard<'_, R>,
        input_tokens: &[TokenId],
        maximum_sequence_tokens: usize,
    ) -> Result<Option<usize>> {
        let request_id = RequestId::new();
        let mut maintenance_attempts = 0_u32;
        loop {
            let decision = self.admit_native_tokens(ExecutionAdmission {
                context: ExecutorPrefillAdmission::for_startup(
                    &request_id,
                    input_tokens,
                    maximum_sequence_tokens,
                ),
                adapter: None,
            });
            // Capture the exact pending slot before propagating any failure.
            // Admitted incarnations are promoted into the guard synchronously.
            resources.track_pending(&request_id);
            match decision? {
                TokenAdmissionOutcome::Admitted(frontier) => {
                    return resources.activate(frontier).map(Some)
                }
                TokenAdmissionOutcome::MaintenanceDeferred(_) => {
                    if maintenance_attempts >= MAX_BACKING_MAINTENANCE_ATTEMPTS {
                        return Err(FerrumError::resource_exhausted(format!(
                            "vNext startup prefill backing did not converge after {maintenance_attempts} attempts"
                        )));
                    }
                    maintenance_attempts += 1;
                    match self.maintain_prefill_backing(&request_id)? {
                        ExecutorPrefillMaintenanceOutcome::Maintained { .. }
                        | ExecutorPrefillMaintenanceOutcome::RetryAdmission { .. } => continue,
                        ExecutorPrefillMaintenanceOutcome::WaitForRelease { .. } => {
                            resources.cancel_pending();
                            return Ok(None);
                        }
                        ExecutorPrefillMaintenanceOutcome::NoLongerPending => {
                            return Err(FerrumError::internal(
                                "vNext startup backing maintenance lost its retained request",
                            ));
                        }
                    }
                }
                TokenAdmissionOutcome::Deferred(_) | TokenAdmissionOutcome::CapacityDeferred(_) => {
                    resources.cancel_pending();
                    return Ok(None);
                }
                TokenAdmissionOutcome::PermanentRejected(rejected) => {
                    return Err(FerrumError::resource_exhausted(format!(
                        "vNext startup prefill was permanently rejected: {rejected:?}"
                    )));
                }
            }
        }
    }

    fn startup_execution_failure(
        outcome: ExecutionBatchOutcome,
        phase: &'static str,
    ) -> FerrumError {
        match outcome {
            ExecutionBatchOutcome::Interrupted(interruption) => interruption
                .causes()
                .iter()
                .find_map(ExecutionInterruptionCause::as_error)
                .cloned()
                .unwrap_or_else(|| {
                    FerrumError::resource_exhausted(format!(
                        "vNext startup {phase} was interrupted"
                    ))
                }),
            ExecutionBatchOutcome::ContractViolation(violation) => violation.error,
            ExecutionBatchOutcome::NotSubmitted(_) => {
                FerrumError::resource_exhausted(format!("vNext startup {phase} was not submitted"))
            }
            ExecutionBatchOutcome::Completed(_) => {
                FerrumError::internal("startup rejected a completed token batch")
            }
        }
        // Exact native owners stay in VNextStartupSequenceGuard and the
        // registry/reaper. Dropping an observation never stands in for Ended.
    }

    pub(super) async fn execute_startup_prefill_chunk(
        &self,
        resources: &mut VNextStartupSequenceGuard<'_, R>,
        index: usize,
        chunk: PrefillChunk,
        phase: &'static str,
    ) -> Result<bool> {
        let policy = LogitsReturnPolicy::FullLogits;
        let input = ExecutionWork::new(
            &resources.sequences[index].frontier,
            TokenWork::Prefill(chunk),
            &policy,
        )?;
        let outcome = self
            .execute_native_tokens(std::slice::from_ref(&input))
            .await?;
        let completed = match outcome {
            ExecutionBatchOutcome::Completed(completed) => completed,
            ExecutionBatchOutcome::NotSubmitted(_) => return Ok(false),
            other => return Err(Self::startup_execution_failure(other, phase)),
        };
        let mut completions = completed.into_completions();
        if completions.len() != 1 {
            return Err(FerrumError::internal(
                "startup prefill returned an incorrect participant count",
            ));
        }
        let completion = completions.pop().expect("one startup completion");
        completion.validate_for(0, &input, self.info.vocab_size)?;
        if !matches!(completion.executed(), ExecutedTokenWork::Prefill { chunk: actual, capacity_probe_count: 0 } if actual == chunk)
        {
            return Err(FerrumError::internal(format!(
                "vNext startup {phase} did not complete its exact {:?} frontier",
                chunk.range()
            )));
        }
        resources.sequences[index].frontier = completion.into_parts().1;
        Ok(true)
    }

    pub(super) async fn execute_startup_prefill_request(
        &self,
        chunk: PrefillChunk,
        phase: &'static str,
    ) -> Result<()> {
        let input_tokens: Arc<[TokenId]> = (0..chunk.total_prompt_tokens())
            .map(|_| TokenId::new(0))
            .collect::<Vec<_>>()
            .into();
        let mut resources = VNextStartupSequenceGuard::new(self);
        let Some(index) = self.reserve_startup_sequence(
            &mut resources,
            &input_tokens,
            chunk.total_prompt_tokens(),
        )?
        else {
            return Err(FerrumError::resource_exhausted(format!(
                "vNext startup {phase} could not admit prefill chunk {:?}",
                chunk.range()
            )));
        };
        if chunk.tokens_processed() > 0 {
            let prefix =
                PrefillChunk::new(0, chunk.tokens_processed(), chunk.total_prompt_tokens())?;
            if !self
                .execute_startup_prefill_chunk(&mut resources, index, prefix, phase)
                .await?
            {
                return Err(FerrumError::resource_exhausted(format!(
                    "vNext startup {phase} deferred the prerequisite prefill chunk {:?}",
                    prefix.range()
                )));
            }
        }
        if !self
            .execute_startup_prefill_chunk(&mut resources, index, chunk, phase)
            .await?
        {
            return Err(FerrumError::resource_exhausted(format!(
                "vNext startup {phase} deferred prefill chunk {:?}",
                chunk.range()
            )));
        }
        resources.complete()
    }

    pub(super) async fn execute_startup_decode_pass(
        &self,
        resources: &mut VNextStartupSequenceGuard<'_, R>,
        input_token: TokenId,
        width: usize,
        phase: &'static str,
    ) -> Result<()> {
        if width == 0 || width > resources.sequences.len() {
            return Err(FerrumError::internal(format!(
                "vNext startup {phase} width {width} exceeds {} retained sequences",
                resources.sequences.len()
            )));
        }
        let policy = LogitsReturnPolicy::FullLogits;
        let inputs = resources
            .sequences
            .iter()
            .take(width)
            .map(|startup| {
                ExecutionWork::new(
                    &startup.frontier,
                    TokenWork::Decode {
                        token: input_token,
                        position: startup.frontier.consumed_tokens(),
                    },
                    &policy,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let completed = match self.execute_native_tokens(&inputs).await? {
            ExecutionBatchOutcome::Completed(completed) => completed,
            other => return Err(Self::startup_execution_failure(other, phase)),
        };
        let completions = completed.into_completions();
        if completions.len() != width {
            return Err(FerrumError::internal(format!(
                "vNext startup {phase} returned {} outputs for width {width}",
                completions.len()
            )));
        }
        let mut seen = BTreeSet::new();
        for completion in &completions {
            let index = completion.input_index();
            let input = inputs.get(index).ok_or_else(|| {
                FerrumError::internal("startup decode returned a foreign participant index")
            })?;
            if !seen.insert(index) {
                return Err(FerrumError::internal(
                    "startup decode returned a duplicate participant",
                ));
            }
            completion.validate_for(index, input, self.info.vocab_size)?;
        }
        drop(inputs);
        for completion in completions {
            let (index, frontier, _, _) = completion.into_parts();
            resources.sequences[index].frontier = frontier;
        }
        Ok(())
    }

    pub(super) async fn prepare_reusable_execution_startup(
        &self,
    ) -> Result<VNextReusableExecutionStartupReport> {
        let started = Instant::now();
        let Some(plan) = self.reusable_execution_startup_plan.clone() else {
            self.install_reusable_execution_catalog(VNextReusableExecutionCatalog {
                lane_epoch: self.lane.reusable_execution_epoch(),
                programs: BTreeMap::new(),
            })?;
            return Ok(VNextReusableExecutionStartupReport {
                enabled: self.device_reusable_execution_enabled,
                supported: self.reusable_execution_supported,
                eager_fallback_required: self.device_reusable_execution_enabled
                    && !self.reusable_execution_supported,
                resolved_runtime_policy_fingerprint: self.policy.fingerprint_str().to_owned(),
                resolved_program_policy: None,
                decode_width_resolution: None,
                maximum_device_executables: 0,
                requested_descriptors: Vec::new(),
                prepared_descriptors: Vec::new(),
                capture_case_receipts: Vec::new(),
                catalog_programs: Vec::new(),
                requested_decode_widths: Vec::new(),
                prepared_decode_widths: Vec::new(),
                requested_prefill_token_counts: Vec::new(),
                prepared_prefill_token_counts: Vec::new(),
                requested_prefill_chunks: Vec::new(),
                prepared_prefill_chunks: Vec::new(),
                synthetic_sequences: 0,
                eager_warmup_waves: 0,
                capture_waves: 0,
                replay_inventory_check_waves: 0,
                prepared_programs: 0,
                device_preparation: DeviceReusableExecutionPreparation::unsupported(),
                elapsed_ms: started.elapsed().as_millis().min(u64::MAX as u128) as u64,
            });
        };

        let requested_descriptors = plan.descriptors.clone();
        let requested_decode_widths = plan.decode_widths();
        let requested_prefill_chunks = plan.prefill_chunks();
        let requested_prefill_token_counts = plan.prefill_token_counts();
        let bounded = plan.device_plan.catalog_lifetime()
            == ReusableExecutionCatalogLifetime::OnDemandBounded;
        if bounded {
            let initial = self.prepare_on_demand_reusable_execution(&plan, started)?;
            if !plan.program_policy.prepares_before_readiness() {
                return Ok(initial);
            }
        }
        for _ in 0..plan.warmup_passes {
            for chunk in requested_prefill_chunks.iter().copied() {
                self.execute_startup_prefill_request(chunk, "eager prefill warmup")
                    .await?;
            }
        }

        let input_tokens: Arc<[TokenId]> = Arc::from([TokenId::new(0)]);
        let input_token = TokenId::new(0);
        let mut resources = VNextStartupSequenceGuard::new(self);
        let requested_sequences = requested_decode_widths.first().copied().ok_or_else(|| {
            FerrumError::internal("vNext reusable execution plan has no decode widths")
        })?;
        if requested_sequences > MAXIMUM_REUSABLE_EXECUTION_STARTUP_CAPTURE_WIDTH {
            return Err(FerrumError::config(format!(
                "vNext reusable startup requested {requested_sequences} synthetic sequences, exceeding the independent hard bound {MAXIMUM_REUSABLE_EXECUTION_STARTUP_CAPTURE_WIDTH}"
            )));
        }
        for _ in 0..requested_sequences {
            if !self
                .admit_startup_sequence(
                    &mut resources,
                    Arc::clone(&input_tokens),
                    plan.maximum_decode_sequence_tokens,
                )
                .await?
            {
                break;
            }
        }
        if resources.sequences.len() != requested_sequences {
            return Err(FerrumError::resource_exhausted(
                format!(
                    "vNext reusable execution startup admitted {} of {requested_sequences} synthetic sequences; refusing to shrink the fingerprinted exact matrix",
                    resources.sequences.len()
                ),
            ));
        }
        let prepared_decode_widths = requested_decode_widths.clone();

        for _ in 0..plan.warmup_passes {
            for width in prepared_decode_widths.iter().copied() {
                self.execute_startup_decode_pass(
                    &mut resources,
                    input_token,
                    width,
                    "eager warmup",
                )
                .await?;
            }
        }

        let configured = if bounded {
            self.lane.reusable_executable_preparation()
        } else {
            self.lane.configure_reusable_executables(plan.device_plan)
        }
        .map_err(|error| {
            FerrumError::device(format!(
                "vNext reusable execution configuration failed: {error}"
            ))
        })?;
        let preparation_state = DeviceReusableExecutionPreparationState::Preparing;
        if configured.state() != preparation_state {
            return Err(FerrumError::internal(format!(
                "vNext reusable execution capability configured as {:?}",
                configured.state()
            )));
        }

        for _ in 0..plan.capture_passes {
            for width in prepared_decode_widths.iter().copied() {
                self.execute_startup_decode_pass(&mut resources, input_token, width, "capture")
                    .await?;
            }
        }
        let captured = self
            .lane
            .reusable_executable_preparation()
            .map_err(|error| {
                FerrumError::device(format!(
                    "vNext reusable execution capture inspection failed: {error}"
                ))
            })?;
        if captured.state() != preparation_state
            || captured.captured_executables() != captured.uploaded_executables()
            || captured.uploaded_executables() != captured.resident_executables()
        {
            return Err(FerrumError::device(format!(
                "vNext reusable execution capture receipt is incomplete: {captured:?}"
            )));
        }
        // Validate bounded startup graphs with new request incarnations. Only
        // the lane/plan executable survives; KV and per-request authority do not.
        if bounded {
            resources.complete()?;
            resources = VNextStartupSequenceGuard::new(self);
            for _ in 0..requested_sequences {
                if !self
                    .admit_startup_sequence(
                        &mut resources,
                        Arc::clone(&input_tokens),
                        plan.maximum_decode_sequence_tokens,
                    )
                    .await?
                {
                    return Err(FerrumError::resource_exhausted(
                        "vNext fresh-request startup replay could not admit its resolved width",
                    ));
                }
            }
        }
        for _ in 0..plan.replay_validation_passes {
            for width in prepared_decode_widths.iter().copied() {
                self.execute_startup_decode_pass(
                    &mut resources,
                    input_token,
                    width,
                    "replay inventory check",
                )
                .await?;
            }
        }
        let replayed = self
            .lane
            .reusable_executable_preparation()
            .map_err(|error| {
                FerrumError::device(format!(
                    "vNext reusable execution replay inspection failed: {error}"
                ))
            })?;
        if replayed.state() != preparation_state
            || !reusable_executable_inventory_matches(captured, replayed)
        {
            return Err(FerrumError::device(format!(
                "vNext replay inventory check compiled or changed executable state: before={captured:?}, after={replayed:?}"
            )));
        }

        let synthetic_sequences = resources.sequences.len();
        resources.complete()?;

        let mut captured = replayed;
        for _ in 0..plan.capture_passes {
            for chunk in requested_prefill_chunks.iter().copied() {
                self.execute_startup_prefill_request(chunk, "prefill capture")
                    .await?;
                let prefill_captured =
                    self.lane
                        .reusable_executable_preparation()
                        .map_err(|error| {
                            FerrumError::device(format!(
                                "vNext {:?} prefill capture inspection failed: {error}",
                                chunk.range()
                            ))
                        })?;
                if prefill_captured.state() != preparation_state
                    || prefill_captured.captured_executables()
                        != prefill_captured.uploaded_executables()
                    || prefill_captured.uploaded_executables()
                        != prefill_captured.resident_executables()
                    || prefill_captured.captured_executables() < captured.captured_executables()
                {
                    return Err(FerrumError::device(format!(
                        "vNext {:?} prefill capture receipt is incomplete: before={captured:?}, after={prefill_captured:?}",
                        chunk.range()
                    )));
                }
                captured = prefill_captured;
            }
        }

        for _ in 0..plan.replay_validation_passes {
            for chunk in requested_prefill_chunks.iter().copied() {
                self.execute_startup_prefill_request(chunk, "fresh-request prefill replay")
                    .await?;
                let prefill_replayed =
                    self.lane
                        .reusable_executable_preparation()
                        .map_err(|error| {
                            FerrumError::device(format!(
                            "vNext {:?} fresh-request prefill replay inspection failed: {error}",
                            chunk.range()
                        ))
                        })?;
                if prefill_replayed.state() != preparation_state
                    || !reusable_executable_inventory_matches(captured, prefill_replayed)
                {
                    return Err(FerrumError::device(format!(
                        "vNext {:?} fresh-request prefill replay changed executable state: before={captured:?}, after={prefill_replayed:?}",
                        chunk.range()
                    )));
                }
            }
        }

        let device_preparation = self.lane.seal_reusable_executables().map_err(|error| {
            FerrumError::device(format!("vNext reusable execution sealing failed: {error}"))
        })?;
        if device_preparation.state() != DeviceReusableExecutionPreparationState::Ready
            || device_preparation.uploaded_executables() < device_preparation.resident_executables()
            || !reusable_executable_inventory_matches(captured, device_preparation)
        {
            return Err(FerrumError::device(format!(
                "vNext reusable execution sealing produced an unusable receipt: {device_preparation:?}"
            )));
        }
        let catalog = self.lane.reusable_execution_catalog().map_err(|error| {
            FerrumError::device(format!(
                "vNext reusable execution catalog inspection failed: {error}"
            ))
        })?;
        let (catalog_epoch, catalog) = catalog.into_parts();
        let mut catalog_by_id = BTreeMap::new();
        for program in catalog {
            let program_id = program.program_id();
            if program_id.plan_hash() != self.resolved_plan.execution_plan().plan_hash()
                || program_id.runtime_implementation_fingerprint()
                    != self.runtime.descriptor().runtime_implementation_fingerprint
                || program_id.lane_id() != self.lane.id()
                || program.segments().iter().any(|segment| {
                    segment.end_node_index() as usize
                        > self.resolved_plan.execution_plan().payload().nodes().len()
                })
            {
                return Err(FerrumError::internal(
                    "vNext reusable execution catalog differs from its immutable plan or lane",
                ));
            }
            if catalog_by_id.insert(program_id.clone(), program).is_some() {
                return Err(FerrumError::internal(
                    "vNext reusable execution catalog contains a duplicate program identity",
                ));
            }
        }
        if catalog_by_id.len() > plan.program_policy.programs().len() {
            return Err(FerrumError::internal(format!(
                "vNext reusable execution observed {} physical programs for {} budgeted startup capture cases",
                catalog_by_id.len(),
                plan.program_policy.programs().len()
            )));
        }
        let startup_programs = self.startup_reusable_programs.lock().clone();
        let requested_descriptor_set = requested_descriptors
            .iter()
            .copied()
            .collect::<BTreeSet<_>>();
        if let Some((descriptor, observed_program_count)) =
            reusable_startup_case_budget_violation(&requested_descriptor_set, &startup_programs)
        {
            return Err(FerrumError::internal(format!(
                "vNext reusable startup case {descriptor:?} observed {} physical variants; the resolved policy budgets exactly one",
                observed_program_count
            )));
        }
        let observed_program_ids = startup_programs
            .values()
            .flat_map(|programs| programs.iter())
            .collect::<BTreeSet<_>>();
        if catalog_by_id
            .keys()
            .any(|program_id| !observed_program_ids.contains(program_id))
        {
            return Err(FerrumError::internal(
                "vNext reusable execution catalog contains a physical program not observed by a resolved startup capture case",
            ));
        }
        let prepared_programs = catalog_by_id
            .values()
            .filter(|program| program.has_resident_segments())
            .count();
        if !reusable_execution_program_catalog_is_usable(device_preparation, prepared_programs) {
            return Err(FerrumError::internal(format!(
                "vNext reusable execution sealed {} resident executable segments but registered no typed programs",
                device_preparation.resident_executables()
            )));
        }
        let catalog_programs = catalog_by_id
            .values()
            .map(VNextReusableExecutionCatalogProgramReceipt::from_program)
            .collect::<Vec<_>>();
        let capture_case_receipts = requested_descriptors
            .iter()
            .copied()
            .map(|descriptor| {
                let observed = startup_programs.get(&descriptor);
                let observed_program_fingerprints = observed
                    .into_iter()
                    .flat_map(|programs| programs.iter())
                    .map(DeviceReusableExecutionProgramId::fingerprint)
                    .collect::<Vec<_>>();
                let resident_program_fingerprints = observed
                    .into_iter()
                    .flat_map(|programs| programs.iter())
                    .filter(|program_id| {
                        catalog_by_id
                            .get(*program_id)
                            .is_some_and(DeviceReusableExecutionProgram::has_resident_segments)
                    })
                    .map(DeviceReusableExecutionProgramId::fingerprint)
                    .collect::<Vec<_>>();
                VNextReusableExecutionCaptureCaseReceipt {
                    descriptor,
                    observed_program_fingerprints,
                    resident_program_fingerprints,
                }
            })
            .collect::<Vec<_>>();
        let prepared_descriptors = capture_case_receipts
            .iter()
            .filter(|receipt| !receipt.resident_program_fingerprints.is_empty())
            .map(|receipt| receipt.descriptor)
            .collect::<Vec<_>>();
        let prepared_descriptor_set = prepared_descriptors
            .iter()
            .copied()
            .collect::<BTreeSet<_>>();
        let resident_prepared_decode_widths = prepared_descriptors
            .iter()
            .filter_map(|descriptor| match descriptor {
                VNextReusableExecutionDescriptor::UniformDecode {
                    request_capacity, ..
                } => Some(*request_capacity),
                VNextReusableExecutionDescriptor::Prefill { .. } => None,
            })
            .collect::<Vec<_>>();
        let prepared_prefill_chunks = requested_prefill_chunks
            .iter()
            .copied()
            .filter(|chunk| {
                let main = VNextReusableExecutionStartupPlan::descriptor_for_chunk(*chunk);
                if !prepared_descriptor_set.contains(&main) {
                    return false;
                }
                if chunk.tokens_processed() == 0 {
                    return true;
                }
                prepared_descriptor_set.contains(&VNextReusableExecutionDescriptor::Prefill {
                    tokens_processed: 0,
                    token_capacity: chunk.tokens_processed(),
                    total_prompt_tokens: chunk.total_prompt_tokens(),
                    request_capacity: 1,
                })
            })
            .collect::<Vec<_>>();
        let mut prepared_prefill_token_counts = prepared_prefill_chunks
            .iter()
            .map(|chunk| chunk.tokens_to_process())
            .collect::<Vec<_>>();
        prepared_prefill_token_counts.sort_unstable_by(|left, right| right.cmp(left));
        prepared_prefill_token_counts.dedup();
        let incomplete_capture_cases = prepared_descriptors.len() != requested_descriptors.len();
        let catalog = VNextReusableExecutionCatalog {
            lane_epoch: catalog_epoch,
            programs: catalog_by_id,
        };
        if bounded {
            *self.reusable_execution_catalog.write() = Some(Arc::new(catalog));
            self.reusable_execution_catalog_refresh_needed
                .store(false, Ordering::Release);
        } else {
            self.install_reusable_execution_catalog(catalog)?;
        }
        let requested_wave_shapes = prepared_decode_widths.len() + plan.prefill_wave_shapes();
        Ok(VNextReusableExecutionStartupReport {
            enabled: true,
            supported: true,
            eager_fallback_required: reusable_execution_requires_eager_fallback(device_preparation)
                || plan.decode_catalog_omits_admitted_widths()
                || incomplete_capture_cases,
            resolved_runtime_policy_fingerprint: self.policy.fingerprint_str().to_owned(),
            resolved_program_policy: Some(plan.program_policy.clone()),
            decode_width_resolution: Some(plan.capture_resolution.clone()),
            maximum_device_executables: plan.device_plan.maximum_executables(),
            requested_descriptors,
            prepared_descriptors,
            capture_case_receipts,
            catalog_programs,
            requested_decode_widths,
            prepared_decode_widths: resident_prepared_decode_widths,
            requested_prefill_token_counts: requested_prefill_token_counts.clone(),
            prepared_prefill_token_counts,
            requested_prefill_chunks: requested_prefill_chunks.clone(),
            prepared_prefill_chunks,
            synthetic_sequences,
            eager_warmup_waves: requested_wave_shapes * plan.warmup_passes,
            capture_waves: requested_wave_shapes * plan.capture_passes,
            replay_inventory_check_waves: requested_wave_shapes * plan.replay_validation_passes,
            prepared_programs,
            device_preparation,
            elapsed_ms: started.elapsed().as_millis().min(u64::MAX as u128) as u64,
        })
    }

    pub(super) fn reset_request_metrics_after_startup(&self) -> Result<()> {
        if self.sequences.lock().total_len() != 0 {
            return Err(FerrumError::internal(
                "vNext startup cleanup retained synthetic sequence authority",
            ));
        }
        if !self.completion_worker.reset_metrics_if_idle() {
            return Err(FerrumError::internal(
                "vNext startup cleanup left a completion task in flight",
            ));
        }
        self.reaper.reset_checkpoint_timings();
        // Startup waves are synthetic evidence. Forget their residency proof so
        // the first product wave establishes and accounts for its own upload.
        self.release_resident_decode();
        for counter in [
            &self.resident_metrics.submitted,
            &self.resident_metrics.bootstraps,
            &self.resident_metrics.installations,
            &self.resident_metrics.unavailable,
        ] {
            counter.store(0, Ordering::Relaxed);
        }
        self.product_token_mask_residency.lock().clear();
        self.metrics.reset_after_startup();
        self.metrics
            .program_binding_upload
            .reset_baseline(self.runtime.program_binding_upload_snapshot());
        Ok(())
    }

    fn startup_reusable_descriptor(
        participants: &[VNextExecutionParticipant<'_, R>],
        kind: VNextExecutionWaveKind,
    ) -> Option<VNextReusableExecutionDescriptor> {
        match kind {
            VNextExecutionWaveKind::Decode
                if !participants.is_empty()
                    && participants
                        .iter()
                        .all(|participant| participant.span.immediate_tokens() == 1) =>
            {
                Some(VNextReusableExecutionDescriptor::uniform_decode(
                    participants.len(),
                ))
            }
            VNextExecutionWaveKind::Prefill if participants.len() == 1 => {
                let participant = &participants[0];
                let range = participant.span.immediate_token_range();
                Some(VNextReusableExecutionDescriptor::Prefill {
                    tokens_processed: usize::try_from(range.start).ok()?,
                    token_capacity: usize::try_from(range.end.checked_sub(range.start)?).ok()?,
                    total_prompt_tokens: participant.tokens.len(),
                    request_capacity: 1,
                })
            }
            VNextExecutionWaveKind::Prefill
            | VNextExecutionWaveKind::Decode
            | VNextExecutionWaveKind::Mixed => None,
        }
    }

    pub(super) fn record_startup_reusable_program(
        &self,
        participants: &[VNextExecutionParticipant<'_, R>],
        kind: VNextExecutionWaveKind,
        program_id: &DeviceReusableExecutionProgramId,
    ) {
        if let Some(descriptor) = Self::startup_reusable_descriptor(participants, kind) {
            self.startup_reusable_programs
                .lock()
                .entry(descriptor)
                .or_default()
                .insert(program_id.clone());
        }
    }
}
