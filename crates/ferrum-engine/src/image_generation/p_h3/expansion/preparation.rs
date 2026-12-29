//! Physical backing requirements over the actual compiled causal plan. These
//! bounds exclude tokenizer/parser heap and existing executor token metadata.
use super::*;
use crate::image_generation::host_budget::{stored_staging_bytes, ExecutionHostBudget};
use ferrum_execution::{ManagedCausalIoWork, ManagedCausalReadback};
#[cfg(test)]
use ferrum_runtime::HostMemoryClass;
use ferrum_runtime::{ExecutablePlanView, HostBackingPreparation};

pub(crate) struct ExpansionHostRequirements {
    pub(crate) budget: ExecutionHostBudget,
    pub(crate) static_bytes: u64,
    // A proof about one physical installation, never a lease that would
    // prevent the active pipeline from reclaiming it while we are queued.
    attachment: Option<(ferrum_runtime::SharedComponentWeightsEvidence, bool)>,
    // Preserve materializer assumptions through actual initialization.
    _materializer: ExpansionBacking,
    pub(crate) startup_device_bytes: u64,
}
enum ExpansionBacking {
    Ordinary(HostBackingPreparation),
    Mtp(super::mtp_cohort::initialization::MtpHostRequirements),
}
impl ExpansionHostRequirements {
    /// Keep the original materializer lease when staging the same visual head.
    /// Admission still checks the live installation and grants the actual scope.
    pub(in crate::image_generation::p_h3) fn for_staged_head(
        &self,
        cohort: &super::cohort::PreparedExpansionCohort,
    ) -> Option<Self> {
        let [request] = cohort.requests.as_slice() else {
            return None;
        };
        let ExpansionBacking::Ordinary(backing) = &self._materializer else {
            return None;
        };
        // prepare_cohort clones this request's engine and rewrites these fields.
        let single = &request.engine;
        let group = &cohort.engine;
        if request.visual.is_none()
            || single.runtime.max_model_len != group.runtime.max_model_len
            || single.scheduler.max_running_requests != group.scheduler.max_running_requests
            || single.scheduler.max_waiting_requests != group.scheduler.max_waiting_requests
            || single.batching.max_num_batched_tokens != group.batching.max_num_batched_tokens
            || single.sampling.default_params.max_tokens != group.sampling.default_params.max_tokens
        {
            return None;
        }
        Some(Self {
            attachment: self.attachment.clone(),
            _materializer: ExpansionBacking::Ordinary(backing.clone()),
            ..*self
        })
    }

    pub(crate) fn checked_attachment<R: DeviceRuntime>(
        &self,
        weights: &ferrum_execution::driver::SharedProgramWeights<R>,
    ) -> Option<bool> {
        self.attachment.as_ref().and_then(|(snapshot, compatible)| {
            (snapshot == weights.evidence()).then_some(*compatible)
        })
    }

    pub(crate) fn attached_budget(&self) -> ExecutionHostBudget {
        // The visual producers still need their own conversion space. Only
        // the already installed causal program skips static Host staging.
        ExecutionHostBudget {
            weights: 0,
            staging: 0,
            ..self.budget
        }
    }
    /// Original backing assumptions retained across sequential stages. The
    /// remaining WeightBacking budget is that stage's conversion peak.
    pub(crate) fn materializer_additional_bytes(&self) -> usize {
        match &self._materializer {
            ExpansionBacking::Ordinary(backing) => backing.additional_bytes(),
            ExpansionBacking::Mtp(backing) => backing.materializer_additional_bytes(),
        }
    }

    #[cfg(test)]
    pub(crate) fn claims(&self) -> [(HostMemoryClass, usize); 4] {
        self.budget.claims()
    }
}

impl NativeTextExpansion {
    pub(crate) fn can_attach<R: DeviceRuntime>(
        &self,
        composition: &RuntimeComposition<R>,
        plan: ExpansionPlanRef<'_>,
        host: &HostMemoryAccount,
        weights: &ferrum_execution::driver::SharedProgramWeights<R>,
    ) -> Result<bool> {
        let (first, engine) = match plan {
            ExpansionPlanRef::Single(request) => (request, &request.engine),
            ExpansionPlanRef::Cohort(cohort) => (&cohort.requests[0], &cohort.engine),
        };
        let source = self.selected_model(first)?.weight_source(host);
        let compiled = self.compile_with_engine(composition, &source, first, engine)?;
        match compiled.validate_shared_weights(weights) {
            Ok(()) => Ok(true),
            Err(error) => {
                tracing::debug!(target: "ferrum.image.capacity", %error, "auxiliary program incompatible");
                Ok(false)
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn host_requirements<R: DeviceRuntime>(
        &self,
        composition: &RuntimeComposition<R>,
        prepared: &PreparedTextExpansion,
        host: &HostMemoryAccount,
    ) -> Result<ExpansionHostRequirements> {
        self.program_requirements(composition, ExpansionPlanRef::Single(prepared), host, None)
    }

    #[cfg(test)]
    pub(crate) fn cohort_host_requirements<R: DeviceRuntime>(
        &self,
        composition: &RuntimeComposition<R>,
        prepared: &super::cohort::PreparedExpansionCohort,
        host: &HostMemoryAccount,
    ) -> Result<ExpansionHostRequirements> {
        self.program_requirements(composition, ExpansionPlanRef::Cohort(prepared), host, None)
    }

    pub(crate) fn program_requirements<R: DeviceRuntime>(
        &self,
        composition: &RuntimeComposition<R>,
        prepared: ExpansionPlanRef<'_>,
        host: &HostMemoryAccount,
        resident: Option<&ferrum_execution::driver::SharedProgramWeights<R>>,
    ) -> Result<ExpansionHostRequirements> {
        self.program_requirements_with_peer(composition, prepared, host, resident, None)
    }

    pub(in crate::image_generation::p_h3) fn program_requirements_with_peer<R: DeviceRuntime>(
        &self,
        composition: &RuntimeComposition<R>,
        prepared: ExpansionPlanRef<'_>,
        host: &HostMemoryAccount,
        resident: Option<&ferrum_execution::driver::SharedProgramWeights<R>>,
        peer: Option<&mut Option<Arc<ferrum_execution::driver::ProgramPreflight<R>>>>,
    ) -> Result<ExpansionHostRequirements> {
        let peer = peer.filter(|_| matches!(&prepared, ExpansionPlanRef::Single(_)));
        let (requests, engine) = match prepared {
            ExpansionPlanRef::Single(request) => (std::slice::from_ref(request), &request.engine),
            ExpansionPlanRef::Cohort(cohort) => (cohort.requests.as_slice(), &cohort.engine),
        };
        if self.mtp == PH3ImagePromptExpansionMtp::OneDraft {
            let assets = super::mtp_assets::MtpExpansionAssets::from_native(self)?;
            let mut engine = engine.clone();
            engine.batching.max_num_batched_tokens = engine.batching.max_num_batched_tokens.max(
                requests
                    .len()
                    .checked_mul(2)
                    .ok_or_else(|| FerrumError::config("MTP batch extent overflows"))?,
            );
            let requirements = super::mtp_cohort::initialization::host_requirements(
                self,
                &assets,
                composition,
                requests,
                &engine,
                host,
            )?;
            return Ok(ExpansionHostRequirements {
                budget: requirements.budget(),
                static_bytes: 0,
                attachment: None,
                startup_device_bytes: requirements.startup_device_bytes(),
                _materializer: ExpansionBacking::Mtp(requirements),
            });
        }
        let prepared = requests
            .first()
            .ok_or_else(|| FerrumError::config("empty expansion execution"))?;
        for request in requests {
            self.validate_preparation(request)?;
        }
        let source = self.selected_model(prepared)?.weight_source(host);
        let inspected;
        let ordinary;
        let compiled = if let Some(peer) = peer {
            let (info, config, materializer) =
                self.compilation_inputs(composition, prepared, engine)?;
            inspected = composition.preflight_model(
                source.execution_input()?,
                info,
                engine,
                config,
                materializer,
                prepared.visual.as_ref().map(|visual| visual.schema()),
                peer,
            )?;
            &*inspected
        } else {
            ordinary = self.compile_with_engine(composition, &source, prepared, engine)?;
            &ordinary
        };
        let plan = compiled.compilation().executable().execution_plan();
        let attachment = resident.map(|weights| {
            (
                weights.evidence().clone(),
                compiled.validate_shared_weights(weights).is_ok(),
            )
        });
        self.validate_static_source_policy(&source, plan)?;
        let materializer = compiled.prepare_static_host_backing()?;
        let conversion = source
            .maximum_group_backing_bytes(plan)
            .map_err(model_error)?;
        let query = |decode: bool| {
            let work = requests
                .iter()
                .map(|request| ManagedCausalIoWork {
                    immediate_tokens: if decode {
                        1
                    } else {
                        request.prefill_chunk_tokens
                    },
                    mask_upload: true,
                    output: if decode {
                        ManagedCausalReadback::GreedyToken
                    } else {
                        if self.is_bf16() {
                            ManagedCausalReadback::Bf16Logits
                        } else {
                            ManagedCausalReadback::F16Logits
                        }
                    },
                })
                .collect::<Vec<_>>();
            compiled.managed_io_requirements(host, self.managed_io_profile(), &work)
        };
        let prefill = query(false)?;
        let decode = query(true)?;
        // One wave retains I/O for every participant. Each prefill chunk is at
        // least one token, and the model vocabulary/readback type is shared, so
        // these full-cohort bounds also cover mixed prefill/decode waves.
        let input = prefill.input_bytes.max(decode.input_bytes);
        let wave_output = prefill.output_bytes.max(decode.output_bytes);
        let mut history = 0usize;
        let mut retained_input = 0usize;
        for request in requests {
            history = history
                .checked_add(
                    execute::history_backing_bytes(host, request.generation.max_new_tokens)
                        .map_err(model_error)?,
                )
                .ok_or_else(|| FerrumError::config("cohort token histories overflow"))?;
            retained_input = retained_input
                .checked_add(
                    request
                        .visual
                        .as_ref()
                        .map(|v| v.retained_input_bytes(host))
                        .transpose()?
                        .unwrap_or(0),
                )
                .ok_or_else(|| FerrumError::config("visual prompt Input backing overflows"))?;
        }
        let budget = ExecutionHostBudget {
            input: input
                .checked_add(retained_input)
                .ok_or_else(|| FerrumError::config("visual prompt Input backing overflows"))?,
            output: history
                .checked_add(wave_output)
                .ok_or_else(|| FerrumError::config("prompt Output backing overflows"))?,
            staging: if composition.runtime().requires_managed_static_staging() {
                stored_staging_bytes(
                    host,
                    plan.payload().execution_weights(),
                    compiled.static_initialization_policy(),
                )
                .map_err(model_error)?
            } else {
                0
            },
            weights: conversion
                .checked_add(materializer.additional_bytes())
                .ok_or_else(|| FerrumError::config("prompt WeightBacking overflows"))?,
        };
        let context_tokens = engine.runtime.max_model_len.expect("prepared context");
        let startup_device_bytes = if requests.len() == 1 {
            compiled
                .startup_peak_bytes(ferrum_types::StartupWorkload::Prefill {
                    context_tokens,
                    chunk_tokens: prepared.prefill_chunk_tokens,
                })?
                .max(
                    compiled.startup_peak_bytes(ferrum_types::StartupWorkload::Decode {
                        context_tokens,
                        active_sequences: 1,
                    })?,
                )
        } else {
            // Unlike the shallow Decode startup probe, this evaluates the
            // real compiled physical plan with every admitted sequence at
            // the full shared context ceiling. Provider workspace and
            // allocator padding remain part of the same plan's formula.
            plan.payload()
                .memory()
                .startup_peak_bytes(
                    u64::try_from(context_tokens).map_err(model_error)?,
                    u32::try_from(requests.len()).map_err(model_error)?,
                    u64::try_from(engine.batching.max_num_batched_tokens).map_err(model_error)?,
                )
                .map_err(model_error)?
        };
        Ok(ExpansionHostRequirements {
            budget,
            attachment,
            static_bytes: plan.payload().memory().static_bytes(),
            _materializer: ExpansionBacking::Ordinary(materializer),
            startup_device_bytes,
        })
    }
}
