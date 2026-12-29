//! Two-stage preparation. Raw ingress identity remains stable while the actual
//! downstream recipes are built only from a validated, retired expansion.
use super::super::expansion::{
    phase::ExpansionPhaseProgress, product::ProductExpansionPhase, ExpansionHostRequirements,
    ExpansionPlanRef, NativeTextExpansion, PreparedTextExpansion,
};
use super::*;
use crate::image_generation::p_h3::vision::reuse::DeferredMainVisionReuse;
use crate::image_generation::p_h3::PH3ImagePromptExpansionWeightResidency;
use crate::image_generation::plan_cache::PreflightSlot;
use crate::image_generation::residency::{AuxiliaryPeak, ResidentProgram};
use crate::image_generation::{
    service::{
        preparation_error, ImageBatchError, ImageBatchPreparation, ImageDenoisingRequest,
        ImageInitializationOutcome, ImageInitializationProgress, ImageRequestInitialization,
        ImageRequestRef,
    },
    ImageGenerationRequest,
};
use ferrum_execution::{executor_lifecycle::ExecutorShutdownPhase, RuntimeComposition};
use std::task::Waker;
mod cohort;
pub(super) use cohort::synchronous::PreparedRunInitialization;
pub(super) mod downstream;
mod effective;
mod ingress;
mod requirements;
mod vision;
use effective::EffectiveRequest;
use ingress::IngressIdentity;
use requirements::InitializationRequirements;
use vision::{PreparedVisual, VisionInitialization};

type InitResult<T> = std::result::Result<T, ImageBatchError>;

enum PreflightSource<'a, R: DeviceRuntime> {
    Candidates,
    Late(Option<&'a PreflightSlot<R>>),
}

pub(super) enum PreparedInitialization<R: DeviceRuntime> {
    Raw(PreparedContinuousRequest<R>),
    Expansion(PreparedExpansion<R>),
}
pub(super) struct PreparedExpansion<R: DeviceRuntime> {
    preflight: Option<Arc<PreflightSlot<R>>>,
    #[cfg(test)]
    reused_preflight: bool,
    staged: Option<Box<cohort::PreparedCohort<R>>>,
    correlation: Option<ferrum_types::ImageRequestCorrelation>,
    pipeline: Arc<()>,
    identity: IngressIdentity,
    job: u64,
    assets: Arc<NativeTextExpansion>,
    prepared: PreparedTextExpansion,
    requirements: InitializationRequirements,
    visual: Option<PreparedVisual<R>>,
    ingress_backing_bytes: usize,
    phase: Option<HostMemoryScope>,
    output_credit: usize,
    receipts: Vec<ImageStageReceipt>,
}
struct Initialization<R: DeviceRuntime> {
    correlation: Option<ferrum_types::ImageRequestCorrelation>,
    prompt_trace: Option<u64>,
    pipeline: Arc<()>,
    identity: IngressIdentity,
    job: u64,
    output_credit: usize,
    receipts: Vec<ImageStageReceipt>,
    state: InitializationState<R>,
}
/// A peer preparing behind a blocked FIFO head has no batch, but also
/// has no authority to submit work or change the installed weights.
pub(super) enum InitializationBoundary<'a, 'r, R: DeviceRuntime> {
    MetadataOnly,
    Idle,
    Paused(
        &'a mut ContinuousBatch<R>,
        &'a [&'r mut ContinuousRequest<R>],
    ),
}
type MetadataTask<R> =
    downstream::PreparationTask<(EffectiveRequest, PreparedContinuousRequest<R>)>;

enum InitializationState<R: DeviceRuntime> {
    Vision(VisionInitialization<R>),
    Expansion(ProductExpansionPhase<R>),
    PrepareDownstream {
        effective: EffectiveRequest,
        main_vision: Option<Arc<DeferredMainVisionReuse>>,
    },
    PreparingDownstream {
        task: MetadataTask<R>,
        // Only speculative work can fail due to the still-live shared grant.
        retry_after_retirement: Option<Box<EffectiveRequest>>,
        main_vision: Option<Arc<DeferredMainVisionReuse>>,
    },
    Downstream {
        effective: EffectiveRequest,
        prepared: PreparedContinuousRequest<R>,
    },
    Done,
}
impl<R: DeviceRuntime> InitializationState<R> {
    fn can_advance_metadata(&self) -> bool {
        matches!(
            self,
            Self::PrepareDownstream { .. } | Self::PreparingDownstream { .. }
        )
    }
}

struct ExpansionCleanupFailure {
    error: ferrum_types::FerrumError,
    cleanup: ferrum_execution::executor_lifecycle::ExecutorShutdownObserver,
}
impl std::fmt::Display for ExpansionCleanupFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "prompt expansion: {}; cleanup {:?}",
            self.error,
            self.cleanup.snapshot().phase()
        )
    }
}
impl std::error::Error for ExpansionCleanupFailure {}
impl std::fmt::Debug for ExpansionCleanupFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(self, f)
    }
}

impl<R: DeviceRuntime> PH3ImagePipeline<R> {
    pub(super) fn bind_initialization_correlation(
        &self,
        prepared: &mut ImageBatchPreparation,
        correlation: ferrum_types::ImageRequestCorrelation,
    ) {
        if let Ok(prepared) = prepared.get_mut::<PreparedInitialization<R>>() {
            match prepared {
                PreparedInitialization::Raw(prepared) => {
                    prepared.link_correlation(self, correlation)
                }
                PreparedInitialization::Expansion(prepared) => {
                    prepared.correlation = Some(correlation)
                }
            }
        }
    }
    /// The synchronous entrypoint drives exactly the same initialization
    /// transitions. The service uses individual advancements between forwards.
    pub(super) fn start_initialization_blocking(
        &mut self,
        prepared: ImageBatchPreparation,
        input: ImageRequestRef<'_>,
    ) -> InitResult<ImageDenoisingRequest> {
        let initialization = match self.begin_initialization(prepared, input)? {
            ImageInitializationOutcome::Ready(request) => return Ok(request),
            ImageInitializationOutcome::Pending(initialization) => initialization,
        };
        self.continue_initialization_blocking(initialization, input)
    }
    pub(super) fn continue_initialization_blocking(
        &mut self,
        mut initialization: ImageRequestInitialization,
        input: ImageRequestRef<'_>,
    ) -> InitResult<ImageDenoisingRequest> {
        struct ThreadWake(std::thread::Thread);
        impl std::task::Wake for ThreadWake {
            fn wake(self: Arc<Self>) {
                self.0.unpark();
            }
            fn wake_by_ref(self: &Arc<Self>) {
                self.0.unpark();
            }
        }
        let wake = Waker::from(Arc::new(ThreadWake(std::thread::current())));
        let _subscription = self.execution.host.subscribe_capacity(wake.clone());
        loop {
            match self.advance_initialization(&mut initialization, input, false, &wake)? {
                ImageInitializationProgress::Ready(request) => return Ok(request),
                ImageInitializationProgress::Rejected { diagnostic } => {
                    return Err(ImageBatchError::Rejected(diagnostic))
                }
                ImageInitializationProgress::Cancelled => {
                    return Err(ImageBatchError::Rejected(
                        "image initialization cancelled".into(),
                    ))
                }
                ImageInitializationProgress::Pending {
                    made_progress: false,
                } => {
                    if matches!(
                        &initialization.get_mut::<Initialization<R>>()?.state,
                        InitializationState::Downstream { .. }
                    ) {
                        // A synchronous caller may itself hold older lanes or
                        // output credit. Waiting here cannot advance those
                        // owners; preserve the existing finite run admission.
                        return Err(ImageBatchError::Overloaded("expanded prompt cannot obtain image phase Host capacity in this synchronous call".into()));
                    }
                    std::thread::park();
                }
                ImageInitializationProgress::Pending {
                    made_progress: true,
                } => (),
            }
        }
    }
    fn program_slot(&mut self, assets: &NativeTextExpansion) -> Option<&mut ResidentProgram<R>> {
        (assets.weight_residency == PH3ImagePromptExpansionWeightResidency::Adaptive
            && self.execution.residency_policy()
                == crate::image_generation::ImageResidencyPolicy::Adaptive)
            .then_some(&mut self.execution.resident_stages.auxiliary)
    }

    fn compatible_program(
        &self,
        assets: &NativeTextExpansion,
        plan: ExpansionPlanRef<'_>,
        requirements: &ExpansionHostRequirements,
    ) -> InitResult<bool> {
        let Some(weights) = self.execution.resident_stages.auxiliary.ready() else {
            return Ok(false);
        };
        if let Some(compatible) = requirements.checked_attachment(weights) {
            return Ok(compatible);
        }
        assets
            .can_attach(
                &self.expansion_composition(),
                plan,
                &self.execution.host,
                weights,
            )
            .map_err(|error| preparation_error(error.into()))
    }

    fn expansion_composition(&self) -> RuntimeComposition<R> {
        RuntimeComposition::from_shared(
            self.execution.runtime.clone(),
            self.execution.registry.clone(),
            self.execution.materializers.clone(),
            self.execution.catalog.clone(),
        )
    }

    pub(super) fn prepare_initialization(
        &mut self,
        input: ImageRequestRef<'_>,
    ) -> InitResult<ImageBatchPreparation> {
        self.prepare_with_preflight(input, PreflightSource::Candidates)
    }

    pub(super) fn prepare_late_initialization(
        &mut self,
        input: ImageRequestRef<'_>,
        owner: &ImageRequestInitialization,
    ) -> InitResult<ImageBatchPreparation> {
        let slot = self.late_preflight_slot(owner);
        self.prepare_with_preflight(input, PreflightSource::Late(slot))
    }

    fn prepare_with_preflight(
        &mut self,
        input: ImageRequestRef<'_>,
        source: PreflightSource<'_, R>,
    ) -> InitResult<ImageBatchPreparation> {
        let assets = self.execution.sources.assets.clone();
        let Some(configured) = assets.expansion.as_ref() else {
            return self
                .prepare_continuous_image_request(input)
                .map(|p| ImageBatchPreparation::new(PreparedInitialization::Raw(p)))
                .map_err(preparation_error);
        };
        let request = match input {
            ImageRequestRef::Generate(request) => request,
            ImageRequestRef::Edit(request) => &request.generation,
        };
        let late = matches!(source, PreflightSource::Late(_));
        let mut preflight_timing = None;
        #[cfg(test)]
        let mut reused_preflight = false;
        let mut retain_us = 0;
        let mut validate = || -> Result<_> {
            ensure!(!self.is_stopped(), "H3 image pipeline is stopped");
            super::super::request::validate_request_metadata(
                request,
                &self.execution.config,
                self.execution.sources.assets.spatial_scale(),
            )?;
            let mut options = configured.options.clone();
            // Reuse the actual image runtime ceiling, respecting a smaller
            // explicit causal limit. This creates no independent allocation.
            let capacity = usize::try_from(self.execution.config.device_capacity_bytes)?;
            options.engine.memory.usable_capacity_bytes = Some(
                options
                    .engine
                    .memory
                    .usable_capacity_bytes
                    .unwrap_or(capacity)
                    .min(capacity),
            );
            let composition = self.expansion_composition();
            let (prepared, visual) = match input {
                ImageRequestRef::Generate(_) => (
                    configured.assets.prepare_text(
                        &request.prompt,
                        request.width,
                        request.height,
                        options.max_new_tokens,
                        options.prefill_chunk_tokens,
                        options.engine,
                    )?,
                    None,
                ),
                ImageRequestRef::Edit(edit) => {
                    let visual =
                        PreparedVisual::prepare(&configured.assets, &composition, self, edit)?;
                    let prepared = configured.assets.prepare_edits(
                        &request.prompt,
                        (request.width, request.height),
                        &visual.grids(),
                        visual.plan().config().architecture().merge_size(),
                        &options,
                    )?;
                    (prepared, Some(visual))
                }
            };
            // A sealed owner's slot is never advertised to normal preparation.
            // A late candidate cannot start its own sharing chain on a miss.
            let policy = self.execution.config.plan_cache;
            let share = self.execution.config.maximum_batch_size > 1
                && policy != crate::image_generation::ImagePlanCachePolicy::Disabled;
            let mut peer = match source {
                _ if !share => None,
                PreflightSource::Late(slot) => slot.and_then(PreflightSlot::plan),
                PreflightSource::Candidates => self
                    .expansion_preflight
                    .upgrade()
                    .and_then(|slot| slot.plan()),
            };
            let borrowed = peer.is_some();
            let started = tracing::enabled!(target: "ferrum.image.capacity", tracing::Level::DEBUG)
                .then(std::time::Instant::now);
            let causal = configured.assets.program_requirements_with_peer(
                &composition,
                ExpansionPlanRef::Single(&prepared),
                &self.execution.host,
                self.execution.resident_stages.auxiliary.ready(),
                (share && (!late || borrowed)).then_some(&mut peer),
            );
            preflight_timing =
                started.map(|start| (start.elapsed(), borrowed, causal.is_ok() && peer.is_some()));
            let causal = causal?;
            #[cfg(test)]
            {
                reused_preflight = borrowed && peer.is_some();
            }
            // A rejected suffix or later candidate must not keep the peer
            // alive after its owner leaves individual preparation.
            if borrowed {
                peer = None;
            }
            let visual_requirements = visual
                .as_ref()
                .map(|visual| visual.requirements(&self.execution.host))
                .transpose()?;
            let decoded_rgba = visual
                .as_ref()
                .map(|visual| visual.decoded_backing_bytes(&self.execution.host))
                .transpose()?
                .unwrap_or(0);
            let requirements =
                InitializationRequirements::new(causal, visual_requirements, decoded_rgba)?;
            let ingress_backing_bytes = input.encoded_backing_bytes();
            // Check the lower bound during metadata preparation. The actual
            // installation can change before the later reservation, which
            // checks the selected cold or attached budget in full.
            let mut peak = requirements
                .claims(
                    configured.assets.weight_residency
                        == PH3ImagePromptExpansionWeightResidency::Adaptive
                        && self.execution.residency_policy()
                            == crate::image_generation::ImageResidencyPolicy::Adaptive,
                )
                .to_vec();
            peak.push((HostMemoryClass::InputPreprocess, ingress_backing_bytes));
            self.execution
                .check_scope_capacity_with_retained_diagnostics(&peak)?;
            let peer = peer.and_then(|plan| {
                let started = preflight_timing.map(|_| std::time::Instant::now());
                let retained = self.execution.plan_cache.admit_preflight(policy, plan);
                if let Some(start) = started {
                    retain_us = u64::try_from(start.elapsed().as_micros()).unwrap_or(u64::MAX);
                }
                retained
            });
            Ok((prepared, requirements, visual, ingress_backing_bytes, peer))
        };
        let validated = validate();
        if let Some((elapsed, borrowed, has_plan)) = preflight_timing {
            let retained = validated
                .as_ref()
                .is_ok_and(|(_, _, _, _, peer)| peer.is_some());
            let reused = borrowed && has_plan;
            let outcome = match (validated.is_ok(), borrowed, has_plan, retained) {
                (false, ..) => "error",
                (_, true, true, _) => "reused",
                (_, true, false, _) => "mismatch",
                (_, _, _, true) => "retained",
                (_, _, true, _) => "declined",
                _ => "bypass",
            };
            tracing::debug!(target: "ferrum.image.capacity", outcome, reused, retained, late,
                causal_us = u64::try_from(elapsed.as_micros()).unwrap_or(u64::MAX),
                retain_us, "expansion admission plan");
        }
        let (prepared, requirements, visual, ingress_backing_bytes, preflight) =
            validated.map_err(preparation_error)?;
        let job = self.execution.next_job;
        self.execution.next_job = job
            .checked_add(1)
            .ok_or_else(|| ImageBatchError::Rejected("H3 request identity exhausted".into()))?;
        if let Some(plan) = &preflight {
            self.expansion_preflight = Arc::downgrade(plan);
        }
        Ok(ImageBatchPreparation::new(
            PreparedInitialization::<R>::Expansion(PreparedExpansion {
                preflight,
                #[cfg(test)]
                reused_preflight,
                staged: None,
                correlation: None,
                pipeline: self.execution.service_preparation_identity.clone(),
                identity: IngressIdentity::new(input),
                job,
                assets: configured.assets.clone(),
                prepared,
                requirements,
                visual,
                ingress_backing_bytes,
                phase: None,
                output_credit: 0,
                receipts: vec![],
            }),
        ))
    }

    pub(super) fn admit_initialization(
        &mut self,
        prepared: &mut ImageBatchPreparation,
        output_credit: usize,
    ) -> InitResult<bool> {
        let retained_input = prepared.retained_input_bytes();
        match prepared.get_mut::<PreparedInitialization<R>>()? {
            PreparedInitialization::Raw(prepared) => self
                .try_admit_continuous_request(prepared, output_credit, retained_input)
                .map_err(preparation_error),
            PreparedInitialization::Expansion(prepared) => {
                if !Arc::ptr_eq(
                    &prepared.pipeline,
                    &self.execution.service_preparation_identity,
                ) {
                    return Err(ImageBatchError::Rejected(
                        "prompt preparation belongs to another pipeline".into(),
                    ));
                }
                if prepared.phase.is_some() {
                    return Ok(true);
                }
                drop(prepared.preflight.take());
                let compatible = self.compatible_program(
                    &prepared.assets,
                    ExpansionPlanRef::Single(&prepared.prepared),
                    &prepared.requirements.causal,
                )?;
                let ready = self
                    .execution
                    .admit_program_peak(
                        prepared.requirements.peak,
                        compatible,
                        &mut prepared.receipts,
                    )
                    .map_err(|failure| self.h3_step_error(failure))?;
                if !ready {
                    return Err(ImageBatchError::InitializationAwaitDenoisingProgress {
                        diagnostic: "prompt expansion is waiting for original active image owners to release capacity".into(),
                    });
                }
                self.reserve_expansion_host(prepared, output_credit, retained_input)
            }
        }
    }

    fn reserve_expansion_host(
        &self,
        prepared: &mut PreparedExpansion<R>,
        output_credit: usize,
        retained_input: usize,
    ) -> InitResult<bool> {
        let claims = prepared
            .requirements
            .claims(self.execution.resident_stages.auxiliary.ready().is_some());
        prepared.phase = self.try_reserve_expansion_phase(
            &claims,
            retained_input,
            prepared.ingress_backing_bytes,
            output_credit,
        )?;
        if prepared.phase.is_some() {
            prepared.output_credit = output_credit;
        }
        Ok(prepared.phase.is_some())
    }

    // Only the new phase is reserved. Its own ingress and service owners
    // cannot be released in response to temporary capacity pressure.
    fn try_reserve_expansion_phase(
        &self,
        claims: &[(HostMemoryClass, usize)],
        retained_input: usize,
        ingress: usize,
        output_credit: usize,
    ) -> InitResult<Option<HostMemoryScope>> {
        let mut peak = claims.to_vec();
        peak.push((HostMemoryClass::InputPreprocess, retained_input));
        peak.push((HostMemoryClass::InputPreprocess, ingress));
        peak.push((HostMemoryClass::Output, output_credit));
        self.execution
            .check_scope_capacity_with_retained_diagnostics(&peak)
            .map_err(|e| preparation_error(e.into()))?;
        match self.execution.host.reserve_scope(claims) {
            Ok(phase) => Ok(Some(phase)),
            Err(error) if error.is_temporary_capacity() => Ok(None),
            Err(error) => Err(preparation_error(error.into())),
        }
    }

    pub(super) fn admit_initialization_at_boundary(
        &mut self,
        prepared: &mut ImageBatchPreparation,
        output_credit: usize,
        batch: Option<&mut ContinuousBatch<R>>,
        requests: &mut [&mut ContinuousRequest<R>],
    ) -> InitResult<bool> {
        let diagnostic = match self.admit_initialization(prepared, output_credit) {
            Err(ImageBatchError::InitializationAwaitDenoisingProgress { diagnostic }) => diagnostic,
            other => return other,
        };
        let waiting = || ImageBatchError::InitializationAwaitDenoisingProgress {
            diagnostic: diagnostic.clone(),
        };
        let Some(batch) = batch else {
            return Err(waiting());
        };
        if requests.is_empty() || batch.suspended {
            return Err(waiting());
        }
        let retained_input = prepared.retained_input_bytes();
        let PreparedInitialization::Expansion(expansion) =
            prepared.get_mut::<PreparedInitialization<R>>()?
        else {
            return Err(waiting());
        };
        // Reserve the real auxiliary phase before destroying a runnable native
        // installation. The old cohort keeps its independent progress floor.
        if !self.reserve_expansion_host(expansion, output_credit, retained_input)? {
            return Ok(false);
        }
        let suspended = self
            .suspend_continuous_batch(batch, requests)
            .map_err(|failure| self.suspension_error(failure))?;
        if !suspended {
            drop(expansion.phase.take());
            return Err(waiting());
        }
        let ready = self
            .execution
            .admit_program_peak(
                expansion.requirements.peak,
                self.execution.resident_stages.auxiliary.ready().is_some(),
                &mut expansion.receipts,
            )
            .map_err(|failure| self.suspension_error(failure))?;
        if !ready {
            // No auxiliary native resources were acquired. Recreate the old
            // runnable cohort before returning an ordinary candidate refusal.
            drop(expansion.phase.take());
            self.restore_continuous_batch(batch, requests)
                .map_err(|failure| self.suspension_error(failure))?;
            return Err(waiting());
        }
        Ok(true)
    }

    pub(super) fn initialization_has_auxiliary_owner(
        &self,
        initialization: &ImageRequestInitialization,
    ) -> bool {
        initialization
            .get::<Initialization<R>>()
            .map_or(true, |initialization| {
                matches!(
                    initialization.state,
                    InitializationState::Vision(_) | InitializationState::Expansion(_)
                )
            })
    }

    pub(super) fn starts_downstream_stage(&self, pending: &ImageRequestInitialization) -> bool {
        pending.get::<Initialization<R>>().is_ok_and(|init| {
            Arc::ptr_eq(&init.pipeline, &self.execution.service_preparation_identity)
                && matches!(init.state, InitializationState::Downstream { .. })
        })
    }

    fn prepare_metadata_task(
        &self,
        permit: downstream::PreparationPermit,
        effective: EffectiveRequest,
        job: u64,
    ) -> Result<MetadataTask<R>> {
        let fork = self.metadata_preparation_fork();
        permit.spawn(move || {
            tracing::debug!(target: "ferrum.h3.metadata_preparation", job, "downstream metadata started");
            let prepared = fork.prepare_continuous_image_request_with_job(effective.as_ref(), job);
            tracing::debug!(target: "ferrum.h3.metadata_preparation", job, success = prepared.is_ok(), "downstream metadata finished");
            Ok((effective, prepared?))
        })
    }

    fn asynchronous_preparation(&self) -> bool {
        self.main_text_diagnostics.is_none()
            && self.main_vision_diagnostics.is_none()
            && self.final_latent_diagnostics.is_none()
            && self.dit_input_diagnostics.is_none()
    }

    pub(super) fn can_prepare_downstream_metadata(
        &self,
        waiter: &ImageRequestInitialization,
        candidate: &ImageRequestInitialization,
    ) -> bool {
        let (Ok(first), Ok(next)) = (
            waiter.get::<Initialization<R>>(),
            candidate.get::<Initialization<R>>(),
        ) else {
            return false;
        };
        // Only recipe preparation may run out of order. A completed recipe
        // still needs its own FIFO turn for admission and device execution.
        Arc::ptr_eq(
            &first.pipeline,
            &self.execution.service_preparation_identity,
        ) && Arc::ptr_eq(&first.pipeline, &next.pipeline)
            && matches!(first.state, InitializationState::Downstream { .. })
            && next.state.can_advance_metadata()
    }

    pub(super) fn suspension_error(
        &mut self,
        failure: ImageGenerationFailure<R>,
    ) -> ImageBatchError {
        self.execution.stopped = true;
        ImageBatchError::Fatal(Box::new(crate::image_generation::ImageGenerationError {
            failure,
            completed_stages: vec![],
            completed_steps: vec![],
        }))
    }

    pub(super) fn begin_initialization(
        &mut self,
        prepared: ImageBatchPreparation,
        input: ImageRequestRef<'_>,
    ) -> InitResult<ImageInitializationOutcome> {
        match prepared.into_inner::<PreparedInitialization<R>>()? {
            PreparedInitialization::Raw(prepared) => self
                .start_continuous_image_request(prepared, input)
                .map(ImageDenoisingRequest::new)
                .map(ImageInitializationOutcome::Ready)
                .map_err(|e| self.h3_initialization_error(e)),
            PreparedInitialization::Expansion(mut prepared) => {
                if !Arc::ptr_eq(
                    &prepared.pipeline,
                    &self.execution.service_preparation_identity,
                ) || !prepared.identity.matches(input)
                {
                    return Err(ImageBatchError::Rejected(
                        "prompt initialization ingress identity changed".into(),
                    ));
                }
                let phase = prepared.phase.take().ok_or_else(|| {
                    ImageBatchError::Rejected(
                        "prompt initialization requires its original Host phase".into(),
                    )
                })?;
                let prompt_trace = self.trace_phase_started(
                    prepared.correlation,
                    None,
                    crate::image_generation::continuous_trace::ImageTracePhase::PromptExpansion,
                );
                let state = match prepared.visual {
                    Some(visual) => Ok(InitializationState::Vision(VisionInitialization::new(
                        prepared.assets,
                        prepared.prepared,
                        visual,
                        phase,
                        prepared.requirements,
                    ))),
                    None => self
                        .initialize_expansion(
                            prepared.assets,
                            prepared.prepared,
                            phase,
                            prepared.job,
                            prepared.correlation,
                        )
                        .map(InitializationState::Expansion),
                };
                let state = match state {
                    Ok(state) => state,
                    Err(error) => {
                        self.trace_phase_finished(prompt_trace, crate::image_generation::continuous_trace::ImageTracePhaseOutcome::Failed);
                        return Err(error);
                    }
                };
                Ok(ImageInitializationOutcome::Pending(
                    ImageRequestInitialization::new(Initialization::<R> {
                        correlation: prepared.correlation,
                        prompt_trace,
                        pipeline: prepared.pipeline,
                        identity: prepared.identity,
                        job: prepared.job,
                        output_credit: prepared.output_credit,
                        receipts: prepared.receipts,
                        state,
                    }),
                ))
            }
        }
    }

    pub(super) fn advance_initialization(
        &mut self,
        opaque: &mut ImageRequestInitialization,
        input: ImageRequestRef<'_>,
        cancelled: bool,
        wake: &Waker,
    ) -> InitResult<ImageInitializationProgress> {
        self.advance_initialization_at_boundary(
            opaque,
            input,
            cancelled,
            wake,
            InitializationBoundary::Idle,
        )
    }

    pub(super) fn advance_initialization_at_boundary(
        &mut self,
        opaque: &mut ImageRequestInitialization,
        input: ImageRequestRef<'_>,
        cancelled: bool,
        wake: &Waker,
        boundary: InitializationBoundary<'_, '_, R>,
    ) -> InitResult<ImageInitializationProgress> {
        let retained_input = opaque.retained_input_bytes;
        let initialization = opaque.get_mut::<Initialization<R>>()?;
        if matches!(boundary, InitializationBoundary::MetadataOnly)
            && !initialization.state.can_advance_metadata()
        {
            return Err(ImageBatchError::Fatal(Box::new(
                ferrum_types::FerrumError::internal(
                    "metadata advance requires an unadmitted downstream recipe",
                ),
            )));
        }
        if !Arc::ptr_eq(
            &initialization.pipeline,
            &self.execution.service_preparation_identity,
        ) || !initialization.identity.matches(input)
        {
            self.execution.stopped = true;
            return Err(ImageBatchError::Fatal(Box::new(
                ferrum_types::FerrumError::request_validation(
                    "live prompt initialization ingress identity changed",
                ),
            )));
        }
        match &mut initialization.state {
            InitializationState::Vision(_) => {
                let InitializationState::Vision(visual) =
                    std::mem::replace(&mut initialization.state, InitializationState::Done)
                else {
                    unreachable!()
                };
                if cancelled {
                    self.trace_phase_finished(initialization.prompt_trace.take(),crate::image_generation::continuous_trace::ImageTracePhaseOutcome::Cancelled);
                    return Ok(ImageInitializationProgress::Cancelled);
                }
                match self.advance_visual_initialization(
                    visual,
                    initialization.job,
                    initialization.correlation,
                )? {
                    Ok(phase) => {
                        initialization.state = InitializationState::Expansion(phase);
                        Ok(ImageInitializationProgress::Pending {
                            made_progress: true,
                        })
                    }
                    Err(diagnostic) => {
                        self.trace_phase_finished(initialization.prompt_trace.take(),crate::image_generation::continuous_trace::ImageTracePhaseOutcome::Failed);
                        Ok(ImageInitializationProgress::Rejected { diagnostic })
                    }
                }
            }
            InitializationState::Expansion(phase) => {
                match phase.advance(cancelled, wake) {
                    Ok(ExpansionPhaseProgress::Pending { made_progress }) => {
                        Ok(ImageInitializationProgress::Pending { made_progress })
                    }
                    Ok(ExpansionPhaseProgress::Cancelled) => {
                        self.trace_phase_finished(initialization.prompt_trace.take(),crate::image_generation::continuous_trace::ImageTracePhaseOutcome::Cancelled);
                        initialization.state = InitializationState::Done;
                        Ok(ImageInitializationProgress::Cancelled)
                    }
                    Ok(ExpansionPhaseProgress::Expanded(text)) => {
                        self.trace_phase_finished(initialization.prompt_trace.take(),crate::image_generation::continuous_trace::ImageTracePhaseOutcome::Completed);
                        let effective = EffectiveRequest::from_expanded(input, text);
                        let prepared = match self.prepare_continuous_image_request_with_job(
                            effective.as_ref(),
                            initialization.job,
                        ) {
                            Ok(prepared) => prepared,
                            Err(error) => {
                                initialization.state = InitializationState::Done;
                                return Ok(ImageInitializationProgress::Rejected {
                                    diagnostic: format!(
                                        "expanded prompt cannot prepare image: {error:#}"
                                    ),
                                });
                            }
                        };
                        if let Some(correlation) = initialization.correlation {
                            prepared.link_correlation(self, correlation);
                        }
                        initialization.state = InitializationState::Downstream {
                            effective,
                            prepared,
                        };
                        Ok(ImageInitializationProgress::Pending {
                            made_progress: true,
                        })
                    }
                    Err(error) => {
                        self.trace_phase_finished(initialization.prompt_trace.take(),crate::image_generation::continuous_trace::ImageTracePhaseOutcome::Failed);
                        let cleanup = phase.cleanup();
                        if cleanup.snapshot().phase() == ExecutorShutdownPhase::Retired {
                            initialization.state = InitializationState::Done;
                            Ok(ImageInitializationProgress::Rejected {
                                diagnostic: error.to_string(),
                            })
                        } else {
                            self.execution.stopped = true;
                            Err(ImageBatchError::Fatal(Box::new(ExpansionCleanupFailure {
                                error,
                                cleanup,
                            })))
                        }
                    }
                }
            }
            InitializationState::PrepareDownstream { .. } => {
                if cancelled {
                    initialization.state = InitializationState::Done;
                    return Ok(ImageInitializationProgress::Cancelled);
                }
                // Diagnostic callbacks stay on their original synchronous path.
                // A cohort may prepare one request while existing lanes execute.
                if self.asynchronous_preparation() {
                    let Some(permit) = downstream::PreparationPermit::try_acquire(
                        &self.downstream_preparation,
                        Some(wake),
                    ) else {
                        return Ok(ImageInitializationProgress::Pending {
                            made_progress: false,
                        });
                    };
                    let InitializationState::PrepareDownstream {
                        effective,
                        main_vision,
                    } = std::mem::replace(&mut initialization.state, InitializationState::Done)
                    else {
                        unreachable!()
                    };
                    let task = self
                        .prepare_metadata_task(permit, effective, initialization.job)
                        .map_err(preparation_error)?;
                    initialization.state = InitializationState::PreparingDownstream {
                        task,
                        main_vision,
                        retry_after_retirement: None,
                    };
                    // Only the device owner may advance the next installation.
                    // Never delay a live denoising wave to speculate on a join.
                    if matches!(boundary, InitializationBoundary::Idle) {
                        self.overlap_denoiser_installation(initialization)?;
                    }
                    return Ok(ImageInitializationProgress::Pending {
                        made_progress: true,
                    });
                }
                Ok(downstream_progress(
                    self.prepare_downstream_on_owner(initialization),
                ))
            }
            InitializationState::PreparingDownstream {
                task,
                main_vision,
                retry_after_retirement,
            } => {
                // Cancellation waits for this metadata-only owner to retire;
                // no thread or source backing is detached from its request.
                if cancelled {
                    initialization.state = InitializationState::Done;
                    return Ok(ImageInitializationProgress::Cancelled);
                }
                match task.poll() {
                    std::task::Poll::Pending => Ok(ImageInitializationProgress::Pending {
                        made_progress: false,
                    }),
                    std::task::Poll::Ready(Ok((effective, prepared))) => {
                        if let Err(error) = prepared.validate_device_capacity(self) {
                            initialization.state = InitializationState::Done;
                            return Ok(ImageInitializationProgress::Rejected {
                                diagnostic: format!("expanded prompt image capacity: {error:#}"),
                            });
                        }
                        let main_vision = main_vision.take();
                        let result = self.finish_downstream_preparation(
                            initialization,
                            effective,
                            prepared,
                            main_vision,
                        );
                        // The worker yields a real forward between publication
                        // and device admission. Only speculate on metadata if
                        // that forward will preserve the proposed membership.
                        if let (
                            InitializationBoundary::Paused(batch, members),
                            InitializationState::Downstream { prepared, .. },
                        ) = (boundary, &initialization.state)
                        {
                            let total = self.execution.sources.assets.schedule.steps().len();
                            if super::continuation::keeps_members_after_forward(
                                members.iter().map(|request| request.step_index()),
                                total,
                            ) {
                                batch.prepare_join(self, members, prepared.geometry());
                            }
                        }
                        Ok(downstream_progress(result))
                    }
                    std::task::Poll::Ready(Err(error)) => {
                        if let Some(effective) = retry_after_retirement.take() {
                            tracing::debug!(target: "ferrum.h3.metadata_preparation", job = initialization.job, %error, "retry metadata after retirement");
                            initialization.state = InitializationState::PrepareDownstream {
                                effective: *effective,
                                main_vision: main_vision.take(),
                            };
                            return Ok(ImageInitializationProgress::Pending {
                                made_progress: true,
                            });
                        }
                        initialization.state = InitializationState::Done;
                        Ok(ImageInitializationProgress::Rejected {
                            diagnostic: format!("expanded prompt cannot prepare image: {error:#}"),
                        })
                    }
                }
            }
            InitializationState::Downstream { prepared, .. } => {
                if cancelled {
                    initialization.state = InitializationState::Done;
                    return Ok(ImageInitializationProgress::Cancelled);
                }
                let admitted = match self.try_admit_continuous_request(
                    prepared,
                    initialization.output_credit,
                    retained_input,
                ) {
                    Ok(admitted) => admitted,
                    Err(error) => {
                        initialization.state = InitializationState::Done;
                        return Ok(ImageInitializationProgress::Rejected {
                            diagnostic: format!("expanded prompt image admission: {error:#}"),
                        });
                    }
                };
                if !admitted {
                    return Ok(opaque.pending_host_capacity(self.host_account()));
                }
                if let InitializationBoundary::Paused(batch, members) = boundary {
                    batch.prepare_join(self, members, prepared.geometry());
                }
                let InitializationState::Downstream {
                    effective,
                    prepared,
                } = std::mem::replace(&mut initialization.state, InitializationState::Done)
                else {
                    unreachable!()
                };
                let mut request =
                    match self.start_continuous_image_request(prepared, effective.as_ref()) {
                        Ok(request) => request,
                        Err(error) => {
                            return match self.h3_initialization_error(error) {
                                fatal @ ImageBatchError::Fatal(_) => Err(fatal),
                                rejected => Ok(ImageInitializationProgress::Rejected {
                                    diagnostic: rejected.to_string(),
                                }),
                            }
                        }
                    };
                request
                    .stages
                    .splice(0..0, std::mem::take(&mut initialization.receipts));
                Ok(ImageInitializationProgress::Ready(
                    ImageDenoisingRequest::with_single_work(request, |request| {
                        let geometry = &request.geometry;
                        let shape = std::iter::once(&geometry.target)
                            .chain(&geometry.references)
                            .flat_map(|image| [image.latent_height(), image.latent_width()])
                            .collect();
                        let mut members = request.single.recipe.request_row_runs();
                        let runs = members.next()?;
                        if members.next().is_some() {
                            return None;
                        }
                        let rows = runs
                            .iter()
                            .try_fold(0_u64, |n, run| n.checked_add(run.length()))?;
                        Some((shape, rows))
                    }),
                ))
            }
            InitializationState::Done => Err(ImageBatchError::Rejected(
                "image initialization is terminal".into(),
            )),
        }
    }

    /// The pipeline can already have an exact, geometry-independent install
    /// plan from a previous request. Once expansion is retired and the two
    /// owners provably cannot coexist, overlap this mandatory swap with the
    /// CPU build. No request-specific graph or KV is run speculatively.
    fn overlap_denoiser_installation(&mut self, init: &mut Initialization<R>) -> InitResult<()> {
        use crate::image_generation::{ImageStage, PreparedImageStage};
        let execution = &self.execution;
        let resident = &execution.resident_stages;
        if resident.auxiliary.ready().is_none()
            || resident.has_weights(ImageStage::Denoiser)
            || execution.execution_host.is_some()
        {
            return Ok(());
        }
        // Until a native operation starts this is only an optimization.
        // Request admission owns any rejection, including a hard Host limit.
        let prepare = || -> Result<Option<_>> {
            let Some(install) =
                PreparedImageStage::cached_weight_installation(ImageStage::Denoiser, execution)?
            else {
                return Ok(None);
            };
            if !execution.requires_auxiliary_retirement(&install)? {
                return Ok(None);
            }
            let (weights, backing) = self.source_backing_budget(&[&install])?;
            let budget = ExecutionHostBudget {
                weights,
                staging: self.static_staging_budget(&[&install])?,
                ..Default::default()
            };
            let work = execution.host.reserve_scope(&budget.claims())?;
            Ok(Some((install, work, backing)))
        };
        let (install, work, backing) = match prepare() {
            Ok(Some(grant)) => grant,
            Ok(None) => return Ok(()),
            Err(reason) => {
                tracing::debug!(target: "ferrum.image.capacity", %reason,
                    "deferring denoiser installation to request admission");
                return Ok(());
            }
        };
        self.execution
            .resident_stages
            .auxiliary
            .retire()
            .map_err(|failure| self.h3_step_error(failure))?;
        self.execution.execution_host = Some(work.account());
        let result = match self
            .execution
            .start_stage(install, init.job, &mut init.receipts)
        {
            Ok(active) => self.execution.finish_stage(active, &mut init.receipts),
            Err(failure) => defer_unsubmitted_installation(failure),
        };
        self.execution.execution_host = None;
        result.map_err(|source| {
            self.h3_initialization_error(crate::image_generation::ImageGenerationError {
                failure: ImageGenerationFailure::Pipeline {
                    source: Box::new(source),
                    stages: Vec::new(),
                    weights: Vec::new(),
                    host_scopes: vec![work],
                    host_backing: backing,
                },
                completed_stages: std::mem::take(&mut init.receipts),
                completed_steps: Vec::new(),
            })
        })
    }

    fn prepare_downstream_on_owner(
        &self,
        initialization: &mut Initialization<R>,
    ) -> std::result::Result<(), String> {
        let InitializationState::PrepareDownstream {
            effective,
            main_vision,
        } = std::mem::replace(&mut initialization.state, InitializationState::Done)
        else {
            return Err("H3 expansion did not yield a downstream request".into());
        };
        let prepared = self
            .prepare_continuous_image_request_with_job(effective.as_ref(), initialization.job)
            .map_err(|error| format!("expanded prompt cannot prepare image: {error:#}"))?;
        self.finish_downstream_preparation(initialization, effective, prepared, main_vision)
    }

    // Bind on the original execution owner after device validation and before admission.
    fn finish_downstream_preparation(
        &self,
        initialization: &mut Initialization<R>,
        effective: EffectiveRequest,
        mut prepared: PreparedContinuousRequest<R>,
        main_vision: Option<Arc<DeferredMainVisionReuse>>,
    ) -> std::result::Result<(), String> {
        if let Some(shared) = main_vision {
            let host = &self.execution.host;
            match prepared
                .main_vision_output_capacity(host)
                .and_then(|bytes| shared.resolve(bytes))
            {
                Ok(Some(cohort)) => prepared.bind_main_vision_reuse(cohort),
                Ok(None) => (),
                Err(error) => {
                    initialization.state = InitializationState::Done;
                    return Err(format!("expanded prompt main vision capacity: {error:#}"));
                }
            }
        }
        if let Some(correlation) = initialization.correlation {
            prepared.link_correlation(self, correlation);
        }
        initialization.state = InitializationState::Downstream {
            effective,
            prepared,
        };
        Ok(())
    }
}

/// Only stage start can fall back. Failed retirement and indeterminate uploads
/// retain their original owners and go through fatal initialization cleanup.
fn defer_unsubmitted_installation<R: DeviceRuntime>(
    failure: ImageGenerationFailure<R>,
) -> std::result::Result<(), ImageGenerationFailure<R>> {
    match failure {
        ImageGenerationFailure::Preflight(reason) => {
            tracing::debug!(target: "ferrum.image.capacity", %reason,
                "deferring unsubmitted installation to request admission");
            Ok(())
        }
        other => clean_capacity_failure(other),
    }
}

fn downstream_progress(result: std::result::Result<(), String>) -> ImageInitializationProgress {
    match result {
        Ok(()) => ImageInitializationProgress::Pending {
            made_progress: true,
        },
        Err(diagnostic) => ImageInitializationProgress::Rejected { diagnostic },
    }
}
