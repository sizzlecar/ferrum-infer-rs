//! One visual input on the pipeline's original serial actor. Binding returns
//! the original phase after actual visual retirement, before causal install.
use super::*;
use crate::image_generation::p_h3::expansion::vision::{
    ExpansionVisionFailure, ExpansionVisionHostRequirements, ExpansionVisionOptions,
    PreparedExpansionVision,
};
use crate::image_generation::{ImageEditRequest, ImagePlanCachePolicy};
use ferrum_execution::TensorExecutionOutput;
use ferrum_models::{
    qwen3_vl_vision::hf::Qwen3VLVisionHfImagePlan,
    qwen_image21::image_input::{png_dimensions_hint, ImageInputLimits, ManagedRgba8Image},
};

pub(super) const PROGRAM_CAPACITY_AFTER_VISION: &str =
    "insufficient device capacity for prompt expansion after vision";

pub(super) struct PreparedVisual<R: DeviceRuntime> {
    additional: Vec<PreparedVisual<R>>,
    producer: Arc<PreparedExpansionVision<R>>,
    encoded: ManagedHostBytes,
    dimensions: (u32, u32),
    limits: ImageInputLimits,
}
impl<R: DeviceRuntime> PreparedVisual<R> {
    pub fn prepare(
        assets: &NativeTextExpansion,
        composition: &RuntimeComposition<R>,
        pipeline: &mut PH3ImagePipeline<R>,
        request: &ImageEditRequest,
    ) -> Result<Self> {
        ensure!(
            (1..=8).contains(&request.image_count()),
            "H3 requires 1..=8 ordered image inputs"
        );
        let mut images = request
            .images()
            .map(|image| Self::prepare_image(assets, composition, pipeline, image))
            .collect::<Result<Vec<_>>>()?;
        let mut first = images.remove(0);
        first.additional = images;
        Ok(first)
    }
    fn prepare_image(
        assets: &NativeTextExpansion,
        composition: &RuntimeComposition<R>,
        pipeline: &mut PH3ImagePipeline<R>,
        image: &ManagedHostBytes,
    ) -> Result<Self> {
        let host = &pipeline.execution.host;
        let config = &pipeline.execution.config;
        let active = &mut pipeline.expansion_visual;
        ensure!(
            host.owns(image) && image.class() == HostMemoryClass::InputPreprocess,
            "prompt expansion PNG requires its original Input Host owner"
        );
        let visual = assets.visual_assets().context(
            "image-conditioned prompt expansion requires validated visual sources and processor",
        )?;
        let limits = visual.processor().image_limits();
        let dimensions = png_dimensions_hint(image.bytes(), limits)
            .context("prompt expansion requires a bounded static RGB/RGBA8 PNG header")?;
        let options = ExpansionVisionOptions {
            limits: visual.limits(),
            profile: visual.profile().clone(),
            device_capacity_bytes: config.device_capacity_bytes,
            static_policy: config.static_initialization,
            executor: config.executor,
        };
        // Only the compiled producer may outlive the last request. PNGs,
        // outputs, Host grants and execution sessions remain request-local.
        let reuse = config.plan_cache != ImagePlanCachePolicy::Disabled;
        if !reuse || !assets.retain_vision_plan {
            pipeline.retained_visual = None;
        }
        let producer = match active.upgrade().filter(|plan| {
            reuse && plan.matches_compilation(visual, composition.runtime(), dimensions, &options)
        }) {
            Some(plan) => plan,
            None => {
                let plan = Arc::new(PreparedExpansionVision::compile_assets(
                    composition,
                    visual.clone(),
                    dimensions.0,
                    dimensions.1,
                    options,
                )?);
                if reuse {
                    *active = Arc::downgrade(&plan);
                    if assets.retain_vision_plan {
                        pipeline.retained_visual = Some(plan.clone());
                    }
                }
                plan
            }
        };
        Ok(Self {
            additional: Vec::new(),
            producer,
            encoded: image.clone(),
            dimensions,
            limits,
        })
    }
    pub fn plan(&self) -> &Qwen3VLVisionHfImagePlan {
        self.producer.plan()
    }
    fn images(&self) -> impl Iterator<Item = &Self> {
        std::iter::once(self).chain(&self.additional)
    }
    pub fn grids(&self) -> Vec<ferrum_models::qwen3_vl_vision::Qwen3VLVisionGrid> {
        self.images()
            .map(|image| image.plan().config().grid().clone())
            .collect()
    }
    pub fn requirements(
        &self,
        host: &HostMemoryAccount,
    ) -> Result<ExpansionVisionHostRequirements> {
        self.producer.host_requirements(host)?.combine(
            self.additional
                .iter()
                .map(|image| image.producer.host_requirements(host))
                .collect::<Result<Vec<_>>>()?,
        )
    }
    pub fn decoded_backing_bytes(&self, host: &HostMemoryAccount) -> Result<usize> {
        self.images().try_fold(0usize, |peak, image| {
            let bytes = u64::from(image.dimensions.0)
                .checked_mul(u64::from(image.dimensions.1))
                .and_then(|n| n.checked_mul(4))
                .context("decoded visual PNG capacity overflow")?;
            Ok(peak.max(host.backing_bytes(usize::try_from(bytes)?)?))
        })
    }

    fn same_image(&self, other: &Self) -> bool {
        self.images().count() == other.images().count()
            && self.images().zip(other.images()).all(|(this, other)| {
                this.dimensions == other.dimensions
            && this.producer.same_reuse_domain(&other.producer)
            // Original encoded bytes are immutable and compared in full.
            // Different encodings of equal pixels may miss; no hash collision
            // or prompt/file-name identity can produce a hit.
            && this.encoded.bytes() == other.encoded.bytes()
            })
    }
}

/// At most one completed Output owner, held by the cohort rather than its
/// first member. Drop before a miss acquires a new producer or causal install.
pub(super) struct RetainedCohortVisual<R: DeviceRuntime> {
    assets: Arc<NativeTextExpansion>,
    visual: PreparedVisual<R>,
    output: Vec<TensorExecutionOutput>,
    producer_job: u64,
    producer_request_id: Option<uuid::Uuid>,
}
impl<R: DeviceRuntime> RetainedCohortVisual<R> {
    pub(super) fn new(
        assets: Arc<NativeTextExpansion>,
        visual: PreparedVisual<R>,
        output: Vec<TensorExecutionOutput>,
        producer_job: u64,
        correlation: Option<ferrum_types::ImageRequestCorrelation>,
    ) -> Self {
        Self {
            assets,
            visual,
            output,
            producer_job,
            producer_request_id: correlation.map(|c| c.request_id),
        }
    }

    pub(super) fn matches(
        &self,
        assets: &Arc<NativeTextExpansion>,
        visual: &PreparedVisual<R>,
    ) -> bool {
        Arc::ptr_eq(&self.assets, assets) && self.visual.same_image(visual)
    }
}

pub(super) struct VisionInitialization<R: DeviceRuntime> {
    assets: Arc<NativeTextExpansion>,
    prepared: PreparedTextExpansion,
    visual: PreparedVisual<R>,
    phase: HostMemoryScope,
    requirements: InitializationRequirements,
}
impl<R: DeviceRuntime> VisionInitialization<R> {
    pub fn new(
        assets: Arc<NativeTextExpansion>,
        prepared: PreparedTextExpansion,
        visual: PreparedVisual<R>,
        phase: HostMemoryScope,
        requirements: InitializationRequirements,
    ) -> Self {
        Self {
            assets,
            prepared,
            visual,
            phase,
            requirements,
        }
    }
}

/// Recoverable rejection returns the same grant. A cohort can drop this
/// member's preparation and use the grant for another member's visual input;
/// an uncertain native retirement instead follows the ordinary fatal owner.
pub(super) enum VisualInputBinding {
    Bound {
        phase: HostMemoryScope,
        output: Vec<TensorExecutionOutput>,
    },
    Rejected {
        phase: HostMemoryScope,
        diagnostic: String,
    },
}

impl<R: DeviceRuntime> PH3ImagePipeline<R> {
    pub(super) fn initialize_expansion(
        &mut self,
        assets: Arc<NativeTextExpansion>,
        mut prepared: PreparedTextExpansion,
        phase: HostMemoryScope,
        job: u64,
        correlation: Option<ferrum_types::ImageRequestCorrelation>,
    ) -> InitResult<ProductExpansionPhase<R>> {
        assets
            .configure_request_timing(
                &mut prepared,
                self.execution.config.executor.device_timing_mode,
            )
            .map_err(|error| preparation_error(error.into()))?;
        let diagnostics = match self.prompt_expansion_diagnostics {
            super::super::super::PH3ImagePromptExpansionDiagnosticPolicy::Disabled => None,
            policy => self.execution.continuous_trace.as_ref().map(|trace| {
                crate::image_generation::p_h3::expansion::DiagnosticContext {
                    policy,
                    trace: trace.handle(),
                    job,
                    request_id: correlation.map(|c| c.request_id),
                }
            }),
        };
        ProductExpansionPhase::initialize_with_diagnostics(
            assets.clone(),
            self.expansion_composition(),
            prepared,
            phase,
            diagnostics,
            self.program_slot(&assets),
        )
        .map_err(|error| {
            if error.cleanup().is_some() {
                self.execution.stopped = true;
                ImageBatchError::Fatal(Box::new(error))
            } else {
                ImageBatchError::Rejected(error.to_string())
            }
        })
    }

    pub(super) fn advance_visual_initialization(
        &mut self,
        mut pending: VisionInitialization<R>,
        job: u64,
        correlation: Option<ferrum_types::ImageRequestCorrelation>,
    ) -> InitResult<std::result::Result<ProductExpansionPhase<R>, String>> {
        let phase = match self.bind_visual_input(
            &pending.assets,
            &mut pending.prepared,
            &pending.visual,
            pending.phase,
            job,
            correlation,
        )? {
            VisualInputBinding::Bound { phase, output } => {
                drop(output);
                phase
            }
            VisualInputBinding::Rejected { phase, diagnostic } => {
                drop(phase);
                return Ok(Err(diagnostic));
            }
        };
        if !self
            .execution
            .trim_producer_for_program(pending.requirements.peak)
            .map_err(|failure| self.h3_step_error(failure))?
        {
            return Ok(Err(PROGRAM_CAPACITY_AFTER_VISION.into()));
        }
        match self.initialize_expansion(pending.assets, pending.prepared, phase, job, correlation) {
            Ok(phase) => Ok(Ok(phase)),
            Err(ImageBatchError::Rejected(diagnostic)) => Ok(Err(diagnostic)),
            Err(error) => Err(error),
        }
    }

    /// Produce and bind one image without installing causal weights. The
    /// caller retains source requirements and owns subsequent admission.
    pub(super) fn bind_visual_input(
        &mut self,
        assets: &NativeTextExpansion,
        prepared: &mut PreparedTextExpansion,
        visual: &PreparedVisual<R>,
        phase: HostMemoryScope,
        job: u64,
        correlation: Option<ferrum_types::ImageRequestCorrelation>,
    ) -> InitResult<VisualInputBinding> {
        self.bind_visual_input_with_reuse(assets, prepared, visual, phase, job, correlation, None)
    }

    pub(super) fn bind_visual_input_with_reuse(
        &mut self,
        assets: &NativeTextExpansion,
        prepared: &mut PreparedTextExpansion,
        visual: &PreparedVisual<R>,
        phase: HostMemoryScope,
        job: u64,
        correlation: Option<ferrum_types::ImageRequestCorrelation>,
        retained: Option<&RetainedCohortVisual<R>>,
    ) -> InitResult<VisualInputBinding> {
        // Compilation completed before this producer boundary. Keep the
        // original result/phase owner intact, including recoverable rejection.
        let span = self.trace_phase_started(
            correlation,
            None,
            crate::image_generation::continuous_trace::ImageTracePhase::PromptExpansionVision,
        );
        let result = self.bind_visual_input_inner(assets, prepared, visual, phase, job, retained);
        if let Ok(VisualInputBinding::Bound { output, .. }) = &result {
            prepared.record_vision_binding(
                crate::image_generation::p_h3::expansion::VisionBindingReceipt {
                    reused: retained.is_some(),
                    producer_job: retained.map_or(job, |r| r.producer_job),
                    producer_request_id: retained
                        .map(|r| r.producer_request_id)
                        .unwrap_or_else(|| correlation.map(|c| c.request_id)),
                    output_bytes: output.iter().map(|value| value.bytes().len()).sum(),
                },
            );
        }
        self.trace_phase_finished(
            span,
            if matches!(&result, Ok(VisualInputBinding::Bound { .. })) {
                crate::image_generation::continuous_trace::ImageTracePhaseOutcome::Completed
            } else {
                crate::image_generation::continuous_trace::ImageTracePhaseOutcome::Failed
            },
        );
        result
    }

    fn bind_visual_input_inner(
        &mut self,
        assets: &NativeTextExpansion,
        prepared: &mut PreparedTextExpansion,
        visual: &PreparedVisual<R>,
        phase: HostMemoryScope,
        job: u64,
        retained: Option<&RetainedCohortVisual<R>>,
    ) -> InitResult<VisualInputBinding> {
        let host = phase.account();
        if let Some(retained) = retained {
            ensure_reuse_identity(assets, visual, retained).map_err(preparation_error)?;
            return Ok(
                match assets.bind_image_outputs(prepared, &host, &retained.output) {
                    Ok(()) => VisualInputBinding::Bound {
                        phase,
                        output: retained.output.clone(),
                    },
                    Err(error) => VisualInputBinding::Rejected {
                        phase,
                        diagnostic: format!("reused visual prompt causal bridge: {error}"),
                    },
                },
            );
        }
        let share = self.program_slot(assets).is_some();
        let mut weights = share.then_some(&mut self.execution.resident_stages.producer);
        let Some(actor) = self.execution.serial_actor.as_mut() else {
            return Ok(VisualInputBinding::Rejected {
                phase,
                diagnostic: "image serial actor is closed".into(),
            });
        };
        let request = RequestIdentity::new(format!("request.image.h3.{job}"))
            .map_err(|e| preparation_error(e.into()))?;
        let suffix = |index| {
            if index == 0 {
                String::new()
            } else {
                format!(".picture{}", index + 1)
            }
        };
        // Use the exact same compiled producer only within this request.
        // Preserve picture order, including when a different plan intervenes.
        let pictures = visual.images().enumerate().collect::<Vec<_>>();
        let mut phase = phase;
        let mut outputs = Vec::with_capacity(pictures.len());
        for group in pictures.chunk_by(|(_, a), (_, b)| Arc::ptr_eq(&a.producer, &b.producer)) {
            let (start, first) = group[0];
            let transaction = TransactionId::new(format!(
                "transaction.image.h3.{job}.prompt_vision{}",
                suffix(start)
            ))
            .map_err(|e| preparation_error(e.into()))?;
            let decoded = group.iter().map(|&(index, picture)| {
                let decoded =
                    ManagedRgba8Image::decode_png(&host, &picture.encoded, picture.limits)
                        .context("visual PNG decode")?;
                ensure!(
                    (decoded.width(), decoded.height()) == picture.dimensions,
                    "visual PNG differs from prepared dimensions"
                );
                let run = RunId::new(format!("run.image.h3.{job}.prompt_vision{}", suffix(index)))?;
                Ok((run, decoded))
            });
            let completed = match first.producer.execute_on_actor(
                phase,
                decoded,
                actor,
                request.clone(),
                transaction,
                weights.as_deref_mut(),
            ) {
                Ok(completed) => completed,
                Err(ExpansionVisionFailure::Preflight { source, phase }) => {
                    return Ok(VisualInputBinding::Rejected {
                        phase,
                        diagnostic: format!("visual prompt preprocessing: {source:#}"),
                    });
                }
                Err(failure) => {
                    self.execution.stopped = true;
                    return Err(ImageBatchError::Fatal(Box::new(failure)));
                }
            };
            // The completed value can only exist after original session.close()
            // acknowledges Closed. Its exact same phase is used for the bridge.
            let (group_outputs, returned_phase, _close) = completed.into_parts();
            phase = returned_phase;
            outputs.extend(group_outputs);
        }
        if let Err(error) = assets.bind_image_outputs(prepared, &host, &outputs) {
            return Ok(VisualInputBinding::Rejected {
                phase,
                diagnostic: format!("visual prompt causal bridge: {error}"),
            });
        }
        Ok(VisualInputBinding::Bound {
            phase,
            output: outputs,
        })
    }
}

fn ensure_reuse_identity<R: DeviceRuntime>(
    assets: &NativeTextExpansion,
    visual: &PreparedVisual<R>,
    retained: &RetainedCohortVisual<R>,
) -> Result<()> {
    ensure!(
        std::ptr::eq(assets, retained.assets.as_ref()) && retained.visual.same_image(visual),
        "visual reuse differs from its original cohort assets or exact image"
    );
    Ok(())
}

#[cfg(test)]
pub(super) mod tests;
