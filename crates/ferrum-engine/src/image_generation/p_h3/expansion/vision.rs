//! One real HF-presented visual producer on the original runtime composition.
//! This module is not a service phase: callers still own admission, cancellation
//! and the handoff to the causal executor. Success requires an actual close ack.
use super::visual_assets::ExpansionVisualAssets;
use crate::image_generation::host_budget::{stored_staging_bytes, sum_ports, ExecutionHostBudget};
use crate::image_generation::{residency::ResidentProducer, ImageGenerationFailure};
use anyhow::{ensure, Context, Result};
use ferrum_execution::{
    component::{
        CompiledTensorComponent, ComponentInitializationConfig, ComponentWeightSource,
        RetainedComponentCloseError, RetainedComponentInitializationError,
        RetainedTensorComponentSession, TensorComponentPolicy,
    },
    RuntimeComposition, TensorExecutionError, TensorExecutionOutput, TensorExecutorConfig,
    TensorSerialActor,
};
use ferrum_models::{
    qwen3_vl_vision::{
        hf::{Qwen3VLVisionHfFamily, Qwen3VLVisionHfImagePlan, Qwen3VLVisionHfLimits},
        Qwen3VLVisionFamily,
    },
    qwen_image21::image_input::ManagedRgba8Image,
};
use ferrum_quantization::TensorArchive;
use ferrum_runtime::*;
use std::{fmt, sync::Arc};

pub(crate) struct ExpansionVisionOptions {
    pub limits: Qwen3VLVisionHfLimits,
    pub profile: NumericalProfileId,
    pub device_capacity_bytes: u64,
    pub static_policy: StaticInitializationPolicy,
    pub executor: TensorExecutorConfig,
}

pub(crate) struct PreparedExpansionVision<R: DeviceRuntime> {
    plan: Qwen3VLVisionHfImagePlan,
    source_dimensions: (u32, u32),
    device_capacity_bytes: u64,
    assets: Arc<ExpansionVisualAssets>,
    component: CompiledTensorComponent<R>,
    runtime: Arc<R>,
    static_policy: StaticInitializationPolicy,
    executor: TensorExecutorConfig,
}

/// Per-class simultaneous peaks, excluding the caller's borrowed decoded RGBA
/// and the later causal F16 bridge. The original materializer assumption must
/// remain alive through static initialization, just like the causal query.
pub(crate) struct ExpansionVisionHostRequirements {
    pub(in crate::image_generation::p_h3) budget: ExecutionHostBudget,
    pub startup_device_bytes: u64,
    _materializer: HostBackingPreparation,
    source: Arc<ExpansionVisualAssets>,
    additional: Vec<ExpansionVisionHostRequirements>,
}

impl ExpansionVisionHostRequirements {
    /// Original retained backing, separate from this producer's temporary
    /// conversion peak when several visual stages execute in sequence.
    pub(crate) fn materializer_additional_bytes(&self) -> usize {
        self.additional
            .iter()
            .fold(self._materializer.additional_bytes(), |peak, report| {
                peak.max(report.materializer_additional_bytes())
            })
    }
    pub(crate) fn combine(mut self, reports: Vec<Self>) -> Result<Self> {
        for report in &reports {
            ensure!(
                Arc::ptr_eq(&self.source, &report.source),
                "sequential visual requirements must retain the exact same source cache"
            );
            self.budget.input = self.budget.input.max(report.budget.input);
            self.budget.output = self
                .budget
                .output
                .checked_add(report.budget.output)
                .context("ordered visual readback backing overflows")?;
            self.budget.staging = self.budget.staging.max(report.budget.staging);
            // Same immutable source cache; producers execute and retire in sequence.
            self.budget.weights = self.budget.weights.max(report.budget.weights);
            self.startup_device_bytes = self.startup_device_bytes.max(report.startup_device_bytes);
        }
        self.additional = reports;
        Ok(self)
    }
}

/// Each picture produces an independent main F32 output. The same original
/// phase grant and the close receipt cover the entire consecutive group.
pub(crate) struct CompletedExpansionVision {
    outputs: Vec<TensorExecutionOutput>,
    phase: HostMemoryScope,
    close: PlanRuntimeCloseReceipt,
    _request: RequestIdentity,
}
impl CompletedExpansionVision {
    #[cfg(test)]
    pub(crate) fn outputs(&self) -> &[TensorExecutionOutput] {
        &self.outputs
    }
    #[cfg(test)]
    pub(crate) fn request(&self) -> &RequestIdentity {
        &self._request
    }
    pub(crate) fn into_parts(
        self,
    ) -> (
        Vec<TensorExecutionOutput>,
        HostMemoryScope,
        PlanRuntimeCloseReceipt,
    ) {
        (self.outputs, self.phase, self.close)
    }
}

/// Every post-admission failure retains the original phase, plus the actual
/// initializer journal/session/error/close owner. No formatted error replaces
/// recovery custody, and no Drop path is represented as synchronized success.
#[must_use = "retain the original visual phase and recovery owners until explicit retirement"]
pub(crate) enum ExpansionVisionFailure<R: DeviceRuntime> {
    Preflight {
        source: anyhow::Error,
        phase: HostMemoryScope,
    },
    Initialization {
        source: RetainedComponentInitializationError<R, ExpansionVisionOwnedPhase>,
    },
    Execution {
        source: TensorExecutionError<R>,
        _session: RetainedTensorComponentSession<R, ExpansionVisionOwnedPhase>,
    },
    Output {
        source: anyhow::Error,
        _session: RetainedTensorComponentSession<R, ExpansionVisionOwnedPhase>,
        _outputs: Vec<TensorExecutionOutput>,
    },
    Close {
        source: RetainedComponentCloseError<R, ExpansionVisionOwnedPhase>,
        _outputs: Vec<TensorExecutionOutput>,
    },
    WeightsClose {
        source: Box<ImageGenerationFailure<R>>,
        _phase: HostMemoryScope,
    },
}
impl<R: DeviceRuntime> fmt::Display for ExpansionVisionFailure<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Preflight { source, .. } => write!(f, "upsampler vision preflight: {source:#}"),
            Self::Initialization { source, .. } => {
                write!(f, "upsampler vision initialization: {source}")
            }
            Self::Execution { source, .. } => write!(f, "upsampler vision execution: {source}"),
            Self::Output { source, .. } => write!(f, "upsampler vision output: {source:#}"),
            Self::Close { source, .. } => {
                write!(f, "upsampler vision close: {source}")
            }
            Self::WeightsClose { source, .. } => {
                write!(f, "upsampler vision weights close: {source}")
            }
        }
    }
}
impl<R: DeviceRuntime> fmt::Debug for ExpansionVisionFailure<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}
impl<R: DeviceRuntime> std::error::Error for ExpansionVisionFailure<R> {}

pub(crate) type ExpansionVisionOwnedPhase = (HostMemoryScope, Option<HostBackingPreparation>);

impl<R: DeviceRuntime> PreparedExpansionVision<R> {
    /// Reuse one immutable, fully validated source across request dimensions.
    pub(crate) fn compile_assets(
        composition: &RuntimeComposition<R>,
        assets: Arc<ExpansionVisualAssets>,
        source_width: u32,
        source_height: u32,
        options: ExpansionVisionOptions,
    ) -> Result<Self> {
        ensure!(
            options.device_capacity_bytes > 0,
            "positive visual device capacity required"
        );
        let limits = assets.limits();
        ensure!(
            &options.profile == assets.profile()
                && options.limits.max_metadata_bytes == limits.max_metadata_bytes
                && options.limits.max_plan_nodes == limits.max_plan_nodes
                && options.limits.max_stored_bytes == limits.max_stored_bytes,
            "visual compilation differs from frozen asset profile/limits"
        );
        let plan = assets.plan(source_width, source_height)?;
        let family = TypedFamilyRegistration::new(Qwen3VLVisionHfFamily::new(options.limits)?)
            .prepare_with_profile(&serde_json::to_value(plan.config())?, &options.profile)?;
        let descriptor = composition.runtime().descriptor();
        let policy = TensorComponentPolicy::new(
            options
                .device_capacity_bytes
                .min(descriptor.total_memory_bytes),
            descriptor
                .dynamic_storage_profiles
                .iter()
                .copied()
                .collect(),
        )?;
        let component = composition.compile_tensor_component(
            family,
            &policy,
            &plan.config().compile_options()?,
        )?;
        let ports = component
            .executable()
            .execution_plan()
            .payload()
            .tensor_ports()
            .context("HF visual component lacks actual tensor ports")?;
        ensure!(
            ports.inputs().len() == 4 && ports.outputs().len() == 1,
            "HF vision must have four actual inputs and one main output"
        );
        let output = &ports.outputs()[0];
        ensure!(
            output.value_id().as_str() == Qwen3VLVisionHfFamily::OUTPUT_ID
                && output.tensor().element_type() == ElementType::F32
                && output.tensor().dimensions()
                    == [
                        plan.config().merged_rows()?,
                        plan.config().architecture().output_size()
                    ],
            "HF visual compiled main output differs from geometry"
        );
        Ok(Self {
            plan,
            source_dimensions: (source_width, source_height),
            device_capacity_bytes: options.device_capacity_bytes,
            assets,
            component,
            runtime: composition.runtime_handle(),
            static_policy: options.static_policy,
            executor: options.executor,
        })
    }
    pub(crate) fn plan(&self) -> &Qwen3VLVisionHfImagePlan {
        &self.plan
    }
    /// The source owner fixes the processor, architecture, profile and limits.
    /// Equal resized grids alone do not imply equal source resize plans.
    pub(in crate::image_generation::p_h3) fn matches_compilation(
        &self,
        assets: &Arc<ExpansionVisualAssets>,
        runtime: &R,
        dimensions: (u32, u32),
        options: &ExpansionVisionOptions,
    ) -> bool {
        Arc::ptr_eq(&self.assets, assets)
            && std::ptr::eq(self.runtime.as_ref(), runtime)
            && self.source_dimensions == dimensions
            && self.device_capacity_bytes == options.device_capacity_bytes
            && self.static_policy == options.static_policy
            && self.executor.maximum_backing_maintenance_passes
                == options.executor.maximum_backing_maintenance_passes
            && self.executor.device_timing_mode == options.executor.device_timing_mode
    }
    /// Pointer identity is deliberately stricter than equal model names or
    /// paths: this binds the original frozen source, processor and profile.
    pub(crate) fn same_reuse_domain(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.assets, &other.assets)
            && Arc::ptr_eq(&self.runtime, &other.runtime)
            && self.component.family().family_id() == other.component.family().family_id()
            && self.component.family().canonical_config()
                == other.component.family().canonical_config()
            && self.component.family().numerical_profile()
                == other.component.family().numerical_profile()
    }
    pub(crate) fn host_requirements(
        &self,
        host: &HostMemoryAccount,
    ) -> Result<ExpansionVisionHostRequirements> {
        let plan = self.component.executable().execution_plan();
        let ports = plan
            .payload()
            .tensor_ports()
            .context("HF visual ports disappeared")?;
        let source = self.assets.weights().weight_source(host);
        let materializer = plan.prepare_host_backing(self.component.family(), Some(&source))?;
        let conversion = self.assets.weights().maximum_group_backing_bytes(
            self.component.family(),
            plan,
            host,
        )?;
        let budget = ExecutionHostBudget {
            input: self
                .plan
                .input_backing_bytes(host)?
                .max(sum_ports(host, ports.inputs().iter())?),
            output: sum_ports(host, ports.outputs().iter())?,
            staging: if self.runtime.requires_managed_static_staging() {
                stored_staging_bytes(host, plan.payload().execution_weights(), self.static_policy)?
            } else {
                0
            },
            weights: conversion
                .checked_add(materializer.additional_bytes())
                .context("HF visual WeightBacking capacity overflow")?,
        };
        let memory = plan.payload().memory();
        let startup_device_bytes = memory
            .static_bytes()
            .checked_add(memory.minimum_runnable_request_bytes())
            .context("HF visual startup capacity overflow")?;
        Ok(ExpansionVisionHostRequirements {
            budget,
            startup_device_bytes,
            _materializer: materializer,
            source: self.assets.clone(),
            additional: Vec::new(),
        })
    }
    fn inputs(
        &self,
        host: &HostMemoryAccount,
        original: &ManagedRgba8Image,
    ) -> Result<Vec<ManagedHostTensor>> {
        let patches = self.plan.managed_patches(host, original)?;
        let table = TensorArchive::tensor(
            self.assets.weights().source().archive(),
            Qwen3VLVisionFamily::POSITION_EXTERNAL_NAME,
        )?;
        let positions = self.plan.config().managed_position_inputs(host, &table)?;
        let mut inputs = vec![patches];
        inputs.extend(positions);
        Ok(inputs)
    }

    fn validate_output(
        &self,
        host: &HostMemoryAccount,
        outputs: &[TensorExecutionOutput],
    ) -> Result<()> {
        let [output] = outputs else {
            anyhow::bail!("HF visual execution requires exactly one output")
        };
        let expected = &self
            .component
            .executable()
            .execution_plan()
            .payload()
            .tensor_ports()
            .context("HF visual output contract disappeared")?
            .outputs()[0];
        ensure!(
            output.value_id() == expected.value_id()
                && output.tensor() == expected.tensor()
                && host.owns(output.bytes())
                && output.bytes().class() == HostMemoryClass::Output,
            "actual HF main output differs from the submitted program or original Host authority"
        );
        Ok(())
    }

    fn open_visual_session(
        &self,
        phase: HostMemoryScope,
        config: ComponentInitializationConfig,
        mut slot: Option<&mut ResidentProducer<R>>,
    ) -> std::result::Result<
        RetainedTensorComponentSession<R, ExpansionVisionOwnedPhase>,
        ExpansionVisionFailure<R>,
    > {
        let plan = self.component.executable().execution_plan();
        let host = phase.account();
        if let Some(slot) = slot.as_deref_mut() {
            if let Some((assets, weights)) = &slot.current {
                // Never charge this producer for a larger installation. Require
                // the original source as well as the runtime's placement,
                // layout and capacity compatibility.
                if Arc::ptr_eq(assets, &self.assets.installation_id)
                    && weights.evidence().physical_bytes() <= plan.payload().memory().static_bytes()
                    && weights.validate_for(plan, &self.runtime).is_ok()
                {
                    tracing::debug!(target: "ferrum.h3.vision", run_id=%config.run_id, static_bytes=weights.evidence().physical_bytes(), "attaching expansion vision weights");
                    return self
                        .component
                        .initialize_retained_with_shared_weights(
                            self.runtime.clone(),
                            host,
                            weights,
                            config,
                            (phase, None),
                        )
                        .map_err(|source| ExpansionVisionFailure::Initialization { source });
                }
                if let Err(source) = slot.retire() {
                    return Err(ExpansionVisionFailure::WeightsClose {
                        source: Box::new(source),
                        _phase: phase,
                    });
                }
            }
        }
        let source = self.assets.weights().installation_source(&host);
        let backing = match plan.prepare_host_backing(self.component.family(), Some(&source)) {
            Ok(backing) => backing,
            Err(error) => {
                return Err(ExpansionVisionFailure::Preflight {
                    source: error.into(),
                    phase,
                })
            }
        };
        let source = ComponentWeightSource::Stored(&source);
        let owned = (phase, Some(backing));
        let initialized = if let Some(slot) =
            slot.filter(|_| SharedComponentWeights::<R>::validate_plan(plan).is_ok())
        {
            self.component
                .initialize_retained_shared_weights(
                    self.runtime.clone(),
                    host.clone(),
                    source,
                    config,
                    owned,
                )
                .map(|(session, weights)| {
                    tracing::debug!(target: "ferrum.h3.vision", static_bytes=weights.evidence().physical_bytes(), "installed expansion vision weights");
                    slot.current = Some((self.assets.installation_id.clone(), weights));
                    session
                })
        } else {
            self.component.initialize_retained(
                self.runtime.clone(),
                host.clone(),
                source,
                config,
                owned,
            )
        };
        initialized.map_err(|source| ExpansionVisionFailure::Initialization { source })
    }

    /// Pull each picture only after the preceding forward has completed.
    /// The single-plan input and device peaks stay unchanged. Only the ordered
    /// readbacks coexist, as accounted for by ExpansionVisionHostRequirements.
    pub(in crate::image_generation) fn execute_on_actor(
        &self,
        phase: HostMemoryScope,
        pictures: impl Iterator<Item = Result<(RunId, ManagedRgba8Image)>>,
        actor: &mut TensorSerialActor<R>,
        request_id: RequestIdentity,
        transaction_id: TransactionId,
        slot: Option<&mut ResidentProducer<R>>,
    ) -> std::result::Result<CompletedExpansionVision, ExpansionVisionFailure<R>> {
        let host = phase.account();
        let mut prepared = pictures.map(|picture| {
            let (run, original) = picture?;
            Ok((run, self.inputs(&host, &original)?))
        });
        // Invalid first inputs must never acquire a native session.
        let (run_id, inputs) = match prepared
            .next()
            .context("empty visual group")
            .and_then(|p| p)
        {
            Ok(first) => first,
            Err(source) => return Err(ExpansionVisionFailure::Preflight { source, phase }),
        };
        let mut session = self.open_visual_session(
            phase,
            ComponentInitializationConfig {
                run_id: run_id.clone(),
                request_id: request_id.clone(),
                transaction_id,
                static_policy: self.static_policy,
                executor: self.executor.clone(),
            },
            slot,
        )?;
        let mut outputs = Vec::new();
        let mut rejected = None;
        for picture in std::iter::once(Ok((run_id, inputs))).chain(prepared) {
            let (run_id, inputs) = match picture {
                Ok(inputs) => inputs,
                Err(source) => {
                    // A malformed later PNG is recoverable only after the
                    // original native session confirms retirement below.
                    rejected = Some(source);
                    break;
                }
            };
            let picture_outputs = match session.session_mut().execute_on_actor(
                actor,
                run_id,
                request_id.clone(),
                inputs,
            ) {
                Ok(outputs) => outputs,
                Err(source) => {
                    return Err(ExpansionVisionFailure::Execution {
                        source,
                        _session: session,
                    })
                }
            };
            if let Err(source) = self.validate_output(&host, &picture_outputs) {
                return Err(ExpansionVisionFailure::Output {
                    source,
                    _session: session,
                    _outputs: picture_outputs,
                });
            }
            outputs.extend(picture_outputs);
        }
        match session.close() {
            Ok(((phase, _backing), close)) => match rejected {
                Some(source) => Err(ExpansionVisionFailure::Preflight { source, phase }),
                None => Ok(CompletedExpansionVision {
                    outputs,
                    phase,
                    close,
                    _request: request_id,
                }),
            },
            Err(source) => Err(ExpansionVisionFailure::Close {
                source,
                _outputs: outputs,
            }),
        }
    }
}

#[cfg(test)]
mod tests;
