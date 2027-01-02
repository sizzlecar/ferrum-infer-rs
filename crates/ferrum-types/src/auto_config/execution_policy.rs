//! Select MoE, execution, graph, binding, readback and resource preparation policies.

use super::{
    overrides::auto_config_source_from_runtime, AutoConfigDecision, AutoConfigError,
    AutoConfigSource, FerrumConfigBuilder, ResolvedValue,
};
use crate::{ExecutionPlanningModel, RuntimeConfigEffect};

impl FerrumConfigBuilder {
    pub(super) fn moe_decision(&self, vllm_moe: ResolvedValue<bool>) -> AutoConfigDecision {
        // Startup selects the shared implementation preference. Actual device
        // routing additionally requires executor-owned route scratch; it must
        // not be claimed by an environment option with no execution consumer.
        let selected = if vllm_moe.value {
            "vllm_marlin_enabled"
        } else {
            "vllm_marlin_disabled"
        };
        self.decision(
            "moe_dispatch_preference",
            selected,
            vllm_moe.source,
            vllm_moe.source_key,
            ["vllm_marlin_enabled", "vllm_marlin_disabled"],
            self.rejected_except(
                selected,
                [
                    ("vllm_marlin_enabled", "vLLM Marlin MoE is not enabled"),
                    ("vllm_marlin_disabled", "vLLM Marlin MoE is enabled"),
                ],
            ),
            vec![RuntimeConfigEffect::Performance],
        )
    }

    pub(super) fn decode_graph_decision(
        &self,
        batched_graph: ResolvedValue<bool>,
        unified_graph: ResolvedValue<bool>,
        unified_graph_layers_only: ResolvedValue<bool>,
        unified_graph_lm_head_eager: ResolvedValue<bool>,
    ) -> AutoConfigDecision {
        let selected = if unified_graph.value && unified_graph_layers_only.value {
            "unified_decode_graph_layers_only"
        } else if unified_graph.value && unified_graph_lm_head_eager.value {
            "unified_decode_graph_lm_head_eager"
        } else if unified_graph.value {
            "unified_decode_graph"
        } else if batched_graph.value {
            "legacy_batched_decode_graph"
        } else {
            "graph_disabled"
        };
        let source_value = if unified_graph_layers_only.value {
            unified_graph_layers_only
        } else if unified_graph_lm_head_eager.value {
            unified_graph_lm_head_eager
        } else if unified_graph.value
            || (!batched_graph.value && unified_graph.source != AutoConfigSource::Default)
        {
            unified_graph
        } else {
            batched_graph
        };
        self.decision(
            "decode_graph_policy",
            selected,
            source_value.source,
            source_value.source_key,
            [
                "unified_decode_graph_layers_only",
                "unified_decode_graph_lm_head_eager",
                "unified_decode_graph",
                "legacy_batched_decode_graph",
                "graph_disabled",
            ],
            self.rejected_except(
                selected,
                [
                    (
                        "unified_decode_graph_layers_only",
                        "layers-only unified decode graph not selected",
                    ),
                    (
                        "unified_decode_graph_lm_head_eager",
                        "lm-head-eager unified decode graph not selected",
                    ),
                    ("unified_decode_graph", "unified decode graph not selected"),
                    (
                        "legacy_batched_decode_graph",
                        "legacy batched decode graph not selected",
                    ),
                    ("graph_disabled", "decode graph selected"),
                ],
            ),
            vec![
                RuntimeConfigEffect::Performance,
                RuntimeConfigEffect::Correctness,
            ],
        )
    }

    pub(super) fn reusable_execution_decision(
        &self,
        reusable_execution: ResolvedValue<bool>,
    ) -> AutoConfigDecision {
        let selected = if reusable_execution.value {
            "enabled_when_runtime_capable"
        } else {
            "disabled"
        };
        self.decision(
            "reusable_execution_policy",
            selected,
            reusable_execution.source,
            reusable_execution.source_key,
            ["enabled_when_runtime_capable", "disabled"],
            self.rejected_except(
                selected,
                [
                    (
                        "enabled_when_runtime_capable",
                        "reusable device programs are disabled",
                    ),
                    ("disabled", "reusable device programs are enabled"),
                ],
            ),
            vec![
                RuntimeConfigEffect::Performance,
                RuntimeConfigEffect::Correctness,
            ],
        )
    }

    pub(super) fn invocation_preparation_strategy_decision(
        &self,
    ) -> Result<AutoConfigDecision, AutoConfigError> {
        let key = "FERRUM_INVOCATION_PREPARATION_STRATEGY";
        let (strategy, source, source_key) = match self.entry(key) {
            Some(entry) => (
                crate::InvocationPreparationStrategy::parse_runtime_value(&entry.effective_value)
                    .map_err(|reason| AutoConfigError::InvalidOverride {
                    key: key.to_owned(),
                    reason,
                })?,
                auto_config_source_from_runtime(entry.source),
                Some(key.to_owned()),
            ),
            None => (
                crate::InvocationPreparationStrategy::default(),
                AutoConfigSource::Default,
                None,
            ),
        };
        if strategy.uses_decode_segment_program() {
            let owner_mode = self
                .entry(crate::SEGMENT_BINDING_OWNER_VIEW_MODE_CONFIG_KEY)
                .map(crate::SegmentBindingOwnerViewMode::parse_config_entry)
                .transpose()
                .map_err(|reason| AutoConfigError::InvalidOverride {
                    key: crate::SEGMENT_BINDING_OWNER_VIEW_MODE_CONFIG_KEY.to_owned(),
                    reason,
                })?
                .unwrap_or_default();
            let upload = self
                .entry("FERRUM_PROGRAM_BINDING_UPLOAD_STRATEGY")
                .map(|entry| {
                    crate::ProgramBindingUploadStrategy::parse_runtime_value(&entry.effective_value)
                })
                .transpose()
                .map_err(|reason| AutoConfigError::InvalidOverride {
                    key: "FERRUM_PROGRAM_BINDING_UPLOAD_STRATEGY".to_owned(),
                    reason,
                })?
                .unwrap_or_default();
            if !self.is_cuda_backend()
                || self.execution_planning_model != ExecutionPlanningModel::CompiledPlan
                || owner_mode != crate::SegmentBindingOwnerViewMode::Indexed
                || upload != crate::ProgramBindingUploadStrategy::CompactScatter
            {
                return Err(AutoConfigError::InvalidOverride {
                    key: key.to_owned(),
                    reason: format!(
                        "{} requires a CUDA plan runtime, indexed owner views and compact-scatter uploads",
                        strategy.as_runtime_value()
                    ),
                });
            }
        }
        Ok(self.decision(
            "invocation_preparation_strategy",
            strategy.as_runtime_value(),
            source,
            source_key,
            [
                "full",
                "identity-projection",
                "decode-segment",
                "decode-segment-program",
                "resident-decode-program",
            ],
            Vec::new(),
            vec![RuntimeConfigEffect::Performance],
        ))
    }

    pub(super) fn completion_readback_policy_decision(
        &self,
    ) -> Result<AutoConfigDecision, AutoConfigError> {
        let key = crate::COMPLETION_READBACK_POLICY_CONFIG_KEY;
        let (policy, source, source_key) = match self.entry(key) {
            Some(entry) => (
                crate::CompletionReadbackPolicy::parse_config_entry(entry).map_err(|reason| {
                    AutoConfigError::InvalidOverride {
                        key: key.to_owned(),
                        reason,
                    }
                })?,
                auto_config_source_from_runtime(entry.source),
                Some(key.to_owned()),
            ),
            None => (
                crate::CompletionReadbackPolicy::default(),
                AutoConfigSource::Default,
                None,
            ),
        };
        Ok(self.decision(
            "completion_readback_policy",
            policy.as_runtime_value(),
            source,
            source_key,
            ["synchronous", "batched-u32"],
            Vec::new(),
            vec![RuntimeConfigEffect::Performance],
        ))
    }

    pub(super) fn sampling_readback_mode_decision(
        &self,
    ) -> Result<AutoConfigDecision, AutoConfigError> {
        let key = "FERRUM_SAMPLING_READBACK_MODE";
        let (mode, source, source_key) = match self.entry(key) {
            Some(entry) => (
                crate::SamplingReadbackMode::parse_runtime_value(&entry.effective_value).map_err(
                    |reason| AutoConfigError::InvalidOverride {
                        key: key.to_owned(),
                        reason,
                    },
                )?,
                auto_config_source_from_runtime(entry.source),
                Some(key.to_owned()),
            ),
            None => (
                crate::SamplingReadbackMode::default(),
                AutoConfigSource::Default,
                None,
            ),
        };
        if mode == crate::SamplingReadbackMode::Participant
            && self.execution_planning_model != ExecutionPlanningModel::CompiledPlan
        {
            return Err(AutoConfigError::InvalidOverride {
                key: key.to_owned(),
                reason: "participant sampling readback requires a plan runtime".to_owned(),
            });
        }
        Ok(self.decision(
            "sampling_readback_mode",
            mode.as_runtime_value(),
            source,
            source_key,
            ["uniform", "participant"],
            Vec::new(),
            vec![
                RuntimeConfigEffect::Correctness,
                RuntimeConfigEffect::Performance,
                RuntimeConfigEffect::Memory,
            ],
        ))
    }

    pub(super) fn program_binding_upload_strategy_decision(
        &self,
    ) -> Result<AutoConfigDecision, AutoConfigError> {
        let key = "FERRUM_PROGRAM_BINDING_UPLOAD_STRATEGY";
        let (strategy, source, source_key) = match self.entry(key) {
            Some(entry) => (
                crate::ProgramBindingUploadStrategy::parse_runtime_value(&entry.effective_value)
                    .map_err(|reason| AutoConfigError::InvalidOverride {
                        key: key.to_owned(),
                        reason,
                    })?,
                auto_config_source_from_runtime(entry.source),
                Some(key.to_owned()),
            ),
            None => (
                crate::ProgramBindingUploadStrategy::default(),
                AutoConfigSource::Default,
                None,
            ),
        };
        if strategy != crate::ProgramBindingUploadStrategy::Sparse
            && (!self.is_cuda_backend()
                || self.execution_planning_model != ExecutionPlanningModel::CompiledPlan)
        {
            return Err(AutoConfigError::InvalidOverride {
                key: key.to_owned(),
                reason: format!(
                    "{} requires a CUDA plan runtime",
                    strategy.as_runtime_value()
                ),
            });
        }
        Ok(self.decision(
            "program_binding_upload_strategy",
            strategy.as_runtime_value(),
            source,
            source_key,
            ["sparse", "uniform-live-prefix", "compact-scatter"],
            Vec::new(),
            vec![RuntimeConfigEffect::Performance],
        ))
    }

    pub(super) fn segment_binding_owner_view_mode_decision(
        &self,
    ) -> Result<AutoConfigDecision, AutoConfigError> {
        let key = crate::SEGMENT_BINDING_OWNER_VIEW_MODE_CONFIG_KEY;
        let (mode, source, source_key) = match self.entry(key) {
            Some(entry) => (
                crate::SegmentBindingOwnerViewMode::parse_config_entry(entry).map_err(
                    |reason| AutoConfigError::InvalidOverride {
                        key: key.to_owned(),
                        reason,
                    },
                )?,
                auto_config_source_from_runtime(entry.source),
                Some(key.to_owned()),
            ),
            None => (
                crate::SegmentBindingOwnerViewMode::default(),
                AutoConfigSource::Default,
                None,
            ),
        };
        if mode == crate::SegmentBindingOwnerViewMode::Indexed {
            let preparation = self
                .entry("FERRUM_INVOCATION_PREPARATION_STRATEGY")
                .map(|entry| {
                    crate::InvocationPreparationStrategy::parse_runtime_value(
                        &entry.effective_value,
                    )
                })
                .transpose()
                .map_err(|reason| AutoConfigError::InvalidOverride {
                    key: "FERRUM_INVOCATION_PREPARATION_STRATEGY".to_owned(),
                    reason,
                })?
                .unwrap_or_default();
            if !self.is_cuda_backend()
                || self.execution_planning_model != ExecutionPlanningModel::CompiledPlan
                || !preparation.uses_decode_segment()
            {
                return Err(AutoConfigError::InvalidOverride {
                    key: key.to_owned(),
                    reason: "indexed segment binding owner views require a CUDA plan runtime with decode-segment preparation".to_owned(),
                });
            }
        }
        Ok(self.decision(
            "segment_binding_owner_view_mode",
            mode.as_runtime_value(),
            source,
            source_key,
            ["legacy", "indexed"],
            Vec::new(),
            vec![RuntimeConfigEffect::Performance],
        ))
    }

    pub(super) fn runtime_pool_preparation_decision(
        &self,
    ) -> Result<AutoConfigDecision, AutoConfigError> {
        let key = crate::RUNTIME_POOL_PREPARATION_CONFIG_KEY;
        let invalid = |reason| AutoConfigError::InvalidOverride {
            key: key.to_owned(),
            reason,
        };
        let (mode, source, source_key) = match self.entry(key) {
            Some(entry) => (
                crate::RuntimePoolPreparation::parse_config_entry(entry).map_err(invalid)?,
                auto_config_source_from_runtime(entry.source),
                Some(key.to_owned()),
            ),
            None => (
                crate::RuntimePoolPreparation::default(),
                AutoConfigSource::Default,
                None,
            ),
        };
        if mode == crate::RuntimePoolPreparation::WithinBudget
            && self.execution_planning_model != ExecutionPlanningModel::CompiledPlan
        {
            return Err(invalid(
                "runtime pool preparation requires a compiled-plan runtime".into(),
            ));
        }
        Ok(self.decision(
            "runtime_pool_preparation",
            mode.as_runtime_value(),
            source,
            source_key,
            ["auto", "on-demand", "within-budget"],
            Vec::new(),
            vec![
                RuntimeConfigEffect::Performance,
                RuntimeConfigEffect::Memory,
            ],
        ))
    }

    pub(super) fn sequence_backing_growth_decision(
        &self,
    ) -> Result<AutoConfigDecision, AutoConfigError> {
        let key = crate::SEQUENCE_BACKING_GROWTH_CONFIG_KEY;
        let invalid = |reason| AutoConfigError::InvalidOverride {
            key: key.to_owned(),
            reason,
        };
        let (mode, source, source_key) = match self.entry(key) {
            Some(entry) => (
                crate::SequenceBackingGrowth::parse_config_entry(entry).map_err(invalid)?,
                auto_config_source_from_runtime(entry.source),
                Some(key.to_owned()),
            ),
            None => (
                crate::SequenceBackingGrowth::Exact,
                AutoConfigSource::Default,
                None,
            ),
        };
        if mode != crate::SequenceBackingGrowth::Exact {
            let preparation = self
                .entry("FERRUM_INVOCATION_PREPARATION_STRATEGY")
                .map(|entry| {
                    crate::InvocationPreparationStrategy::parse_runtime_value(
                        &entry.effective_value,
                    )
                })
                .transpose()
                .map_err(invalid)?
                .unwrap_or_default();
            if !self.is_cuda_backend()
                || self.execution_planning_model != ExecutionPlanningModel::CompiledPlan
                || preparation != crate::InvocationPreparationStrategy::ResidentDecodeProgram
            {
                return Err(invalid(format!(
                    "{} requires a CUDA plan runtime and resident-decode-program preparation",
                    mode.as_runtime_value()
                )));
            }
        }
        Ok(self.decision(
            "sequence_backing_growth",
            mode.as_runtime_value(),
            source,
            source_key,
            ["exact", "paged-group4", "paged-group4-grow-only"],
            Vec::new(),
            vec![
                RuntimeConfigEffect::Performance,
                RuntimeConfigEffect::Memory,
            ],
        ))
    }

    pub(super) fn prefill_decode_execution_decision(
        &self,
    ) -> Result<AutoConfigDecision, AutoConfigError> {
        let key = "FERRUM_PREFILL_DECODE_EXECUTION";
        let (policy, source, source_key) = match self.entry(key) {
            Some(entry) => (
                crate::PrefillDecodeExecution::parse_runtime_value(&entry.effective_value)
                    .map_err(|reason| AutoConfigError::InvalidOverride {
                        key: key.to_owned(),
                        reason,
                    })?,
                auto_config_source_from_runtime(entry.source),
                Some(key.to_owned()),
            ),
            None => (
                crate::PrefillDecodeExecution::default(),
                AutoConfigSource::Default,
                None,
            ),
        };
        Ok(self.decision(
            "prefill_decode_execution",
            policy.as_runtime_value(),
            source,
            source_key,
            ["split", "mixed"],
            Vec::new(),
            vec![RuntimeConfigEffect::Performance],
        ))
    }
}
