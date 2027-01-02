//! Validate causal decode batching, KV reuse and quantized weight preparation.

use super::{
    overrides::auto_config_source_from_runtime, AutoConfigDecision, AutoConfigError,
    AutoConfigSource, FerrumConfigBuilder,
};
use crate::{AttentionExecutionPolicy, ExecutionPlanningModel, RuntimeConfigEffect};

impl FerrumConfigBuilder {
    pub(super) fn causal_decode_preparation_mode_decision(
        &self,
        compiled_attention: Option<AttentionExecutionPolicy>,
    ) -> Result<AutoConfigDecision, AutoConfigError> {
        let key = crate::CAUSAL_DECODE_PREPARATION_MODE_CONFIG_KEY;
        let (mode, source, source_key) = match self.entry(key) {
            Some(entry) => (
                crate::CausalDecodePreparationMode::parse_config_entry(entry).map_err(
                    |reason| AutoConfigError::InvalidOverride {
                        key: key.to_owned(),
                        reason,
                    },
                )?,
                auto_config_source_from_runtime(entry.source),
                Some(key.to_owned()),
            ),
            None => (
                crate::CausalDecodePreparationMode::default(),
                AutoConfigSource::Default,
                None,
            ),
        };
        if mode == crate::CausalDecodePreparationMode::Packed
            && (!self.is_cuda_backend()
                || self.execution_planning_model != ExecutionPlanningModel::CompiledPlan
                || !self.hardware.compiled_features.vllm_paged_attn
                || compiled_attention != Some(AttentionExecutionPolicy::NativeAdaptive))
        {
            return Err(AutoConfigError::InvalidOverride {
                key: key.to_owned(),
                reason: "packed causal decode preparation requires a CUDA plan runtime with compiled native-adaptive paged attention and F16 KV storage".to_owned(),
            });
        }
        Ok(self.decision(
            "causal_decode_preparation_mode",
            mode.as_runtime_value(),
            source,
            source_key,
            ["per-participant", "packed"],
            Vec::new(),
            vec![RuntimeConfigEffect::Performance],
        ))
    }

    pub(super) fn causal_decode_attention_grouping_decision(
        &self,
        compiled_attention: Option<AttentionExecutionPolicy>,
    ) -> Result<AutoConfigDecision, AutoConfigError> {
        let key = crate::CAUSAL_DECODE_ATTENTION_GROUPING_CONFIG_KEY;
        let (grouping, source, source_key) = match self.entry(key) {
            Some(entry) => (
                crate::CausalDecodeAttentionGrouping::parse_config_entry(entry).map_err(
                    |reason| AutoConfigError::InvalidOverride {
                        key: key.to_owned(),
                        reason,
                    },
                )?,
                auto_config_source_from_runtime(entry.source),
                Some(key.to_owned()),
            ),
            None => (
                crate::CausalDecodeAttentionGrouping::default(),
                AutoConfigSource::Default,
                None,
            ),
        };
        if matches!(
            grouping,
            crate::CausalDecodeAttentionGrouping::Indexed
                | crate::CausalDecodeAttentionGrouping::FixedCapacity
                | crate::CausalDecodeAttentionGrouping::FixedExecutionCapacity
        ) {
            let preparation = self
                .entry(crate::CAUSAL_DECODE_PREPARATION_MODE_CONFIG_KEY)
                .map(crate::CausalDecodePreparationMode::parse_config_entry)
                .transpose()
                .map_err(|reason| AutoConfigError::InvalidOverride {
                    key: crate::CAUSAL_DECODE_PREPARATION_MODE_CONFIG_KEY.to_owned(),
                    reason,
                })?
                .unwrap_or_default();
            if !self.is_cuda_backend()
                || self.execution_planning_model != ExecutionPlanningModel::CompiledPlan
                || !self.hardware.compiled_features.vllm_paged_attn
                || !self
                    .hardware
                    .compiled_features
                    .cuda_indexed_causal_attention
                || compiled_attention != Some(AttentionExecutionPolicy::NativeAdaptive)
                || preparation != crate::CausalDecodePreparationMode::Packed
            {
                return Err(AutoConfigError::InvalidOverride {
                    key: key.to_owned(),
                    reason: format!("{} causal decode attention grouping requires the cuda-indexed-causal-attention build feature, a CUDA plan runtime with native-adaptive paged attention, F16 KV storage, and packed causal decode preparation", grouping.as_runtime_value()),
                });
            }
        }
        Ok(self.decision(
            "causal_decode_attention_grouping",
            grouping.as_runtime_value(),
            source,
            source_key,
            [
                "contiguous",
                "indexed",
                "fixed-capacity",
                "fixed-execution-capacity",
            ],
            Vec::new(),
            vec![RuntimeConfigEffect::Performance],
        ))
    }

    pub(super) fn causal_decode_kv_reuse_decision(
        &self,
    ) -> Result<AutoConfigDecision, AutoConfigError> {
        let key = crate::CAUSAL_DECODE_KV_REUSE_CONFIG_KEY;
        let invalid = |reason| AutoConfigError::InvalidOverride {
            key: key.to_owned(),
            reason,
        };
        let (mode, source, source_key) = match self.entry(key) {
            Some(entry) => (
                crate::CausalDecodeKvReuse::parse_config_entry(entry).map_err(invalid)?,
                auto_config_source_from_runtime(entry.source),
                Some(key.to_owned()),
            ),
            None => (
                crate::CausalDecodeKvReuse::None,
                AutoConfigSource::Default,
                None,
            ),
        };
        if mode != crate::CausalDecodeKvReuse::None {
            let grouping = self
                .entry(crate::CAUSAL_DECODE_ATTENTION_GROUPING_CONFIG_KEY)
                .map(crate::CausalDecodeAttentionGrouping::parse_config_entry)
                .transpose()
                .map_err(invalid)?
                .unwrap_or_default();
            // The grouping decision above checks packed preparation, native
            // attention, F16 KV and the CUDA plan-runtime authority.
            if !self.hardware.compiled_features.cuda_causal_gqa2
                || grouping != crate::CausalDecodeAttentionGrouping::FixedExecutionCapacity
            {
                return Err(invalid("paired-query-heads KV reuse requires the cuda-causal-gqa2 build feature and fixed-execution-capacity causal decode grouping".into()));
            }
        }
        Ok(self.decision(
            "causal_decode_kv_reuse",
            mode.as_runtime_value(),
            source,
            source_key,
            [
                "none",
                "paired-query-heads",
                "paired-query-heads-unified-v2",
            ],
            Vec::new(),
            vec![RuntimeConfigEffect::Performance],
        ))
    }

    pub(super) fn q4_mmvq_weight_decode_decision(
        &self,
    ) -> Result<AutoConfigDecision, AutoConfigError> {
        let key = crate::Q4_MMVQ_WEIGHT_DECODE_CONFIG_KEY;
        let (mode, source, source_key) = match self.entry(key) {
            Some(entry) => (
                crate::Q4MmvqWeightDecode::parse_config_entry(entry).map_err(|reason| {
                    AutoConfigError::InvalidOverride {
                        key: key.to_owned(),
                        reason,
                    }
                })?,
                auto_config_source_from_runtime(entry.source),
                Some(key.to_owned()),
            ),
            None => (
                crate::Q4MmvqWeightDecode::default(),
                AutoConfigSource::Default,
                None,
            ),
        };
        if matches!(
            mode,
            crate::Q4MmvqWeightDecode::SharedM8 | crate::Q4MmvqWeightDecode::SharedM4M8
        ) && (!self.is_cuda_backend()
            || self.execution_planning_model != ExecutionPlanningModel::CompiledPlan
            || !self.hardware.compiled_features.cuda_q4_shared_weight_decode)
        {
            return Err(AutoConfigError::InvalidOverride {
                key: key.to_owned(),
                reason: "shared Q4 weight decode requires the cuda-q4-shared-weight-decode build feature, a CUDA plan runtime, and a selected Q4_K MarkerV2 MMVQ numerical route for the requested rows".to_owned(),
            });
        }
        Ok(self.decision(
            "q4_mmvq_weight_decode",
            mode.as_runtime_value(),
            source,
            source_key,
            ["auto", "baseline", "shared-m8", "shared-m4-m8"],
            Vec::new(),
            vec![RuntimeConfigEffect::Performance],
        ))
    }
    pub(super) fn q5_mmvq_weight_decode_decision(
        &self,
    ) -> Result<AutoConfigDecision, AutoConfigError> {
        let key = crate::Q5_MMVQ_WEIGHT_DECODE_CONFIG_KEY;
        let (mode, source, source_key) = match self.entry(key) {
            Some(entry) => (
                crate::Q5MmvqWeightDecode::parse_config_entry(entry).map_err(|reason| {
                    AutoConfigError::InvalidOverride {
                        key: key.to_owned(),
                        reason,
                    }
                })?,
                auto_config_source_from_runtime(entry.source),
                Some(key.to_owned()),
            ),
            None => (
                crate::Q5MmvqWeightDecode::default(),
                AutoConfigSource::Default,
                None,
            ),
        };
        if matches!(
            mode,
            crate::Q5MmvqWeightDecode::SharedM8 | crate::Q5MmvqWeightDecode::SharedM4M8
        ) && (!self.is_cuda_backend()
            || self.execution_planning_model != ExecutionPlanningModel::CompiledPlan
            || !self.hardware.compiled_features.cuda_q5_shared_weight_decode)
        {
            return Err(AutoConfigError::InvalidOverride {
                key: key.to_owned(),
                reason: "shared Q5 weight decode requires the cuda-q5-shared-weight-decode build feature, a CUDA plan runtime, and a selected Q5_K MarkerV2 MMVQ numerical route for the requested rows".to_owned(),
            });
        }
        Ok(self.decision(
            "q5_mmvq_weight_decode",
            mode.as_runtime_value(),
            source,
            source_key,
            ["auto", "baseline", "shared-m8", "shared-m4-m8"],
            Vec::new(),
            vec![RuntimeConfigEffect::Performance],
        ))
    }

    pub(super) fn q8_projection_weight_preparation_decision(
        &self,
    ) -> Result<AutoConfigDecision, AutoConfigError> {
        let key = crate::Q8_PROJECTION_WEIGHT_PREPARATION_CONFIG_KEY;
        let (mode, source, source_key) = match self.entry(key) {
            Some(entry) => (
                crate::Q8ProjectionWeightPreparation::parse_config_entry(entry).map_err(
                    |reason| AutoConfigError::InvalidOverride {
                        key: key.to_owned(),
                        reason,
                    },
                )?,
                auto_config_source_from_runtime(entry.source),
                Some(key.to_owned()),
            ),
            None => (
                crate::Q8ProjectionWeightPreparation::default(),
                AutoConfigSource::Default,
                None,
            ),
        };
        if mode == crate::Q8ProjectionWeightPreparation::PredecodedF32
            && (!self.is_cuda_backend()
                || !self.hardware.compiled_features.cuda
                || self.execution_planning_model != ExecutionPlanningModel::CompiledPlan)
        {
            return Err(AutoConfigError::InvalidOverride {
                key: key.to_owned(),
                reason: "predecoded-f32 Q8 projection weights require a CUDA plan runtime and a supported strict Q8 projection numerical route".to_owned(),
            });
        }
        Ok(self.decision(
            "q8_projection_weight_preparation",
            mode.as_runtime_value(),
            source,
            source_key,
            ["auto", "compressed", "predecoded-f32"],
            Vec::new(),
            vec![RuntimeConfigEffect::Performance],
        ))
    }
}
