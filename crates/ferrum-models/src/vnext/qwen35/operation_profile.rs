//! Operation IDs and versions selected by each numerical profile.

use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct OperationSelection {
    pub(super) id: &'static str,
    pub(super) version: ContractVersion,
}

impl OperationSelection {
    pub(super) const fn new(id: &'static str, major: u16, minor: u16) -> Self {
        Self {
            id,
            version: ContractVersion::new(major, minor),
        }
    }
}

/// Operations implementing the family's explicitly selected numerical ABI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Qwen35OperationProfile {
    pub(super) token_embedding: OperationSelection,
    pub(super) linear_attention: OperationSelection,
    pub(super) causal_attention: OperationSelection,
    pub(super) post_attention_norm: OperationSelection,
    pub(super) dense_feed_forward: OperationSelection,
    pub(super) dense_residual: OperationSelection,
    pub(super) moe_residual: OperationSelection,
    pub(super) final_norm: OperationSelection,
    pub(super) logits: OperationSelection,
    pub(super) argmax: OperationSelection,
}

impl Qwen35OperationProfile {
    const BF16: Self = Self {
        token_embedding: OperationSelection::new(
            ferrum_runtime::TOKEN_EMBEDDING_BF16_OPERATION_ID,
            1,
            0,
        ),
        linear_attention: OperationSelection::new(
            ferrum_runtime::GATED_DELTA_RECURRENT_ATTENTION_BF16_OPERATION_ID,
            1,
            0,
        ),
        causal_attention: OperationSelection::new(
            ferrum_runtime::CAUSAL_PAGED_ATTENTION_BF16_OPERATION_ID,
            1,
            0,
        ),
        post_attention_norm: OperationSelection::new(
            ferrum_runtime::RMS_NORM_BF16_OPERATION_ID,
            1,
            0,
        ),
        dense_feed_forward: OperationSelection::new(
            ferrum_runtime::DENSE_SWIGLU_BF16_OPERATION_ID,
            1,
            0,
        ),
        dense_residual: OperationSelection::new(
            ferrum_runtime::RESIDUAL_ADD_BF16_OPERATION_ID,
            1,
            0,
        ),
        moe_residual: OperationSelection::new(ferrum_runtime::RESIDUAL_ADD_BF16_OPERATION_ID, 1, 0),
        final_norm: OperationSelection::new(ferrum_runtime::RMS_NORM_BF16_OPERATION_ID, 1, 0),
        logits: OperationSelection::new(
            ferrum_runtime::LAST_TOKEN_DENSE_LINEAR_BF16_OPERATION_ID,
            1,
            0,
        ),
        argmax: OperationSelection::new(
            ferrum_runtime::LAST_TOKEN_MASKED_ARGMAX_BF16_OPERATION_ID,
            1,
            0,
        ),
    };

    pub(super) const F16: Self = Self {
        token_embedding: OperationSelection::new(TOKEN_EMBEDDING_OPERATION_ID, 1, 0),
        linear_attention: OperationSelection::new(
            GATED_DELTA_RECURRENT_ATTENTION_OPERATION_ID,
            6,
            0,
        ),
        causal_attention: OperationSelection::new(CAUSAL_PAGED_ATTENTION_OPERATION_ID, 2, 0),
        post_attention_norm: OperationSelection::new(RMS_NORM_OPERATION_ID, 1, 0),
        dense_feed_forward: OperationSelection::new(DENSE_SWIGLU_OPERATION_ID, 1, 0),
        dense_residual: OperationSelection::new(RESIDUAL_ADD_OPERATION_ID, 1, 0),
        moe_residual: OperationSelection::new(RESIDUAL_ADD_OPERATION_ID, 1, 0),
        final_norm: OperationSelection::new(RMS_NORM_OPERATION_ID, 1, 0),
        logits: OperationSelection::new(LAST_TOKEN_DENSE_LINEAR_OPERATION_ID, 1, 0),
        argmax: OperationSelection::new(LAST_TOKEN_MASKED_ARGMAX_OPERATION_ID, 3, 0),
    };

    pub(super) const F32_MASTER: Self = Self {
        token_embedding: OperationSelection::new(TOKEN_EMBEDDING_F32_MASTER_OPERATION_ID, 1, 0),
        linear_attention: OperationSelection::new(
            GATED_DELTA_RECURRENT_ATTENTION_F32_MASTER_OPERATION_ID,
            1,
            0,
        ),
        causal_attention: OperationSelection::new(
            CAUSAL_PAGED_ATTENTION_F32_MASTER_OPERATION_ID,
            1,
            0,
        ),
        post_attention_norm: OperationSelection::new(RMS_NORM_F32_TO_F16_OPERATION_ID, 1, 0),
        dense_feed_forward: OperationSelection::new(DENSE_SWIGLU_OPERATION_ID, 1, 0),
        dense_residual: OperationSelection::new(RESIDUAL_ADD_F32_F16_OPERATION_ID, 1, 0),
        moe_residual: OperationSelection::new(RESIDUAL_ADD_F32_F16_OPERATION_ID, 1, 0),
        final_norm: OperationSelection::new(RMS_NORM_F32_OPERATION_ID, 1, 0),
        logits: OperationSelection::new(LAST_TOKEN_DENSE_LINEAR_F32_OPERATION_ID, 1, 0),
        argmax: OperationSelection::new(LAST_TOKEN_MASKED_ARGMAX_F32_OPERATION_ID, 1, 0),
    };

    const F32_MASTER_GGUF_F16_PROJECTIONS: Self = Self {
        dense_feed_forward: OperationSelection::new(
            DENSE_SWIGLU_GGUF_F16_WEIGHTS_OPERATION_ID,
            1,
            0,
        ),
        linear_attention: OperationSelection::new(
            GATED_DELTA_RECURRENT_ATTENTION_F32_MASTER_GGUF_F16_PROJECTIONS_OPERATION_ID,
            1,
            0,
        ),
        causal_attention: OperationSelection::new(
            CAUSAL_PAGED_ATTENTION_F32_MASTER_GGUF_F16_PROJECTIONS_OPERATION_ID,
            1,
            0,
        ),
        ..Self::F32_MASTER
    };

    const F32_MASTER_GGUF_F16_RN_FRAGMENT_M1_TO8: Self = Self {
        dense_feed_forward: OperationSelection::new(
            DENSE_SWIGLU_GGUF_RN_F16_FRAGMENT_M1_TO8_OPERATION_ID,
            1,
            0,
        ),
        ..Self::F32_MASTER_GGUF_F16_PROJECTIONS
    };

    const F32_MASTER_FFN_IQ4XS_Q8ACT_G32: Self = Self {
        dense_feed_forward: OperationSelection::new(
            ferrum_runtime::DENSE_SWIGLU_IQ4XS_Q8ACT_G32_OPERATION_ID,
            1,
            0,
        ),
        ..Self::F32_MASTER
    };

    const F32_MASTER_FFN_Q4K_Q5K_IQ4XS_Q8ACT_G32: Self = Self {
        dense_feed_forward: OperationSelection::new(
            ferrum_runtime::DENSE_SWIGLU_Q4K_Q5K_IQ4XS_Q8ACT_G32_OPERATION_ID,
            1,
            0,
        ),
        ..Self::F32_MASTER
    };

    const F32_MASTER_FFN_ATTENTION_Q4K_Q5K_IQ4XS_Q8ACT_G32: Self = Self {
        linear_attention: OperationSelection::new(
            ferrum_runtime::GATED_DELTA_RECURRENT_ATTENTION_F32_MASTER_Q4K_Q5K_IQ4XS_Q8ACT_G32_OPERATION_ID, 1, 0),
        causal_attention: OperationSelection::new(
            ferrum_runtime::CAUSAL_PAGED_ATTENTION_F32_MASTER_Q4K_Q5K_IQ4XS_Q8ACT_G32_OPERATION_ID, 1, 0),
        ..Self::F32_MASTER_FFN_Q4K_Q5K_IQ4XS_Q8ACT_G32
    };

    const F32_MASTER_UPSTREAM_MARKER_V2: Self = Self {
        dense_feed_forward: OperationSelection::new(ferrum_runtime::DENSE_SWIGLU_Q4K_Q5K_IQ4XS_UPSTREAM_MARKER_V2_OPERATION_ID,1,0),
        linear_attention: OperationSelection::new(ferrum_runtime::GATED_DELTA_RECURRENT_ATTENTION_F32_MASTER_Q4K_Q5K_IQ4XS_UPSTREAM_MARKER_V2_OPERATION_ID,1,0),
        causal_attention: OperationSelection::new(ferrum_runtime::CAUSAL_PAGED_ATTENTION_F32_MASTER_Q4K_Q5K_IQ4XS_UPSTREAM_MARKER_V2_OPERATION_ID,1,0),
        ..Self::F32_MASTER
    };
    const F32_MASTER_UPSTREAM_MARKER_V2_PREFILL: Self = Self {
        dense_feed_forward: OperationSelection::new(ferrum_runtime::DENSE_SWIGLU_Q4K_Q5K_IQ4XS_UPSTREAM_MARKER_V2_PREFILL_OPERATION_ID,1,0),
        linear_attention: OperationSelection::new(ferrum_runtime::GATED_DELTA_RECURRENT_ATTENTION_F32_MASTER_Q4K_Q5K_IQ4XS_UPSTREAM_MARKER_V2_PREFILL_OPERATION_ID,1,0),
        causal_attention: OperationSelection::new(ferrum_runtime::CAUSAL_PAGED_ATTENTION_F32_MASTER_Q4K_Q5K_IQ4XS_UPSTREAM_MARKER_V2_PREFILL_OPERATION_ID,1,0),
        ..Self::F32_MASTER
    };
    const F32_MASTER_UPSTREAM_EXTRA_MARKER_V2_PREFILL: Self = Self {
        dense_feed_forward: OperationSelection::new(ferrum_runtime::DENSE_SWIGLU_Q3K_Q4K_Q5K_IQ3S_IQ4NL_IQ4XS_UPSTREAM_MARKER_V2_PREFILL_OPERATION_ID,1,0),
        linear_attention: OperationSelection::new(ferrum_runtime::GATED_DELTA_RECURRENT_ATTENTION_F32_MASTER_Q3K_Q4K_Q5K_IQ3S_IQ4NL_IQ4XS_UPSTREAM_MARKER_V2_PREFILL_OPERATION_ID,1,0),
        causal_attention: OperationSelection::new(ferrum_runtime::CAUSAL_PAGED_ATTENTION_F32_MASTER_Q3K_Q4K_Q5K_IQ3S_IQ4NL_IQ4XS_UPSTREAM_MARKER_V2_PREFILL_OPERATION_ID,1,0),
        ..Self::F32_MASTER
    };
    const F32_MASTER_UPSTREAM_MARKER_V2_EXTRA_PREFILL: Self = Self {
        dense_feed_forward: OperationSelection::new(ferrum_runtime::DENSE_SWIGLU_Q3K_Q4K_Q5K_IQ3S_IQ4NL_IQ4XS_UPSTREAM_MARKER_V2_EXTRA_PREFILL_OPERATION_ID,1,0),
        linear_attention: OperationSelection::new(ferrum_runtime::GATED_DELTA_RECURRENT_ATTENTION_F32_MASTER_Q3K_Q4K_Q5K_IQ3S_IQ4NL_IQ4XS_UPSTREAM_MARKER_V2_EXTRA_PREFILL_OPERATION_ID,1,0),
        causal_attention: OperationSelection::new(ferrum_runtime::CAUSAL_PAGED_ATTENTION_F32_MASTER_Q3K_Q4K_Q5K_IQ3S_IQ4NL_IQ4XS_UPSTREAM_MARKER_V2_EXTRA_PREFILL_OPERATION_ID,1,0),
        ..Self::F32_MASTER
    };
    const F32_MASTER_UPSTREAM_MARKER_V2_EXTRA_ALL_ROWS: Self = Self {
        dense_feed_forward: OperationSelection::new(ferrum_runtime::DENSE_SWIGLU_Q3K_Q4K_Q5K_IQ3S_IQ4NL_IQ4XS_UPSTREAM_MARKER_V2_EXTRA_ALL_ROWS_OPERATION_ID,1,0),
        linear_attention: OperationSelection::new(ferrum_runtime::GATED_DELTA_RECURRENT_ATTENTION_F32_MASTER_Q3K_Q4K_Q5K_IQ3S_IQ4NL_IQ4XS_UPSTREAM_MARKER_V2_EXTRA_ALL_ROWS_OPERATION_ID,1,0),
        causal_attention: OperationSelection::new(ferrum_runtime::CAUSAL_PAGED_ATTENTION_F32_MASTER_Q3K_Q4K_Q5K_IQ3S_IQ4NL_IQ4XS_UPSTREAM_MARKER_V2_EXTRA_ALL_ROWS_OPERATION_ID,1,0),
        ..Self::F32_MASTER
    };

    const F32_MASTER_GGUF_Q8_HEAD_V1: Self = Self {
        logits: OperationSelection::new(
            ferrum_runtime::LAST_TOKEN_DENSE_LINEAR_Q6_MMQ_F32_OPERATION_ID,
            1,
            0,
        ),
        ..Self::F32_MASTER_UPSTREAM_MARKER_V2_EXTRA_ALL_ROWS
    };

    const F32_MASTER_Q6_HEAD_Q6_F16_MMQ_V1: Self = Self {
        dense_feed_forward: OperationSelection::new(ferrum_runtime::DENSE_SWIGLU_Q6_F16_MARKER_V1_OPERATION_ID, 1, 0),
        linear_attention: OperationSelection::new(ferrum_runtime::GATED_DELTA_RECURRENT_ATTENTION_F32_MASTER_Q6_F16_MARKER_V1_OPERATION_ID, 1, 0),
        causal_attention: OperationSelection::new(ferrum_runtime::CAUSAL_PAGED_ATTENTION_F32_MASTER_Q6_F16_MARKER_V1_OPERATION_ID, 1, 0),
        ..Self::F32_MASTER_GGUF_Q8_HEAD_V1
    };

    const F32_MASTER_Q6_HEAD_Q6_F16_PREFILL_V1: Self = Self {
        dense_feed_forward: OperationSelection::new(
            ferrum_runtime::UpstreamMarkerV2Profile::SwiGluQ6F16Prefill.operation_id(),
            1,
            0,
        ),
        ..Self::F32_MASTER_Q6_HEAD_Q6_F16_MMQ_V1
    };

    const F32_MASTER_G32_MMQ_PREFILL_MARKER_V1: Self = Self {
        dense_feed_forward: OperationSelection::new(ferrum_runtime::DENSE_SWIGLU_Q4K_Q5K_IQ4XS_G32_MMQ_PREFILL_MARKER_V1_OPERATION_ID,1,0),
        linear_attention: OperationSelection::new(ferrum_runtime::GATED_DELTA_RECURRENT_ATTENTION_F32_MASTER_Q4K_Q5K_IQ4XS_G32_MMQ_PREFILL_MARKER_V1_OPERATION_ID,1,0),
        causal_attention: OperationSelection::new(ferrum_runtime::CAUSAL_PAGED_ATTENTION_F32_MASTER_Q4K_Q5K_IQ4XS_G32_MMQ_PREFILL_MARKER_V1_OPERATION_ID,1,0),
        ..Self::F32_MASTER
    };

    pub(super) const F16_INT8_KV: Self = Self {
        causal_attention: OperationSelection::new(
            CAUSAL_PAGED_ATTENTION_INT8_KV_OPERATION_ID,
            1,
            0,
        ),
        ..Self::F16
    };
    pub(super) const F32_MASTER_INT8_KV: Self = Self {
        causal_attention: OperationSelection::new(
            CAUSAL_PAGED_ATTENTION_F32_MASTER_INT8_KV_OPERATION_ID,
            1,
            0,
        ),
        ..Self::F32_MASTER
    };

    pub(super) fn for_profile(profile: &NumericalExecutionProfile) -> Result<Self, VNextError> {
        match profile.id.as_str() {
            BF16_NUMERICAL_PROFILE_ID => Ok(Self::BF16),
            BF16_VISUAL_PROMPT_NUMERICAL_PROFILE_ID => Ok(Self {
                causal_attention: OperationSelection::new(
                    ferrum_runtime::CAUSAL_PAGED_ATTENTION_EXPLICIT_ROPE_BF16_OPERATION_ID,
                    1,
                    0,
                ),
                ..Self::BF16
            }),
            F32_MASTER_Q6_HEAD_Q6_F16_MMQ_V1_NUMERICAL_PROFILE_ID => {
                Ok(Self::F32_MASTER_Q6_HEAD_Q6_F16_MMQ_V1)
            }
            F32_MASTER_Q6_HEAD_Q6_F16_PREFILL_V1_NUMERICAL_PROFILE_ID => {
                Ok(Self::F32_MASTER_Q6_HEAD_Q6_F16_PREFILL_V1)
            }
            F32_MASTER_GGUF_Q8_HEAD_V1_NUMERICAL_PROFILE_ID => Ok(Self::F32_MASTER_GGUF_Q8_HEAD_V1),
            F32_MASTER_FFN_ATTENTION_Q3K_Q4K_Q5K_IQ3S_IQ4NL_IQ4XS_UPSTREAM_MARKER_V2_EXTRA_PREFILL_NUMERICAL_PROFILE_ID => {
                Ok(Self::F32_MASTER_UPSTREAM_MARKER_V2_EXTRA_PREFILL)
            }
            F32_MASTER_FFN_ATTENTION_Q3K_Q4K_Q5K_IQ3S_IQ4NL_IQ4XS_UPSTREAM_MARKER_V2_EXTRA_ALL_ROWS_NUMERICAL_PROFILE_ID => {
                Ok(Self::F32_MASTER_UPSTREAM_MARKER_V2_EXTRA_ALL_ROWS)
            }
            F32_MASTER_FFN_ATTENTION_Q3K_Q4K_Q5K_IQ3S_IQ4NL_IQ4XS_UPSTREAM_MARKER_V2_PREFILL_NUMERICAL_PROFILE_ID => {
                Ok(Self::F32_MASTER_UPSTREAM_EXTRA_MARKER_V2_PREFILL)
            }
            F16_NUMERICAL_PROFILE_ID => Ok(Self::F16),
            F16_VISUAL_PROMPT_NUMERICAL_PROFILE_ID => Ok(Self {
                causal_attention: OperationSelection::new(
                    ferrum_runtime::CAUSAL_PAGED_ATTENTION_EXPLICIT_ROPE_F16_OPERATION_ID,
                    1,
                    0,
                ),
                ..Self::F16
            }),
            F32_MASTER_NUMERICAL_PROFILE_ID => Ok(Self::F32_MASTER),
            F32_MASTER_FFN_IQ4XS_Q8ACT_G32_NUMERICAL_PROFILE_ID => {
                Ok(Self::F32_MASTER_FFN_IQ4XS_Q8ACT_G32)
            }
            F32_MASTER_FFN_Q4K_Q5K_IQ4XS_Q8ACT_G32_NUMERICAL_PROFILE_ID => {
                Ok(Self::F32_MASTER_FFN_Q4K_Q5K_IQ4XS_Q8ACT_G32)
            }
            F32_MASTER_FFN_ATTENTION_Q4K_Q5K_IQ4XS_Q8ACT_G32_NUMERICAL_PROFILE_ID => {
                Ok(Self::F32_MASTER_FFN_ATTENTION_Q4K_Q5K_IQ4XS_Q8ACT_G32)
            }
            F32_MASTER_FFN_ATTENTION_Q4K_Q5K_IQ4XS_UPSTREAM_MARKER_V2_NUMERICAL_PROFILE_ID => {
                Ok(Self::F32_MASTER_UPSTREAM_MARKER_V2)
            }
            F32_MASTER_FFN_ATTENTION_Q4K_Q5K_IQ4XS_G32_MMQ_PREFILL_MARKER_V1_NUMERICAL_PROFILE_ID => {
                Ok(Self::F32_MASTER_G32_MMQ_PREFILL_MARKER_V1)
            }
            F32_MASTER_FFN_ATTENTION_Q4K_Q5K_IQ4XS_UPSTREAM_MARKER_V2_PREFILL_NUMERICAL_PROFILE_ID => {
                Ok(Self::F32_MASTER_UPSTREAM_MARKER_V2_PREFILL)
            }
            F32_MASTER_GGUF_F16_RN_FRAGMENT_M1_TO8_NUMERICAL_PROFILE_ID => {
                Ok(Self::F32_MASTER_GGUF_F16_RN_FRAGMENT_M1_TO8)
            }
            F16_INT8_KV_NUMERICAL_PROFILE_ID => Ok(Self::F16_INT8_KV),
            F32_MASTER_INT8_KV_NUMERICAL_PROFILE_ID => Ok(Self::F32_MASTER_INT8_KV),
            _ => Err(invalid_config(
                "numerical_profile",
                "unknown Qwen3.5 numerical profile",
            )),
        }
    }
}
