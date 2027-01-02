//! Validate model attributes and derive the physical KV and kernel dimensions.

use super::*;

/// Each U32 word selects 32 completed compression groups for one query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct QsaGroupMask {
    pub(super) group_size: i32,
    pub(super) words: i32,
}

impl QsaGroupMask {
    fn from_attributes(attributes: &BTreeMap<AttributeId, SemanticValue>) -> Result<Self, String> {
        let ratio = unsigned_attribute(attributes, "indexer_compress_ratio")?;
        let words = unsigned_attribute(attributes, "indexer_mask_words")?;
        let context = unsigned_attribute(attributes, "maximum_context_tokens")?;
        let budget = unsigned_attribute(attributes, "indexer_budget")?;
        if ratio == 0
            || budget < ratio
            || budget % ratio != 0
            || words != context.div_ceil(ratio).div_ceil(32)
        {
            return Err("QSA mask geometry differs from its context and group budget".into());
        }
        Ok(Self {
            group_size: checked_i32(ratio, "QSA group size")?,
            words: checked_i32(words, "QSA mask row words")?,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct CausalAttentionShape {
    pub(super) qsa: bool,
    pub(super) qsa_prefill: bool,
    pub(super) group_mask: Option<QsaGroupMask>,
    pub(super) mxfp8: bool,
    pub(super) int8_kv: bool,
    pub(super) hidden_size: u64,
    pub(super) query_heads: u64,
    pub(super) key_value_heads: u64,
    pub(super) head_dim: u64,
    pub(super) query_features: u64,
    pub(super) query_projection_features: u64,
    pub(super) kv_features: u64,
    pub(super) rope_dim: u64,
    pub(super) rope_frequency_denominator: u64,
    pub(super) rope_pair_offset: u64,
    pub(super) maximum_context_tokens: u64,
    pub(super) epsilon: f32,
    pub(super) rope_theta: f32,
    pub(super) attention_scale: f32,
    pub(super) sliding_window_tokens: u64,
    pub(super) rope_interleaved: bool,
    pub(super) output_gate: bool,
    pub(super) value_rms_norm: bool,
    pub(super) attention_k_eq_v: bool,
    pub(super) post_attention_norm: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CausalKvLayout {
    TokenMajorPages,
    VllmBlocks16 {
        combined_block_bytes: u64,
        blocks_per_page: u64,
    },
}

impl CausalAttentionShape {
    pub(super) fn tile_bytes(&self, enabled: bool) -> u64 {
        super::super::ordered_rows::tile_bytes(
            enabled,
            &[
                (self.query_projection_features, self.hidden_size),
                (self.kv_features, self.hidden_size),
                (self.hidden_size, self.query_features),
            ],
        )
    }

    pub(super) fn qsa_decode_capacity(self) -> u64 {
        self.maximum_context_tokens.min(QSA_DECODE_256_MAX_TOKENS)
    }

    pub(super) fn from_attributes_for_execution(
        attributes: &BTreeMap<AttributeId, SemanticValue>,
        semantics: CausalAttentionSemantics,
        grouping: CausalDecodeAttentionGrouping,
        execution_context_limit: Option<usize>,
        qsa_prefill: bool,
    ) -> Result<Self, String> {
        // Validate model semantics first: a sliding window may exceed the
        // configured execution ceiling without changing attention semantics.
        let mut shape = Self::from_attributes_for(attributes, semantics)?
            .with_execution_context_limit(grouping, execution_context_limit)?;
        shape.qsa_prefill = shape.qsa && qsa_prefill;
        Ok(shape)
    }

    pub(super) fn with_execution_context_limit(
        mut self,
        grouping: CausalDecodeAttentionGrouping,
        execution_context_limit: Option<usize>,
    ) -> Result<Self, String> {
        if grouping == CausalDecodeAttentionGrouping::FixedExecutionCapacity {
            if let Some(limit) = execution_context_limit {
                if limit == 0 {
                    return Err("execution context limit must be positive".to_owned());
                }
                let limit = u64::try_from(limit)
                    .map_err(|_| "execution context limit exceeds u64".to_owned())?;
                self.maximum_context_tokens = self.maximum_context_tokens.min(limit);
            }
        }
        Ok(self)
    }

    pub(super) fn from_attributes(
        attributes: &BTreeMap<AttributeId, SemanticValue>,
    ) -> Result<Self, String> {
        Self::from_attributes_for(attributes, CausalAttentionSemantics::Standard)
    }

    pub(super) fn from_attributes_for(
        attributes: &BTreeMap<AttributeId, SemanticValue>,
        semantics: CausalAttentionSemantics,
    ) -> Result<Self, String> {
        let head_dim = unsigned_attribute(attributes, "head_dim")?;
        let rope_dim = unsigned_attribute(attributes, "rope_dim")?;
        let (
            rope_frequency_denominator,
            attention_scale,
            sliding_window_tokens,
            output_gate,
            value_rms_norm,
            attention_k_eq_v,
            post_attention_norm,
        ) = match semantics {
            CausalAttentionSemantics::Standard
            | CausalAttentionSemantics::QsaWithinBudget
            | CausalAttentionSemantics::QsaIndexed
            | CausalAttentionSemantics::QsaWithinBudgetMrope
            | CausalAttentionSemantics::QsaIndexedMrope
            | CausalAttentionSemantics::StandardInt8
            | CausalAttentionSemantics::ExplicitRope => (
                rope_dim,
                1.0_f32 / (head_dim as f32).sqrt(),
                0,
                bool_attribute(attributes, "output_gate")?,
                false,
                false,
                false,
            ),
            CausalAttentionSemantics::Gemma4 => (
                unsigned_attribute(attributes, "rope_frequency_denominator")?,
                rational_attribute(attributes, "attention_scale")?,
                unsigned_attribute(attributes, "sliding_window_tokens")?,
                false,
                bool_attribute(attributes, "value_rms_norm")?,
                bool_attribute(attributes, "attention_k_eq_v")?,
                true,
            ),
        };
        let mxfp8 = semantics.is_qsa() && super::super::mxfp8::requested(attributes)?;
        let shape = Self {
            qsa: semantics.is_qsa(),
            qsa_prefill: false,
            group_mask: (semantics.is_indexed())
                .then(|| QsaGroupMask::from_attributes(attributes))
                .transpose()?,
            mxfp8,
            int8_kv: semantics.int8_kv(),
            hidden_size: unsigned_attribute(attributes, "hidden_size")?,
            query_heads: unsigned_attribute(attributes, "query_heads")?,
            key_value_heads: unsigned_attribute(attributes, "key_value_heads")?,
            head_dim,
            query_features: unsigned_attribute(attributes, "query_features")?,
            query_projection_features: unsigned_attribute(attributes, "query_projection_features")?,
            kv_features: unsigned_attribute(attributes, "kv_features")?,
            rope_dim,
            rope_frequency_denominator,
            // The standard contract rotates a prefix; proportional Gemma
            // semantics pad frequencies before rotating the complete head.
            rope_pair_offset: match semantics {
                CausalAttentionSemantics::Standard
                | CausalAttentionSemantics::QsaWithinBudget
                | CausalAttentionSemantics::QsaIndexed
                | CausalAttentionSemantics::QsaWithinBudgetMrope
                | CausalAttentionSemantics::QsaIndexedMrope
                | CausalAttentionSemantics::StandardInt8
                | CausalAttentionSemantics::ExplicitRope => rope_dim / 2,
                CausalAttentionSemantics::Gemma4 => head_dim / 2,
            },
            maximum_context_tokens: unsigned_attribute(attributes, "maximum_context_tokens")?,
            epsilon: rational_attribute(attributes, "epsilon")?,
            rope_theta: rational_attribute(attributes, "rope_theta")?,
            attention_scale,
            sliding_window_tokens,
            rope_interleaved: bool_attribute(attributes, "rope_interleaved")?,
            output_gate,
            value_rms_norm,
            attention_k_eq_v,
            post_attention_norm,
        };
        if shape.mxfp8 && (shape.hidden_size % 32 != 0 || shape.query_features % 32 != 0) {
            return Err("MXFP8 projection inputs must have widths divisible by 32".into());
        }
        if shape.qsa
            && ((shape.group_mask.is_none()
                && shape.maximum_context_tokens
                    > unsigned_attribute(attributes, "indexer_budget")?)
                || !shape.output_gate
                || shape.rope_interleaved)
        {
            return Err("QSA requires half-split RoPE, query gates and a group mask for contexts above the indexer budget".into());
        }
        if !bool_attribute(attributes, "causal")? {
            return Err("causal attention requires causal=true".to_owned());
        }
        let query_features = shape
            .query_heads
            .checked_mul(shape.head_dim)
            .ok_or_else(|| "causal attention query width overflows".to_owned())?;
        let kv_features = shape
            .key_value_heads
            .checked_mul(shape.head_dim)
            .ok_or_else(|| "causal attention KV width overflows".to_owned())?;
        let projection_multiplier = if shape.output_gate { 2 } else { 1 };
        let query_projection_features = query_features
            .checked_mul(projection_multiplier)
            .ok_or_else(|| "causal attention query projection width overflows".to_owned())?;
        if shape.hidden_size == 0
            || shape.query_heads == 0
            || shape.key_value_heads == 0
            || shape.head_dim == 0
            || shape.rope_dim == 0
            || shape.rope_frequency_denominator == 0
            || shape.maximum_context_tokens == 0
            || !shape.attention_scale.is_finite()
            || shape.attention_scale <= 0.0
        {
            return Err("causal attention dimensions and context must be non-zero".to_owned());
        }
        checked_i32(
            shape.maximum_context_tokens,
            "causal attention maximum context",
        )?;
        let maximum_head_dim = match semantics {
            CausalAttentionSemantics::Standard
            | CausalAttentionSemantics::QsaWithinBudget
            | CausalAttentionSemantics::QsaIndexed
            | CausalAttentionSemantics::QsaWithinBudgetMrope
            | CausalAttentionSemantics::QsaIndexedMrope
            | CausalAttentionSemantics::StandardInt8
            | CausalAttentionSemantics::ExplicitRope => MAXIMUM_STANDARD_HEAD_DIM,
            CausalAttentionSemantics::Gemma4 => MAXIMUM_HEAD_DIM,
        };
        if shape.query_heads % shape.key_value_heads != 0
            || shape.head_dim > maximum_head_dim
            || shape.rope_dim > shape.head_dim
            || shape.rope_dim % 2 != 0
            || shape.rope_frequency_denominator < shape.rope_dim
            || shape.rope_frequency_denominator > shape.head_dim
            || shape.rope_frequency_denominator % 2 != 0
            || shape.sliding_window_tokens > shape.maximum_context_tokens
            || shape.query_features != query_features
            || shape.kv_features != kv_features
            || shape.query_projection_features != query_projection_features
        {
            return Err("causal attention attributes are inconsistent".to_owned());
        }
        shape.cuda_shape()?;
        shape.maximum_pages()?;
        Ok(shape)
    }

    pub(super) fn state_bytes_per_token(self) -> Result<u64, String> {
        self.kv_features
            .checked_mul(2)
            .and_then(|elements| elements.checked_mul(self.kv_element_type().size_bytes()))
            .ok_or_else(|| "causal attention KV bytes per token overflow".to_owned())
    }

    pub(super) fn kv_layout(self) -> Result<CausalKvLayout, String> {
        if self.int8_kv {
            return Ok(CausalKvLayout::TokenMajorPages);
        }
        let combined_block_bytes = self
            .state_bytes_per_token()?
            .checked_mul(VLLM_BLOCK_TOKENS)
            .ok_or_else(|| "causal attention vLLM block size overflows".to_owned())?;
        if self.head_dim % 8 != 0
            || combined_block_bytes > VNEXT_KV_PAGE_BYTES
            || VNEXT_KV_PAGE_BYTES % combined_block_bytes != 0
        {
            return Ok(CausalKvLayout::TokenMajorPages);
        }
        Ok(CausalKvLayout::VllmBlocks16 {
            combined_block_bytes,
            blocks_per_page: VNEXT_KV_PAGE_BYTES / combined_block_bytes,
        })
    }

    pub(super) fn table_entries(self, tokens: u64) -> Result<u64, String> {
        if tokens == 0 {
            return Err("causal attention table cannot describe zero tokens".to_owned());
        }
        match self.kv_layout()? {
            CausalKvLayout::TokenMajorPages => {
                Ok(self.physical_state_bytes(tokens)? / VNEXT_KV_PAGE_BYTES)
            }
            CausalKvLayout::VllmBlocks16 { .. } => Ok(tokens.div_ceil(VLLM_BLOCK_TOKENS)),
        }
    }

    pub(super) fn physical_state_bytes(self, tokens: u64) -> Result<u64, String> {
        if tokens == 0 {
            return Err("causal attention state cannot describe zero tokens".to_owned());
        }
        match self.kv_layout()? {
            CausalKvLayout::TokenMajorPages => {
                let logical = self
                    .state_bytes_per_token()?
                    .checked_mul(tokens)
                    .ok_or_else(|| "causal attention KV state size overflows".to_owned())?;
                align_up(logical, VNEXT_KV_PAGE_BYTES)
            }
            CausalKvLayout::VllmBlocks16 {
                blocks_per_page, ..
            } => tokens
                .div_ceil(VLLM_BLOCK_TOKENS)
                .div_ceil(blocks_per_page)
                .checked_mul(VNEXT_KV_PAGE_BYTES)
                .ok_or_else(|| "causal attention vLLM-layout state size overflows".to_owned()),
        }
    }

    pub(super) fn physical_state_bytes_for_source_frontier(
        self,
        source_end_tokens: u64,
        full_input_tokens: u64,
    ) -> Result<u64, String> {
        if source_end_tokens == 0 || source_end_tokens > full_input_tokens {
            return Err("causal attention source frontier exceeds its full input".to_owned());
        }
        self.physical_state_bytes(source_end_tokens)
    }

    pub(super) fn maximum_pages(self) -> Result<u64, String> {
        Ok(self.physical_state_bytes(self.maximum_context_tokens)? / VNEXT_KV_PAGE_BYTES)
    }

    const fn kv_element_type(self) -> ElementType {
        if self.int8_kv {
            ElementType::I8
        } else {
            ElementType::F16
        }
    }

    pub(super) fn kv_element_type_for(self, precision: CausalPrecision) -> ElementType {
        if self.int8_kv {
            ElementType::I8
        } else {
            precision.storage()
        }
    }

    pub(super) fn scale_state_bytes(self, tokens: u64) -> Result<u64, String> {
        if !self.int8_kv {
            return Ok(0);
        }
        if tokens == 0 || tokens > self.maximum_context_tokens {
            return Err("INT8 KV scale token frontier is outside the admitted context".to_owned());
        }
        let bytes = self
            .key_value_heads
            .checked_mul(2)
            .and_then(|values| values.checked_mul(ElementType::F32.size_bytes()))
            .and_then(|bytes| bytes.checked_mul(tokens))
            .ok_or_else(|| "INT8 KV scale state size overflows".to_owned())?;
        align_up(bytes, VNEXT_KV_PAGE_BYTES)
    }

    pub(super) fn binding_slot_bytes(self) -> Result<u64, String> {
        BINDING_CONTROL_BYTES
            .checked_add(aligned_bytes(
                self.table_entries(self.maximum_context_tokens)?
                    .checked_add(
                        self.scale_state_bytes(self.maximum_context_tokens)? / VNEXT_KV_PAGE_BYTES,
                    )
                    .ok_or_else(|| "INT8 KV address table size overflows".to_owned())?,
                POINTER_BYTES,
            )?)
            .ok_or_else(|| "causal attention binding slot size overflows".to_owned())
    }

    pub(super) fn scratch_bytes_per_token(self) -> Result<u64, String> {
        [
            self.hidden_size,
            self.query_projection_features,
            self.kv_features,
            self.kv_features,
            self.query_features,
            self.query_features,
            self.hidden_size,
        ]
        .into_iter()
        .try_fold(0_u64, |total, elements| {
            total
                .checked_add(aligned_bytes(elements, ElementType::F16.size_bytes())?)
                .ok_or_else(|| "causal attention token scratch size overflows".to_owned())
        })
    }

    pub(super) fn vllm_scratch_bytes(self) -> Result<u64, String> {
        if !self.tiled_vllm_supported()? {
            return Ok(0);
        }
        let partitions = self.maximum_context_tokens.div_ceil(VLLM_PARTITION_TOKENS);
        let rows = self
            .query_heads
            .checked_mul(partitions)
            .ok_or_else(|| "causal attention vLLM partition rows overflow".to_owned())?;
        let statistics = aligned_bytes(rows, std::mem::size_of::<f32>() as u64)?;
        let temporary = aligned_bytes(
            rows.checked_mul(self.head_dim)
                .ok_or_else(|| "causal attention vLLM temporary rows overflow".to_owned())?,
            ElementType::F16.size_bytes(),
        )?;
        statistics
            .checked_mul(2)
            .and_then(|bytes| bytes.checked_add(temporary))
            .and_then(|bytes| bytes.checked_add(SCRATCH_ALIGNMENT))
            .ok_or_else(|| "causal attention vLLM scratch size overflows".to_owned())
    }

    pub(super) fn attention_policy_scratch_bytes(
        self,
        attention_policy: AttentionExecutionPolicy,
    ) -> Result<u64, String> {
        match attention_policy {
            AttentionExecutionPolicy::Portable => Ok(0),
            AttentionExecutionPolicy::NativeAdaptive => self.vllm_scratch_bytes(),
            AttentionExecutionPolicy::Auto => {
                Err("causal attention scratch received an unresolved auto policy".to_owned())
            }
        }
    }

    pub(super) fn tiled_vllm_supported(self) -> Result<bool, String> {
        Ok(cfg!(feature = "vllm-paged-attn-v2")
            && matches!(self.kv_layout()?, CausalKvLayout::VllmBlocks16 { .. })
            && matches!(self.head_dim, 128 | 256)
            && self.sliding_window_tokens == 0
            && self.attention_scale.to_bits()
                == (1.0_f32 / (self.head_dim as f32).sqrt()).to_bits())
    }

    pub(super) fn addressed_varlen_supported(self) -> bool {
        self.head_dim <= MAXIMUM_VARLEN_HEAD_DIM && self.sliding_window_tokens == 0
    }

    pub(super) fn cuda_shape(self) -> Result<CudaCausalAttentionShape, String> {
        Ok(CudaCausalAttentionShape {
            qsa: i32::from(self.qsa),
            int8_kv: self.int8_kv,
            hidden_size: checked_i32(self.hidden_size, "causal attention hidden size")?,
            query_heads: checked_i32(self.query_heads, "causal attention query heads")?,
            key_value_heads: checked_i32(self.key_value_heads, "causal attention key/value heads")?,
            head_dim: checked_i32(self.head_dim, "causal attention head dimension")?,
            query_features: checked_i32(self.query_features, "causal attention query width")?,
            query_projection_features: checked_i32(
                self.query_projection_features,
                "causal attention query projection width",
            )?,
            kv_features: checked_i32(self.kv_features, "causal attention KV width")?,
            rope_dim: checked_i32(self.rope_dim, "causal attention RoPE width")?,
            rope_frequency_denominator: checked_i32(
                self.rope_frequency_denominator,
                "causal attention RoPE frequency denominator",
            )?,
            rope_pair_offset: checked_i32(
                self.rope_pair_offset,
                "causal attention RoPE pair offset",
            )?,
            epsilon: self.epsilon,
            rope_theta: self.rope_theta,
            attention_scale: self.attention_scale,
            sliding_window_tokens: checked_i32(
                self.sliding_window_tokens,
                "causal attention sliding window",
            )?,
            rope_interleaved: i32::from(self.rope_interleaved),
            output_gate: i32::from(self.output_gate),
            value_rms_norm: i32::from(self.value_rms_norm),
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct CudaCausalAttentionShape {
    pub(super) qsa: i32,
    pub(super) int8_kv: bool,
    pub(super) hidden_size: i32,
    pub(super) query_heads: i32,
    pub(super) key_value_heads: i32,
    pub(super) head_dim: i32,
    pub(super) query_features: i32,
    pub(super) query_projection_features: i32,
    pub(super) kv_features: i32,
    pub(super) rope_dim: i32,
    pub(super) rope_frequency_denominator: i32,
    pub(super) rope_pair_offset: i32,
    pub(super) epsilon: f32,
    pub(super) rope_theta: f32,
    pub(super) attention_scale: f32,
    pub(super) sliding_window_tokens: i32,
    pub(super) rope_interleaved: i32,
    pub(super) output_gate: i32,
    pub(super) value_rms_norm: i32,
}

pub(super) fn unsigned_attribute(
    attributes: &BTreeMap<AttributeId, SemanticValue>,
    name: &str,
) -> Result<u64, String> {
    match attributes
        .iter()
        .find(|(attribute, _)| attribute.as_str() == name)
        .map(|(_, value)| value)
    {
        Some(SemanticValue::Unsigned(value)) => Ok(*value),
        _ => Err(format!(
            "CUDA causal attention lacks unsigned attribute {name:?}"
        )),
    }
}

fn bool_attribute(
    attributes: &BTreeMap<AttributeId, SemanticValue>,
    name: &str,
) -> Result<bool, String> {
    match attributes
        .iter()
        .find(|(attribute, _)| attribute.as_str() == name)
        .map(|(_, value)| value)
    {
        Some(SemanticValue::Bool(value)) => Ok(*value),
        _ => Err(format!(
            "CUDA causal attention lacks boolean attribute {name:?}"
        )),
    }
}

fn rational_attribute(
    attributes: &BTreeMap<AttributeId, SemanticValue>,
    name: &str,
) -> Result<f32, String> {
    let rational = match attributes
        .iter()
        .find(|(attribute, _)| attribute.as_str() == name)
        .map(|(_, value)| value)
    {
        Some(SemanticValue::Rational(value)) => *value,
        _ => {
            return Err(format!(
                "CUDA causal attention lacks rational attribute {name:?}"
            ))
        }
    };
    let value = (rational.numerator() as f64 / rational.denominator() as f64) as f32;
    if !value.is_finite() || value <= 0.0 {
        return Err(format!(
            "CUDA causal attention rational attribute {name:?} is not a positive f32"
        ));
    }
    Ok(value)
}
