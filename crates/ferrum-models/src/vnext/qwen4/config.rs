use ferrum_runtime::CanonicalRational;
use ferrum_types::{FerrumError, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize, Serialize)]
pub enum Qwen4Attention {
    #[serde(rename = "linear_attention")]
    GatedDeltaNet,
    // The published checkpoint uses "full_attention" for its QSA layers.
    #[serde(rename = "indexed_attention", alias = "full_attention")]
    Indexed,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(super) struct Source {
    architectures: Vec<String>,
    model_type: String,
    text_config: TextConfig,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct RopeParameters {
    rope_type: String,
    rope_theta: f64,
    partial_rotary_factor: f64,
    #[serde(default = "default_mrope_section")]
    mrope_section: [u64; 3],
}

fn default_mrope_section() -> [u64; 3] {
    [11, 11, 10]
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(super) struct TextConfig {
    model_type: String,
    pub(super) hidden_size: u64,
    pub(super) vocab_size: u64,
    #[serde(deserialize_with = "first_eos")]
    pub(super) eos_token_id: u32,
    pub(super) make_ngram_vocab_size_divisible_by: u64,
    pub(super) hc_count: u64,
    pub(super) hc_lowrank: u64,
    rms_norm_eps: serde_json::Number,
    rope_parameters: RopeParameters,
    num_hidden_layers: usize,
    pub(super) layer_types: Vec<Qwen4Attention>,
    pub(super) head_dim: u64,
    pub(super) num_attention_heads: u64,
    pub(super) num_key_value_heads: u64,
    pub(super) indexer_n_heads: u64,
    pub(super) indexer_kv_heads: u64,
    pub(super) indexer_head_dim: u64,
    pub(super) indexer_compress_ratio: u64,
    pub(super) indexer_budget: u64,
    pub(super) num_experts: u64,
    pub(super) num_experts_per_tok: u64,
    #[serde(default = "default_normalize_topk")]
    pub(super) norm_topk_prob: bool,
    pub(super) moe_intermediate_size: u64,
    pub(super) shared_expert_intermediate_size: u64,
    pub(super) linear_key_head_dim: u64,
    pub(super) linear_value_head_dim: u64,
    pub(super) linear_num_key_heads: u64,
    pub(super) linear_num_value_heads: u64,
    pub(super) linear_conv_kernel_dim: u64,
    pub(super) ngram_size: u64,
    pub(super) heads_per_ngram: u64,
    pub(super) ple_embed_dim: u64,
    pub(super) split_ngram_parts: u64,
    pub(super) ple_conv_kernel_size: u64,
    pub(super) ple_layer_ids: Vec<usize>,
    pub(super) max_position_embeddings: u64,
    tie_word_embeddings: bool,
    output_gate_type: String,
    hidden_act: String,
    attention_bias: bool,
}

#[derive(Debug)]
pub struct Qwen4DecoderConfig {
    pub(super) bf16_gdn_prefill: bool,
    pub(super) shared_gate_up:
        std::collections::BTreeMap<usize, ferrum_runtime::Nvfp4GateUpCalibration>,
    pub(super) text: TextConfig,
    pub(super) epsilon: CanonicalRational,
    pub(super) hyper_size: u64,
    pub(super) rotary_width: u64,
    pub(super) rope_theta: CanonicalRational,
}

impl Qwen4DecoderConfig {
    pub(super) fn mrope_section(&self) -> [u64; 3] {
        self.text.rope_parameters.mrope_section
    }

    pub const ARCHITECTURE: &'static str = "Qwen4MoeForConditionalGeneration";

    pub fn from_hf_config(raw: &[u8]) -> Result<Self> {
        let source: Source = serde_json::from_slice(raw)
            .map_err(|e| FerrumError::model(format!("parse Qwen4 config: {e}")))?;
        Self::from_source(source)
    }

    pub(super) fn from_source(source: Source) -> Result<Self> {
        let t = source.text_config;
        if source.architectures != [Self::ARCHITECTURE]
            || source.model_type != "qwen4_moe"
            || t.model_type != "qwen4_moe_text"
        {
            return Err(invalid("conflicting model_type or architecture"));
        }
        if t.num_hidden_layers == 0 || t.num_hidden_layers != t.layer_types.len() {
            return Err(invalid("layer_types must describe every decoder layer"));
        }
        if t.hidden_act != "silu"
            || t.output_gate_type != "sigmoid"
            || t.attention_bias
            || t.tie_word_embeddings
        {
            return Err(invalid("this decoder layout requires SwiGLU, sigmoid output gates, unbiased attention and untied embeddings"));
        }
        let epsilon = CanonicalRational::from_decimal_str(&t.rms_norm_eps.to_string())
            .map_err(|e| invalid(format!("rms_norm_eps: {e}")))?;
        let hyper_size = checked_product(&[t.hc_count, t.hidden_size])?;
        checked_product(&[hyper_size, t.hc_lowrank])?;
        checked_product(&[t.vocab_size, t.hidden_size])?;
        if u64::from(t.eos_token_id) >= t.vocab_size {
            return Err(invalid("EOS token ID exceeds the vocabulary"));
        }
        if t.hc_count < 2 || epsilon.numerator() <= 0 || t.max_position_embeddings == 0 {
            return Err(invalid(
                "invalid residual stream count, normalization epsilon or context size",
            ));
        }
        if t.num_experts_per_tok == 0
            || t.num_experts_per_tok > t.num_experts
            || t.moe_intermediate_size == 0
            || t.shared_expert_intermediate_size == 0
        {
            return Err(invalid("invalid routed/shared expert geometry"));
        }
        if t.num_key_value_heads == 0
            || t.num_attention_heads == 0
            || !t.num_attention_heads.is_multiple_of(t.num_key_value_heads)
            || t.head_dim == 0
            || t.indexer_kv_heads != 1
            || t.indexer_n_heads == 0
            || t.indexer_head_dim == 0
            || t.indexer_compress_ratio == 0
            || t.indexer_budget < t.indexer_compress_ratio
            || !t.indexer_budget.is_multiple_of(t.indexer_compress_ratio)
        {
            return Err(invalid(
                "invalid QSA head count, compression ratio or token budget",
            ));
        }
        if t.linear_num_key_heads == 0
            || t.linear_num_value_heads == 0
            || !t
                .linear_num_value_heads
                .is_multiple_of(t.linear_num_key_heads)
            || t.linear_conv_kernel_dim == 0
            || t.linear_key_head_dim == 0
            || t.linear_value_head_dim == 0
        {
            return Err(invalid("invalid Gated DeltaNet geometry"));
        }
        let rope = &t.rope_parameters;
        let rotary_width = (t.head_dim as f64 * rope.partial_rotary_factor) as u64;
        if rope.rope_type != "default"
            || !(0.0 < rope.rope_theta && rope.rope_theta.is_finite())
            || !(0.0 < rope.partial_rotary_factor && rope.partial_rotary_factor <= 1.0)
            || rotary_width == 0
            || !rotary_width.is_multiple_of(2)
            || rotary_width > t.indexer_head_dim
        {
            return Err(invalid(
                "partial rotary dimensions must fit both QSA head types",
            ));
        }
        let mut ple_ids = BTreeSet::new();
        for &layer in &t.ple_layer_ids {
            if layer == 0 || layer > t.num_hidden_layers || !ple_ids.insert(layer) {
                return Err(invalid("PLE layer IDs must be unique and one-based"));
            }
        }
        if !t.ple_layer_ids.is_empty() {
            let ngram_heads =
                checked_product(&[t.ngram_size.saturating_sub(1), t.heads_per_ngram])?;
            if t.ple_embed_dim == 0
                || !t.ple_embed_dim.is_multiple_of(ngram_heads)
                || t.make_ngram_vocab_size_divisible_by == 0
                || t.split_ngram_parts == 0
                || t.ple_conv_kernel_size == 0
            {
                return Err(invalid(
                    "invalid PLE head, shard or short-convolution geometry",
                ));
            }
        }
        let rope_theta =
            CanonicalRational::from_decimal_str(&rope.rope_theta.to_string()).map_err(invalid)?;
        Ok(Self {
            shared_gate_up: Default::default(),
            bf16_gdn_prefill: false,
            rope_theta,
            text: t,
            epsilon,
            hyper_size,
            rotary_width,
        })
    }

    pub fn layers(&self) -> &[Qwen4Attention] {
        &self.text.layer_types
    }

    pub fn has_ple(&self, zero_based_layer: usize) -> bool {
        zero_based_layer
            .checked_add(1)
            .is_some_and(|n| self.text.ple_layer_ids.contains(&n))
    }

    pub fn vocabulary_size(&self) -> u64 {
        self.text.vocab_size
    }
    pub fn hidden_size(&self) -> u64 {
        self.text.hidden_size
    }
    pub fn indexer_budget(&self) -> u64 {
        self.text.indexer_budget
    }
    pub fn maximum_sequence_tokens(&self) -> u64 {
        self.text.max_position_embeddings
    }
}

pub(super) fn checked_product(dims: &[u64]) -> Result<u64> {
    dims.iter()
        .try_fold(1u64, |n, &d| n.checked_mul(d))
        .filter(|&n| n != 0)
        .ok_or_else(|| invalid(format!("zero or overflowing dimensions {dims:?}")))
}

pub(super) fn invalid(reason: impl std::fmt::Display) -> FerrumError {
    FerrumError::model(format!("Qwen4 text decoder: {reason}"))
}

fn first_eos<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<u32, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum EosTokens {
        Single(u32),
        Multiple(Vec<u32>),
    }
    match EosTokens::deserialize(deserializer)? {
        EosTokens::Single(id) => Ok(id),
        EosTokens::Multiple(ids) => ids
            .first()
            .copied()
            .ok_or_else(|| serde::de::Error::custom("eos_token_id list is empty")),
    }
}

fn default_normalize_topk() -> bool {
    true
}

impl Qwen4DecoderConfig {
    pub(super) fn mxfp8_projections(&self) -> impl Iterator<Item = String> + '_ {
        self.layers()
            .iter()
            .enumerate()
            .flat_map(|(layer, attention)| {
                let parts: &[&str] = match attention {
                    Qwen4Attention::GatedDeltaNet => &[
                        "linear_attn.in_proj_qkv",
                        "linear_attn.in_proj_z",
                        "linear_attn.out_proj",
                    ],
                    Qwen4Attention::Indexed => &[
                        "self_attn.q_proj",
                        "self_attn.k_proj",
                        "self_attn.v_proj",
                        "self_attn.o_proj",
                    ],
                };
                parts
                    .iter()
                    .map(move |part| format!("model.language_model.layers.{layer}.{part}"))
            })
    }

    pub(super) fn validate_mixed_quantization(&self, quant: &serde_json::Value) -> Result<()> {
        let entries = quant
            .get("quantized_layers")
            .and_then(serde_json::Value::as_object)
            .ok_or_else(|| invalid("ModelOpt quantized_layers must be an object"))?;
        let mut required = std::collections::BTreeMap::new();
        for projection in self.mxfp8_projections() {
            required.insert(projection, ("MXFP8", Some(32u64)));
        }
        for layer in 0..self.layers().len() {
            required.insert(
                format!("model.language_model.layers.{layer}.mlp.experts"),
                ("NVFP4", Some(16u64)),
            );
        }
        for (name, record) in entries {
            let algo = record.get("quant_algo").and_then(serde_json::Value::as_str);
            let group = record.get("group_size").and_then(serde_json::Value::as_u64);
            if let Some((expected, size)) = required.remove(name) {
                if algo != Some(expected) || group != size {
                    return Err(invalid(format!(
                        "{name} requires {expected} group {size:?}"
                    )));
                }
            } else {
                let is_ple = (0..self.layers().len()).any(|layer| {
                    self.has_ple(layer)
                        && name
                            == &format!(
                            "model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding"
                        )
                });
                if !is_ple || algo != Some("FP8") || group.is_some() {
                    return Err(invalid(format!(
                        "unsupported mixed checkpoint tensor {name} ({algo:?}, group {group:?})"
                    )));
                }
            }
        }
        if let Some((missing, _)) = required.first_key_value() {
            return Err(invalid(format!("mixed checkpoint omitted {missing}")));
        }
        Ok(())
    }
}
