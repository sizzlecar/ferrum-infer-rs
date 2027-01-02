//! Typed Qwen3.5 hybrid dense/MoE model package for the production vNext path.
//!
//! Preparation reads configuration, tokenizer metadata, and typed weight
//! headers only. Tensor payloads remain untouched until the selected backend
//! executor allocates them.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::Arc;

#[cfg(test)]
use ferrum_quantization::gguf::{block_quantization_format, GgmlDType};
use ferrum_quantization::gguf::{ferrum_to_gguf_with_arch, GgufHadamard, NativeGgufFile};
use ferrum_quantization::{
    BlockFp8SafetensorsSource, CompressedTensorsMarlinSafetensorsSource, GgufWeightComponentSource,
    GptqMarlinSafetensorsSource, SafetensorsArchive, BLOCK_FP8_E4M3_SOURCE_FORMAT_ID,
    COMPRESSED_TENSORS_MARLIN_INT4_FORMAT_ID, GPTQ_MARLIN_INT4_FORMAT_ID,
};
use ferrum_runtime::{
    AttributeId, BlockQuantizationSpec, CanonicalRational, CausalLanguageMetadata,
    CompositeWeightPart, ContractVersion, ElementType, ExternalModelMetadataId,
    FamilyNumericalProfiles, GatedDeltaDecayParameterization, GatedDeltaValueHeadMapping,
    KvStorageFormat, ModelFamilyId, ModelFamilyProvider, ModelFamilyRegistration, ModelProgram,
    ModelSemanticMetadata, ModelWeights, NodeId, NumericalExecutionProfile, OperationId,
    PhysicalWeightComponentBinding, PhysicalWeightLayout, PhysicalWeightPadding,
    PreparedModelFamily, ProgramBlock, ProgramCheckpointInputs, ProgramNode, ProgramNodeWorkSpec,
    ProgramTensorSpec, ProgramValueId, QuantizationFormatId, QuantizationGrouping,
    QuantizationPacking, QuantizationSpec, QuantizedProviderAttributionDenominator,
    ResolvedTensorLayout, SemanticValue, StateCapacityDemand, StateId, StateInitialization,
    StateLifetime, StateSpec, TypedFamilyRegistration, VNextError, WeightComponentRole,
    WeightComponentSource, WeightComponentSpec, WeightEncoding, WeightFormatId, WeightId,
    WeightLayoutId, WeightReference, WeightSchema, WeightTensorSpec,
    CAUSAL_PAGED_ATTENTION_F32_MASTER_GGUF_F16_PROJECTIONS_OPERATION_ID,
    CAUSAL_PAGED_ATTENTION_F32_MASTER_INT8_KV_OPERATION_ID,
    CAUSAL_PAGED_ATTENTION_F32_MASTER_OPERATION_ID, CAUSAL_PAGED_ATTENTION_INT8_KV_OPERATION_ID,
    CAUSAL_PAGED_ATTENTION_OPERATION_ID, DENSE_SWIGLU_GGUF_F16_WEIGHTS_OPERATION_ID,
    DENSE_SWIGLU_GGUF_RN_F16_FRAGMENT_M1_TO8_OPERATION_ID, DENSE_SWIGLU_OPERATION_ID,
    GATED_DELTA_RECURRENT_ATTENTION_F32_MASTER_GGUF_F16_PROJECTIONS_OPERATION_ID,
    GATED_DELTA_RECURRENT_ATTENTION_F32_MASTER_OPERATION_ID,
    GATED_DELTA_RECURRENT_ATTENTION_OPERATION_ID, LAST_TOKEN_DENSE_LINEAR_F32_OPERATION_ID,
    LAST_TOKEN_DENSE_LINEAR_OPERATION_ID, LAST_TOKEN_MASKED_ARGMAX_F32_OPERATION_ID,
    LAST_TOKEN_MASKED_ARGMAX_OPERATION_ID, RESIDUAL_ADD_F32_F16_OPERATION_ID,
    RESIDUAL_ADD_OPERATION_ID, RMS_NORM_F32_OPERATION_ID, RMS_NORM_F32_TO_F16_OPERATION_ID,
    RMS_NORM_OPERATION_ID, ROUTED_SHARED_SWIGLU_MOE_OPERATION_ID,
    TOKEN_EMBEDDING_F32_MASTER_OPERATION_ID, TOKEN_EMBEDDING_OPERATION_ID,
};
use ferrum_types::DataType;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::qwen35_config::{
    Qwen35CompressedTensorsQuantizationRecipe, Qwen35Fp8QuantizationRecipe,
    Qwen35GptqQuantizationRecipe, Qwen35LayerType, Qwen35QuantizationConfig, Qwen35TextConfig,
    Qwen35WeightSpec,
};
use crate::qwen35_weights::{
    Qwen35ResolvedWeightSource, Qwen35ResolvedWeightSpec, Qwen35WeightInventory,
};

#[cfg(test)]
use super::hf_metadata::parse_hf_model_semantic_metadata;
use super::{
    hf_metadata::{is_hf_template_source, parse_hf_model_semantic_metadata_with_tokenizer},
    weight_layout::{contiguous_or_reshaped_binding, dense_or_reshaped_layout},
    CausalLanguageModelDescriptor, DefinedProductionModel, ProductionModelSourceBundle,
    ProductionWeightArtifact,
};

pub const FAMILY_ID: &str = "family.qwen3_5.hybrid";
pub const VISUAL_ROWS_INPUT_ID: &str = "value.input.visual_rows";
pub const VISUAL_REPLACE_MASK_INPUT_ID: &str = "value.input.visual_replace_mask";
pub const ROPE_COS_INPUT_ID: &str = "value.input.rope_cos";
pub const ROPE_SIN_INPUT_ID: &str = "value.input.rope_sin";
pub const EXTERNAL_METADATA_ID: &str = "hf.architecture.Qwen3_5ForConditionalGeneration";
pub const MOE_EXTERNAL_METADATA_ID: &str = "hf.architecture.Qwen3_5MoeForConditionalGeneration";

mod gguf_schema;
mod hadamard;
mod logical_weights;
pub mod mtp;
mod numerical;
mod operation_profile;
mod program;
mod quantized_sources;
mod safetensors_schema;
mod sources;
mod validation;

use gguf_schema::gguf_weight_schema;
use logical_weights::*;
use operation_profile::{OperationSelection, Qwen35OperationProfile};
use quantized_sources::*;
use safetensors_schema::{safetensors_quantized_weight_schema, safetensors_weight_schema};
use sources::{data_type_to_element_type, load_gguf_family_config, load_safetensors_family_config};

pub use numerical::{
    BF16_NUMERICAL_PROFILE_ID, BF16_VISUAL_PROMPT_NUMERICAL_PROFILE_ID,
    F16_INT8_KV_NUMERICAL_PROFILE_ID, F16_NUMERICAL_PROFILE_ID,
    F16_VISUAL_PROMPT_NUMERICAL_PROFILE_ID,
    F32_MASTER_FFN_ATTENTION_Q3K_Q4K_Q5K_IQ3S_IQ4NL_IQ4XS_UPSTREAM_MARKER_V2_EXTRA_ALL_ROWS_NUMERICAL_PROFILE_ID,
    F32_MASTER_FFN_ATTENTION_Q3K_Q4K_Q5K_IQ3S_IQ4NL_IQ4XS_UPSTREAM_MARKER_V2_EXTRA_PREFILL_NUMERICAL_PROFILE_ID,
    F32_MASTER_FFN_ATTENTION_Q3K_Q4K_Q5K_IQ3S_IQ4NL_IQ4XS_UPSTREAM_MARKER_V2_PREFILL_NUMERICAL_PROFILE_ID,
    F32_MASTER_FFN_ATTENTION_Q4K_Q5K_IQ4XS_G32_MMQ_PREFILL_MARKER_V1_NUMERICAL_PROFILE_ID,
    F32_MASTER_FFN_ATTENTION_Q4K_Q5K_IQ4XS_Q8ACT_G32_NUMERICAL_PROFILE_ID,
    F32_MASTER_FFN_ATTENTION_Q4K_Q5K_IQ4XS_UPSTREAM_MARKER_V2_NUMERICAL_PROFILE_ID,
    F32_MASTER_FFN_ATTENTION_Q4K_Q5K_IQ4XS_UPSTREAM_MARKER_V2_PREFILL_NUMERICAL_PROFILE_ID,
    F32_MASTER_FFN_IQ4XS_Q8ACT_G32_NUMERICAL_PROFILE_ID,
    F32_MASTER_FFN_Q4K_Q5K_IQ4XS_Q8ACT_G32_NUMERICAL_PROFILE_ID,
    F32_MASTER_GGUF_F16_RN_FRAGMENT_M1_TO8_NUMERICAL_PROFILE_ID,
    F32_MASTER_GGUF_Q8_HEAD_V1_NUMERICAL_PROFILE_ID, F32_MASTER_INT8_KV_NUMERICAL_PROFILE_ID,
    F32_MASTER_NUMERICAL_PROFILE_ID, F32_MASTER_Q6_HEAD_Q6_F16_MMQ_V1_NUMERICAL_PROFILE_ID,
    F32_MASTER_Q6_HEAD_Q6_F16_PREFILL_V1_NUMERICAL_PROFILE_ID,
};
const DENSE_MATERIALIZED_ELEMENT_TYPE: ElementType = ElementType::F16;

/// Physical dense-weight precision selected before family definition. It is
/// separate from a numerical profile; specialization cannot change this ABI.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Qwen35DensePrecision {
    #[default]
    F16,
    Bf16,
}

impl Qwen35DensePrecision {
    fn is_default(&self) -> bool {
        *self == Self::F16
    }

    fn element_type(self) -> ElementType {
        match self {
            Self::F16 => ElementType::F16,
            Self::Bf16 => ElementType::Bf16,
        }
    }

    fn materialized_element_type(self, role: &str) -> ElementType {
        match role {
            "linear_attn_a_log" | "linear_attn_dt_bias" | "linear_attn_norm" => ElementType::F32,
            _ => self.element_type(),
        }
    }
}
const PACKED_GATE_UP_ROLE: &str = "mlp_gate_up";
const PACKED_LINEAR_ATTN_QKVZBA_ROLE: &str = "linear_attn_qkvzba";
const MOE_ROUTER_ROLE: &str = "moe_router";
const MOE_ROUTED_GATE_UP_ROLE: &str = "moe_routed_gate_up";
const MOE_ROUTED_DOWN_ROLE: &str = "moe_routed_down";
const MOE_SHARED_GATE_ROLE: &str = "moe_shared_gate";
const MOE_SHARED_GATE_UP_ROLE: &str = "moe_shared_gate_up";
const MOE_SHARED_DOWN_ROLE: &str = "moe_shared_down";
// These are typed program roles backed by `Linear` projections in the dense
// Qwen3.5 family. Whether an individual source stays dense is decided only by
// the checkpoint's `modules_to_not_convert`, never by repository identity.
const BLOCK_FP8_ELIGIBLE_PROJECTION_ROLES: &[&str] = &[
    "lm_head",
    "linear_attn_qkv",
    "linear_attn_z",
    "linear_attn_b",
    "linear_attn_a",
    "linear_attn_out",
    "self_attn_q",
    "self_attn_k",
    "self_attn_v",
    "self_attn_o",
    "mlp_gate",
    "mlp_up",
    "mlp_down",
    "moe_per_expert_gate_proj",
    "moe_per_expert_up_proj",
    "moe_per_expert_down_proj",
    "moe_shared_expert_gate_proj",
    "moe_shared_expert_up_proj",
    "moe_shared_expert_down_proj",
];

pub(super) fn validate_semantic_config(
    expected_metadata_id: &ExternalModelMetadataId,
    raw: &[u8],
) -> ferrum_types::Result<()> {
    let text = preflight_semantic_config(raw).map_err(ferrum_types::FerrumError::model)?;
    let expected_moe = match expected_metadata_id.as_str() {
        EXTERNAL_METADATA_ID => false,
        MOE_EXTERNAL_METADATA_ID => true,
        other => {
            return Err(ferrum_types::FerrumError::internal(format!(
                "Qwen3.5 semantic validator received unowned metadata identity {other}"
            )))
        }
    };
    if text.is_moe() != expected_moe {
        return Err(ferrum_types::FerrumError::model(format!(
            "Qwen3.5 semantic text layout {} does not match registered metadata identity {expected_metadata_id}",
            text.text_model_type
        )));
    }
    Ok(())
}

fn preflight_semantic_config(raw: &[u8]) -> Result<Qwen35TextConfig, String> {
    let hf_config: Value = serde_json::from_slice(raw)
        .map_err(|error| format!("parse semantic config.json: {error}"))?;
    let text = Qwen35TextConfig::from_hf_config_value(&hf_config)?;
    if let Some(quantization) = &text.quantization {
        validate_safetensors_quantization_config(quantization)
            .map_err(|error| error.to_string())?;
    }
    let text_value = hf_config.get("text_config").unwrap_or(&hf_config);
    required_u64(text_value, "vocab_size")?;
    required_u64(text_value, "max_position_embeddings")?;
    hf_rms_norm_epsilon(&hf_config)?;
    Ok(text)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FamilyWeight {
    layer_index: Option<u32>,
    expert_index: Option<u32>,
    role: String,
    external_name: String,
    dimensions: Vec<u64>,
    source_encoding: FamilyWeightSourceEncoding,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FamilyGptqTensor {
    external_name: String,
    dimensions: Vec<u64>,
    element_type: ElementType,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FamilyCompressedTensorsTensor {
    external_name: String,
    dimensions: Vec<u64>,
    dtype: FamilyCompressedTensorsDtype,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FamilyBlockFp8Tensor {
    external_name: String,
    dimensions: Vec<u64>,
    dtype: FamilyBlockFp8Dtype,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum FamilyBlockFp8Dtype {
    F8E4m3,
    Bf16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum FamilyCompressedTensorsDtype {
    I32,
    I64,
    F16,
    Bf16,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum FamilyWeightSourceEncoding {
    Dense {
        element_type: ElementType,
    },
    Gptq {
        qweight: FamilyGptqTensor,
        scales: FamilyGptqTensor,
        qzeros: FamilyGptqTensor,
        g_idx: Option<FamilyGptqTensor>,
    },
    CompressedTensors {
        weight_packed: FamilyCompressedTensorsTensor,
        weight_scale: FamilyCompressedTensorsTensor,
        weight_zero_point: FamilyCompressedTensorsTensor,
        weight_shape: FamilyCompressedTensorsTensor,
    },
    BlockFp8 {
        values: FamilyBlockFp8Tensor,
        scale_inv: FamilyBlockFp8Tensor,
    },
    BlockQuantized(BlockQuantizationSpec),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum FamilyWeightFormat {
    SafetensorsDense,
    SafetensorsGptqMarlin,
    SafetensorsCompressedTensorsMarlin,
    SafetensorsBlockFp8,
    GgufNative,
}

/// Physical values/order supplied by a source adapter. These two source ABIs
/// differ even when their tensors have equal shapes and element types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum RecurrentWeightAbi {
    LogRateGrouped,
    NegativeRateInterleaved,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Qwen35FamilyConfig {
    hf_config: Value,
    vocab_size: u64,
    max_position_embeddings: u64,
    rms_norm_epsilon: CanonicalRational,
    metadata: CausalLanguageMetadata,
    weight_format: FamilyWeightFormat,
    #[serde(default, skip_serializing_if = "Qwen35DensePrecision::is_default")]
    dense_precision: Qwen35DensePrecision,
    recurrent_weight_abi: RecurrentWeightAbi,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    gguf_hadamard: Option<GgufHadamard>,
    weights: Vec<FamilyWeight>,
}

pub struct Qwen35FamilyProvider {
    family_id: ModelFamilyId,
}

impl Qwen35FamilyProvider {
    pub fn new() -> Result<Self, VNextError> {
        Ok(Self {
            family_id: ModelFamilyId::new(FAMILY_ID)?,
        })
    }

    fn text_config(config: &Qwen35FamilyConfig) -> Result<Qwen35TextConfig, VNextError> {
        Qwen35TextConfig::from_hf_config_value(&config.hf_config)
            .map_err(|reason| invalid_config("hf_config", reason))
    }
}

impl ModelFamilyProvider for Qwen35FamilyProvider {
    type Config = Qwen35FamilyConfig;

    fn family_id(&self) -> &ModelFamilyId {
        &self.family_id
    }

    fn external_metadata_ids(&self) -> BTreeSet<ExternalModelMetadataId> {
        [EXTERNAL_METADATA_ID, MOE_EXTERNAL_METADATA_ID]
            .into_iter()
            .map(|metadata_id| {
                ExternalModelMetadataId::new(metadata_id)
                    .expect("Qwen3.5 external metadata ids are static and valid")
            })
            .collect()
    }

    fn validate_config_identity(
        &self,
        raw: &Value,
        config: &Self::Config,
    ) -> Result<(), VNextError> {
        self.validate_typed_config(config)?;
        let typed = serde_json::to_value(config).map_err(|error| VNextError::Serialization {
            context: "serialize Qwen3.5 family config",
            message: error.to_string(),
        })?;
        if raw != &typed {
            return Err(invalid_config(
                "config",
                "Qwen3.5 family input is not the exact typed configuration",
            ));
        }
        Ok(())
    }

    fn validated_external_metadata_id(
        &self,
        raw: &Value,
        config: &Self::Config,
    ) -> Result<ExternalModelMetadataId, VNextError> {
        self.validate_config_identity(raw, config)?;
        let text = Self::text_config(config)?;
        ExternalModelMetadataId::new(if text.is_moe() {
            MOE_EXTERNAL_METADATA_ID
        } else {
            EXTERNAL_METADATA_ID
        })
    }

    fn parse_config(&self, raw: &Value) -> Result<Self::Config, VNextError> {
        let config: Qwen35FamilyConfig = serde_json::from_value(raw.clone())
            .map_err(|error| invalid_config("config", error.to_string()))?;
        self.validate_typed_config(&config)?;
        Ok(config)
    }

    fn weights(&self, config: &Self::Config) -> Result<ModelWeights, VNextError> {
        match config.weight_format {
            FamilyWeightFormat::SafetensorsDense => safetensors_weight_schema(config),
            FamilyWeightFormat::SafetensorsGptqMarlin
            | FamilyWeightFormat::SafetensorsCompressedTensorsMarlin
            | FamilyWeightFormat::SafetensorsBlockFp8 => {
                safetensors_quantized_weight_schema(config)
            }
            FamilyWeightFormat::GgufNative => gguf_weight_schema(config),
        }
        .map(ModelWeights::Stored)
    }

    fn numerical_profiles(
        &self,
        config: &Self::Config,
    ) -> Result<FamilyNumericalProfiles, VNextError> {
        numerical::profiles(&self.family_id, config)
    }

    fn semantic_program(
        &self,
        config: &Self::Config,
        profile: &NumericalExecutionProfile,
    ) -> Result<ModelProgram, VNextError> {
        self.build_semantic_program(config, profile)
    }

    fn semantic_metadata(
        &self,
        config: &Self::Config,
    ) -> Result<ModelSemanticMetadata, VNextError> {
        Ok(config.metadata.clone().into())
    }
}

pub fn define_from_model_dir(model_dir: &Path) -> ferrum_types::Result<DefinedProductionModel> {
    let sources = Arc::new(super::open_registered_colocated_safetensors(model_dir)?);
    define_from_sources(sources)
}

pub(super) fn define_from_sources(
    sources: Arc<ProductionModelSourceBundle>,
) -> ferrum_types::Result<DefinedProductionModel> {
    define_from_sources_with_dense_precision(sources, Qwen35DensePrecision::F16)
}

/// Define physical dense precision before selecting a numerical execution
/// profile. The default registration retains its established F16 identity.
pub fn define_from_sources_with_dense_precision(
    sources: Arc<ProductionModelSourceBundle>,
    dense_precision: Qwen35DensePrecision,
) -> ferrum_types::Result<DefinedProductionModel> {
    preflight_semantic_config(sources.config_json()).map_err(ferrum_types::FerrumError::model)?;
    match sources.weights() {
        ProductionWeightArtifact::SafetensorsDirectory(_)
        | ProductionWeightArtifact::SafetensorsFile(_) => {
            let weights = sources.weights().open_safetensors_archive()?;
            let mut config = load_safetensors_family_config(&sources, &weights)
                .map_err(ferrum_types::FerrumError::model)?;
            config.dense_precision = dense_precision;
            match config.weight_format {
                FamilyWeightFormat::SafetensorsGptqMarlin => {
                    finish_preparation(sources, GptqMarlinSafetensorsSource::new(weights), config)
                }
                FamilyWeightFormat::SafetensorsCompressedTensorsMarlin => finish_preparation(
                    sources,
                    CompressedTensorsMarlinSafetensorsSource::new(weights),
                    config,
                ),
                FamilyWeightFormat::SafetensorsBlockFp8 => {
                    finish_preparation(sources, BlockFp8SafetensorsSource::new(weights), config)
                }
                FamilyWeightFormat::SafetensorsDense => {
                    finish_preparation(sources, weights, config)
                }
                FamilyWeightFormat::GgufNative => Err(ferrum_types::FerrumError::internal(
                    "GGUF format cannot be selected from a safetensors artifact",
                )),
            }
        }
        ProductionWeightArtifact::GgufFile(path) => {
            if dense_precision != Qwen35DensePrecision::F16 {
                return Err(ferrum_types::FerrumError::model(
                    "BF16 dense precision requires a safetensors artifact",
                ));
            }
            let file = NativeGgufFile::open(path)
                .map_err(|error| ferrum_types::FerrumError::model(error.to_string()))?;
            let config = load_gguf_family_config(&sources, &file)
                .map_err(ferrum_types::FerrumError::model)?;
            let schema = gguf_weight_schema(&config)
                .map_err(|error| ferrum_types::FerrumError::model(error.to_string()))?;
            let weights = GgufWeightComponentSource::open_with_schema(
                path,
                &schema,
                config.gguf_hadamard.as_ref(),
            )?;
            finish_preparation(sources, weights, config)
        }
    }
}

fn finish_preparation<W>(
    sources: Arc<ProductionModelSourceBundle>,
    weights: W,
    config: Qwen35FamilyConfig,
) -> ferrum_types::Result<DefinedProductionModel>
where
    W: WeightComponentSource + 'static,
{
    let mut descriptor =
        production_descriptor(&config).map_err(ferrum_types::FerrumError::model)?;
    let text = Qwen35FamilyProvider::text_config(&config)
        .map_err(|error| ferrum_types::FerrumError::model(error.to_string()))?;
    if let Some(moe) = &text.moe {
        descriptor = descriptor.with_moe(
            moe.num_experts as u64,
            moe.num_experts_per_tok as u64,
            moe.moe_intermediate_size as u64,
        )?;
    }
    let raw = serde_json::to_value(config)
        .map_err(|error| ferrum_types::FerrumError::model(error.to_string()))?;
    let provider = Qwen35FamilyProvider::new()
        .map_err(|error| ferrum_types::FerrumError::model(error.to_string()))?;
    DefinedProductionModel::new(
        TypedFamilyRegistration::new(provider),
        &raw,
        weights,
        descriptor,
        sources,
    )
}

fn production_descriptor(
    config: &Qwen35FamilyConfig,
) -> Result<CausalLanguageModelDescriptor, String> {
    let text = Qwen35TextConfig::from_hf_config_value(&config.hf_config)?;
    let parameter_count = config.weights.iter().try_fold(0_u64, |total, weight| {
        let elements = weight
            .dimensions
            .iter()
            .try_fold(1_u64, |product, dimension| {
                product.checked_mul(*dimension).ok_or_else(|| {
                    format!(
                        "parameter count overflow for weight {:?}",
                        weight.external_name
                    )
                })
            })?;
        total.checked_add(elements).ok_or_else(|| {
            format!(
                "parameter count overflow after weight {:?}",
                weight.external_name
            )
        })
    })?;
    let vocabulary_size =
        usize::try_from(config.vocab_size).map_err(|_| "vocab_size exceeds usize".to_owned())?;
    let maximum_sequence_tokens = usize::try_from(config.max_position_embeddings)
        .map_err(|_| "max_position_embeddings exceeds usize".to_owned())?;
    CausalLanguageModelDescriptor::new(
        if text.is_moe() {
            "qwen3_5_moe"
        } else {
            "qwen3_5"
        },
        parameter_count,
        text.hidden_size,
        text.num_hidden_layers,
        text.num_attention_heads,
        text.num_key_value_heads,
        text.head_dim,
        vocabulary_size,
        maximum_sequence_tokens,
        match config.dense_precision {
            Qwen35DensePrecision::F16 => DataType::FP16,
            Qwen35DensePrecision::Bf16 => DataType::BF16,
        },
    )
    .map_err(|error| error.to_string())
}

fn gguf_architecture(text: &Qwen35TextConfig) -> &'static str {
    if text.is_moe() {
        "qwen35moe"
    } else {
        "qwen35"
    }
}

fn required_u64(value: &Value, key: &str) -> Result<u64, String> {
    value
        .get(key)
        .and_then(Value::as_u64)
        .filter(|value| *value > 0)
        .ok_or_else(|| format!("{key} must be a positive integer"))
}

fn hf_rms_norm_epsilon(hf_config: &Value) -> Result<CanonicalRational, String> {
    let text = hf_config.get("text_config").unwrap_or(hf_config);
    let Some(value) = text.get("rms_norm_eps") else {
        return CanonicalRational::new(1, 1_000_000).map_err(|error| error.to_string());
    };
    let Value::Number(number) = value else {
        return Err("rms_norm_eps must be a JSON number".to_owned());
    };
    let epsilon = parse_positive_decimal_rational(&number.to_string())?;
    if epsilon.numerator() as u64 > epsilon.denominator() {
        return Err("rms_norm_eps must not exceed one".to_owned());
    }
    Ok(epsilon)
}

fn parse_positive_decimal_rational(raw: &str) -> Result<CanonicalRational, String> {
    let value = CanonicalRational::from_decimal_str(raw).map_err(|error| error.to_string())?;
    if value.numerator() <= 0 {
        return Err("decimal rational must be positive".to_owned());
    }
    if value.numerator() as u64 > value.denominator() {
        return Err("rms_norm_eps must not exceed one".to_owned());
    }
    Ok(value)
}

fn canonical_positive_f64(value: f64) -> Result<CanonicalRational, VNextError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(invalid_config(
            "rope_theta",
            "rope theta must be finite and positive",
        ));
    }
    CanonicalRational::from_decimal_str(&value.to_string())
        .map_err(|reason| invalid_config("rope_theta", reason.to_string()))
}

fn value_id(value: impl Into<String>) -> Result<ProgramValueId, VNextError> {
    ProgramValueId::new(value)
}

fn node_id(value: impl Into<String>) -> Result<NodeId, VNextError> {
    NodeId::new(value)
}

fn operation_id(value: impl Into<String>) -> Result<OperationId, VNextError> {
    OperationId::new(value)
}

fn state_id(value: impl Into<String>) -> Result<StateId, VNextError> {
    StateId::new(value)
}

fn tensor_spec(dimensions: Vec<u64>, element_type: ElementType) -> ProgramTensorSpec {
    ProgramTensorSpec {
        dimensions,
        element_type,
        layout: ResolvedTensorLayout::Contiguous,
    }
}

trait IntoSemanticValue {
    fn into_semantic_value(self) -> SemanticValue;
}

impl IntoSemanticValue for u64 {
    fn into_semantic_value(self) -> SemanticValue {
        SemanticValue::Unsigned(self)
    }
}

impl IntoSemanticValue for bool {
    fn into_semantic_value(self) -> SemanticValue {
        SemanticValue::Bool(self)
    }
}

impl IntoSemanticValue for CanonicalRational {
    fn into_semantic_value(self) -> SemanticValue {
        SemanticValue::Rational(self)
    }
}

impl IntoSemanticValue for GatedDeltaDecayParameterization {
    fn into_semantic_value(self) -> SemanticValue {
        SemanticValue::Text(self.as_str().to_owned())
    }
}

impl IntoSemanticValue for GatedDeltaValueHeadMapping {
    fn into_semantic_value(self) -> SemanticValue {
        SemanticValue::Text(self.as_str().to_owned())
    }
}

fn attribute(
    name: &str,
    value: impl IntoSemanticValue,
) -> Result<(AttributeId, SemanticValue), VNextError> {
    Ok((AttributeId::new(name)?, value.into_semantic_value()))
}

fn invalid_config(field: impl Into<String>, reason: impl Into<String>) -> VNextError {
    VNextError::InvalidModelConfig {
        family_id: FAMILY_ID.to_owned(),
        field: field.into(),
        reason: reason.into(),
    }
}

#[cfg(test)]
mod tests;
