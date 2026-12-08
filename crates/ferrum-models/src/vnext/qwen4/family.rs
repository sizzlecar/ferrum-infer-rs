//! Product registration for the text decoder and its frozen checkpoint inputs.
use super::{
    config::{invalid, Source},
    ple_embedding::bind_token_history_inputs,
    Qwen4DecoderConfig, Qwen4EdgeProgram, Qwen4MoeWeights, Qwen4WeightSource,
};
use crate::vnext::{
    hf_metadata, CausalLanguageModelDescriptor, DefinedProductionModel, ProductionModelSourceBundle,
};
use ferrum_quantization::SafetensorsArchive;
use ferrum_runtime::*;
use ferrum_types::{DataType, Result as ProductResult};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    sync::{Arc, OnceLock},
};

pub(crate) const EXTERNAL_METADATA_ID: &str = "hf.architecture.Qwen4MoeForConditionalGeneration";
const FAMILY_ID: &str = "family.qwen4.decoder";

fn invalid_config(reason: impl std::fmt::Display) -> VNextError {
    VNextError::InvalidModelConfig {
        family_id: FAMILY_ID.into(),
        field: "text_decoder".into(),
        reason: reason.to_string(),
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FamilyConfig {
    semantic: Source,
    format: Qwen4MoeWeights,
    maximum_tokens: u64,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    visual_prompt: bool,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    shared_gate_up: std::collections::BTreeMap<usize, Nvfp4GateUpCalibration>,
    metadata: CausalLanguageMetadata,
    #[serde(skip)]
    graph: Arc<OnceLock<Result<Qwen4EdgeProgram, VNextError>>>,
    #[serde(skip)]
    bf16_gdn_graph: Arc<OnceLock<Result<Qwen4EdgeProgram, VNextError>>>,
}

impl FamilyConfig {
    fn graph(&self) -> Result<&Qwen4EdgeProgram, VNextError> {
        self.graph_for_gdn(false)
    }
    fn graph_for_gdn(&self, bf16_prefill: bool) -> Result<&Qwen4EdgeProgram, VNextError> {
        let cache = if bf16_prefill {
            &self.bf16_gdn_graph
        } else {
            &self.graph
        };
        cache
            .get_or_init(|| {
                let mut cfg = Qwen4DecoderConfig::from_source(self.semantic.clone())
                    .map_err(invalid_config)?;
                cfg.shared_gate_up.clone_from(&self.shared_gate_up);
                cfg.bf16_gdn_prefill = bf16_prefill;
                if self.visual_prompt {
                    cfg.decoder_with_vision(self.maximum_tokens, self.format)
                } else {
                    cfg.decoder(self.maximum_tokens, self.format)
                }
                .map_err(invalid_config)
            })
            .as_ref()
            .map_err(Clone::clone)
    }
}

fn context(cfg: &Qwen4DecoderConfig) -> u64 {
    cfg.maximum_sequence_tokens().min(cfg.text.indexer_budget)
}

struct Provider(ModelFamilyId);
impl ModelFamilyProvider for Provider {
    type Config = FamilyConfig;
    fn family_id(&self) -> &ModelFamilyId {
        &self.0
    }
    fn external_metadata_ids(&self) -> BTreeSet<ExternalModelMetadataId> {
        BTreeSet::from([
            ExternalModelMetadataId::new(EXTERNAL_METADATA_ID).expect("static Qwen4 metadata ID")
        ])
    }
    fn parse_config(&self, raw: &Value) -> Result<Self::Config, VNextError> {
        serde_json::from_value(raw.clone()).map_err(invalid_config)
    }
    fn validate_config_identity(&self, raw: &Value, c: &Self::Config) -> Result<(), VNextError> {
        if raw != &serde_json::to_value(c).map_err(invalid_config)? {
            return Err(invalid_config(
                "input differs from typed Qwen4 configuration",
            ));
        }
        Qwen4DecoderConfig::from_source(c.semantic.clone()).map_err(invalid_config)?;
        Ok(())
    }
    fn validated_external_metadata_id(
        &self,
        raw: &Value,
        c: &Self::Config,
    ) -> Result<ExternalModelMetadataId, VNextError> {
        self.validate_config_identity(raw, c)?;
        ExternalModelMetadataId::new(EXTERNAL_METADATA_ID)
    }
    fn weights(&self, c: &Self::Config) -> Result<ModelWeights, VNextError> {
        Ok(ModelWeights::Stored(c.graph()?.weights.clone()))
    }
    fn numerical_profiles(&self, c: &Self::Config) -> Result<FamilyNumericalProfiles, VNextError> {
        c.graph()?.numerical_profiles()
    }
    fn semantic_program(
        &self,
        c: &Self::Config,
        profile: &NumericalExecutionProfile,
    ) -> Result<ModelProgram, VNextError> {
        c.graph()?.numerical_profiles()?.resolve(&profile.id)?;
        let graph = c.graph_for_gdn(profile.id.as_str() == c.format.bf16_gdn_profile_id())?;
        profile.validate_program(&graph.program)?;
        Ok(graph.program.clone())
    }
    fn semantic_metadata(&self, c: &Self::Config) -> Result<ModelSemanticMetadata, VNextError> {
        Ok(c.metadata.clone().into())
    }
}

pub(crate) fn validate_semantic_config(
    id: &ExternalModelMetadataId,
    raw: &[u8],
) -> ProductResult<()> {
    if id.as_str() != EXTERNAL_METADATA_ID {
        return Err(invalid(format!("unexpected metadata ID {id}")));
    }
    Qwen4DecoderConfig::from_hf_config(raw).map(|_| ())
}

fn registration() -> ProductResult<TypedFamilyRegistration<Provider>> {
    Ok(TypedFamilyRegistration::new(Provider(
        ModelFamilyId::new(FAMILY_ID).map_err(invalid)?,
    )))
}
pub(crate) fn family_registration() -> ProductResult<Box<dyn ModelFamilyRegistration>> {
    Ok(Box::new(registration()?))
}

fn checkpoint_format(
    archive: &SafetensorsArchive,
    physical_config: Option<&[u8]>,
    decoder: &Qwen4DecoderConfig,
) -> ProductResult<Qwen4MoeWeights> {
    let config = physical_config
        .map(serde_json::from_slice::<Value>)
        .transpose()
        .map_err(invalid)?;
    let quant = config
        .as_ref()
        .and_then(|v| v.get("quantization_config"))
        .filter(|v| !v.is_null());
    if archive.contains("model.language_model.layers.0.mlp.experts.gate_up_proj") && quant.is_none()
    {
        return Ok(Qwen4MoeWeights::Bf16);
    }
    let quant = quant
        .ok_or_else(|| invalid("packed experts require a physical ModelOpt quantization_config"))?;
    if quant.get("quant_method").and_then(Value::as_str) != Some("modelopt")
        || quant.get("quant_algo").and_then(Value::as_str) != Some("MIXED_PRECISION")
    {
        return Err(invalid("unsupported Qwen4 checkpoint quantization"));
    }
    decoder.validate_mixed_quantization(quant)?;
    Ok(Qwen4MoeWeights::ModelOptNvfp4)
}

fn semantic_metadata(
    sources: &ProductionModelSourceBundle,
    model: &Value,
) -> ProductResult<CausalLanguageMetadata> {
    let bytes = sources
        .tokenizer_config_json()
        .ok_or_else(|| invalid("missing tokenizer_config.json"))?;
    if sources.qwen4_tiktoken_ranks().is_none() {
        return hf_metadata::parse_hf_model_semantic_metadata(
            model,
            bytes,
            sources.chat_template_jinja(),
            sources.chat_template_json(),
        )
        .map_err(invalid);
    }
    let tokenizer = serde_json::from_slice(bytes).map_err(invalid)?;
    let special_tokens = if let Some(generation) = sources.generation_config_json() {
        let map = serde_json::from_slice(generation).map_err(invalid)?;
        hf_metadata::parse_special_tokens_with_generation(model, &tokenizer, &map)
    } else {
        hf_metadata::parse_special_tokens(model, &tokenizer)
    }
    .map_err(invalid)?;
    Ok(CausalLanguageMetadata {
        template: TemplateMetadata {
            template: ferrum_types::QWEN4_NATIVE_TEMPLATE.into(),
            source_file: "tokenizer_config.json".into(),
            sha256: format!("{:x}", Sha256::digest(bytes)),
        },
        special_tokens,
    })
}

// Count trained text-decoder scalars from the frozen tensor headers. NVFP4 packs
// two weights per byte. Quantizer scales and integer hash buffers are metadata.
fn text_parameter_count(archive: &SafetensorsArchive) -> ProductResult<u64> {
    archive
        .tensor_names()
        .filter(|name| name.starts_with("model.language_model.") || *name == "lm_head.weight")
        .filter(|name| {
            ![".weight_scale", ".weight_scale_2", ".input_scale"]
                .iter()
                .any(|s| name.ends_with(s))
        })
        .try_fold(0u64, |sum, name| {
            let (ty, dims) = archive.tensor_layout(name)?;
            if ty == safetensors::Dtype::I64 {
                return Ok(sum);
            }
            let packed = ty == safetensors::Dtype::U8
                && name.contains(".mlp.experts.")
                && name.ends_with(".weight");
            dims.iter()
                .try_fold(if packed { 2u64 } else { 1 }, |n, &d| n.checked_mul(d))
                .and_then(|n| sum.checked_add(n))
                .ok_or_else(|| invalid("text parameter count overflow"))
        })
}

pub(crate) fn define_from_sources_with_context(
    sources: Arc<ProductionModelSourceBundle>,
    maximum_tokens: Option<usize>,
) -> ProductResult<DefinedProductionModel> {
    let semantic: Source = serde_json::from_slice(sources.config_json()).map_err(invalid)?;
    let cfg = Qwen4DecoderConfig::from_source(semantic.clone())?;
    let archive = Arc::new(sources.weights().open_safetensors_archive()?);
    let format = checkpoint_format(&archive, sources.weight_config_json(), &cfg)?;
    let model = serde_json::from_slice(sources.config_json()).map_err(invalid)?;
    let maximum_tokens = maximum_tokens
        .map(u64::try_from)
        .transpose()
        .map_err(invalid)?
        .unwrap_or_else(|| context(&cfg));
    let vision = super::Qwen4VisionSource::from_sources(&sources, archive.clone(), maximum_tokens)
        .map_err(invalid)?;
    let config = FamilyConfig {
        visual_prompt: vision.is_some(),
        shared_gate_up: super::moe_calibration::from_archive(&archive, &cfg, format)?,
        maximum_tokens,
        semantic,
        format,
        metadata: semantic_metadata(&sources, &model)?,
        graph: Default::default(),
        bf16_gdn_graph: Default::default(),
    };
    let graph = config.graph().map_err(invalid)?;
    graph.validate_archive(&archive)?;
    // Only declared device components are installed. PLE tables remain mapped
    // on the host, and unused tensors never enter this plan.
    let on_device = graph
        .weights
        .components
        .iter()
        .try_fold(0u64, |total, component| {
            total
                .checked_add(component.physical_bytes().map_err(invalid)?)
                .ok_or_else(|| invalid("device weight byte count overflow"))
        })?;
    let mut host_weight_ranges = Default::default();
    let history = bind_token_history_inputs(&archive, &cfg, &mut host_weight_ranges)?;
    let t = &cfg.text;
    let size = |n| usize::try_from(n).map_err(invalid);
    let descriptor = CausalLanguageModelDescriptor::new(
        "qwen4_moe",
        text_parameter_count(&archive)?,
        size(t.hidden_size)?,
        cfg.layers().len(),
        size(t.num_attention_heads)?,
        size(t.num_key_value_heads)?,
        size(t.head_dim)?,
        size(t.vocab_size)?,
        size(maximum_tokens)?,
        DataType::BF16,
    )?
    .with_reasoning_effort_support(ferrum_types::qwen4_reasoning_efforts())
    .with_device_weight_bytes(on_device)
    .with_moe(
        t.num_experts,
        t.num_experts_per_tok,
        t.moe_intermediate_size,
    )?;
    let raw = serde_json::to_value(&config).map_err(invalid)?;
    DefinedProductionModel::new(
        registration()?,
        &raw,
        Qwen4WeightSource::new(archive),
        descriptor,
        sources,
    )
    .map(|model| {
        model
            .with_token_history_inputs(history, host_weight_ranges)
            .with_vision_source(vision)
    })
}
