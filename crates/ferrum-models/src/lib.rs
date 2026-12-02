//! Model definitions, weight sources and language-model execution for Ferrum.

// Legacy language-model and optional-backend code share this warning scope.
#![allow(
    dead_code,
    unused_imports,
    unused_variables,
    unused_mut,
    unused_parens,
    unused_assignments
)]

pub mod audio_input;
mod block_quantized_linear;
pub mod clip_vision;
pub mod common;
pub mod definition;
pub mod deltanet_s1;
pub mod executor;
pub mod fast_h3;
mod fp8_linear;
pub mod gguf_config;
pub mod gguf_engine_loader;
pub mod hf_download;
pub mod image_input;
pub mod image_pixels;
pub mod legacy_capabilities;
pub mod loader;
pub mod lora;
pub mod models;
pub mod moe;
pub mod normal_noise;
pub mod p_h3_image;
pub mod p_h3_image_vae;
pub mod pipeline_source;
pub mod qwen35_config;
#[cfg(any(test, feature = "test-support"))]
pub mod qwen35_s1;
pub mod qwen35_weights;
pub mod qwen3_vl_text;
pub mod qwen3_vl_vision;
pub mod qwen_image21;
pub mod registry;
pub mod row_chunks;
pub mod source;
pub mod spatial_tiles;
mod tensor_program_fragment;
pub mod tensor_wrapper;
#[cfg(any(test, feature = "test-support"))]
pub mod test_support;
pub mod tokenizer;
pub mod umt5_text;
pub mod video_input;
pub mod vnext;
pub mod wan;
pub mod weight_format;

pub use common::{DecoderOnlyLLM, LlmRuntimeConfig, ModelTokenExecutionMode};
pub use definition::{ConfigManager, ModelDefinition};
pub use executor::{LlmExecutor, StubModelExecutor};
pub use hf_download::HfDownloader;
pub use loader::SafeTensorsLoader;
pub use lora::{
    default_lora_model_id, load_startup_lora_adapter, load_startup_lora_adapters,
    render_lora_model_id, ActiveLoraAdapter, LoraAdapterConfig, StartupLoraAdapter,
    StartupLoraSpec,
};
pub use registry::{
    Architecture, DefaultModelRegistry, ModelAlias, ModelDiscoveryEntry, ModelFormatType,
};
pub use source::{
    DefaultModelSourceResolver, ModelFormat, ModelSourceConfig, ModelSourceResolver,
    ResolvedModelSource,
};
pub use tensor_program_fragment::TensorProgramSchedule;
pub use tensor_wrapper::CandleTensorWrapper;
pub use tokenizer::{TokenizerFactory, TokenizerHandle};

pub use ferrum_execution::ModelExecutor;
pub use ferrum_types::{
    Activation, AttentionConfig, ModelConfig, ModelInfo, ModelType, NormType, Result, RopeScaling,
};
