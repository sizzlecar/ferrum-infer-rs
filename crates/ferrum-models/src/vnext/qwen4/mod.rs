//! Text decoder geometry and checkpoint bindings for Qwen4 MoE.
mod config;
mod family;
mod moe_calibration;
pub(super) use family::{
    define_from_sources_with_context, family_registration, validate_semantic_config,
    EXTERNAL_METADATA_ID,
};
mod edges;
mod numerical;
mod vision;
pub use vision::{Qwen4VisionSource, MROPE_OFFSETS_INPUT_ID};
mod weight_source;
pub use weight_source::Qwen4WeightSource;
pub mod ple_embedding;
pub use config::{Qwen4Attention, Qwen4DecoderConfig};
pub use edges::{Qwen4DecoderEdge, Qwen4EdgeProgram, Qwen4MoeWeights};
#[cfg(test)]
mod tests;
