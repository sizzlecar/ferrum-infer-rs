//! OpenCLIP ViT-H/14 image conditioning from the original Hugging Face layout.
mod checkpoint;
mod family;
pub mod preprocess;
mod program;
#[cfg(test)]
mod tests;
mod weights;
pub use checkpoint::ClipVisionCheckpoint;
pub use family::{ClipVisionConfig, ClipVisionFamily};
mod patch_precision;
pub use patch_precision::ClipVisionPatchPrecision;
pub use weights::ClipVisionWeightSource;

fn invalid(reason: impl std::fmt::Display) -> ferrum_runtime::VNextError {
    ferrum_runtime::VNextError::InvalidModelConfig {
        family_id: ClipVisionFamily::FAMILY_ID.into(),
        field: "clip_vision".into(),
        reason: reason.to_string(),
    }
}

#[derive(Clone, Copy)]
struct Architecture {
    image: usize,
    patch: usize,
    hidden: usize,
    inner: usize,
    heads: usize,
    layers: usize,
    projection: usize,
}

const H14: Architecture = Architecture {
    image: 224,
    patch: 14,
    hidden: 1280,
    inner: 5120,
    heads: 16,
    layers: 32,
    projection: 1024,
};
impl Architecture {
    fn tokens(self) -> usize {
        (self.image / self.patch).pow(2) + 1
    }
}

#[cfg(test)]
const TEST_ARCH: Architecture = Architecture {
    image: 4,
    patch: 2,
    hidden: 8,
    inner: 12,
    heads: 2,
    layers: 3,
    projection: 4,
};
