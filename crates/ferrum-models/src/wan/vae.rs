//! Wan2.1 causal video autoencoder from the original BF16 checkpoint.
//! The encoder posterior mean and the Wan21 diffusion latent are separate
//! representations. Apply the channel statistics at the diffusion boundary.

mod checkpoint;
mod media;
mod normalization;
pub use media::WanVaeFrame;
mod topology;
pub use checkpoint::WanVaeCheckpoint;
pub use normalization::{
    denormalize_latent, normalize_latent, WAN21_LATENT_MEAN, WAN21_LATENT_STD,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WanVaeDirection {
    Encode,
    Decode,
}

mod family;
mod io;
mod program;
mod weights;
pub use family::{WanVaeConfig, WanVaeFamily, WanVaePhase};
pub use weights::WanVaeWeightSource;

fn invalid(reason: impl std::fmt::Display) -> ferrum_runtime::VNextError {
    ferrum_runtime::VNextError::InvalidModelConfig {
        family_id: WanVaeFamily::FAMILY_ID.into(),
        field: "vae".into(),
        reason: reason.to_string(),
    }
}

mod stream;
pub use stream::{WanVaeChunk, WanVaeStream};

mod execution;
mod frames;
pub use execution::{
    WanVaeChunkTiming, WanVaeExecution, WanVaeNativeError, WanVaePlanCache, WanVaePlanReceipt,
    WanVaeRetirementErrors, WanVaeRunFailure, WanVaeRunReport,
};
pub use frames::WanDecodedFrame;

mod latent;
pub use latent::{ReclaimableWanLatent, WanLatentBuffer};
