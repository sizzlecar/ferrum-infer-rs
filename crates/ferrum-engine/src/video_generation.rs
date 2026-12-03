//! Typed video ingress and output handoff around the existing iterative worker.
//! Model adapters own conditioning, solver and decoder execution; this facade
//! owns neither a second model loop nor an HTTP job registry.

mod conditioning;
#[cfg(feature = "cuda")]
pub mod cuda;
mod cuda_config;
pub use cuda_config::VideoCudaRuntimeConfig;
pub mod fast_h3;
mod memory;
pub use memory::{
    VideoDeviceMemory, VideoHostMemory, VideoHostMemoryClass, VideoMemoryObservation,
};
mod motion;
pub mod wan_animate2;
pub use motion::{VideoAudioPolicy, VideoMotionControl};
mod output;
mod pipeline;
pub use pipeline::{
    VideoOutputGeometry, VideoOutputSpecResolver, VideoPipeline, VideoRequestPreflight,
};
mod reference;
mod request;
mod service;
#[cfg(any(feature = "cuda", test))]
mod worker;
pub use output::{RawVideoOutput, VideoGenerationResult, VideoOutputPlan};
pub use reference::{VideoReference, VideoReferenceKind, VideoReferenceLimits};
pub use request::{
    VideoDurationGeometry, VideoFrameRate, VideoGenerationParameters, VideoGenerationRequest,
    VideoGeometryDefaults, VideoGeometryOverrides, VideoRequestLimits,
};
pub use service::{
    VideoCancellationHandle, VideoGeneratorOwner, VideoJob, VideoJobError, VideoService,
    VideoServiceConfig, VideoServiceRun, VideoServiceShutdown, VideoSubmissionIdentity,
};
