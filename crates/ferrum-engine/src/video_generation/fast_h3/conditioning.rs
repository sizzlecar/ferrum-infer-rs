//! Original image conditioning on the caller's runtime, Host account and lane.
//! Checkpoint preparation is separate from execution; no stage opens a device,
//! launches an example process or exchanges tensors through files.
use crate::video_generation::conditioning::forward;
pub use crate::video_generation::conditioning::ConditioningFailure;

use ferrum_execution::{
    component::{CompiledTensorComponent, ComponentInitializationConfig, ComponentWeightSource},
    TensorExecutionOutput, TensorSerialActor,
};
use ferrum_runtime::*;
use std::{fmt, sync::Arc};

mod audio;
mod dit;
pub use audio::encode_audio_reference;
mod keyframe;
mod reuse;
mod text;
mod video;
mod vision;
pub use dit::{precompute_tables, refine_text, ConditioningCompilation, ConditioningTables};
pub use keyframe::{encode_keyframe, prepare_reference_image};
#[cfg(feature = "cuda-fast-h3")]
pub(crate) use reuse::ConditioningKey;
pub use reuse::FastH3ConditioningReuse;
pub use text::{encode_text, prepare_text, PreparedTextConditioning};
pub use video::encode_video_reference;
pub use vision::{encode_vision, prepare_vision, PreparedVisionConditioning};
