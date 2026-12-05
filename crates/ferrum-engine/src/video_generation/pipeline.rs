use super::{
    RawVideoOutput, VideoFrameRate, VideoGenerationParameters, VideoGenerationRequest,
    VideoMotionControl, VideoOutputPlan, VideoReferenceKind, VideoService, VideoServiceConfig,
    VideoServiceRun,
};
use crate::iterative_service::{BatchWorker, ServiceError};
use ferrum_output::mp4::VideoAudioSpec;
use ferrum_runtime::HostMemoryAccount;
use std::sync::Arc;

/// Pure output planning or bounded input inspection supplied by the model family.
pub type VideoOutputSpecResolver =
    Arc<dyn Fn(&VideoGenerationRequest) -> anyhow::Result<VideoAudioSpec> + Send + Sync>;

/// Output known before fetching any media or selecting an audio track.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoOutputGeometry {
    pub width: u32,
    pub height: u32,
    pub frames: u64,
    pub frame_rate: VideoFrameRate,
}
impl From<VideoAudioSpec> for VideoOutputGeometry {
    fn from(spec: VideoAudioSpec) -> Self {
        Self {
            width: spec.width,
            height: spec.height,
            frames: spec.frames,
            frame_rate: VideoFrameRate {
                numerator: spec.fps_numerator,
                denominator: spec.fps_denominator,
            },
        }
    }
}

/// A model family's static admission check. The unit anchor denotes its presence.
pub type VideoRequestPreflight = Arc<
    dyn Fn(
            &VideoGenerationParameters,
            Option<&VideoMotionControl<()>>,
            &[VideoReferenceKind],
        ) -> anyhow::Result<VideoOutputGeometry>
        + Send
        + Sync,
>;

/// A loaded family supplies the original worker, Host account and output planner.
pub struct VideoPipeline {
    pub(super) memory: super::memory::VideoDeviceMemoryProbe,
    pub(super) worker:
        Box<dyn BatchWorker<Request = VideoGenerationRequest, Output = RawVideoOutput>>,
    pub(super) host: HostMemoryAccount,
    pub(super) resolver: VideoOutputSpecResolver,
    pub(super) preflight: VideoRequestPreflight,
}
impl VideoPipeline {
    pub fn host_account(&self) -> &HostMemoryAccount {
        &self.host
    }
    pub fn output_spec_resolver(&self) -> VideoOutputSpecResolver {
        self.resolver.clone()
    }
    pub fn request_preflight(&self) -> VideoRequestPreflight {
        self.preflight.clone()
    }
    pub async fn run(
        self,
        config: VideoServiceConfig,
        request: VideoGenerationRequest,
        output: VideoOutputPlan,
    ) -> VideoServiceRun {
        VideoService::run_with_worker(
            self.worker,
            config,
            self.host,
            Some(self.memory),
            request,
            output,
        )
        .await
    }
    pub fn into_service(self, config: VideoServiceConfig) -> Result<VideoService, ServiceError> {
        VideoService::start_worker(self.worker, config, self.host, Some(self.memory))
    }
}
