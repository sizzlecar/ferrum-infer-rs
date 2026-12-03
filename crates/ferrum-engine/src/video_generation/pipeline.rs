use super::{
    RawVideoOutput, VideoGenerationRequest, VideoOutputPlan, VideoService, VideoServiceConfig,
    VideoServiceRun,
};
use crate::iterative_service::{BatchWorker, ServiceError};
use ferrum_output::mp4::VideoAudioSpec;
use ferrum_runtime::HostMemoryAccount;
use std::sync::Arc;

/// Pure output planning or bounded input inspection supplied by the model family.
pub type VideoOutputSpecResolver =
    Arc<dyn Fn(&VideoGenerationRequest) -> anyhow::Result<VideoAudioSpec> + Send + Sync>;

/// A loaded family supplies the original worker, Host account and output planner.
pub struct VideoPipeline {
    pub(super) memory: super::memory::VideoDeviceMemoryProbe,
    pub(super) worker:
        Box<dyn BatchWorker<Request = VideoGenerationRequest, Output = RawVideoOutput>>,
    pub(super) host: HostMemoryAccount,
    pub(super) resolver: VideoOutputSpecResolver,
}
impl VideoPipeline {
    pub fn host_account(&self) -> &HostMemoryAccount {
        &self.host
    }
    pub fn output_spec_resolver(&self) -> VideoOutputSpecResolver {
        self.resolver.clone()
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
