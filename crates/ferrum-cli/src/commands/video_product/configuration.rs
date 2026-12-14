use anyhow::{ensure, Context, Result};
use ferrum_engine::{
    iterative_service::ServiceConfig,
    video_generation::{
        fast_h3::{
            assets::FastH3AssetPaths,
            conditioning::FastH3ConditioningReuse,
            denoising::{
                DenoisingResidencyPolicy, FeedForwardPartitionPolicy, PredictionHandoffPolicy,
            },
        },
        VideoCudaRuntimeConfig, VideoRequestLimits, VideoServiceConfig,
    },
};
use ferrum_models::image_input::ImageInputLimits;
use ferrum_models::spatial_tiles::SpatialTileBatch;
use ferrum_output::{
    mp4::{H264AacFragmentedV1, H264SpeedPreset, Mp4EncoderConfig, Mp4Spool, Mp4SpoolLimits},
    OutputBudget,
};
use ferrum_types::{IterativeBatchPolicy, OutputConfig};
use serde::Deserialize;
use std::{
    path::{Path, PathBuf},
    time::Duration,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(
    not(feature = "cuda-fast-h3"),
    allow(
        dead_code,
        reason = "the FastH3 document is deserialized and validated on builds without its execution backend"
    )
)]
pub(super) struct FastH3Configuration {
    #[serde(default, rename = "architecture")]
    _architecture: super::document::FastH3Architecture,
    pub model: String,
    pub source: Source,
    pub cuda: VideoCudaRuntimeConfig,
    #[serde(default)]
    pub conditioning_reuse: FastH3ConditioningReuse,
    #[serde(default)]
    pub video_decoder_tile_batch: SpatialTileBatch,
    #[serde(default)]
    pub video_postprocessing:
        ferrum_engine::video_generation::fast_h3::decode::FastH3VideoPostprocessing,
    #[serde(default)]
    pub denoiser_residency: DenoisingResidencyPolicy,
    #[serde(default)]
    pub prediction_handoff: PredictionHandoffPolicy,
    #[serde(default = "default_feed_forward_chunk_rows")]
    pub feed_forward_chunk_rows: std::num::NonZeroU64,
    #[serde(default)]
    pub feed_forward_partition: FeedForwardPartitionPolicy,
    #[serde(default = "default_maximum_plan_nodes")]
    pub maximum_plan_nodes: std::num::NonZeroUsize,
    #[serde(default)]
    pub serving: Serving,
    pub output: Output,
    #[serde(default)]
    pub input: Input,
}

/// Input decoding inherits the output FFmpeg unless a separate build is selected.
#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(super) struct Input {
    ffmpeg: Option<PathBuf>,
    ffprobe: Option<PathBuf>,
    directory: Option<PathBuf>,
    threads: u32,
    timeout_seconds: u64,
    maximum_source_duration_seconds: u64,
}
impl Default for Input {
    fn default() -> Self {
        Self {
            ffmpeg: None,
            ffprobe: None,
            directory: None,
            threads: 2,
            timeout_seconds: 120,
            maximum_source_duration_seconds: 300,
        }
    }
}
impl Input {
    pub(super) fn tools(&self, output_ffmpeg: &Path) -> Result<(PathBuf, PathBuf)> {
        super::media::reference_tools(
            output_ffmpeg,
            self.ffmpeg.as_deref(),
            self.ffprobe.as_deref(),
            std::env::var_os("PATH").as_deref(),
        )
    }

    pub(super) fn prepare(
        &self,
        staging_directory: PathBuf,
        output_ffmpeg: &Path,
    ) -> Result<ferrum_models::video_input::VideoInputCodec> {
        let (ffmpeg, ffprobe) = self.tools(output_ffmpeg)?;
        ferrum_models::video_input::VideoInputCodec::new(
            ferrum_models::video_input::VideoInputCodecConfig {
                ffmpeg,
                ffprobe,
                staging_directory: self.directory.clone().unwrap_or(staging_directory),
                threads: self.threads,
                timeout: Duration::from_secs(self.timeout_seconds),
                maximum_duration: Duration::from_secs(16),
                maximum_source_duration: Duration::from_secs(self.maximum_source_duration_seconds),
                maximum_encoded_bytes: ImageInputLimits::DEFAULT_MAXIMUM_ENCODED_BYTES,
                maximum_metadata_bytes: 64 << 10,
                maximum_stderr_bytes: 16 << 10,
                maximum_source_frames: 8192,
                image: ImageInputLimits::default(),
            },
        )
    }
}
fn default_feed_forward_chunk_rows() -> std::num::NonZeroU64 {
    std::num::NonZeroU64::new(4096).unwrap()
}
fn default_maximum_plan_nodes() -> std::num::NonZeroUsize {
    std::num::NonZeroUsize::new(16384).unwrap()
}
impl FastH3Configuration {
    pub(super) fn parse(data: &[u8]) -> Result<Self> {
        let value = Self::from_document(data)?;
        ensure!(
            !value.model.trim().is_empty(),
            "video model name must be nonempty"
        );
        value.conditioning_reuse.validate()?;

        value.output.validate()?;
        Ok(value)
    }

    fn from_document(data: &[u8]) -> Result<Self> {
        let doc = super::preset::PresetConfig::from_document(data)
            .map_err(|error| anyhow::anyhow!("video product JSON: {error}"))?;
        if let Some(short) = doc {
            let mut config: Self = serde_json::from_slice(short.template())
                .map_err(|error| anyhow::anyhow!("embedded video preset: {error}"))?;
            config.source = Source::ModelDirectory {
                path: short.model_directory,
            };
            config.output.directory = short.output_directory;
            Ok(config)
        } else {
            serde_json::from_slice(data)
                .map_err(|error| anyhow::anyhow!("video product JSON: {error}"))
        }
    }
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
#[cfg_attr(
    not(feature = "cuda-fast-h3"),
    allow(
        dead_code,
        reason = "the FastH3 document is deserialized and validated on builds without its execution backend"
    )
)]
pub(super) enum Source {
    ModelDirectory { path: PathBuf },
    Files { assets: FastH3AssetPaths },
}
impl Source {
    pub fn paths(&self) -> FastH3AssetPaths {
        match self {
            Self::ModelDirectory { path } => FastH3AssetPaths::from_model_directory(path),
            Self::Files { assets } => assets.clone(),
        }
    }
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(super) struct Serving {
    pub batching: IterativeBatchPolicy,
    pub maximum_pending: usize,
    pub maximum_pending_bytes: usize,
    pub max_num_seqs: Option<usize>,
    pub request_batch_max_wait_ms: u64,
    pub maximum_prompt_bytes: usize,
    pub reference_download_concurrency: std::num::NonZeroUsize,
    pub upload_idle_timeout_seconds: u64,
    pub upload_timeout_seconds: u64,
}
impl Default for Serving {
    fn default() -> Self {
        Self {
            batching: IterativeBatchPolicy::Auto,
            maximum_pending: 8,
            maximum_pending_bytes: 256 << 20,
            max_num_seqs: None,
            request_batch_max_wait_ms: 0,
            maximum_prompt_bytes: 64 << 10,
            reference_download_concurrency: std::num::NonZeroUsize::MIN,
            upload_idle_timeout_seconds: 30,
            upload_timeout_seconds: 300,
        }
    }
}
impl Serving {
    pub fn service_config(
        &self,
        max_active: usize,
        supports_motion_control: bool,
        references: ferrum_engine::video_generation::VideoReferenceLimits,
    ) -> Result<VideoServiceConfig> {
        ensure!(
            self.upload_idle_timeout_seconds > 0 && self.upload_timeout_seconds > 0,
            "video upload deadlines must be positive"
        );
        let max_num_seqs = self.max_num_seqs.unwrap_or(max_active);
        ensure!(
            (1..=max_active).contains(&max_num_seqs),
            "maximum active requests exceeds the selected video family capacity ({max_active})"
        );
        ensure!(
            self.maximum_prompt_bytes <= 64 << 10,
            "video prompt capacity exceeds the declared conditioning preset"
        );
        Ok(VideoServiceConfig::new(
            ServiceConfig {
                batching: self.batching,
                maximum_pending: self.maximum_pending,
                maximum_pending_bytes: self.maximum_pending_bytes,
                max_num_seqs,
                request_batch_max_wait_ms: self.request_batch_max_wait_ms,
            },
            VideoRequestLimits {
                supports_motion_control,
                maximum_prompt_bytes: self.maximum_prompt_bytes,
                references,
                maximum_encoded_reference_bytes: ImageInputLimits::DEFAULT_MAXIMUM_ENCODED_BYTES,
            },
        )?)
    }
}

#[derive(Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Speed {
    Ultrafast,
    #[default]
    Veryfast,
    Medium,
    Veryslow,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Output {
    ffmpeg: Option<PathBuf>,
    /// Parent for temporary encoder spools and the durable jobs-v1 directory.
    pub directory: PathBuf,
    #[serde(default = "default_jobs")]
    pub maximum_jobs: usize,
    #[serde(default = "default_retained_jobs")]
    pub maximum_retained_jobs: usize,
    #[serde(default = "default_retained_bytes")]
    pub maximum_retained_bytes: u64,
    #[serde(default = "default_retention_seconds")]
    pub retention_seconds: u64,
    #[serde(default = "default_spool_bytes")]
    maximum_spool_bytes: u64,
    #[serde(default = "default_encoded_bytes")]
    maximum_encoded_bytes: u64,
    #[serde(default = "default_threads")]
    threads: u32,
    #[serde(default = "default_timeout")]
    timeout_seconds: u64,
    #[serde(default = "default_crf")]
    crf: u8,
    #[serde(default)]
    speed: Speed,
}
fn default_jobs() -> usize {
    16
}
fn default_retained_jobs() -> usize {
    ferrum_server::VideoJobRetention::default().maximum_jobs
}
fn default_retained_bytes() -> u64 {
    ferrum_server::VideoJobRetention::default().maximum_bytes
}
fn default_retention_seconds() -> u64 {
    ferrum_server::VideoJobRetention::default().ttl.as_secs()
}
fn default_spool_bytes() -> u64 {
    2 << 30
}
fn default_encoded_bytes() -> u64 {
    128 << 20
}
fn default_threads() -> u32 {
    4
}
fn default_timeout() -> u64 {
    600
}
fn default_crf() -> u8 {
    18
}

pub(super) struct PreparedOutput {
    pub budget: OutputBudget,
    pub spool: Mp4Spool,
    pub encoder: Mp4EncoderConfig,
}
impl Output {
    pub(super) fn validate(&self) -> Result<()> {
        ensure!(
            self.directory.is_absolute(),
            "video output directory must be an absolute path"
        );
        ensure!(
            self.maximum_jobs > 0 && self.maximum_jobs <= u32::MAX as usize / 3,
            "video maximum_jobs exceeds the output file count bound"
        );
        ensure!(
            self.maximum_retained_jobs > 0
                && self.maximum_retained_jobs <= u32::MAX as usize
                && self.maximum_retained_bytes >= self.maximum_encoded_bytes
                && self.retention_seconds > 0
                && self.retention_seconds <= i64::MAX as u64,
            "video retention requires positive job/TTL limits and enough bytes for one maximum encoded output"
        );
        Ok(())
    }
    pub async fn prepare(&self, audio_profiles: &[Option<u32>]) -> Result<PreparedOutput> {
        let mut builder = std::fs::DirBuilder::new();
        builder.recursive(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder.create(&self.directory).with_context(|| {
            format!(
                "create writable video output directory {}",
                self.directory.display()
            )
        })?;
        self.prepare_in(audio_profiles, &self.directory).await
    }

    /// Doctor uses the same bounded one-frame encoder check as startup. Its
    /// private, temporary spool lives outside the user's persistent job store.
    pub(super) async fn probe_encoder(&self, audio_profiles: &[Option<u32>]) -> Result<PathBuf> {
        let probe = self
            .prepare_in(audio_profiles, &std::env::temp_dir())
            .await?;
        Ok(probe.encoder.ffmpeg)
    }

    async fn prepare_in(
        &self,
        audio_profiles: &[Option<u32>],
        directory: &Path,
    ) -> Result<PreparedOutput> {
        let ffmpeg = super::media::output_ffmpeg(
            self.ffmpeg.as_deref(),
            std::env::var_os("PATH").as_deref(),
        )?;
        let budget = OutputBudget::new(OutputConfig {
            max_sessions: self.maximum_jobs,
            engine_queue_items: self.maximum_jobs,
            ..OutputConfig::default()
        })?;
        let spool = Mp4Spool::create(
            directory.join(uuid::Uuid::new_v4().to_string()),
            Mp4SpoolLimits {
                maximum_bytes: self.maximum_spool_bytes,
                maximum_files: self
                    .maximum_jobs
                    .checked_mul(3)
                    .context("video spool file count overflow")?,
            },
        )
        .map_err(|e| anyhow::anyhow!("create video spool in {}: {e}", directory.display()))?;
        let encoder = Mp4EncoderConfig {
            ffmpeg,
            threads: self.threads,
            timeout: Duration::from_secs(self.timeout_seconds),
            maximum_encoded_bytes: self.maximum_encoded_bytes,
            io_buffer_bytes: 64 << 10,
            maximum_stderr_bytes: 64 << 10,
            preset: H264AacFragmentedV1 {
                h264_speed: match self.speed {
                    Speed::Ultrafast => H264SpeedPreset::Ultrafast,
                    Speed::Veryfast => H264SpeedPreset::Veryfast,
                    Speed::Medium => H264SpeedPreset::Medium,
                    Speed::Veryslow => H264SpeedPreset::Veryslow,
                },
                crf: self.crf,
                audio_bitrate: 192_000,
            },
        };
        let codec = ferrum_output::mp4::Mp4Encoder::new(encoder.clone(), spool.clone())
            .map_err(|e| anyhow::anyhow!("video codec configuration: {e}"))?;
        for &rate in audio_profiles {
            codec
                .check_track_profile(budget.try_open_session()?, rate)
                .await
                .map_err(|error| {
                    anyhow::anyhow!(
                        "MP4 output check with {} (audio rate {rate:?}) failed: {error}. {}",
                        encoder.ffmpeg.display(),
                        String::from_utf8_lossy(error.stderr()).trim()
                    )
                })?;
        }
        Ok(PreparedOutput {
            budget,
            spool,
            encoder,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_form_uses_the_expanded_compute_and_output_policies_with_local_paths() {
        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().join("job store");
        let model = Path::new("local models").join("reference generator");
        let short = serde_json::json!({
            "preset": "rtx5090_ref2va_v1",
            "model_directory": model,
            "output_directory": output,
        });
        let compact =
            FastH3Configuration::from_document(&serde_json::to_vec(&short).unwrap()).unwrap();
        let expanded = FastH3Configuration::from_document(include_bytes!(
            "../../../examples/config/fast-h3-video-cuda.json"
        ))
        .unwrap();

        assert!(matches!(&compact.source, Source::ModelDirectory { path } if path == &model));
        assert_eq!(compact.output.directory, output);
        assert_eq!(compact.model, expanded.model);
        assert_eq!(
            serde_json::to_value(&compact.cuda).unwrap(),
            serde_json::to_value(&expanded.cuda).unwrap()
        );
        assert_eq!(compact.maximum_plan_nodes, expanded.maximum_plan_nodes);
        assert_eq!(
            compact.video_decoder_tile_batch.maximum_tiles(),
            expanded.video_decoder_tile_batch.maximum_tiles()
        );
        assert_eq!(compact.serving.max_num_seqs, expanded.serving.max_num_seqs);
        assert_eq!(compact.output.crf, expanded.output.crf);
        assert_eq!(
            compact.output.maximum_encoded_bytes,
            expanded.output.maximum_encoded_bytes
        );
    }
}
