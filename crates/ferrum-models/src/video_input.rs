//! Bounded encoded-video input. Codec subprocesses are serialized per owner,
//! staged files live only until reaping, and decoded frames use the caller's
//! Host account. External codec RSS and OS pipe buffers are separate resources.
use crate::image_input::{ImageInputLimits, ManagedRgba8Image};
use anyhow::{ensure, Context, Result};
use ferrum_runtime::*;
use serde::Deserialize;
use std::{
    ffi::OsString,
    io::Read,
    path::PathBuf,
    sync::{atomic::AtomicBool, Arc},
    time::Duration,
};

mod audio;
mod process;
mod span;
pub use span::{VideoSegmentRequest, VideoSourceSpan};

#[derive(Debug, thiserror::Error)]
pub enum VideoInputInterruption {
    #[error("video input cancelled")]
    Cancelled,
    #[error("video input deadline exceeded")]
    Deadline,
}

#[derive(Clone, Debug)]
pub struct VideoInputCodecConfig {
    pub ffmpeg: PathBuf,
    pub ffprobe: PathBuf,
    pub staging_directory: PathBuf,
    pub threads: u32,
    pub timeout: Duration,
    pub maximum_duration: Duration,
    pub maximum_source_duration: Duration,
    pub maximum_encoded_bytes: usize,
    pub maximum_metadata_bytes: usize,
    pub maximum_stderr_bytes: usize,
    pub maximum_source_frames: usize,
    pub image: ImageInputLimits,
}
struct Inner {
    config: VideoInputCodecConfig,
    gate: parking_lot::Mutex<()>,
}
#[derive(Clone)]
pub struct VideoInputCodec(Arc<Inner>);
#[derive(Clone, Copy, Debug)]
pub struct VideoInputGeometry {
    pub width: u32,
    pub height: u32,
    pub frames: usize,
    pub frame_rate_numerator: u32,
    pub frame_rate_denominator: u32,
}
#[derive(Clone, Copy, Debug)]
pub struct VideoInputAudio {
    pub sample_rate: u32,
    pub channels: u32,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoSegmentTail {
    RequireSource,
    /// A driving clip holds its last decoded frame through the requested interval.
    /// If present, its soundtrack is silent after its last sample.
    HoldLast,
}

#[derive(Clone)]
pub struct VideoContainerPlan {
    tail: VideoSegmentTail,
    video_origin: Option<StreamTimestamp>,
    audio_origin: Option<StreamTimestamp>,
    codec: VideoInputCodec,
    encoded: ManagedHostBytes,
    geometry: VideoInputGeometry,
    audio: Option<VideoInputAudio>,
    span: Option<VideoSourceSpan>,
}
impl VideoInputCodec {
    pub fn new(config: VideoInputCodecConfig) -> Result<Self> {
        ensure!(
            config.ffmpeg.is_absolute()
                && config.ffprobe.is_absolute()
                && config.staging_directory.is_absolute()
                && config.threads > 0
                && config.threads <= 256
                && !config.timeout.is_zero()
                && !config.maximum_duration.is_zero()
                && !config.maximum_source_duration.is_zero()
                && config.maximum_encoded_bytes > 0
                && config.maximum_encoded_bytes <= isize::MAX as usize
                && config.maximum_metadata_bytes > 0
                && config.maximum_metadata_bytes <= 1 << 20
                && config.maximum_stderr_bytes > 0
                && config.maximum_stderr_bytes <= 1 << 20
                && config.maximum_source_frames > 0
                && config.maximum_source_frames <= 1 << 24,
            "invalid explicit video codec paths or capacities"
        );
        std::fs::create_dir_all(&config.staging_directory)?;
        Ok(Self(Arc::new(Inner {
            config,
            gate: parking_lot::Mutex::new(()),
        })))
    }
    pub fn config(&self) -> &VideoInputCodecConfig {
        &self.0.config
    }
    pub fn inspect(
        &self,
        encoded: ManagedHostBytes,
        cancelled: &AtomicBool,
    ) -> Result<VideoContainerPlan> {
        self.inspect_inner(encoded, None, VideoSegmentTail::RequireSource, cancelled)
    }

    /// Metadata-only admission for a driving segment. Actual frame and PCM
    /// extents are also verified when the original input is decoded.
    pub fn inspect_segment(
        &self,
        encoded: ManagedHostBytes,
        segment: VideoSegmentRequest,
        cancelled: &AtomicBool,
    ) -> Result<VideoContainerPlan> {
        self.inspect_segment_with_tail(encoded, segment, VideoSegmentTail::RequireSource, cancelled)
    }
    pub fn inspect_segment_with_tail(
        &self,
        encoded: ManagedHostBytes,
        segment: VideoSegmentRequest,
        tail: VideoSegmentTail,
        cancelled: &AtomicBool,
    ) -> Result<VideoContainerPlan> {
        self.inspect_inner(encoded, Some(segment), tail, cancelled)
    }

    fn inspect_inner(
        &self,
        encoded: ManagedHostBytes,
        segment: Option<VideoSegmentRequest>,
        tail: VideoSegmentTail,
        cancelled: &AtomicBool,
    ) -> Result<VideoContainerPlan> {
        let config = self.config();
        let mut args: Vec<OsString> = vec!["-v".into(), "error".into()];
        if segment.is_none() {
            args.extend([
                "-count_frames".into(),
                "-read_intervals".into(),
                format!("%+{}", config.maximum_duration.as_secs_f64()).into(),
            ]);
        }
        args.extend(["-show_entries", "stream=codec_type,width,height,avg_frame_rate,r_frame_rate,nb_frames,nb_read_frames,sample_rate,channels,start_pts,time_base:stream_side_data=rotation", "-of", "json"].into_iter().map(OsString::from));
        let raw = process::run(
            self,
            &config.ffprobe,
            &encoded,
            args,
            false,
            cancelled,
            |stdout| process::read_capped(stdout, config.maximum_metadata_bytes),
        )?;
        let metadata: Metadata = serde_json::from_slice(&raw).context("video codec metadata")?;
        let video = metadata
            .streams
            .iter()
            .find(|s| s.codec_type == "video")
            .context("reference contains no video stream")?;
        let (n, d) = [
            video.avg_frame_rate.as_deref(),
            video.r_frame_rate.as_deref(),
        ]
        .into_iter()
        .flatten()
        .find_map(rate)
        .context("video lacks a positive frame rate")?;
        let span = segment
            .map(|request| -> Result<_> {
                let (nom_n, nom_d) = video
                    .r_frame_rate
                    .as_deref()
                    .and_then(rate)
                    .context("segmented video needs a declared constant frame rate")?;
                let nominal = u128::from(nom_n) * u128::from(d);
                let average = u128::from(n) * u128::from(nom_d);
                ensure!(
                    nominal.abs_diff(average) * 200 <= nominal,
                    "variable frame rate is unsupported for frame-indexed segments"
                );
                let span = VideoSourceSpan::new(request, nom_n, nom_d, config)?;
                if let Some(total) = video
                    .nb_frames
                    .as_deref()
                    .and_then(|v| v.parse::<u64>().ok())
                {
                    let last = span
                        .first_source_frame()
                        .checked_add(span.relative_source_frame(request.output_frames - 1)?)
                        .context("source frame extent overflow")?;
                    ensure!(
                        span.first_source_frame() < total
                            && (tail == VideoSegmentTail::HoldLast || last < total),
                        "requested segment extends beyond source video"
                    );
                }
                Ok(span)
            })
            .transpose()?;
        let frames = if let Some(request) = segment {
            request.output_frames as usize
        } else {
            video
                .nb_read_frames
                .as_deref()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&n| n > 0)
                .context("video contains no decoded frames")?
                .min(config.maximum_source_frames)
        };
        let (mut width, mut height) = (
            video.width.context("missing video width")?,
            video.height.context("missing video height")?,
        );
        if let Some(rotation) = video.side_data_list.iter().find_map(|s| s.rotation) {
            ensure!(rotation.is_finite(), "nonfinite video display rotation");
            if ((rotation / 90.).round_ties_even() as i64).rem_euclid(2) == 1 {
                std::mem::swap(&mut width, &mut height);
            }
        }
        ensure!(
            width > 0
                && height > 0
                && width <= config.image.maximum_width()
                && height <= config.image.maximum_height()
                && u64::from(width) * u64::from(height) <= config.image.maximum_pixels() as u64,
            "decoded video frame exceeds declared pixel capacity"
        );
        let soundtrack = metadata.streams.iter().find(|s| s.codec_type == "audio");
        let audio = soundtrack
            .map(|s| -> Result<_> {
                Ok(VideoInputAudio {
                    sample_rate: s
                        .sample_rate
                        .as_deref()
                        .and_then(|v| v.parse().ok())
                        .filter(|&n| n > 0)
                        .context("invalid soundtrack sample rate")?,
                    channels: s
                        .channels
                        .filter(|&n| n > 0)
                        .context("invalid soundtrack channels")?,
                })
            })
            .transpose()?;
        Ok(VideoContainerPlan {
            tail,
            video_origin: video.origin(),
            audio_origin: soundtrack.and_then(Stream::origin),
            codec: self.clone(),
            encoded,
            geometry: VideoInputGeometry {
                width,
                height,
                frames,
                frame_rate_numerator: segment.map_or(n, |r| r.output_fps),
                frame_rate_denominator: if segment.is_some() { 1 } else { d },
            },
            audio,
            span,
        })
    }
}
impl VideoContainerPlan {
    pub fn geometry(&self) -> VideoInputGeometry {
        self.geometry
    }
    pub fn source_span(&self) -> Option<VideoSourceSpan> {
        self.span
    }
    pub fn audio(&self) -> Option<VideoInputAudio> {
        self.audio
    }
    pub fn encoded(&self) -> &ManagedHostBytes {
        &self.encoded
    }
    /// The consumer selects original frames monotonically; skipped frames are
    /// drained through a fixed stack buffer, never retained as a full raw clip.
    pub fn with_frames<T>(
        &self,
        frames: usize,
        host: &HostMemoryAccount,
        cancelled: &AtomicBool,
        consume: impl FnOnce(&mut VideoFrameReader<'_>) -> Result<T>,
    ) -> Result<T> {
        ensure!(
            frames > 0 && frames <= self.geometry.frames && host.owns(&self.encoded),
            "video decode requires admitted source and bounded frame extent"
        );
        let mut args: Vec<OsString> = Vec::new();
        let raw_frames = if let Some(span) = self.span {
            let raw_frames =
                usize::try_from(span.relative_source_frame(u32::try_from(frames - 1)?)? + 1)?;
            let mut filter = format!(
                "setpts=PTS-STARTPTS,fps={}/{}:round=near,trim=start_frame={}",
                span.source_rate().0,
                span.source_rate().1,
                span.first_source_frame()
            );
            if self.tail == VideoSegmentTail::HoldLast {
                use std::fmt::Write;
                write!(filter, ",tpad=stop_mode=clone:stop={raw_frames}")?;
            }
            args.extend(["-vf".into(), filter.into()]);
            raw_frames
        } else {
            frames
        };
        args.extend([
            "-map".into(),
            "0:v:0".into(),
            "-an".into(),
            "-sn".into(),
            "-dn".into(),
            "-frames:v".into(),
            raw_frames.to_string().into(),
            "-fps_mode".into(),
            "passthrough".into(),
            "-pix_fmt".into(),
            "rgba".into(),
            "-threads".into(),
            self.codec.config().threads.to_string().into(),
            "-f".into(),
            "rawvideo".into(),
            "pipe:1".into(),
        ]);
        process::run(
            &self.codec,
            &self.codec.config().ffmpeg,
            &self.encoded,
            args,
            true,
            cancelled,
            |stdout| {
                let mut reader = VideoFrameReader {
                    stdout,
                    host,
                    geometry: self.geometry,
                    image: self.codec.config().image,
                    frames,
                    raw_frames,
                    span: self.span,
                    cached: None,
                    raw_next: 0,
                    next: 0,
                };
                let result = consume(&mut reader)?;
                reader.finish()?;
                Ok(result)
            },
        )
    }
}
pub struct VideoFrameReader<'a> {
    stdout: &'a mut dyn Read,
    host: &'a HostMemoryAccount,
    geometry: VideoInputGeometry,
    image: ImageInputLimits,
    frames: usize,
    raw_frames: usize,
    span: Option<VideoSourceSpan>,
    cached: Option<ManagedRgba8Image>,
    raw_next: usize,
    next: usize,
}
impl VideoFrameReader<'_> {
    fn frame_bytes(&self) -> Result<usize> {
        usize::try_from(
            u64::from(self.geometry.width)
                .checked_mul(u64::from(self.geometry.height))
                .and_then(|n| n.checked_mul(4))
                .context("decoded frame bytes overflow")?,
        )
        .map_err(Into::into)
    }
    fn skip(&mut self) -> Result<()> {
        let mut left = self.frame_bytes()?;
        let mut scratch = [0u8; 16 << 10];
        while left > 0 {
            let n = left.min(scratch.len());
            self.stdout.read_exact(&mut scratch[..n])?;
            left -= n;
        }
        self.raw_next += 1;
        Ok(())
    }
    pub fn read(&mut self, index: usize) -> Result<ManagedRgba8Image> {
        ensure!(
            index >= self.next && index < self.frames,
            "video decoder frame order or extent differs from plan"
        );
        let raw_index = if let Some(span) = self.span {
            usize::try_from(span.relative_source_frame(u32::try_from(index)?)?)?
        } else {
            index
        };
        self.next = index + 1;
        if raw_index < self.raw_next {
            return self.cached.clone().context("missing repeated source frame");
        }
        self.cached = None;
        while self.raw_next < raw_index {
            self.skip()?;
        }
        let mut pixels = self
            .host
            .allocate_zeroed(HostMemoryClass::InputPreprocess, self.frame_bytes()?)?;
        self.stdout
            .read_exact(pixels.as_mut())
            .context("truncated decoded video frame")?;
        self.raw_next += 1;
        let image = ManagedRgba8Image::from_rgba8(
            self.host,
            pixels.freeze(),
            self.geometry.width,
            self.geometry.height,
            self.image,
        )?;
        if self.span.is_some_and(VideoSourceSpan::needs_repeat) {
            self.cached = Some(image.clone());
        }
        Ok(image)
    }
    fn finish(&mut self) -> Result<()> {
        while self.raw_next < self.raw_frames {
            self.skip()?;
        }
        let mut byte = [0];
        ensure!(
            self.stdout.read(&mut byte)? == 0,
            "codec emitted pixels beyond declared frame geometry"
        );
        Ok(())
    }
}
#[derive(Deserialize)]
struct Metadata {
    streams: Vec<Stream>,
}
#[derive(Deserialize)]
struct Stream {
    codec_type: String,
    width: Option<u32>,
    height: Option<u32>,
    avg_frame_rate: Option<String>,
    r_frame_rate: Option<String>,
    nb_read_frames: Option<String>,
    nb_frames: Option<String>,
    start_pts: Option<i64>,
    time_base: Option<String>,
    sample_rate: Option<String>,
    channels: Option<u32>,
    #[serde(default)]
    side_data_list: Vec<SideData>,
}
#[derive(Clone, Copy)]
struct StreamTimestamp {
    ticks: i64,
    numerator: u32,
    denominator: u32,
}
impl Stream {
    fn origin(&self) -> Option<StreamTimestamp> {
        let (numerator, denominator) = rate(self.time_base.as_deref()?)?;
        Some(StreamTimestamp {
            ticks: self.start_pts?,
            numerator,
            denominator,
        })
    }
}
#[derive(Deserialize)]
struct SideData {
    rotation: Option<f64>,
}
fn rate(value: &str) -> Option<(u32, u32)> {
    let (n, d) = value.split_once('/')?;
    let (n, d) = (n.parse::<u32>().ok()?, d.parse::<u32>().ok()?);
    (n > 0 && d > 0).then_some((n, d))
}

#[cfg(test)]
mod tests;
