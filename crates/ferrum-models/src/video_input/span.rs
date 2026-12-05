use super::*;
use std::ops::Range;

/// Source offset and overlap are measured in driving-video frames. Trimming
/// is measured on the output clock, as it is applied after motion conditioning.
#[derive(Clone, Copy, Debug)]
pub struct VideoSegmentRequest {
    pub source_frame_offset: u64,
    pub overlap_source_frames: u32,
    pub output_fps: u32,
    pub output_frames: u32,
    pub trim_output_frames: u32,
}

/// A half-open interval with a single integer time base for pixels and PCM.
#[derive(Clone, Copy, Debug)]
pub struct VideoSourceSpan {
    first_source_frame: u64,
    source_n: u32,
    source_d: u32,
    request: VideoSegmentRequest,
}
impl VideoSourceSpan {
    pub(super) fn new(
        request: VideoSegmentRequest,
        n: u32,
        d: u32,
        config: &VideoInputCodecConfig,
    ) -> Result<Self> {
        ensure!(
            n > 0
                && d > 0
                && request.output_fps > 0
                && request.trim_output_frames < request.output_frames,
            "invalid video segment rates or output extent"
        );
        let span = Self {
            first_source_frame: request
                .source_frame_offset
                .saturating_sub(u64::from(request.overlap_source_frames)),
            source_n: n,
            source_d: d,
            request,
        };
        let frames = u128::from(request.output_frames);
        ensure!(
            frames * 1_000_000_000
                <= config
                    .maximum_duration
                    .as_nanos()
                    .saturating_mul(u128::from(request.output_fps))
                && span.tick_at(request.output_frames, 1_000_000_000)?
                    <= config.maximum_source_duration.as_nanos(),
            "video segment exceeds configured duration or source position"
        );
        ensure!(
            span.relative_source_frame(request.output_frames - 1)?
                < config.maximum_source_frames as u64,
            "video segment exceeds source frame capacity"
        );
        Ok(span)
    }

    fn tick_at(self, output_index: u32, clock_rate: u32) -> Result<u128> {
        let source = u128::from(self.first_source_frame) * u128::from(self.source_d);
        let output_rate = u128::from(self.request.output_fps);
        let source_rate = u128::from(self.source_n);
        let numerator = source
            .checked_mul(output_rate)
            .and_then(|x| x.checked_add(u128::from(output_index) * source_rate))
            .and_then(|x| x.checked_mul(u128::from(clock_rate)))
            .context("video segment time overflow")?;
        Ok(numerator.div_ceil(source_rate * output_rate))
    }

    pub fn sample_range(self, sample_rate: u32) -> Result<Range<u64>> {
        ensure!(sample_rate > 0, "zero soundtrack sample rate");
        Ok(
            u64::try_from(self.tick_at(self.request.trim_output_frames, sample_rate)?)?
                ..u64::try_from(self.tick_at(self.request.output_frames, sample_rate)?)?,
        )
    }

    pub fn effective_frames(self) -> Range<u32> {
        self.request.trim_output_frames..self.request.output_frames
    }

    pub(super) fn source_rate(self) -> (u32, u32) {
        (self.source_n, self.source_d)
    }

    pub(super) fn first_source_frame(self) -> u64 {
        self.first_source_frame
    }

    pub(super) fn relative_source_frame(self, output_index: u32) -> Result<u64> {
        ensure!(
            output_index < self.request.output_frames,
            "video frame is outside planned segment"
        );
        // The most recent source frame at the requested output timestamp.
        Ok(u64::try_from(
            u128::from(output_index) * u128::from(self.source_n)
                / (u128::from(self.request.output_fps) * u128::from(self.source_d)),
        )?)
    }

    pub(super) fn needs_repeat(self) -> bool {
        u64::from(self.request.output_fps) * u64::from(self.source_d) > u64::from(self.source_n)
    }
}
