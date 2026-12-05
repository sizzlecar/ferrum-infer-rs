use super::*;

#[derive(Clone, Copy)]
enum StereoLayout {
    Planar,
    Interleaved,
}

/// Result of preparing a passthrough soundtrack while another stage runs.
pub enum AudioPrefetch {
    Ready(ReclaimableHostBuffer),
    HostPressure,
    CodecBusy,
}

impl VideoContainerPlan {
    /// libavcodec float PCM, source mono duplication, and explicit libswresample
    /// rate conversion. Same-rate PCM is unchanged. Rate conversion is a codec
    /// profile, not a claim of bitwise equivalence to torchaudio's sinc filter.
    pub const AUDIO_PROFILE: &'static str = "ffmpeg.f32_pcm.swr32_phase10_cutoff097.mono_repeat.v1";

    /// One maximum-length planar backing is compacted in place after EOF. A
    /// shorter stream retains its original physical credit through the view.
    pub fn prepare_audio(
        &self,
        sample_rate: u32,
        maximum_samples: usize,
        host: &HostMemoryAccount,
        cancelled: &AtomicBool,
    ) -> Result<ManagedHostTensor> {
        let pcm = self.decode_stereo(
            sample_rate,
            maximum_samples,
            host,
            cancelled,
            StereoLayout::Planar,
        )?;
        let spec = ResolvedTensorSpec::new(
            vec![2, 1, (pcm.len() / 8) as u64],
            ElementType::F32,
            ResolvedTensorLayout::Contiguous,
        )?;
        Ok(ManagedHostTensor::new(
            ProgramValueId::new("value.audio.reference.waveform")?,
            spec,
            pcm,
        )?)
    }

    /// Produce the stereo F32LE frames consumed by the MP4 encoder, directly
    /// in its Output-class allocation. Mono sources repeat on both channels.
    pub fn prepare_interleaved_audio(
        &self,
        sample_rate: u32,
        maximum_samples: usize,
        host: &HostMemoryAccount,
        cancelled: &AtomicBool,
    ) -> Result<ManagedHostBytes> {
        self.decode_stereo(
            sample_rate,
            maximum_samples,
            host,
            cancelled,
            StereoLayout::Interleaved,
        )
    }

    /// Start bounded, revocable PCM preparation for a previously inspected segment.
    /// Ordinary Host allocations can withdraw the only PCM backing at any point.
    pub fn prefetch_interleaved_audio(
        &self,
        sample_rate: u32,
        maximum_samples: usize,
        host: &HostMemoryAccount,
        cancelled: &AtomicBool,
        abandoned: &AtomicBool,
    ) -> Result<AudioPrefetch> {
        use std::sync::atomic::Ordering;
        if cancelled.load(Ordering::Acquire) || abandoned.load(Ordering::Acquire) {
            return Err(VideoInputInterruption::Cancelled.into());
        }
        ensure!(
            self.span.is_some(),
            "prefetched soundtrack requires a planned segment"
        );
        let plan = self.stereo_decode_plan(sample_rate, maximum_samples, host)?;
        let slot = match host.prepare_reclaimable_buffer::<HostMemoryError>(
            HostMemoryClass::Output,
            plan.bytes()?,
            |_| Ok(()),
            |_| HostMemoryError::IncompatibleBacking,
        ) {
            Ok(slot) => slot,
            Err(e) if e.is_temporary_capacity() => return Ok(AudioPrefetch::HostPressure),
            Err(e) => return Err(e.into()),
        };
        let stop = || {
            cancelled.load(Ordering::Acquire)
                || abandoned.load(Ordering::Acquire)
                || slot.retained_bytes() == 0
        };
        let mut chunk = [0u8; 8 << 10];
        let mut used = 0;
        let mut offset = 0;
        let result = plan.run(
            self,
            process::CodecControl::Opportunistic(&stop),
            |_, frame| {
                chunk[used..used + 8].copy_from_slice(&frame);
                used += 8;
                if used == chunk.len() {
                    if !slot.write_at(offset, &chunk)? {
                        return Err(VideoInputInterruption::Cancelled.into());
                    }
                    offset += used;
                    used = 0;
                }
                Ok(())
            },
        );
        if cancelled.load(Ordering::Acquire) || abandoned.load(Ordering::Acquire) {
            return Err(VideoInputInterruption::Cancelled.into());
        }
        if slot.retained_bytes() == 0 {
            return Ok(AudioPrefetch::HostPressure);
        }
        if result
            .as_ref()
            .is_err_and(|error| error.is::<process::CodecBusy>())
        {
            return Ok(AudioPrefetch::CodecBusy);
        }
        result?;
        Ok(if slot.write_at(offset, &chunk[..used])? {
            AudioPrefetch::Ready(slot)
        } else {
            AudioPrefetch::HostPressure
        })
    }

    fn decode_stereo(
        &self,
        sample_rate: u32,
        maximum_samples: usize,
        host: &HostMemoryAccount,
        cancelled: &AtomicBool,
        layout: StereoLayout,
    ) -> Result<ManagedHostBytes> {
        let plan = self.stereo_decode_plan(sample_rate, maximum_samples, host)?;
        let maximum_samples = plan.maximum_samples;
        let class = match layout {
            StereoLayout::Planar => HostMemoryClass::InputPreprocess,
            StereoLayout::Interleaved => HostMemoryClass::Output,
        };
        let mut output = host.allocate_zeroed(class, plan.bytes()?)?;
        let samples = plan.run(self, cancelled.into(), |i, frame| {
            match layout {
                StereoLayout::Interleaved => {
                    output.as_mut()[i * 8..i * 8 + 8].copy_from_slice(&frame)
                }
                StereoLayout::Planar => {
                    let right = (maximum_samples + i) * 4;
                    output.as_mut()[i * 4..i * 4 + 4].copy_from_slice(&frame[..4]);
                    output.as_mut()[right..right + 4].copy_from_slice(&frame[4..]);
                }
            }
            Ok(())
        })?;
        if matches!(layout, StereoLayout::Planar) && samples != maximum_samples {
            output.as_mut().copy_within(
                maximum_samples * 4..(maximum_samples + samples) * 4,
                samples * 4,
            );
        }
        Ok(output.freeze().slice(0..samples * 8)?)
    }

    fn stereo_decode_plan(
        &self,
        sample_rate: u32,
        maximum_samples: usize,
        host: &HostMemoryAccount,
    ) -> Result<StereoDecodePlan> {
        let source = self.audio.context("reference video has no soundtrack")?;
        ensure!(
            host.owns(&self.encoded)
                && (1..=2).contains(&source.channels)
                && sample_rate > 0
                && sample_rate <= 384000
                && maximum_samples > 0,
            "soundtrack requires admitted mono/stereo input and positive bounded sample rate"
        );
        let interval = self.span.map(|s| s.sample_range(sample_rate)).transpose()?;
        let (start, end) = if let Some(interval) = interval {
            ensure!(
                interval.end > interval.start
                    && interval.end - interval.start <= u64::try_from(maximum_samples)?,
                "planned soundtrack exceeds admitted sample extent"
            );
            (interval.start, interval.end)
        } else {
            (0, u64::try_from(maximum_samples)?)
        };
        let maximum_samples = usize::try_from(end - start)?;
        let duration = maximum_samples as f64 / f64::from(sample_rate);
        ensure!(
            self.span.is_some() || duration <= self.codec.config().maximum_duration.as_secs_f64(),
            "soundtrack duration exceeds codec bound"
        );
        let resample = format!("aresample={sample_rate}:resampler=swr:filter_size=32:phase_shift=10:linear_interp=1:cutoff=0.97");
        let mut args: Vec<OsString> = Vec::new();
        let filter = if let Some(span) = self.span {
            let video = self
                .video_origin
                .context("missing driving video timestamp origin")?;
            let audio = self
                .audio_origin
                .context("missing soundtrack timestamp origin")?;
            let audio_ticks = i128::from(audio.ticks)
                * i128::from(audio.numerator)
                * i128::from(video.denominator);
            let video_ticks = i128::from(video.ticks)
                * i128::from(video.numerator)
                * i128::from(audio.denominator);
            let delta = audio_ticks.abs_diff(video_ticks);
            let (fps_n, fps_d) = span.source_rate();
            let tolerance =
                u128::from(video.denominator) * u128::from(audio.denominator) * u128::from(fps_d)
                    / u128::from(fps_n);
            ensure!(
                delta <= tolerance,
                "soundtrack and video start more than one source frame apart"
            );
            // Keep demux timestamps, including edit lists and decoded AAC skip
            // samples. Align PCM zero to the first video PTS before cropping.
            args.push("-copyts".into());
            let pad = if self.tail == VideoSegmentTail::HoldLast {
                format!(",apad=whole_len={end}")
            } else {
                String::new()
            };
            format!("asetpts=PTS-({}*{}/{})/TB,{resample}:first_pts=0{pad},atrim=start_sample={start}:end_sample={end},asetpts=PTS-STARTPTS",video.ticks,video.numerator,video.denominator)
        } else {
            args.extend(["-t".into(), duration.to_string().into()]);
            format!("{resample},atrim=end_sample={end}")
        };
        args.extend([
            "-map".into(),
            "0:a:0".into(),
            "-vn".into(),
            "-sn".into(),
            "-dn".into(),
            "-af".into(),
            filter.into(),
            "-c:a".into(),
            "pcm_f32le".into(),
            "-f".into(),
            "f32le".into(),
            "pipe:1".into(),
        ]);
        Ok(StereoDecodePlan {
            args,
            maximum_samples,
            channels: source.channels as usize,
        })
    }
}

struct StereoDecodePlan {
    args: Vec<OsString>,
    maximum_samples: usize,
    channels: usize,
}
impl StereoDecodePlan {
    fn bytes(&self) -> Result<usize> {
        self.maximum_samples
            .checked_mul(8)
            .context("soundtrack backing overflow")
    }

    fn run(
        self,
        source: &VideoContainerPlan,
        control: process::CodecControl<'_>,
        mut consume: impl FnMut(usize, [u8; 8]) -> Result<()>,
    ) -> Result<usize> {
        process::run(
            &source.codec,
            &source.codec.config().ffmpeg,
            &source.encoded,
            self.args,
            true,
            control,
            |stdout| {
                let mut stdout = std::io::BufReader::with_capacity(16 << 10, stdout);
                let mut sample = [0u8; 8];
                let mut count = 0;
                loop {
                    if stdout.read(&mut sample[..1])? == 0 {
                        break;
                    }
                    stdout
                        .read_exact(&mut sample[1..self.channels * 4])
                        .context("partial soundtrack sample")?;
                    ensure!(
                        count < self.maximum_samples,
                        "soundtrack exceeded admitted sample extent"
                    );
                    if self.channels == 1 {
                        sample.copy_within(..4, 4);
                    }
                    for channel in sample.chunks_exact(4) {
                        ensure!(
                            f32::from_le_bytes(channel.try_into()?).is_finite(),
                            "soundtrack contains a nonfinite sample"
                        );
                    }
                    consume(count, sample)?;
                    count += 1;
                }
                ensure!(count > 0, "soundtrack contains no samples");
                ensure!(
                    source.span.is_none() || count == self.maximum_samples,
                    "decoded soundtrack differs from planned sample extent"
                );
                Ok(count)
            },
        )
    }
}
