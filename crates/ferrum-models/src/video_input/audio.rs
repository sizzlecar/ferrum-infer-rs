use super::*;

#[derive(Clone, Copy)]
enum StereoLayout {
    Planar,
    Interleaved,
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

    fn decode_stereo(
        &self,
        sample_rate: u32,
        maximum_samples: usize,
        host: &HostMemoryAccount,
        cancelled: &AtomicBool,
        layout: StereoLayout,
    ) -> Result<ManagedHostBytes> {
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
        let bytes = maximum_samples
            .checked_mul(8)
            .context("soundtrack backing overflow")?;
        let (class, channel_stride, frame_stride) = match layout {
            StereoLayout::Planar => (HostMemoryClass::InputPreprocess, maximum_samples, 1),
            StereoLayout::Interleaved => (HostMemoryClass::Output, 1, 2),
        };
        let mut output = host.allocate_zeroed(class, bytes)?;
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
        let samples = process::run(
            &self.codec,
            &self.codec.config().ffmpeg,
            &self.encoded,
            args,
            true,
            cancelled,
            |stdout| {
                let mut stdout = std::io::BufReader::with_capacity(16 << 10, stdout);
                let channels = source.channels as usize;
                let mut sample = [0u8; 8];
                let mut count = 0;
                loop {
                    if stdout.read(&mut sample[..1])? == 0 {
                        break;
                    }
                    stdout
                        .read_exact(&mut sample[1..channels * 4])
                        .context("partial soundtrack sample")?;
                    ensure!(
                        count < maximum_samples,
                        "soundtrack exceeded admitted sample extent"
                    );
                    for channel in 0..2 {
                        let at = (channel % channels) * 4;
                        let value = f32::from_le_bytes(sample[at..at + 4].try_into()?);
                        ensure!(value.is_finite(), "soundtrack contains a nonfinite sample");
                        let destination = (channel * channel_stride + count * frame_stride) * 4;
                        output.as_mut()[destination..destination + 4]
                            .copy_from_slice(&value.to_le_bytes());
                    }
                    count += 1;
                }
                ensure!(count > 0, "soundtrack contains no samples");
                ensure!(
                    self.span.is_none() || count == maximum_samples,
                    "soundtrack ends before the requested video segment"
                );
                Ok(count)
            },
        )?;
        if matches!(layout, StereoLayout::Planar) && samples != maximum_samples {
            output.as_mut().copy_within(
                maximum_samples * 4..(maximum_samples + samples) * 4,
                samples * 4,
            );
        }
        Ok(output.freeze().slice(0..samples * 8)?)
    }
}
