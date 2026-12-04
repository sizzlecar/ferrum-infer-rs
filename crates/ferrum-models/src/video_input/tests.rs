use super::*;
use std::{io::Write, process::Command, sync::atomic::Ordering, time::Instant};

mod decoder_capacity;

fn tool(name: &str) -> PathBuf {
    // Tool discovery selects the test host's installed codec, never a machine
    // identity or a hidden product path. Production always requires paths.
    let output = Command::new("which").arg(name).output().unwrap();
    assert!(output.status.success(), "requires installed {name}");
    PathBuf::from(String::from_utf8(output.stdout).unwrap().trim())
}
fn config(directory: &std::path::Path) -> VideoInputCodecConfig {
    test_config(directory, tool("ffmpeg"), tool("ffprobe"))
}
fn test_config(
    directory: &std::path::Path,
    ffmpeg: PathBuf,
    ffprobe: PathBuf,
) -> VideoInputCodecConfig {
    VideoInputCodecConfig {
        ffmpeg,
        ffprobe,
        staging_directory: directory.join("staging"),
        threads: 1,
        timeout: Duration::from_secs(10),
        maximum_duration: Duration::from_secs(2),
        maximum_source_duration: Duration::from_secs(30),
        maximum_encoded_bytes: 1 << 20,
        maximum_metadata_bytes: 64 << 10,
        maximum_stderr_bytes: 8192,
        maximum_source_frames: 24,
        image: ImageInputLimits::new(1 << 20, 1 << 20, 256, 256, 256 * 256).unwrap(),
    }
}
fn account(bytes: usize) -> HostMemoryAccount {
    HostMemoryAccount::new(
        HostMemoryLimits::new(
            bytes,
            HostMemoryClassLimits {
                input_preprocess_bytes: bytes,
                output_bytes: bytes,
                weight_backing_bytes: 0,
                transfer_staging_bytes: 0,
            },
        )
        .unwrap(),
    )
}
fn compare_prefetched_soundtrack(plan: &VideoContainerPlan, rate: u32, host: &HostMemoryAccount) {
    let range = plan.source_span().unwrap().sample_range(rate).unwrap();
    let samples = usize::try_from(range.end - range.start).unwrap();
    let cancelled = AtomicBool::new(false);
    let baseline = host.usage().unwrap().committed_bytes();
    {
        let _codec = plan.codec.0.gate.lock();
        assert!(matches!(
            plan.prefetch_interleaved_audio(rate, samples, host, &cancelled, &cancelled)
                .unwrap(),
            AudioPrefetch::CodecBusy
        ));
    }
    {
        let pressure = host
            .reserve(
                HostMemoryClass::Output,
                host.limits().total_bytes() - baseline,
            )
            .unwrap();
        assert!(matches!(
            plan.prefetch_interleaved_audio(rate, samples, host, &cancelled, &cancelled)
                .unwrap(),
            AudioPrefetch::HostPressure
        ));
        drop(pressure);
    }
    assert_eq!(host.usage().unwrap().committed_bytes(), baseline);
    let serial = plan
        .prepare_interleaved_audio(rate, samples, host, &cancelled)
        .unwrap();
    let AudioPrefetch::Ready(ready) = plan
        .prefetch_interleaved_audio(rate, samples, host, &cancelled, &cancelled)
        .unwrap()
    else {
        panic!("available Host and codec")
    };
    let pcm = ready.claim().unwrap().unwrap();
    assert_eq!(pcm.class(), HostMemoryClass::Output);
    assert_eq!(serial.bytes(), pcm.as_ref());
}

#[test]
fn opportunistic_audio_yields_the_busy_codec_before_staging() {
    let dir = tempfile::tempdir().unwrap();
    let tool = std::env::current_exe().unwrap();
    let codec = VideoInputCodec::new(test_config(dir.path(), tool.clone(), tool.clone())).unwrap();
    let host = account(16);
    let encoded = host
        .allocate_zeroed(HostMemoryClass::InputPreprocess, 1)
        .unwrap()
        .freeze();
    let _held = codec.0.gate.lock();
    let error = process::run(
        &codec,
        &tool,
        &encoded,
        Vec::new(),
        true,
        process::CodecControl::Opportunistic(&|| false),
        |_| Ok(()),
    )
    .unwrap_err();
    assert!(error.is::<process::CodecBusy>());
    assert_eq!(
        std::fs::read_dir(&codec.config().staging_directory)
            .unwrap()
            .count(),
        0
    );
}

fn fixture(
    config: &VideoInputCodecConfig,
    directory: &std::path::Path,
    host: &HostMemoryAccount,
) -> ManagedHostBytes {
    fixture_sized(config, directory, host, 32, 32)
}
fn fixture_sized(
    config: &VideoInputCodecConfig,
    directory: &std::path::Path,
    host: &HostMemoryAccount,
    width: u8,
    height: u8,
) -> ManagedHostBytes {
    let raw = directory.join("frames.rgba");
    let video = directory.join("source.mkv");
    let mut file = std::fs::File::create(&raw).unwrap();
    for frame in 0..6u8 {
        for y in 0..height {
            for x in 0..width {
                file.write_all(&[frame * 20, x.wrapping_mul(7), y.wrapping_mul(7), 255])
                    .unwrap();
            }
        }
    }
    drop(file);
    let status = Command::new(&config.ffmpeg)
        .args([
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgba",
            "-video_size",
            &format!("{width}x{height}"),
            "-framerate",
            "12",
            "-i",
        ])
        .arg(&raw)
        .args([
            "-frames:v",
            "6",
            "-c:v",
            "ffv1",
            "-pix_fmt",
            "bgra",
            "-threads",
            "1",
        ])
        .arg(&video)
        .status()
        .unwrap();
    assert!(status.success());
    let bytes = std::fs::read(video).unwrap();
    let mut admitted = host
        .allocate_zeroed(HostMemoryClass::InputPreprocess, bytes.len())
        .unwrap();
    admitted.as_mut().copy_from_slice(&bytes);
    admitted.freeze()
}

#[test]
#[ignore = "requires installed ffmpeg/ffprobe with lossless FFV1"]
fn real_codec_rejects_playlists_that_read_another_local_media_file() {
    let directory = tempfile::tempdir().unwrap();
    let mut config = config(directory.path());
    config.staging_directory = directory.path().to_owned();
    let host = account(1 << 20);
    drop(fixture(&config, directory.path(), &host));
    let playlist = b"ffconcat version 1.0\nfile 'source.mkv'\n";
    let path = directory.path().join("playlist.ffconcat");
    std::fs::write(&path, playlist).unwrap();
    // Establish that this fixture really opens the neighboring video without
    // the product's container boundary, rather than failing as malformed data.
    let unrestricted = Command::new(&config.ffprobe)
        .args([
            "-v",
            "error",
            "-count_frames",
            "-show_entries",
            "stream=width,height,nb_read_frames",
            "-of",
            "json",
        ])
        .arg(&path)
        .output()
        .unwrap();
    assert!(unrestricted.status.success());
    let metadata: serde_json::Value = serde_json::from_slice(&unrestricted.stdout).unwrap();
    assert_eq!(metadata["streams"][0]["width"], 32);
    assert_eq!(metadata["streams"][0]["height"], 32);
    assert_eq!(metadata["streams"][0]["nb_read_frames"], "6");
    let retained_files = || {
        let mut paths = std::fs::read_dir(directory.path())
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect::<Vec<_>>();
        paths.sort();
        paths
    };
    let before = retained_files();
    let mut encoded = host
        .allocate_zeroed(HostMemoryClass::InputPreprocess, playlist.len())
        .unwrap();
    encoded.as_mut().copy_from_slice(playlist);
    let codec = VideoInputCodec::new(config).unwrap();
    assert!(codec
        .inspect(encoded.freeze(), &AtomicBool::new(false))
        .is_err());
    assert_eq!(retained_files(), before);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[test]
#[ignore = "requires installed ffprobe"]
fn real_codec_rejects_reference_playlists_without_opening_network_sources() {
    use std::net::TcpListener;
    let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).unwrap();
    listener.set_nonblocking(true).unwrap();
    let playlist = format!(
        "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:1\n#EXT-X-MEDIA-SEQUENCE:0\n#EXTINF:1.0,\nhttp://{}/segment.ts\n#EXT-X-ENDLIST\n",
        listener.local_addr().unwrap()
    );
    let directory = tempfile::tempdir().unwrap();
    let mut config = config(directory.path());
    config.timeout = Duration::from_secs(1);
    let host = account(1 << 20);
    let mut encoded = host
        .allocate_zeroed(HostMemoryClass::InputPreprocess, playlist.len())
        .unwrap();
    encoded.as_mut().copy_from_slice(playlist.as_bytes());
    let encoded = encoded.freeze();
    let baseline = host.usage().unwrap().committed_bytes();
    let codec = VideoInputCodec::new(config.clone()).unwrap();
    assert!(codec
        .inspect(encoded.clone(), &AtomicBool::new(false))
        .is_err());
    assert!(
        matches!(listener.accept(), Err(e) if e.kind() == std::io::ErrorKind::WouldBlock),
        "an uploaded video container must not initiate an external media fetch"
    );
    assert_eq!(host.usage().unwrap().committed_bytes(), baseline);
    assert_eq!(
        std::fs::read_dir(&config.staging_directory)
            .unwrap()
            .count(),
        0
    );
    drop(encoded);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[test]
#[ignore = "requires installed ffmpeg/ffprobe with lossless FFV1"]
fn real_codec_probes_and_streams_selected_lossless_frames_with_original_host_ownership() {
    let directory = tempfile::tempdir().unwrap();
    let config = config(directory.path());
    let host = account(1 << 20);
    let encoded = fixture(&config, directory.path(), &host);
    let baseline = host.usage().unwrap().committed_bytes();
    let codec = VideoInputCodec::new(config.clone()).unwrap();
    let cancelled = AtomicBool::new(false);
    let plan = codec.inspect(encoded.clone(), &cancelled).unwrap();
    let g = plan.geometry();
    assert_eq!(
        (
            g.width,
            g.height,
            g.frames,
            g.frame_rate_numerator,
            g.frame_rate_denominator
        ),
        (32, 32, 6, 12, 1)
    );
    assert!(plan.audio().is_none());
    let output = plan
        .with_frames(6, &host, &cancelled, |reader| {
            Ok([reader.read(0)?, reader.read(5)?])
        })
        .unwrap();
    for (frame, image) in [0u8, 5].into_iter().zip(&output) {
        assert!(host.owns(image.bytes()));
        for (i, pixel) in image.bytes().bytes().chunks_exact(4).enumerate() {
            assert_eq!(
                pixel,
                [frame * 20, (i % 32) as u8 * 7, (i / 32) as u8 * 7, 255]
            );
        }
    }
    assert_eq!(
        std::fs::read_dir(&config.staging_directory)
            .unwrap()
            .count(),
        0
    );
    drop(output);
    assert_eq!(host.usage().unwrap().committed_bytes(), baseline);
    // A real admission refusal remains recognizable after the child is killed
    // and reaped; the wrapper must not replace it with a generic codec error.
    let remaining = host.limits().class_bytes(HostMemoryClass::InputPreprocess)
        - host
            .usage()
            .unwrap()
            .class_committed_bytes(HostMemoryClass::InputPreprocess);
    let pressure = host
        .reserve(HostMemoryClass::InputPreprocess, remaining)
        .unwrap();
    let error = plan
        .with_frames(6, &host, &cancelled, |reader| reader.read(0))
        .unwrap_err();
    assert!(
        error.downcast_ref::<HostMemoryError>().is_some(),
        "{error:?}"
    );
    assert_eq!(
        std::fs::read_dir(&config.staging_directory)
            .unwrap()
            .count(),
        0
    );
    drop(pressure);
    let retried = plan
        .with_frames(1, &host, &cancelled, |reader| reader.read(0))
        .unwrap();
    drop((retried, plan, encoded));
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[test]
#[ignore = "requires installed ffmpeg/ffprobe with FFV1 and PCM"]
fn real_soundtrack_preserves_pcm_channels_resamples_mono_and_retains_full_backing() {
    for (rate, channels) in [(32000u32, 2usize), (48000, 1)] {
        let directory = tempfile::tempdir().unwrap();
        let config = config(directory.path());
        let host = account(2 << 20);
        drop(fixture(&config, directory.path(), &host));
        let pcm = directory.path().join("audio.f32");
        let mut file = std::fs::File::create(&pcm).unwrap();
        for i in 0..rate / 10 {
            for c in 0..channels {
                let x = ((i % 127) as f32 - 63.) / 128. * if c == 0 { 1. } else { -0.5 };
                file.write_all(&x.to_le_bytes()).unwrap();
            }
        }
        drop(file);
        let path = directory.path().join("with_audio.mkv");
        let status = Command::new(&config.ffmpeg)
            .args(["-nostdin", "-v", "error", "-i"])
            .arg(directory.path().join("source.mkv"))
            .args([
                "-f",
                "f32le",
                "-ar",
                &rate.to_string(),
                "-ac",
                &channels.to_string(),
                "-i",
            ])
            .arg(&pcm)
            .args([
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "pcm_f32le",
            ])
            .arg(&path)
            .status()
            .unwrap();
        assert!(status.success());
        let raw = std::fs::read(path).unwrap();
        let mut encoded = host
            .allocate_zeroed(HostMemoryClass::InputPreprocess, raw.len())
            .unwrap();
        encoded.as_mut().copy_from_slice(&raw);
        let codec = VideoInputCodec::new(config).unwrap();
        let plan = codec
            .inspect(encoded.freeze(), &AtomicBool::new(false))
            .unwrap();
        let baseline = host.usage().unwrap().committed_bytes();
        let audio = plan
            .prepare_audio(32000, 6400, &host, &AtomicBool::new(false))
            .unwrap();
        assert_eq!(audio.tensor().dimensions(), [2, 1, 3200]);
        assert!(audio.bytes().backing_bytes() >= 6400 * 8);
        let values = audio
            .bytes()
            .bytes()
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>();
        for i in 0..3200 {
            assert!(values[i].is_finite());
            if channels == 2 {
                let expected = ((i % 127) as f32 - 63.) / 128.;
                assert_eq!(values[i], expected);
                assert_eq!(values[3200 + i], expected * -0.5);
            } else {
                assert_eq!(values[i], values[3200 + i]);
            }
        }
        let packed = plan
            .prepare_interleaved_audio(32000, 6400, &host, &AtomicBool::new(false))
            .unwrap();
        assert_eq!(packed.class(), HostMemoryClass::Output);
        assert_eq!(packed.len(), 3200 * 8);
        for (i, frame) in packed.bytes().chunks_exact(8).enumerate() {
            assert_eq!(frame[..4], values[i].to_le_bytes());
            assert_eq!(frame[4..], values[3200 + i].to_le_bytes());
        }
        drop((audio, packed));
        assert_eq!(host.usage().unwrap().committed_bytes(), baseline);
        let trimmed = plan
            .prepare_audio(32000, 1600, &host, &AtomicBool::new(false))
            .unwrap();
        assert_eq!(trimmed.tensor().dimensions(), [2, 1, 1600]);
        let segment = codec
            .inspect_segment_with_tail(
                plan.encoded.clone(),
                VideoSegmentRequest {
                    source_frame_offset: 0,
                    overlap_source_frames: 0,
                    output_fps: 24,
                    output_frames: 3,
                    trim_output_frames: 0,
                },
                VideoSegmentTail::HoldLast,
                &AtomicBool::new(false),
            )
            .unwrap();
        compare_prefetched_soundtrack(&segment, 32_000, &host);
        drop((trimmed, segment, plan));
        assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    }
}

#[test]
#[ignore = "requires installed ffmpeg/ffprobe with FFV1"]
fn foreground_reclaim_stops_a_running_opportunistic_codec_and_reaps_before_refund() {
    let directory = tempfile::tempdir().unwrap();
    let config = config(directory.path());
    let host = account(1 << 20);
    let encoded = fixture(&config, directory.path(), &host);
    let codec = VideoInputCodec::new(config.clone()).unwrap();
    let baseline = host.usage().unwrap().committed_bytes();
    let free = host.limits().total_bytes() - baseline;
    let slot = host
        .prepare_reclaimable_buffer::<HostMemoryError>(
            HostMemoryClass::Output,
            free,
            |_| Ok(()),
            |_| HostMemoryError::IncompatibleBacking,
        )
        .unwrap();
    let (started, child_started) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        let producer = scope.spawn(|| {
            process::run(
                &codec,
                &config.ffmpeg,
                &encoded,
                ["-vf", "loop=loop=-1:size=6:start=0", "-f", "null", "-"]
                    .into_iter()
                    .map(Into::into)
                    .collect(),
                true,
                process::CodecControl::Opportunistic(&|| slot.retained_bytes() == 0),
                |stdout| {
                    started.send(()).unwrap();
                    process::read_capped(stdout, 16)
                },
            )
        });
        child_started.recv_timeout(Duration::from_secs(3)).unwrap();
        let required = host
            .allocate_zeroed(HostMemoryClass::InputPreprocess, free)
            .unwrap();
        assert!(matches!(
            producer
                .join()
                .unwrap()
                .unwrap_err()
                .downcast_ref::<VideoInputInterruption>(),
            Some(VideoInputInterruption::Cancelled)
        ));
        assert!(codec.0.gate.try_lock().is_some());
        assert_eq!(
            std::fs::read_dir(&config.staging_directory)
                .unwrap()
                .count(),
            0
        );
        drop(required);
    });
    assert!(slot.claim().unwrap().is_none());
    assert_eq!(host.usage().unwrap().committed_bytes(), baseline);
}

#[test]
#[ignore = "requires installed ffmpeg/ffprobe"]
fn real_codec_deadline_and_cancel_reap_before_staging_or_source_credit_is_released() {
    let directory = tempfile::tempdir().unwrap();
    let config = config(directory.path());
    let host = account(1 << 20);
    let encoded = fixture(&config, directory.path(), &host);
    for cancel in [false, true] {
        let mut config = config.clone();
        if !cancel {
            config.timeout = Duration::from_millis(150);
        }
        let codec = VideoInputCodec::new(config.clone()).unwrap();
        let cancelled = AtomicBool::new(false);
        let started = Instant::now();
        let before = host.usage().unwrap().committed_bytes();
        let error = std::thread::scope(|scope| {
            if cancel {
                scope.spawn(|| {
                    std::thread::sleep(Duration::from_millis(150));
                    cancelled.store(true, Ordering::Release);
                });
            }
            process::run(
                &codec,
                &config.ffmpeg,
                &encoded,
                ["-vf", "loop=loop=-1:size=6:start=0", "-f", "null", "-"]
                    .into_iter()
                    .map(Into::into)
                    .collect(),
                true,
                &cancelled,
                |stdout| process::read_capped(stdout, 16),
            )
            .unwrap_err()
        });
        assert!(
            matches!(
                error.downcast_ref::<VideoInputInterruption>(),
                Some(VideoInputInterruption::Cancelled)
            ) == cancel,
            "{error:?}"
        );
        assert!(
            matches!(
                error.downcast_ref::<VideoInputInterruption>(),
                Some(VideoInputInterruption::Deadline)
            ) != cancel,
            "{error:?}"
        );
        assert!(started.elapsed() < Duration::from_secs(3));
        assert_eq!(host.usage().unwrap().committed_bytes(), before);
        assert_eq!(
            std::fs::read_dir(&config.staging_directory)
                .unwrap()
                .count(),
            0
        );
    }
    drop(encoded);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[test]
#[ignore = "requires installed ffmpeg/ffprobe with FFV1 and PCM"]
fn offset_segment_resamples_pixels_and_crops_the_same_pcm_clock() {
    let directory = tempfile::tempdir().unwrap();
    let config = config(directory.path());
    let host = account(2 << 20);
    drop(fixture(&config, directory.path(), &host));
    let joined = directory.path().join("driving.mkv");
    let status = Command::new(&config.ffmpeg)
        .args(["-nostdin", "-v", "error", "-i"])
        .arg(directory.path().join("source.mkv"))
        .args([
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=t:s=32000:d=0.5",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "pcm_f32le",
        ])
        .arg(&joined)
        .status()
        .unwrap();
    assert!(status.success());
    let raw = std::fs::read(joined).unwrap();
    let mut owned = host
        .allocate_zeroed(HostMemoryClass::InputPreprocess, raw.len())
        .unwrap();
    owned.as_mut().copy_from_slice(&raw);
    let encoded = owned.freeze();
    let codec = VideoInputCodec::new(config).unwrap();
    let cancelled = AtomicBool::new(false);
    let full = codec
        .inspect(encoded.clone(), &cancelled)
        .unwrap()
        .prepare_audio(32000, 16000, &host, &cancelled)
        .unwrap();
    let segment = VideoSegmentRequest {
        source_frame_offset: 3,
        overlap_source_frames: 1,
        output_fps: 18,
        output_frames: 3,
        trim_output_frames: 1,
    };
    let plan = codec.inspect_segment(encoded, segment, &cancelled).unwrap();
    let span = plan.source_span().unwrap();
    assert_eq!(span.effective_frames(), 1..3);
    let source_pixels = plan
        .with_frames(3, &host, &cancelled, |r| {
            Ok([
                r.read(0)?.bytes().bytes()[0],
                r.read(1)?.bytes().bytes()[0],
                r.read(2)?.bytes().bytes()[0],
            ])
        })
        .unwrap();
    assert_eq!(source_pixels, [40, 40, 60]);
    let samples = span.sample_range(32000).unwrap();
    assert_eq!(samples, 7112..10667);
    compare_prefetched_soundtrack(&plan, 32000, &host);
    let audio = plan
        .prepare_audio(
            32000,
            usize::try_from(samples.end - samples.start).unwrap(),
            &host,
            &cancelled,
        )
        .unwrap();
    assert_eq!(audio.tensor().dimensions(), [2, 1, 3555]);
    assert_eq!(
        &audio.bytes().bytes()[..3555 * 4],
        &full.bytes().bytes()[7112 * 4..10667 * 4]
    );
}

#[test]
fn ntsc_offset_uses_the_source_clock_beyond_the_short_clip_bound() {
    let d = tempfile::tempdir().unwrap();
    let mut config = test_config(
        d.path(),
        PathBuf::from("/ffmpeg"),
        PathBuf::from("/ffprobe"),
    );
    config.maximum_duration = Duration::from_secs(4);
    config.maximum_source_frames = 128;
    let segment = VideoSegmentRequest {
        source_frame_offset: 601,
        overlap_source_frames: 1,
        output_frames: 81,
        output_fps: 24,
        trim_output_frames: 0,
    };
    let span = VideoSourceSpan::new(segment, 30000, 1001, &config).unwrap();
    assert_eq!(span.sample_range(48000).unwrap(), 960960..1122960);
    assert_eq!(span.relative_source_frame(80).unwrap(), 99);
    config.maximum_source_duration = Duration::from_secs(20);
    assert!(VideoSourceSpan::new(segment, 30000, 1001, &config).is_err());
}

#[test]
#[ignore = "requires installed ffmpeg/ffprobe with H.264 and AAC"]
fn segmented_mp4_aligns_aac_edit_list_and_keeps_the_last_44100_hz_sample() {
    let directory = tempfile::tempdir().unwrap();
    let mut config = config(directory.path());
    config.maximum_duration = Duration::from_secs(6);
    config.maximum_source_frames = 150;
    let path = directory.path().join("offset.mp4");
    let status = Command::new(&config.ffmpeg)
        .args([
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=size=16x16:rate=24:duration=6",
            "-itsoffset",
            "0.040",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=1000:sample_rate=44100:duration=6",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            "-c:a",
            "aac",
        ])
        .arg(&path)
        .status()
        .unwrap();
    assert!(status.success());
    let host = account(4 << 20);
    let bytes = std::fs::read(path).unwrap();
    let mut source = host
        .allocate_zeroed(HostMemoryClass::InputPreprocess, bytes.len())
        .unwrap();
    source.as_mut().copy_from_slice(&bytes);
    let codec = VideoInputCodec::new(config).unwrap();
    let cancelled = AtomicBool::new(false);
    let segment = VideoSegmentRequest {
        source_frame_offset: 0,
        overlap_source_frames: 0,
        output_frames: 121,
        output_fps: 24,
        trim_output_frames: 0,
    };
    let plan = codec
        .inspect_segment(source.freeze(), segment, &cancelled)
        .unwrap();
    let pcm = plan
        .prepare_audio(44100, 222338, &host, &cancelled)
        .unwrap();
    assert_eq!(pcm.tensor().dimensions(), [2, 1, 222338]);
    let peak = |r: std::ops::Range<usize>| {
        pcm.bytes().bytes()[r.start * 4..r.end * 4]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()).abs())
            .fold(0., f32::max)
    };
    assert!(peak(0..800) < 0.01);
    assert!(peak(4410..8820) > 0.05);
}

#[test]
#[ignore = "requires installed ffmpeg/ffprobe with FFV1 and PCM"]
fn driving_tail_holds_last_rgb_and_preserves_sound_only_during_source_interval() {
    let directory = tempfile::tempdir().unwrap();
    let config = config(directory.path());
    let host = account(2 << 20);
    drop(fixture(&config, directory.path(), &host));
    let with_audio = directory.path().join("short-driving.mkv");
    let result = Command::new(&config.ffmpeg)
        .args(["-nostdin", "-v", "error", "-i"])
        .arg(directory.path().join("source.mkv"))
        .args([
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=0.125:s=48000:d=0.5",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "pcm_f32le",
        ])
        .arg(&with_audio)
        .status()
        .unwrap();
    assert!(result.success());
    let input = std::fs::read(with_audio).unwrap();
    let mut bytes = host
        .allocate_zeroed(HostMemoryClass::InputPreprocess, input.len())
        .unwrap();
    bytes.as_mut().copy_from_slice(&input);
    let plan = VideoInputCodec::new(config)
        .unwrap()
        .inspect_segment_with_tail(
            bytes.freeze(),
            VideoSegmentRequest {
                source_frame_offset: 4,
                overlap_source_frames: 0,
                output_fps: 12,
                output_frames: 5,
                trim_output_frames: 0,
            },
            VideoSegmentTail::HoldLast,
            &AtomicBool::new(false),
        )
        .unwrap();
    plan.with_frames(5, &host, &AtomicBool::new(false), |r| {
        for (i, red) in [80, 100, 100, 100, 100].into_iter().enumerate() {
            assert_eq!(r.read(i)?.bytes().bytes()[0], red);
        }
        Ok(())
    })
    .unwrap();
    compare_prefetched_soundtrack(&plan, 48_000, &host);
    let sound = plan
        .prepare_audio(48000, 20000, &host, &AtomicBool::new(false))
        .unwrap();
    let value =
        |i: usize| f32::from_le_bytes(sound.bytes().bytes()[4 * i..4 * i + 4].try_into().unwrap());
    for offset in [0, 20000] {
        assert_eq!(value(offset + 100), 0.125);
        assert_eq!(value(offset + 12000), 0.);
        assert_eq!(value(offset + 19999), 0.);
    }
}

#[test]
fn source_precision_preserves_declared_chroma_positions_and_float_edge_padding() {
    let g = VideoInputGeometry {
        width: 65,
        height: 51,
        frames: 1,
        frame_rate_numerator: 24,
        frame_rate_denominator: 1,
    };
    let left = FrameFormat::source_precision(Some("yuv420p"), Some("left"))
        .conversion(g)
        .unwrap();
    let center = FrameFormat::source_precision(Some("yuv420p"), Some("center"))
        .conversion(g)
        .unwrap();
    assert!(left.contains("in_h_chr_pos=0:in_v_chr_pos=128"));
    assert!(center.contains("in_h_chr_pos=128:in_v_chr_pos=128"));
    assert!(left.contains("fillborders=left=0:right=31:top=0:bottom=13:mode=smear"));
    assert!(left.ends_with("format=gbrpf32le,crop=65:51:0:0"));
    assert_eq!(
        FrameFormat::source_precision(Some("yuvj420p"), None),
        FrameFormat::Rgba8
    );
}
