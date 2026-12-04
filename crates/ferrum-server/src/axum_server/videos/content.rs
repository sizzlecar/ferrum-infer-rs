use super::*;
use axum::{
    body::{Body, Bytes},
    http::header,
};
use ferrum_runtime::{HostMemoryAccount, HostMemoryClass, ManagedHostBuffer};
use futures::StreamExt;
use std::time::Duration;
use std::{
    io::{self, Read},
    sync::Mutex,
};
use tokio::{sync::OwnedSemaphorePermit, time::Instant};

struct Reader {
    reader: Box<dyn Read + Send>,
    // In-flight blocking reads keep this permit after Body cancellation.
    _permit: OwnedSemaphorePermit,
}
// The file and admission credit move together into each blocking read.
struct Download {
    idle: Option<(Reader, Option<ManagedHostBuffer>)>,
    last_progress: Instant,
    expired: bool,
}

#[derive(serde::Deserialize)]
pub(in crate::axum_server) struct ContentQuery {
    variant: Option<String>,
}

pub(in crate::axum_server) async fn get(
    State(state): State<AppState>,
    Path(id): Path<String>,
    axum::extract::Query(query): axum::extract::Query<ContentQuery>,
) -> Result<Response, ServerError> {
    if query
        .variant
        .as_deref()
        .is_some_and(|variant| variant != "video")
    {
        return Err(invalid("this video service provides the video variant"));
    }
    let videos = available(&state)?.clone();
    let Ok(id) = id.parse() else {
        return Ok(missing());
    };
    // Lookup can reclaim expired records and sync deletion tombstones. Keep
    // disk work off the async executor, and bound artifact owners before lookup.
    tokio::task::spawn_blocking(move || {
        let permit = videos.jobs.admit_reader(&videos.readers)?;
        let artifact = match videos.jobs.artifact(id) {
            None => return Ok(missing()),
            Some(Err(status)) => return Ok((StatusCode::CONFLICT, Json(status)).into_response()),
            Some(Ok(artifact)) => artifact,
        };
        response(
            Box::new(artifact.open().map_err(internal)?),
            artifact.encoded_bytes(),
            permit,
            videos.service.host_account().clone(),
            videos.config.read_buffer_bytes,
            videos.reader_shutdown.subscribe(),
            videos.config.upload_idle_timeout,
        )
    })
    .await
    .map_err(internal)?
}
fn response(
    source: Box<dyn Read + Send>,
    size: u64,
    permit: OwnedSemaphorePermit,
    host: HostMemoryAccount,
    chunk_bytes: usize,
    mut closing: tokio::sync::watch::Receiver<bool>,
    idle_timeout: Duration,
) -> Result<Response, ServerError> {
    let initial = host
        .allocate_zeroed(HostMemoryClass::Output, chunk_bytes)
        .map_err(capacity)?;
    let reader = Reader {
        reader: source,
        _permit: permit,
    };
    let download = Arc::new(Mutex::new(Download {
        idle: Some((reader, Some(initial))),
        last_progress: Instant::now(),
        expired: false,
    }));
    // A peer may never poll this Body again. The watcher owns no artifact or
    // permit and exits immediately on normal Body drop.
    let pending = Arc::downgrade(&download);
    let (body_lifetime, body_dropped) = tokio::sync::oneshot::channel::<()>();
    tokio::spawn(async move {
        let retire_stalled = async {
            if closing.wait_for(|value| *value).await.is_err() {
                return;
            }
            let mut since = Instant::now();
            loop {
                tokio::time::sleep_until(since + idle_timeout).await;
                let Some(pending) = pending.upgrade() else {
                    return;
                };
                let mut reader = pending.lock().unwrap();
                if reader.last_progress <= since {
                    reader.expired = true;
                    reader.idle.take();
                    return;
                }
                since = reader.last_progress;
            }
        };
        tokio::select! { _ = retire_stalled => {}, _ = body_dropped => {} }
    });
    let stream = async_stream::try_stream! {
        let _body_lifetime = body_lifetime;
        let mut remaining = size;
        while remaining > 0 {
            let held = download.lock().unwrap().idle.take();
            let (mut reader, buffer) = held.ok_or_else(stalled_download)?;
            let mut bytes = match buffer {
                Some(buffer) => buffer,
                None => host.allocate_zeroed(HostMemoryClass::Output, chunk_bytes).map_err(io::Error::other)?,
            };
            let (reader, bytes, count) = tokio::task::spawn_blocking(move || {
                let count = reader.reader.read(bytes.as_mut());
                (reader, bytes, count)
            }).await.map_err(io::Error::other)?;
            let count = count?;
            if count == 0 || count as u64 > remaining {
                Err(io::Error::new(io::ErrorKind::UnexpectedEof, "inconsistent video artifact length"))?;
            }
            remaining -= count as u64;
            let active = {
                let mut state = download.lock().unwrap();
                if !state.expired && remaining != 0 {
                    state.idle = Some((reader, None));
                }
                state.last_progress = Instant::now();
                !state.expired
            };
            if !active { Err(stalled_download())?; }
            let bytes = bytes.freeze().slice(0..count).map_err(io::Error::other)?;
            yield Bytes::from_owner(bytes);
        }
    };
    let body = Body::from_stream(stream.map(|result: Result<Bytes, io::Error>| result));
    Ok((
        [
            (header::CONTENT_TYPE, "video/mp4".to_owned()),
            (header::CONTENT_LENGTH, size.to_string()),
            (header::CACHE_CONTROL, "no-store".to_owned()),
        ],
        body,
    )
        .into_response())
}

fn stalled_download() -> io::Error {
    io::Error::new(
        io::ErrorKind::TimedOut,
        "video content download stalled during shutdown",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrum_output::{
        mp4::{
            AudioTrackSpec, H264AacFragmentedV1, H264SpeedPreset, Mp4Encoder, Mp4EncoderConfig,
            Mp4Spool, Mp4SpoolLimits, VideoAudioSpec,
        },
        OutputBudget,
    };

    #[tokio::test(start_paused = true)]
    async fn stopping_reclaims_an_unpolled_download_without_waiting_on_the_client() {
        let readers = Arc::new(tokio::sync::Semaphore::new(1));
        let host = super::super::tests::host();
        let (close, closing) = tokio::sync::watch::channel(false);
        let response = response(
            Box::new(io::Cursor::new(b"mp4")),
            3,
            readers.clone().try_acquire_owned().unwrap(),
            host.clone(),
            64,
            closing,
            Duration::from_secs(1),
        )
        .unwrap();
        assert_eq!(readers.available_permits(), 0);
        close.send_replace(true);
        let permit = tokio::time::timeout(Duration::from_secs(2), readers.acquire())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(host.usage().unwrap().allocated_bytes(), 0);
        assert!(axum::body::to_bytes(response.into_body(), 3).await.is_err());
        drop(permit);
    }

    #[tokio::test(start_paused = true)]
    async fn download_that_keeps_reading_finishes_after_admission_closes() {
        let host = super::super::tests::host();
        let readers = Arc::new(tokio::sync::Semaphore::new(1));
        let (close, closing) = tokio::sync::watch::channel(false);
        let idle_timeout = Duration::from_secs(5);
        let payload = b"complete video";
        let mut stream = response(
            Box::new(io::Cursor::new(payload)),
            payload.len() as u64,
            readers.clone().try_acquire_owned().unwrap(),
            host.clone(),
            2,
            closing,
            idle_timeout,
        )
        .unwrap()
        .into_body()
        .into_data_stream();
        let mut received = stream.next().await.unwrap().unwrap().to_vec();
        close.send_replace(true);
        tokio::task::yield_now().await;
        while received.len() < payload.len() {
            tokio::time::advance(Duration::from_secs(3)).await;
            let chunk = stream.next().await.unwrap().unwrap();
            received.extend_from_slice(&chunk);
        }
        assert!(stream.next().await.is_none());
        assert_eq!(received, payload);
        assert_eq!(readers.available_permits(), 1);
        assert_eq!(host.usage().unwrap().allocated_bytes(), 0);
    }

    #[tokio::test]
    #[ignore = "requires explicitly installed ffmpeg/libx264/AAC on PATH"]
    async fn real_mp4_body_drop_retires_file_but_retained_chunk_keeps_host_credit() {
        let ffmpeg = std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default())
            .map(|p| p.join("ffmpeg"))
            .find(|p| p.is_file())
            .expect("ffmpeg on PATH");
        let host = super::super::tests::host();
        let spec = VideoAudioSpec {
            width: 32,
            height: 24,
            frames: 4,
            fps_numerator: 24,
            fps_denominator: 1,
            audio: Some(AudioTrackSpec {
                sample_rate: 32000,
                sample_frames: 5400,
            }),
        };
        let rgb = host
            .allocate_zeroed(HostMemoryClass::Output, spec.rgb_bytes().unwrap())
            .unwrap()
            .freeze();
        let pcm = host
            .allocate_zeroed(HostMemoryClass::Output, spec.pcm_bytes().unwrap())
            .unwrap()
            .freeze();
        let spool = Mp4Spool::create(
            std::env::temp_dir().join(format!("ferrum-http-mp4-{}", uuid::Uuid::new_v4())),
            Mp4SpoolLimits {
                maximum_bytes: 2 << 20,
                maximum_files: 3,
            },
        )
        .unwrap();
        let output = OutputBudget::new(ferrum_types::OutputConfig {
            max_sessions: 1,
            ..Default::default()
        })
        .unwrap();
        let encoder = Mp4Encoder::new(
            Mp4EncoderConfig {
                ffmpeg,
                threads: 1,
                timeout: Duration::from_secs(10),
                maximum_encoded_bytes: 1 << 20,
                io_buffer_bytes: 4096,
                maximum_stderr_bytes: 4096,
                preset: H264AacFragmentedV1 {
                    h264_speed: H264SpeedPreset::Veryfast,
                    crf: 20,
                    audio_bitrate: 128000,
                },
            },
            spool.clone(),
        )
        .unwrap();
        let artifact = encoder
            .try_admit(output.try_open_session().unwrap(), spec)
            .unwrap()
            .unwrap()
            .start(rgb, Some(pcm))
            .unwrap()
            .wait()
            .await
            .unwrap();
        assert_eq!(host.usage().unwrap().committed_bytes(), 0);
        let mut expected = [0u8; 17];
        artifact.open().unwrap().read_exact(&mut expected).unwrap();
        let readers = Arc::new(tokio::sync::Semaphore::new(1));
        let (_signal, closing) = tokio::sync::watch::channel(false);
        // Moves the only artifact into the HTTP reader, just as deleting a
        // completed registry record while its download is already active.
        let source = artifact.open().unwrap();
        let size = artifact.receipt().encoded_bytes;
        drop(artifact);
        let response = response(
            Box::new(source),
            size,
            readers.clone().acquire_owned().await.unwrap(),
            host.clone(),
            17,
            closing,
            Duration::from_secs(1),
        )
        .unwrap();
        assert_eq!(response.headers()[header::CONTENT_TYPE], "video/mp4");
        let mut stream = response.into_body().into_data_stream();
        let first = stream.next().await.unwrap().unwrap();
        assert_eq!(first.as_ref(), expected);
        assert_eq!(readers.available_permits(), 0);
        assert!(spool.usage().reserved_bytes > 0);
        assert_eq!(output.usage().sessions, 1);
        drop(stream);
        let permit = tokio::time::timeout(Duration::from_secs(2), readers.acquire())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(spool.usage().reserved_bytes, 0);
        assert_eq!(output.usage().sessions, 0);
        assert_eq!(host.usage().unwrap().allocated_bytes(), 17);
        drop(first);
        drop(permit);
        assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    }
}
