//! A scoped codec child owns its input file until exit. Cancellation, deadlines,
//! failed readers and unwinding all kill and reap before releasing that file.
use super::*;
use std::{
    io::Write,
    path::Path,
    process::{Child, Command, ExitStatus, Stdio},
    sync::atomic::Ordering,
    thread,
    time::Instant,
};

struct ChildOwner(Option<Child>);
impl ChildOwner {
    fn kill_and_reap(&mut self) -> ExitStatus {
        let child = self.0.as_mut().expect("owned codec child");
        let _ = child.kill();
        loop {
            match child.wait() {
                Ok(status) => {
                    self.0 = None;
                    return status;
                }
                // Without a wait receipt the scoped worker retains every
                // original owner. It cannot publish success or refund capacity.
                Err(_) => thread::sleep(Duration::from_millis(10)),
            }
        }
    }
}
impl Drop for ChildOwner {
    fn drop(&mut self) {
        if self.0.is_some() {
            self.kill_and_reap();
        }
    }
}
struct Abort<'a>(&'a AtomicBool);
impl Drop for Abort<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

fn decoder_pixel_limit(image: ImageInputLimits) -> Result<u64> {
    let width = u64::from(image.maximum_width());
    let height = u64::from(image.maximum_height());
    let pixels = u64::try_from(image.maximum_pixels())?.min(
        width
            .checked_mul(height)
            .context("video decoder dimension capacity overflow")?,
    );
    // FFmpeg 8.1 libavcodec checks FFALIGN(width, STRIDE_ALIGN) * height
    // before allocating a frame; STRIDE_ALIGN is at most 64. Keep room for
    // that row padding without rejecting an admitted, unaligned visible
    // frame. Rotation can exchange the source axes. inspect() still enforces
    // the exact visible dimensions/pixels; this is not an external RSS limit.
    let padding = width
        .max(height)
        .min(pixels)
        .checked_mul(63)
        .context("video decoder row padding overflow")?;
    let padded = pixels
        .checked_add(padding)
        .context("video decoder pixel capacity overflow")?;
    // This AVOption accepts at most INT_MAX, also its existing default.
    Ok(padded.min(i32::MAX as u64))
}

#[derive(Clone, Copy)]
pub(super) enum CodecControl<'a> {
    Required(&'a AtomicBool),
    Opportunistic(&'a (dyn Fn() -> bool + Sync)),
}

impl<'a> From<&'a AtomicBool> for CodecControl<'a> {
    fn from(cancelled: &'a AtomicBool) -> Self {
        Self::Required(cancelled)
    }
}

impl CodecControl<'_> {
    fn stopped(&self) -> bool {
        match self {
            Self::Required(cancelled) => cancelled.load(Ordering::Acquire),
            Self::Opportunistic(stop) => stop(),
        }
    }
}

#[derive(Debug, thiserror::Error)]
#[error("input codec is busy")]
pub(super) struct CodecBusy;

pub(super) fn run<'a, T>(
    codec: &VideoInputCodec,
    program: &Path,
    encoded: &ManagedHostBytes,
    arguments: Vec<OsString>,
    decode: bool,
    control: impl Into<CodecControl<'a>>,
    consume: impl FnOnce(&mut dyn Read) -> Result<T>,
) -> Result<T> {
    let control = control.into();
    let config = codec.config();
    ensure!(
        !encoded.is_empty() && encoded.len() <= config.maximum_encoded_bytes,
        "encoded video exceeds declared input capacity"
    );
    let maximum_decoder_pixels = decoder_pixel_limit(config.image)?;
    // An HTTP preparation span carries the job ID. Per-frame decoder invocations
    // outside submission do not need these admission diagnostics.
    let trace_probe = !decode
        && tracing::Span::current()
            .metadata()
            .is_some_and(|metadata| metadata.target() == "ferrum_video_jobs");
    let started = Instant::now();
    let check = || -> Result<()> {
        if control.stopped() {
            return Err(VideoInputInterruption::Cancelled.into());
        }
        if started.elapsed() >= config.timeout {
            return Err(VideoInputInterruption::Deadline.into());
        }
        Ok(())
    };
    // Shared codec staging is bounded to one source file per owner. Pressure
    // waits for its original owner rather than rejecting another valid input.
    if trace_probe {
        tracing::info!(target: "ferrum_video_jobs", event = "codec_wait_started", "video probe waiting for codec");
    }
    check()?;
    let _serial = match control {
        CodecControl::Opportunistic(_) => codec.0.gate.try_lock().ok_or(CodecBusy)?,
        CodecControl::Required(_) => loop {
            check()?;
            if let Some(guard) = codec.0.gate.try_lock_for(Duration::from_millis(10)) {
                break guard;
            }
        },
    };
    if trace_probe {
        tracing::info!(target: "ferrum_video_jobs", event = "codec_acquired", wait_ms = started.elapsed().as_millis() as u64,
            "video probe acquired codec");
    }
    let mut staged = tempfile::NamedTempFile::new_in(&config.staging_directory)?;
    for chunk in encoded.bytes().chunks(64 << 10) {
        check()?;
        staged.write_all(chunk)?;
    }
    staged.flush()?;
    let mut command = Command::new(program);
    // Uploaded bytes describe one self-contained media container. Apply the
    // same input boundary to probing, frame decoding and soundtrack decoding;
    // playlists must not turn an upload into additional file/network reads.
    command.args([
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        "mov,matroska,webm",
    ]);
    // Both tools can decode while finding stream information, before the
    // caller sees metadata. Apply decoder options before opening the input,
    // including ffprobe's later frame-counting pass.
    command
        .arg("-threads")
        .arg(config.threads.to_string())
        .arg("-max_pixels")
        .arg(maximum_decoder_pixels.to_string());
    if decode {
        command
            .args(["-nostdin", "-hide_banner", "-loglevel", "error"])
            .arg("-i")
            .arg(staged.path())
            .args(arguments);
    } else {
        command.args(arguments).arg(staged.path());
    }
    let probe_started = Instant::now();
    if trace_probe {
        tracing::info!(target: "ferrum_video_jobs", event = "probe_started", "ffprobe started");
    }
    let mut child = ChildOwner(Some(
        command
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| {
                if decode {
                    format!("video reference requires an executable FFmpeg; check input.ffmpeg ({})", program.display())
                } else {
                    format!("video reference requires ffprobe; install it beside input FFmpeg or on PATH, or set input.ffprobe ({})", program.display())
                }
            })?,
    ));
    let mut stdout = child
        .0
        .as_mut()
        .unwrap()
        .stdout
        .take()
        .context("missing codec stdout")?;
    let mut stderr = child
        .0
        .as_mut()
        .unwrap()
        .stderr
        .take()
        .context("missing codec stderr")?;
    let abort = AtomicBool::new(false);
    let result = thread::scope(|scope| -> Result<T> {
        // This guard also runs if the consumer panics or a reader cannot start.
        let _abort_on_drop = Abort(&abort);
        let abort_signal = &abort;
        let monitor = thread::Builder::new()
            .name("ferrum-video-input-process".into())
            .spawn_scoped(scope, move || -> Result<ExitStatus> {
                loop {
                    if let Some(status) = child.0.as_mut().unwrap().try_wait()? {
                        child.0 = None;
                        return Ok(status);
                    }
                    if abort_signal.load(Ordering::Acquire)
                        || control.stopped()
                        || started.elapsed() >= config.timeout
                    {
                        return Ok(child.kill_and_reap());
                    }
                    thread::sleep(Duration::from_millis(5));
                }
            })?;
        let diagnostics = thread::Builder::new()
            .name("ferrum-video-input-stderr".into())
            .spawn_scoped(scope, move || -> Result<Vec<u8>> {
                let mut retained = Vec::new();
                let mut scratch = [0u8; 4096];
                loop {
                    let n = stderr.read(&mut scratch)?;
                    if n == 0 {
                        break;
                    }
                    let keep = n.min(config.maximum_stderr_bytes - retained.len());
                    retained.extend_from_slice(&scratch[..keep]);
                }
                Ok(retained)
            })?;
        let result = consume(&mut stdout);
        drop(stdout);
        if result.is_err() {
            abort.store(true, Ordering::Release);
        }
        let exit = monitor
            .join()
            .map_err(|_| anyhow::anyhow!("video codec monitor panicked"))??;
        let stderr = diagnostics
            .join()
            .map_err(|_| anyhow::anyhow!("video codec diagnostics panicked"))??;
        check()?;
        let result = result.with_context(|| {
            format!(
                "video codec exit {exit}: {}",
                String::from_utf8_lossy(&stderr)
            )
        })?;
        ensure!(
            exit.success(),
            "video codec exited {exit}: {}",
            String::from_utf8_lossy(&stderr)
        );
        Ok(result)
    });
    if trace_probe {
        tracing::info!(target: "ferrum_video_jobs", event = "probe_finished", elapsed_ms = probe_started.elapsed().as_millis() as u64,
            success = result.is_ok(), "ffprobe finished");
    }
    result
}
pub(super) fn read_capped(source: &mut dyn Read, maximum: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    source.take(maximum as u64 + 1).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() <= maximum,
        "video codec metadata exceeds declared capacity"
    );
    Ok(bytes)
}
