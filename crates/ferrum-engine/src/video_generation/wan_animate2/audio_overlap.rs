//! A single first-step CPU helper joins before the denoiser hands the request back.
use ferrum_models::video_input::AudioPrefetch;
use ferrum_runtime::ReclaimableHostBuffer;
use std::{
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::Instant,
};

struct StopOnDrop<'a>(&'a AtomicBool);
impl Drop for StopOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

pub(super) fn during_step<T, E>(
    request: &str,
    prepare: impl FnOnce(&AtomicBool) -> anyhow::Result<AudioPrefetch> + Send,
    denoise: impl FnOnce() -> Result<T, E>,
) -> Result<(T, Option<ReclaimableHostBuffer>), E> {
    let abandoned = AtomicBool::new(false);
    thread::scope(|scope| {
        let audio = thread::Builder::new().name("wan-driving-pcm".into()).spawn_scoped(scope, || {
            let started = Instant::now();
            tracing::debug!(target: "ferrum_engine::wan_stages", request, event = "started", "Wan driving audio overlap");
            let result = prepare(&abandoned);
            let status = match &result {
                Ok(AudioPrefetch::Ready(_)) => "ready",
                Ok(AudioPrefetch::HostPressure) => "host_pressure",
                Ok(AudioPrefetch::CodecBusy) => "codec_busy",
                Err(_) => "interrupted_or_failed",
            };
            tracing::debug!(target: "ferrum_engine::wan_stages", request,
                event = "finished", status, elapsed_us = started.elapsed().as_micros() as u64,
                "Wan driving audio overlap");
            result
        });
        let Ok(audio) = audio else {
            tracing::debug!(target: "ferrum_engine::wan_stages", request, event = "thread_unavailable", "Wan driving audio overlap");
            return denoise().map(|result| (result, None));
        };
        // On GPU failure or unwind wake the existing codec monitor, then join.
        let stop = StopOnDrop(&abandoned);
        let result = denoise();
        // A busy or slow decoder gets no additional slice of the next GPU step.
        // Its watchdog must still confirm child exit before this scope can end.
        if result.is_err() || !audio.is_finished() {
            abandoned.store(true, Ordering::Release);
        }
        let wait = Instant::now();
        let prepared = audio.join();
        drop(stop);
        let prepared = match prepared {
            Ok(Ok(AudioPrefetch::Ready(slot))) => Some(slot),
            _ => None,
        };
        tracing::debug!(target: "ferrum_engine::wan_stages", request, event = "joined",
            has_pcm = prepared.is_some(), elapsed_us = wait.elapsed().as_micros() as u64,
            "Wan driving audio overlap");
        result.map(|result| (result, prepared))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::Barrier, time::Duration};

    #[test]
    fn finished_gpu_step_stops_and_joins_pending_audio_on_success_error_and_unwind() {
        for outcome in ["success", "failure", "panic"] {
            let entered = Barrier::new(2);
            let exited = AtomicBool::new(false);
            let deadline = Instant::now() + Duration::from_secs(5);
            let result = std::panic::catch_unwind(|| {
                during_step(
                    "fixture",
                    |abandoned| {
                        entered.wait();
                        while !abandoned.load(Ordering::Acquire) && Instant::now() < deadline {
                            thread::yield_now();
                        }
                        exited.store(abandoned.load(Ordering::Acquire), Ordering::Release);
                        anyhow::bail!("secondary audio failed")
                    },
                    || {
                        entered.wait();
                        match outcome {
                            "success" => Ok(42),
                            "failure" => Err("original GPU error"),
                            _ => panic!("original GPU panic"),
                        }
                    },
                )
            });
            assert!(exited.load(Ordering::Acquire));
            match outcome {
                "success" => assert!(matches!(result, Ok(Ok((42, None))))),
                "failure" => assert!(matches!(result, Ok(Err("original GPU error")))),
                _ => assert_eq!(
                    result.err().unwrap().downcast_ref::<&str>(),
                    Some(&"original GPU panic")
                ),
            }
        }
    }
}
