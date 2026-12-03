//! Conditioning or a cold pose step joins its own registration before handing the request back.
use crate::{iterative_service::BatchError, video_generation::conditioning::ConditioningFailure};
use ferrum_models::wan::animate2::pose_cache::{
    HostWindowPreparation, HostWindowPreparationError, PreparedHostWindow,
};
use std::{
    thread::{Builder, JoinHandle},
    time::Instant,
};

#[derive(Debug, thiserror::Error)]
#[error(
    "{conditioning}. Concurrent pose window registration or retirement failed with {registration}"
)]
struct ConcurrentConditioningFailure {
    conditioning: BatchError,
    registration: ConditioningFailure,
}

pub(super) struct WindowRegistration(
    JoinHandle<std::result::Result<PreparedHostWindow, HostWindowPreparationError>>,
);

pub(super) fn retire_prepared_window(
    window: PreparedHostWindow,
) -> Result<(), ConditioningFailure> {
    if let Some(block) = window
        .into_retirement()
        .map_err(|e| ConditioningFailure::retain("Wan pose cache", e, ()))?
    {
        block.try_retire_native().map_err(|owners| {
            ConditioningFailure::retain(
                "Wan pose cache",
                "unconfirmed prepared Host window retirement",
                owners,
            )
        })?;
    }
    Ok(())
}

impl WindowRegistration {
    pub(super) fn start(plan: HostWindowPreparation) -> Option<Self> {
        match Builder::new()
            .name("wan-pose-register".into())
            .spawn(move || plan.prepare())
        {
            Ok(handle) => Some(Self(handle)),
            Err(error) => {
                tracing::debug!(target: "ferrum_engine::wan_pose_cache", %error,
                    "deferring pose window registration to normal admission");
                None
            }
        }
    }

    /// Join before releasing conditioning even when the request is cancelled or another stage fails.
    /// A fatal registration/retirement error retains the original conditioning outcome with it.
    pub(super) fn during_conditioning<T: Send + 'static>(
        self,
        request: &str,
        work: impl FnOnce() -> Result<T, BatchError>,
        destination: impl FnOnce(&mut T) -> Option<&mut Option<PreparedHostWindow>>,
    ) -> Result<T, BatchError> {
        let start = Instant::now();
        let mut outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work))
            .unwrap_or_else(|panic| {
                Err(BatchError::Fatal(Box::new(ConditioningFailure::retain(
                    "Wan conditioning",
                    "conditioning panicked",
                    panic,
                ))))
            });
        let before_join = Instant::now();
        let prepared = self.finish();
        tracing::debug!(target: "ferrum_engine::wan_pose_cache", request,
            conditioning_us = (before_join - start).as_micros(),
            first_registration_wait_us = before_join.elapsed().as_micros(),
            ready_bytes = prepared.as_ref().ok().and_then(|window| window.as_ref()).map_or(0, PreparedHostWindow::physical_bytes),
            "joined first Wan pose registration after conditioning");
        let settled = prepared.and_then(|prepared| {
            if let Some(window) = prepared {
                if let Some(slot) = outcome.as_mut().ok().and_then(destination) {
                    *slot = Some(window);
                } else {
                    retire_prepared_window(window)?;
                }
            }
            Ok(())
        });
        match (settled, outcome) {
            (Ok(()), outcome) => outcome,
            (Err(registration), Err(conditioning)) => {
                Err(BatchError::Fatal(Box::new(ConcurrentConditioningFailure {
                    conditioning,
                    registration,
                })))
            }
            (Err(error), Ok(ready)) => Err(BatchError::Fatal(Box::new(
                ConditioningFailure::retain("Wan conditioning", error, ready),
            ))),
        }
    }

    pub(super) fn finish(self) -> Result<Option<PreparedHostWindow>, ConditioningFailure> {
        let start = Instant::now();
        match self.0.join().map_err(|panic| {
            ConditioningFailure::retain(
                "Wan pose cache",
                "pose window registration thread panicked",
                panic,
            )
        })? {
            Ok(window) => {
                let window = window
                    .finish_registration()
                    .map_err(|error| ConditioningFailure::retain("Wan pose cache", error, ()))?;
                tracing::debug!(target: "ferrum_engine::wan_pose_cache",
                    physical_bytes = window.physical_bytes(), wait_us = start.elapsed().as_micros(),
                    "next pose window registration completed");
                Ok(Some(window))
            }
            Err(error) if error.is_temporary_capacity() => {
                // This optional admission has transferred no data or ownership
                // to a layer. A real miss will try the ordinary synchronous path.
                tracing::debug!(target: "ferrum_engine::wan_pose_cache", %error,
                    "deferring pose window registration to normal admission");
                Ok(None)
            }
            Err(error) => Err(ConditioningFailure::retain("Wan pose cache", error, ())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use ferrum_models::wan::animate2::pose_cache::{
        HostPoseStorage, PoseBranchCache, PoseCacheDtype, PoseCacheSelection, PoseWindowKey,
    };
    use ferrum_runtime::{
        HostMemoryAccount, HostMemoryClass, HostMemoryClassLimits, HostMemoryLimits, ProgramValueId,
    };

    #[test]
    fn closed_host_scope_is_not_deferred_even_when_next_window_will_never_run() {
        let bytes = 64 << 10;
        let class = HostMemoryClass::InputPreprocess;
        let host = HostMemoryAccount::new(
            HostMemoryLimits::new(
                bytes,
                HostMemoryClassLimits {
                    input_preprocess_bytes: bytes,
                    transfer_staging_bytes: 0,
                    output_bytes: 0,
                    weight_backing_bytes: 0,
                },
            )
            .unwrap(),
        );
        let scope = host.reserve_scope(&[(class, 32 << 10)]).unwrap();
        let store = HostPoseStorage::new(
            scope.account(),
            ProgramValueId::new("pose.reproject").unwrap(),
            PoseCacheDtype::Int8ConvRot,
        )
        .packed_windows();
        let mut cache = PoseBranchCache::new(store, 2, 32 << 10).unwrap();
        let key = PoseWindowKey::new([1; 32], vec![0], 1, 256).unwrap();
        let PoseCacheSelection::Miss(fill) = cache.select(key).unwrap() else {
            panic!()
        };
        let mut writer = fill.begin_window().unwrap();
        let next = writer.next_window_preparation(1..3).unwrap();
        scope.close().unwrap();
        let Err(failure) = WindowRegistration::start(next).unwrap().finish() else {
            panic!("closed account treated as optional capacity pressure")
        };
        assert!(failure.has_retirement_owner());
        assert!(failure.to_string().contains("scope is closed"));
        for block in writer.into_uncommitted_blocks() {
            block.try_retire_native().unwrap();
        }
        assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    }

    #[test]
    fn registration_panic_retains_fatal_custody_across_cancellation() {
        let registration = WindowRegistration(
            Builder::new()
                .spawn(|| panic!("injected registration panic"))
                .unwrap(),
        );
        let Err(failure) = registration.finish() else {
            panic!("registration panic treated as optional pressure")
        };
        assert!(failure.has_retirement_owner());
    }

    fn first_window() -> (
        HostMemoryAccount,
        PoseBranchCache<HostPoseStorage>,
        HostWindowPreparation,
    ) {
        use ferrum_models::wan::animate2::sampling::FirstPoseWindow;
        let host = HostMemoryAccount::new(
            HostMemoryLimits::new(
                4096,
                HostMemoryClassLimits {
                    input_preprocess_bytes: 4096,
                    output_bytes: 0,
                    weight_backing_bytes: 0,
                    transfer_staging_bytes: 0,
                },
            )
            .unwrap(),
        );
        let cache = PoseBranchCache::new(
            HostPoseStorage::new(
                host.clone(),
                ProgramValueId::new("pose.reproject").unwrap(),
                PoseCacheDtype::Int8ConvRot,
            )
            .packed_windows(),
            2,
            4096,
        )
        .unwrap();
        let plan = cache
            .first_window_preparation(
                FirstPoseWindow {
                    frames: 0..2,
                    tokens_per_frame: 1,
                },
                256,
            )
            .unwrap();
        (host, cache, plan)
    }

    #[test]
    fn ready_conditioning_reuses_the_first_window_for_the_actual_key() {
        let (host, mut cache, plan) = first_window();
        let prepared = WindowRegistration::start(plan)
            .unwrap()
            .during_conditioning("wan.ready", || Ok(None), |slot| Some(slot))
            .unwrap()
            .unwrap();
        let key = PoseWindowKey::new([4; 32], vec![0, 1], 1, 256).unwrap();
        assert!(prepared.matches(&key));
        let physical = prepared.physical_bytes();
        let mut admitted = prepared.claim().unwrap();
        let PoseCacheSelection::Miss(fill) = cache.select(key).unwrap() else {
            panic!()
        };
        let writer = fill.begin_prepared_window(&mut admitted).unwrap();
        assert!(admitted.is_none());
        assert_eq!(host.usage().unwrap().allocated_bytes(), physical);
        for block in writer.into_uncommitted_blocks() {
            block.try_retire_native().unwrap();
        }
        assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    }

    #[test]
    fn cancelling_conditioning_joins_and_refunds_an_actual_first_window() {
        let (host, cache, plan) = first_window();
        let (started, ready) = std::sync::mpsc::channel();
        let (resume, done) = std::sync::mpsc::channel();
        let registration = WindowRegistration(std::thread::spawn(move || {
            let result = plan.prepare();
            started.send(()).unwrap();
            done.recv().unwrap();
            result
        }));
        registration
            .during_conditioning(
                "wan.cancel",
                || {
                    ready.recv().unwrap();
                    assert!(host.usage().unwrap().allocated_bytes() > 0);
                    assert_eq!(cache.resident_bytes(), 0);
                    resume.send(()).unwrap();
                    Ok(())
                },
                |_| None,
            )
            .unwrap();
        assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    }

    #[test]
    fn first_registration_failure_retains_simultaneous_conditioning_failure() {
        let evidence = std::sync::Arc::new(());
        let registration = WindowRegistration(std::thread::spawn(|| panic!("registration failed")));
        let error = registration
            .during_conditioning::<()>(
                "wan.failure",
                || {
                    Err(BatchError::Fatal(Box::new(ConditioningFailure::retain(
                        "Wan conditioning",
                        "encoder failure",
                        evidence.clone(),
                    ))))
                },
                |_| None,
            )
            .unwrap_err();
        assert!(matches!(&error, BatchError::Fatal(e) if e.is::<ConcurrentConditioningFailure>()));
        assert_eq!(std::sync::Arc::strong_count(&evidence), 2);
        drop(error);
        assert_eq!(std::sync::Arc::strong_count(&evidence), 1);
    }
}
