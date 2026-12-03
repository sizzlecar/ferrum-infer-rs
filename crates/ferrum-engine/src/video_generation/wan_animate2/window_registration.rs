//! A cold pose step owns at most one registration thread until commit or cancellation.
use crate::video_generation::conditioning::ConditioningFailure;
use ferrum_models::wan::animate2::pose_cache::{
    HostWindowPreparation, HostWindowPreparationError, PreparedHostWindow,
};
use std::{
    thread::{Builder, JoinHandle},
    time::Instant,
};

pub(super) struct WindowRegistration(
    JoinHandle<std::result::Result<PreparedHostWindow, HostWindowPreparationError>>,
);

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
}
