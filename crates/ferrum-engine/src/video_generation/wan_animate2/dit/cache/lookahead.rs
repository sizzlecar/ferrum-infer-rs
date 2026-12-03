//! A cold pose step owns at most one registration thread until commit or cancellation.
use super::{prep, Result};
use ferrum_models::wan::animate2::pose_cache::{HostWindowPreparation, PreparedHostWindow};
use ferrum_runtime::VNextError;
use std::{
    thread::{Builder, JoinHandle},
    time::Instant,
};

pub(super) struct WindowRegistration(
    JoinHandle<std::result::Result<PreparedHostWindow, VNextError>>,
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

    pub(super) fn finish(self) -> Result<Option<PreparedHostWindow>> {
        let start = Instant::now();
        match self
            .0
            .join()
            .map_err(|_| prep("pose window registration thread panicked"))?
        {
            Ok(window) => {
                tracing::debug!(target: "ferrum_engine::wan_pose_cache",
                    physical_bytes = window.physical_bytes(), wait_us = start.elapsed().as_micros(),
                    "next pose window registration completed");
                Ok(Some(window))
            }
            Err(error) => {
                // This optional admission has transferred no data or ownership
                // to a layer. A real miss will try the ordinary synchronous path.
                tracing::debug!(target: "ferrum_engine::wan_pose_cache", %error,
                    "deferring pose window registration to normal admission");
                Ok(None)
            }
        }
    }
}
