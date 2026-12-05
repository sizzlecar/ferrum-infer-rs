//! Return real close receipts and keep both error owners when a callback or a
//! native operation fails and an ordinary session close also fails.
use super::{WanVaePlanReceipt, WanVaeRunReport};
use anyhow::Result;
use std::{fmt, sync::Mutex};

/// Core initialization, execution and close errors may own a fence or an
/// unresolved resource root. Keep the typed error available to its caller.
pub struct WanVaeNativeError<E>(Mutex<E>);
impl<E> WanVaeNativeError<E> {
    pub(super) fn new(error: E) -> Self {
        Self(Mutex::new(error))
    }
    pub fn into_inner(self) -> E {
        self.0
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}
impl<E: fmt::Display> fmt::Display for WanVaeNativeError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let e = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        fmt::Display::fmt(&*e, f)
    }
}
impl<E: fmt::Display> fmt::Debug for WanVaeNativeError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}
impl<E: fmt::Display> std::error::Error for WanVaeNativeError<E> {}

/// Downcast the returned anyhow error to this context for the completed
/// phases. The original operation error remains in its source chain. When
/// that operation and close both failed, the second, owning failure is here.
#[derive(Debug)]
pub struct WanVaeRunFailure {
    pub report: WanVaeRunReport,
    pub close_error: Option<anyhow::Error>,
}
impl fmt::Display for WanVaeRunFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Wan VAE stopped after {} published chunks and {} confirmed phase closes",
            self.report.chunks,
            self.report.sessions.len()
        )?;
        if let Some(close) = &self.close_error {
            write!(f, ", session retirement also failed: {close}")?;
        }
        Ok(())
    }
}

pub(super) fn finish<S, T>(
    result: Result<T>,
    mut report: WanVaeRunReport,
    active: Option<S>,
    close: impl FnOnce(S) -> Result<WanVaePlanReceipt>,
) -> Result<(T, WanVaeRunReport)> {
    let close_error = match active.map(close).transpose() {
        Ok(receipt) => {
            report.sessions.extend(receipt);
            None
        }
        Err(error) => Some(error),
    };
    finish_retired(result, report, close_error)
}

pub(super) fn finish_retired<T>(
    result: Result<T>,
    report: WanVaeRunReport,
    close_error: Option<anyhow::Error>,
) -> Result<(T, WanVaeRunReport)> {
    match (result, close_error) {
        (Ok(value), None) => Ok((value, report)),
        (Ok(_), Some(error)) => Err(error.context(WanVaeRunFailure {
            report,
            close_error: None,
        })),
        (Err(error), close_error) => Err(error.context(WanVaeRunFailure {
            report,
            close_error,
        })),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[derive(Debug, thiserror::Error)]
    #[error("input or publication cancelled")]
    struct Cancelled;
    #[derive(Debug, thiserror::Error)]
    #[error("native close still has an owner")]
    struct Pending;
    #[test]
    fn callback_failure_closes_live_phase_and_preserves_both_typed_errors() {
        let mut closed = false;
        let report = WanVaeRunReport {
            chunks: 1,
            ..Default::default()
        };
        let err = finish::<_, ()>(Err(Cancelled.into()), report, Some(()), |()| {
            closed = true;
            Err(WanVaeNativeError::new(Pending).into())
        })
        .unwrap_err();
        assert!(closed);
        assert!(err.downcast_ref::<Cancelled>().is_some());
        let info = err.downcast_ref::<WanVaeRunFailure>().unwrap();
        assert_eq!(info.report.chunks, 1);
        assert!(info.report.sessions.is_empty());
        assert!(info
            .close_error
            .as_ref()
            .unwrap()
            .is::<WanVaeNativeError<Pending>>());
    }
}
