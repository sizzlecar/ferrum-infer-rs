//! Video jobs may outlive the connection that created them. Finish those jobs
//! before closing this listener, then give established connections time to flush.
use axum::Router;
use hyper_util::{
    rt::{TokioExecutor, TokioIo},
    server::conn::auto::Builder,
    service::TowerToHyperService,
};
use std::{
    future::Future,
    io,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};
use tokio::{
    net::{TcpListener, TcpStream},
    sync::{watch, Notify},
    task::JoinSet,
};
use tokio_util::io::InspectWriter;

pub(in crate::axum_server) async fn serve(
    listener: TcpListener,
    app: Router,
    idle_timeout: Duration,
    total_timeout: Duration,
    accepted_jobs_done: impl Future<Output = ()>,
) {
    let (close, open) = watch::channel(());
    let draining = Arc::new(AtomicBool::new(false));
    let mut connections = JoinSet::new();
    tokio::pin!(accepted_jobs_done);
    loop {
        tokio::select! {
            biased;
            () = &mut accepted_jobs_done => break,
            Some(_) = connections.join_next(), if !connections.is_empty() => {},
            accepted = listener.accept() => match accepted {
                Ok((socket, _)) => {
                    connections.spawn(connection(socket, app.clone(), open.clone(), draining.clone(), idle_timeout));
                }
                Err(error) if matches!(error.kind(), io::ErrorKind::ConnectionRefused | io::ErrorKind::ConnectionAborted | io::ErrorKind::ConnectionReset) => {}
                Err(error) => {
                    tracing::warn!(%error, "video HTTP accept failed");
                    tokio::time::sleep(Duration::from_secs(1)).await;
                }
            },
        }
    }
    drop(listener);
    draining.store(true, Ordering::Release);
    drop(close);
    let flush = async { while connections.join_next().await.is_some() {} };
    // HTTP/2 control traffic can keep a socket writable while a response's
    // stream remains flow-controlled. Jobs and first PUTs have already finished.
    if tokio::time::timeout(total_timeout, flush).await.is_err() {
        tracing::warn!(
            connections = connections.len(),
            "video HTTP shutdown flush deadline reached"
        );
        connections.shutdown().await;
    }
}

async fn connection(
    socket: TcpStream,
    app: Router,
    mut open: watch::Receiver<()>,
    draining: Arc<AtomicBool>,
    idle_timeout: Duration,
) {
    let progress = Arc::new(Notify::new());
    let observed = progress.clone();
    let socket = InspectWriter::new(socket, move |sent: &[u8]| {
        if !sent.is_empty() && draining.load(Ordering::Acquire) {
            observed.notify_one();
        }
    });
    let builder = Builder::new(TokioExecutor::new());
    let http =
        builder.serve_connection_with_upgrades(TokioIo::new(socket), TowerToHyperService::new(app));
    tokio::pin!(http);
    tokio::select! {
        _ = &mut http => return,
        _ = open.changed() => http.as_mut().graceful_shutdown(),
    }
    // Hyper can buffer an entire Body and still be stuck writing the socket.
    // Renew this deadline only on a successful, nonempty transport write.
    loop {
        tokio::select! {
            _ = &mut http => return,
            wrote = tokio::time::timeout(idle_timeout, progress.notified()) => {
                if wrote.is_err() {
                    tracing::debug!("closing a stalled video HTTP connection during shutdown");
                    return;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
