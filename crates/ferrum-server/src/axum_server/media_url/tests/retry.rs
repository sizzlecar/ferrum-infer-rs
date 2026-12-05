use super::*;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};
use tokio::{io::AsyncWriteExt, net::TcpListener};

const OK: &[u8] = b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\nPNG";
const BUSY: &[u8] = b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n";
const REDIRECT: &[u8] =
    b"HTTP/1.1 307 Temporary Redirect\r\nLocation: /next\r\nContent-Length: 0\r\n\r\n";

/// Read the entire GET before closing. Hyper distinguishes this socket EOF from
/// malformed response headers and a connection closed halfway through its body.
async fn source(replies: &[&'static [u8]]) -> (Url, Arc<AtomicUsize>) {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let url = Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap();
    let attempts = Arc::new(AtomicUsize::new(0));
    let seen = attempts.clone();
    let replies = replies.to_vec();
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let seen = seen.clone();
            let replies = replies.clone();
            tokio::spawn(async move {
                read_request(&mut stream).await;
                let index = seen.fetch_add(1, Ordering::SeqCst);
                if let Some(reply) = replies.get(index) {
                    stream.write_all(reply).await.unwrap();
                    stream.shutdown().await.unwrap();
                } else {
                    // Hold the connection open until the client cancels or times out.
                    use tokio::io::AsyncReadExt;
                    let _ = stream.read(&mut [0]).await;
                }
            });
        }
    });
    (url, attempts)
}

async fn download(url: Url, deadline: Instant) -> Result<ManagedHostBytes, ServerError> {
    MediaUrlPolicy::default()
        .with_trusted_endpoint(&url)
        .unwrap()
        .download(url, &host(), 8, deadline, Duration::from_secs(2))
        .await
}

#[tokio::test(flavor = "current_thread")]
async fn recovers_header_eof_once_and_logs_recovery_without_a_failure() {
    let (base, attempts) = source(&[b"", OK]).await;
    let policy = MediaUrlPolicy::default()
        .with_trusted_endpoint(&base)
        .unwrap();
    let events = Arc::new(MediaEvents::default());
    let _guard = tracing::subscriber::set_default(events.clone());
    let mut trace = DownloadTrace {
        enabled: true,
        ..DownloadTrace::current()
    };
    let data = policy
        .download_hops(
            base.join("private?signature=hidden").unwrap(),
            &host(),
            8,
            &PayloadBudget::new(8),
            Duration::from_secs(2),
            Instant::now() + Duration::from_secs(5),
            &mut trace,
        )
        .await
        .unwrap();
    assert_eq!(data.bytes(), b"PNG");
    assert_eq!(attempts.load(Ordering::SeqCst), 2);
    let rows = events.0.lock().unwrap();
    let events: Vec<_> = rows
        .iter()
        .map(|row| (row["event"].as_str(), row["attempt"].as_str()))
        .collect();
    assert_eq!(
        events,
        [
            ("\"reference_http_retry\"", "1"),
            ("\"reference_http_headers\"", "2"),
            ("\"reference_http_completed\"", "2")
        ]
    );
    assert_eq!(rows[0]["http_incomplete"], "true");
    assert_eq!(rows[0]["will_retry"], "true");
    for secret in ["127.0.0.1", "private", "signature", "hidden"] {
        assert!(!format!("{rows:?}").contains(secret));
    }
}

#[tokio::test]
async fn status_retries_skip_partial_bodies_and_share_one_retry_across_redirects() {
    let until = || Instant::now() + Duration::from_secs(3);
    for status in [408, 429, 502, 503, 504] {
        let count = Arc::new(AtomicUsize::new(0));
        let seen = count.clone();
        let url = serve(Router::new().route(
            "/",
            get(move || {
                let first = seen.fetch_add(1, Ordering::SeqCst) == 0;
                async move {
                    if first {
                        (StatusCode::from_u16(status).unwrap(), "")
                    } else {
                        (StatusCode::OK, "PNG")
                    }
                }
            }),
        ))
        .await;
        assert_eq!(download(url, until()).await.unwrap().bytes(), b"PNG");
        assert_eq!(count.load(Ordering::SeqCst), 2);
    }
    let (url, count) = source(&[BUSY, REDIRECT, BUSY, OK]).await;
    assert!(download(url, until()).await.is_err());
    assert_eq!(count.load(Ordering::SeqCst), 3);
    for response in [
        b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n".as_slice(),
        b"HTTP/1.1 500 Failure\r\nContent-Length: 0\r\n\r\n",
        b"HTTP/1.1 200 OK\r\nContent-Length: 8\r\n\r\nx",
        b"invalid response\r\n\r\n",
        b"HTTP/1.1 429 Busy\r\nRetry-After: 8\r\nContent-Length: 0\r\n\r\n",
    ] {
        let (url, count) = source(&[response, OK]).await;
        assert!(download(url, until()).await.is_err());
        assert_eq!(count.load(Ordering::SeqCst), 1);
    }
}

#[tokio::test]
async fn retry_spends_the_original_deadline_while_waiting_for_headers() {
    let deadline = Instant::now() + Duration::from_millis(700);
    let count = Arc::new(AtomicUsize::new(0));
    let seen = count.clone();
    let url = serve(Router::new().route(
        "/",
        get(move || {
            let first = seen.fetch_add(1, Ordering::SeqCst) == 0;
            async move {
                if first {
                    (StatusCode::SERVICE_UNAVAILABLE, "")
                } else {
                    // A client that restarts its total clock would accept these late headers.
                    tokio::time::sleep_until(deadline + Duration::from_millis(100)).await;
                    (StatusCode::OK, "PNG")
                }
            }
        }),
    ))
    .await;
    assert!(matches!(
        download(url, deadline).await,
        Err(ServerError::RequestTimeout(_))
    ));
    assert_eq!(count.load(Ordering::SeqCst), 2);
}

#[tokio::test(start_paused = true)]
async fn retry_resolves_again_and_rejects_the_new_private_address_before_connecting() {
    let mut trace = DownloadTrace::current();
    let mut retry = HeaderRetry::new(Instant::now() + Duration::from_secs(3));
    let count = AtomicUsize::new(0);
    let result = retry
        .get(
            &MediaUrlPolicy::default(),
            &Url::parse("https://origin.example/").unwrap(),
            Duration::from_secs(1),
            &mut trace,
            async |_: &str, port| {
                if count.fetch_add(1, Ordering::SeqCst) == 0 {
                    Err(io::Error::from(io::ErrorKind::NotFound))
                } else {
                    Ok(vec![SocketAddr::from((Ipv4Addr::LOCALHOST, port))])
                }
            },
        )
        .await;
    assert!(result.is_err());
    assert_eq!(count.load(Ordering::SeqCst), 2);
    assert_eq!(trace.phase, "address_policy");
    assert_eq!(trace.attempt, 2);
}

#[tokio::test]
async fn transient_header_timeout_recovers_and_retry_after_delays_the_second_get() {
    let attempts = Arc::new(AtomicUsize::new(0));
    let seen = attempts.clone();
    let url = serve(Router::new().route(
        "/",
        get(move || {
            let first = seen.fetch_add(1, Ordering::SeqCst) == 0;
            async move {
                if first {
                    std::future::pending::<()>().await;
                }
                "PNG"
            }
        }),
    ))
    .await;
    let policy = MediaUrlPolicy::default()
        .with_trusted_endpoint(&url)
        .unwrap();
    let data = policy
        .download(
            url,
            &host(),
            8,
            Instant::now() + Duration::from_secs(5),
            Duration::from_millis(250),
        )
        .await
        .unwrap();
    assert_eq!(data.bytes(), b"PNG");
    assert_eq!(attempts.load(Ordering::SeqCst), 2);

    let (url, count) = source(&[
        b"HTTP/1.1 429 Busy\r\nRetry-After: 1\r\nContent-Length: 0\r\n\r\n",
        OK,
    ])
    .await;
    let start = Instant::now();
    assert_eq!(
        download(url, start + Duration::from_secs(4))
            .await
            .unwrap()
            .bytes(),
        b"PNG"
    );
    assert!(start.elapsed() >= Duration::from_secs(1));
    assert_eq!(count.load(Ordering::SeqCst), 2);
}

#[tokio::test(start_paused = true)]
async fn cancelling_during_backoff_sends_no_second_lookup() {
    let mut trace = DownloadTrace::current();
    let count = AtomicUsize::new(0);
    let policy = MediaUrlPolicy::default();
    let url = Url::parse("https://origin.example/").unwrap();
    let mut retry = HeaderRetry::new(Instant::now() + Duration::from_secs(5));
    {
        let attempt = retry.get(
            &policy,
            &url,
            Duration::from_secs(1),
            &mut trace,
            async |_: &str, _| {
                count.fetch_add(1, Ordering::SeqCst);
                Err(io::Error::from(io::ErrorKind::NotFound))
            },
        );
        tokio::pin!(attempt);
        assert!(futures::poll!(attempt).is_pending());
    }
    assert_eq!(trace.phase, "retry_backoff");
    tokio::time::advance(Duration::from_secs(5)).await;
    assert_eq!(count.load(Ordering::SeqCst), 1);
}
