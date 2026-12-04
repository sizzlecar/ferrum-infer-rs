mod retry;

use super::*;
use axum::{
    body::{Body, Bytes},
    response::{IntoResponse, Redirect},
    routing::get,
    Router,
};
use ferrum_runtime::{HostMemoryClassLimits, HostMemoryLimits};
use futures::{stream, StreamExt};
use std::{convert::Infallible, net::Ipv4Addr};

pub(in crate::axum_server) async fn serve(router: Router) -> Url {
    let listener = tokio::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .await
        .unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });
    Url::parse(&format!("http://{address}/")).unwrap()
}

fn host() -> HostMemoryAccount {
    HostMemoryAccount::new(
        HostMemoryLimits::new(
            32 * 1024,
            HostMemoryClassLimits {
                input_preprocess_bytes: 32 * 1024,
                output_bytes: 0,
                transfer_staging_bytes: 0,
                weight_backing_bytes: 0,
            },
        )
        .unwrap(),
    )
}
#[test]
fn remote_destinations_and_trusted_prefix_use_the_exact_normalized_origin() {
    for value in [
        "0.0.0.0",
        "100.100.100.200",
        "127.0.0.1",
        "169.254.169.254",
        "172.31.255.255",
        "192.168.1.1",
        "198.18.0.1",
        "224.1.0.2",
        "::1",
        "::ffff:127.0.0.1",
        "64:ff9b::7f00:1",
        "fc00::1",
        "fe80::1",
        "2002:7f00:1::1",
        "2001:db8::1",
        "3fff:123::1",
        "ff02::1",
    ] {
        assert!(!public_unicast(value.parse().unwrap()), "{value}");
    }
    assert!(public_unicast("1.1.1.1".parse().unwrap()));
    assert!(public_unicast("2606:4700:4700::1111".parse().unwrap()));
    let policy = MediaUrlPolicy::default()
        .with_trusted_endpoint(&Url::parse("https://bucket.example:443/assets").unwrap())
        .unwrap();
    assert!(policy
        .trusts(&parse_http("https://bucket.example/assets/my%20video?signature=123").unwrap()));
    for url in [
        "https://bucket.example/assets2/x",
        "https://bucket.example:444/assets/x",
        "https://bucket.example/assets/a%2Fb",
        "http://bucket.example/assets/x",
        "https://bucket.example.other/assets/x",
    ] {
        assert!(!policy.trusts(&parse_http(url).unwrap()));
    }
    for url in [
        "file:///tmp/sample",
        "https://u:p@bucket.example/key",
        "https://bucket.example/key#section",
    ] {
        assert!(parse_http(url).is_err());
    }
}
#[tokio::test]
async fn native_http_honors_redirects_stream_bytes_caps_and_deadlines() {
    let app = Router::new()
        .route(
            "/assets/redirect",
            get(|| async { Redirect::temporary("/assets/bytes") }),
        )
        .route(
            "/assets/bytes",
            get(|| async {
                Body::from_stream(stream::iter([
                    Ok::<_, Infallible>(Bytes::from_static(b"abc")),
                    Ok(Bytes::from_static(b"de")),
                ]))
            }),
        )
        .route(
            "/assets/headers",
            get(|| async { "a larger declared body" }),
        )
        .route(
            "/assets/outside",
            get(|| async { Redirect::temporary("/private") }),
        )
        .route(
            "/assets/loop",
            get(|| async { Redirect::temporary("/assets/loop") }),
        )
        .route(
            "/assets/stall",
            get(|| async { std::future::pending::<String>().await }),
        )
        .route(
            "/assets/stall-body",
            get(|| async {
                Body::from_stream(stream::pending::<Result<Bytes, Infallible>>()).into_response()
            }),
        );
    let base = serve(app).await;
    let policy = MediaUrlPolicy::default()
        .with_trusted_endpoint(&base.join("assets").unwrap())
        .unwrap();
    let host = host();
    let future = || Instant::now() + Duration::from_secs(5);
    assert!(MediaUrlPolicy::default()
        .download(
            base.join("assets/bytes").unwrap(),
            &host,
            32,
            future(),
            Duration::from_secs(3)
        )
        .await
        .is_err());
    let data = policy
        .download(
            base.join("assets/redirect").unwrap(),
            &host,
            5,
            future(),
            Duration::from_secs(3),
        )
        .await
        .unwrap();
    assert_eq!(data.bytes(), b"abcde");
    assert!(host.owns(&data));
    drop(data);
    for (path, limit) in [
        ("assets/bytes", 4),
        ("assets/headers", 4),
        ("assets/outside", 8),
        ("assets/loop", 8),
    ] {
        assert!(policy
            .download(
                base.join(path).unwrap(),
                &host,
                limit,
                future(),
                Duration::from_secs(3)
            )
            .await
            .is_err());
        assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    }
    for path in ["assets/stall", "assets/stall-body"] {
        let error = policy
            .download(
                base.join(path).unwrap(),
                &host,
                8,
                future(),
                Duration::from_millis(50),
            )
            .await
            .unwrap_err();
        assert!(matches!(error, ServerError::RequestTimeout(_)));
    }
    assert!(matches!(
        policy
            .download(
                base.join("assets/stall").unwrap(),
                &host,
                8,
                Instant::now() + Duration::from_millis(20),
                Duration::from_secs(1)
            )
            .await,
        Err(ServerError::RequestTimeout(_))
    ));
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[derive(Default)]
struct MediaEvents(std::sync::Mutex<Vec<std::collections::BTreeMap<String, String>>>);

impl tracing::Subscriber for MediaEvents {
    fn enabled(&self, meta: &tracing::Metadata<'_>) -> bool {
        meta.target() == "ferrum_video_jobs"
    }
    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
    fn event(&self, event: &tracing::Event<'_>) {
        let mut fields = std::collections::BTreeMap::new();
        event.record(
            &mut |field: &tracing::field::Field, value: &dyn std::fmt::Debug| {
                fields.insert(field.name().to_owned(), format!("{value:?}"));
            },
        );
        if fields
            .get("event")
            .is_some_and(|s| s.starts_with("\"reference_http_"))
        {
            self.0.lock().unwrap().push(fields);
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn failed_hops_log_status_or_connection_kind_without_disclosing_the_signed_url() {
    use tokio::io::AsyncWriteExt;
    let listener = tokio::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .await
        .unwrap();
    let broken = Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap();
    let responder = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        read_request(&mut socket).await;
        socket
            .write_all(b"invalid HTTP status line\r\n\r\n")
            .await
            .unwrap();
        socket.shutdown().await.unwrap();
    });
    let missing = serve(Router::new().route(
        "/wait",
        get(|| async { std::future::pending::<String>().await }),
    ))
    .await;
    let events = std::sync::Arc::new(MediaEvents::default());
    let _guard = tracing::subscriber::set_default(events.clone());
    let mut trace = DownloadTrace {
        enabled: true,
        hop: 0,
        ..DownloadTrace::current()
    };
    for base in [broken, missing.clone()] {
        let policy = MediaUrlPolicy::default()
            .with_trusted_endpoint(&base)
            .unwrap();
        let signed = base.join("private-object?signature=secret-value").unwrap();
        policy
            .download_hops(
                signed,
                &host(),
                8,
                &PayloadBudget::new(8),
                Duration::from_secs(2),
                Instant::now() + Duration::from_secs(3),
                &mut trace,
            )
            .await
            .unwrap_err();
    }

    let policy = MediaUrlPolicy::default()
        .with_trusted_endpoint(&missing)
        .unwrap();
    policy
        .download_hops(
            missing.join("wait").unwrap(),
            &host(),
            8,
            &PayloadBudget::new(8),
            Duration::from_millis(50),
            Instant::now() + Duration::from_millis(150),
            &mut trace,
        )
        .await
        .unwrap_err();

    responder.await.unwrap();
    let captured = events.0.lock().unwrap();
    let rows: Vec<_> = captured
        .iter()
        .filter(|row| row["event"] == "\"reference_http_failed\"")
        .collect();
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0]["phase"], "\"send_and_wait_for_headers\"");
    assert_eq!(rows[0]["reason"], "\"transport\"");
    assert_eq!(rows[0]["is_connect"], "false");
    assert_eq!(rows[0]["is_timeout"], "false");
    assert_eq!(rows[1]["http_status"], "404");
    assert_eq!(rows[1]["phase"], "\"response_headers\"");
    assert_eq!(rows[2]["phase"], "\"send_and_wait_for_headers\"");
    assert_eq!(rows[2]["reason"], "\"idle_timeout\"");
    assert!(!rows[2].contains_key("http_status"));
    for row in rows.iter() {
        let text = format!("{row:?}");
        assert!(!["http://", "127.0.0.1", "private-object", "secret-value"]
            .iter()
            .any(|secret| text.contains(secret)));
    }
}

async fn read_request(socket: &mut tokio::net::TcpStream) {
    use tokio::io::{AsyncBufReadExt, BufReader};
    let mut lines = BufReader::new(socket).lines();
    assert!(lines
        .next_line()
        .await
        .unwrap()
        .unwrap()
        .starts_with("GET "));
    while !lines.next_line().await.unwrap().unwrap().is_empty() {}
}

#[tokio::test]
async fn failing_chunked_body_releases_partial_bytes_for_another_download() {
    let attempted = std::sync::Arc::new(tokio::sync::Notify::new());
    let cursor = attempted.clone();
    let origin = serve(
        Router::new()
            .route(
                "/partial",
                get(move || {
                    let notify = cursor.clone();
                    async move {
                        let first =
                            stream::once(async { Ok::<_, Infallible>(Bytes::from_static(b"abc")) });
                        let overflow = stream::once(async move {
                            notify.notified().await;
                            Ok::<_, Infallible>(Bytes::from_static(b"de"))
                        });
                        Body::from_stream(first.chain(overflow))
                    }
                }),
            )
            .route("/valid", get(|| async { "1234" })),
    )
    .await;
    let policy = MediaUrlPolicy::default()
        .with_trusted_endpoint(&origin)
        .unwrap();
    let budget = PayloadBudget::new(4);
    let host = host();
    let deadline = Instant::now() + Duration::from_secs(3);
    let failed = policy.download_with_budget(
        origin.join("partial").unwrap(),
        &host,
        8,
        &budget,
        deadline,
        Duration::from_secs(2),
    );
    let release = async {
        tokio::time::timeout(Duration::from_secs(2), async {
            while budget.0.load(Ordering::Relaxed) != 1 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        attempted.notify_one();
    };
    let (failure, ()) = tokio::join!(failed, release);
    assert!(failure.is_err());
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    let valid = policy
        .download_with_budget(
            origin.join("valid").unwrap(),
            &host,
            4,
            &budget,
            deadline,
            Duration::from_secs(2),
        )
        .await
        .unwrap();
    assert_eq!(valid.bytes(), b"1234");
}
