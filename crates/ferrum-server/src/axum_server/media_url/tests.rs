use super::*;
use axum::{
    body::{Body, Bytes},
    response::{IntoResponse, Redirect},
    routing::get,
    Router,
};
use ferrum_runtime::{HostMemoryClassLimits, HostMemoryLimits};
use futures::stream;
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
