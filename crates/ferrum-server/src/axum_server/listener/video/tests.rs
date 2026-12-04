use super::*;
use axum::{
    body::{Body, Bytes},
    routing::get,
};
use std::convert::Infallible;
#[tokio::test]
async fn responsive_tcp_reader_receives_the_complete_body_during_shutdown() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (done, jobs_done) = tokio::sync::oneshot::channel();
    let app = Router::new().route(
        "/video",
        get(|| async {
            Body::from_stream(async_stream::stream! {
                for index in 0u8..12 {
                    yield Ok::<_,Infallible>(Bytes::from(vec![index; 2048]));
                    tokio::time::sleep(Duration::from_millis(70)).await;
                }
            })
        }),
    );
    let server = tokio::spawn(serve(
        listener,
        app,
        Duration::from_millis(300),
        async move {
            jobs_done.await.unwrap();
        },
    ));
    let response = reqwest::get(format!("http://{addr}/video"))
        .await
        .unwrap()
        .error_for_status()
        .unwrap();
    done.send(()).unwrap();
    let received = tokio::time::timeout(Duration::from_secs(5), response.bytes())
        .await
        .unwrap()
        .unwrap();
    let expected: Vec<u8> = (0u8..12)
        .flat_map(|index| std::iter::repeat_n(index, 2048))
        .collect();
    assert_eq!(received, expected);
    server.await.unwrap();
}
