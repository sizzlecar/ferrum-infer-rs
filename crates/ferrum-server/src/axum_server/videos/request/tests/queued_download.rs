use super::*;
use crate::axum_server::videos::{registry::Registry, sdk};
use axum::{extract::Path, http::StatusCode, routing::get, Json, Router};
use ferrum_engine::video_generation::{
    VideoOutputGeometry, VideoRequestPreflight, VideoSubmissionIdentity,
};
use tokio::sync::Notify;
use uuid::Uuid;

#[tokio::test]
async fn sdk_job_remains_queryable_while_its_remote_reference_waits_then_fails() {
    verify_queued_reference_failure(StatusCode::NOT_FOUND, "reference_download", false).await;
    verify_queued_reference_failure(
        StatusCode::OK,
        "reference_validation: expected a JPEG, PNG or WebP reference image",
        false,
    )
    .await;
}

#[tokio::test]
async fn draining_preserves_an_accepted_reference_http_body_and_its_real_validation_result() {
    verify_queued_reference_failure(
        StatusCode::OK,
        "reference_validation: expected a JPEG, PNG or WebP reference image",
        true,
    )
    .await;
}

async fn verify_queued_reference_failure(
    source_status: StatusCode,
    failure_stage: &str,
    drain_while_fetching: bool,
) {
    let config = crate::axum_server::videos::tests::config();
    let directory = config.job_directory.clone();
    let jobs = Arc::new(Registry::new(1, &directory, config.retention, 1).unwrap());
    let host = crate::axum_server::videos::tests::host();
    let reached = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let origin = {
        let reached = reached.clone();
        let release = release.clone();
        media_url::tests::serve(Router::new().route(
            "/image",
            get(move || {
                let reached = reached.clone();
                let release = release.clone();
                async move {
                    reached.notify_one();
                    release.notified().await;
                    (source_status, "invalid image")
                }
            }),
        ))
        .await
    };
    let metadata = {
        let jobs = Arc::downgrade(&jobs);
        // Exercise the SDK metadata lookup over HTTP using the same durable registry.
        media_url::tests::serve(Router::new().route(
            "/v1/videos/:id",
            get(move |Path(id): Path<Uuid>| {
                let jobs = jobs.upgrade().unwrap();
                async move { Json(sdk::view(jobs.get(id).unwrap(), true).unwrap()) }
            }),
        ))
        .await
    };
    let (shutdown, closing) = tokio::sync::watch::channel(false);
    let slot = jobs.reserve().unwrap();
    let duration = config.geometry_defaults.duration;
    let ingress = Ingress {
        host: host.clone(),
        config,
        model: "video".into(),
        slot: slot.clone(),
        closing,
        media_urls: media_url::MediaUrlPolicy::default()
            .with_trusted_endpoint(&origin)
            .unwrap(),
    };
    let origin_url = origin.join("image?credential=private-marker").unwrap();
    let preflight: VideoRequestPreflight = Arc::new(|p, _, kinds| {
        assert_eq!(kinds, &[VideoReferenceKind::Image]);
        Ok(VideoOutputGeometry {
            width: p.width,
            height: p.height,
            frames: u64::from(p.num_frames),
            frame_rate: p.frame_rate,
        })
    });
    let submitted = tokio::time::timeout(Duration::from_secs(3), async {
        let submission = ingress.parse(sdk_image_form(&origin_url)).await.unwrap();
        let presentation = sdk::Presentation::from_geometry(
            "video",
            submission.preflight(&preflight).unwrap(),
            true,
            duration,
        );
        jobs.accept(
            VideoSubmissionIdentity::new(None),
            slot,
            submission.parameters().seed,
            presentation,
            None,
            move |_, cancelled| async move {
                submission.resolve(cancelled).await?;
                Ok(|| panic!("a missing reference must fail before engine submission"))
            },
        )
        .unwrap()
    })
    .await
    .expect("acceptance must finish with the origin still blocked");
    let id = submitted.id;
    assert_eq!(sdk::view(submitted, true).unwrap()["status"], "queued");
    tokio::time::timeout(Duration::from_secs(3), reached.notified())
        .await
        .unwrap();
    let endpoint = metadata.join(&format!("v1/videos/{id}")).unwrap();
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let lookup = || async {
        client
            .get(endpoint.clone())
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json::<serde_json::Value>()
            .await
            .unwrap()
    };
    let queued = lookup().await;
    assert_eq!(queued["id"], id.to_string());
    assert_eq!(queued["status"], "queued");
    assert_eq!(queued["model"], "video");
    assert_eq!(queued["seconds"], "1");
    assert_eq!(queued["size"], "32x24");
    assert_eq!(jobs.available_slots(), 0);
    let draining = if drain_while_fetching {
        let waiters = jobs.close();
        shutdown.send_replace(true);
        assert!(matches!(
            jobs.reserve(),
            Err(ServerError::ServiceUnavailable(_))
        ));
        waiters
    } else {
        vec![]
    };
    release.notify_one();
    let failed = tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            let snapshot = lookup().await;
            if snapshot["status"] != "queued" {
                break snapshot;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(failed["id"], id.to_string());
    assert_eq!(failed["status"], "failed");
    assert!(failed["error"]["message"]
        .as_str()
        .unwrap()
        .contains(failure_stage));
    assert!(!failed.to_string().contains("private-marker"));
    assert_eq!(jobs.preparing_jobs(), 0);
    assert_eq!(jobs.available_slots(), 1);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    for task in draining.into_iter().chain(jobs.close()) {
        task.await.unwrap();
    }
    drop(shutdown);
    jobs.clear_retired();
    drop(jobs);
    std::fs::remove_dir_all(directory).unwrap();
}
