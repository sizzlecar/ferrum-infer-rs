use super::*;
use serde_json::json;

fn reference(path: impl Into<PathBuf>) -> ImageReference {
    ImageReference {
        path: path.into(),
        encoded_sha256: None,
    }
}

#[tokio::test]
async fn ordered_pngs_use_the_same_bytes_and_positions_across_cli_rounds() {
    let directory = tempfile::tempdir().unwrap();
    let a = reference_bytes();
    let b = validate_image_response_with_png(
        sized_body("2x1").as_bytes(),
        2,
        1,
        &ImageResponseLimits::default(),
    )
    .unwrap()
    .into_parts()
    .1;
    std::fs::write(directory.path().join("a.png"), &a).unwrap();
    std::fs::write(directory.path().join("b.png"), &b).unwrap();
    let data_path = directory.path().join("dataset.json");
    let output = directory.path().join("report.json");
    let mut data = tests::dataset(4);
    data.schema_version = 4;
    data.mode = ImageRequestMode::EditMany {
        images: vec![reference("a.png"), reference("b.png")],
    };
    data.samples[0].mode = Some(ImageRequestMode::Generate);
    data.samples[1].mode = Some(edit_mode("a.png".into(), Some(sha256(&a))));
    data.samples[2].mode = Some(ImageRequestMode::EditMany {
        images: vec![reference("b.png"), reference("a.png"), reference("b.png")],
    });
    let original = serde_json::to_vec(&data).unwrap();
    std::fs::write(&data_path, &original).unwrap();
    let calls = MixedCalls::default();
    let (url, _server) = tests::serve(
        Router::new()
            .route("/v1/images/generations", post(mixed_generate))
            .route("/v1/images/edits", post(mixed_edit))
            .with_state(calls.clone()),
    )
    .await;
    let retained = a.len() + b.len();
    let largest_upload = retained + b.len();
    let command = tests::TestCli::try_parse_from([
        "bench-images",
        "--endpoint",
        &url,
        "--edit-endpoint",
        &url.replace("/generations", "/edits"),
        "--model",
        "fixture",
        "--server-config",
        "CPU protocol fixture",
        "--dataset",
        data_path.to_str().unwrap(),
        "--output",
        output.to_str().unwrap(),
        "--concurrency",
        "2",
        "--repetitions",
        "1",
        "--warmup-repetitions",
        "1",
        "--maximum-reference-images-per-request",
        "3",
        "--maximum-request-reference-image-bytes",
        &largest_upload.to_string(),
        "--maximum-total-reference-image-bytes",
        &retained.to_string(),
    ])
    .unwrap()
    .command;
    execute_inner(command).await.unwrap();

    let report: serde_json::Value =
        serde_json::from_slice(&std::fs::read(output).unwrap()).unwrap();
    assert_eq!(report["schema_version"], 4);
    assert_eq!(report["dataset_file_sha256"], sha256(&original));
    assert_eq!(report["retained_reference_image_bytes"], retained);
    assert!(report.get("sample_reference_indices").is_none());
    assert_eq!(
        report["sample_references"],
        json!([
            {"indices":[], "encoded_bytes":0},
            {"indices":[0], "encoded_bytes":a.len()},
            {"indices":[1,0,1], "encoded_bytes":largest_upload},
            {"indices":[0,1], "encoded_bytes":retained}
        ])
    );
    let pinned: ImageDataset = serde_json::from_value(report["dataset"].clone()).unwrap();
    assert_eq!(pinned.fingerprint().unwrap(), report["dataset_sha256"]);
    for (index, bytes) in [&a, &b].into_iter().enumerate() {
        assert_eq!(report["reference_images"][index]["png_bytes"], bytes.len());
        assert_eq!(
            report["reference_images"][index]["png_sha256"],
            sha256(bytes)
        );
    }
    let expected = [
        vec![],
        vec![sha256(&a)],
        vec![sha256(&b), sha256(&a), sha256(&b)],
        vec![sha256(&a), sha256(&b)],
    ];
    let calls = calls.lock().unwrap();
    for (sample, hashes) in pinned.samples.iter().zip(expected) {
        let parts = sample.effective_mode(&pinned.mode).references();
        assert_eq!(
            parts
                .iter()
                .map(|image| image.encoded_sha256.clone().unwrap())
                .collect::<Vec<_>>(),
            hashes
        );
        let matches: Vec<_> = calls.iter().filter(|call| call.1 == sample.seed).collect();
        assert_eq!(matches.len(), 2);
        assert!(matches
            .iter()
            .all(|call| call.0 == hashes.is_empty() && call.3 == hashes));
    }
    let endpoint = &report["endpoints"][0];
    let groups = endpoint["measured_workloads"].as_array().unwrap();
    let mut counts: Vec<_> = groups
        .iter()
        .map(|group| group["reference_count"].as_u64().unwrap())
        .collect();
    counts.sort_unstable();
    assert_eq!(counts, [0, 1, 2, 3]);
    assert_eq!(endpoint["measured"]["succeeded"], 4);
}

#[tokio::test]
async fn preflight_checks_every_occurrence_and_blocks_all_dispatch_on_failure() {
    let directory = tempfile::tempdir().unwrap();
    let png = reference_bytes();
    let path = directory.path().join("ref.png");
    std::fs::write(&path, &png).unwrap();
    let mut data = tests::dataset(2);
    data.schema_version = 4;
    data.samples[1].mode = Some(ImageRequestMode::EditMany {
        images: vec![reference(&path), reference(&path)],
    });
    let calls = MixedCalls::default();
    let (url, _server) = tests::serve(
        Router::new()
            .route("/v1/images/generations", post(mixed_generate))
            .route("/v1/images/edits", post(mixed_edit))
            .with_state(calls.clone()),
    )
    .await;
    let mut config = tests::config(url.clone());
    config.endpoints[0].edit_url = Some(url.replace("/generations", "/edits"));
    config.maximum_total_reference_image_bytes = png.len();
    config.maximum_request_reference_image_bytes = png.len() * 2;
    config.maximum_reference_images_per_request = 2;
    config.validate(&data).unwrap();

    let mut short = config.clone();
    short.maximum_reference_images_per_request = 1;
    assert!(run_benchmark(short, data.clone()).await.is_err());
    let mut short = config.clone();
    short.maximum_request_reference_image_bytes -= 1;
    assert!(run_benchmark(short, data.clone()).await.is_err());
    let mut short = config.clone();
    short.maximum_total_reference_image_bytes -= 1;
    assert!(run_benchmark(short, data.clone()).await.is_err());
    let mut bad_hash = data.clone();
    bad_hash.samples[1].mode.as_mut().unwrap().references_mut()[1].encoded_sha256 =
        Some("0".repeat(64));
    assert!(run_benchmark(config.clone(), bad_hash).await.is_err());
    assert!(calls.lock().unwrap().is_empty());
    let report = run_benchmark(config, data).await.unwrap();
    assert_eq!(report.retained_reference_image_bytes, Some(png.len()));
    assert_eq!(report.sample_references[1].encoded_bytes, 2 * png.len());
    assert_eq!(report.sample_references[1].indices, [0, 0]);
    assert_eq!(report.endpoints[0].measured.errors, 0);
}
