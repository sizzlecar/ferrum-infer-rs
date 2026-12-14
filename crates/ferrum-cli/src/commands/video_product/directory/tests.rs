use super::super::{execution, VideoRunRequest};
use super::*;
use ferrum_engine::video_generation::VideoReferenceKind;
use std::fs::File;

#[test]
fn fast_h3_uses_declared_reference_model_and_the_shipped_budgets() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("renamed");
    fs::create_dir(&root).unwrap();
    let output = dir.path().join("results");
    let doc = VideoProductDocument::fast_h3_directory(&root, &output).unwrap();
    let product = doc.product().unwrap();
    assert_eq!(product.output.directory, output);
    assert_eq!(product.serving.max_num_seqs, Some(2));
    assert_eq!(product.defaults.num_frames, 124);
    assert_eq!(doc.cuda().device_bytes, 29u64 << 30);
    let VideoProductDocument::FastH3(config) = doc else {
        panic!()
    };
    let paths = config.source.paths();
    assert_eq!(
        paths.transformer_config,
        root.join("transformer_ref/config.json")
    );
    let error = assets::components(&paths).unwrap_err();
    assert!(error
        .to_string()
        .contains("transformer_ref/nvfp4_weights.safetensors"));
    assert!(!output.exists());
}

#[tokio::test]
async fn invalid_fast_h3_contract_fails_on_all_three_entrypoints_before_writes() {
    let dir = tempfile::tempdir().unwrap();
    let output = dir.path().join("results");
    let root = dir.path().to_owned();
    let marker = root.join("fastvideo_inference.json");
    fs::write(&marker, b"{").unwrap();
    let source = VideoSource::FastH3 {
        root,
        output: Some(output.clone()),
    };
    let run = VideoRunRequest {
        config: source.clone(),
        prompt: "hello".into(),
        motion_control: None,
        seed: 42,
        geometry: Default::default(),
        references: Vec::new(),
        destination: output.join("preview.mp4"),
    };
    let errors = [
        source.diagnose().await.unwrap_err().to_string(),
        execution::run(run).await.unwrap_err().to_string(),
        execution::serve(source.clone(), "127.0.0.1".into(), 0, vec![], None, None)
            .await
            .unwrap_err()
            .to_string(),
    ];
    for error in errors {
        assert!(error.contains("fastvideo_inference.json"), "{error}");
        assert!(error.contains("--video-config"), "{error}");
    }
    fs::write(marker, br#"{"schema":"fasth3-inference-contract-v1","model_type":"ref2va","transformer_component":"transformer_ref"}"#).unwrap();
    let error = source.diagnose().await.unwrap_err().to_string();
    assert!(error.contains("transformer_ref/config.json"), "{error}");
    assert!(!output.exists());
}

#[test]
fn wan_selects_all_four_components_by_role_and_preserves_geometry() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let output = root.join("output");
    let source = VideoSource::WanAnimate2 {
        root: root.to_owned(),
        output: Some(output.clone()),
    };
    fs::write(root.join("unrelated.safetensors"), b"x").unwrap();
    for component in [
        "diffusion_models/wan_animate_2_distill_int8_convrot.safetensors",
        "text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        "clip_vision/clip_vision_h.safetensors",
        "vae/Wan2_1_VAE_bf16.safetensors",
    ] {
        let error = source.document(Usage::Doctor).err().unwrap().to_string();
        assert!(error.contains(component), "{error}");
        assert!(error.contains("--video-config"), "{error}");
        let path = root.join(component);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, b"incompatible checkpoint").unwrap();
    }
    let doc = source.document(Usage::Serve).unwrap();
    let product = doc.product().unwrap();
    assert_eq!(product.output.directory.parent(), Some(output.as_path()));
    let doctor = source.document(Usage::Doctor).unwrap();
    assert_eq!(
        doctor.product().unwrap().output.directory,
        product.output.directory
    );
    assert_eq!(product.serving.max_num_seqs, Some(1));
    assert_eq!(product.defaults.num_frames, 81);
    assert!(product.service.ingress().supports_motion_control);
    assert!(doc
        .check_assets()
        .unwrap_err()
        .to_string()
        .contains("clip_vision_h.safetensors"));
    let run = source.document(Usage::Run).unwrap();
    assert_eq!(
        run.product().unwrap().output.directory,
        std::env::temp_dir().canonicalize().unwrap()
    );
    assert!(!output.exists());
}

#[tokio::test]
async fn services_require_a_probe_for_driving_video_but_allow_still_inputs() {
    let dir = tempfile::tempdir().unwrap();
    let fast = VideoProductDocument::fast_h3_directory(dir.path(), dir.path()).unwrap();
    let wan = VideoProductDocument::wan_directory(dir.path(), dir.path()).unwrap();
    let ffmpeg = std::env::current_exe().unwrap();
    let missing = dir.path().join("private-tool");
    let tools = check_service_tools(&fast, &ffmpeg, &missing).await.unwrap();
    assert!(check_service_tools(&wan, &ffmpeg, &missing).await.is_err());
    tools
        .check_http_input([VideoReferenceKind::Image].into_iter())
        .unwrap();
    let error = tools
        .check_http_input([VideoReferenceKind::Video].into_iter())
        .unwrap_err();
    assert!(error.to_string().contains("ffprobe"));
    assert!(!error.to_string().contains("private-tool"));
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        let bad = Path::new("/usr/bin/false");
        let tools = check_service_tools(&fast, bad, bad).await.unwrap();
        assert!(tools
            .check_http_input([VideoReferenceKind::Video].into_iter())
            .is_err());
        tools
            .check_http_input([VideoReferenceKind::Image].into_iter())
            .unwrap();
        assert!(check_service_tools(&wan, bad, bad).await.is_err());
    }
}

#[test]
fn result_identity_is_stable_and_scoped_by_source_and_preset() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let output = results::select(&root, "a", None).unwrap();
    assert_eq!(
        results::select(&root.join(".").canonicalize().unwrap(), "a", None).unwrap(),
        output
    );
    assert_ne!(results::select(&root, "b", None).unwrap(), output);
    assert_ne!(
        results::select(&root.join("other"), "a", None).unwrap(),
        output
    );
    let custom = results::select(&root, "a", Some(&root)).unwrap();
    assert_eq!(custom, root.join(output.file_name().unwrap()));
    assert_ne!(results::select(&root, "b", Some(&root)).unwrap(), custom);
    assert_ne!(
        results::select(&root.join("other"), "a", Some(&root)).unwrap(),
        custom
    );
    assert!(results::select(&root, "a", Some(Path::new("relative"))).is_err());
}

#[test]
fn shared_base_keeps_existing_json_and_other_models_jobs_separate() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let base = root.join("results");
    let json = root.join("preset.json");
    fs::write(
        &json,
        serde_json::json!({
            "preset": "rtx5090_ref2va_v1",
            "model_directory": root,
            "output_directory": base,
        })
        .to_string(),
    )
    .unwrap();
    let explicit = VideoSource::ExplicitConfig(json)
        .document(Usage::Serve)
        .unwrap();
    assert_eq!(explicit.product().unwrap().output.directory, base);
    let first = results::select(&root, "rtx5090_ref2va_v1", Some(&base)).unwrap();
    let second = results::select(&root, "wan-animate-2-rtx5090", Some(&base)).unwrap();
    let first_store = first.join(JOB_DIRECTORY);
    fs::create_dir_all(&first_store).unwrap();
    let lock = File::create(first_store.join(".lock")).unwrap();
    lock.try_lock().unwrap();
    assert!(results::inspect(&first).is_err());
    results::inspect(&second).unwrap();
    drop(lock);
    assert!(!second.join(JOB_DIRECTORY).exists());
    assert!(!base.join(JOB_DIRECTORY).exists());
}

#[test]
fn service_detects_busy_store_without_creating_or_recovering_jobs() {
    let dir = tempfile::tempdir().unwrap();
    let output = dir.path().join("output");
    results::inspect(&output).unwrap();
    assert!(!output.exists());
    let store = output.join(JOB_DIRECTORY);
    fs::create_dir_all(&store).unwrap();
    let lock = File::create(store.join(".lock")).unwrap();
    lock.try_lock().unwrap();
    // Model a parallel test's fork retaining the same open file description
    // until exec. The duplicate stays alive across the second probe.
    #[cfg(unix)]
    let _inherited = lock.try_clone().unwrap();
    assert!(results::inspect(&output).is_err());
    lock.unlock().unwrap();
    drop(lock);
    results::inspect(&output).unwrap();
    assert!(!store.join(".owner").exists());
}

#[cfg(unix)]
#[test]
fn output_rejects_read_only_parents_and_symlinked_job_stores() {
    use std::os::unix::fs::{symlink, PermissionsExt};
    let dir = tempfile::tempdir().unwrap();
    let output = dir.path().join("output");
    fs::create_dir(&output).unwrap();
    fs::set_permissions(&output, fs::Permissions::from_mode(0o555)).unwrap();
    assert!(results::inspect(&output.join("jobs")).is_err());
    fs::set_permissions(&output, fs::Permissions::from_mode(0o700)).unwrap();
    symlink(dir.path(), output.join(JOB_DIRECTORY)).unwrap();
    assert!(results::inspect(&output).is_err());
}
