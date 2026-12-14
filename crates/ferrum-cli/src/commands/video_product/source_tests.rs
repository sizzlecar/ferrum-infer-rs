use super::{VideoPreset, VideoSource};
use std::{fs, path::Path};

fn validate(arguments: &[&str]) -> anyhow::Result<()> {
    use crate::commands::{run::RunCliCommand, serve::ServeCliCommand};
    use clap::{Args, Command};
    let cli = Command::new("ferrum")
        .subcommand(RunCliCommand::augment_args(Command::new("run")))
        .subcommand(ServeCliCommand::augment_args(Command::new("serve")));
    let matches = cli.clone().try_get_matches_from(arguments)?;
    crate::commands::image_product::validate_cli_matches(&cli, &matches)
}

#[test]
fn direct_video_sources_allow_request_fields_and_service_storage() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().to_str().unwrap();
    let output = dir.path().join("spool");
    let store = output.to_str().unwrap();
    let wan = "wan-animate-2-rtx5090";
    validate(&[
        "ferrum",
        "run",
        root,
        "--video-preset",
        wan,
        "--reference",
        "image=pic.png",
        "--reference",
        "video=move.mp4",
        "--num-frames",
        "81",
        "--fps",
        "24",
    ])
    .unwrap();
    validate(&[
        "ferrum",
        "serve",
        "--model",
        root,
        "--video-preset",
        wan,
        "--video-output-dir",
        store,
    ])
    .unwrap();
    assert!(validate(&["ferrum", "serve", "--video-preset", wan]).is_err());
    assert!(validate(&[
        "ferrum",
        "serve",
        root,
        "--video-preset",
        wan,
        "--video-output-dir",
        "relative"
    ])
    .is_err());
    assert!(!output.exists());

    fs::write(dir.path().join("fastvideo_inference.json"), "{}").unwrap();
    validate(&[
        "ferrum",
        "run",
        root,
        "--reference",
        "image=pic.png",
        "--fps",
        "24",
    ])
    .unwrap();
    validate(&["ferrum", "serve", root, "--video-output-dir", store]).unwrap();
    for flag in ["--image-config", "--video-config", "--max-tokens"] {
        assert!(validate(&["ferrum", "run", root, flag, "1"]).is_err());
    }
    assert!(!output.exists());
}

#[test]
fn fast_h3_allows_its_companion_index_but_rejects_conflicts_and_corruption() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().to_str();
    let resolve = || VideoSource::resolve(root, None, None, None);
    assert!(resolve().unwrap().is_none());
    fs::write(dir.path().join("fastvideo_inference.json"), "{").unwrap();
    // Deeper metadata validation belongs to the selected pipeline.
    assert!(matches!(
        resolve().unwrap(),
        Some(VideoSource::FastH3 { .. })
    ));
    let index = dir.path().join("modular_model_index.json");
    fs::write(&index, r#"{"_class_name":"MiniMaxH3ModularPipeline"}"#).unwrap();
    assert!(matches!(
        resolve().unwrap(),
        Some(VideoSource::FastH3 { .. })
    ));
    let fast = dir.path().join("fastvideo_inference.json");
    fs::remove_file(&fast).unwrap();
    assert!(resolve()
        .unwrap_err()
        .to_string()
        .contains("fastvideo_inference.json"));
    fs::write(fast, "{}").unwrap();
    let qwen = dir.path().join("model_index.json");
    fs::write(&qwen, "{}").unwrap();
    assert!(resolve()
        .unwrap_err()
        .to_string()
        .contains("model_index.json"));
    fs::remove_file(qwen).unwrap();
    for declaration in ["{", r#"{"_class_name":"PH3ImageModularPipeline"}"#] {
        fs::write(&index, declaration).unwrap();
        let error = resolve().unwrap_err().to_string();
        assert!(error.contains("modular_model_index.json"), "{error}");
    }
    assert!(VideoSource::resolve(root, None, Some(VideoPreset::WanAnimate2Rtx5090), None).is_ok());
}

#[test]
#[cfg(unix)]
fn video_detection_respects_image_metadata_boundaries() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("model");
    fs::create_dir(&root).unwrap();
    let outside = dir.path().join("external.json");
    fs::write(&outside, r#"{"_class_name":"MiniMaxH3ModularPipeline"}"#).unwrap();
    std::os::unix::fs::symlink(outside, root.join("modular_model_index.json")).unwrap();
    let resolve = || VideoSource::resolve(root.to_str(), None, None, None);
    assert!(resolve().unwrap_err().to_string().contains("outside"));
    fs::write(root.join("fastvideo_inference.json"), "{}").unwrap();
    assert!(matches!(
        resolve().unwrap(),
        Some(VideoSource::FastH3 { .. })
    ));
}

#[test]
fn exclusive_sources_and_non_video_flags_are_checked_before_execution() {
    let config = Some(Path::new("explicit.json"));
    assert!(matches!(
        VideoSource::resolve(None, config, None, None).unwrap(),
        Some(VideoSource::ExplicitConfig(_))
    ));
    assert!(
        VideoSource::resolve(None, config, Some(VideoPreset::WanAnimate2Rtx5090), None).is_err()
    );
    assert!(VideoSource::resolve(None, config, None, Some(Path::new("output"))).is_err());
    for (name, value) in [
        ("--reference", "image=pic.png"),
        ("--fps", "24"),
        ("--num-frames", "81"),
    ] {
        assert!(validate(&["ferrum", "run", "text", name, value]).is_err());
        assert!(validate(&["ferrum", "run", "--image-config", "image.json", name, value]).is_err());
    }
    let dir = tempfile::tempdir().unwrap();
    assert!(validate(&[
        "ferrum",
        "serve",
        "text",
        "--video-output-dir",
        dir.path().to_str().unwrap()
    ])
    .is_err());
}
