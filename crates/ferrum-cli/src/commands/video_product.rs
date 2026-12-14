//! Video entrypoints use the same model composition and iterative service.
use anyhow::{ensure, Context};
use clap::{parser::ValueSource, ArgMatches, Args, ValueEnum};
use std::{
    any::Any,
    fmt,
    path::{Path, PathBuf},
};

mod configuration;
mod directory;
mod document;
mod execution;
mod media;
mod preset;
#[cfg(test)]
mod source_tests;
#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum VideoPreset {
    /// Comfy layout with the Wan Animate-2 distilled DiT, UMT5, CLIP Vision and VAE.
    #[value(name = "wan-animate-2-rtx5090")]
    WanAnimate2Rtx5090,
}

#[derive(Clone, Debug)]
pub enum VideoSource {
    ExplicitConfig(PathBuf),
    FastH3 {
        root: PathBuf,
        output: Option<PathBuf>,
    },
    WanAnimate2 {
        root: PathBuf,
        output: Option<PathBuf>,
    },
}

impl VideoSource {
    pub(crate) fn resolve(
        model: Option<&str>,
        config: Option<&Path>,
        preset: Option<VideoPreset>,
        output: Option<&Path>,
    ) -> anyhow::Result<Option<Self>> {
        if let Some(path) = config {
            ensure!(
                model.is_none() && preset.is_none() && output.is_none(),
                "--video-config supplies the model, preset and output directory; omit MODEL, --video-preset and --video-output-dir"
            );
            return Ok(Some(Self::ExplicitConfig(path.to_owned())));
        }
        if let Some(path) = output {
            ensure!(
                path.is_absolute(),
                "--video-output-dir requires an absolute path"
            );
        }
        let output = output.map(Path::to_owned);
        if let Some(VideoPreset::WanAnimate2Rtx5090) = preset {
            let root =
                PathBuf::from(model.context("--video-preset requires a local MODEL directory")?);
            ensure!(root.is_dir(), "expected a local Wan model root containing diffusion_models, text_encoders, clip_vision and vae: {}", root.display());
            return Ok(Some(Self::WanAnimate2 { root, output }));
        }
        if let Some(root) = model.map(Path::new).filter(|p| p.is_dir()) {
            // A broken declaration must not fall through to a model download.
            let fast = declaration_present(root, "fastvideo_inference.json")?;
            if declaration_present(root, "modular_model_index.json")? {
                let index = root.join("modular_model_index.json");
                if !fast {
                    // Preserve the image metadata boundary before peeking at
                    // the index. FastH3 checkpoints can use HF cache links.
                    let target = index
                        .canonicalize()
                        .with_context(|| format!("resolve {}", index.display()))?;
                    ensure!(
                        target.starts_with(root.canonicalize()?),
                        "metadata {} resolves outside its model directory",
                        index.display()
                    );
                }
                let companion = directory::is_fast_h3_index(&index)?;
                ensure!(!companion || fast,
                    "{} declares the H3 video pipeline but fastvideo_inference.json is missing. Restore the complete FastH3 reference checkpoint or use --video-config FILE",
                    index.display());
                ensure!(!fast || companion,
                    "conflicting declarations in fastvideo_inference.json and {}. Select --image-config or --video-config explicitly",
                    index.display());
            }
            if fast {
                ensure!(!declaration_present(root, "model_index.json")?,
                    "conflicting fastvideo_inference.json and model_index.json in {}. Select --image-config or --video-config explicitly",
                    root.display());
                return Ok(Some(Self::FastH3 {
                    root: root.to_owned(),
                    output,
                }));
            }
        }
        ensure!(
            output.is_none(),
            "--video-output-dir requires a FastH3 model directory or --video-preset"
        );
        Ok(None)
    }
}

fn declaration_present(root: &Path, name: &str) -> anyhow::Result<bool> {
    let path = root.join(name);
    match std::fs::symlink_metadata(&path) {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e).with_context(|| format!("inspect video source {}", path.display())),
    }
}

#[derive(Debug, Default, Args)]
pub struct VideoProductArgs {
    /// Video model configuration or an RTX 5090 preset.
    #[arg(long, value_name = "JSON")]
    pub video_config: Option<PathBuf>,
    /// Select a video pipeline in a shared local model directory.
    #[arg(long, value_enum, conflicts_with = "video_config")]
    pub video_preset: Option<VideoPreset>,
}

#[derive(Debug, Default, Args)]
pub struct VideoRunArgs {
    #[command(flatten)]
    pub product: VideoProductArgs,
    /// Exact video frame count. The selected video family supplies its default.
    #[arg(long)]
    pub num_frames: Option<u32>,
    /// Integer video frame rate. The selected video family supplies its default.
    #[arg(long)]
    pub fps: Option<u32>,
    /// Ordered reference, such as image=FILE.jpg, video=FILE.mp4 or audio=FILE.wav (32 kHz).
    /// Repeat to mix media or use --image for image inputs.
    #[arg(long = "reference", value_name = "KIND=FILE", conflicts_with = "image")]
    pub references: Vec<VideoReferencePath>,
    /// Motion-branch controls as JSON. continue_motion accepts a PNG, JPEG or WebP file path.
    #[arg(long, value_name="JSON", value_parser=parse_motion)]
    pub motion_control: Option<ferrum_engine::video_generation::VideoMotionControl<PathBuf>>,
}

fn parse_motion(
    value: &str,
) -> Result<ferrum_engine::video_generation::VideoMotionControl<PathBuf>, String> {
    serde_json::from_str(value).map_err(|error| error.to_string())
}

#[derive(Debug, Clone)]
pub struct VideoReferencePath {
    pub kind: ferrum_engine::video_generation::VideoReferenceKind,
    pub path: PathBuf,
}
impl std::str::FromStr for VideoReferencePath {
    type Err = String;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        use ferrum_engine::video_generation::VideoReferenceKind;
        let (kind, path) = value
            .split_once('=')
            .ok_or("expected image=FILE, video=FILE or audio=FILE")?;
        let kind = match kind {
            "image" => VideoReferenceKind::Image,
            "audio" => VideoReferenceKind::Audio,
            "video" => VideoReferenceKind::Video,
            _ => return Err("supported reference types are image, video and audio".into()),
        };
        if path.is_empty() {
            return Err("reference path must not be empty".into());
        }
        Ok(Self {
            kind,
            path: path.into(),
        })
    }
}

/// Only controls implemented by this product can be explicitly selected.
/// Text defaults do not silently alter the video inference configuration.
pub fn validate_cli_matches(
    definition: &clap::Command,
    matches: &ArgMatches,
) -> anyhow::Result<bool> {
    let Some((command, args)) = matches.subcommand() else {
        return Ok(false);
    };
    if !matches!(command, "run" | "serve") {
        return Ok(false);
    }
    let model = args
        .try_get_one::<String>("model")
        .ok()
        .flatten()
        .or_else(|| args.try_get_one::<String>("model_option").ok().flatten());
    let source = VideoSource::resolve(
        model.map(String::as_str),
        args.try_get_one::<PathBuf>("video_config")
            .ok()
            .flatten()
            .map(PathBuf::as_path),
        args.try_get_one::<VideoPreset>("video_preset")
            .ok()
            .flatten()
            .copied(),
        args.try_get_one::<PathBuf>("video_output_dir")
            .ok()
            .flatten()
            .map(PathBuf::as_path),
    )?;
    let Some(source) = source else {
        for (id, flag) in [
            ("num_frames", "--num-frames"),
            ("fps", "--fps"),
            ("references", "--reference"),
            ("motion_control", "--motion-control"),
        ] {
            ensure!(
                !args.try_contains_id(id).unwrap_or(false)
                    || args.value_source(id) != Some(ValueSource::CommandLine),
                "{flag} requires a video model directory, --video-preset or --video-config"
            );
        }
        return Ok(false);
    };
    if matches!(source, VideoSource::FastH3 { .. }) {
        ensure!(
            !args.try_contains_id("motion_control").unwrap_or(false),
            "--motion-control is unsupported by FastH3"
        );
    }
    let allowed = match command {
        "run" => &[
            "video_config",
            "model",
            "video_preset",
            "prompt",
            "output",
            "image",
            "references",
            "motion_control",
            "width",
            "height",
            "seed",
            "num_frames",
            "fps",
            "verbose",
        ][..],
        "serve" => &[
            "video_config",
            "model",
            "model_option",
            "video_preset",
            "video_output_dir",
            "host",
            "port",
            "served_model_name",
            "api_key",
            "verbose",
        ][..],
        _ => unreachable!(),
    };
    let definition = definition
        .find_subcommand(command)
        .ok_or_else(|| anyhow::anyhow!("missing {command} command definition"))?;
    for argument in definition.get_arguments() {
        let id = argument.get_id().as_str();
        anyhow::ensure!(
            args.value_source(id) != Some(ValueSource::CommandLine) || allowed.contains(&id),
            "video generation does not support explicitly supplied option {id}; configure its declared video product fields"
        );
    }
    Ok(true)
}

pub struct VideoRunRequest<T = PathBuf> {
    pub config: T,
    pub prompt: String,
    pub motion_control: Option<ferrum_engine::video_generation::VideoMotionControl<PathBuf>>,
    pub seed: u64,
    pub geometry: ferrum_engine::video_generation::VideoGeometryOverrides,
    pub references: Vec<VideoReferencePath>,
    pub destination: PathBuf,
}

pub async fn execute_run(request: VideoRunRequest) -> Result<(), VideoProductError> {
    execute_run_source(VideoRunRequest {
        config: VideoSource::ExplicitConfig(request.config),
        prompt: request.prompt,
        motion_control: request.motion_control,
        seed: request.seed,
        geometry: request.geometry,
        references: request.references,
        destination: request.destination,
    })
    .await
}

pub(super) async fn execute_run_source(
    request: VideoRunRequest<VideoSource>,
) -> Result<(), VideoProductError> {
    execution::run(request).await
}

pub async fn execute_serve(
    config: PathBuf,
    host: String,
    port: u16,
    aliases: Vec<String>,
    api_key: Option<ferrum_server::ApiKey>,
) -> Result<(), VideoProductError> {
    execute_serve_with_storage(
        VideoSource::ExplicitConfig(config),
        host,
        port,
        aliases,
        api_key,
        None,
    )
    .await
}

pub(super) async fn execute_serve_with_storage(
    config: VideoSource,
    host: String,
    port: u16,
    aliases: Vec<String>,
    api_key: Option<ferrum_server::ApiKey>,
    storage: Option<&ferrum_server::storage::S3StorageConfig>,
) -> Result<(), VideoProductError> {
    let storage = storage
        .map(ferrum_server::storage::S3ObjectStore::new)
        .transpose()
        .map_err(anyhow::Error::from)?;
    execution::serve(config, host, port, aliases, api_key, storage).await
}

/// Keep original model/worker/codec retirement owners alive through reporting.
pub enum VideoProductError {
    Configuration(anyhow::Error),
    Retained {
        diagnostic: String,
        owner: Box<dyn Any + Send>,
    },
}
impl VideoProductError {
    fn retain<T: Any + Send>(diagnostic: impl Into<String>, owner: T) -> Self {
        Self::Retained {
            diagnostic: diagnostic.into(),
            owner: Box::new(owner),
        }
    }
    fn retain_error<E: fmt::Display + Send + 'static>(stage: &'static str, error: E) -> Self {
        let owner = Box::new(error);
        let diagnostic =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| format!("{stage}: {owner}")))
                .unwrap_or_else(|_| format!("{stage} failed; original error owner retained"));
        Self::Retained { diagnostic, owner }
    }
}
impl From<anyhow::Error> for VideoProductError {
    fn from(error: anyhow::Error) -> Self {
        Self::Configuration(error)
    }
}
impl fmt::Display for VideoProductError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Configuration(error) => write!(f, "{error:#}"),
            Self::Retained { diagnostic, .. } => f.write_str(diagnostic),
        }
    }
}
impl fmt::Debug for VideoProductError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}
impl std::error::Error for VideoProductError {}
