//! Resolve host executables once, keeping input decoding optional.
use anyhow::{ensure, Context, Result};
use ferrum_engine::video_generation::VideoReferenceKind;
use std::{
    env,
    ffi::OsStr,
    path::{Path, PathBuf},
    process::Stdio,
    time::Duration,
};
use tokio::{io::AsyncReadExt, process::Command};

fn executable(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::{ffi::CString, os::unix::ffi::OsStrExt};
        CString::new(path.as_os_str().as_bytes()).is_ok_and(|name| {
            // access reads the NUL-terminated path only for this call.
            unsafe { libc::access(name.as_ptr(), libc::X_OK) == 0 }
        })
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn find(name: &str, search: Option<&OsStr>) -> Option<PathBuf> {
    env::split_paths(search?)
        .filter(|p| p.is_absolute())
        .map(|p| p.join(name))
        .find(|p| executable(p))
}

const FFMPEG: &str = if cfg!(windows) {
    "ffmpeg.exe"
} else {
    "ffmpeg"
};
const FFPROBE: &str = if cfg!(windows) {
    "ffprobe.exe"
} else {
    "ffprobe"
};

pub(super) fn output_ffmpeg(explicit: Option<&Path>, search: Option<&OsStr>) -> Result<PathBuf> {
    if let Some(path) = explicit {
        ensure!(path.is_absolute(), "output.ffmpeg must be an absolute path");
        ensure!(
            executable(path),
            "output.ffmpeg is not executable: {}",
            path.display()
        );
        return Ok(path.to_owned());
    }
    find(FFMPEG, search).context("MP4 output requires FFmpeg with libx264 and AAC; install it on PATH or set output.ffmpeg to its absolute executable path")
}

pub(super) fn reference_tools(
    output_ffmpeg: &Path,
    input_ffmpeg: Option<&Path>,
    input_ffprobe: Option<&Path>,
    search: Option<&OsStr>,
) -> Result<(PathBuf, PathBuf)> {
    let ffmpeg = input_ffmpeg.unwrap_or(output_ffmpeg);
    ensure!(
        ffmpeg.is_absolute(),
        "input.ffmpeg must be an absolute path"
    );
    let ffprobe = if let Some(path) = input_ffprobe {
        ensure!(path.is_absolute(), "input.ffprobe must be an absolute path");
        path.to_owned()
    } else {
        // Some hosts have a standalone output encoder and the input tools in
        // another directory. Preserve the original sibling preference.
        let sibling = ffmpeg.with_file_name(FFPROBE);
        if executable(&sibling) {
            sibling
        } else {
            // Keep the conventional path for a later video-reference request.
            // Images and WAVE don't invoke either input tool.
            find(FFPROBE, search).unwrap_or(sibling)
        }
    };
    Ok((ffmpeg.to_owned(), ffprobe))
}

/// Close stdin and cap both output and wall time. A failed or cancelled
/// probe must not leave an unobserved long-running child.
async fn version_output(command: &mut Command, timeout: Duration) -> Result<Vec<u8>> {
    const MAXIMUM_BYTES: u64 = 64 << 10;
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()?;
    let stdout = child.stdout.take().context("missing tool stdout")?;
    let result = tokio::time::timeout(timeout, async {
        let mut output = Vec::new();
        stdout
            .take(MAXIMUM_BYTES + 1)
            .read_to_end(&mut output)
            .await?;
        ensure!(
            output.len() as u64 <= MAXIMUM_BYTES,
            "tool version output exceeds 64 KiB"
        );
        let status = child.wait().await?;
        ensure!(status.success(), "tool exited with {status}");
        Ok(output)
    })
    .await;
    match result {
        Ok(Ok(output)) => Ok(output),
        error => {
            // Bound cleanup too. Tokio retains kill-on-drop as a fallback.
            if child.id().is_some() {
                let _ = tokio::time::timeout(Duration::from_secs(1), child.kill()).await;
            }
            error.context("tool version probe timed out")?
        }
    }
}

async fn verify_version(tool: &str, path: &Path) -> Result<()> {
    let banner = version_output(Command::new(path).arg("-version"), Duration::from_secs(5))
        .await
        .map_err(|error| {
            anyhow::anyhow!(
                "input.{tool} failed: {} -version: {error:#}",
                path.display()
            )
        })?;
    ensure!(
        banner.starts_with(format!("{tool} version ").as_bytes()),
        "input.{tool} returned an unexpected version banner: {}",
        path.display()
    );
    Ok(())
}

/// Startup verifies both programs once. A later request only checks that
/// those same paths are still executable, without blocking on a subprocess.
#[derive(Clone)]
pub(super) enum VideoInputTools {
    Ready { ffmpeg: PathBuf, ffprobe: PathBuf },
    Unavailable,
}

impl VideoInputTools {
    pub(super) async fn probe(ffmpeg: &Path, ffprobe: &Path) -> Result<Self> {
        ensure!(
            executable(ffmpeg),
            "video reference requires input.ffmpeg to be executable: {}",
            ffmpeg.display()
        );
        ensure!(executable(ffprobe), "video reference requires ffprobe; install it beside input FFmpeg or on PATH, or set input.ffprobe ({})", ffprobe.display());
        tokio::try_join!(
            verify_version("ffmpeg", ffmpeg),
            verify_version("ffprobe", ffprobe)
        )?;
        Ok(Self::Ready {
            ffmpeg: ffmpeg.to_owned(),
            ffprobe: ffprobe.to_owned(),
        })
    }

    /// Keep the server's local executable paths out of HTTP client errors.
    pub(super) fn check_http_input(
        &self,
        mut kinds: impl Iterator<Item = VideoReferenceKind>,
    ) -> Result<()> {
        if kinds.any(|kind| kind == VideoReferenceKind::Video) {
            ensure!(
                matches!(self, Self::Ready { ffmpeg, ffprobe } if executable(ffmpeg) && executable(ffprobe)),
                "video references require working FFmpeg and ffprobe on the server"
            );
        }
        Ok(())
    }
}

pub(super) async fn check_run_input(
    mut kinds: impl Iterator<Item = VideoReferenceKind>,
    ffmpeg: &Path,
    ffprobe: &Path,
) -> Result<()> {
    if kinds.any(|kind| kind == VideoReferenceKind::Video) {
        VideoInputTools::probe(ffmpeg, ffprobe).await?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn installed(dir: &Path, name: &str) -> PathBuf {
        let path = dir.join(name);
        std::fs::File::create(&path).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700)).unwrap();
        }
        path
    }

    #[test]
    fn output_finds_executable_and_respects_explicit_choice() {
        let root = tempfile::tempdir().unwrap();
        let first = root.path().join("first");
        let other = root.path().join("other");
        std::fs::create_dir_all(first.join(FFMPEG)).unwrap();
        std::fs::create_dir(&other).unwrap();
        let working = installed(&other, FFMPEG);
        let search = env::join_paths([first.as_path(), other.as_path()]).unwrap();
        assert_eq!(output_ffmpeg(None, Some(&search)).unwrap(), working);
        let override_path = installed(&first, "output-encoder");
        assert_eq!(
            output_ffmpeg(Some(&override_path), Some(&search)).unwrap(),
            override_path
        );
        assert!(output_ffmpeg(Some(&first.join("missing")), Some(&search)).is_err());
        assert!(output_ffmpeg(Some(Path::new(FFMPEG)), Some(&search)).is_err());
        let error = output_ffmpeg(None, Some(first.as_os_str())).unwrap_err();
        assert!(error.to_string().contains("output.ffmpeg"));
    }

    #[tokio::test]
    async fn reference_probe_is_optional_and_prefers_the_selected_decoder_sibling() {
        let root = tempfile::tempdir().unwrap();
        let encoder = installed(root.path(), "output-encoder");
        let decode_dir = tempfile::tempdir().unwrap();
        let decoder = installed(decode_dir.path(), FFMPEG);
        let empty_path = Some(root.path().as_os_str());
        let (input, missing) = reference_tools(&encoder, Some(&decoder), None, empty_path).unwrap();
        assert_eq!(input, decoder);
        assert!(!missing.exists());
        check_run_input(
            [VideoReferenceKind::Image, VideoReferenceKind::Audio].into_iter(),
            &input,
            &missing,
        )
        .await
        .unwrap();
        let error = check_run_input([VideoReferenceKind::Video].into_iter(), &input, &missing)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("input.ffprobe"));
        let system = installed(root.path(), FFPROBE);
        let (_, fallback) = reference_tools(&encoder, Some(&decoder), None, empty_path).unwrap();
        assert_eq!(fallback, system);
        let sibling = installed(decode_dir.path(), FFPROBE);
        let (_, preferred) = reference_tools(&encoder, Some(&decoder), None, empty_path).unwrap();
        assert_eq!(preferred, sibling);
        // A cached successful probe avoids rerunning either tool on HTTP,
        // but removal after startup must prevent the next video submission.
        let tools = VideoInputTools::Ready {
            ffmpeg: input,
            ffprobe: preferred.clone(),
        };
        tools
            .check_http_input([VideoReferenceKind::Video].into_iter())
            .unwrap();
        std::fs::remove_file(&preferred).unwrap();
        assert!(tools
            .check_http_input([VideoReferenceKind::Video].into_iter())
            .is_err());
        tools
            .check_http_input([VideoReferenceKind::Image].into_iter())
            .unwrap();
        let explicit = root.path().join("custom-probe");
        let (_, selected) =
            reference_tools(&encoder, Some(&decoder), Some(&explicit), empty_path).unwrap();
        assert_eq!(selected, explicit);
        assert!(reference_tools(&encoder, None, Some(Path::new(FFPROBE)), empty_path).is_err());
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[tokio::test]
    async fn version_probes_reject_errors_unrelated_programs_and_unbounded_children() {
        let failure = Path::new("/usr/bin/false");
        assert!(verify_version("ffprobe", failure).await.is_err());
        assert!(verify_version("ffprobe", Path::new("/usr/bin/true"))
            .await
            .is_err());
        assert!(
            check_run_input([VideoReferenceKind::Video].into_iter(), failure, failure)
                .await
                .is_err()
        );
        check_run_input([VideoReferenceKind::Image].into_iter(), failure, failure)
            .await
            .unwrap();
        let error = version_output(
            Command::new("/bin/sleep").arg("60"),
            Duration::from_millis(50),
        )
        .await
        .unwrap_err();
        assert!(error.to_string().contains("timed out"));
        let error = version_output(&mut Command::new("/usr/bin/yes"), Duration::from_secs(5))
            .await
            .unwrap_err();
        assert!(error.to_string().contains("64 KiB"));
    }
}
