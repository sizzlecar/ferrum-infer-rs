//! Store selection is deterministic across invocations and path aliases. The
//! HTTP registry owns the actual exclusive lock and recovery protocol.
use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::ErrorKind,
    path::{Path, PathBuf},
};

/// The caller supplies the canonical model path. A release version, port or
/// served alias must not change which jobs come back after a restart. Scope
/// the store even under a custom base: the store lock only protects live
/// owners and cannot tell whether an old job belongs to another model.
pub(super) fn select(root: &Path, preset: &str, output: Option<&Path>) -> Result<PathBuf> {
    let base = if let Some(output) = output {
        ensure!(
            output.is_absolute(),
            "--video-output-dir requires an absolute path"
        );
        output.to_owned()
    } else {
        dirs::data_local_dir()
            .context("cannot determine the local data directory; specify --video-output-dir")?
            .join("ferrum/videos")
    };
    let identity = Sha256::digest(root.as_os_str().as_encoded_bytes());
    let digest = format!("{identity:x}");
    Ok(base.join(format!("{preset}-{}", &digest[..32])))
}

fn writable_ancestor(path: &Path) -> Result<()> {
    for parent in path.ancestors() {
        match fs::symlink_metadata(parent) {
            Ok(metadata) => {
                ensure!(
                    metadata.is_dir() || (parent != path && parent.is_dir()),
                    "{} is not a real directory",
                    parent.display()
                );
                #[cfg(unix)]
                {
                    use std::{ffi::CString, os::unix::ffi::OsStrExt};
                    let name = CString::new(parent.as_os_str().as_bytes())?;
                    // SAFETY: name is a live, NUL-terminated pathname.
                    let writable =
                        unsafe { libc::access(name.as_ptr(), libc::W_OK | libc::X_OK) == 0 };
                    ensure!(
                        writable && !fs::metadata(parent)?.permissions().readonly(),
                        "no write access to {}",
                        parent.display()
                    );
                }
                return Ok(());
            }
            Err(error) if error.kind() == ErrorKind::NotFound => continue,
            Err(error) => return Err(error.into()),
        }
    }
    anyhow::bail!("missing parent directory for {}", path.display())
}

pub(super) fn inspect(output: &Path) -> Result<()> {
    writable_ancestor(output)?;
    writable_ancestor(&output.join(super::REFERENCE_DIRECTORY))?;
    let store = output.join(super::JOB_DIRECTORY);
    writable_ancestor(&store)?;
    let lock = store.join(".lock");
    match fs::symlink_metadata(&lock) {
        Ok(metadata) => ensure!(metadata.is_file(), "invalid job lock {}", lock.display()),
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    }
    // Best-effort early conflict detection before GPU startup. This probe
    // never creates a lock file and never replaces the registry's atomic lock.
    File::open(&lock)?
        .try_lock()
        .context("video job directory is already in use")?;
    Ok(())
}
