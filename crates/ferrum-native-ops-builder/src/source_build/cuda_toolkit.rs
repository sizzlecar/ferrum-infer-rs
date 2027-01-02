//! Inventory the CUDA toolkit and validate its manifest.

use super::*;

const REQUIRED_CUDA_TOOLKIT_FILES: [&str; 6] = [
    "bin/bin2c",
    "bin/cudafe++",
    "bin/fatbinary",
    "bin/nvcc",
    "bin/nvlink",
    "bin/ptxas",
];
const REQUIRED_CUDA_TOOLKIT_SCOPES: [&str; 4] =
    ["bin/crt", "include", "nvvm/bin", "nvvm/libdevice"];

pub(super) fn validate_cuda_toolkit_manifest(
    operator: &str,
    identity: &NativeOperatorCudaToolkitIdentity,
    manifest: &NativeOperatorCudaToolkitManifest,
) -> Result<()> {
    if manifest.schema_version != NATIVE_OPERATOR_CUDA_TOOLKIT_MANIFEST_SCHEMA_VERSION
        || manifest.canonical_root != identity.canonical_root
        || manifest.entries.is_empty()
        || manifest
            .entries
            .windows(2)
            .any(|pair| pair[0].logical_path >= pair[1].logical_path)
    {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "{operator} cuda toolkit manifest header/order is invalid"
        )));
    }
    let mut scopes = BTreeSet::new();
    let windows = platform::basename(&identity.nvcc.path).eq_ignore_ascii_case("nvcc.exe");
    let mut required_files = REQUIRED_CUDA_TOOLKIT_FILES
        .iter()
        .map(|path| {
            if windows {
                format!("{path}.exe")
            } else {
                (*path).to_string()
            }
        })
        .collect::<BTreeSet<_>>();
    let mut selected_nvcc = None;
    for entry in &manifest.entries {
        validate_relative_path(&entry.logical_path)?;
        validate_relative_path(&entry.resolved_path)?;
        if !is_sha256_digest(&entry.sha256) {
            return Err(NativeOperatorBuilderError::Invalid(format!(
                "{operator} cuda toolkit manifest entry is incomplete: {}",
                entry.logical_path
            )));
        }
        for scope in ["bin/crt/", "include/", "nvvm/bin/", "nvvm/libdevice/"] {
            if entry.logical_path.starts_with(scope) {
                scopes.insert(scope);
            }
        }
        required_files.remove(entry.logical_path.as_str());
        if platform::same_path(
            &format!("{}/{}", identity.canonical_root, entry.resolved_path),
            &identity.nvcc.path,
        ) {
            selected_nvcc = Some(entry);
        }
    }
    let required_scopes: &[&str] = if windows {
        &["include/", "nvvm/bin/", "nvvm/libdevice/"]
    } else {
        &["bin/crt/", "include/", "nvvm/bin/", "nvvm/libdevice/"]
    };
    if required_scopes.iter().any(|scope| !scopes.contains(scope)) || !required_files.is_empty() {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "{operator} cuda toolkit manifest does not cover every required compiler input; missing={}",
            required_files.into_iter().collect::<Vec<_>>().join(",")
        )));
    }
    if selected_nvcc.is_none_or(|entry| {
        entry.sha256 != identity.nvcc.sha256 || entry.size_bytes != identity.nvcc.size_bytes
    }) {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "{operator} cuda toolkit manifest does not bind the selected nvcc"
        )));
    }
    Ok(())
}

pub(super) fn build_cuda_toolkit_manifest(
    root: &Path,
) -> Result<NativeOperatorCudaToolkitManifest> {
    let canonical_root = root
        .canonicalize()
        .map_err(|source| NativeOperatorBuilderError::Io {
            path: root.to_path_buf(),
            source,
        })?;
    let root = canonical_root.as_path();
    let windows = root.join("bin/nvcc.exe").is_file();
    let mut entries = Vec::new();
    for relative in REQUIRED_CUDA_TOOLKIT_FILES {
        let relative = if windows {
            format!("{relative}.exe")
        } else {
            relative.to_string()
        };
        collect_cuda_toolkit_single_file(root, &relative, &mut entries)?;
    }
    for optional in [
        if windows {
            "bin/cudafe.exe"
        } else {
            "bin/cudafe"
        },
        "bin/nvcc.profile",
    ] {
        if root.join(optional).exists() {
            collect_cuda_toolkit_single_file(root, optional, &mut entries)?;
        }
    }
    for scope in REQUIRED_CUDA_TOOLKIT_SCOPES {
        let scope_path = root.join(scope);
        // Windows places CRT headers below include/crt; Linux additionally needs bin/crt stubs.
        if windows && scope == "bin/crt" && !scope_path.exists() {
            continue;
        }
        if !scope_path.is_dir() {
            return Err(NativeOperatorBuilderError::Invalid(format!(
                "cuda toolkit compiler scope is missing: {scope}"
            )));
        }
        collect_cuda_toolkit_files(root, &scope_path, &mut BTreeSet::new(), &mut entries)?;
    }
    entries.sort_by(|left, right| left.logical_path.cmp(&right.logical_path));
    if entries.is_empty()
        || entries
            .windows(2)
            .any(|pair| pair[0].logical_path >= pair[1].logical_path)
    {
        return Err(NativeOperatorBuilderError::Invalid(
            "cuda toolkit manifest entries must be non-empty, sorted, and unique".to_string(),
        ));
    }
    Ok(NativeOperatorCudaToolkitManifest {
        schema_version: NATIVE_OPERATOR_CUDA_TOOLKIT_MANIFEST_SCHEMA_VERSION,
        canonical_root: root.display().to_string(),
        entries,
    })
}

fn collect_cuda_toolkit_single_file(
    root: &Path,
    relative: &str,
    entries: &mut Vec<NativeOperatorCudaToolkitFileIdentity>,
) -> Result<()> {
    validate_relative_path(relative)?;
    let logical = root.join(relative);
    let resolved = logical
        .canonicalize()
        .map_err(|source| NativeOperatorBuilderError::Io {
            path: logical.clone(),
            source,
        })?;
    if !resolved.starts_with(root) || !resolved.is_file() {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "cuda toolkit compiler input escapes root or is not a file: {relative}"
        )));
    }
    entries.push(cuda_toolkit_file_identity(root, &logical, &resolved)?);
    Ok(())
}

pub(super) fn cuda_toolkit_release_version(root: &Path) -> Result<String> {
    let cuda_header = root.join("include/cuda.h");
    require_file(&cuda_header)?;
    let contents =
        fs::read_to_string(&cuda_header).map_err(|source| NativeOperatorBuilderError::Io {
            path: cuda_header.clone(),
            source,
        })?;
    let encoded = contents
        .lines()
        .find_map(|line| {
            let mut fields = line.split_whitespace();
            match (fields.next(), fields.next(), fields.next(), fields.next()) {
                (Some("#define"), Some("CUDA_VERSION"), Some(value), None) => {
                    value.parse::<u32>().ok()
                }
                _ => None,
            }
        })
        .filter(|value| *value >= 1000)
        .ok_or_else(|| {
            NativeOperatorBuilderError::Invalid(format!(
                "cuda toolkit include/cuda.h has no valid CUDA_VERSION: {}",
                cuda_header.display()
            ))
        })?;
    Ok(format!(
        "{}.{}.{}",
        encoded / 1000,
        (encoded % 1000) / 10,
        encoded % 10
    ))
}

fn collect_cuda_toolkit_files(
    root: &Path,
    directory: &Path,
    active_directories: &mut BTreeSet<PathBuf>,
    entries: &mut Vec<NativeOperatorCudaToolkitFileIdentity>,
) -> Result<()> {
    let resolved_directory =
        directory
            .canonicalize()
            .map_err(|source| NativeOperatorBuilderError::Io {
                path: directory.to_path_buf(),
                source,
            })?;
    if !resolved_directory.starts_with(root) || !resolved_directory.is_dir() {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "cuda toolkit compiler directory escapes its canonical root: {}",
            directory.display()
        )));
    }
    if !active_directories.insert(resolved_directory.clone()) {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "cuda toolkit compiler directory contains a symlink cycle: {}",
            directory.display()
        )));
    }
    let mut children = fs::read_dir(directory)
        .map_err(|source| NativeOperatorBuilderError::Io {
            path: directory.to_path_buf(),
            source,
        })?
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|source| NativeOperatorBuilderError::Io {
            path: directory.to_path_buf(),
            source,
        })?;
    children.sort_by_key(|entry| entry.file_name());
    for child in children {
        let logical_path = child.path();
        let resolved =
            logical_path
                .canonicalize()
                .map_err(|source| NativeOperatorBuilderError::Io {
                    path: logical_path.clone(),
                    source,
                })?;
        if !resolved.starts_with(root) {
            return Err(NativeOperatorBuilderError::Invalid(format!(
                "cuda toolkit symlink escapes its canonical root: {}",
                logical_path.display()
            )));
        }
        if resolved.is_dir() {
            collect_cuda_toolkit_files(root, &logical_path, active_directories, entries)?;
        } else if resolved.is_file() {
            entries.push(cuda_toolkit_file_identity(root, &logical_path, &resolved)?);
        } else {
            return Err(NativeOperatorBuilderError::Invalid(format!(
                "cuda toolkit compiler scope contains a non-file entry: {}",
                logical_path.display()
            )));
        }
    }
    active_directories.remove(&resolved_directory);
    Ok(())
}

fn cuda_toolkit_file_identity(
    root: &Path,
    logical: &Path,
    resolved: &Path,
) -> Result<NativeOperatorCudaToolkitFileIdentity> {
    let logical_path = logical.strip_prefix(root).map_err(|_| {
        NativeOperatorBuilderError::Invalid(format!(
            "cuda toolkit logical path escapes root: {}",
            logical.display()
        ))
    })?;
    let resolved_path = resolved.strip_prefix(root).map_err(|_| {
        NativeOperatorBuilderError::Invalid(format!(
            "cuda toolkit resolved path escapes root: {}",
            resolved.display()
        ))
    })?;
    let size_bytes = fs::metadata(resolved)
        .map_err(|source| NativeOperatorBuilderError::Io {
            path: resolved.to_path_buf(),
            source,
        })?
        .len();
    Ok(NativeOperatorCudaToolkitFileIdentity {
        logical_path: path_with_forward_slashes(logical_path)?,
        resolved_path: path_with_forward_slashes(resolved_path)?,
        sha256: sha256_file(resolved)?,
        size_bytes,
    })
}
