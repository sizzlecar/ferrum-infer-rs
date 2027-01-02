//! Resolve and probe the selected tools and verify their identities after the build.

use super::cuda_toolkit::{
    build_cuda_toolkit_manifest, cuda_toolkit_release_version, validate_cuda_toolkit_manifest,
};
use super::depfile_io::validate_normalized_absolute_path;
use super::host_toolchain::{host_toolchain_manifest_matches_current, resolve_host_toolchain};
use super::receipt::resolve_source_build_evidence_file;
use super::*;

pub(super) fn resolve_static_toolchain(
    request: &NativeOperatorSourceBuildRequest,
    timings: &mut NativeOperatorSourceBuildTimings,
) -> Result<NativeOperatorSourceBuildToolchain> {
    let invocation_root_path = if request.cuda_toolkit_root.is_absolute() {
        request.cuda_toolkit_root.clone()
    } else {
        std::env::current_dir()
            .map_err(|source| NativeOperatorBuilderError::Io {
                path: PathBuf::from("."),
                source,
            })?
            .join(&request.cuda_toolkit_root)
    };
    let invocation_root = invocation_root_path.to_str().ok_or_else(|| {
        NativeOperatorBuilderError::Invalid(format!(
            "cuda_toolkit_root is not valid UTF-8: {}",
            invocation_root_path.display()
        ))
    })?;
    validate_normalized_absolute_path(invocation_root, "cuda_toolkit_root")?;
    let canonical_root = request.cuda_toolkit_root.canonicalize().map_err(|source| {
        NativeOperatorBuilderError::Io {
            path: request.cuda_toolkit_root.clone(),
            source,
        }
    })?;
    if !canonical_root.is_dir() {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "cuda_toolkit_root is not a directory: {}",
            canonical_root.display()
        )));
    }
    let canonical_root_string = canonical_root.to_str().ok_or_else(|| {
        NativeOperatorBuilderError::Invalid(format!(
            "canonical cuda_toolkit_root is not valid UTF-8: {}",
            canonical_root.display()
        ))
    })?;
    validate_normalized_absolute_path(canonical_root_string, "canonical cuda_toolkit_root")?;
    let nvcc = tool_file_identity(&request.nvcc_path)?;
    let canonical_nvcc = Path::new(&nvcc.path);
    if !canonical_nvcc.starts_with(&canonical_root) {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "nvcc must resolve inside cuda_toolkit_root: nvcc={} root={}",
            canonical_nvcc.display(),
            canonical_root.display()
        )));
    }
    let manifest_started = Instant::now();
    let manifest = build_cuda_toolkit_manifest(&canonical_root)?;
    timings.cuda_manifest_ms = Some(millis(manifest_started.elapsed()));
    if !manifest.entries.iter().any(|entry| {
        canonical_root.join(&entry.resolved_path) == canonical_nvcc
            && entry.sha256 == nvcc.sha256
            && entry.size_bytes == nvcc.size_bytes
    }) {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "cuda toolkit manifest does not contain the selected nvcc: {}",
            canonical_nvcc.display()
        )));
    }
    let manifest_relative = "toolchain/cuda-static-manifest.json";
    let manifest_path = request.output_dir.join(manifest_relative);
    let manifest_parent = manifest_path
        .parent()
        .expect("cuda toolkit manifest has a parent directory");
    fs::create_dir_all(manifest_parent).map_err(|source| NativeOperatorBuilderError::Io {
        path: manifest_parent.to_path_buf(),
        source,
    })?;
    write_json(&manifest_path, &manifest)?;
    let manifest_size = fs::metadata(&manifest_path)
        .map_err(|source| NativeOperatorBuilderError::Io {
            path: manifest_path.clone(),
            source,
        })?
        .len();
    let manifest_evidence = NativeOperatorEvidenceFile {
        path: manifest_relative.to_string(),
        sha256: sha256_file(&manifest_path)?,
        size_bytes: manifest_size,
    };
    let manifest_started = Instant::now();
    let host_toolchain = resolve_host_toolchain(request)?;
    timings.host_manifest_ms = Some(millis(manifest_started.elapsed()));
    let toolchain = NativeOperatorSourceBuildToolchain {
        static_identity: NativeOperatorSourceBuildStaticToolchain {
            backend: NativeOperatorBackend::Cuda,
            compiler_driver: NativeOperatorSourceCompilerDriver::CudaNvcc,
            cuda_toolkit: NativeOperatorCudaToolkitIdentity {
                canonical_root: canonical_root_string.to_string(),
                invocation_root: invocation_root.to_string(),
                release_version: cuda_toolkit_release_version(&canonical_root)?,
                nvcc,
                manifest: manifest_evidence,
            },
            host_toolchain,
            archiver: tool_file_identity(&request.ar_path)?,
        },
        miss_probe: None,
    };
    validate_static_toolchain_identity("<source-build-preflight>", &toolchain.static_identity)?;
    if platform::is_msvc(toolchain.static_identity.host_toolchain.host_abi.as_ref()) {
        platform::validate_nvcc_ccbin_identity(&toolchain.static_identity.host_toolchain.compiler)?;
        platform::validate_nvcc_program_identity(&toolchain.static_identity.cuda_toolkit.nvcc)?;
    }
    Ok(toolchain)
}

pub(super) fn path_with_forward_slashes(path: &Path) -> Result<String> {
    let components = path
        .components()
        .map(|component| match component {
            std::path::Component::Normal(value) => {
                value.to_str().map(str::to_string).ok_or_else(|| {
                    NativeOperatorBuilderError::Invalid(format!(
                        "native build path is not valid UTF-8: {}",
                        path.display()
                    ))
                })
            }
            _ => Err(NativeOperatorBuilderError::Invalid(format!(
                "native build path is not normalized and relative: {}",
                path.display()
            ))),
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(components.join("/"))
}

pub(super) fn tool_file_identity(path: &Path) -> Result<NativeOperatorToolFileIdentity> {
    require_file(path)?;
    let canonical = path
        .canonicalize()
        .map_err(|source| NativeOperatorBuilderError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let size_bytes = fs::metadata(&canonical)
        .map_err(|source| NativeOperatorBuilderError::Io {
            path: canonical.clone(),
            source,
        })?
        .len();
    if size_bytes == 0 {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "source build tool is empty: {}",
            canonical.display()
        )));
    }
    Ok(NativeOperatorToolFileIdentity {
        path: canonical.display().to_string(),
        sha256: sha256_file(&canonical)?,
        size_bytes,
    })
}

pub(super) fn probe_source_toolchain(
    static_identity: &NativeOperatorSourceBuildStaticToolchain,
    effective_environment: &BTreeMap<String, String>,
    missed_translation_units: Vec<String>,
) -> Result<NativeOperatorSourceBuildToolchainProbe> {
    let msvc_environment = platform::is_msvc(static_identity.host_toolchain.host_abi.as_ref())
        .then_some(effective_environment);
    Ok(NativeOperatorSourceBuildToolchainProbe {
        nvcc_version: tool_version(
            Path::new(&static_identity.cuda_toolkit.nvcc.path),
            msvc_environment,
        )?,
        host_compiler_version: static_identity.host_toolchain.compiler_version.clone(),
        host_target: static_identity.host_toolchain.target.clone(),
        archiver_version: tool_version(
            Path::new(&static_identity.archiver.path),
            msvc_environment,
        )?,
        probed_for_misses: missed_translation_units,
    })
}

pub(super) fn validate_static_toolchain_identity(
    operator: &str,
    toolchain: &NativeOperatorSourceBuildStaticToolchain,
) -> Result<()> {
    if toolchain.backend != NativeOperatorBackend::Cuda
        || toolchain.compiler_driver != NativeOperatorSourceCompilerDriver::CudaNvcc
    {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "{operator} source-build toolchain must use the CUDA nvcc driver"
        )));
    }
    validate_normalized_absolute_path(
        &toolchain.cuda_toolkit.canonical_root,
        &format!("{operator} cuda toolkit canonical_root"),
    )?;
    validate_normalized_absolute_path(
        &toolchain.cuda_toolkit.invocation_root,
        &format!("{operator} cuda toolkit invocation_root"),
    )?;
    if toolchain.cuda_toolkit.release_version.trim().is_empty()
        || toolchain
            .cuda_toolkit
            .release_version
            .chars()
            .any(|character| !(character.is_ascii_digit() || character == '.'))
    {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "{operator} cuda toolkit release_version is invalid"
        )));
    }
    for (name, tool) in [
        ("nvcc", &toolchain.cuda_toolkit.nvcc),
        ("host_compiler", &toolchain.host_toolchain.compiler),
        ("archiver", &toolchain.archiver),
    ] {
        if validate_normalized_absolute_path(
            &tool.path,
            &format!("{operator} source-build static {name} path"),
        )
        .is_err()
            || !is_sha256_digest(&tool.sha256)
            || tool.size_bytes == 0
        {
            return Err(NativeOperatorBuilderError::Invalid(format!(
                "{operator} source-build static {name} identity is incomplete"
            )));
        }
    }
    if !platform::path_is_within(
        &toolchain.cuda_toolkit.nvcc.path,
        &toolchain.cuda_toolkit.canonical_root,
    ) {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "{operator} nvcc identity escapes cuda toolkit root"
        )));
    }
    let manifest = &toolchain.cuda_toolkit.manifest;
    if manifest.path != "toolchain/cuda-static-manifest.json"
        || !is_sha256_digest(&manifest.sha256)
        || manifest.size_bytes == 0
    {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "{operator} cuda toolkit manifest evidence is incomplete"
        )));
    }
    let host = &toolchain.host_toolchain;
    platform::validate_host_contract(
        host.host_abi.as_ref(),
        &host.target,
        &host.compiler.path,
        &host.environment,
    )?;
    if platform::is_msvc(host.host_abi.as_ref())
        != platform::basename(&toolchain.cuda_toolkit.nvcc.path).eq_ignore_ascii_case("nvcc.exe")
    {
        return Err(NativeOperatorBuilderError::Invalid(
            "CUDA nvcc platform differs from the declared host ABI".to_string(),
        ));
    }
    if host.compiler_version.trim().is_empty()
        || host.target.trim().is_empty()
        || host.target.len() > 256
        || host.target.chars().any(char::is_whitespace)
        || host.manifest.path != "toolchain/host-static-manifest.json"
        || !is_sha256_digest(&host.manifest.sha256)
        || host.manifest.size_bytes == 0
    {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "{operator} host toolchain manifest evidence is incomplete"
        )));
    }
    Ok(())
}

pub(super) fn validate_tool_file_unchanged(
    identity: &NativeOperatorToolFileIdentity,
) -> Result<()> {
    let current = tool_file_identity(Path::new(&identity.path))?;
    if &current != identity {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "tool file changed after static identity was recorded: {}",
            identity.path
        )));
    }
    Ok(())
}

pub(super) fn validate_cuda_toolkit_unchanged(
    identity: &NativeOperatorCudaToolkitIdentity,
) -> Result<()> {
    let manifest_path = Path::new(&identity.canonical_root);
    let current = build_cuda_toolkit_manifest(manifest_path)?;
    validate_cuda_toolkit_manifest("<source-build-finalize>", identity, &current)?;
    let recorded_path = Path::new(&identity.canonical_root);
    if current.canonical_root != recorded_path.display().to_string() {
        return Err(NativeOperatorBuilderError::Invalid(
            "cuda toolkit canonical root changed during source build".to_string(),
        ));
    }
    let recorded_manifest = identity.manifest.sha256.as_str();
    let serialized_with_newline = {
        let mut bytes = serde_json::to_vec_pretty(&current).map_err(|source| {
            NativeOperatorBuilderError::Json {
                path: PathBuf::from("<cuda-static-manifest>"),
                source,
            }
        })?;
        bytes.push(b'\n');
        sha256_bytes(&bytes)
    };
    if serialized_with_newline != recorded_manifest {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "cuda toolkit manifest changed during source build: expected={recorded_manifest} actual={serialized_with_newline}"
        )));
    }
    Ok(())
}

pub(super) fn validate_host_toolchain_unchanged(
    identity: &NativeOperatorHostToolchainIdentity,
    receipt_root: &Path,
    environment: &BTreeMap<String, String>,
) -> Result<()> {
    let manifest_path = resolve_source_build_evidence_file(
        receipt_root,
        "<source-build-finalize>",
        &identity.manifest,
    )?;
    let recorded: NativeOperatorHostToolchainManifest = read_json(&manifest_path)?;
    validate_host_toolchain_manifest("<source-build-finalize>", &recorded)?;
    if recorded.compiler != identity.compiler
        || recorded.compiler_version != identity.compiler_version
        || recorded.target != identity.target
        || recorded.host_abi != identity.host_abi
        || recorded.environment != identity.environment
    {
        return Err(NativeOperatorBuilderError::Invalid(
            "host toolchain identity differs from its manifest".to_string(),
        ));
    }
    if !host_toolchain_manifest_matches_current(&recorded, &identity.compiler, environment)? {
        return Err(NativeOperatorBuilderError::Invalid(
            "host toolchain files or driver configuration changed during source build".to_string(),
        ));
    }
    if platform::is_msvc(identity.host_abi.as_ref()) {
        platform::validate_nvcc_ccbin_identity(&identity.compiler)?;
    }
    Ok(())
}

pub(crate) fn compiler_target(path: &Path) -> Result<String> {
    if platform::is_msvc_compiler(&path.display().to_string()) {
        return platform::msvc::target(path);
    }
    require_file(path)?;
    let canonical = path
        .canonicalize()
        .map_err(|source| NativeOperatorBuilderError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let output = Command::new(&canonical)
        .arg("-dumpmachine")
        .env_clear()
        .env("LANG", "C")
        .env("LC_ALL", "C")
        .env("TZ", "UTC")
        .output()
        .map_err(|source| NativeOperatorBuilderError::Io {
            path: canonical.clone(),
            source,
        })?;
    let target = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if !output.status.success()
        || target.is_empty()
        || target.len() > 256
        || target.chars().any(char::is_whitespace)
    {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "compiler produced no valid target identity: {}",
            canonical.display()
        )));
    }
    Ok(target)
}

pub(crate) fn tool_identity(
    path: &Path,
    msvc_environment: Option<&BTreeMap<String, String>>,
) -> Result<NativeOperatorToolIdentity> {
    require_file(path)?;
    let canonical = path
        .canonicalize()
        .map_err(|source| NativeOperatorBuilderError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    Ok(NativeOperatorToolIdentity {
        path: canonical.display().to_string(),
        sha256: sha256_file(&canonical)?,
        version: tool_version(&canonical, msvc_environment)?,
    })
}

pub(super) fn tool_version(
    path: &Path,
    msvc_environment: Option<&BTreeMap<String, String>>,
) -> Result<String> {
    if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("exe"))
    {
        let environment = msvc_environment.ok_or_else(|| {
            NativeOperatorBuilderError::Invalid(format!(
                "Windows tool version probe requires the controlled build environment: {}",
                path.display()
            ))
        })?;
        return platform::msvc::tool_version(path, environment);
    }
    require_file(path)?;
    let canonical = path
        .canonicalize()
        .map_err(|source| NativeOperatorBuilderError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let output = Command::new(&canonical)
        .arg("--version")
        .env_clear()
        .env("LANG", "C")
        .env("LC_ALL", "C")
        .env("TZ", "UTC")
        .output()
        .map_err(|source| NativeOperatorBuilderError::Io {
            path: canonical.clone(),
            source,
        })?;
    let version = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
    .trim()
    .chars()
    .take(4000)
    .collect::<String>();
    if version.is_empty() {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "tool produced no version identity: {}",
            canonical.display()
        )));
    }
    Ok(version)
}

pub(super) fn effective_build_environment(
    request: &NativeOperatorSourceBuildRequest,
    toolchain: Option<&NativeOperatorSourceBuildToolchain>,
) -> Result<BTreeMap<String, String>> {
    let tool_paths = if let Some(toolchain) = toolchain {
        [
            toolchain.static_identity.cuda_toolkit.nvcc.path.as_str(),
            toolchain
                .static_identity
                .host_toolchain
                .compiler
                .path
                .as_str(),
            toolchain.static_identity.archiver.path.as_str(),
        ]
    } else {
        [
            request.nvcc_path.to_str().unwrap_or(""),
            request.ccbin_path.to_str().unwrap_or(""),
            request.ar_path.to_str().unwrap_or(""),
        ]
    };
    if let Some(toolchain) = toolchain {
        if platform::is_msvc(toolchain.static_identity.host_toolchain.host_abi.as_ref()) {
            return platform::msvc_environment_for_tools(
                tool_paths,
                &toolchain.static_identity.host_toolchain.environment,
            );
        }
    }
    effective_environment_for_tool_paths(tool_paths)
}

pub(super) fn effective_environment_for_tool_paths(
    tool_paths: [&str; 3],
) -> Result<BTreeMap<String, String>> {
    if platform::is_msvc_compiler(tool_paths[1]) {
        return platform::msvc_environment_for_tools(
            tool_paths,
            &platform::capture_msvc_environment()?,
        );
    }
    let mut path_entries = tool_paths
        .iter()
        .filter_map(|path| Path::new(path).parent())
        .map(Path::to_path_buf)
        .collect::<Vec<_>>();
    path_entries.extend([PathBuf::from("/bin"), PathBuf::from("/usr/bin")]);
    path_entries.sort();
    path_entries.dedup();
    if path_entries.iter().any(|path| path.as_os_str().is_empty()) {
        return Err(NativeOperatorBuilderError::Invalid(
            "source build tool paths must have parent directories".to_string(),
        ));
    }
    let path = std::env::join_paths(&path_entries)
        .map_err(|error| {
            NativeOperatorBuilderError::Invalid(format!(
                "source build tool PATH cannot be represented: {error}"
            ))
        })?
        .into_string()
        .map_err(|_| {
            NativeOperatorBuilderError::Invalid(
                "source build tool PATH is not valid UTF-8".to_string(),
            )
        })?;
    let mut environment = BTreeMap::new();
    environment.insert("LANG".to_string(), "C".to_string());
    environment.insert("LC_ALL".to_string(), "C".to_string());
    environment.insert("PATH".to_string(), path);
    environment.insert("SOURCE_DATE_EPOCH".to_string(), "0".to_string());
    environment.insert("TMPDIR".to_string(), "/tmp".to_string());
    environment.insert("TZ".to_string(), "UTC".to_string());
    environment.insert("ZERO_AR_DATE".to_string(), "1".to_string());
    Ok(environment)
}
