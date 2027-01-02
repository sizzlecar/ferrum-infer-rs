//! Discover host compiler inputs and validate the recorded manifest.

use super::depfile_io::validate_normalized_absolute_path;
use super::toolchain::effective_environment_for_tool_paths;
use super::*;

pub(super) const HOST_TOOLCHAIN_PROGRAMS: [&str; 5] = ["as", "cc1", "cc1plus", "collect2", "ld"];
const MAX_HOST_TOOLCHAIN_FILES: usize = 250_000;

pub(super) fn resolve_host_toolchain(
    request: &NativeOperatorSourceBuildRequest,
) -> Result<NativeOperatorHostToolchainIdentity> {
    let compiler = tool_file_identity(&request.ccbin_path)?;
    let cache_key = sha256_bytes(format!("{}\n{}\n", compiler.path, compiler.sha256).as_bytes());
    let cache_dir = request
        .object_cache_dir
        .join(".host-toolchains")
        .join(cache_key);
    fs::create_dir_all(&cache_dir).map_err(|source| NativeOperatorBuilderError::Io {
        path: cache_dir.clone(),
        source,
    })?;
    let cached_path = cache_dir.join("manifest.json");
    let environment = effective_environment_for_tool_paths([
        request.nvcc_path.to_str().unwrap_or(""),
        compiler.path.as_str(),
        request.ar_path.to_str().unwrap_or(""),
    ])?;
    let cached = cached_path
        .is_file()
        .then(|| read_json::<NativeOperatorHostToolchainManifest>(&cached_path))
        .transpose()
        .ok()
        .flatten()
        .filter(|manifest| {
            validate_host_toolchain_manifest("<host-toolchain-cache>", manifest).is_ok()
        });
    let manifest =
        refresh_host_toolchain_manifest(cached.as_ref(), &compiler, &environment, || {
            probe_host_toolchain_manifest(&compiler, &environment)
        })?;
    if cached.as_ref() != Some(&manifest) {
        write_json(&cached_path, &manifest)?;
    }

    let relative = "toolchain/host-static-manifest.json";
    let output_path = request.output_dir.join(relative);
    write_json(&output_path, &manifest)?;
    let size_bytes = fs::metadata(&output_path)
        .map_err(|source| NativeOperatorBuilderError::Io {
            path: output_path.clone(),
            source,
        })?
        .len();
    Ok(NativeOperatorHostToolchainIdentity {
        compiler: manifest.compiler.clone(),
        compiler_version: manifest.compiler_version.clone(),
        target: manifest.target.clone(),
        host_abi: manifest.host_abi.clone(),
        environment: manifest.environment.clone(),
        manifest: NativeOperatorEvidenceFile {
            path: relative.to_string(),
            sha256: sha256_file(&output_path)?,
            size_bytes,
        },
    })
}

pub(super) fn refresh_host_toolchain_manifest(
    cached: Option<&NativeOperatorHostToolchainManifest>,
    compiler: &NativeOperatorToolFileIdentity,
    environment: &BTreeMap<String, String>,
    probe: impl FnOnce() -> Result<NativeOperatorHostToolchainManifest>,
) -> Result<NativeOperatorHostToolchainManifest> {
    // A fresh MSVC probe inventories every compiler, SDK, header and library
    // input and the actual search environment. Rebuilding the old inventory
    // first repeats the same reads; probing again on a mismatch repeats them
    // yet again. Reuse this invocation's fresh result, never a cached digest.
    if !platform::is_msvc_compiler(&compiler.path) {
        if let Some(cached) = cached {
            if host_toolchain_manifest_matches_current(cached, compiler, environment)? {
                return Ok(cached.clone());
            }
        }
    }
    probe()
}

fn probe_host_toolchain_manifest(
    compiler: &NativeOperatorToolFileIdentity,
    environment: &BTreeMap<String, String>,
) -> Result<NativeOperatorHostToolchainManifest> {
    if platform::is_msvc_compiler(&compiler.path) {
        return platform::msvc::probe_manifest(compiler, environment);
    }
    let compiler_path = Path::new(&compiler.path);
    let compiler_version = host_compiler_output(compiler_path, &["--version"], b"", environment)?;
    let target = host_compiler_output(compiler_path, &["-dumpmachine"], b"", environment)?;
    if target.is_empty() || target.len() > 256 || target.chars().any(char::is_whitespace) {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "host compiler produced an invalid target: {}",
            compiler.path
        )));
    }

    let discovery_probe = probe_host_compiler_discovery(compiler_path, environment)?;

    let mut executable_inputs = BTreeMap::new();
    executable_inputs.insert(compiler.path.clone(), compiler.clone());
    for program in HOST_TOOLCHAIN_PROGRAMS {
        let value = host_compiler_output(
            compiler_path,
            &[&format!("-print-prog-name={program}")],
            b"",
            environment,
        )?;
        if let Some(path) = resolve_host_program(&value, environment)? {
            let identity = tool_file_identity(&path)?;
            executable_inputs.insert(identity.path.clone(), identity);
        }
    }

    let mut discovery_roots = executable_inputs
        .values()
        .filter_map(|identity| Path::new(&identity.path).parent())
        .map(|path| path.display().to_string())
        .collect::<Vec<_>>();
    discovery_roots.sort();
    discovery_roots.dedup();
    let mut manifest = NativeOperatorHostToolchainManifest {
        schema_version: NATIVE_OPERATOR_HOST_TOOLCHAIN_MANIFEST_SCHEMA_VERSION,
        compiler: compiler.clone(),
        compiler_version,
        target,
        host_abi: None,
        environment: BTreeMap::new(),
        executable_inputs: executable_inputs.into_values().collect(),
        include_roots: discovery_probe.include_roots,
        include_probe_sha256: discovery_probe.include_probe_sha256,
        driver_probe_sha256: discovery_probe.driver_probe_sha256,
        discovery_roots,
        files: Vec::new(),
    };
    manifest.files = collect_host_toolchain_scope_files(&manifest)?;
    validate_host_toolchain_manifest("<host-toolchain-probe>", &manifest)?;
    Ok(manifest)
}

pub(super) fn rebuild_host_toolchain_manifest(
    recorded: &NativeOperatorHostToolchainManifest,
) -> Result<NativeOperatorHostToolchainManifest> {
    validate_host_toolchain_manifest("<host-toolchain-recorded>", recorded)?;
    let compiler = tool_file_identity(Path::new(&recorded.compiler.path))?;
    let executable_inputs = recorded
        .executable_inputs
        .iter()
        .map(|identity| tool_file_identity(Path::new(&identity.path)))
        .collect::<Result<Vec<_>>>()?;
    let mut current = NativeOperatorHostToolchainManifest {
        schema_version: NATIVE_OPERATOR_HOST_TOOLCHAIN_MANIFEST_SCHEMA_VERSION,
        compiler,
        compiler_version: recorded.compiler_version.clone(),
        target: recorded.target.clone(),
        host_abi: recorded.host_abi.clone(),
        environment: recorded.environment.clone(),
        executable_inputs,
        include_roots: recorded.include_roots.clone(),
        include_probe_sha256: recorded.include_probe_sha256.clone(),
        driver_probe_sha256: recorded.driver_probe_sha256.clone(),
        discovery_roots: recorded.discovery_roots.clone(),
        files: Vec::new(),
    };
    current.files = collect_host_toolchain_scope_files(&current)?;
    validate_host_toolchain_manifest("<host-toolchain-current>", &current)?;
    Ok(current)
}

struct HostCompilerDiscoveryProbe {
    include_roots: Vec<String>,
    include_probe_sha256: String,
    driver_probe_sha256: String,
}

fn probe_host_compiler_discovery(
    compiler: &Path,
    environment: &BTreeMap<String, String>,
) -> Result<HostCompilerDiscoveryProbe> {
    let include_probe = host_compiler_raw_output(
        compiler,
        &["-E", "-x", "c++", "-", "-v"],
        b"\n",
        environment,
    )?;
    let include_roots = parse_host_compiler_include_roots(
        &String::from_utf8_lossy(&include_probe.stderr),
        compiler,
    )?;
    let driver_probe = host_compiler_raw_output(
        compiler,
        &["-###", "-pipe", "-x", "c++", "-c", "-", "-o", "/dev/null"],
        b"\n",
        environment,
    )?;
    Ok(HostCompilerDiscoveryProbe {
        include_roots,
        include_probe_sha256: compiler_probe_sha256(&include_probe),
        driver_probe_sha256: compiler_probe_sha256(&driver_probe),
    })
}

pub(super) fn compiler_probe_sha256(output: &std::process::Output) -> String {
    let mut identity = Vec::with_capacity(output.stdout.len() + output.stderr.len() + 16);
    identity.extend_from_slice(&(output.stdout.len() as u64).to_le_bytes());
    identity.extend_from_slice(&output.stdout);
    identity.extend_from_slice(&(output.stderr.len() as u64).to_le_bytes());
    identity.extend_from_slice(&output.stderr);
    sha256_bytes(&identity)
}

pub(super) fn host_toolchain_manifest_matches_current(
    recorded: &NativeOperatorHostToolchainManifest,
    compiler: &NativeOperatorToolFileIdentity,
    environment: &BTreeMap<String, String>,
) -> Result<bool> {
    if &recorded.compiler != compiler {
        return Ok(false);
    }
    if platform::is_msvc(recorded.host_abi.as_ref()) {
        validate_host_toolchain_manifest("<host-toolchain-recorded>", recorded)?;
        return Ok(platform::msvc::probe_manifest(compiler, environment)? == *recorded);
    }
    if rebuild_host_toolchain_manifest(recorded)? != *recorded {
        return Ok(false);
    }
    let discovery = probe_host_compiler_discovery(Path::new(&compiler.path), environment)?;
    Ok(discovery.include_roots == recorded.include_roots
        && discovery.include_probe_sha256 == recorded.include_probe_sha256
        && discovery.driver_probe_sha256 == recorded.driver_probe_sha256)
}

fn host_compiler_output(
    compiler: &Path,
    args: &[&str],
    stdin: &[u8],
    environment: &BTreeMap<String, String>,
) -> Result<String> {
    let output = host_compiler_raw_output(compiler, args, stdin, environment)?;
    let value = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
    .trim()
    .chars()
    .take(16_384)
    .collect::<String>();
    if value.is_empty() {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "host compiler produced no output for {:?}: {}",
            args,
            compiler.display()
        )));
    }
    Ok(value)
}

pub(super) fn host_compiler_raw_output(
    compiler: &Path,
    args: &[&str],
    stdin: &[u8],
    environment: &BTreeMap<String, String>,
) -> Result<std::process::Output> {
    let mut child = Command::new(compiler)
        .args(args)
        .env_clear()
        .envs(environment)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|source| NativeOperatorBuilderError::Io {
            path: compiler.to_path_buf(),
            source,
        })?;
    let stdin_result = {
        let mut child_stdin = child.stdin.take().expect("host compiler stdin is piped");
        let result = child_stdin.write_all(stdin);
        drop(child_stdin);
        result
    };
    let output = child
        .wait_with_output()
        .map_err(|source| NativeOperatorBuilderError::Io {
            path: compiler.to_path_buf(),
            source,
        })?;
    if let Err(source) = stdin_result {
        // A successful compiler probe may close stdin before the parent gets
        // scheduled to write the tiny probe payload. The child exit status is
        // authoritative in that case; treating EPIPE as a tool-access failure
        // makes concurrent probes flaky and can also leave the child unreaped.
        if source.kind() != std::io::ErrorKind::BrokenPipe {
            return Err(NativeOperatorBuilderError::Io {
                path: compiler.to_path_buf(),
                source,
            });
        }
    }
    if !output.status.success() {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "host compiler probe failed for {:?}: path={} status={}",
            args,
            compiler.display(),
            output.status
        )));
    }
    Ok(output)
}

pub(super) fn parse_host_compiler_include_roots(
    stderr: &str,
    compiler: &Path,
) -> Result<Vec<String>> {
    let mut in_search_list = false;
    let mut roots = Vec::new();
    let mut seen = BTreeSet::new();
    for line in stderr.lines() {
        let trimmed = line.trim();
        if trimmed == "#include <...> search starts here:" {
            in_search_list = true;
            continue;
        }
        if in_search_list && trimmed == "End of search list." {
            break;
        }
        if !in_search_list || trimmed.is_empty() {
            continue;
        }
        let path = trimmed
            .strip_suffix(" (framework directory)")
            .unwrap_or(trimmed);
        validate_normalized_absolute_path(path, "host compiler include search entry")?;
        let canonical =
            Path::new(path)
                .canonicalize()
                .map_err(|source| NativeOperatorBuilderError::Io {
                    path: PathBuf::from(path),
                    source,
                })?;
        if !canonical.is_dir() {
            return Err(NativeOperatorBuilderError::Invalid(format!(
                "host compiler include search entry is not a directory: {}",
                canonical.display()
            )));
        }
        if seen.insert(path.to_string()) {
            roots.push(path.to_string());
        }
    }
    if roots.is_empty() {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "host compiler include search probe produced no roots: {}",
            compiler.display()
        )));
    }
    Ok(roots)
}

pub(super) fn resolve_host_program(
    value: &str,
    environment: &BTreeMap<String, String>,
) -> Result<Option<PathBuf>> {
    if value.is_empty()
        || value
            .chars()
            .any(|character| matches!(character, '\n' | '\r'))
    {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "host compiler returned an invalid program path: {value:?}"
        )));
    }
    let candidate = Path::new(value);
    if candidate.is_absolute() {
        return Ok(candidate.is_file().then(|| candidate.to_path_buf()));
    }
    let path = environment.get("PATH").ok_or_else(|| {
        NativeOperatorBuilderError::Invalid(
            "host compiler probe environment has no PATH".to_string(),
        )
    })?;
    Ok(std::env::split_paths(std::ffi::OsStr::new(path))
        .map(|directory| directory.join(candidate))
        .find(|candidate| candidate.is_file()))
}

pub(super) fn collect_host_toolchain_scope_files(
    manifest: &NativeOperatorHostToolchainManifest,
) -> Result<Vec<NativeOperatorHostToolchainFileIdentity>> {
    let mut files = BTreeMap::new();
    for root in manifest
        .include_roots
        .iter()
        .chain(&manifest.discovery_roots)
    {
        let generated_outputs = if platform::is_msvc(manifest.host_abi.as_ref()) {
            platform::msvc::generated_root_outputs(root, manifest)
        } else {
            &[]
        };
        collect_host_toolchain_files(
            Path::new(root),
            generated_outputs,
            &mut BTreeSet::new(),
            &mut files,
        )?;
    }
    if files.len() > MAX_HOST_TOOLCHAIN_FILES {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "host toolchain manifest must contain at most {MAX_HOST_TOOLCHAIN_FILES} sorted unique files"
        )));
    }
    Ok(files.into_values().collect())
}

fn collect_host_toolchain_files(
    directory: &Path,
    generated_outputs: &[&str],
    active_directories: &mut BTreeSet<PathBuf>,
    files: &mut BTreeMap<String, NativeOperatorHostToolchainFileIdentity>,
) -> Result<()> {
    let resolved_directory =
        directory
            .canonicalize()
            .map_err(|source| NativeOperatorBuilderError::Io {
                path: directory.to_path_buf(),
                source,
            })?;
    if !resolved_directory.is_dir() {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "host toolchain scope is not a directory: {}",
            directory.display()
        )));
    }
    if !active_directories.insert(resolved_directory.clone()) {
        return Ok(());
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
        // Skip only regular outputs before opening them: a log may rotate
        // between read_dir and canonicalize. Never hide a directory or link.
        if generated_outputs
            .iter()
            .any(|name| child.file_name().eq_ignore_ascii_case(name))
            && child.file_type().is_ok_and(|kind| kind.is_file())
        {
            continue;
        }
        let logical = child.path();
        let resolved = logical
            .canonicalize()
            .map_err(|source| NativeOperatorBuilderError::Io {
                path: logical.clone(),
                source,
            })?;
        if resolved.is_dir() {
            collect_host_toolchain_files(&logical, &[], active_directories, files)?;
        } else if resolved.is_file() {
            let logical_path = logical.display().to_string();
            if !files.contains_key(&logical_path) && files.len() >= MAX_HOST_TOOLCHAIN_FILES {
                return Err(NativeOperatorBuilderError::Invalid(format!(
                    "host toolchain manifest exceeds {MAX_HOST_TOOLCHAIN_FILES} files"
                )));
            }
            let size_bytes = fs::metadata(&resolved)
                .map_err(|source| NativeOperatorBuilderError::Io {
                    path: resolved.clone(),
                    source,
                })?
                .len();
            let identity = NativeOperatorHostToolchainFileIdentity {
                logical_path,
                resolved_path: resolved.display().to_string(),
                sha256: sha256_file(&resolved)?,
                size_bytes,
            };
            if let Some(existing) = files.insert(identity.logical_path.clone(), identity.clone()) {
                if existing != identity {
                    return Err(NativeOperatorBuilderError::Invalid(format!(
                        "host toolchain scope resolved inconsistently: {}",
                        identity.logical_path
                    )));
                }
            }
        } else {
            return Err(NativeOperatorBuilderError::Invalid(format!(
                "host toolchain scope contains a non-file entry: {}",
                logical.display()
            )));
        }
    }
    active_directories.remove(&resolved_directory);
    Ok(())
}

pub(super) fn validate_host_toolchain_manifest(
    context: &str,
    manifest: &NativeOperatorHostToolchainManifest,
) -> Result<()> {
    platform::validate_host_contract(
        manifest.host_abi.as_ref(),
        &manifest.target,
        &manifest.compiler.path,
        &manifest.environment,
    )?;
    let msvc = platform::is_msvc(manifest.host_abi.as_ref());
    if manifest.schema_version != NATIVE_OPERATOR_HOST_TOOLCHAIN_MANIFEST_SCHEMA_VERSION
        || manifest.compiler_version.trim().is_empty()
        || manifest.target.trim().is_empty()
        || manifest.target.len() > 256
        || manifest.target.chars().any(char::is_whitespace)
        || manifest.executable_inputs.is_empty()
        || manifest.include_roots.is_empty()
        || !is_sha256_digest(&manifest.include_probe_sha256)
        || !is_sha256_digest(&manifest.driver_probe_sha256)
        || manifest.discovery_roots.is_empty()
        || manifest.files.is_empty()
        || manifest
            .executable_inputs
            .windows(2)
            .any(|pair| pair[0].path >= pair[1].path)
        || manifest.include_roots.iter().collect::<BTreeSet<_>>().len()
            != manifest.include_roots.len()
        || manifest
            .discovery_roots
            .windows(2)
            .any(|pair| pair[0] >= pair[1])
        || manifest
            .files
            .windows(2)
            .any(|pair| pair[0].logical_path >= pair[1].logical_path)
    {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "{context} host toolchain manifest header/order is invalid"
        )));
    }
    for tool in std::iter::once(&manifest.compiler).chain(manifest.executable_inputs.iter()) {
        validate_normalized_absolute_path(
            &tool.path,
            &format!("{context} host toolchain executable path"),
        )?;
        if !is_sha256_digest(&tool.sha256) || tool.size_bytes == 0 {
            return Err(NativeOperatorBuilderError::Invalid(format!(
                "{context} host toolchain executable identity is invalid: {}",
                tool.path
            )));
        }
    }
    for root in manifest
        .include_roots
        .iter()
        .chain(manifest.discovery_roots.iter())
    {
        validate_normalized_absolute_path(root, &format!("{context} host toolchain scope root"))?;
    }
    if !manifest
        .executable_inputs
        .iter()
        .any(|tool| tool == &manifest.compiler)
        || manifest.executable_inputs.iter().any(|tool| {
            platform::parent(&tool.path).is_none_or(|parent| {
                !manifest
                    .discovery_roots
                    .iter()
                    .any(|root| platform::same_path(root, parent))
            })
        })
        || (!msvc
            && manifest.discovery_roots.iter().any(|root| {
                !manifest.executable_inputs.iter().any(|tool| {
                    platform::parent(&tool.path)
                        .is_some_and(|parent| platform::same_path(parent, root))
                })
            }))
    {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "{context} host toolchain manifest does not bind its compiler/search roots"
        )));
    }
    if msvc {
        platform::msvc::validate_manifest_roots(manifest)?;
    }
    for file in &manifest.files {
        validate_normalized_absolute_path(
            &file.logical_path,
            &format!("{context} host toolchain logical path"),
        )?;
        validate_normalized_absolute_path(
            &file.resolved_path,
            &format!("{context} host toolchain resolved path"),
        )?;
        if !is_sha256_digest(&file.sha256)
            || !manifest
                .include_roots
                .iter()
                .chain(manifest.discovery_roots.iter())
                .any(|root| platform::path_is_within(&file.logical_path, root))
        {
            return Err(NativeOperatorBuilderError::Invalid(format!(
                "{context} host toolchain file identity is invalid: {}",
                file.logical_path
            )));
        }
    }
    Ok(())
}
