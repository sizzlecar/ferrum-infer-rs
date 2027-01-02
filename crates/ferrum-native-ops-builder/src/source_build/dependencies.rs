//! Match compiler-observed dependencies to locked source, toolkit and host inputs.

use super::cuda_toolkit::validate_cuda_toolkit_manifest;
use super::depfile_io::{
    atomic_write_bytes, parse_portable_make_depfile, serialize_portable_depfile,
    validate_normalized_absolute_path,
};
use super::receipt::resolve_source_build_evidence_file;
use super::*;

pub(super) struct NativeOperatorToolchainDependencyScope {
    pub(super) by_absolute_path: BTreeMap<String, NativeOperatorObservedDependency>,
}

pub(super) fn load_toolchain_dependency_scope(
    receipt_root: &Path,
    toolchain: &NativeOperatorSourceBuildStaticToolchain,
) -> Result<NativeOperatorToolchainDependencyScope> {
    let cuda_manifest_path = resolve_source_build_evidence_file(
        receipt_root,
        "<dependency-scope>",
        &toolchain.cuda_toolkit.manifest,
    )?;
    let cuda_manifest: NativeOperatorCudaToolkitManifest = read_json(&cuda_manifest_path)?;
    validate_cuda_toolkit_manifest(
        "<dependency-scope>",
        &toolchain.cuda_toolkit,
        &cuda_manifest,
    )?;
    let host_manifest_path = resolve_source_build_evidence_file(
        receipt_root,
        "<dependency-scope>",
        &toolchain.host_toolchain.manifest,
    )?;
    let host_manifest: NativeOperatorHostToolchainManifest = read_json(&host_manifest_path)?;
    validate_host_toolchain_manifest("<dependency-scope>", &host_manifest)?;
    toolchain_dependency_scope(toolchain, &cuda_manifest, &host_manifest)
}

pub(super) fn toolchain_dependency_scope(
    toolchain: &NativeOperatorSourceBuildStaticToolchain,
    cuda_manifest: &NativeOperatorCudaToolkitManifest,
    host_manifest: &NativeOperatorHostToolchainManifest,
) -> Result<NativeOperatorToolchainDependencyScope> {
    let mut by_absolute_path = BTreeMap::new();
    let cuda_roots = [
        Path::new(&toolchain.cuda_toolkit.canonical_root),
        Path::new(&toolchain.cuda_toolkit.invocation_root),
    ];
    for entry in &cuda_manifest.entries {
        let dependency = NativeOperatorObservedDependency {
            domain: NativeOperatorDependencyDomain::BackendToolchain,
            path: entry.logical_path.clone(),
            sha256: entry.sha256.clone(),
        };
        for root in cuda_roots {
            for relative in [&entry.logical_path, &entry.resolved_path] {
                insert_toolchain_dependency(
                    &mut by_absolute_path,
                    root.join(relative).display().to_string(),
                    dependency.clone(),
                )?;
            }
        }
    }
    for entry in &host_manifest.files {
        let dependency = NativeOperatorObservedDependency {
            domain: NativeOperatorDependencyDomain::HostToolchain,
            path: entry.resolved_path.clone(),
            sha256: entry.sha256.clone(),
        };
        for absolute in [&entry.logical_path, &entry.resolved_path] {
            insert_toolchain_dependency(
                &mut by_absolute_path,
                absolute.clone(),
                dependency.clone(),
            )?;
        }
    }
    Ok(NativeOperatorToolchainDependencyScope { by_absolute_path })
}

pub(super) fn insert_toolchain_dependency(
    dependencies: &mut BTreeMap<String, NativeOperatorObservedDependency>,
    absolute_path: String,
    dependency: NativeOperatorObservedDependency,
) -> Result<()> {
    validate_normalized_absolute_path(&absolute_path, "toolchain dependency path")?;
    let absolute_path = platform::comparison_path(&absolute_path)?;
    if let Some(existing) = dependencies.get(&absolute_path) {
        if existing != &dependency {
            return Err(NativeOperatorBuilderError::Invalid(format!(
                "toolchain manifests ambiguously own dependency path: {absolute_path}"
            )));
        }
        return Ok(());
    }
    dependencies.insert(absolute_path, dependency);
    Ok(())
}

pub(super) fn expected_source_dependencies(
    translation_unit: &NativeOperatorSourceFileLock,
    closure: &NativeOperatorTranslationUnitDependencyLock,
) -> BTreeSet<NativeOperatorObservedDependency> {
    std::iter::once(translation_unit)
        .chain(closure.headers.iter())
        .map(|locked| NativeOperatorObservedDependency {
            domain: NativeOperatorDependencyDomain::Source,
            path: locked.path.clone(),
            sha256: locked.sha256.clone(),
        })
        .collect()
}

fn validate_observed_dependency(
    context: &str,
    dependency: &NativeOperatorObservedDependency,
) -> Result<()> {
    let path_is_valid = match dependency.domain {
        NativeOperatorDependencyDomain::Source
        | NativeOperatorDependencyDomain::BackendToolchain => {
            validate_relative_path(&dependency.path).is_ok()
        }
        NativeOperatorDependencyDomain::HostToolchain => {
            validate_normalized_absolute_path(&dependency.path, "host dependency").is_ok()
        }
    };
    if !path_is_valid || !is_sha256_digest(&dependency.sha256) {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "{context} observed dependency identity is invalid: {:?}:{}",
            dependency.domain, dependency.path
        )));
    }
    Ok(())
}

pub(super) fn validate_observed_dependencies(
    context: &str,
    dependencies: &[NativeOperatorObservedDependency],
) -> Result<()> {
    if dependencies.is_empty()
        || dependencies.windows(2).any(|pair| pair[0] >= pair[1])
        || dependencies
            .iter()
            .any(|dependency| validate_observed_dependency(context, dependency).is_err())
    {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "{context} observed dependencies are empty, unsorted, duplicated, or invalid"
        )));
    }
    Ok(())
}

pub(super) fn observed_dependency_set_sha256(
    dependencies: &[NativeOperatorObservedDependency],
) -> Result<String> {
    validate_observed_dependencies("<dependency-set>", dependencies)?;
    let bytes =
        serde_json::to_vec(dependencies).map_err(|source| NativeOperatorBuilderError::Json {
            path: PathBuf::from("<dependency-set>"),
            source,
        })?;
    Ok(sha256_bytes(&bytes))
}

pub(super) fn validate_translation_unit_depfile(
    compiler_depfile_path: &Path,
    portable_depfile_path: &Path,
    object_path: &Path,
    source_root: &Path,
    translation_unit: &NativeOperatorSourceFileLock,
    closure: &NativeOperatorTranslationUnitDependencyLock,
    toolchain_scope: &NativeOperatorToolchainDependencyScope,
) -> Result<ValidatedTranslationUnitDepfile> {
    if closure.translation_unit != translation_unit.path {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "dependency closure translation unit mismatch: expected={} actual={}",
            translation_unit.path, closure.translation_unit
        )));
    }
    require_file(compiler_depfile_path)?;
    let raw =
        read_bounded_regular_file(compiler_depfile_path, MAX_DEPFILE_BYTES, "compiler depfile")?;
    let raw_text = std::str::from_utf8(&raw).map_err(|_| {
        NativeOperatorBuilderError::Invalid(format!(
            "compiler depfile is not valid UTF-8: {}",
            compiler_depfile_path.display()
        ))
    })?;
    let (target, dependencies) = parse_make_depfile(raw_text, compiler_depfile_path)?;
    let expected_target = object_path.display().to_string();
    validate_normalized_absolute_path(&expected_target, "compiler depfile object target")?;
    if !platform::same_path(&target, &expected_target) {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "compiler depfile target differs from its exact -MT object: expected={expected_target} actual={target}"
        )));
    }

    let mut observed = BTreeSet::new();
    let mut portable_paths = BTreeMap::new();
    let mut bindings = Vec::with_capacity(dependencies.len());
    for dependency in dependencies {
        let candidate = if Path::new(&dependency).is_absolute() {
            PathBuf::from(&dependency)
        } else {
            source_root.join(&dependency)
        };
        let canonical =
            candidate
                .canonicalize()
                .map_err(|source| NativeOperatorBuilderError::Io {
                    path: candidate.clone(),
                    source,
                })?;
        if !canonical.is_file() {
            return Err(NativeOperatorBuilderError::Invalid(format!(
                "compiler depfile dependency is not a file: {}",
                canonical.display()
            )));
        }
        let (identity, portable_path) = if canonical.starts_with(source_root) {
            let relative = canonical.strip_prefix(source_root).map_err(|_| {
                NativeOperatorBuilderError::Invalid(format!(
                    "compiler depfile dependency escapes the source root: {}",
                    canonical.display()
                ))
            })?;
            let identity = NativeOperatorObservedDependency {
                domain: NativeOperatorDependencyDomain::Source,
                path: path_with_forward_slashes(relative)?,
                sha256: sha256_file(&canonical)?,
            };
            let portable_path = identity.path.clone();
            (identity, portable_path)
        } else {
            let candidate_path = candidate.display().to_string();
            let canonical_path = canonical.display().to_string();
            let identity = toolchain_scope
                .by_absolute_path
                .get(&platform::comparison_path(&candidate_path)?)
                .or_else(|| platform::comparison_path(&canonical_path).ok().and_then(|path| toolchain_scope.by_absolute_path.get(&path)))
                .ok_or_else(|| {
                    NativeOperatorBuilderError::Invalid(format!(
                        "compiler depfile dependency is outside the locked source and toolchain manifests: {}",
                        canonical.display()
                    ))
                })?
                .clone();
            let actual = sha256_file(&canonical)?;
            if actual != identity.sha256 {
                return Err(NativeOperatorBuilderError::Invalid(format!(
                    "toolchain dependency changed while compiling: path={} expected={} actual={actual}",
                    canonical.display(),
                    identity.sha256
                )));
            }
            validate_normalized_absolute_path(
                &canonical_path,
                "compiled depfile canonical toolchain dependency",
            )?;
            (identity, canonical_path)
        };
        validate_observed_dependency("<compiled-depfile>", &identity)?;
        if portable_paths
            .get(&identity)
            .is_some_and(|previous| previous != &portable_path)
        {
            return Err(NativeOperatorBuilderError::Invalid(format!(
                "compiler depfile maps one dependency identity to conflicting portable paths: {:?}:{}",
                identity.domain, identity.path
            )));
        }
        observed.insert(identity.clone());
        portable_paths
            .entry(identity.clone())
            .or_insert_with(|| portable_path.clone());
        // Preserve every compiler occurrence, including absolute/relative
        // aliases, while the canonical dependency set remains unique.
        bindings.push(NativeOperatorDepfileDependencyBinding {
            producer_path: dependency,
            portable_path,
            dependency: identity,
        });
    }

    let expected = expected_source_dependencies(translation_unit, closure);
    let observed_source = observed
        .iter()
        .filter(|dependency| dependency.domain == NativeOperatorDependencyDomain::Source)
        .cloned()
        .collect::<BTreeSet<_>>();
    if observed_source != expected {
        let missing = expected
            .difference(&observed_source)
            .cloned()
            .collect::<Vec<_>>();
        let undeclared = observed_source
            .difference(&expected)
            .cloned()
            .collect::<Vec<_>>();
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "depfile differs from the declared source dependency closure: missing={missing:?} undeclared={undeclared:?}"
        )));
    }

    for locked in std::iter::once(translation_unit).chain(closure.headers.iter()) {
        let path = locked_source_file(source_root, &locked.path)?;
        let actual = sha256_file(&path)?;
        if actual != locked.sha256 {
            return Err(NativeOperatorBuilderError::Invalid(format!(
                "dependency changed while compiling: path={} expected={} actual={actual}",
                locked.path, locked.sha256
            )));
        }
    }
    let observed_dependencies = observed.into_iter().collect::<Vec<_>>();
    let portable_dependencies = observed_dependencies
        .iter()
        .map(|identity| {
            portable_paths.get(identity).cloned().ok_or_else(|| {
                NativeOperatorBuilderError::Invalid(format!(
                    "validated dependency has no portable depfile path: {:?}:{}",
                    identity.domain, identity.path
                ))
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let portable_raw =
        serialize_portable_depfile(&object_path.display().to_string(), &portable_dependencies)?;
    let portable_text = std::str::from_utf8(&portable_raw).expect("portable depfile is UTF-8");
    let verified_dependencies = validate_portable_depfile_pair(
        raw_text,
        compiler_depfile_path,
        portable_text,
        portable_depfile_path,
        &object_path.display().to_string(),
        &source_root.display().to_string(),
        translation_unit,
        closure,
        &bindings,
        toolchain_scope,
    )?;
    if verified_dependencies != observed_dependencies {
        return Err(NativeOperatorBuilderError::Invalid(
            "producer depfile verification changed the typed dependency set".to_string(),
        ));
    }
    atomic_write_bytes(portable_depfile_path, &portable_raw)?;
    Ok(ValidatedTranslationUnitDepfile {
        compiler_sha256: sha256_bytes(&raw),
        portable_sha256: sha256_bytes(&portable_raw),
        bindings,
        observed_dependencies,
    })
}

pub(super) struct ValidatedTranslationUnitDepfile {
    pub(super) compiler_sha256: String,
    pub(super) portable_sha256: String,
    pub(super) bindings: Vec<NativeOperatorDepfileDependencyBinding>,
    pub(super) observed_dependencies: Vec<NativeOperatorObservedDependency>,
}

pub(super) fn validate_depfile_bindings_basic(
    context: &str,
    bindings: &[NativeOperatorDepfileDependencyBinding],
) -> Result<Vec<NativeOperatorObservedDependency>> {
    if bindings.is_empty() || bindings.len() > MAX_DEPFILE_DEPENDENCIES {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "{context} depfile bindings are empty or exceed {MAX_DEPFILE_DEPENDENCIES}"
        )));
    }
    let mut dependencies = BTreeSet::new();
    let mut paths_by_identity = BTreeMap::new();
    let mut identities_by_portable_path = BTreeMap::new();
    for binding in bindings {
        if binding.producer_path.is_empty()
            || binding.producer_path.len() > MAX_DEPFILE_WORD_BYTES
            || binding
                .producer_path
                .chars()
                .any(|character| matches!(character, '\0' | '\n' | '\r'))
            || binding.portable_path.is_empty()
            || binding.portable_path.len() > MAX_DEPFILE_WORD_BYTES
        {
            return Err(NativeOperatorBuilderError::Invalid(format!(
                "{context} depfile binding path is invalid"
            )));
        }
        validate_observed_dependency(context, &binding.dependency)?;
        match binding.dependency.domain {
            NativeOperatorDependencyDomain::Source => {
                validate_relative_path(&binding.portable_path)?;
                if binding.portable_path != binding.dependency.path {
                    return Err(NativeOperatorBuilderError::Invalid(format!(
                        "{context} source depfile binding does not use its locked path"
                    )));
                }
            }
            NativeOperatorDependencyDomain::BackendToolchain
            | NativeOperatorDependencyDomain::HostToolchain => {
                validate_normalized_absolute_path(
                    &binding.portable_path,
                    &format!("{context} toolchain depfile binding"),
                )?;
            }
        }
        let identity_path = (binding.dependency.domain, binding.dependency.path.as_str());
        let identity_value = (
            binding.dependency.sha256.as_str(),
            binding.portable_path.as_str(),
        );
        if paths_by_identity
            .get(&identity_path)
            .is_some_and(|previous| previous != &identity_value)
            || identities_by_portable_path
                .get(binding.portable_path.as_str())
                .is_some_and(|previous| *previous != &binding.dependency)
        {
            return Err(NativeOperatorBuilderError::Invalid(format!(
                "{context} depfile bindings have conflicting dependency identities or portable paths"
            )));
        }
        paths_by_identity
            .entry(identity_path)
            .or_insert(identity_value);
        identities_by_portable_path
            .entry(binding.portable_path.as_str())
            .or_insert(&binding.dependency);
        dependencies.insert(binding.dependency.clone());
    }
    Ok(dependencies.into_iter().collect())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn validate_portable_depfile_pair(
    compiler_raw: &str,
    compiler_depfile_path: &Path,
    portable_raw: &str,
    depfile_path: &Path,
    object_path: &str,
    working_directory: &str,
    translation_unit: &NativeOperatorSourceFileLock,
    closure: &NativeOperatorTranslationUnitDependencyLock,
    bindings: &[NativeOperatorDepfileDependencyBinding],
    toolchain_scope: &NativeOperatorToolchainDependencyScope,
) -> Result<Vec<NativeOperatorObservedDependency>> {
    let (compiler_target, compiler_dependencies) =
        parse_make_depfile(compiler_raw, compiler_depfile_path)?;
    let (target, dependencies) = parse_portable_make_depfile(portable_raw, depfile_path)?;
    validate_normalized_absolute_path(object_path, "portable depfile producer object")?;
    if !platform::same_path(&compiler_target, object_path) || target != object_path {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "compiler or portable depfile target differs from object file: depfile={} compiler_target={compiler_target} portable_target={target}",
            depfile_path.display()
        )));
    }
    validate_normalized_absolute_path(working_directory, "portable depfile working directory")?;
    let expected = expected_source_dependencies(translation_unit, closure);
    let observed = validate_depfile_bindings_basic("<portable-depfile>", bindings)?;
    let expected_compiler_dependencies = bindings
        .iter()
        .map(|binding| binding.producer_path.as_str())
        .collect::<Vec<_>>();
    if compiler_dependencies
        != expected_compiler_dependencies
            .iter()
            .map(|value| (*value).to_string())
            .collect::<Vec<_>>()
    {
        return Err(NativeOperatorBuilderError::Invalid(
            "compiler depfile bytes differ from their ordered typed bindings".to_string(),
        ));
    }
    let portable_by_dependency = bindings
        .iter()
        .map(|binding| (binding.dependency.clone(), binding.portable_path.clone()))
        .collect::<BTreeMap<_, _>>();
    let expected_portable_dependencies = observed
        .iter()
        .map(|dependency| {
            portable_by_dependency
                .get(dependency)
                .cloned()
                .expect("binding dependencies were collected from the same rows")
        })
        .collect::<Vec<_>>();
    let canonical_portable =
        serialize_portable_depfile(object_path, &expected_portable_dependencies)?;
    if dependencies != expected_portable_dependencies
        || portable_raw.as_bytes() != canonical_portable.as_slice()
    {
        return Err(NativeOperatorBuilderError::Invalid(
            "portable depfile bytes differ from their canonical typed bindings".to_string(),
        ));
    }
    for binding in bindings {
        match binding.dependency.domain {
            NativeOperatorDependencyDomain::Source => {
                if platform::source_relative_path(&binding.producer_path, working_directory)?
                    != binding.dependency.path
                {
                    return Err(NativeOperatorBuilderError::Invalid(format!(
                        "source compiler depfile path differs from its locked identity: {}",
                        binding.producer_path
                    )));
                }
            }
            NativeOperatorDependencyDomain::BackendToolchain
            | NativeOperatorDependencyDomain::HostToolchain => {
                let normalized_producer = normalize_absolute_posix_path_lexically(
                    &binding.producer_path,
                    "toolchain compiler depfile binding",
                )?;
                if toolchain_scope.by_absolute_path.get(&normalized_producer)
                    != Some(&binding.dependency)
                    || toolchain_scope
                        .by_absolute_path
                        .get(&platform::comparison_path(&binding.portable_path)?)
                        != Some(&binding.dependency)
                {
                    return Err(NativeOperatorBuilderError::Invalid(format!(
                        "toolchain depfile binding is outside its typed manifest: producer={} portable={}",
                        binding.producer_path, binding.portable_path
                    )));
                }
            }
        }
    }
    let observed_source = observed
        .iter()
        .filter(|dependency| dependency.domain == NativeOperatorDependencyDomain::Source)
        .cloned()
        .collect::<BTreeSet<_>>();
    if observed_source != expected {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "portable depfile differs from locked source dependency closure: expected={expected:?} observed={observed_source:?}"
        )));
    }
    validate_observed_dependencies("<portable-depfile>", &observed)?;
    for dependency in &observed {
        if !bindings
            .iter()
            .any(|binding| &binding.dependency == dependency)
        {
            return Err(NativeOperatorBuilderError::Invalid(format!(
                "portable depfile is missing a binding for {:?}:{}",
                dependency.domain, dependency.path
            )));
        }
    }
    Ok(observed)
}
