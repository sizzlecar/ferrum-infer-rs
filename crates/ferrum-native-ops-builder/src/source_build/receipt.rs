//! Verify source-build receipts against a plan and the evidence files on disk.

use super::commands::{nvcc_policy_flags_for_host, object_file_name_for_host};
use super::cuda_toolkit::validate_cuda_toolkit_manifest;
use super::dependencies::{
    expected_source_dependencies, toolchain_dependency_scope, validate_depfile_bindings_basic,
    validate_observed_dependencies, validate_portable_depfile_pair,
};
use super::depfile_io::validate_normalized_absolute_path;
use super::toolchain::{effective_environment_for_tool_paths, validate_static_toolchain_identity};
use super::*;

pub(crate) fn verify_source_build_receipt_against_plan(
    receipt: &NativeOperatorSourceBuildReceipt,
    receipt_root: &Path,
    plan_path: &Path,
    source_root: &Path,
) -> Result<NativeOperatorSourceBuildPlan> {
    let plan = verify_source_build_receipt_against_plan_portable(receipt, plan_path)?;
    verify_source_build_evidence(receipt, receipt_root, &plan)?;
    let canonical_source_root =
        source_root
            .canonicalize()
            .map_err(|source| NativeOperatorBuilderError::Io {
                path: source_root.to_path_buf(),
                source,
            })?;
    validate_locked_source_tree(&canonical_source_root, &plan)?;
    Ok(plan)
}

pub(crate) fn verify_source_build_receipt_against_plan_portable(
    receipt: &NativeOperatorSourceBuildReceipt,
    plan_path: &Path,
) -> Result<NativeOperatorSourceBuildPlan> {
    require_file(plan_path)?;
    let plan: NativeOperatorSourceBuildPlan = read_json(plan_path)?;
    validate_plan(&plan)?;
    let plan_sha256 = sha256_file(plan_path)?;
    if receipt.plan_sha256 != plan_sha256 {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "{} source-build receipt plan_sha256 mismatch: expected={plan_sha256} actual={}",
            receipt.operator, receipt.plan_sha256
        )));
    }
    if receipt.operator != plan.operator || receipt.source_package != plan.source_package {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "{} source-build receipt does not match its locked plan identity",
            receipt.operator
        )));
    }

    let expected_architecture =
        architecture_argument(plan.architecture, &receipt.compute_capability)?;
    if receipt.architecture_argument != expected_architecture {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "{} source-build architecture argument differs from its plan: expected={expected_architecture} actual={}",
            receipt.operator, receipt.architecture_argument
        )));
    }
    let toolchain = receipt.toolchain.as_ref().ok_or_else(|| {
        NativeOperatorBuilderError::Invalid(format!(
            "{} source-build receipt is missing toolchain provenance",
            receipt.operator
        ))
    })?;
    validate_static_toolchain_identity(&receipt.operator, &toolchain.static_identity)?;
    let static_identity = &toolchain.static_identity;
    let tool_paths = [
        static_identity.cuda_toolkit.nvcc.path.as_str(),
        static_identity.host_toolchain.compiler.path.as_str(),
        static_identity.archiver.path.as_str(),
    ];
    let msvc = platform::is_msvc(static_identity.host_toolchain.host_abi.as_ref());
    let expected_environment = if msvc {
        platform::msvc_environment_for_tools(
            tool_paths,
            &static_identity.host_toolchain.environment,
        )?
    } else {
        effective_environment_for_tool_paths(tool_paths)?
    };
    if receipt.effective_environment != expected_environment {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "{} source-build effective environment differs from the deterministic policy",
            receipt.operator
        )));
    }
    let expected_inputs_sha256 = build_inputs_sha256(
        &plan_sha256,
        &plan.source_package.sha256,
        &expected_architecture,
        &expected_environment,
        Some(static_identity),
        plan_path,
    )?;
    if receipt.inputs_sha256 != expected_inputs_sha256 {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "{} source-build inputs_sha256 mismatch: expected={expected_inputs_sha256} actual={}",
            receipt.operator, receipt.inputs_sha256
        )));
    }
    let object_specs = build_object_cache_specs(
        &plan,
        &expected_architecture,
        static_identity,
        &expected_environment,
    )?;
    if receipt.commands.len() != plan.translation_units.len() + 1 {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "{} source-build command count differs from its plan",
            receipt.operator
        )));
    }
    for (index, ((translation_unit, object_spec), command)) in plan
        .translation_units
        .iter()
        .zip(object_specs.iter())
        .zip(receipt.commands.iter())
        .enumerate()
    {
        let expected_object_file = object_file_name_for_host(index, translation_unit, msvc);
        if msvc
            && command.object_identity.as_ref().is_none_or(|identity| {
                identity.format != NativeOperatorObjectFormat::Coff
                    || identity.class_bits != 64
                    || identity.endianness != NativeOperatorObjectEndianness::Little
                    || identity.machine != 0x8664
            })
        {
            return Err(NativeOperatorBuilderError::Invalid(
                "MSVC source command has no matching x64 COFF identity".to_string(),
            ));
        }
        let closure = &plan.dependency_closures[index];
        if command.translation_unit.as_deref() != Some(translation_unit.path.as_str())
            || command.object_cache_key.as_deref() != Some(object_spec.input_signature_sha256())
            || command.dependency_closure_sha256.as_deref() != Some(closure.closure_sha256.as_str())
            || command.object_file.as_deref().map(platform::basename)
                != Some(expected_object_file.as_str())
        {
            return Err(NativeOperatorBuilderError::Invalid(format!(
                "{} source-build object identity for {} differs from its plan",
                receipt.operator, translation_unit.path
            )));
        }
        let stem = Path::new(&translation_unit.path)
            .file_stem()
            .and_then(|value| value.to_str())
            .unwrap_or("translation_unit");
        let expected_depfile = format!("{index:08}-{stem}.d");
        let expected_compiler_depfile = format!("{index:08}-{stem}.compiler.raw.d");
        let mut expected_argv = vec![
            platform::nvcc_program(&static_identity.cuda_toolkit.nvcc.path, msvc)?,
            "-c".to_string(),
            translation_unit.path.clone(),
            "-o".to_string(),
            expected_object_file.clone(),
            expected_architecture.clone(),
            "-ccbin".to_string(),
            platform::nvcc_ccbin_argument(&static_identity.host_toolchain.compiler.path, msvc)?,
            if msvc { "-MD" } else { "-MMD" }.to_string(),
            "-MF".to_string(),
            expected_compiler_depfile.clone(),
            "-MT".to_string(),
            expected_object_file.clone(),
        ];
        expected_argv.extend(plan.include_dirs.iter().map(|path| format!("-I{path}")));
        expected_argv.extend(plan.defines.iter().map(|define| format!("-D{define}")));
        expected_argv.extend(nvcc_policy_flags_for_host(&plan.nvcc_policy, msvc));
        expected_argv.push("--threads".to_string());
        expected_argv.push(receipt.nvcc_threads.to_string());
        let mut actual_argv = command.argv.clone();
        if msvc {
            let object = command.object_file.as_deref().ok_or_else(|| {
                NativeOperatorBuilderError::Invalid(
                    "MSVC source command has no object target".to_string(),
                )
            })?;
            let target = platform::nvcc_dependency_target(object, true)?;
            if actual_argv.get(12) != Some(&target) {
                return Err(NativeOperatorBuilderError::Invalid(format!(
                    "{} source-build -MT for {} differs from its exact encoded object path",
                    receipt.operator, translation_unit.path
                )));
            }
        }
        if let Some(output) = actual_argv.get_mut(4) {
            *output = platform::basename(output).to_string();
        }
        for argument in [10_usize, 12] {
            if let Some(path) = actual_argv.get_mut(argument) {
                *path = platform::basename(path).to_string();
            }
        }
        if actual_argv != expected_argv {
            return Err(NativeOperatorBuilderError::Invalid(format!(
                "{} source-build argv for {} differs from its locked plan",
                receipt.operator, translation_unit.path
            )));
        }
        validate_observed_dependencies(
            &format!("{}:{}", receipt.operator, translation_unit.path),
            &command.observed_dependencies,
        )?;
        let expected_source = expected_source_dependencies(translation_unit, closure);
        let observed_source = command
            .observed_dependencies
            .iter()
            .filter(|dependency| dependency.domain == NativeOperatorDependencyDomain::Source)
            .cloned()
            .collect::<BTreeSet<_>>();
        if observed_source != expected_source {
            return Err(NativeOperatorBuilderError::Invalid(format!(
                "{} source-build source dependency evidence for {} differs from its locked closure",
                receipt.operator, translation_unit.path
            )));
        }
        let expected_depfile_relative = format!("depfiles/{expected_depfile}");
        let expected_compiler_depfile_relative = format!("depfiles/{expected_compiler_depfile}");
        let binding_dependencies = validate_depfile_bindings_basic(
            &format!("{}:{}", receipt.operator, translation_unit.path),
            &command.depfile_bindings,
        )?;
        match command.object_cache_status {
            Some(NativeOperatorSourceObjectCacheStatus::Published)
                if command.dependency_validation
                    == Some(NativeOperatorDependencyValidation::Depfile)
                    && command.compiler_depfile.as_deref()
                        == Some(expected_compiler_depfile_relative.as_str())
                    && command
                        .compiler_depfile_sha256
                        .as_deref()
                        .is_some_and(is_sha256_digest)
                    && command.depfile.as_deref() == Some(expected_depfile_relative.as_str())
                    && command
                        .depfile_sha256
                        .as_deref()
                        .is_some_and(is_sha256_digest)
                    && command.depfile_producer_working_directory.as_deref()
                        == Some(command.working_directory.as_str())
                    && command.depfile_producer_object_file.as_deref()
                        == command.object_file.as_deref()
                    && binding_dependencies == command.observed_dependencies => {}
            Some(NativeOperatorSourceObjectCacheStatus::Hit)
                if command.dependency_validation
                    == Some(NativeOperatorDependencyValidation::CacheProof)
                    && command.compiler_depfile.as_deref()
                        == Some(expected_compiler_depfile_relative.as_str())
                    && command
                        .compiler_depfile_sha256
                        .as_deref()
                        .is_some_and(is_sha256_digest)
                    && command.depfile.as_deref() == Some(expected_depfile_relative.as_str())
                    && command
                        .depfile_sha256
                        .as_deref()
                        .is_some_and(is_sha256_digest)
                    && command
                        .depfile_producer_working_directory
                        .as_deref()
                        .is_some_and(|path| {
                            validate_normalized_absolute_path(
                                path,
                                "cached producer working directory",
                            )
                            .is_ok()
                        })
                    && command
                        .depfile_producer_object_file
                        .as_deref()
                        .is_some_and(|path| {
                            validate_normalized_absolute_path(path, "cached producer object")
                                .is_ok()
                                && platform::basename(path) == expected_object_file
                        })
                    && binding_dependencies == command.observed_dependencies => {}
            _ => {
                return Err(NativeOperatorBuilderError::Invalid(format!(
                    "{} source-build dependency evidence for {} differs from its locked plan",
                    receipt.operator, translation_unit.path
                )))
            }
        }
    }
    match &toolchain.miss_probe {
        Some(probe)
            if probe.probed_for_misses == receipt.compiled_translation_units
                && !receipt.compiled_translation_units.is_empty()
                && !probe.nvcc_version.trim().is_empty()
                && probe.host_compiler_version
                    == static_identity.host_toolchain.compiler_version
                && !probe.archiver_version.trim().is_empty()
                && probe.host_target == static_identity.host_toolchain.target => {}
        None if receipt.compiled_translation_units.is_empty() => {}
        _ => {
            return Err(NativeOperatorBuilderError::Invalid(format!(
                "{} source-build miss-only toolchain probe differs from compiled translation units",
                receipt.operator
            )))
        }
    }
    let archive_command = receipt.commands.last().expect("command count checked");
    if msvc
        && (archive_command
            .argv
            .iter()
            .skip(3)
            .any(|value| value != platform::basename(value))
            || receipt
                .commands
                .iter()
                .filter_map(|command| command.object_file.as_deref())
                .any(|path| {
                    platform::parent(path).is_none_or(|parent| {
                        !platform::same_path(parent, &archive_command.working_directory)
                    })
                }))
    {
        return Err(NativeOperatorBuilderError::Invalid(
            "MSVC librarian must archive the exact object basenames from their recorded directory"
                .to_string(),
        ));
    }
    let actual_archive_argv = archive_command
        .argv
        .iter()
        .enumerate()
        .map(|(index, value)| {
            if index == 2 && msvc {
                value
                    .strip_prefix("/OUT:")
                    .map(|path| format!("/OUT:{}", platform::basename(path)))
                    .unwrap_or_else(|| value.clone())
            } else if index >= 2 {
                platform::basename(value).to_string()
            } else {
                value.clone()
            }
        })
        .collect::<Vec<_>>();
    let expected_archive_file = platform::archive_file(&plan.archive_file, msvc);
    let expected_archive_argv = platform::archive_argv(
        &static_identity.archiver.path,
        &expected_archive_file,
        plan.translation_units
            .iter()
            .enumerate()
            .map(|(index, translation_unit)| {
                object_file_name_for_host(index, translation_unit, msvc)
            }),
        msvc,
    );
    if actual_archive_argv != expected_archive_argv
        || receipt.archive_file.as_deref() != Some(expected_archive_file.as_str())
    {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "{} source-build archive command differs from its locked plan",
            receipt.operator
        )));
    }
    Ok(plan)
}

pub(crate) fn verify_source_build_evidence(
    receipt: &NativeOperatorSourceBuildReceipt,
    receipt_root: &Path,
    plan: &NativeOperatorSourceBuildPlan,
) -> Result<()> {
    let toolchain = receipt.toolchain.as_ref().ok_or_else(|| {
        NativeOperatorBuilderError::Invalid(format!(
            "{} source-build receipt is missing toolchain provenance",
            receipt.operator
        ))
    })?;
    let manifest_evidence = &toolchain.static_identity.cuda_toolkit.manifest;
    let manifest_path =
        resolve_source_build_evidence_file(receipt_root, &receipt.operator, manifest_evidence)?;
    let manifest: NativeOperatorCudaToolkitManifest = read_json(&manifest_path)?;
    validate_cuda_toolkit_manifest(
        &receipt.operator,
        &toolchain.static_identity.cuda_toolkit,
        &manifest,
    )?;
    let host_identity = &toolchain.static_identity.host_toolchain;
    let host_manifest_path = resolve_source_build_evidence_file(
        receipt_root,
        &receipt.operator,
        &host_identity.manifest,
    )?;
    let host_manifest: NativeOperatorHostToolchainManifest = read_json(&host_manifest_path)?;
    validate_host_toolchain_manifest(&receipt.operator, &host_manifest)?;
    if host_manifest.compiler != host_identity.compiler
        || host_manifest.compiler_version != host_identity.compiler_version
        || host_manifest.target != host_identity.target
        || host_manifest.host_abi != host_identity.host_abi
        || host_manifest.environment != host_identity.environment
    {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "{} host toolchain manifest differs from its receipt identity",
            receipt.operator
        )));
    }
    if platform::is_msvc(host_identity.host_abi.as_ref()) {
        let archive_file = receipt.archive_file.as_deref().ok_or_else(|| {
            NativeOperatorBuilderError::Invalid("MSVC receipt has no archive".to_string())
        })?;
        let archive = resolve_source_build_relative_file(receipt_root, archive_file)?;
        if receipt.archive_sha256.as_deref() != Some(sha256_file(&archive)?.as_str()) {
            return Err(NativeOperatorBuilderError::Invalid(
                "MSVC source archive hash differs from receipt".to_string(),
            ));
        }
        validate_msvc_archive_against_commands(
            &archive,
            &receipt.commands,
            host_identity.host_abi.as_ref(),
        )?;
    }
    let toolchain_dependency_scope =
        toolchain_dependency_scope(&toolchain.static_identity, &manifest, &host_manifest)?;
    for (index, command) in receipt
        .commands
        .iter()
        .take(plan.translation_units.len())
        .enumerate()
    {
        if !matches!(
            command.dependency_validation,
            Some(
                NativeOperatorDependencyValidation::Depfile
                    | NativeOperatorDependencyValidation::CacheProof
            )
        ) {
            continue;
        }
        let compiler_relative = command.compiler_depfile.as_deref().ok_or_else(|| {
            NativeOperatorBuilderError::Invalid(format!(
                "{} compiled source-build command is missing compiler depfile evidence",
                receipt.operator
            ))
        })?;
        let compiler_sha256 = command.compiler_depfile_sha256.as_deref().ok_or_else(|| {
            NativeOperatorBuilderError::Invalid(format!(
                "{} compiled source-build command is missing compiler depfile sha256",
                receipt.operator
            ))
        })?;
        let compiler_path = resolve_source_build_relative_file(receipt_root, compiler_relative)?;
        let compiler_bytes = read_bounded_regular_file(
            &compiler_path,
            MAX_DEPFILE_BYTES,
            "source-build compiler depfile",
        )?;
        let compiler_actual = sha256_bytes(&compiler_bytes);
        if compiler_actual != compiler_sha256 {
            return Err(NativeOperatorBuilderError::Invalid(format!(
                "{} source-build compiler depfile sha256 mismatch: path={compiler_relative} expected={compiler_sha256} actual={compiler_actual}",
                receipt.operator
            )));
        }
        let compiler_raw = std::str::from_utf8(&compiler_bytes).map_err(|_| {
            NativeOperatorBuilderError::Invalid(format!(
                "{} source-build compiler depfile is not UTF-8: {compiler_relative}",
                receipt.operator
            ))
        })?;
        let relative = command.depfile.as_deref().ok_or_else(|| {
            NativeOperatorBuilderError::Invalid(format!(
                "{} compiled source-build command is missing portable depfile evidence",
                receipt.operator
            ))
        })?;
        let sha256 = command.depfile_sha256.as_deref().ok_or_else(|| {
            NativeOperatorBuilderError::Invalid(format!(
                "{} compiled source-build command is missing depfile sha256",
                receipt.operator
            ))
        })?;
        let path = resolve_source_build_relative_file(receipt_root, relative)?;
        let bytes =
            read_bounded_regular_file(&path, MAX_DEPFILE_BYTES, "source-build portable depfile")?;
        let actual = sha256_bytes(&bytes);
        if actual != sha256 {
            return Err(NativeOperatorBuilderError::Invalid(format!(
                "{} source-build depfile sha256 mismatch: path={relative} expected={sha256} actual={actual}",
                receipt.operator
            )));
        }
        let raw = std::str::from_utf8(&bytes).map_err(|_| {
            NativeOperatorBuilderError::Invalid(format!(
                "{} source-build portable depfile is not UTF-8: {relative}",
                receipt.operator
            ))
        })?;
        let producer_object_file =
            command
                .depfile_producer_object_file
                .as_deref()
                .ok_or_else(|| {
                    NativeOperatorBuilderError::Invalid(format!(
                        "{} compiled source-build command is missing depfile producer object",
                        receipt.operator
                    ))
                })?;
        let producer_working_directory = command
            .depfile_producer_working_directory
            .as_deref()
            .ok_or_else(|| {
                NativeOperatorBuilderError::Invalid(format!(
                    "{} compiled source-build command is missing depfile producer working directory",
                    receipt.operator
                ))
            })?;
        command.object_file.as_deref().ok_or_else(|| {
            NativeOperatorBuilderError::Invalid(format!(
                "{} source-build command is missing object path for depfile validation",
                receipt.operator
            ))
        })?;
        let observed = validate_portable_depfile_pair(
            compiler_raw,
            &compiler_path,
            raw,
            &path,
            producer_object_file,
            producer_working_directory,
            &plan.translation_units[index],
            &plan.dependency_closures[index],
            &command.depfile_bindings,
            &toolchain_dependency_scope,
        )?;
        if observed != command.observed_dependencies {
            return Err(NativeOperatorBuilderError::Invalid(format!(
                "{} source-build depfile semantics differ from receipt evidence: path={relative}",
                receipt.operator
            )));
        }
    }
    Ok(())
}

pub(super) fn resolve_source_build_evidence_file(
    root: &Path,
    operator: &str,
    evidence: &NativeOperatorEvidenceFile,
) -> Result<PathBuf> {
    if !is_sha256_digest(&evidence.sha256) || evidence.size_bytes == 0 {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "{operator} source-build evidence identity is incomplete: {}",
            evidence.path
        )));
    }
    let path = resolve_source_build_relative_file(root, &evidence.path)?;
    let size_bytes = fs::metadata(&path)
        .map_err(|source| NativeOperatorBuilderError::Io {
            path: path.clone(),
            source,
        })?
        .len();
    let sha256 = sha256_file(&path)?;
    if size_bytes != evidence.size_bytes || sha256 != evidence.sha256 {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "{operator} source-build evidence mismatch: path={} expected_size={} actual_size={size_bytes} expected_sha256={} actual_sha256={sha256}",
            evidence.path, evidence.size_bytes, evidence.sha256
        )));
    }
    Ok(path)
}

fn resolve_source_build_relative_file(root: &Path, relative: &str) -> Result<PathBuf> {
    validate_relative_path(relative)?;
    let canonical_root = root
        .canonicalize()
        .map_err(|source| NativeOperatorBuilderError::Io {
            path: root.to_path_buf(),
            source,
        })?;
    let path = canonical_root.join(relative);
    let canonical = path
        .canonicalize()
        .map_err(|source| NativeOperatorBuilderError::Io {
            path: path.clone(),
            source,
        })?;
    if !canonical.starts_with(&canonical_root) || !canonical.is_file() {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "source-build evidence escapes its root or is not a file: {relative}"
        )));
    }
    Ok(canonical)
}
