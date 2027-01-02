//! Locked, independently runnable native source-build plans.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use ferrum_native_ops::{
    CudaNativeBuildUnit, NativeBuildArtifactCache, NativeBuildArtifactLookup,
    NativeBuildArtifactSpec,
};
use ferrum_types::{is_sha256_digest, NativeOperatorBackend, NativeOperatorSourcePackage};
use ferrum_types::{NativeOperatorCompilerFlavor, NativeOperatorHostAbi};
use serde::{Deserialize, Serialize};
use tempfile::NamedTempFile;

use super::{
    read_json, require_file, sha256_bytes, sha256_file, symbol_slug, validate_relative_path,
    write_json, NativeOperatorBuilderError, NativeOperatorEvidenceFile, Result,
};

mod cache;
mod commands;
mod cuda_toolkit;
mod dependencies;
mod dependency_import;
mod dependency_proof;
mod depfile;
mod depfile_io;
mod host_toolchain;
mod objects;
mod plan;
pub(crate) mod platform;
mod receipt;
mod schema;
mod toolchain;

#[cfg(all(test, unix))]
mod tests;
#[cfg(test)]
mod windows_tests;

pub use dependency_import::lock_native_operator_source_dependencies;
pub(crate) use objects::*;
pub use plan::lock_native_operator_source_definition;
pub(crate) use receipt::{
    verify_source_build_evidence, verify_source_build_receipt_against_plan,
    verify_source_build_receipt_against_plan_portable,
};
pub use schema::*;
pub(crate) use toolchain::{compiler_target, tool_identity};

use cache::{build_inputs_sha256, build_object_cache_specs, publish_validated_object};
use commands::{
    append_command_stream, architecture_argument, build_commands, run_logged_command,
    validate_compute_capability, write_command_stream,
};
use dependencies::{load_toolchain_dependency_scope, validate_translation_unit_depfile};
use dependency_proof::restore_object_dependency_proof;
use depfile_io::{
    normalize_absolute_posix_path_lexically, normalize_portable_relative_path, parse_make_depfile,
    read_bounded_regular_file,
};
use host_toolchain::{
    collect_host_toolchain_scope_files, compiler_probe_sha256, validate_host_toolchain_manifest,
};
use plan::{
    is_git_oid, locked_source_file, validate_definition, validate_locked_source_tree, validate_plan,
};
use toolchain::{
    effective_build_environment, path_with_forward_slashes, probe_source_toolchain,
    resolve_static_toolchain, tool_file_identity, validate_cuda_toolkit_unchanged,
    validate_host_toolchain_unchanged, validate_tool_file_unchanged,
};

#[cfg(test)]
use cache::NativeOperatorBuildInputIdentity;
#[cfg(test)]
use commands::nvcc_policy_flags_for_host;
#[cfg(test)]
use dependencies::{
    expected_source_dependencies, validate_depfile_bindings_basic, validate_portable_depfile_pair,
    NativeOperatorToolchainDependencyScope,
};
#[cfg(test)]
use dependency_proof::publish_object_dependency_proof;
#[cfg(test)]
use depfile_io::{escape_make_word, parse_portable_make_depfile, serialize_portable_depfile};
#[cfg(test)]
use host_toolchain::refresh_host_toolchain_manifest;
#[cfg(all(test, windows))]
use host_toolchain::{host_toolchain_manifest_matches_current, rebuild_host_toolchain_manifest};
#[cfg(test)]
use toolchain::{tool_version, validate_static_toolchain_identity};

pub use ferrum_native_ops::{
    NativeOperatorObjectEndianness, NativeOperatorObjectFormat, NativeOperatorObjectIdentity,
};

pub const NATIVE_OPERATOR_SOURCE_DEFINITION_SCHEMA_VERSION: u32 = 3;
pub const NATIVE_OPERATOR_SOURCE_BUILD_PLAN_SCHEMA_VERSION: u32 = 3;
pub const NATIVE_OPERATOR_SOURCE_BUILD_RECEIPT_SCHEMA_VERSION: u32 = 7;
// Older entries could be published before final toolchain validation. Even
// a matching dependency proof cannot show that their build passed that check.
pub const NATIVE_OPERATOR_SOURCE_OBJECT_BUILD_CONTRACT_VERSION: u32 = 8;
pub const NATIVE_OPERATOR_CUDA_TOOLKIT_MANIFEST_SCHEMA_VERSION: u32 = 1;
pub const NATIVE_OPERATOR_HOST_TOOLCHAIN_MANIFEST_SCHEMA_VERSION: u32 = 2;
pub const NATIVE_OPERATOR_OBJECT_DEPENDENCY_PROOF_SCHEMA_VERSION: u32 = 3;
const MAX_DEPFILE_BYTES: usize = 16 * 1024 * 1024;
const MAX_DEPFILE_DEPENDENCIES: usize = 250_000;
const MAX_DEPFILE_WORD_BYTES: usize = 16 * 1024;

pub fn run_native_operator_source_build(
    request: &NativeOperatorSourceBuildRequest,
) -> Result<NativeOperatorSourceBuildReceipt> {
    require_file(&request.plan_path)?;
    if request.output_dir.exists() {
        return Err(NativeOperatorBuilderError::OutputExists(
            request.output_dir.clone(),
        ));
    }
    if !request.output_dir.is_absolute() {
        return Err(NativeOperatorBuilderError::Invalid(
            "source build output_dir must be absolute".to_string(),
        ));
    }
    if !request.object_cache_dir.is_absolute() {
        return Err(NativeOperatorBuilderError::Invalid(
            "source build object_cache_dir must be absolute".to_string(),
        ));
    }
    if [
        &request.nvcc_path,
        &request.ccbin_path,
        &request.ar_path,
        &request.cuda_toolkit_root,
    ]
    .iter()
    .any(|path| !path.is_absolute())
    {
        return Err(NativeOperatorBuilderError::Invalid(
            "source build tool paths and cuda_toolkit_root must be absolute".to_string(),
        ));
    }
    validate_compute_capability(&request.compute_capability)?;
    if request.nvcc_threads == 0 {
        return Err(NativeOperatorBuilderError::Invalid(
            "nvcc_threads must be greater than zero".to_string(),
        ));
    }
    if !is_git_oid(&request.builder_sha) {
        return Err(NativeOperatorBuilderError::Invalid(
            "builder_sha must be a lowercase 40- or 64-hex git object id".to_string(),
        ));
    }
    let plan: NativeOperatorSourceBuildPlan = read_json(&request.plan_path)?;
    validate_plan(&plan)?;
    let plan_sha256 = sha256_file(&request.plan_path)?;
    let canonical_root =
        request
            .source_root
            .canonicalize()
            .map_err(|source| NativeOperatorBuilderError::Io {
                path: request.source_root.clone(),
                source,
            })?;
    validate_locked_source_tree(&canonical_root, &plan)?;
    let architecture_argument =
        architecture_argument(plan.architecture, &request.compute_capability)?;
    let started_unix_ms = unix_ms();
    let started = Instant::now();
    fs::create_dir_all(&request.output_dir).map_err(|source| NativeOperatorBuilderError::Io {
        path: request.output_dir.clone(),
        source,
    })?;
    let receipt_path = request.output_dir.join("source-build.receipt.json");
    let logs_dir = request.output_dir.join("logs");
    let objects_dir = request.output_dir.join("objects");
    let depfiles_dir = request.output_dir.join("depfiles");
    fs::create_dir_all(&logs_dir).map_err(|source| NativeOperatorBuilderError::Io {
        path: logs_dir.clone(),
        source,
    })?;
    if !request.plan_only {
        fs::create_dir_all(&objects_dir).map_err(|source| NativeOperatorBuilderError::Io {
            path: objects_dir.clone(),
            source,
        })?;
        fs::create_dir_all(&depfiles_dir).map_err(|source| NativeOperatorBuilderError::Io {
            path: depfiles_dir.clone(),
            source,
        })?;
    }

    let mut phase_timings = NativeOperatorSourceBuildTimings::default();
    let (toolchain, toolchain_failure) = if request.plan_only {
        (None, None)
    } else {
        let phase_started = Instant::now();
        let result = resolve_static_toolchain(request, &mut phase_timings);
        phase_timings.static_toolchain_ms = Some(millis(phase_started.elapsed()));
        match result {
            Ok(toolchain) => (Some(toolchain), None),
            Err(error) => (None, Some(error.to_string())),
        }
    };
    let effective_environment = effective_build_environment(request, toolchain.as_ref())?;
    let inputs_sha256 = build_inputs_sha256(
        &plan_sha256,
        &plan.source_package.sha256,
        &architecture_argument,
        &effective_environment,
        toolchain
            .as_ref()
            .map(|toolchain| &toolchain.static_identity),
        &receipt_path,
    )?;
    let mut commands = build_commands(
        request,
        &plan,
        &canonical_root,
        &architecture_argument,
        &objects_dir,
        &logs_dir,
        toolchain.as_ref(),
        &effective_environment,
    )?;
    let initial_log = if request.plan_only {
        b"plan-only: command was not executed\n".as_slice()
    } else {
        b"pending: command has not executed\n".as_slice()
    };
    for command in &commands {
        write_command_stream(
            &request.output_dir.join(&command.stdout_log),
            "stdout",
            &command.argv,
            initial_log,
        )?;
        write_command_stream(
            &request.output_dir.join(&command.stderr_log),
            "stderr",
            &command.argv,
            initial_log,
        )?;
    }
    let mut receipt = NativeOperatorSourceBuildReceipt {
        schema_version: NATIVE_OPERATOR_SOURCE_BUILD_RECEIPT_SCHEMA_VERSION,
        status: if request.plan_only {
            NativeOperatorSourceBuildStatus::Plan
        } else {
            NativeOperatorSourceBuildStatus::Reject
        },
        operator: plan.operator.clone(),
        plan_only: request.plan_only,
        plan_sha256,
        source_package: plan.source_package.clone(),
        builder_sha: request.builder_sha.clone(),
        compute_capability: request.compute_capability.clone(),
        architecture_argument,
        nvcc_threads: request.nvcc_threads,
        object_cache_root: request.object_cache_dir.display().to_string(),
        toolchain,
        effective_environment,
        inputs_sha256,
        commands: commands.clone(),
        compiled_translation_units: Vec::new(),
        cache_hit_translation_units: Vec::new(),
        archive_file: None,
        archive_sha256: None,
        started_unix_ms,
        elapsed_ms: 0,
        phase_timings: Some(phase_timings),
        failure_class: None,
    };
    if request.plan_only {
        receipt.elapsed_ms = millis(started.elapsed());
        write_json(&receipt_path, &receipt)?;
        return Ok(receipt);
    }
    if let Some(error) = toolchain_failure {
        receipt.elapsed_ms = millis(started.elapsed());
        return reject_source_build(
            &receipt_path,
            &mut receipt,
            format!("toolchain_preflight_failed:{error}"),
        );
    }
    let phase_started = Instant::now();
    let toolchain_dependency_scope = match load_toolchain_dependency_scope(
        &request.output_dir,
        &receipt
            .toolchain
            .as_ref()
            .expect("actual source build has a resolved toolchain")
            .static_identity,
    ) {
        Ok(scope) => scope,
        Err(error) => {
            receipt.elapsed_ms = millis(started.elapsed());
            return reject_source_build(
                &receipt_path,
                &mut receipt,
                format!("toolchain_dependency_scope_failed:{error}"),
            );
        }
    };
    receipt.phase_timings.as_mut().unwrap().dependency_scope_ms =
        Some(millis(phase_started.elapsed()));
    let object_cache = match NativeBuildArtifactCache::new(&request.object_cache_dir) {
        Ok(cache) => cache,
        Err(error) => {
            receipt.elapsed_ms = millis(started.elapsed());
            return reject_source_build(
                &receipt_path,
                &mut receipt,
                format!("object_cache_init_failed:{error}"),
            );
        }
    };
    let object_specs = match build_object_cache_specs(
        &plan,
        &receipt.architecture_argument,
        receipt
            .toolchain
            .as_ref()
            .map(|toolchain| &toolchain.static_identity)
            .expect("actual source build has a resolved toolchain"),
        &receipt.effective_environment,
    ) {
        Ok(specs) => specs,
        Err(error) => {
            receipt.elapsed_ms = millis(started.elapsed());
            return reject_source_build(
                &receipt_path,
                &mut receipt,
                format!("object_cache_spec_failed:{error}"),
            );
        }
    };
    for (command, spec) in commands.iter_mut().zip(object_specs.iter()) {
        command.object_cache_key = Some(spec.input_signature_sha256().to_string());
    }
    receipt.commands = commands.clone();
    receipt.failure_class = Some("build_incomplete".to_string());
    write_json(&receipt_path, &receipt)?;

    let mut expected_object_identity: Option<NativeOperatorObjectIdentity> = None;
    let mut miss_indices = Vec::new();
    let cache_lookup_started = Instant::now();
    for index in 0..plan.translation_units.len() {
        let translation_unit = &plan.translation_units[index];
        let object_path = PathBuf::from(
            commands[index]
                .object_file
                .as_deref()
                .expect("translation-unit command has an object file"),
        );
        let lookup_started = Instant::now();
        match object_cache.restore(&object_specs[index], &object_path) {
            Ok(NativeBuildArtifactLookup::Hit(cache_receipt)) => {
                let compiler_depfile_relative = commands[index]
                    .compiler_depfile
                    .as_deref()
                    .expect("translation-unit command has compiler depfile output")
                    .to_string();
                let compiler_depfile_path = request.output_dir.join(&compiler_depfile_relative);
                let depfile_relative = commands[index]
                    .depfile
                    .as_deref()
                    .expect("translation-unit command has depfile output")
                    .to_string();
                let depfile_path = request.output_dir.join(&depfile_relative);
                let dependency_proof = match restore_object_dependency_proof(
                    &cache_receipt.cache_entry,
                    object_specs[index].input_signature_sha256(),
                    &cache_receipt.artifact_sha256,
                    &plan.dependency_closures[index],
                    translation_unit,
                    &object_path,
                    &compiler_depfile_path,
                    &depfile_path,
                    &toolchain_dependency_scope,
                ) {
                    Ok(Some(proof)) => proof,
                    Ok(None) => {
                        fs::remove_file(&object_path).map_err(|source| {
                            NativeOperatorBuilderError::Io {
                                path: object_path.clone(),
                                source,
                            }
                        })?;
                        commands[index].object_cache_status =
                            Some(NativeOperatorSourceObjectCacheStatus::Miss);
                        append_command_stream(
                            &request.output_dir.join(&commands[index].stdout_log),
                            b"object-cache-miss: dependency-proof-absent\n",
                        )?;
                        miss_indices.push(index);
                        continue;
                    }
                    Err(error) => {
                        commands[index].object_cache_status =
                            Some(NativeOperatorSourceObjectCacheStatus::Rejected);
                        receipt.commands = commands.clone();
                        receipt.elapsed_ms = millis(started.elapsed());
                        return reject_source_build(
                            &receipt_path,
                            &mut receipt,
                            format!("cached_dependency_proof_failed:{index}:{error}"),
                        );
                    }
                };
                commands[index].object_cache_status =
                    Some(NativeOperatorSourceObjectCacheStatus::Hit);
                commands[index].object_cache_entry =
                    Some(cache_receipt.cache_entry.display().to_string());
                commands[index].object_sha256 = Some(cache_receipt.artifact_sha256);
                let object_size_bytes = match native_object_size(&object_path) {
                    Ok(size_bytes) => size_bytes,
                    Err(error) => {
                        commands[index].object_cache_status =
                            Some(NativeOperatorSourceObjectCacheStatus::Rejected);
                        receipt.commands = commands.clone();
                        receipt.elapsed_ms = millis(started.elapsed());
                        return reject_source_build(
                            &receipt_path,
                            &mut receipt,
                            format!("cached_object_size_failed:{index}:{error}"),
                        );
                    }
                };
                commands[index].object_size_bytes = Some(object_size_bytes);
                let object_identity = match native_object_identity_for_host(
                    &object_path,
                    receipt.toolchain.as_ref().and_then(|toolchain| {
                        toolchain.static_identity.host_toolchain.host_abi.as_ref()
                    }),
                ) {
                    Ok(identity) => identity,
                    Err(error) => {
                        commands[index].object_cache_status =
                            Some(NativeOperatorSourceObjectCacheStatus::Rejected);
                        receipt.commands = commands.clone();
                        receipt.elapsed_ms = millis(started.elapsed());
                        return reject_source_build(
                            &receipt_path,
                            &mut receipt,
                            format!("cached_object_identity_failed:{index}:{error}"),
                        );
                    }
                };
                if expected_object_identity
                    .as_ref()
                    .is_some_and(|expected| expected != &object_identity)
                {
                    commands[index].object_cache_status =
                        Some(NativeOperatorSourceObjectCacheStatus::Rejected);
                    receipt.commands = commands.clone();
                    receipt.elapsed_ms = millis(started.elapsed());
                    return reject_source_build(
                        &receipt_path,
                        &mut receipt,
                        format!("cached_object_target_mismatch:{index}"),
                    );
                }
                expected_object_identity.get_or_insert_with(|| object_identity.clone());
                commands[index].object_identity = Some(object_identity);
                commands[index].dependency_validation =
                    Some(NativeOperatorDependencyValidation::CacheProof);
                commands[index].compiler_depfile_sha256 =
                    Some(dependency_proof.compiler_depfile_sha256);
                commands[index].depfile_sha256 = Some(dependency_proof.depfile_sha256);
                commands[index].depfile_producer_working_directory =
                    Some(dependency_proof.producer_working_directory);
                commands[index].depfile_producer_object_file =
                    Some(dependency_proof.producer_object_file);
                commands[index].depfile_bindings = dependency_proof.depfile_bindings;
                commands[index].observed_dependencies = dependency_proof.observed_dependencies;
                commands[index].elapsed_ms = Some(millis(lookup_started.elapsed()));
                append_command_stream(
                    &request.output_dir.join(&commands[index].stdout_log),
                    b"object-cache-hit: translation-unit compilation and miss-only probes were not executed\n",
                )?;
                receipt
                    .cache_hit_translation_units
                    .push(translation_unit.path.clone());
            }
            Ok(NativeBuildArtifactLookup::Miss { reason }) => {
                commands[index].object_cache_status =
                    Some(NativeOperatorSourceObjectCacheStatus::Miss);
                append_command_stream(
                    &request.output_dir.join(&commands[index].stdout_log),
                    format!("object-cache-miss: {reason}\n").as_bytes(),
                )?;
                miss_indices.push(index);
            }
            Err(error) => {
                commands[index].object_cache_status =
                    Some(NativeOperatorSourceObjectCacheStatus::Rejected);
                receipt.commands = commands.clone();
                receipt.elapsed_ms = millis(started.elapsed());
                return reject_source_build(
                    &receipt_path,
                    &mut receipt,
                    format!("object_cache_restore_failed:{index}:{error}"),
                );
            }
        }
    }
    receipt
        .phase_timings
        .as_mut()
        .unwrap()
        .object_cache_lookup_ms = Some(millis(cache_lookup_started.elapsed()));
    receipt.commands = commands.clone();
    receipt.elapsed_ms = millis(started.elapsed());
    write_json(&receipt_path, &receipt)?;

    if !miss_indices.is_empty() {
        let phase_started = Instant::now();
        let missed_translation_units = miss_indices
            .iter()
            .map(|index| plan.translation_units[*index].path.clone())
            .collect::<Vec<_>>();
        let static_identity = receipt
            .toolchain
            .as_ref()
            .expect("actual source build has a resolved toolchain")
            .static_identity
            .clone();
        let probe = match probe_source_toolchain(
            &static_identity,
            &receipt.effective_environment,
            missed_translation_units,
        ) {
            Ok(probe) => probe,
            Err(error) => {
                receipt.commands = commands.clone();
                receipt.elapsed_ms = millis(started.elapsed());
                return reject_source_build(
                    &receipt_path,
                    &mut receipt,
                    format!("toolchain_miss_probe_failed:{error}"),
                );
            }
        };
        receipt
            .toolchain
            .as_mut()
            .expect("actual source build has a resolved toolchain")
            .miss_probe = Some(probe);
        receipt.phase_timings.as_mut().unwrap().miss_probe_ms =
            Some(millis(phase_started.elapsed()));
        write_json(&receipt_path, &receipt)?;
    }

    let compile_started = (!miss_indices.is_empty()).then(Instant::now);
    for &index in &miss_indices {
        let translation_unit = &plan.translation_units[index];
        let object_path = PathBuf::from(
            commands[index]
                .object_file
                .as_deref()
                .expect("translation-unit command has an object file"),
        );
        let command_started = Instant::now();
        let stdout_path = request.output_dir.join(&commands[index].stdout_log);
        let stderr_path = request.output_dir.join(&commands[index].stderr_log);
        commands[index].compiler_executed = true;
        let status = match run_logged_command(
            &commands[index].argv,
            &stdout_path,
            &stderr_path,
            &commands[index].working_directory,
            &receipt.effective_environment,
        ) {
            Ok(status) => status,
            Err(error) => {
                append_command_stream(&stderr_path, format!("spawn failed: {error}\n").as_bytes())?;
                receipt.commands = commands.clone();
                receipt.elapsed_ms = millis(started.elapsed());
                return reject_source_build(
                    &receipt_path,
                    &mut receipt,
                    format!("nvcc_translation_unit_{index}_spawn_failed"),
                );
            }
        };
        commands[index].elapsed_ms = Some(millis(command_started.elapsed()));
        commands[index].return_code = status.code();
        receipt
            .compiled_translation_units
            .push(translation_unit.path.clone());
        receipt.commands = commands.clone();
        receipt.elapsed_ms = millis(started.elapsed());
        if !status.success() {
            return reject_source_build(
                &receipt_path,
                &mut receipt,
                format!("nvcc_translation_unit_{index}_failed"),
            );
        }
        if let Err(error) = require_file(&object_path) {
            commands[index].object_cache_status =
                Some(NativeOperatorSourceObjectCacheStatus::Rejected);
            receipt.commands = commands.clone();
            receipt.elapsed_ms = millis(started.elapsed());
            return reject_source_build(
                &receipt_path,
                &mut receipt,
                format!("compiled_object_missing:{index}:{error}"),
            );
        }
        let compiler_depfile_relative = commands[index]
            .compiler_depfile
            .as_deref()
            .expect("cache-miss command has a compiler depfile")
            .to_string();
        let compiler_depfile_path = request.output_dir.join(&compiler_depfile_relative);
        let depfile_relative = commands[index]
            .depfile
            .as_deref()
            .expect("cache-miss command has a portable depfile")
            .to_string();
        let depfile_path = request.output_dir.join(&depfile_relative);
        let validated_depfile = match validate_translation_unit_depfile(
            &compiler_depfile_path,
            &depfile_path,
            &object_path,
            &canonical_root,
            translation_unit,
            &plan.dependency_closures[index],
            &toolchain_dependency_scope,
        ) {
            Ok(dependencies) => dependencies,
            Err(error) => {
                commands[index].object_cache_status =
                    Some(NativeOperatorSourceObjectCacheStatus::Rejected);
                receipt.commands = commands.clone();
                receipt.elapsed_ms = millis(started.elapsed());
                return reject_source_build(
                    &receipt_path,
                    &mut receipt,
                    format!("dependency_validation_failed:{index}:{error}"),
                );
            }
        };
        commands[index].compiler_depfile_sha256 = Some(validated_depfile.compiler_sha256);
        commands[index].depfile_sha256 = Some(validated_depfile.portable_sha256);
        commands[index].depfile_producer_working_directory =
            Some(commands[index].working_directory.clone());
        commands[index].depfile_producer_object_file = commands[index].object_file.clone();
        commands[index].depfile_bindings = validated_depfile.bindings;
        commands[index].observed_dependencies = validated_depfile.observed_dependencies;
        commands[index].dependency_validation = Some(NativeOperatorDependencyValidation::Depfile);
        let object_identity = match native_object_identity_for_host(
            &object_path,
            receipt
                .toolchain
                .as_ref()
                .and_then(|toolchain| toolchain.static_identity.host_toolchain.host_abi.as_ref()),
        ) {
            Ok(identity) => identity,
            Err(error) => {
                commands[index].object_cache_status =
                    Some(NativeOperatorSourceObjectCacheStatus::Rejected);
                receipt.commands = commands.clone();
                receipt.elapsed_ms = millis(started.elapsed());
                return reject_source_build(
                    &receipt_path,
                    &mut receipt,
                    format!("compiled_object_identity_failed:{index}:{error}"),
                );
            }
        };
        if expected_object_identity
            .as_ref()
            .is_some_and(|expected| expected != &object_identity)
        {
            commands[index].object_cache_status =
                Some(NativeOperatorSourceObjectCacheStatus::Rejected);
            receipt.commands = commands.clone();
            receipt.elapsed_ms = millis(started.elapsed());
            return reject_source_build(
                &receipt_path,
                &mut receipt,
                format!("compiled_object_target_mismatch:{index}"),
            );
        }
        expected_object_identity.get_or_insert_with(|| object_identity.clone());
        commands[index].object_identity = Some(object_identity);
        let object_size_bytes = match native_object_size(&object_path) {
            Ok(size_bytes) => size_bytes,
            Err(error) => {
                commands[index].object_cache_status =
                    Some(NativeOperatorSourceObjectCacheStatus::Rejected);
                receipt.commands = commands.clone();
                receipt.elapsed_ms = millis(started.elapsed());
                return reject_source_build(
                    &receipt_path,
                    &mut receipt,
                    format!("compiled_object_size_failed:{index}:{error}"),
                );
            }
        };
        commands[index].object_size_bytes = Some(object_size_bytes);
        // The archiver needs the exact object identity, but the shared cache
        // must not see any new objects until the final toolchain probe passes.
        commands[index].object_sha256 = Some(sha256_file(&object_path)?);
        receipt.commands = commands.clone();
        write_json(&receipt_path, &receipt)?;
    }
    receipt
        .phase_timings
        .as_mut()
        .unwrap()
        .compile_and_cache_publish_ms = compile_started.map(|started| millis(started.elapsed()));

    let archive_index = plan.translation_units.len();
    let archive_command = commands
        .get_mut(archive_index)
        .expect("archive command follows translation units");
    let archive_started = Instant::now();
    let archive_stdout_path = request.output_dir.join(&archive_command.stdout_log);
    let archive_stderr_path = request.output_dir.join(&archive_command.stderr_log);
    let archive_status = match run_logged_command(
        &archive_command.argv,
        &archive_stdout_path,
        &archive_stderr_path,
        &archive_command.working_directory,
        &receipt.effective_environment,
    ) {
        Ok(status) => status,
        Err(error) => {
            append_command_stream(
                &archive_stderr_path,
                format!("spawn failed: {error}\n").as_bytes(),
            )?;
            receipt.commands = commands.clone();
            receipt.elapsed_ms = millis(started.elapsed());
            return reject_source_build(
                &receipt_path,
                &mut receipt,
                "archive_spawn_failed".to_string(),
            );
        }
    };
    archive_command.elapsed_ms = Some(millis(archive_started.elapsed()));
    receipt.phase_timings.as_mut().unwrap().archive_command_ms = archive_command.elapsed_ms;
    archive_command.return_code = archive_status.code();
    receipt.commands = commands;
    receipt.elapsed_ms = millis(started.elapsed());
    if !archive_status.success() {
        return reject_source_build(&receipt_path, &mut receipt, "archive_failed".to_string());
    }

    let final_validation_started = Instant::now();
    let archive_file = platform::archive_file(
        &plan.archive_file,
        platform::is_msvc(
            receipt
                .toolchain
                .as_ref()
                .and_then(|toolchain| toolchain.static_identity.host_toolchain.host_abi.as_ref()),
        ),
    );
    let archive_path = request.output_dir.join(&archive_file);
    if let Err(error) = require_file(&archive_path) {
        return reject_source_build(
            &receipt_path,
            &mut receipt,
            format!("archive_output_missing:{error}"),
        );
    }
    let archive_sha256 = match sha256_file(&archive_path) {
        Ok(sha256) => sha256,
        Err(error) => {
            return reject_source_build(
                &receipt_path,
                &mut receipt,
                format!("archive_output_hash_failed:{error}"),
            );
        }
    };
    let static_identity = receipt
        .toolchain
        .as_ref()
        .expect("actual source build has a resolved toolchain")
        .static_identity
        .clone();
    if let Err(error) = validate_msvc_archive_against_commands(
        &archive_path,
        &receipt.commands,
        static_identity.host_toolchain.host_abi.as_ref(),
    ) {
        return reject_source_build(
            &receipt_path,
            &mut receipt,
            format!("archive_members_invalid:{error}"),
        );
    }
    if let Err(error) = validate_tool_file_unchanged(&static_identity.archiver) {
        return reject_source_build(
            &receipt_path,
            &mut receipt,
            format!("archiver_changed_during_build:{error}"),
        );
    }
    if receipt
        .toolchain
        .as_ref()
        .is_some_and(|toolchain| toolchain.miss_probe.is_some())
    {
        if let Err(error) = validate_host_toolchain_unchanged(
            &static_identity.host_toolchain,
            &request.output_dir,
            &receipt.effective_environment,
        )
        .and_then(|()| validate_tool_file_unchanged(&static_identity.cuda_toolkit.nvcc))
        .and_then(|()| {
            if platform::is_msvc(static_identity.host_toolchain.host_abi.as_ref()) {
                platform::validate_nvcc_program_identity(&static_identity.cuda_toolkit.nvcc)
            } else {
                Ok(())
            }
        })
        .and_then(|()| validate_cuda_toolkit_unchanged(&static_identity.cuda_toolkit))
        {
            receipt.phase_timings.as_mut().unwrap().final_validation_ms =
                Some(millis(final_validation_started.elapsed()));
            receipt.elapsed_ms = millis(started.elapsed());
            return reject_source_build(
                &receipt_path,
                &mut receipt,
                format!("compiler_toolchain_changed_during_build:{error}"),
            );
        }
    }
    receipt.phase_timings.as_mut().unwrap().final_validation_ms =
        Some(millis(final_validation_started.elapsed()));

    // Do not delete entries on failure: another build may have published
    // a valid object for the same input signature in the meantime.
    let publish_started = Instant::now();
    for index in miss_indices {
        if let Err(error) = publish_validated_object(
            &object_cache,
            &object_specs[index],
            &request.output_dir,
            &mut receipt.commands[index],
            &plan.translation_units[index],
            &plan.dependency_closures[index],
            &toolchain_dependency_scope,
        ) {
            receipt.commands[index].object_cache_status =
                Some(NativeOperatorSourceObjectCacheStatus::Rejected);
            receipt.elapsed_ms = millis(started.elapsed());
            return reject_source_build(
                &receipt_path,
                &mut receipt,
                format!("object_cache_publish_failed:{index}:{error}"),
            );
        }
    }
    if let Some(elapsed) = &mut receipt
        .phase_timings
        .as_mut()
        .unwrap()
        .compile_and_cache_publish_ms
    {
        *elapsed += millis(publish_started.elapsed());
    }
    receipt.archive_sha256 = Some(archive_sha256);
    receipt.archive_file = Some(archive_file);
    receipt.status = NativeOperatorSourceBuildStatus::Pass;
    receipt.failure_class = None;
    receipt.elapsed_ms = millis(started.elapsed());
    write_json(&receipt_path, &receipt)?;
    Ok(receipt)
}

fn reject_source_build<T>(
    receipt_path: &Path,
    receipt: &mut NativeOperatorSourceBuildReceipt,
    reason: String,
) -> Result<T> {
    receipt.status = NativeOperatorSourceBuildStatus::Reject;
    receipt.failure_class = Some(reason.clone());
    write_json(receipt_path, receipt)?;
    Err(NativeOperatorBuilderError::SourceBuildRejected {
        receipt_path: receipt_path.to_path_buf(),
        reason,
    })
}

fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
        .try_into()
        .unwrap_or(u64::MAX)
}

fn millis(duration: std::time::Duration) -> u64 {
    duration.as_millis().try_into().unwrap_or(u64::MAX)
}
