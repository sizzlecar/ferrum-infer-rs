//! Publish and restore cached proofs with their compiler and portable depfiles.

use super::dependencies::{
    expected_source_dependencies, observed_dependency_set_sha256, validate_depfile_bindings_basic,
    validate_portable_depfile_pair, NativeOperatorToolchainDependencyScope,
};
use super::depfile_io::{atomic_write_bytes, validate_normalized_absolute_path};
use super::*;

const MAX_DEPENDENCY_PROOF_BYTES: usize = 64 * 1024 * 1024;

pub(super) fn publish_object_dependency_proof(
    cache_entry: &Path,
    object_cache_key: &str,
    object_sha256: &str,
    translation_unit: &NativeOperatorSourceFileLock,
    closure: &NativeOperatorTranslationUnitDependencyLock,
    compiler_depfile_raw: &[u8],
    expected_compiler_depfile_sha256: &str,
    depfile_raw: &[u8],
    expected_depfile_sha256: &str,
    producer_working_directory: &str,
    producer_object_file: &str,
    depfile_bindings: &[NativeOperatorDepfileDependencyBinding],
    observed_dependencies: &[NativeOperatorObservedDependency],
    toolchain_scope: &NativeOperatorToolchainDependencyScope,
) -> Result<()> {
    let compiler_depfile_sha256 = sha256_bytes(compiler_depfile_raw);
    if compiler_depfile_sha256 != expected_compiler_depfile_sha256 {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "compiler depfile bytes differ from their recorded sha256: expected={expected_compiler_depfile_sha256} actual={compiler_depfile_sha256}"
        )));
    }
    let depfile_sha256 = sha256_bytes(depfile_raw);
    if depfile_sha256 != expected_depfile_sha256 {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "validated depfile bytes differ from their recorded sha256: expected={expected_depfile_sha256} actual={depfile_sha256}"
        )));
    }
    let proof = NativeOperatorObjectDependencyProof {
        schema_version: NATIVE_OPERATOR_OBJECT_DEPENDENCY_PROOF_SCHEMA_VERSION,
        object_cache_key: object_cache_key.to_string(),
        object_sha256: object_sha256.to_string(),
        dependency_closure_sha256: closure.closure_sha256.clone(),
        dependency_set_sha256: observed_dependency_set_sha256(observed_dependencies)?,
        compiler_depfile_sha256,
        depfile_sha256: depfile_sha256.clone(),
        producer_working_directory: producer_working_directory.to_string(),
        producer_object_file: producer_object_file.to_string(),
        depfile_bindings: depfile_bindings.to_vec(),
        observed_dependencies: observed_dependencies.to_vec(),
    };
    validate_object_dependency_proof(
        "<object-cache-publish>",
        &proof,
        object_cache_key,
        object_sha256,
        translation_unit,
        closure,
    )?;
    let proof_dir = cache_entry.join("dependency-proof");
    if proof_dir.exists() {
        return validate_existing_dependency_proof(
            &proof_dir,
            object_cache_key,
            object_sha256,
            translation_unit,
            closure,
            producer_object_file,
            toolchain_scope,
        );
    }

    let staging = tempfile::Builder::new()
        .prefix(".dependency-proof-")
        .tempdir_in(cache_entry)
        .map_err(|source| NativeOperatorBuilderError::Io {
            path: cache_entry.to_path_buf(),
            source,
        })?;
    let staging_path = staging.path().to_path_buf();
    atomic_write_bytes(
        &staging_path.join("compiler-dependency.raw.d"),
        compiler_depfile_raw,
    )?;
    atomic_write_bytes(&staging_path.join("dependency.d"), depfile_raw)?;
    write_json(&staging_path.join("proof.json"), &proof)?;
    sync_directory(&staging_path)?;
    let staging_path = staging.keep();
    match fs::rename(&staging_path, &proof_dir) {
        Ok(()) => {
            sync_directory(cache_entry)?;
            validate_existing_dependency_proof(
                &proof_dir,
                object_cache_key,
                object_sha256,
                translation_unit,
                closure,
                producer_object_file,
                toolchain_scope,
            )
        }
        Err(_source) if proof_dir.exists() => {
            fs::remove_dir_all(&staging_path).map_err(|cleanup_source| {
                NativeOperatorBuilderError::Io {
                    path: staging_path.clone(),
                    source: cleanup_source,
                }
            })?;
            validate_existing_dependency_proof(
                &proof_dir,
                object_cache_key,
                object_sha256,
                translation_unit,
                closure,
                producer_object_file,
                toolchain_scope,
            )
        }
        Err(source) => {
            let _ = fs::remove_dir_all(&staging_path);
            Err(NativeOperatorBuilderError::Io {
                path: proof_dir,
                source,
            })
        }
    }
}

fn validate_dependency_proof_directory(proof_dir: &Path) -> Result<()> {
    let metadata =
        fs::symlink_metadata(proof_dir).map_err(|source| NativeOperatorBuilderError::Io {
            path: proof_dir.to_path_buf(),
            source,
        })?;
    if !metadata.file_type().is_dir() || metadata.file_type().is_symlink() {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "object dependency proof is not a real directory: {}",
            proof_dir.display()
        )));
    }
    let mut entries = fs::read_dir(proof_dir)
        .map_err(|source| NativeOperatorBuilderError::Io {
            path: proof_dir.to_path_buf(),
            source,
        })?
        .map(|entry| {
            entry
                .map(|entry| entry.file_name())
                .map_err(|source| NativeOperatorBuilderError::Io {
                    path: proof_dir.to_path_buf(),
                    source,
                })
        })
        .collect::<Result<Vec<_>>>()?;
    entries.sort();
    let expected = [
        std::ffi::OsString::from("compiler-dependency.raw.d"),
        std::ffi::OsString::from("dependency.d"),
        std::ffi::OsString::from("proof.json"),
    ];
    if entries != expected {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "object dependency proof directory is incomplete or contains extra files: {}",
            proof_dir.display()
        )));
    }
    for name in expected {
        let path = proof_dir.join(name);
        let metadata =
            fs::symlink_metadata(&path).map_err(|source| NativeOperatorBuilderError::Io {
                path: path.clone(),
                source,
            })?;
        if !metadata.file_type().is_file() || metadata.file_type().is_symlink() {
            return Err(NativeOperatorBuilderError::Invalid(format!(
                "object dependency proof member is not a regular file: {}",
                path.display()
            )));
        }
    }
    Ok(())
}

#[cfg(not(windows))]
fn sync_directory(path: &Path) -> Result<()> {
    let directory = fs::File::open(path).map_err(|source| NativeOperatorBuilderError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    directory
        .sync_all()
        .map_err(|source| NativeOperatorBuilderError::Io {
            path: path.to_path_buf(),
            source,
        })
}

#[cfg(windows)]
fn sync_directory(_path: &Path) -> Result<()> {
    // Windows does not support this Unix directory-fsync operation. Every proof
    // file is still synced before the same-parent staging directory is renamed,
    // and the published proof is fully revalidated before use. We do not promise
    // that the directory rename survives power loss on Windows; incomplete or
    // damaged proofs remain cache errors rather than valid cache hits.
    Ok(())
}

struct ValidatedCachedDependencyProof {
    proof: NativeOperatorObjectDependencyProof,
    compiler_raw: Vec<u8>,
    portable_raw: Vec<u8>,
}

#[allow(clippy::too_many_arguments)]
fn load_validated_dependency_proof(
    proof_dir: &Path,
    object_cache_key: &str,
    object_sha256: &str,
    translation_unit: &NativeOperatorSourceFileLock,
    closure: &NativeOperatorTranslationUnitDependencyLock,
    toolchain_scope: &NativeOperatorToolchainDependencyScope,
) -> Result<ValidatedCachedDependencyProof> {
    validate_dependency_proof_directory(proof_dir)?;
    let proof_path = proof_dir.join("proof.json");
    let proof_bytes = read_bounded_regular_file(
        &proof_path,
        MAX_DEPENDENCY_PROOF_BYTES,
        "object dependency proof",
    )?;
    let proof: NativeOperatorObjectDependencyProof =
        serde_json::from_slice(&proof_bytes).map_err(|source| {
            NativeOperatorBuilderError::Json {
                path: proof_path.clone(),
                source,
            }
        })?;
    validate_object_dependency_proof(
        "<object-cache-proof>",
        &proof,
        object_cache_key,
        object_sha256,
        translation_unit,
        closure,
    )?;

    let compiler_depfile_path = proof_dir.join("compiler-dependency.raw.d");
    let compiler_raw = read_bounded_regular_file(
        &compiler_depfile_path,
        MAX_DEPFILE_BYTES,
        "cached compiler depfile",
    )?;
    if sha256_bytes(&compiler_raw) != proof.compiler_depfile_sha256 {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "cached object compiler depfile hash mismatch: {}",
            compiler_depfile_path.display()
        )));
    }
    let depfile_path = proof_dir.join("dependency.d");
    let portable_raw =
        read_bounded_regular_file(&depfile_path, MAX_DEPFILE_BYTES, "cached portable depfile")?;
    if sha256_bytes(&portable_raw) != proof.depfile_sha256 {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "cached object dependency depfile hash mismatch: {}",
            depfile_path.display()
        )));
    }
    let compiler_text = std::str::from_utf8(&compiler_raw).map_err(|_| {
        NativeOperatorBuilderError::Invalid(format!(
            "cached object compiler depfile is not UTF-8: {}",
            compiler_depfile_path.display()
        ))
    })?;
    let portable_text = std::str::from_utf8(&portable_raw).map_err(|_| {
        NativeOperatorBuilderError::Invalid(format!(
            "cached object dependency depfile is not UTF-8: {}",
            depfile_path.display()
        ))
    })?;
    let observed = validate_portable_depfile_pair(
        compiler_text,
        &compiler_depfile_path,
        portable_text,
        &depfile_path,
        &proof.producer_object_file,
        &proof.producer_working_directory,
        translation_unit,
        closure,
        &proof.depfile_bindings,
        toolchain_scope,
    )?;
    if observed != proof.observed_dependencies {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "cached object dependency proof observed list differs from depfile: {}",
            proof_path.display()
        )));
    }
    Ok(ValidatedCachedDependencyProof {
        proof,
        compiler_raw,
        portable_raw,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn validate_existing_dependency_proof(
    proof_dir: &Path,
    object_cache_key: &str,
    object_sha256: &str,
    translation_unit: &NativeOperatorSourceFileLock,
    closure: &NativeOperatorTranslationUnitDependencyLock,
    producer_object_file: &str,
    toolchain_scope: &NativeOperatorToolchainDependencyScope,
) -> Result<()> {
    let validated = load_validated_dependency_proof(
        proof_dir,
        object_cache_key,
        object_sha256,
        translation_unit,
        closure,
        toolchain_scope,
    )?;
    if platform::basename(&validated.proof.producer_object_file)
        != platform::basename(producer_object_file)
    {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "published dependency proof object name differs from the current object: {}",
            proof_dir.display()
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn restore_object_dependency_proof(
    cache_entry: &Path,
    object_cache_key: &str,
    object_sha256: &str,
    closure: &NativeOperatorTranslationUnitDependencyLock,
    translation_unit: &NativeOperatorSourceFileLock,
    object_path: &Path,
    output_compiler_depfile: &Path,
    output_depfile: &Path,
    toolchain_scope: &NativeOperatorToolchainDependencyScope,
) -> Result<Option<NativeOperatorObjectDependencyProof>> {
    let proof_dir = cache_entry.join("dependency-proof");
    if !proof_dir.exists() {
        return Ok(None);
    }
    let validated = load_validated_dependency_proof(
        &proof_dir,
        object_cache_key,
        object_sha256,
        translation_unit,
        closure,
        toolchain_scope,
    )?;
    if platform::basename(&validated.proof.producer_object_file)
        != platform::basename(&object_path.display().to_string())
    {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "cached dependency proof object name differs from restored object: {}",
            proof_dir.display()
        )));
    }
    atomic_write_bytes(output_compiler_depfile, &validated.compiler_raw)?;
    atomic_write_bytes(output_depfile, &validated.portable_raw)?;
    Ok(Some(validated.proof))
}

fn validate_object_dependency_proof(
    context: &str,
    proof: &NativeOperatorObjectDependencyProof,
    object_cache_key: &str,
    object_sha256: &str,
    translation_unit: &NativeOperatorSourceFileLock,
    closure: &NativeOperatorTranslationUnitDependencyLock,
) -> Result<()> {
    let dependency_set_sha256 = observed_dependency_set_sha256(&proof.observed_dependencies)?;
    let binding_dependencies = validate_depfile_bindings_basic(context, &proof.depfile_bindings)?;
    let expected_source = expected_source_dependencies(translation_unit, closure);
    let observed_source = proof
        .observed_dependencies
        .iter()
        .filter(|dependency| dependency.domain == NativeOperatorDependencyDomain::Source)
        .cloned()
        .collect::<BTreeSet<_>>();
    validate_normalized_absolute_path(
        &proof.producer_working_directory,
        &format!("{context} producer_working_directory"),
    )?;
    validate_normalized_absolute_path(
        &proof.producer_object_file,
        &format!("{context} producer_object_file"),
    )?;
    if proof.schema_version != NATIVE_OPERATOR_OBJECT_DEPENDENCY_PROOF_SCHEMA_VERSION
        || proof.object_cache_key != object_cache_key
        || proof.object_sha256 != object_sha256
        || proof.dependency_closure_sha256 != closure.closure_sha256
        || proof.dependency_set_sha256 != dependency_set_sha256
        || !is_sha256_digest(&proof.object_cache_key)
        || !is_sha256_digest(&proof.object_sha256)
        || !is_sha256_digest(&proof.dependency_closure_sha256)
        || !is_sha256_digest(&proof.dependency_set_sha256)
        || !is_sha256_digest(&proof.compiler_depfile_sha256)
        || !is_sha256_digest(&proof.depfile_sha256)
        || binding_dependencies != proof.observed_dependencies
        || observed_source != expected_source
    {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "{context} object dependency proof is invalid"
        )));
    }
    Ok(())
}
