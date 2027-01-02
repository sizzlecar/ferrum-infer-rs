//! Fingerprint build inputs, key cache entries per translation unit and publish validated objects.

use super::commands::object_file_name_for_host;
use super::dependencies::NativeOperatorToolchainDependencyScope;
use super::dependency_proof::publish_object_dependency_proof;
use super::*;

#[derive(Debug, Serialize)]
pub(super) struct NativeOperatorBuildInputIdentity<'a> {
    pub(super) plan_sha256: &'a str,
    pub(super) source_package_sha256: &'a str,
    pub(super) builder_contract_version: u32,
    pub(super) architecture_argument: &'a str,
    pub(super) effective_environment: &'a BTreeMap<String, String>,
    pub(super) toolchain: Option<&'a NativeOperatorSourceBuildStaticToolchain>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) msvc_environment_option: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) msvc_nvcc_ccbin: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) msvc_nvcc_program: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) msvc_nvcc_dependency_target_encoding: Option<platform::NvccDependencyTargetEncoding>,
}

#[derive(Debug, Serialize)]
struct NativeOperatorObjectInputIdentity<'a> {
    schema_version: u32,
    operator: &'a str,
    translation_unit: &'a NativeOperatorSourceFileLock,
    dependency_closure_sha256: &'a str,
    headers: &'a [NativeOperatorSourceFileLock],
    include_dirs: &'a [String],
    defines: &'a [String],
    nvcc_policy: &'a NativeOperatorNvccPolicy,
    architecture_argument: &'a str,
    builder_contract_version: u32,
    effective_environment: &'a BTreeMap<String, String>,
    toolchain: &'a NativeOperatorSourceBuildStaticToolchain,
    #[serde(skip_serializing_if = "Option::is_none")]
    msvc_environment_option: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    msvc_nvcc_ccbin: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    msvc_nvcc_program: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    msvc_nvcc_dependency_target_encoding: Option<platform::NvccDependencyTargetEncoding>,
}

pub(super) fn publish_validated_object(
    cache: &NativeBuildArtifactCache,
    spec: &NativeBuildArtifactSpec,
    output_dir: &Path,
    command: &mut NativeOperatorSourceBuildCommand,
    translation_unit: &NativeOperatorSourceFileLock,
    closure: &NativeOperatorTranslationUnitDependencyLock,
    scope: &NativeOperatorToolchainDependencyScope,
) -> Result<()> {
    // Reopen one bounded pair at a time instead of retaining every compiler
    // depfile across a potentially long build. The proof checks both digests.
    let compiler_raw = read_bounded_regular_file(
        &output_dir.join(command.compiler_depfile.as_ref().expect("compiled depfile")),
        MAX_DEPFILE_BYTES,
        "compiler depfile",
    )?;
    let portable_raw = read_bounded_regular_file(
        &output_dir.join(command.depfile.as_ref().expect("portable depfile")),
        MAX_DEPFILE_BYTES,
        "portable depfile",
    )?;
    let object = command.object_file.as_deref().expect("compiled object");
    let expected = command
        .object_sha256
        .as_deref()
        .expect("compiled object hash");
    if sha256_file(Path::new(object))? != expected {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "compiled object changed before publication: {object}"
        )));
    }
    let published = cache
        .publish(spec, object)
        .map_err(|error| NativeOperatorBuilderError::Invalid(error.to_string()))?;
    if published.artifact_sha256 != expected {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "compiled object changed during publication: {object}"
        )));
    }
    publish_object_dependency_proof(
        &published.cache_entry,
        spec.input_signature_sha256(),
        expected,
        translation_unit,
        closure,
        &compiler_raw,
        command
            .compiler_depfile_sha256
            .as_deref()
            .expect("compiler depfile hash"),
        &portable_raw,
        command
            .depfile_sha256
            .as_deref()
            .expect("portable depfile hash"),
        &command.working_directory,
        object,
        &command.depfile_bindings,
        &command.observed_dependencies,
        scope,
    )?;
    command.object_cache_status = Some(NativeOperatorSourceObjectCacheStatus::Published);
    command.object_cache_entry = Some(published.cache_entry.display().to_string());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_inputs_sha256(
    plan_sha256: &str,
    source_package_sha256: &str,
    architecture_argument: &str,
    effective_environment: &BTreeMap<String, String>,
    toolchain: Option<&NativeOperatorSourceBuildStaticToolchain>,
    receipt_path: &Path,
) -> Result<String> {
    let identity = NativeOperatorBuildInputIdentity {
        plan_sha256,
        source_package_sha256,
        builder_contract_version: NATIVE_OPERATOR_SOURCE_OBJECT_BUILD_CONTRACT_VERSION,
        architecture_argument,
        effective_environment,
        toolchain,
        msvc_environment_option: platform::nvcc_environment_option(toolchain.is_some_and(
            |toolchain| platform::is_msvc(toolchain.host_toolchain.host_abi.as_ref()),
        )),
        msvc_nvcc_ccbin: toolchain
            .filter(|toolchain| platform::is_msvc(toolchain.host_toolchain.host_abi.as_ref()))
            .map(|toolchain| {
                platform::nvcc_ccbin_argument(&toolchain.host_toolchain.compiler.path, true)
            })
            .transpose()?,
        msvc_nvcc_program: toolchain
            .filter(|toolchain| platform::is_msvc(toolchain.host_toolchain.host_abi.as_ref()))
            .map(|toolchain| platform::nvcc_program(&toolchain.cuda_toolkit.nvcc.path, true))
            .transpose()?,
        msvc_nvcc_dependency_target_encoding: platform::nvcc_dependency_target_encoding(
            toolchain.is_some_and(|toolchain| {
                platform::is_msvc(toolchain.host_toolchain.host_abi.as_ref())
            }),
        ),
    };
    let bytes =
        serde_json::to_vec(&identity).map_err(|source| NativeOperatorBuilderError::Json {
            path: receipt_path.to_path_buf(),
            source,
        })?;
    Ok(sha256_bytes(&bytes))
}

pub(super) fn build_object_cache_specs(
    plan: &NativeOperatorSourceBuildPlan,
    architecture_argument: &str,
    toolchain: &NativeOperatorSourceBuildStaticToolchain,
    effective_environment: &BTreeMap<String, String>,
) -> Result<Vec<NativeBuildArtifactSpec>> {
    plan.translation_units
        .iter()
        .enumerate()
        .map(|(index, translation_unit)| {
            let closure = plan.dependency_closures.get(index).ok_or_else(|| {
                NativeOperatorBuilderError::Invalid(format!(
                    "missing dependency closure for {}",
                    translation_unit.path
                ))
            })?;
            if closure.translation_unit != translation_unit.path {
                return Err(NativeOperatorBuilderError::Invalid(format!(
                    "dependency closure order differs from translation units: expected={} actual={}",
                    translation_unit.path, closure.translation_unit
                )));
            }
            let identity = NativeOperatorObjectInputIdentity {
                schema_version: NATIVE_OPERATOR_SOURCE_OBJECT_BUILD_CONTRACT_VERSION,
                operator: &plan.operator,
                translation_unit,
                dependency_closure_sha256: &closure.closure_sha256,
                headers: &closure.headers,
                include_dirs: &plan.include_dirs,
                defines: &plan.defines,
                nvcc_policy: &plan.nvcc_policy,
                architecture_argument,
                builder_contract_version: NATIVE_OPERATOR_SOURCE_OBJECT_BUILD_CONTRACT_VERSION,
                effective_environment,
                toolchain,
                msvc_environment_option: platform::nvcc_environment_option(platform::is_msvc(
                    toolchain.host_toolchain.host_abi.as_ref(),
                )),
                msvc_nvcc_ccbin: platform::is_msvc(toolchain.host_toolchain.host_abi.as_ref())
                    .then(|| platform::nvcc_ccbin_argument(&toolchain.host_toolchain.compiler.path, true))
                    .transpose()?,
                msvc_nvcc_program: platform::is_msvc(toolchain.host_toolchain.host_abi.as_ref())
                    .then(|| platform::nvcc_program(&toolchain.cuda_toolkit.nvcc.path, true))
                    .transpose()?,
                msvc_nvcc_dependency_target_encoding: platform::nvcc_dependency_target_encoding(
                    platform::is_msvc(toolchain.host_toolchain.host_abi.as_ref()),
                ),
            };
            let input_signature = serde_json::to_string(&identity).map_err(|source| {
                NativeOperatorBuilderError::Json {
                    path: PathBuf::from("<object-cache-input>"),
                    source,
                }
            })?;
            NativeBuildArtifactSpec::new(
                format!("{}.object.{index:02}", plan.operator),
                object_file_name_for_host(index, translation_unit, platform::is_msvc(toolchain.host_toolchain.host_abi.as_ref())),
                input_signature,
            )
            .map_err(NativeOperatorBuilderError::from)
        })
        .collect()
}
