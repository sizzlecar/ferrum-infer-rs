//! Kernel-side adapter for Ferrum native operator artifacts.
//!
//! This module is intentionally path/config driven. It does not read
//! environment variables or select an accelerator path by itself; product
//! entrypoints must pass typed manifest/artifact choices into this layer.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::OnceLock;

pub mod cutlass_fp8;
pub mod cutlass_fused_f32_attention;
pub mod cutlass_int8_fused_output;
pub mod cutlass_nvfp4;
pub mod cutlass_spatial_bf16;
pub mod flashinfer_gdn;
pub mod flashinfer_xqa;
pub mod layer_norm_f32_affine_bf16_io;
pub mod nvfp4_reference;
pub mod sage_dense;
pub mod sage_vsa_fp4;
pub mod upstream_linear;
pub mod upstream_q6_f16_linear;
pub mod upstream_q6_f32_linear;

use ferrum_native_ops::{
    NativeOperatorArtifactFormat, NativeOperatorResolveError, NativeOperatorResolveRequest,
    NativeOperatorResolver,
};
use ferrum_types::{
    resolve_native_operator_manifest, NativeOperatorBackend, NativeOperatorBinding,
    NativeOperatorLinkage, NativeOperatorProviderCatalog, NativeOperatorRequirement,
    NATIVE_OPERATOR_MANIFEST_SCHEMA_VERSION,
};

pub use ferrum_native_ops::CudaNativeBuildUnit;
pub use ferrum_types::CompiledNativeOperatorIdentity as CompiledNativeOperatorArtifact;

pub const FA2_NATIVE_OPERATOR: &str = "fa2";
pub const CUDA_NATIVE_SOURCE_BUNDLE_ID: &str = "ferrum-native-cuda-v1+sha256.\
b5a82f9db0907a965594d0405a7fea065ff670dbe618832a4f0a1c64b186fed1";

pub fn compiled_native_operator_artifacts() -> &'static [CompiledNativeOperatorArtifact] {
    static COMPILED: OnceLock<Vec<CompiledNativeOperatorArtifact>> = OnceLock::new();
    COMPILED
        .get_or_init(|| {
            serde_json::from_str(
                option_env!("FERRUM_COMPILED_NATIVE_OPERATOR_SET_JSON").unwrap_or("[]"),
            )
            .expect("build.rs emitted invalid native operator inventory JSON")
        })
        .as_slice()
}

/// Validate the native artifacts explicitly consumed by one composition.
///
/// The caller declares units from its registration policy, never by intersecting
/// bindings with the live catalog. Every required artifact must exist exactly
/// once and satisfy its complete ABI/export contract. All bindings of each
/// selected artifact are then checked, including bindings for shared units.
/// `native-operators/cuda/package-definitions/marlin.json` explicitly declares
/// no G03 provider bindings for Marlin ABI 2. A scope containing only that
/// legacy unit validates its ABI, exports and provenance.
/// An empty scope explicitly means this composition consumes no packaged native
/// operators; it does not change the compiled inventory or its build-time proof.
pub fn validate_compiled_native_operator_provider_catalog_for_units(
    catalog: &NativeOperatorProviderCatalog,
    artifacts: &[CompiledNativeOperatorArtifact],
    required: &[CudaNativeBuildUnit],
) -> Result<(), String> {
    let mut selected = Vec::new();
    let mut selected_operators = BTreeSet::new();
    for unit in required.iter().copied().collect::<BTreeSet<_>>() {
        let mut matches = artifacts
            .iter()
            .filter(|artifact| artifact.operator == unit.artifact_operator());
        let artifact = matches.next().ok_or_else(|| {
            format!(
                "composition requires missing native build unit {} (operator={})",
                unit.as_str(),
                unit.artifact_operator()
            )
        })?;
        if matches.next().is_some() {
            return Err(format!(
                "composition native build unit {} has ambiguous compiled artifacts",
                unit.as_str()
            ));
        }
        if artifact.backend != NativeOperatorBackend::Cuda {
            return Err(format!(
                "composition native build unit {} requires a CUDA artifact",
                unit.as_str()
            ));
        }
        unit.validate_package_contract(&artifact.operator_abi_version, &artifact.exports)
            .map_err(|error| error.to_string())?;
        if unit != CudaNativeBuildUnit::Marlin && artifact.operation_bindings.is_empty() {
            return Err(format!(
                "composition native build unit {} requires a live provider binding",
                unit.as_str()
            ));
        }
        if selected_operators.insert(unit.artifact_operator()) {
            // Metadata only; the binary inventory and native ownership remain
            // intact. Shared artifacts retain their entire binding list.
            selected.push(artifact.clone());
        }
    }
    let binding_requirement = if !required.is_empty()
        && required
            .iter()
            .all(|unit| *unit == CudaNativeBuildUnit::Marlin)
    {
        CatalogBindingRequirement::AbiOnlyMarlin
    } else {
        CatalogBindingRequirement::AtLeastOne
    };
    validate_provider_catalog_artifacts(catalog, &selected, binding_requirement)
}

pub fn validate_compiled_native_operator_provider_catalog(
    catalog: &NativeOperatorProviderCatalog,
    artifacts: &[CompiledNativeOperatorArtifact],
) -> Result<(), String> {
    validate_provider_catalog_artifacts(catalog, artifacts, CatalogBindingRequirement::AtLeastOne)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CatalogBindingRequirement {
    AtLeastOne,
    AbiOnlyMarlin,
}

fn validate_provider_catalog_artifacts(
    catalog: &NativeOperatorProviderCatalog,
    artifacts: &[CompiledNativeOperatorArtifact],
    binding_requirement: CatalogBindingRequirement,
) -> Result<(), String> {
    catalog.validate()?;
    if artifacts.is_empty() {
        return Ok(());
    }
    let catalog_sha256 = catalog.canonical_sha256()?;
    let mut binding_count = 0_usize;
    let mut provenance_change_count = 0_usize;
    let mut first_provenance_sha256 = None;
    for artifact in artifacts {
        if artifact.schema_version != NATIVE_OPERATOR_MANIFEST_SCHEMA_VERSION {
            return Err(format!(
                "compiled native operator {} uses schema {}, expected {}",
                artifact.operator, artifact.schema_version, NATIVE_OPERATOR_MANIFEST_SCHEMA_VERSION
            ));
        }
        if artifact.backend != catalog.backend {
            return Err(format!(
                "compiled native operator {} backend {:?} differs from live catalog {:?}",
                artifact.operator, artifact.backend, catalog.backend
            ));
        }
        let provenance_sha256 = artifact.g03_catalog_sha256.as_deref().ok_or_else(|| {
            format!(
                "compiled native operator {} has no provider catalog provenance",
                artifact.operator
            )
        })?;
        if !is_lowercase_sha256(provenance_sha256) {
            return Err(format!(
                "compiled native operator {} has invalid provider catalog provenance",
                artifact.operator
            ));
        }
        // The full catalog digest records build provenance. Runtime compatibility is
        // binding-scoped so an unrelated provider cannot invalidate every artifact.
        if provenance_sha256 != catalog_sha256 {
            provenance_change_count = provenance_change_count.checked_add(1).ok_or_else(|| {
                "compiled native operator provenance change count overflows usize".to_string()
            })?;
            first_provenance_sha256.get_or_insert(provenance_sha256);
        }
        for binding in &artifact.operation_bindings {
            binding_count = binding_count.checked_add(1).ok_or_else(|| {
                "compiled native operator binding count overflows usize".to_string()
            })?;
            let live = catalog
                .providers
                .iter()
                .find(|provider| {
                    provider.operation_id == binding.operation_id
                        && provider.provider_id == binding.provider_id
                })
                .ok_or_else(|| {
                    format!(
                        "compiled native operator {} binds missing live provider {}/{}",
                        artifact.operator, binding.operation_id, binding.provider_id
                    )
                })?;
            if !contract_version_satisfies(
                live.operation_contract_version,
                binding.operation_contract_version,
            ) || !contract_version_satisfies(live.provider_version, binding.provider_version)
            {
                return Err(format!(
                    "compiled native operator {} binding {}/{} is incompatible with the live versioned contract",
                    artifact.operator, binding.operation_id, binding.provider_id
                ));
            }
        }
    }
    if binding_count == 0 && binding_requirement == CatalogBindingRequirement::AtLeastOne {
        return Err(
            "compiled native operator set does not bind any live G03 operation/provider"
                .to_string(),
        );
    }
    if provenance_change_count > 0 {
        tracing::debug!(
            target: "ferrum::native_ops",
            event = "native_operator_catalog_provenance_changed",
            artifact_count = artifacts.len(),
            provenance_change_count,
            validated_binding_count = binding_count,
            artifact_catalog_sha256 = first_provenance_sha256.unwrap_or_default(),
            live_catalog_sha256 = catalog_sha256,
            "native operator catalog provenance changed; declared provider bindings remain compatible"
        );
    }
    Ok(())
}

fn contract_version_satisfies(
    available: ferrum_types::NativeOperatorContractVersion,
    required: ferrum_types::NativeOperatorContractVersion,
) -> bool {
    available.major == required.major && available.minor >= required.minor
}

fn is_lowercase_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledFa2NativeOperatorArtifact {
    pub manifest_path: String,
    pub artifact_path: String,
    pub source_package_sha256: String,
    pub inputs_sha256: String,
    pub binary_sha256: String,
}

pub fn compiled_fa2_native_operator_artifact_linked() -> bool {
    compiled_fa2_native_operator_artifact().is_some()
}

pub fn compiled_fa2_native_operator_artifact_state() -> &'static str {
    option_env!("FERRUM_FA2_NATIVE_ARTIFACT_COMPILE").unwrap_or("not_configured")
}

pub fn compiled_fa2_native_operator_artifact() -> Option<CompiledFa2NativeOperatorArtifact> {
    Some(CompiledFa2NativeOperatorArtifact {
        manifest_path: option_env!("FERRUM_COMPILED_FA2_NATIVE_MANIFEST")?.to_string(),
        artifact_path: option_env!("FERRUM_COMPILED_FA2_NATIVE_ARTIFACT")?.to_string(),
        source_package_sha256: option_env!("FERRUM_COMPILED_FA2_NATIVE_SOURCE_SHA256")?.to_string(),
        inputs_sha256: option_env!("FERRUM_COMPILED_FA2_NATIVE_INPUTS_SHA256")?.to_string(),
        binary_sha256: option_env!("FERRUM_COMPILED_FA2_NATIVE_BINARY_SHA256")?.to_string(),
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeOperatorArtifactSpec {
    pub operator: String,
    pub backend: NativeOperatorBackend,
    pub compute_capability: Option<String>,
    pub manifest_path: PathBuf,
    pub artifact_path: PathBuf,
    pub source_package_sha256: Option<String>,
    pub inputs_sha256: Option<String>,
    pub binary_sha256: Option<String>,
}

impl NativeOperatorArtifactSpec {
    pub fn cuda_fa2(
        manifest_path: impl Into<PathBuf>,
        artifact_path: impl Into<PathBuf>,
        compute_capability: impl Into<String>,
    ) -> Self {
        Self {
            operator: FA2_NATIVE_OPERATOR.to_string(),
            backend: NativeOperatorBackend::Cuda,
            compute_capability: Some(compute_capability.into()),
            manifest_path: manifest_path.into(),
            artifact_path: artifact_path.into(),
            source_package_sha256: None,
            inputs_sha256: None,
            binary_sha256: None,
        }
    }

    pub fn with_source_package_sha256(mut self, sha256: impl Into<String>) -> Self {
        self.source_package_sha256 = Some(sha256.into());
        self
    }

    pub fn with_inputs_sha256(mut self, sha256: impl Into<String>) -> Self {
        self.inputs_sha256 = Some(sha256.into());
        self
    }

    pub fn with_binary_sha256(mut self, sha256: impl Into<String>) -> Self {
        self.binary_sha256 = Some(sha256.into());
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeOperatorRuntimeSelection {
    pub schema_version: u32,
    pub operator: String,
    pub operator_abi_version: String,
    pub ferrum_native_abi_version: String,
    pub backend: NativeOperatorBackend,
    pub compute_capability: Option<String>,
    pub linkage: NativeOperatorLinkage,
    pub manifest_path: PathBuf,
    pub artifact_path: PathBuf,
    pub binary_sha256: String,
    pub source_package_sha256: String,
    pub inputs_sha256: String,
    pub g03_catalog_sha256: Option<String>,
    pub abi_contract_sha256: Option<String>,
    pub descriptor_export: Option<String>,
    pub operation_bindings: Vec<NativeOperatorBinding>,
    pub artifact_format: NativeOperatorArtifactFormat,
    pub archive_members: Vec<String>,
    pub required_exports: Vec<String>,
    pub matched_exports: Vec<String>,
}

pub fn resolve_native_operator_artifact(
    spec: &NativeOperatorArtifactSpec,
) -> Result<NativeOperatorRuntimeSelection, NativeOperatorResolveError> {
    let mut request = NativeOperatorResolveRequest::new(
        spec.operator.clone(),
        spec.backend,
        spec.manifest_path.clone(),
        spec.artifact_path.clone(),
    );
    if let Some(compute_capability) = spec.compute_capability.clone() {
        request = request.with_compute_capability(compute_capability);
    }

    let resolved = NativeOperatorResolver.resolve(&request)?;
    let mut requirement = NativeOperatorRequirement {
        operator: spec.operator.clone(),
        backend: spec.backend,
        operator_abi_version: resolved.manifest.operator_abi_version.clone(),
        ferrum_native_abi_version: resolved.manifest.ferrum_native_abi_version.clone(),
        compute_capability: spec.compute_capability.clone(),
        source_package_sha256: spec.source_package_sha256.clone(),
        inputs_sha256: spec.inputs_sha256.clone(),
        binary_sha256: spec
            .binary_sha256
            .clone()
            .or_else(|| Some(resolved.artifact_sha256.clone())),
        g03_catalog_sha256: resolved.manifest.g03_catalog_sha256.clone(),
        abi_contract_sha256: resolved.manifest.abi_contract_sha256.clone(),
        descriptor_export: resolved.manifest.descriptor_export.clone(),
        required_exports: resolved.manifest.exports.clone(),
        operation_bindings: Some(resolved.manifest.operation_bindings.clone()),
    };
    if requirement.source_package_sha256.is_none() {
        requirement.source_package_sha256 = Some(resolved.manifest.source_package.sha256.clone());
    }
    if requirement.inputs_sha256.is_none() {
        requirement.inputs_sha256 = Some(resolved.manifest.inputs_sha256.clone());
    }
    resolve_native_operator_manifest(Some(&resolved.manifest), &requirement)
        .map_err(NativeOperatorResolveError::ManifestInvalid)?;

    Ok(NativeOperatorRuntimeSelection {
        schema_version: resolved.manifest.schema_version,
        operator: resolved.manifest.operator.clone(),
        operator_abi_version: resolved.manifest.operator_abi_version.clone(),
        ferrum_native_abi_version: resolved.manifest.ferrum_native_abi_version.clone(),
        backend: resolved.manifest.backend,
        compute_capability: spec.compute_capability.clone(),
        linkage: resolved.manifest.linkage,
        manifest_path: resolved.manifest_path,
        artifact_path: resolved.artifact_path,
        binary_sha256: resolved.artifact_sha256,
        source_package_sha256: resolved.manifest.source_package.sha256,
        inputs_sha256: resolved.manifest.inputs_sha256,
        g03_catalog_sha256: resolved.manifest.g03_catalog_sha256,
        abi_contract_sha256: resolved.manifest.abi_contract_sha256,
        descriptor_export: resolved.manifest.descriptor_export,
        operation_bindings: resolved.manifest.operation_bindings,
        artifact_format: resolved.binary_validation.format,
        archive_members: resolved.binary_validation.archive_members,
        required_exports: resolved.binary_validation.required_exports,
        matched_exports: resolved.binary_validation.matched_exports,
    })
}

pub fn resolve_cuda_fa2_native_operator(
    spec: &NativeOperatorArtifactSpec,
) -> Result<NativeOperatorRuntimeSelection, NativeOperatorResolveError> {
    if spec.operator != FA2_NATIVE_OPERATOR || spec.backend != NativeOperatorBackend::Cuda {
        return Err(NativeOperatorResolveError::ManifestInvalid(
            "FA2 native operator selection requires operator=fa2 backend=cuda".to_string(),
        ));
    }
    resolve_native_operator_artifact(spec)
}
