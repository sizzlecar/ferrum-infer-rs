//! Fail-closed resolver for native operator artifacts.

use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::Command;

use ferrum_types::{
    resolve_native_operator_manifest, NativeOperatorBackend, NativeOperatorBinding,
    NativeOperatorCompilerFlavor, NativeOperatorHostAbi, NativeOperatorLinkage,
    NativeOperatorManifest, NativeOperatorRequirement, DEFAULT_NATIVE_OPERATOR_ABI_VERSION,
};
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::abi::FERRUM_NATIVE_ABI_VERSION;
use crate::manifest::load_manifest;
use crate::{CudaNativeBuildCoverageError, CudaNativeBuildUnit};

pub type Result<T> = std::result::Result<T, NativeOperatorResolveError>;

#[derive(Debug, Error)]
pub enum NativeOperatorResolveError {
    #[error("native operator manifest does not exist: {0}")]
    ManifestMissing(PathBuf),
    #[error("native operator artifact does not exist: {0}")]
    ArtifactMissing(PathBuf),
    #[error("native operator artifact must not be a Python wheel: {0}")]
    PythonWheelArtifact(PathBuf),
    #[error("failed to read native operator manifest {path}: {source}")]
    ManifestRead { path: PathBuf, source: io::Error },
    #[error("failed to parse native operator manifest {path}: {source}")]
    ManifestJson {
        path: PathBuf,
        source: serde_json::Error,
    },
    #[error("invalid native operator manifest: {0}")]
    ManifestInvalid(String),
    #[error("native operator mismatch: expected {expected}, got {actual}")]
    OperatorMismatch { expected: String, actual: String },
    #[error("native operator backend mismatch: expected {expected:?}, got {actual:?}")]
    BackendMismatch {
        expected: NativeOperatorBackend,
        actual: NativeOperatorBackend,
    },
    #[error("native operator ABI mismatch: expected {expected}, got {actual}")]
    AbiMismatch { expected: String, actual: String },
    #[error("native operator compute capability mismatch: expected {expected}")]
    ComputeCapabilityMismatch { expected: String },
    #[error("failed to read native operator artifact {path}: {source}")]
    ArtifactRead { path: PathBuf, source: io::Error },
    #[error("native operator artifact sha256 mismatch: expected {expected}, got {actual}")]
    ArtifactSha256Mismatch { expected: String, actual: String },
    #[error("native operator artifact suffix mismatch for {path}: linkage={linkage:?}")]
    ArtifactSuffixMismatch {
        path: PathBuf,
        linkage: NativeOperatorLinkage,
    },
    #[error("native operator static archive is empty: {0}")]
    ArtifactArchiveEmpty(PathBuf),
    #[error(
        "native operator artifact tool failed: tool={tool} path={path} status={status} stderr={stderr}"
    )]
    ArtifactToolFailed {
        tool: String,
        path: PathBuf,
        status: String,
        stderr: String,
    },
    #[error("native operator artifact missing required exports in {path}: {missing:?}")]
    ArtifactMissingExports { path: PathBuf, missing: Vec<String> },
    #[error("native operator host ABI mismatch: {0}")]
    HostAbiMismatch(String),
    #[error("invalid native operator COFF library {path}: {reason}")]
    InvalidCoffLibrary { path: PathBuf, reason: String },
    #[error("native operator package contract: {0}")]
    BuildContract(#[from] CudaNativeBuildCoverageError),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeOperatorResolveRequest {
    pub operator: String,
    pub backend: NativeOperatorBackend,
    pub compute_capability: Option<String>,
    pub manifest_path: PathBuf,
    pub artifact_path: PathBuf,
    pub operator_abi_version: String,
    pub ferrum_native_abi_version: String,
    pub g03_catalog_sha256: Option<String>,
    pub abi_contract_sha256: Option<String>,
    pub descriptor_export: Option<String>,
    pub required_exports: Vec<String>,
    pub operation_bindings: Option<Vec<NativeOperatorBinding>>,
    pub host_abi: Option<NativeOperatorHostAbi>,
}

impl NativeOperatorResolveRequest {
    pub fn new(
        operator: impl Into<String>,
        backend: NativeOperatorBackend,
        manifest_path: impl Into<PathBuf>,
        artifact_path: impl Into<PathBuf>,
    ) -> Self {
        let operator = operator.into();
        let operator_abi_version = (backend == NativeOperatorBackend::Cuda)
            .then(|| CudaNativeBuildUnit::from_artifact_operator(&operator))
            .flatten()
            .and_then(CudaNativeBuildUnit::required_operator_abi_version)
            .unwrap_or(DEFAULT_NATIVE_OPERATOR_ABI_VERSION)
            .to_owned();
        Self {
            operator,
            backend,
            compute_capability: None,
            manifest_path: manifest_path.into(),
            artifact_path: artifact_path.into(),
            operator_abi_version,
            ferrum_native_abi_version: FERRUM_NATIVE_ABI_VERSION.to_string(),
            g03_catalog_sha256: None,
            abi_contract_sha256: None,
            descriptor_export: None,
            required_exports: Vec::new(),
            operation_bindings: None,
            host_abi: None,
        }
    }

    pub fn with_compute_capability(mut self, compute_capability: impl Into<String>) -> Self {
        self.compute_capability = Some(compute_capability.into());
        self
    }

    pub fn with_host_abi(mut self, host_abi: NativeOperatorHostAbi) -> Self {
        self.host_abi = Some(host_abi);
        self
    }

    pub fn with_ferrum_native_abi_version(mut self, version: impl Into<String>) -> Self {
        self.ferrum_native_abi_version = version.into();
        self
    }

    pub fn with_operator_abi_version(mut self, version: impl Into<String>) -> Self {
        self.operator_abi_version = version.into();
        self
    }

    pub fn with_g03_catalog_sha256(mut self, sha256: impl Into<String>) -> Self {
        self.g03_catalog_sha256 = Some(sha256.into());
        self
    }

    pub fn with_abi_contract_sha256(mut self, sha256: impl Into<String>) -> Self {
        self.abi_contract_sha256 = Some(sha256.into());
        self
    }

    pub fn with_descriptor_export(mut self, symbol: impl Into<String>) -> Self {
        self.descriptor_export = Some(symbol.into());
        self
    }

    pub fn with_required_exports(mut self, exports: impl IntoIterator<Item = String>) -> Self {
        self.required_exports = exports.into_iter().collect();
        self
    }

    pub fn with_operation_bindings(
        mut self,
        bindings: impl IntoIterator<Item = NativeOperatorBinding>,
    ) -> Self {
        self.operation_bindings = Some(bindings.into_iter().collect());
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedNativeOperator {
    pub manifest: NativeOperatorManifest,
    pub manifest_path: PathBuf,
    pub artifact_path: PathBuf,
    pub artifact_sha256: String,
    pub binary_validation: NativeOperatorBinaryValidation,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NativeOperatorArtifactFormat {
    StaticArchive,
    DynamicLibrary,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeOperatorBinaryValidation {
    pub format: NativeOperatorArtifactFormat,
    pub archive_members: Vec<String>,
    pub defined_symbols: Vec<String>,
    pub strong_defined_symbols: Vec<String>,
    pub required_exports: Vec<String>,
    pub matched_exports: Vec<String>,
}

#[derive(Debug, Default, Clone)]
pub struct NativeOperatorResolver;

impl NativeOperatorResolver {
    pub fn resolve(
        &self,
        request: &NativeOperatorResolveRequest,
    ) -> Result<ResolvedNativeOperator> {
        if !request.manifest_path.is_file() {
            return Err(NativeOperatorResolveError::ManifestMissing(
                request.manifest_path.clone(),
            ));
        }
        if request
            .artifact_path
            .extension()
            .is_some_and(|extension| extension == "whl")
        {
            return Err(NativeOperatorResolveError::PythonWheelArtifact(
                request.artifact_path.clone(),
            ));
        }
        if !request.artifact_path.is_file() {
            return Err(NativeOperatorResolveError::ArtifactMissing(
                request.artifact_path.clone(),
            ));
        }

        let manifest = load_manifest(&request.manifest_path)?;
        let default_host = if cfg!(target_os = "windows") {
            let target = if cfg!(all(target_arch = "x86_64", target_env = "msvc")) {
                "x86_64-pc-windows-msvc"
            } else {
                return Err(NativeOperatorResolveError::HostAbiMismatch(
                    "unsupported Windows native operator host".into(),
                ));
            };
            Some(
                NativeOperatorHostAbi::for_target(target)
                    .map_err(NativeOperatorResolveError::HostAbiMismatch)?,
            )
        } else {
            None
        };
        let expected_host = request.host_abi.as_ref().or(default_host.as_ref());
        validate_host_abi(manifest.host_abi.as_ref(), expected_host)?;
        if manifest.operator != request.operator {
            return Err(NativeOperatorResolveError::OperatorMismatch {
                expected: request.operator.clone(),
                actual: manifest.operator.clone(),
            });
        }
        if manifest.backend != request.backend {
            return Err(NativeOperatorResolveError::BackendMismatch {
                expected: request.backend,
                actual: manifest.backend,
            });
        }
        if manifest.ferrum_native_abi_version != request.ferrum_native_abi_version {
            return Err(NativeOperatorResolveError::AbiMismatch {
                expected: request.ferrum_native_abi_version.clone(),
                actual: manifest.ferrum_native_abi_version.clone(),
            });
        }
        if let Some(expected) = &request.compute_capability {
            if !manifest
                .compute_capabilities
                .iter()
                .any(|capability| capability == expected)
            {
                return Err(NativeOperatorResolveError::ComputeCapabilityMismatch {
                    expected: expected.clone(),
                });
            }
        }
        let requirement = NativeOperatorRequirement {
            operator: request.operator.clone(),
            backend: request.backend,
            operator_abi_version: request.operator_abi_version.clone(),
            ferrum_native_abi_version: request.ferrum_native_abi_version.clone(),
            compute_capability: request.compute_capability.clone(),
            source_package_sha256: None,
            inputs_sha256: None,
            binary_sha256: None,
            g03_catalog_sha256: request.g03_catalog_sha256.clone(),
            abi_contract_sha256: request.abi_contract_sha256.clone(),
            descriptor_export: request.descriptor_export.clone(),
            required_exports: request.required_exports.clone(),
            operation_bindings: request.operation_bindings.clone(),
        };
        resolve_native_operator_manifest(Some(&manifest), &requirement)
            .map_err(NativeOperatorResolveError::ManifestInvalid)?;
        let build_unit = CudaNativeBuildUnit::from_artifact_operator(&manifest.operator);
        if let Some(unit) = build_unit {
            unit.validate_package_contract(&manifest.operator_abi_version, &manifest.exports)?;
        } else if manifest.operator == crate::sage_dense::OPERATOR {
            crate::sage_dense::validate_package_contract(
                &manifest.operator_abi_version,
                &manifest.exports,
            )?;
        }

        let artifact_sha256 = file_sha256(&request.artifact_path)?;
        if artifact_sha256 != manifest.binary_sha256 {
            return Err(NativeOperatorResolveError::ArtifactSha256Mismatch {
                expected: manifest.binary_sha256.clone(),
                actual: artifact_sha256,
            });
        }
        let binary_validation = if expected_host
            .is_some_and(|host| host.compiler_flavor == NativeOperatorCompilerFlavor::Msvc)
        {
            validate_msvc_artifact(
                &request.artifact_path,
                manifest.linkage,
                &manifest.exports,
                &expected_host.expect("checked MSVC host").target,
            )?
        } else {
            validate_binary_artifact(&request.artifact_path, manifest.linkage, &manifest.exports)?
        };
        if let Some(unit) = build_unit {
            unit.validate_binary_exports(&binary_validation.defined_symbols)?;
        }
        Ok(ResolvedNativeOperator {
            manifest,
            manifest_path: request.manifest_path.clone(),
            artifact_path: request.artifact_path.clone(),
            artifact_sha256,
            binary_validation,
        })
    }
}

fn validate_host_abi(
    actual: Option<&NativeOperatorHostAbi>,
    expected: Option<&NativeOperatorHostAbi>,
) -> Result<()> {
    if let Some(expected) = expected {
        expected
            .validate()
            .map_err(NativeOperatorResolveError::HostAbiMismatch)?;
        if let Some(actual) = actual {
            if actual != expected {
                return Err(NativeOperatorResolveError::HostAbiMismatch(format!(
                    "expected {expected:?}, got {actual:?}"
                )));
            }
        } else if expected.compiler_flavor == NativeOperatorCompilerFlavor::Msvc {
            return Err(NativeOperatorResolveError::HostAbiMismatch(
                "MSVC library has no declared target/CRT contract".into(),
            ));
        }
    } else if actual.is_some_and(|host| host.compiler_flavor == NativeOperatorCompilerFlavor::Msvc)
    {
        return Err(NativeOperatorResolveError::HostAbiMismatch(
            "MSVC library requires an explicit matching product target".into(),
        ));
    }
    Ok(())
}

fn validate_msvc_artifact(
    path: &Path,
    linkage: NativeOperatorLinkage,
    exports: &[String],
    target: &str,
) -> Result<NativeOperatorBinaryValidation> {
    if linkage != NativeOperatorLinkage::Static
        || !path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("lib"))
    {
        return Err(NativeOperatorResolveError::ArtifactSuffixMismatch {
            path: path.to_path_buf(),
            linkage,
        });
    }
    let bytes = fs::read(path).map_err(|source| NativeOperatorResolveError::ArtifactRead {
        path: path.to_path_buf(),
        source,
    })?;
    let archive = crate::inspect_msvc_archive(&bytes, target).map_err(|reason| {
        NativeOperatorResolveError::InvalidCoffLibrary {
            path: path.to_path_buf(),
            reason,
        }
    })?;
    let missing = exports
        .iter()
        .filter(|symbol| !archive.defined_symbols.contains(symbol))
        .cloned()
        .collect::<Vec<_>>();
    if !missing.is_empty() {
        return Err(NativeOperatorResolveError::ArtifactMissingExports {
            path: path.to_path_buf(),
            missing,
        });
    }
    archive.require_unique_exports(exports).map_err(|reason| {
        NativeOperatorResolveError::InvalidCoffLibrary {
            path: path.to_path_buf(),
            reason,
        }
    })?;
    Ok(NativeOperatorBinaryValidation {
        format: NativeOperatorArtifactFormat::StaticArchive,
        archive_members: archive
            .members
            .into_iter()
            .map(|member| member.name)
            .collect(),
        defined_symbols: archive.defined_symbols,
        strong_defined_symbols: archive.strong_defined_symbols,
        required_exports: exports.to_vec(),
        matched_exports: exports.to_vec(),
    })
}

fn file_sha256(path: &Path) -> Result<String> {
    let mut file =
        fs::File::open(path).map_err(|source| NativeOperatorResolveError::ArtifactRead {
            path: path.to_path_buf(),
            source,
        })?;
    let mut hasher = Sha256::new();
    let mut buf = [0_u8; 16 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|source| NativeOperatorResolveError::ArtifactRead {
                path: path.to_path_buf(),
                source,
            })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn validate_binary_artifact(
    path: &Path,
    linkage: NativeOperatorLinkage,
    exports: &[String],
) -> Result<NativeOperatorBinaryValidation> {
    let (format, archive_members) = match linkage {
        NativeOperatorLinkage::Static => {
            if path.extension().and_then(|extension| extension.to_str()) != Some("a") {
                return Err(NativeOperatorResolveError::ArtifactSuffixMismatch {
                    path: path.to_path_buf(),
                    linkage,
                });
            }
            let output = run_artifact_tool("ar", &["t"], path)?;
            let members = output
                .lines()
                .map(str::trim)
                .filter(|line| !line.is_empty())
                .map(ToOwned::to_owned)
                .collect::<Vec<_>>();
            if members.is_empty() {
                return Err(NativeOperatorResolveError::ArtifactArchiveEmpty(
                    path.to_path_buf(),
                ));
            }
            (NativeOperatorArtifactFormat::StaticArchive, members)
        }
        NativeOperatorLinkage::Dynamic => {
            let name = path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("");
            let suffix_ok = path
                .extension()
                .and_then(|extension| extension.to_str())
                .is_some_and(|extension| extension == "dylib" || extension == "so")
                || name.contains(".so.");
            if !suffix_ok {
                return Err(NativeOperatorResolveError::ArtifactSuffixMismatch {
                    path: path.to_path_buf(),
                    linkage,
                });
            }
            (NativeOperatorArtifactFormat::DynamicLibrary, Vec::new())
        }
    };

    let nm_output = run_artifact_tool("nm", &["-g"], path)?;
    let (defined_symbols, strong_defined_symbols) = collect_defined_symbols(&nm_output);
    let missing = exports
        .iter()
        .filter(|export| !defined_symbols.contains(export.as_str()))
        .cloned()
        .collect::<Vec<_>>();
    if !missing.is_empty() {
        return Err(NativeOperatorResolveError::ArtifactMissingExports {
            path: path.to_path_buf(),
            missing,
        });
    }

    Ok(NativeOperatorBinaryValidation {
        format,
        archive_members,
        defined_symbols: defined_symbols.into_iter().collect(),
        strong_defined_symbols: strong_defined_symbols.into_iter().collect(),
        required_exports: exports.to_vec(),
        matched_exports: exports.to_vec(),
    })
}

fn run_artifact_tool(program: &str, args: &[&str], path: &Path) -> Result<String> {
    let output = Command::new(program)
        .args(args)
        .arg(path)
        .output()
        .map_err(|source| NativeOperatorResolveError::ArtifactRead {
            path: path.to_path_buf(),
            source,
        })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr)
            .trim()
            .chars()
            .take(1000)
            .collect::<String>();
        return Err(NativeOperatorResolveError::ArtifactToolFailed {
            tool: program.to_string(),
            path: path.to_path_buf(),
            status: output.status.to_string(),
            stderr,
        });
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn collect_defined_symbols(
    nm_output: &str,
) -> (
    std::collections::BTreeSet<String>,
    std::collections::BTreeSet<String>,
) {
    let mut symbols = std::collections::BTreeSet::new();
    let mut strong_symbols = std::collections::BTreeSet::new();
    for raw_line in nm_output.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.ends_with(':') {
            continue;
        }
        let parts = line.split_whitespace().collect::<Vec<_>>();
        if parts.len() < 2 {
            continue;
        }
        let mut symbol_type = None;
        let mut symbol = None;
        if parts.len() >= 3 && parts[parts.len() - 2].len() == 1 {
            symbol_type = parts.get(parts.len() - 2).copied();
            symbol = parts.last().copied();
        } else if parts[0].len() == 1 {
            symbol_type = parts.first().copied();
            symbol = parts.last().copied();
        }
        let (Some(symbol_type), Some(symbol)) = (symbol_type, symbol) else {
            continue;
        };
        if matches!(symbol_type, "U" | "u" | "w" | "v") {
            continue;
        }
        symbols.insert(symbol.to_string());
        if !matches!(symbol_type, "W" | "V") {
            strong_symbols.insert(symbol.to_string());
        }
        if let Some(stripped) = symbol.strip_prefix('_') {
            symbols.insert(stripped.to_string());
            if !matches!(symbol_type, "W" | "V") {
                strong_symbols.insert(stripped.to_string());
            }
        }
    }
    (symbols, strong_symbols)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrum_types::{
        NativeOperatorBinding, NativeOperatorBuildSummary, NativeOperatorLinkage,
        NativeOperatorSourcePackage, NATIVE_OPERATOR_MANIFEST_SCHEMA_VERSION,
    };
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn digest_bytes(bytes: &[u8]) -> String {
        format!("{:x}", Sha256::digest(bytes))
    }

    fn digest(ch: char) -> String {
        std::iter::repeat(ch).take(64).collect()
    }

    struct TestDir(PathBuf);

    impl TestDir {
        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    struct TestFixture {
        _dir: TestDir,
        manifest: PathBuf,
        artifact: PathBuf,
    }

    fn temp_dir(name: &str) -> TestDir {
        let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "ferrum-native-ops-{name}-{}-{counter}-{unique}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        TestDir(dir)
    }

    fn write_manifest(
        path: &Path,
        binary_sha256: String,
        abi: &str,
        caps: Vec<String>,
        exports: Vec<String>,
    ) {
        let manifest = NativeOperatorManifest {
            schema_version: NATIVE_OPERATOR_MANIFEST_SCHEMA_VERSION,
            operator: "dummy".to_string(),
            operator_abi_version: "1".to_string(),
            ferrum_native_abi_version: abi.to_string(),
            backend: NativeOperatorBackend::Cuda,
            cuda_toolkit: Some("12.4".to_string()),
            cuda_runtime_min: Some("12.4".to_string()),
            compute_capabilities: caps,
            source_package: NativeOperatorSourcePackage {
                kind: "external_archive".to_string(),
                revision: "fixture".to_string(),
                sha256: digest('a'),
            },
            inputs_sha256: digest('b'),
            binary_sha256,
            linkage: NativeOperatorLinkage::Static,
            host_abi: cfg!(windows)
                .then(|| NativeOperatorHostAbi::for_target("x86_64-pc-windows-msvc").unwrap()),
            g03_catalog_sha256: Some(digest('c')),
            abi_contract_sha256: Some(digest('d')),
            descriptor_export: Some("ferrum_native_dummy_descriptor_v2".to_string()),
            operation_bindings: vec![NativeOperatorBinding {
                operation_id: "operation.dummy".to_string(),
                operation_contract_version: ferrum_types::NativeOperatorContractVersion::new(1, 0),
                provider_id: "provider.cuda.dummy".to_string(),
                provider_version: ferrum_types::NativeOperatorContractVersion::new(1, 0),
                provider_implementation_fingerprint: digest('e'),
                entrypoints: vec!["ferrum_native_dummy_execute_v1".to_string()],
            }],
            exports,
            license_files: vec!["LICENSE".to_string()],
            build_summary: NativeOperatorBuildSummary {
                builder_sha: digest('7'),
                elapsed_ms: 1,
                nvcc_version: Some("12.4".to_string()),
                host_compiler: "clang".to_string(),
            },
        };
        fs::write(path, serde_json::to_string_pretty(&manifest).unwrap()).unwrap();
    }

    fn required_exports() -> Vec<String> {
        vec![
            "ferrum_native_dummy_descriptor_v2".to_string(),
            "ferrum_native_dummy_execute_v1".to_string(),
        ]
    }

    fn write_static_archive(dir: &Path, include_descriptor: bool) -> PathBuf {
        if cfg!(windows) {
            let mut exports = vec!["ferrum_native_dummy_execute_v1"];
            if include_descriptor {
                exports.push("ferrum_native_dummy_descriptor_v2");
            }
            let archive = dir.join("ferrum_native_dummy.lib");
            fs::write(&archive, crate::coff::tests::native_library(&exports)).unwrap();
            return archive;
        }
        let source = dir.join("native_op.c");
        let mut source_text =
            String::from("int ferrum_native_dummy_execute_v1(void) { return 0; }\n");
        if include_descriptor {
            source_text.push_str(
                "const char *ferrum_native_dummy_descriptor_v2(void) { return \"dummy\"; }\n",
            );
        }
        fs::write(&source, source_text).unwrap();
        let object = dir.join("native_op.o");
        let archive = dir.join("libferrum_native_dummy.a");
        let cc_status = Command::new("cc")
            .arg("-c")
            .arg(&source)
            .arg("-o")
            .arg(&object)
            .status()
            .unwrap();
        assert!(cc_status.success());
        let ar_status = Command::new("ar")
            .arg("rcs")
            .arg(&archive)
            .arg(&object)
            .status()
            .unwrap();
        assert!(ar_status.success());
        archive
    }

    fn fixture() -> TestFixture {
        let dir = temp_dir("resolver");
        let artifact = write_static_archive(dir.path(), true);
        let bytes = fs::read(&artifact).unwrap();
        let manifest = dir.path().join("native_operator_manifest.json");
        write_manifest(
            &manifest,
            digest_bytes(&bytes),
            FERRUM_NATIVE_ABI_VERSION,
            vec!["sm_89".to_string()],
            required_exports(),
        );
        TestFixture {
            _dir: dir,
            manifest,
            artifact,
        }
    }

    fn request(manifest: &Path, artifact: &Path) -> NativeOperatorResolveRequest {
        NativeOperatorResolveRequest::new("dummy", NativeOperatorBackend::Cuda, manifest, artifact)
            .with_compute_capability("sm_89")
    }

    #[test]
    fn resolves_matching_manifest_and_artifact() {
        let fixture = fixture();
        let resolved = NativeOperatorResolver
            .resolve(&request(&fixture.manifest, &fixture.artifact))
            .unwrap();
        assert_eq!(resolved.manifest.operator, "dummy");
        assert_eq!(resolved.artifact_path, fixture.artifact);
        assert_eq!(
            resolved.binary_validation.format,
            NativeOperatorArtifactFormat::StaticArchive
        );
        assert_eq!(
            resolved.binary_validation.required_exports,
            required_exports()
        );
    }

    #[test]
    fn fails_closed_for_missing_manifest() {
        let fixture = fixture();
        let err = NativeOperatorResolver
            .resolve(&request(
                &fixture.manifest.with_file_name("missing.json"),
                &fixture.artifact,
            ))
            .unwrap_err();
        assert!(matches!(
            err,
            NativeOperatorResolveError::ManifestMissing(_)
        ));
    }

    #[test]
    fn fails_closed_for_hash_mismatch() {
        let fixture = fixture();
        fs::write(&fixture.artifact, b"changed").unwrap();
        let err = NativeOperatorResolver
            .resolve(&request(&fixture.manifest, &fixture.artifact))
            .unwrap_err();
        assert!(
            matches!(
                err,
                NativeOperatorResolveError::ArtifactSha256Mismatch { .. }
            ),
            "{err:?}"
        );
    }

    #[test]
    fn fails_closed_for_abi_mismatch() {
        let fixture = fixture();

        let abi_manifest = fixture._dir.path().join("abi_mismatch.json");
        write_manifest(
            &abi_manifest,
            digest_bytes(&fs::read(&fixture.artifact).unwrap()),
            "999",
            vec!["sm_89".to_string()],
            required_exports(),
        );
        let err = NativeOperatorResolver
            .resolve(&request(&abi_manifest, &fixture.artifact))
            .unwrap_err();
        assert!(
            matches!(err, NativeOperatorResolveError::AbiMismatch { .. }),
            "{err:?}"
        );
    }

    #[test]
    fn fails_closed_for_compute_capability_mismatch() {
        let fixture = fixture();

        let cap_manifest = fixture._dir.path().join("cap_mismatch.json");
        write_manifest(
            &cap_manifest,
            digest_bytes(&fs::read(&fixture.artifact).unwrap()),
            FERRUM_NATIVE_ABI_VERSION,
            vec!["sm_80".to_string()],
            required_exports(),
        );
        let err = NativeOperatorResolver
            .resolve(&request(&cap_manifest, &fixture.artifact))
            .unwrap_err();
        assert!(
            matches!(
                err,
                NativeOperatorResolveError::ComputeCapabilityMismatch { .. }
            ),
            "{err:?}"
        );
    }

    #[test]
    fn rejects_python_wheel_artifacts() {
        let fixture = fixture();
        let wheel = fixture._dir.path().join("native_op.whl");
        fs::write(&wheel, b"not allowed").unwrap();
        let err = NativeOperatorResolver
            .resolve(&request(&fixture.manifest, &wheel))
            .unwrap_err();
        assert!(matches!(
            err,
            NativeOperatorResolveError::PythonWheelArtifact(_)
        ));
    }

    #[test]
    fn rejects_text_file_even_when_hash_matches() {
        let dir = temp_dir("text-artifact");
        let artifact = dir.path().join(if cfg!(windows) {
            "ferrum_native_dummy.lib"
        } else {
            "libferrum_native_dummy.a"
        });
        let bytes = b"not an archive";
        fs::write(&artifact, bytes).unwrap();
        let manifest = dir.path().join("native_operator_manifest.json");
        write_manifest(
            &manifest,
            digest_bytes(bytes),
            FERRUM_NATIVE_ABI_VERSION,
            vec!["sm_89".to_string()],
            required_exports(),
        );

        let err = NativeOperatorResolver
            .resolve(&request(&manifest, &artifact))
            .unwrap_err();
        assert!(
            matches!(
                err,
                NativeOperatorResolveError::ArtifactToolFailed { .. }
                    | NativeOperatorResolveError::InvalidCoffLibrary { .. }
            ),
            "{err:?}"
        );
    }

    #[test]
    fn rejects_archive_missing_declared_export() {
        let dir = temp_dir("missing-export");
        let artifact = write_static_archive(dir.path(), false);
        let bytes = fs::read(&artifact).unwrap();
        let manifest = dir.path().join("native_operator_manifest.json");
        write_manifest(
            &manifest,
            digest_bytes(&bytes),
            FERRUM_NATIVE_ABI_VERSION,
            vec!["sm_89".to_string()],
            required_exports(),
        );

        let err = NativeOperatorResolver
            .resolve(&request(&manifest, &artifact))
            .unwrap_err();
        assert!(
            matches!(
                err,
                NativeOperatorResolveError::ArtifactMissingExports { .. }
            ),
            "{err:?}"
        );
    }

    #[test]
    fn rejects_manifest_without_descriptor_export() {
        let fixture = fixture();
        let manifest = fixture._dir.path().join("missing_descriptor.json");
        write_manifest(
            &manifest,
            digest_bytes(&fs::read(&fixture.artifact).unwrap()),
            FERRUM_NATIVE_ABI_VERSION,
            vec!["sm_89".to_string()],
            vec!["ferrum_native_dummy_execute_v1".to_string()],
        );

        let err = NativeOperatorResolver
            .resolve(&request(&manifest, &fixture.artifact))
            .unwrap_err();
        assert!(
            matches!(err, NativeOperatorResolveError::ManifestInvalid(_)),
            "{err:?}"
        );
    }

    #[test]
    fn moe_profiler_retirement_rejects_undeclared_archive_writer_symbols() {
        let unit = CudaNativeBuildUnit::VllmMoeMarlin;
        for retired in std::iter::once(None).chain(unit.forbidden_exports().iter().map(Some)) {
            let dir = temp_dir("moe-profiler-retirement");
            let artifact = dir.path().join("native.lib");
            let manifest_path = dir.path().join("manifest.json");
            let mut declared = required_exports();
            declared.extend(
                unit.required_exports()
                    .iter()
                    .map(|symbol| (*symbol).to_owned()),
            );
            declared.sort();
            let mut actual = declared.iter().map(String::as_str).collect::<Vec<_>>();
            if let Some(retired) = retired {
                actual.push(retired);
            }
            let bytes = crate::coff::tests::native_library(&actual);
            fs::write(&artifact, &bytes).unwrap();
            write_manifest(
                &manifest_path,
                digest_bytes(&bytes),
                FERRUM_NATIVE_ABI_VERSION,
                vec!["sm_89".into()],
                declared,
            );
            let mut manifest: NativeOperatorManifest =
                serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
            let host = NativeOperatorHostAbi::for_target("x86_64-pc-windows-msvc").unwrap();
            manifest.host_abi = Some(host.clone());
            manifest.operator = unit.artifact_operator().into();
            manifest.operator_abi_version = "3".into();
            fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
            let request = NativeOperatorResolveRequest::new(
                unit.artifact_operator(),
                NativeOperatorBackend::Cuda,
                &manifest_path,
                &artifact,
            )
            .with_operator_abi_version("3")
            .with_host_abi(host);
            let result = NativeOperatorResolver.resolve(&request);
            match retired {
                Some(retired) => assert!(matches!(result,
                    Err(NativeOperatorResolveError::BuildContract(
                        CudaNativeBuildCoverageError::ForbiddenExport { export, .. }))
                        if export == *retired)),
                None => {
                    result.unwrap();
                }
            }
        }
    }

    #[test]
    fn request_defaults_to_the_known_cuda_operator_contract() {
        for (operator, expected) in [
            (CudaNativeBuildUnit::Marlin.artifact_operator(), "2"),
            (CudaNativeBuildUnit::VllmMoeMarlin.artifact_operator(), "3"),
            ("external.operator", DEFAULT_NATIVE_OPERATOR_ABI_VERSION),
        ] {
            let request = NativeOperatorResolveRequest::new(
                operator,
                NativeOperatorBackend::Cuda,
                "manifest.json",
                "native.a",
            );
            assert_eq!(request.operator_abi_version, expected);
            assert_eq!(
                request
                    .with_operator_abi_version("custom")
                    .operator_abi_version,
                "custom"
            );
        }
    }

    #[test]
    fn ambient_policy_retirement_rejects_old_operator_abi_with_valid_math_archive() {
        for (unit, old_versions, current) in [
            (CudaNativeBuildUnit::Marlin, &["1"][..], "2"),
            (CudaNativeBuildUnit::VllmMoeMarlin, &["1", "2"][..], "3"),
        ] {
            let dir = temp_dir("ambient-policy-retirement");
            let artifact = dir.path().join("native.lib");
            let manifest_path = dir.path().join("manifest.json");
            let mut exports = required_exports();
            exports.extend(
                unit.required_exports()
                    .iter()
                    .map(|symbol| (*symbol).to_owned()),
            );
            exports.sort();
            let bytes = crate::coff::tests::native_library(
                &exports.iter().map(String::as_str).collect::<Vec<_>>(),
            );
            fs::write(&artifact, &bytes).unwrap();
            write_manifest(
                &manifest_path,
                digest_bytes(&bytes),
                FERRUM_NATIVE_ABI_VERSION,
                vec!["sm_89".into()],
                exports,
            );
            let mut manifest: NativeOperatorManifest =
                serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
            let host = NativeOperatorHostAbi::for_target("x86_64-pc-windows-msvc").unwrap();
            manifest.host_abi = Some(host.clone());
            manifest.operator = unit.artifact_operator().into();
            for version in old_versions.iter().copied().chain(std::iter::once(current)) {
                manifest.operator_abi_version = version.into();
                fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
                let request = NativeOperatorResolveRequest::new(
                    unit.artifact_operator(),
                    NativeOperatorBackend::Cuda,
                    &manifest_path,
                    &artifact,
                )
                .with_host_abi(host.clone());
                let result = NativeOperatorResolver.resolve(&request);
                if version == current {
                    result.unwrap();
                } else {
                    assert!(matches!(result,
                        Err(NativeOperatorResolveError::ManifestInvalid(message))
                            if message.contains("native operator ABI mismatch")));
                    // An explicit old version cannot bypass the build-unit policy.
                    let old_request = request.with_operator_abi_version(version);
                    assert!(matches!(NativeOperatorResolver.resolve(&old_request),
                        Err(NativeOperatorResolveError::BuildContract(
                            CudaNativeBuildCoverageError::WrongOperatorAbi { expected, actual, .. }))
                            if expected == current && actual == version));
                }
            }
        }
    }

    #[test]
    fn msvc_library_requires_real_coff_and_exact_product_host_contract() {
        let dir = temp_dir("msvc-resolver");
        let path = dir.path().join("native.lib");
        let exports = required_exports();
        let bytes = crate::coff::tests::native_library(
            &exports.iter().map(String::as_str).collect::<Vec<_>>(),
        );
        fs::write(&path, &bytes).unwrap();
        let manifest_path = dir.path().join("manifest.json");
        write_manifest(
            &manifest_path,
            digest_bytes(&bytes),
            FERRUM_NATIVE_ABI_VERSION,
            vec!["sm_89".into()],
            exports,
        );
        let mut manifest: NativeOperatorManifest =
            serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
        let host = NativeOperatorHostAbi::for_target("x86_64-pc-windows-msvc").unwrap();
        manifest.host_abi = Some(host.clone());
        fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        let request = request(&manifest_path, &path).with_host_abi(host.clone());
        NativeOperatorResolver.resolve(&request).unwrap();
        let wrong = request
            .clone()
            .with_host_abi(NativeOperatorHostAbi::for_target("x86_64-unknown-linux-gnu").unwrap());
        assert!(matches!(
            NativeOperatorResolver.resolve(&wrong),
            Err(NativeOperatorResolveError::HostAbiMismatch(_))
        ));
        manifest.host_abi = None;
        fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        assert!(matches!(
            NativeOperatorResolver.resolve(&request),
            Err(NativeOperatorResolveError::HostAbiMismatch(_))
        ));
        manifest.host_abi = Some(host);
        let fake = b"!<arch>\nnot a COFF implementation";
        manifest.binary_sha256 = digest_bytes(fake);
        fs::write(&path, fake).unwrap();
        fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        assert!(matches!(
            NativeOperatorResolver.resolve(&request),
            Err(NativeOperatorResolveError::InvalidCoffLibrary { .. })
        ));
    }
}
