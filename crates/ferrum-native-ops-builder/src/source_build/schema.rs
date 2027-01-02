//! Serialized source definitions, locked plans, build receipts and evidence types.

use super::*;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeOperatorSourceDefinition {
    pub schema_version: u32,
    pub operator: String,
    pub source_package_kind: String,
    pub source_package_revision: String,
    pub upstream_sources: Vec<NativeOperatorUpstreamSource>,
    pub translation_units: Vec<String>,
    pub headers: Vec<String>,
    pub dependency_closures: Vec<NativeOperatorTranslationUnitDependencies>,
    pub include_dirs: Vec<String>,
    pub defines: Vec<String>,
    pub nvcc_policy: NativeOperatorNvccPolicy,
    pub architecture: NativeOperatorCudaArchitecture,
    pub archive_file: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeOperatorUpstreamSource {
    pub repository: String,
    pub revision: String,
    pub license: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeOperatorTranslationUnitDependencies {
    pub translation_unit: String,
    pub headers: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeOperatorSourceBuildPlan {
    pub schema_version: u32,
    pub operator: String,
    pub source_package: NativeOperatorSourcePackage,
    pub upstream_sources: Vec<NativeOperatorUpstreamSource>,
    pub translation_units: Vec<NativeOperatorSourceFileLock>,
    pub headers: Vec<NativeOperatorSourceFileLock>,
    pub dependency_closures: Vec<NativeOperatorTranslationUnitDependencyLock>,
    pub include_dirs: Vec<String>,
    pub defines: Vec<String>,
    pub nvcc_policy: NativeOperatorNvccPolicy,
    pub architecture: NativeOperatorCudaArchitecture,
    pub archive_file: String,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct NativeOperatorSourceFileLock {
    pub path: String,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeOperatorTranslationUnitDependencyLock {
    pub translation_unit: String,
    pub headers: Vec<NativeOperatorSourceFileLock>,
    pub closure_sha256: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NativeOperatorCudaArchitecture {
    DeviceComputeCapability,
    Compute80Ptx,
    /// Preserve the original PTX target except for the explicitly selected
    /// SM120 native compilation path. This is not a minimum-architecture rule:
    /// an unqualified future target retains the original compute_80 policy.
    Compute80PtxWithSm120Native,
    /// Architecture-specific tensor instructions. Only physical SM120 is
    /// accepted; the locked NVCC target is sm_120a (CUDA 12.8 or later).
    Sm120ArchitectureSpecific,
    /// Physical SM121 (GB10) instructions. The resulting sm_121a image
    /// is specific to that architecture.
    Sm121ArchitectureSpecific,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NativeOperatorCppStandard {
    Cpp17,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NativeOperatorOptimization {
    O3,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeOperatorNvccPolicy {
    pub cpp_standard: NativeOperatorCppStandard,
    pub optimization: NativeOperatorOptimization,
    pub use_fast_math: bool,
    pub relaxed_constexpr: bool,
    pub extended_lambda: bool,
    pub host_position_independent_code: bool,
    pub host_default_visibility: bool,
    /// Report the selected C++ standard to MSVC headers through `__cplusplus`.
    /// Omitted by legacy plans so their serialized policy and cache identity stay stable.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub host_msvc_standard_cplusplus: bool,
}

#[derive(Debug, Clone)]
pub struct NativeOperatorSourceBuildRequest {
    pub plan_path: PathBuf,
    pub source_root: PathBuf,
    pub output_dir: PathBuf,
    pub compute_capability: String,
    pub builder_sha: String,
    pub nvcc_path: PathBuf,
    pub ccbin_path: PathBuf,
    pub ar_path: PathBuf,
    pub cuda_toolkit_root: PathBuf,
    pub nvcc_threads: u32,
    pub object_cache_dir: PathBuf,
    pub plan_only: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeOperatorSourceBuildReceipt {
    pub schema_version: u32,
    pub status: NativeOperatorSourceBuildStatus,
    pub operator: String,
    pub plan_only: bool,
    pub plan_sha256: String,
    pub source_package: NativeOperatorSourcePackage,
    pub builder_sha: String,
    pub compute_capability: String,
    pub architecture_argument: String,
    pub nvcc_threads: u32,
    pub object_cache_root: String,
    pub toolchain: Option<NativeOperatorSourceBuildToolchain>,
    pub effective_environment: BTreeMap<String, String>,
    pub inputs_sha256: String,
    pub commands: Vec<NativeOperatorSourceBuildCommand>,
    pub compiled_translation_units: Vec<String>,
    pub cache_hit_translation_units: Vec<String>,
    pub archive_file: Option<String>,
    pub archive_sha256: Option<String>,
    pub started_unix_ms: u64,
    pub elapsed_ms: u64,
    /// Diagnostic only; excluded from object identities and optional in older receipts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase_timings: Option<NativeOperatorSourceBuildTimings>,
    pub failure_class: Option<String>,
}

/// Completed phases of the receipt interval. `None` means not completed/executed,
/// not zero cost. CUDA/host manifest times are children of `static_toolchain_ms`;
/// all other fields describe disjoint phases. Source locking precedes this interval.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeOperatorSourceBuildTimings {
    pub static_toolchain_ms: Option<u64>,
    pub cuda_manifest_ms: Option<u64>,
    pub host_manifest_ms: Option<u64>,
    pub dependency_scope_ms: Option<u64>,
    pub object_cache_lookup_ms: Option<u64>,
    pub miss_probe_ms: Option<u64>,
    pub compile_and_cache_publish_ms: Option<u64>,
    pub archive_command_ms: Option<u64>,
    pub final_validation_ms: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NativeOperatorSourceBuildStatus {
    Plan,
    Pass,
    Reject,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeOperatorSourceBuildToolchain {
    pub static_identity: NativeOperatorSourceBuildStaticToolchain,
    pub miss_probe: Option<NativeOperatorSourceBuildToolchainProbe>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeOperatorSourceBuildStaticToolchain {
    pub backend: NativeOperatorBackend,
    pub compiler_driver: NativeOperatorSourceCompilerDriver,
    pub cuda_toolkit: NativeOperatorCudaToolkitIdentity,
    pub host_toolchain: NativeOperatorHostToolchainIdentity,
    pub archiver: NativeOperatorToolFileIdentity,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NativeOperatorSourceCompilerDriver {
    CudaNvcc,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeOperatorCudaToolkitIdentity {
    pub canonical_root: String,
    pub invocation_root: String,
    pub release_version: String,
    pub nvcc: NativeOperatorToolFileIdentity,
    pub manifest: NativeOperatorEvidenceFile,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeOperatorToolFileIdentity {
    pub path: String,
    pub sha256: String,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeOperatorHostToolchainIdentity {
    pub compiler: NativeOperatorToolFileIdentity,
    pub compiler_version: String,
    pub target: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_abi: Option<NativeOperatorHostAbi>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub environment: BTreeMap<String, String>,
    pub manifest: NativeOperatorEvidenceFile,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeOperatorHostToolchainManifest {
    pub schema_version: u32,
    pub compiler: NativeOperatorToolFileIdentity,
    pub compiler_version: String,
    pub target: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_abi: Option<NativeOperatorHostAbi>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub environment: BTreeMap<String, String>,
    pub executable_inputs: Vec<NativeOperatorToolFileIdentity>,
    pub include_roots: Vec<String>,
    pub include_probe_sha256: String,
    pub driver_probe_sha256: String,
    pub discovery_roots: Vec<String>,
    pub files: Vec<NativeOperatorHostToolchainFileIdentity>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeOperatorHostToolchainFileIdentity {
    pub logical_path: String,
    pub resolved_path: String,
    pub sha256: String,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeOperatorSourceBuildToolchainProbe {
    pub nvcc_version: String,
    pub host_compiler_version: String,
    pub host_target: String,
    pub archiver_version: String,
    pub probed_for_misses: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeOperatorCudaToolkitManifest {
    pub schema_version: u32,
    pub canonical_root: String,
    pub entries: Vec<NativeOperatorCudaToolkitFileIdentity>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeOperatorCudaToolkitFileIdentity {
    pub logical_path: String,
    pub resolved_path: String,
    pub sha256: String,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeOperatorToolIdentity {
    pub path: String,
    pub sha256: String,
    pub version: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeOperatorSourceBuildCommand {
    pub translation_unit: Option<String>,
    pub working_directory: String,
    pub argv: Vec<String>,
    pub object_file: Option<String>,
    pub stdout_log: String,
    pub stderr_log: String,
    pub object_cache_key: Option<String>,
    pub object_cache_status: Option<NativeOperatorSourceObjectCacheStatus>,
    pub object_cache_entry: Option<String>,
    pub object_sha256: Option<String>,
    pub object_size_bytes: Option<u64>,
    pub object_identity: Option<NativeOperatorObjectIdentity>,
    pub dependency_closure_sha256: Option<String>,
    pub dependency_validation: Option<NativeOperatorDependencyValidation>,
    pub compiler_depfile: Option<String>,
    pub compiler_depfile_sha256: Option<String>,
    pub depfile: Option<String>,
    pub depfile_sha256: Option<String>,
    pub depfile_producer_working_directory: Option<String>,
    pub depfile_producer_object_file: Option<String>,
    pub depfile_bindings: Vec<NativeOperatorDepfileDependencyBinding>,
    pub observed_dependencies: Vec<NativeOperatorObservedDependency>,
    pub compiler_executed: bool,
    pub elapsed_ms: Option<u64>,
    pub return_code: Option<i32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NativeOperatorDependencyValidation {
    Plan,
    Pending,
    CacheProof,
    Depfile,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NativeOperatorDependencyDomain {
    Source,
    BackendToolchain,
    HostToolchain,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct NativeOperatorObservedDependency {
    pub domain: NativeOperatorDependencyDomain,
    pub path: String,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeOperatorDepfileDependencyBinding {
    pub producer_path: String,
    pub portable_path: String,
    pub dependency: NativeOperatorObservedDependency,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeOperatorObjectDependencyProof {
    pub schema_version: u32,
    pub object_cache_key: String,
    pub object_sha256: String,
    pub dependency_closure_sha256: String,
    pub dependency_set_sha256: String,
    pub compiler_depfile_sha256: String,
    pub depfile_sha256: String,
    pub producer_working_directory: String,
    pub producer_object_file: String,
    pub depfile_bindings: Vec<NativeOperatorDepfileDependencyBinding>,
    pub observed_dependencies: Vec<NativeOperatorObservedDependency>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NativeOperatorSourceObjectCacheStatus {
    Plan,
    Pending,
    Hit,
    Miss,
    Published,
    Rejected,
}
