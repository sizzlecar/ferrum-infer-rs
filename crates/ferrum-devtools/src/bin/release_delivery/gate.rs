//! Concrete release evidence gate. Plans and saved summaries are not execution.
use super::{
    installation, AcceptedAsset, AcceptedRelease, Sm120CiObservation, Sm120RuntimeCoverage,
    Sm120RuntimeOutcome,
};
use clap::Args;
use ferrum_bench_core::{
    release_candidate::staging::{self, AbiInput, CandidateInput},
    release_regression::{
        contracts::{
            contract_check_descriptors, contract_groups, verify_contract_report, ContractReport,
        },
        distribution::distribution_check_descriptors,
        model_schedule::{model_check_descriptors, model_task_schedule, ModelTaskSchedule},
        model_tasks::{
            verify_model_report, ExpectedModelRun, ModelCheck, DEFAULT_CUDA_FUNCTIONAL_CAPACITY,
            DEFAULT_FUNCTIONAL_CAPACITY, DEFAULT_METAL_FUNCTIONAL_CAPACITY,
        },
        Backend, Behavior, CheckDescriptor, CudaModelLane, EvidenceLayer, Gap, MetalModelLane,
        Obligation, ObligationScope, Plan, ReleaseCudaPolicy, ReleasePerformancePolicy, Stage,
    },
};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    process::Stdio,
    time::Duration,
};
use tokio::process::Command;

#[path = "ci_evidence.rs"]
mod ci_evidence;

#[path = "recovery.rs"]
mod recovery;

#[path = "cuda_gate.rs"]
mod cuda_gate;

#[path = "cuda_assets.rs"]
mod cuda_assets;
use cuda_assets::{CudaVariant, Sm120RuntimePolicy};

#[path = "windows_assets.rs"]
pub(super) mod windows_assets;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Sm120RuntimeSource {
    #[default]
    Ci,
    Manual,
}

#[derive(Debug, Args)]
pub struct GateArgs {
    #[arg(long)]
    pub plan: PathBuf,
    /// Prepared task envelopes; repeat for an additional CUDA asset's local lane.
    #[arg(long, required = true)]
    pub tasks: Vec<PathBuf>,
    #[arg(long)]
    pub contracts: PathBuf,
    #[arg(long, required = true)]
    pub installation: Vec<PathBuf>,
    #[arg(long)]
    pub report: Vec<PathBuf>,
    /// Explicit staged metadata paths; remote installation paths are not local inputs.
    #[arg(long, required = true)]
    pub abi: Vec<PathBuf>,
    /// Windows assets from this release's successful staging job, kept outside Unix ABI inputs.
    #[arg(long)]
    pub windows_staged: PathBuf,
    #[arg(long)]
    pub version: String,
    #[arg(long)]
    pub workspace: PathBuf,
    #[arg(long)]
    pub notes: PathBuf,
    #[arg(long, default_value = "sizzlecar/ferrum-infer-rs")]
    pub repo: String,
    #[arg(long)]
    pub ci_run_id: u64,
    /// Manual uses the same required model/device/archive evidence; it does not claim CI success.
    #[arg(long, value_enum, default_value = "ci")]
    pub sm120_runtime_source: Sm120RuntimeSource,
    /// Verified original SM89 and CPU evidence recovered after a transport failure.
    #[arg(long)]
    pub manual_local_evidence: Option<PathBuf>,
    /// Successful standalone Windows CUDA staging dispatch on the frozen RC tag.
    #[arg(long)]
    pub windows_cuda_staging_run_id: Option<u64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PreparedTasks {
    schema_version: u32,
    expectations: Vec<ExpectedModelRun>,
    unsupported_obligations: Vec<usize>,
    remaining_plan_gaps: Vec<Gap>,
}
#[derive(Debug, Clone)]
struct Distribution {
    backend: Backend,
    cuda_variant: Option<CudaVariant>,
    name: String,
    sha256: String,
    binary_sha256: String,
    target: String,
    assets: Vec<AcceptedAsset>,
}
type DistributionKey = (Backend, String, Option<CudaVariant>);
type Distributions = BTreeMap<DistributionKey, Distribution>;

impl Distribution {
    fn key(&self) -> DistributionKey {
        (self.backend, self.target.clone(), self.cuda_variant)
    }
}

pub async fn verify(args: GateArgs) -> Result<AcceptedRelease, String> {
    validate_repo(&args.repo)?;
    let document: Value = read(&args.plan)?;
    let (plan, candidate, schedule) = release_plan(&document)?;
    let version = semver::Version::parse(&args.version).map_err(|_| "invalid release version")?;
    if !version.pre.is_empty() || !version.build.is_empty() || version.to_string() != args.version {
        return Err("release gate requires a canonical formal version".into());
    }
    verify_plan_version(&document, &args.version)?;
    let workspace = args
        .workspace
        .canonicalize()
        .map_err(|e| format!("candidate workspace: {e}"))?;
    let head = Command::new("git")
        .arg("-C")
        .arg(&workspace)
        .args(["rev-parse", "--verify", "HEAD^{commit}"])
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .stdin(Stdio::null())
        .kill_on_drop(true)
        .output()
        .await
        .map_err(|_| "cannot resolve publication workspace")?;
    if !head.status.success() || String::from_utf8_lossy(&head.stdout).trim() != candidate {
        return Err("workspace HEAD does not match the plan candidate".into());
    }
    let cuda_capability =
        cuda_assets::candidate_delivery_capability(&workspace, &candidate).await?;
    let sm120_runtime = &cuda_capability.sm120_runtime;
    let sm120_runtime_required = cuda_capability.sm120_asset_required && sm120_runtime.required();
    validate_sm120_runtime_source(sm120_runtime_required, args.sm120_runtime_source)?;
    {
        let catalog = Command::new("git")
            .arg("-C")
            .arg(&workspace)
            .args([
                "cat-file",
                "blob",
                &format!("{candidate}:docs/release-regression-catalog.json"),
            ])
            .env_remove("GIT_DIR")
            .env_remove("GIT_WORK_TREE")
            .env_remove("GIT_INDEX_FILE")
            .stdin(Stdio::null())
            .kill_on_drop(true)
            .output()
            .await
            .map_err(|_| "cannot read candidate release validation policy")?;
        if !catalog.status.success()
            || text(&document["provenance"], "catalog_sha256")?
                != format!("{:x}", Sha256::digest(&catalog.stdout))
        {
            return Err(
                "release validation plan must use the candidate's committed catalog".into(),
            );
        }
        let catalog: Value = serde_json::from_slice(&catalog.stdout)
            .map_err(|_| "invalid candidate release catalog")?;
        verify_performance_policy(&plan, &catalog)?;
        cuda_gate::verify_policy(&plan, &catalog)?;
    }
    // The candidate's reachable base can be older than today's main releases.
    // Reject a historical downgrade before any public channel can be mutated.
    let source_tag = text(&document["provenance"], "release_base_tag")?;
    let launcher_tag = launcher_baseline(&args.repo, &args.version, &source_tag).await?;
    let windows = windows_assets::verify(
        &args.windows_staged,
        &args.version,
        &candidate,
        args.ci_run_id,
        args.windows_cuda_staging_run_id,
        &launcher_tag,
        &args.repo,
    )?;
    let mut distributions = BTreeMap::new();
    let mut names = BTreeSet::new();
    for path in &args.abi {
        let distribution = distribution(path, &args.version, &candidate, &cuda_capability).await?;
        for asset in &distribution.assets {
            if !names.insert(asset.name.clone()) {
                return Err("duplicate declared distribution asset".into());
            }
        }
        if distributions
            .insert(distribution.key(), distribution)
            .is_some()
        {
            return Err(
                "multiple distribution archives declare the same backend, target and variant"
                    .into(),
            );
        }
    }
    // These are the Unix products selected by the installer. CPU is required on
    // each supported platform independently of its accelerated package.
    let mut required_distributions = BTreeSet::from([
        (Backend::Cpu, "x86_64-unknown-linux-gnu".into(), None),
        (Backend::Cpu, "aarch64-apple-darwin".into(), None),
        (Backend::Metal, "aarch64-apple-darwin".into(), None),
        (
            Backend::Cuda,
            "x86_64-unknown-linux-gnu".into(),
            Some(CudaVariant::Sm89),
        ),
    ]);
    if cuda_capability.sm120_asset_required {
        required_distributions.insert((
            Backend::Cuda,
            "x86_64-unknown-linux-gnu".into(),
            Some(CudaVariant::Sm120),
        ));
    }
    if distributions.keys().cloned().collect::<BTreeSet<_>>() != required_distributions {
        return Err(
            "formal distribution inventory differs from the candidate's declared CUDA assets and required CPU/Metal packages".into(),
        );
    }
    let envelopes = args
        .tasks
        .iter()
        .map(|path| read::<PreparedTasks>(path))
        .collect::<Result<Vec<_>, _>>()?;
    let tasks = combine_tasks(&plan, &schedule, envelopes)?;
    validate_tasks(
        &plan,
        &schedule,
        &tasks,
        &distributions,
        &args.version,
        sm120_runtime,
    )?;
    let mut reports = args
        .report
        .iter()
        .map(|path| read::<Value>(path))
        .collect::<Result<Vec<_>, _>>()?;
    let mut installations = args
        .installation
        .iter()
        .map(|path| read::<installation::InstallationReport>(path))
        .collect::<Result<Vec<_>, _>>()?;
    let manual = args
        .manual_local_evidence
        .as_deref()
        .map(|directory| {
            recovery::read_local(
                directory,
                args.ci_run_id,
                &candidate,
                &distributions,
                &mut reports,
                &mut installations,
            )
        })
        .transpose()?;
    let models = VerifiedModels::new(&tasks.expectations, &reports)?;
    verify_sm120_model_device(&distributions, &models, sm120_runtime)?;
    verify_installations(
        &distributions,
        &installations,
        &models,
        &args.version,
        &candidate,
        sm120_runtime,
    )?;
    let contracts: ContractReport = read(&args.contracts)?;
    verify_contract_report(&contract_groups(), &contracts)
        .map_err(|issues| format!("CPU contract evidence: {}", issues.join("; ")))?;
    let cuda_policy = plan
        .release_cuda
        .as_ref()
        .ok_or("missing frozen CUDA policy")?;
    let recovery = recovery::CiInputs {
        manual_local: manual.is_some(),
        standalone_windows: args
            .windows_cuda_staging_run_id
            .map(|run| (run, windows.cuda_candidate_tag.as_str())),
        version: &args.version,
    };
    verify_ci(
        &args.repo,
        args.ci_run_id,
        &candidate,
        windows.attempts,
        cuda_policy,
        sm120_runtime_required,
        args.sm120_runtime_source,
        recovery,
    )
    .await?;
    let ci_evidence = ci_evidence::load(
        &args.repo,
        args.ci_run_id,
        &candidate,
        &plan,
        &source_tag,
        &args.version,
        &distributions[&(Backend::Metal, "aarch64-apple-darwin".into(), None)].binary_sha256,
        &args.workspace,
        &args.contracts,
    )
    .await?;
    verify_obligations_with(&plan, &ci_evidence)?;
    // A rerun that began while artifacts were inspected must not reuse old Quality.
    let (sm120_ci, producers) = verify_ci(
        &args.repo,
        args.ci_run_id,
        &candidate,
        windows.attempts,
        cuda_policy,
        sm120_runtime_required,
        args.sm120_runtime_source,
        recovery,
    )
    .await?;
    let mut notes = fs::read_to_string(&args.notes).map_err(|e| format!("release notes: {e}"))?;
    if notes.trim().is_empty() {
        return Err("release notes are empty".into());
    }
    let sm120_runtime = sm120_runtime_coverage(
        &distributions,
        sm120_runtime,
        args.sm120_runtime_source,
        sm120_ci,
        &mut notes,
    )?;
    let recovered_delivery = if manual.is_some() || !producers.is_empty() {
        notes.push_str(&format!("\n\nThe [original delivery](https://github.com/{}/actions/runs/{}) is retained in the publication record.", args.repo, args.ci_run_id));
        if manual.is_some() {
            notes.push_str(" The SM89 artifact transfer failed before model execution. The frozen CPU and SM89 packages, model suites, and SM89 FP8 runtime checker were verified manually.");
        }
        if let Some(id) = args.windows_cuda_staging_run_id {
            notes.push_str(&format!(" Windows CUDA was packaged by the [standalone staging run](https://github.com/{}/actions/runs/{id}) for the same RC.", args.repo));
        }
        notes.push('\n');
        Some(
            serde_json::json!({"source_run_id": args.ci_run_id, "candidate_sha": candidate, "manual_local": manual, "producers": producers}),
        )
    } else {
        None
    };
    let mut assets: Vec<_> = distributions
        .into_values()
        .flat_map(|distribution| distribution.assets)
        .collect();
    for asset in windows.assets {
        if !names.insert(asset.name.clone()) {
            return Err("duplicate declared release asset".into());
        }
        assets.push(asset);
    }
    Ok(AcceptedRelease {
        version: args.version,
        candidate_sha: candidate,
        workspace,
        notes,
        assets,
        sm120_runtime,
        recovered_delivery,
    })
}

fn read<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, String> {
    serde_json::from_slice(&fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?)
        .map_err(|e| format!("parse {}: {e}", path.display()))
}
fn text(value: &Value, field: &str) -> Result<String, String> {
    value[field]
        .as_str()
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .ok_or_else(|| format!("missing metadata {field}"))
}
fn hex(value: &str, len: usize) -> bool {
    value.len() == len
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
fn file_name(value: &str) -> bool {
    !value.is_empty()
        && value != "."
        && value != ".."
        && !value.starts_with('-')
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}
fn validate_repo(repo: &str) -> Result<(), String> {
    let parts: Vec<_> = repo.split('/').collect();
    if parts.len() != 2 || parts.iter().any(|part| !file_name(part)) {
        Err("repository must be an owner/name pair".into())
    } else {
        Ok(())
    }
}

fn verify_plan_version(document: &Value, target: &str) -> Result<(), String> {
    let tag = text(&document["provenance"], "release_base_tag")?;
    let previous = tag
        .strip_prefix('v')
        .ok_or("release plan base is not a formal v-version tag")?;
    staging::validate_version_progression(previous, target)
}

fn release_plan(document: &Value) -> Result<(Plan, String, ModelTaskSchedule), String> {
    if document["schema_version"] != 2 || document["stage"] != "release" {
        return Err("release delivery requires a schema 2 release plan".into());
    }
    let plan: Plan = serde_json::from_value(document["plan"].clone())
        .map_err(|e| format!("invalid typed release plan: {e}"))?;
    if document["plan"]["release_cuda"].is_object()
        && !matches!(
            document["plan"]["release_cuda"]["cloud"].as_str(),
            Some("disabled" | "required")
        )
    {
        return Err("frozen CUDA policy must explicitly state whether cloud was enabled".into());
    }
    plan.validate_performance_deferral()?;
    plan.validate_release_policies()?;
    let candidate = text(&document["provenance"], "candidate")?;
    if !hex(&candidate, 40) || plan.stage != Stage::Release {
        return Err("release plan has invalid candidate or stage".into());
    }
    if !plan.gaps.is_empty() {
        return Err(format!(
            "release plan still has coverage gaps: {:?}",
            plan.gaps
        ));
    }
    if plan.obligations.is_empty() || plan.selected.is_empty() {
        return Err("release plan omits its required obligations/model representatives".into());
    }
    let mut profiles = BTreeSet::new();
    for selected in &plan.selected {
        if !profiles.insert(&selected.profile.id)
            || selected
                .obligations
                .iter()
                .any(|index| *index >= plan.obligations.len())
            || selected.obligations.iter().collect::<BTreeSet<_>>().len()
                != selected.obligations.len()
        {
            return Err("invalid or duplicate selected profile assignments".into());
        }
    }
    let schedule = model_task_schedule(&plan);
    let saved: ModelTaskSchedule = serde_json::from_value(document["model_tasks"].clone())
        .map_err(|_| "plan omits its typed model schedule")?;
    if saved != schedule || !schedule.unsupported_obligations.is_empty() || schedule.runs.is_empty()
    {
        return Err("plan model schedule is stale, unsupported or empty".into());
    }
    Ok((plan, candidate, schedule))
}

fn verify_performance_policy(plan: &Plan, catalog: &Value) -> Result<(), String> {
    plan.validate_performance_deferral()?;
    let Some(deferred) = &plan.deferred_performance else {
        return Ok(());
    };
    let policy: ReleasePerformancePolicy = catalog
        .get("release_performance")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|_| "invalid committed release performance policy")?
        .unwrap_or_default();
    if policy
        != (ReleasePerformancePolicy::Deferred {
            reason: deferred.reason.clone(),
        })
    {
        return Err(
            "performance deferral differs from the candidate's committed release policy".into(),
        );
    }
    Ok(())
}

async fn distribution(
    path: &Path,
    version: &str,
    candidate: &str,
    cuda_capability: &cuda_assets::CudaDeliveryCapability,
) -> Result<Distribution, String> {
    let abi: Value = read(path)?;
    let name = text(&abi, "asset_name")?;
    if !file_name(&name)
        || path.file_name().and_then(|v| v.to_str()) != Some(format!("{name}.abi.json").as_str())
    {
        return Err("--abi must name the metadata for its declared archive".into());
    }
    let directory = path.parent().ok_or("ABI path has no directory")?;
    let version_record: Value = read(&directory.join(format!("{name}.version.json")))?;
    let dependencies: Value = read(&directory.join(format!("{name}.dependency.json")))?;
    if version_record["version"] != version || version_record["release_candidate_sha"] != candidate
    {
        return Err("staged distribution version/source differs from the release plan".into());
    }
    let input = CandidateInput {
        version: version.into(),
        release_candidate_sha: candidate.into(),
        release_candidate_tag: text(&version_record, "release_candidate_tag")?,
        staging_label: text(&version_record, "staging_label")?,
        workflow_run_id: text(&version_record, "workflow_run_id")?,
        workflow_run_attempt: text(&version_record, "workflow_run_attempt")?,
    };
    let abi_input = AbiInput {
        backend: serde_json::from_value(abi["backend"].clone())
            .map_err(|_| "invalid distribution backend")?,
        target_triple: text(&abi, "target_triple")?,
        cargo_features: serde_json::from_value(abi["cargo_features"].clone())
            .map_err(|_| "missing staged cargo_features")?,
        cuda_compute_capability: abi
            .get("cuda_compute_capability")
            .map(|v| {
                v.as_str()
                    .map(str::to_string)
                    .ok_or("invalid CUDA compute capability")
            })
            .transpose()?,
        cuda_toolkit_image: abi
            .get("cuda_toolkit_image")
            .map(|v| {
                v.as_str()
                    .map(str::to_string)
                    .ok_or("invalid CUDA toolkit image")
            })
            .transpose()?,
    };
    let cuda_variant = cuda_capability.validate_asset(&name, &abi_input)?;
    let audit_name = text(&dependencies, "audit_file")?;
    if !file_name(&audit_name) {
        return Err("dependency audit must be an adjacent declared filename".into());
    }
    let audit = fs::read_to_string(directory.join(&audit_name))
        .map_err(|e| format!("read raw dependency audit: {e}"))?;
    let archive_path = directory.join(&name);
    let bytes = fs::read(&archive_path).map_err(|e| format!("read distribution archive: {e}"))?;
    if format!("{:x}", Sha256::digest(&bytes)) != text(&abi, "asset_sha256")? {
        return Err("distribution archive checksum differs from staged metadata".into());
    }
    let extracted = tokio::time::timeout(
        Duration::from_secs(120),
        Command::new("tar")
            .arg("-xOzf")
            .arg(&archive_path)
            .args(["--", "ferrum"])
            .stdin(Stdio::null())
            .kill_on_drop(true)
            .output(),
    )
    .await
    .map_err(|_| "distribution inspection timed out")?
    .map_err(|_| "cannot inspect distribution archive")?;
    if !extracted.status.success() {
        return Err("distribution archive does not contain ferrum".into());
    }
    let regenerated = staging::generate_manifests(
        &input,
        &abi_input,
        &name,
        &bytes,
        &extracted.stdout,
        &audit_name,
        &audit,
    )?;
    if regenerated.abi != abi
        || regenerated.version != version_record
        || regenerated.dependency != dependencies
    {
        return Err(
            "staged metadata does not match actual archive/binary/dependency audit inputs".into(),
        );
    }
    for (suffix, expected) in [
        (".sha256", &regenerated.asset_checksum),
        (".binary.sha256", &regenerated.binary_checksum),
    ] {
        if fs::read_to_string(directory.join(format!("{name}{suffix}")))
            .map_err(|e| e.to_string())?
            != *expected
        {
            return Err("staged checksum sidecar disagrees with actual bytes".into());
        }
    }
    let mut files = vec![name.clone()];
    for suffix in [
        ".sha256",
        ".binary.sha256",
        ".version.json",
        ".dependency.json",
        ".abi.json",
    ] {
        files.push(format!("{name}{suffix}"));
    }
    files.push(audit_name);
    let mut assets = Vec::new();
    for filename in files {
        let path = directory.join(&filename);
        let content =
            fs::read(&path).map_err(|e| format!("read accepted distribution member: {e}"))?;
        let actual = format!("{:x}", Sha256::digest(&content));
        let unchanged = if filename == name {
            actual == text(&abi, "asset_sha256")?
        } else if filename == text(&dependencies, "audit_file")? {
            content == audit.as_bytes()
        } else if filename == format!("{name}.sha256") {
            content == regenerated.asset_checksum.as_bytes()
        } else if filename == format!("{name}.binary.sha256") {
            content == regenerated.binary_checksum.as_bytes()
        } else {
            let expected = if filename.ends_with(".abi.json") {
                &abi
            } else if filename.ends_with(".version.json") {
                &version_record
            } else {
                &dependencies
            };
            serde_json::from_slice::<Value>(&content).is_ok_and(|parsed| parsed == *expected)
        };
        if !unchanged {
            return Err(
                "distribution files changed while constructing accepted asset inventory".into(),
            );
        }
        assets.push(AcceptedAsset {
            path,
            name: filename,
            sha256: actual,
        });
    }
    let backend = match abi_input.backend {
        staging::Backend::Cpu => Backend::Cpu,
        staging::Backend::Metal => Backend::Metal,
        staging::Backend::Cuda => Backend::Cuda,
    };
    Ok(Distribution {
        backend,
        cuda_variant,
        name,
        sha256: text(&abi, "asset_sha256")?,
        binary_sha256: text(&abi, "binary_sha256")?,
        target: abi_input.target_triple,
        assets,
    })
}

fn combine_tasks(
    plan: &Plan,
    schedule: &ModelTaskSchedule,
    envelopes: Vec<PreparedTasks>,
) -> Result<PreparedTasks, String> {
    if envelopes.is_empty() {
        return Err("prepared model task envelopes are required".into());
    }
    let mut expectations = Vec::new();
    for envelope in envelopes {
        if envelope.schema_version != 1
            || envelope.remaining_plan_gaps != plan.gaps
            || envelope.unsupported_obligations != schedule.unsupported_obligations
            || envelope.expectations.is_empty()
        {
            return Err("prepared tasks do not preserve the current plan/schedule/gaps".into());
        }
        expectations.extend(envelope.expectations);
    }
    Ok(PreparedTasks {
        schema_version: 1,
        expectations,
        unsupported_obligations: schedule.unsupported_obligations.clone(),
        remaining_plan_gaps: plan.gaps.clone(),
    })
}

fn validate_tasks(
    plan: &Plan,
    schedule: &ModelTaskSchedule,
    tasks: &PreparedTasks,
    distributions: &Distributions,
    version: &str,
    sm120_runtime: &Sm120RuntimePolicy,
) -> Result<(), String> {
    if tasks.schema_version != 1
        || tasks.remaining_plan_gaps != plan.gaps
        || tasks.unsupported_obligations != schedule.unsupported_obligations
    {
        return Err("prepared tasks do not preserve the current plan/schedule/gaps".into());
    }
    let mut binary_identities = BTreeSet::new();
    if distributions
        .values()
        .any(|asset| !binary_identities.insert(&asset.binary_sha256))
    {
        return Err("distinct distribution identities must not alias the same binary bytes".into());
    }
    let mut seen = BTreeSet::new();
    for expected in &tasks.expectations {
        if !seen.insert((
            expected.profile.id.as_str(),
            expected.binary_sha256.as_str(),
        )) {
            return Err("duplicate prepared model task".into());
        }
        let run = schedule
            .runs
            .iter()
            .find(|run| run.profile.id == expected.profile.id)
            .ok_or("unexpected model task")?;
        let binary = distributions
            .values()
            .find(|distribution| {
                distribution.backend == expected.profile.target.backend
                    && distribution.binary_sha256 == expected.binary_sha256
            })
            .ok_or("model task has no matching staged bytes for its backend")?;
        if binary.cuda_variant == Some(CudaVariant::Sm120) && !sm120_runtime.required() {
            return Err(
                "SM120 model tasks contradict the candidate's explicit not_run runtime policy"
                    .into(),
            );
        }
        if binary.cuda_variant == Some(CudaVariant::Sm120)
            && run.cuda_lane != Some(CudaModelLane::Local)
        {
            return Err("SM120 model evidence must cover the frozen local CUDA lane".into());
        }
        if expected.profile != run.profile
            || expected.version != version
            || expected.binary_sha256 != binary.binary_sha256
            || expected.disable_thinking != run.quick_start
            || expected.use_default_backend != run.quick_start
            || expected.runtime_capacity
                != (!run.quick_start).then_some(if run.cuda_lane == Some(CudaModelLane::Local) {
                    DEFAULT_CUDA_FUNCTIONAL_CAPACITY
                } else if run.metal_lane == Some(MetalModelLane::Local) {
                    DEFAULT_METAL_FUNCTIONAL_CAPACITY
                } else {
                    DEFAULT_FUNCTIONAL_CAPACITY
                })
            || expected.checks.iter().copied().collect::<BTreeSet<_>>()
                != run.checks.iter().copied().collect::<BTreeSet<_>>()
            || expected.checks.len() != run.checks.len()
        {
            return Err(format!(
                "model task {} differs from selected profile/checks/Quick Start/capacity/staged bytes",
                expected.profile.id
            ));
        }
    }
    for run in &schedule.runs {
        let matching: Vec<_> = tasks
            .expectations
            .iter()
            .filter(|task| task.profile.id == run.profile.id)
            .collect();
        if run.cuda_lane == Some(CudaModelLane::Local) {
            let required: BTreeSet<_> = distributions
                .values()
                .filter(|asset| {
                    asset.backend == Backend::Cuda
                        && (asset.cuda_variant != Some(CudaVariant::Sm120)
                            || sm120_runtime.required())
                })
                .map(|asset| asset.binary_sha256.as_str())
                .collect();
            let actual: BTreeSet<_> = matching
                .iter()
                .map(|task| task.binary_sha256.as_str())
                .collect();
            if required.is_empty() || actual != required {
                return Err(format!(
                    "local CUDA profile {} needs separate model tasks for every runtime-required CUDA asset",
                    run.profile.id
                ));
            }
        } else if matching.len() != 1 {
            return Err(format!(
                "model profile {} must have exactly one prepared task",
                run.profile.id
            ));
        }
    }
    Ok(())
}

struct VerifiedModels<'a> {
    tasks: &'a [ExpectedModelRun],
    reports: &'a [Value],
}
impl<'a> VerifiedModels<'a> {
    fn new(tasks: &'a [ExpectedModelRun], reports: &'a [Value]) -> Result<Self, String> {
        if tasks.is_empty() {
            return Err("model evidence requires prepared tasks".into());
        }
        // Reports can contain hundreds of MiB of original device observations.
        // Bind by prepared binary and profile without duplicating their JSON.
        let mut remaining = BTreeMap::new();
        for task in tasks {
            let key = (task.binary_sha256.as_str(), task.profile.id.as_str());
            if remaining.insert(key, task).is_some() {
                return Err(format!("duplicate prepared model task for {key:?}"));
            }
        }
        for report in reports {
            let hash = report["binary_sha256"]
                .as_str()
                .ok_or("model report omits binary identity")?;
            let profile = report["profile_id"]
                .as_str()
                .ok_or("model report omits profile identity")?;
            let task = remaining.remove(&(hash, profile)).ok_or_else(|| {
                format!("unexpected or duplicated model report for {profile} / {hash}")
            })?;
            verify_model_report(task, report).map_err(|issues| {
                format!(
                    "model evidence for {profile} / {hash}: {}",
                    issues.join("; ")
                )
            })?;
        }
        if let Some((key, _)) = remaining.first_key_value() {
            return Err(format!("missing required model report for {key:?}"));
        }
        Ok(Self { tasks, reports })
    }
}

fn verify_sm120_model_device(
    distributions: &Distributions,
    models: &VerifiedModels<'_>,
    sm120_runtime: &Sm120RuntimePolicy,
) -> Result<(), String> {
    for asset in distributions
        .values()
        .filter(|asset| asset.cuda_variant == Some(CudaVariant::Sm120))
    {
        let reports: Vec<_> = models
            .reports
            .iter()
            .filter(|report| report["binary_sha256"] == asset.binary_sha256)
            .collect();
        if !sm120_runtime.required() {
            if !reports.is_empty() {
                return Err("SM120 model reports contradict the candidate's explicit not_run runtime policy".into());
            }
            continue;
        }
        let mut observed = false;
        for report in reports {
            for case in report["cases"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|case| case["case"] == "serve-startup")
            {
                let hardware = &case["evidence"]["auto_config"]["hardware_capabilities"];
                if hardware["backend"] != "cuda" || hardware["compute_capability"] != "12.0" {
                    return Err(
                        "SM120 model startup evidence must observe CUDA compute capability 12.0"
                            .into(),
                    );
                }
                observed = true;
            }
        }
        if !observed {
            return Err("SM120 asset is missing actual model startup device evidence".into());
        }
    }
    Ok(())
}
fn verify_installations(
    distributions: &Distributions,
    installations: &[installation::InstallationReport],
    models: &VerifiedModels<'_>,
    version: &str,
    candidate: &str,
    sm120_runtime: &Sm120RuntimePolicy,
) -> Result<(), String> {
    let mut seen = BTreeSet::new();
    for report in installations {
        let backend: Backend = serde_json::from_value(Value::String(report.backend.clone()))
            .map_err(|_| "invalid installation backend")?;
        let expected = distributions
            .values()
            .find(|asset| {
                asset.backend == backend
                    && asset.target == report.target_triple
                    && asset.name == report.asset_name
            })
            .ok_or("unexpected installation report")?;
        if !seen.insert(expected.key())
            || report.version != version
            || report.candidate_sha != candidate
            || report.asset_name != expected.name
            || report.asset_sha256 != expected.sha256
            || report.binary_sha256 != expected.binary_sha256
            || report.target_triple != expected.target
        {
            return Err(
                "installation report is duplicate, stale or bound to another archive".into(),
            );
        }
        if expected.cuda_variant == Some(CudaVariant::Sm120) && !sm120_runtime.required() {
            if report.status != "not_run"
                || report.schema_version != 1
                || report.error.is_some()
                || !report.observations.is_empty()
            {
                return Err("SM120 hardware-unavailable policy requires an exact extract-only not_run report without execution claims".into());
            }
            continue;
        }
        if backend == Backend::Cuda && report.status == "not_run" {
            if expected.cuda_variant == Some(CudaVariant::Sm120) {
                return Err("SM120 installation requires actual startup of its extracted archive; extract-only is insufficient".into());
            }
            if report.schema_version != 1
                || report.error.is_some()
                || !report.observations.is_empty()
            {
                return Err(
                    "CUDA extract-only report contains contradictory execution claims".into(),
                );
            }
            let fallback = models
                .tasks
                .iter()
                .filter(|task| {
                    task.profile.target.backend == Backend::Cuda
                        && task.binary_sha256 == expected.binary_sha256
                        && task.checks.contains(&ModelCheck::Basic)
                })
                .any(|task| {
                    models.reports.iter().any(|model| {
                        model["profile_id"] == task.profile.id
                            && model["binary_sha256"] == expected.binary_sha256
                            && model["cases"].as_array().is_some_and(|cases| {
                                ["run-basic", "serve-startup"].iter().all(|name| {
                                    cases.iter().any(|case| {
                                        case["case"] == *name && case["status"] == "passed"
                                    })
                                })
                            })
                    })
                });
            if !fallback {
                return Err("CUDA extract-only inspection needs verified same-binary RunBasic and ServeStartup model evidence".into());
            }
            println!("CUDA archive inspection remains not_run; same-binary verified model RunBasic and ServeStartup provide actual startup evidence.");
        } else {
            installation::verify_runtime(report)?;
        }
    }
    if seen != distributions.keys().cloned().collect() {
        return Err("a declared distribution is missing installation evidence".into());
    }
    Ok(())
}

fn sm120_runtime_coverage(
    distributions: &Distributions,
    policy: &Sm120RuntimePolicy,
    source: Sm120RuntimeSource,
    ci_job: Option<Sm120CiObservation>,
    notes: &mut String,
) -> Result<Option<Sm120RuntimeCoverage>, String> {
    let Some(asset) = distributions
        .values()
        .find(|asset| asset.cuda_variant == Some(CudaVariant::Sm120))
    else {
        return Ok(None);
    };
    let outcome = match policy {
        Sm120RuntimePolicy::Required => {
            let ci_job =
                ci_job.ok_or("SM120 required runtime scope is missing its observed CI state")?;
            if source == Sm120RuntimeSource::Manual {
                notes.push_str(&format!("\n\nSM120 required model execution, CUDA 12.0 device evidence and extracted-archive runtime inspection were validated **manually**, using the exact release archive. CI workflow {} SM120 job status: {}; conclusion: {}. This manual evidence does not claim CI job success.\n", ci_job.workflow_run_id, ci_job.status, ci_job.conclusion.as_deref().unwrap_or("none")));
            }
            Sm120RuntimeOutcome::Passed { source, ci_job }
        }
        Sm120RuntimePolicy::NotRunHardwareUnavailable { reason } => {
            notes.push_str(&format!("\n\nSM120 model execution and extracted-archive runtime inspection: **not_run**. {reason} Package identity, ABI and extraction were checked; SM89 runtime evidence does not validate SM120.\n"));
            Sm120RuntimeOutcome::NotRun {
                reason: reason.clone(),
            }
        }
    };
    Ok(Some(Sm120RuntimeCoverage {
        asset_name: asset.name.clone(),
        asset_sha256: asset.sha256.clone(),
        binary_sha256: asset.binary_sha256.clone(),
        outcome,
    }))
}

fn validate_sm120_runtime_source(required: bool, source: Sm120RuntimeSource) -> Result<(), String> {
    if source == Sm120RuntimeSource::Manual && !required {
        return Err("manual SM120 execution requires a candidate that declares required SM120 runtime validation".into());
    }
    Ok(())
}

fn descriptors_cover(obligation: &Obligation, descriptors: &[CheckDescriptor]) -> bool {
    if obligation.checkers.is_empty() {
        return false;
    }
    let mut covered = BTreeSet::new();
    for id in &obligation.checkers {
        let Some(descriptor) = descriptors.iter().find(|descriptor| &descriptor.id == id) else {
            return false;
        };
        if descriptor.behavior != obligation.behavior
            || descriptor.layer != obligation.layer
            || descriptor.target.is_some()
        {
            return false;
        }
        covered.extend(descriptor.entrypoints.iter().copied());
    }
    obligation
        .entrypoints
        .iter()
        .all(|entry| covered.contains(entry))
}
#[cfg(test)]
fn verify_obligations(plan: &Plan) -> Result<(), String> {
    verify_obligations_with(plan, &ci_evidence::CiEvidence::default())
}
fn verify_obligations_with(plan: &Plan, evidence: &ci_evidence::CiEvidence) -> Result<(), String> {
    let contracts = contract_check_descriptors();
    let models = model_check_descriptors();
    let distribution = distribution_check_descriptors();
    for (index, obligation) in plan.obligations.iter().enumerate() {
        let covered = match obligation.layer {
            EvidenceLayer::Contract => {
                matches!(obligation.scope, ObligationScope::Global)
                    && descriptors_cover(obligation, &contracts)
            }
            EvidenceLayer::ModelRuntime => descriptors_cover(obligation, &models),
            EvidenceLayer::Compilation => {
                obligation.behavior == Behavior::WorkspaceChecks
                    && matches!(obligation.scope, ObligationScope::Global)
                    && descriptors_cover(obligation, &distribution)
            }
            EvidenceLayer::Installation => {
                obligation.behavior == Behavior::Installation
                    && matches!(obligation.scope, ObligationScope::Backend { .. })
                    && descriptors_cover(obligation, &distribution)
            }
            EvidenceLayer::BackendNumerics | EvidenceLayer::Performance => {
                evidence.covers(index, obligation)
            }
        };
        if !covered {
            return Err(format!(
                "release obligation {index} has no executed known checker for {:?}/{:?}",
                obligation.behavior, obligation.layer
            ));
        }
    }
    Ok(())
}

/// A formal Git tag can precede publication of any downloadable assets.
/// Both staging and the publication gate independently resolve the launcher.
pub(super) async fn launcher_baseline(
    repo: &str,
    target: &str,
    source_tag: &str,
) -> Result<String, String> {
    validate_repo(repo)?;
    let client = reqwest::Client::builder()
        .user_agent("ferrum-release-delivery")
        // Each inventory page embeds the assets of up to 100 releases.
        .read_timeout(Duration::from_secs(30))
        .timeout(Duration::from_secs(180))
        .build()
        .map_err(|_| "cannot construct release inventory client")?;
    let token = std::env::var("GITHUB_TOKEN").ok();
    let previous = public_version_at(
        &client,
        "https://api.github.com",
        repo,
        target,
        token.as_deref(),
    )
    .await?;
    launcher_tag(previous, source_tag)
}

fn launcher_tag(previous: Option<semver::Version>, source_tag: &str) -> Result<String, String> {
    let previous = previous.ok_or("no previous published formal release for Windows launcher")?;
    let source = source_tag
        .strip_prefix('v')
        .and_then(|v| semver::Version::parse(v).ok())
        .filter(|v| v.pre.is_empty() && v.build.is_empty() && format!("v{v}") == source_tag)
        .ok_or("invalid launcher source baseline tag")?;
    if previous > source {
        return Err("published launcher version is newer than the source baseline".into());
    }
    Ok(format!("v{previous}"))
}

/// Equality permits reconciling the current published version. Candidate/tag
/// and byte conflicts are independently rejected by the publisher on resume.
async fn public_version_at(
    client: &reqwest::Client,
    base: &str,
    repo: &str,
    target: &str,
    token: Option<&str>,
) -> Result<Option<semver::Version>, String> {
    let target_version =
        semver::Version::parse(target).map_err(|_| "invalid formal target version")?;
    if !target_version.pre.is_empty()
        || !target_version.build.is_empty()
        || target_version.to_string() != target
    {
        return Err("release target must be a canonical formal version".into());
    }
    let mut previous: Option<semver::Version> = None;
    let mut page = 1u64;
    loop {
        let mut request = client
            .get(format!(
                "{base}/repos/{repo}/releases?per_page=100&page={page}"
            ))
            .header("Accept", "application/vnd.github+json")
            .header("X-GitHub-Api-Version", "2022-11-28");
        if let Some(token) = token {
            request = request.bearer_auth(token);
        }
        let response = request
            .send()
            .await
            .map_err(|_| "published release inventory unavailable; version ordering unknown")?;
        if !response.status().is_success() {
            return Err(format!(
                "published release inventory returned HTTP {}; version ordering unknown",
                response.status()
            ));
        }
        let bytes = response.bytes().await.map_err(|err| {
            format!(
                "failed to read release inventory page {page}: {}",
                err.without_url()
            )
        })?;
        let value: Value = serde_json::from_slice(&bytes)
            .map_err(|_| "published release inventory is not valid JSON")?;
        let rows = value
            .as_array()
            .ok_or("published release inventory is not an array")?;
        for row in rows {
            let draft = row["draft"]
                .as_bool()
                .ok_or("release inventory omits draft state")?;
            let prerelease = row["prerelease"]
                .as_bool()
                .ok_or("release inventory omits prerelease state")?;
            if draft || prerelease {
                continue;
            }
            let tag = row["tag_name"]
                .as_str()
                .ok_or("release inventory omits tag name")?;
            // Native operator assets have their own non-version tags. They are
            // releases, but not a formal Ferrum version in the v{semver} scheme.
            let Some(version) = tag
                .strip_prefix('v')
                .and_then(|value| semver::Version::parse(value).ok())
            else {
                continue;
            };
            if !version.pre.is_empty() || !version.build.is_empty() || tag != format!("v{version}")
            {
                continue;
            }
            if row["published_at"]
                .as_str()
                .filter(|date| !date.is_empty())
                .is_none()
            {
                return Err("formal release inventory omits publication confirmation".into());
            }
            if version > target_version {
                return Err(format!("target release {target} is older than already published formal release {version}; refusing downgrade"));
            }
            // Reconciliation of an already published target must select the
            // same launcher as the original staging job.
            if version < target_version
                && previous.as_ref().is_none_or(|current| &version > current)
            {
                previous = Some(version);
            }
        }
        if rows.len() < 100 {
            break;
        }
        page = page
            .checked_add(1)
            .ok_or("release inventory pagination overflow")?;
    }
    Ok(previous)
}

async fn ci_get(
    client: &reqwest::Client,
    url: String,
    token: Option<&str>,
) -> Result<Value, String> {
    let mut request = client
        .get(url)
        .header("Accept", "application/vnd.github+json")
        .header("X-GitHub-Api-Version", "2022-11-28");
    if let Some(token) = token {
        request = request.bearer_auth(token);
    }
    let response = request
        .send()
        .await
        .map_err(|_| "CI query failed; status unknown")?;
    if !response.status().is_success() {
        return Err(format!(
            "CI query returned HTTP {}; status unknown",
            response.status()
        ));
    }
    response
        .json()
        .await
        .map_err(|_| "CI response was not valid JSON".into())
}
async fn verify_ci(
    repo: &str,
    run_id: u64,
    candidate: &str,
    windows_attempt: windows_assets::WindowsAttempts,
    cuda_policy: &ReleaseCudaPolicy,
    sm120_runtime_required: bool,
    sm120_runtime_source: Sm120RuntimeSource,
    recovery: recovery::CiInputs<'_>,
) -> Result<(Option<Sm120CiObservation>, Vec<Value>), String> {
    let client = reqwest::Client::builder()
        .user_agent("ferrum-release-delivery")
        .timeout(Duration::from_secs(30))
        .build()
        .map_err(|_| "cannot construct CI client")?;
    let token = std::env::var("GITHUB_TOKEN").ok();
    ci_at_with_windows(
        &client,
        "https://api.github.com",
        repo,
        run_id,
        candidate,
        token.as_deref(),
        Some(windows_attempt),
        Some(cuda_policy),
        sm120_runtime_required,
        sm120_runtime_source,
        recovery,
    )
    .await
}
#[cfg(test)]
async fn ci_at(
    client: &reqwest::Client,
    base: &str,
    repo: &str,
    run_id: u64,
    candidate: &str,
    token: Option<&str>,
) -> Result<(), String> {
    ci_at_with_windows(
        client,
        base,
        repo,
        run_id,
        candidate,
        token,
        None,
        None,
        false,
        Sm120RuntimeSource::Ci,
        recovery::CiInputs::default(),
    )
    .await
    .map(|_| ())
}
async fn ci_at_with_windows(
    client: &reqwest::Client,
    base: &str,
    repo: &str,
    run_id: u64,
    candidate: &str,
    token: Option<&str>,
    windows_attempt: Option<windows_assets::WindowsAttempts>,
    cuda_policy: Option<&ReleaseCudaPolicy>,
    sm120_runtime_required: bool,
    sm120_runtime_source: Sm120RuntimeSource,
    recovery: recovery::CiInputs<'_>,
) -> Result<(Option<Sm120CiObservation>, Vec<Value>), String> {
    validate_sm120_runtime_source(sm120_runtime_required, sm120_runtime_source)?;
    if run_id == 0 {
        return Err("CI run id must be explicit and nonzero".into());
    }
    let run = ci_get(
        client,
        format!("{base}/repos/{repo}/actions/runs/{run_id}"),
        token,
    )
    .await?;
    if run["id"].as_u64() != Some(run_id)
        || run["head_sha"].as_str() != Some(candidate)
        || run["repository"]["full_name"]
            .as_str()
            .is_none_or(|name| !name.eq_ignore_ascii_case(repo))
        || !matches!(run["event"].as_str(), Some("push" | "workflow_dispatch"))
        || run["path"].as_str().and_then(|path| path.split('@').next())
            != Some(".github/workflows/release-delivery.yml")
    {
        return Err("CI run does not belong to this candidate/repository/release workflow".into());
    }
    if (recovery.manual_local || recovery.standalone_windows.is_some())
        && (run["status"] != "completed"
            || run["head_branch"] != "main"
            || run["head_repository"]["id"].as_u64().is_none()
            || run["head_repository"]["id"] != run["repository"]["id"])
    {
        return Err("recovery requires a completed original delivery from the same repository's main branch".into());
    }
    let attempt = run["run_attempt"]
        .as_u64()
        .filter(|attempt| *attempt > 0)
        .ok_or("CI run omits its current attempt")?;
    // GitHub documents filter=all as including previous executions. Select
    // the latest occurrence of this specific job: a publish-only retry need
    // not rerun Quality, but a newer pending/failed Quality replaces old success.
    // https://docs.github.com/en/rest/actions/workflow-jobs#list-jobs-for-a-workflow-run
    let mut page = 1;
    let mut occurrences = BTreeMap::new();
    let mut windows_occurrences = BTreeMap::new();
    let mut windows_cpu_occurrences = BTreeMap::new();
    let mut local_cuda_occurrences = BTreeMap::new();
    let mut sm120_cuda_occurrences = BTreeMap::new();
    let mut cloud_cuda_occurrences = BTreeMap::new();
    let mut cpu_model_occurrences = BTreeMap::new();
    let mut recovered = Vec::new();
    let mut ids = BTreeSet::new();
    let mut total = None;
    loop {
        let value = ci_get(client, format!("{base}/repos/{repo}/actions/runs/{run_id}/jobs?filter=all&per_page=100&page={page}"), token).await?;
        let jobs = value["jobs"].as_array().ok_or("CI response omits jobs")?;
        let count = value["total_count"]
            .as_u64()
            .ok_or("CI response omits total job count")?;
        if total.is_some_and(|previous| previous != count) {
            return Err("CI job inventory changed while reading it; retry reconciliation".into());
        }
        total = Some(count);
        for job in jobs {
            let id = job["id"]
                .as_u64()
                .filter(|id| *id > 0)
                .ok_or("CI job has no identity")?;
            if !ids.insert(id) {
                return Err("CI response repeats a job across pages".into());
            }
            let windows_job = job["name"] == "stage-cuda / Stage Windows x86_64 CUDA sm89"
                || (recovery.standalone_windows.is_some() && job["name"] == "stage-cuda");
            let windows_cpu_job = job["name"] == "stage-cpu-windows / Stage Windows x86_64 CPU";
            let cpu_models = recovery.manual_local && job["name"] == "CPU release models";
            let local_cuda_job = job["name"] == "cuda-models";
            let sm120_cuda_job = job["name"] == "cuda-models-sm120";
            let cloud_cuda_job = job["name"] == "cuda-models-cloud";
            if !cpu_models
                && job["name"] != "Quality / CI required"
                && !(windows_attempt.is_some() && (windows_job || windows_cpu_job))
                && !(cuda_policy.is_some()
                    && (local_cuda_job
                        || (sm120_runtime_required && sm120_cuda_job)
                        || cloud_cuda_job))
            {
                continue;
            }
            let job_attempt = job["run_attempt"]
                .as_u64()
                .filter(|value| *value > 0 && *value <= attempt)
                .ok_or("Quality job omits its actual attempt or the CI run changed")?;
            if job["run_id"].as_u64() != Some(run_id) || job["head_sha"].as_str() != Some(candidate)
            {
                return Err("Quality job belongs to another run or candidate".into());
            }
            let selected = if cpu_models {
                &mut cpu_model_occurrences
            } else if sm120_cuda_job {
                &mut sm120_cuda_occurrences
            } else if local_cuda_job {
                &mut local_cuda_occurrences
            } else if cloud_cuda_job {
                &mut cloud_cuda_occurrences
            } else if windows_cpu_job {
                &mut windows_cpu_occurrences
            } else if windows_job {
                &mut windows_occurrences
            } else {
                &mut occurrences
            };
            if selected.insert(job_attempt, job.clone()).is_some() {
                return Err("Quality job is ambiguous within one execution attempt".into());
            }
        }
        if jobs.len() < 100 {
            break;
        }
        page += 1;
    }
    if total != Some(ids.len() as u64) {
        return Err("CI returned an incomplete job inventory".into());
    }
    if let Some(policy) = cuda_policy {
        if sm120_runtime_required && sm120_runtime_source == Sm120RuntimeSource::Ci {
            cuda_gate::verify_sm120_job(&sm120_cuda_occurrences)?;
        }
        if recovery.manual_local {
            recovered.push(recovery::verify_transport(
                &local_cuda_occurrences,
                &cpu_model_occurrences,
            )?);
            cuda_gate::verify_cloud_job(policy, &run["event"], &cloud_cuda_occurrences)?;
        } else {
            cuda_gate::verify_jobs(
                policy,
                &run["event"],
                &local_cuda_occurrences,
                &cloud_cuda_occurrences,
            )?;
        }
    }
    if let Some(expected) = windows_attempt {
        if let Some((id, tag)) = recovery.standalone_windows {
            if windows_occurrences.is_empty()
                || windows_occurrences
                    .values()
                    .any(|job| job["status"] != "completed" || job["conclusion"] != "skipped")
            {
                return Err("standalone Windows staging requires the original staging job to have been skipped".into());
            }
            recovered.push(
                recovery::verify_windows(
                    client,
                    base,
                    repo,
                    &run,
                    id,
                    tag,
                    recovery.version,
                    expected.cuda,
                    token,
                )
                .await?,
            );
        } else {
            ci_evidence::verify_staging_job(
                &run,
                expected.cuda,
                "stage-cuda / Stage Windows x86_64 CUDA sm89",
                &windows_occurrences,
            )?;
        }
        ci_evidence::verify_staging_job(
            &run,
            expected.cpu,
            "stage-cpu-windows / Stage Windows x86_64 CPU",
            &windows_cpu_occurrences,
        )?;
    }
    let (job_attempt, required) = occurrences
        .last_key_value()
        .ok_or("release CI has not completed its required quality job")?;
    if required["status"] != "completed" || required["conclusion"] != "success" {
        return Err(
            "latest Quality / CI required did not complete successfully for this candidate".into(),
        );
    }
    println!(
        "Verified Quality / CI required job {} from attempt {} of run {} (current run attempt {}).",
        required["id"], job_attempt, run_id, attempt
    );
    if sm120_runtime_required {
        let latest = sm120_cuda_occurrences.last_key_value();
        let (job_id, run_attempt, status, conclusion, failed_steps) = match latest {
            Some((attempt, job)) => (
                job["id"].as_u64(),
                Some(*attempt),
                job["status"]
                    .as_str()
                    .filter(|value| !value.is_empty())
                    .ok_or("SM120 CI job omits actual status")?
                    .to_owned(),
                job["conclusion"].as_str().map(str::to_owned),
                job["steps"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter(|step| step["conclusion"] == "failure")
                    .filter_map(|step| step["name"].as_str().map(str::to_owned))
                    .collect(),
            ),
            None => (None, None, "not_observed".into(), None, Vec::new()),
        };
        Ok((
            Some(Sm120CiObservation {
                workflow_run_id: run_id,
                job_id,
                run_attempt,
                status,
                conclusion,
                failed_steps,
            }),
            recovered,
        ))
    } else {
        Ok((None, recovered))
    }
}

#[cfg(test)]
#[path = "gate_tests.rs"]
mod tests;
