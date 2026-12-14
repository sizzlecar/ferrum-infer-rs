# Release candidate preparation

The Rust `release_candidate` example prepares coordinated workspace versions and
produces build-time metadata for staged assets. The staging workflows consume a
formal target version instead of embedding one release number in their build
logic. They upload candidate artifacts with read-only repository permissions.

This is one part of the [release regression policy](release-regression-policy.zh.md).
It does **not** automatically run the complete release regression plan, authorize
promotion, publish crates, create GitHub releases, or update Homebrew.

## Prepare a version PR

Use a dedicated checkout with no concurrent editor of its manifests or lockfile.
The example below uses `0.8.8` as an illustrative next version; choose the actual
release version before running it.

```sh
cargo run --locked -p ferrum-bench-core --example release_candidate -- \
  prepare --workspace . --version 0.8.8 --dry-run

cargo run --locked -p ferrum-bench-core --example release_candidate -- \
  prepare --workspace . --version 0.8.8
```

`prepare` discovers actual workspace members through Cargo metadata and builds a
text edit plan for:

- `workspace.package.version` and coordinated explicit member versions;
- internal path dependency versions, including renamed, inherited, build, dev,
  and target-specific dependencies;
- source-less workspace package records and local version-qualified references
  in `Cargo.lock`.

Inherited member versions remain inherited. TOML comments, unrelated dependencies
and historical text remain intact. A registry package with the same name is not
an internal path dependency. The target must be an increasing formal semantic
version without prerelease or build metadata. Supported internal constraints are
complete versions with optional `^`, `~`, or `=`; complex constraints, inconsistent
current versions and ambiguous lock references fail with an explicit error.

`--dry-run` prints the proposed changed file list without applying the edits.
It does not perform the post-edit dependency resolution. An actual application
runs full `cargo metadata --locked` afterward and checks every workspace member's
version; Cargo may need registry access for that resolution.

Review the resulting diff, run the applicable repository checks, and submit and
merge a separate version PR. The tool does not commit or create a PR. Once the
candidate source is fixed, create its annotated RC tag and dispatch staging with
the matching inputs. The binary and crate version is the formal version, such as
`0.8.8`; `v0.8.8-rc.1` identifies the candidate, not a prerelease Cargo version.

### Failure and rollback

Each file is replaced atomically. On an ordinary write or post-edit validation
error, `prepare` attempts to restore files written by that invocation. If a file
has changed again, it preserves that concurrent edit and reports the rollback
failure instead of overwriting it.

This is not a transaction across the filesystem. Process termination, a machine
crash, disk failure, or rollback failure can leave a partially updated checkout.
Inspect the reported paths and Git diff before continuing; preserve unrelated
work. There is no persistent recovery journal or automatic recovery after a
killed process. Use an isolated preparation checkout to keep this boundary small.

## Verify and stage a candidate

[CPU/Metal staging](../.github/workflows/release.yml),
[CUDA staging](../.github/workflows/release-cuda.yml), and
[Windows staging](../.github/workflows/release-windows.yml) require:

| Input | Meaning |
| --- | --- |
| `version` | Formal workspace and binary version |
| `release_candidate_sha` | Full lowercase commit object ID |
| `release_candidate_tag` | Annotated `vVERSION-rc.N` tag, with positive `N` |
| `staging_label` | Artifact label using letters, digits, `.`, `_` or `-` |
| `publish_release` | Must be `false`; staging cannot turn into publication |

The workflows check inputs before setup and check that the annotated tag peels
to the checked-out commit. The Rust verification step checks the candidate input
relationship and the versions of **all** Cargo workspace members:

```sh
cargo run --locked -p ferrum-bench-core --example release_candidate -- \
  verify --workspace . --version 0.8.8 \
  --candidate-sha <full-commit-id> --candidate-tag v0.8.8-rc.1 \
  --staging-label v0.8.8-rc.1
```

Replace `<full-commit-id>` with the real object ID. The standalone `verify`
command does not inspect Git tag provenance itself; the workflows perform that
separate check. Neither version consistency nor source identity establishes
model correctness.

## Generate adjacent asset metadata

`manifest` reads an existing archive, an existing binary, and raw dependency
inspection output. For example, after packaging a Linux CPU binary:

```sh
cargo run --locked -p ferrum-bench-core --example release_candidate -- \
  manifest --version 0.8.8 \
  --candidate-sha <full-commit-id> --candidate-tag v0.8.8-rc.1 \
  --staging-label v0.8.8-rc.1 \
  --backend cpu --target-triple x86_64-unknown-linux-gnu \
  --asset ferrum-linux-x86_64.tar.gz --binary target/release/ferrum \
  --dependencies ferrum-linux-x86_64.dependencies.txt --output-dir .
```

For Metal, supply `--backend metal`, a Darwin target and `--cargo-features metal`.
For CUDA, supply `--backend cuda`, its Linux target, actual cargo features,
`--cuda-compute-capability` and `--cuda-toolkit-image`. The workflow passes its
actual build settings. `--workflow-run-id` and `--workflow-run-attempt` record the
GitHub run when supplied; local invocations default to `local` and `1`.

The tool creates `.sha256`, `.binary.sha256`, `.version.json`, `.dependency.json`
and `.abi.json` records inside the chosen output directory. That directory must
already exist. Existing records are not overwritten. An ordinary output error
removes only newly reserved records from that invocation; a killed process can
leave partial records, so inspect them or use a fresh output directory.

The dependency audit parses raw Linux `ldd` or Darwin `otool -L` output, with an
optional `file` description. Empty or malformed audits, forbidden Python/Torch/
vLLM dynamic linkage, and unresolved build-host dependencies fail. CUDA's missing
`libcuda.so.1` is explicitly recorded as deferred to an actual runtime host;
this is not a successful CUDA execution check.

The supplied archive and binary are hashed independently. This command does not
verify that the archive contains that same binary, run the binary, or establish
its model behavior. Final asset acceptance must verify the extracted bytes and
execute the required checks using those bytes.

## What the workflow tests establish

Rust tests parse the real staging workflows and check effective workflow and job
permissions, including attempts to elevate package, repository or OIDC access.
They reject forwarded or inherited secrets and publication secret expressions;
the automatic read-only GitHub token remains usable. Negative YAML fixtures
exercise these failures rather than counting build commands.

The tests also execute each job's actual first input guard, using the workflow's
real environment bindings. They cover valid inputs, mismatched versions/tags,
publication requests and injection strings. These checks establish the tested
input and declared credential boundaries. They are not a general proof that any
future shell script or third-party action can never publish.

## Publish a formal release

Start [Prepare formal release](../.github/workflows/prepare-release.yml) on `main`
with a higher formal version. It opens a version PR and enables merge after CI.
Merging starts [release delivery](../.github/workflows/release-delivery.yml):
candidate builds, selected model checks, Cargo/GitHub/Homebrew publication and
actual public installation checks. Require the final `complete` job to succeed.

CPU, Metal, Linux CUDA and Windows staging run independently. CPU and Metal
model checks use their existing native hosts; CUDA model checks use the bounded
lease below. Each backend prepares its selected tasks after its own artifacts
and quality checks are ready, without waiting for Windows packaging. Linux
delivery tools are built once and shared by artifact ID; Metal consumes its
staged native tools. Publication still requires every staging job, the complete
unfiltered task plan, and all selected model reports.

Model jobs print profile counts and case start/completion events. A 30-second
heartbeat indicates the controller is still waiting; it does not imply a passed
check. Full diagnostics remain in evidence artifacts, and deadlines and process
cleanup still apply. CPU is compatibility-only: pinned 0.8B SafeTensors and GGUF
each load and execute basic CLI/server requests, without the full model-semantic
matrix. Requests allow 120 seconds, each task 600 seconds including downloads,
and the job 30 minutes including preparation and evidence upload. These are
failure ceilings, not expected durations; every selected check must still pass.
The frozen plan and public notes disclose omitted CPU model semantics in
`cpu_compatibility_not_run`, never as passed. CPU compilation, protocol, numerical,
safety and installation contracts remain required. After publication, all three
public installer jobs also execute real basic `run`/`serve` before delivery is complete.

Windows native object caching is separate from Rust dependency/build caching.
Source builds publish new objects only after checking the archive and the
toolchain again. The object cache key changed because an older build could
write an entry before failing those checks. Expect one cold build per input
on each platform. Existing cache files can stay in place.
Successful native builds save their cache before application compilation, and
the job summary records actual object hits, compiled units and build time per
operator. Compiler and dependency validation still decide whether an object can
be reused. Windows CPU and CUDA packages are built independently by
[Windows staging](../.github/workflows/release-windows.yml). CUDA uses the dedicated
Windows runner with preinstalled MSVC, CUDA and Inno Setup; Cargo outputs and
native objects persist there. CPU uses a separate hosted Windows runner, so its
package/startup checks do not wait for CUDA compilation or require a GPU driver.
Both packages reuse the same released launcher. The publisher checks each
backend's actual successful staging attempt independently, including retries.
Packaging helpers use debug builds without debug information; distributed Ferrum
executables retain the release profile.

Before backend compilation, Windows staging runs the actual installer wrapper
with Inno Setup for both `cpu` and `cuda` inputs. Installer identifiers and
filenames use `cpu` and `cuda-sm89`, respectively. This Rust integration test
compiles small packaging fixtures and verifies the generated installers and
receipts; it never installs or executes the fixture payloads. The test is ignored
in ordinary workspace runs because it requires Windows, PowerShell 7 and the
pinned compiler, but staging explicitly executes it with `ISCC` and a fresh
`FERRUM_INNO_EVIDENCE_DIR`. Its logs are included in Windows staging evidence.

The native runner label is `ferrum-windows-native`. Configure its service with
`FERRUM_WINDOWS_VS_ROOT`, `FERRUM_WINDOWS_CUDA_ROOT`,
`FERRUM_WINDOWS_INNO_ROOT`, and `FERRUM_WINDOWS_OBJECT_CACHE`, plus persistent
Cargo/Rustup homes, PowerShell 7 and Git for Windows (including Git Bash) on
the service PATH. MinGit alone does not provide Bash; the Windows WSL launcher
is not a substitute for Git Bash in composite Actions. The service account
needs access to these tool directories. CUDA 12.4.1 and Inno 6.7.3 remain
required; runtime/license hashes and compiler provenance are still verified.
Trusted Windows CI jobs use this runner; fork PRs use hosted runners. These
changes remove repeated setup and serialization; no measured cold-build speedup
is claimed yet.

Configure these repository Actions secrets before starting:

- `RELEASE_GITHUB_TOKEN`: repository/workflow and tap write access; must trigger PR CI.
- `CARGO_TOKEN`: crates.io publishing credential.
- `VAST_API_KEY`: needed only for opted-in cloud GPU rental and cleanup.

Use **Re-run failed jobs** to keep successful platform builds and model results.
A failed Windows CUDA staging job does not invalidate Windows CPU or Metal
artifacts; each package is bound to its own successful execution. Avoid
**Re-run all jobs** for an isolated failure.

PR quality checks also distinguish compilation from device execution. The
planner reads the complete diff, including removed paths and both sides of
renames. Documentation changes require documentation checks. Isolated Metal or
CUDA modules select that backend; CPU vNext changes retain CPU checks and the
GPU feature compilations that include CPU code, without running unrelated GPU
arithmetic. The macOS job runs CPU and OS contracts without Metal test features
when Metal execution is unaffected. CPU reference operators, shared interfaces, dependency changes and
unknown paths retain broader coverage. Windows installer changes select their
platform contracts without requiring GPU numerical tests.

For a follow-up PR commit, an individual successful check can be reused only
when its recorded checkout revision and the new complete diff establish that
its input scope is unchanged. The summary links the actual source job. Jobs are
ordered by their own completion time, so retrying Windows cannot make an old
CUDA success override a newer CUDA failure. Failed, cancelled or pending checks
are not reusable. A missing or expired origin artifact requires a new execution;
the first run of this planner therefore establishes its initial evidence.
The final required check verifies the reused outcomes again in case a source
job was rerun after planning. Manual and formal-release quality runs require
fresh checks; PR reuse does not certify newly built release binaries.

After a publication or installation failure, keep the original run and its
evidence artifacts;
missing or failed evidence blocks publication. Do not restart the whole workflow
solely to retry an upload.

### Recover a local model run after an artifact download fails

When the SM89 job fails during the artifact download and its CPU successor is
skipped, the release operator can transfer the frozen inputs over another
connection. Verify the GitHub artifact ID, source run, candidate SHA and ZIP
SHA-256 for each input. Use the original release plan, controller, model runner
and staged packages. Run the SM89 model tasks and FP8 numerical and retirement
test on the required GPU, and the CPU compatibility tasks on Linux x86_64.
Use the install inspection and model commands from the [delivery workflow](../.github/workflows/release-delivery.yml).

On a host with a working GitHub connection, list the original run's artifacts
and select the exact ID and name from the producer. Use the full candidate SHA
from the original release run. The following example retrieves the plan.

```sh
gh api --paginate "repos/sizzlecar/ferrum-infer-rs/actions/runs/$RUN_ID/artifacts?per_page=100" \
  --jq '.artifacts[] | [.id, .name, .digest, .expired] | @tsv'
GITHUB_TOKEN="$(gh auth token)" cargo run --locked -p ferrum-devtools --bin release_delivery -- \
  fetch-artifact --run-id "$RUN_ID" --candidate-sha "$CANDIDATE_SHA" \
  --artifact-id "$PLAN_ID" --name release-plan \
  --cache-dir "$HOME/.cache/ferrum/release-artifacts" --output "$OUT/plan.zip"
```

Use a new output path and check the exit status and receipt before using it.
The command checks live metadata, including the source repository,
expiration, run, commit, name and ID, before looking up the ZIP by SHA-256.
The metadata request has its own 30-second timeout. The receipt's elapsed
time and `--timeout-secs` cover the subsequent cache lookup and transfer.
The receipt records cache use and a fresh digest of the copied bytes. A miss
performs one download. Only the GitHub API receives the Actions read token.
Transfer just the ZIP and receipt to the test host, verify the ZIP digest
again there and extract into a fresh directory. These checks establish file
identity. The actual model checks and release gate below are still required.

Keep both installation receipts, the full `model-cuda/` and `model-cpu/`
directories, and `sm89-fp8-runtime.log` at the root of a tar.gz. Alongside them,
write `manifest.json` with `schema_version` set to 1, the original
`source_run_id` and `candidate_sha`. Its `fp8` object records the executed
`test_name`, staged `checker_sha256`, original `log_sha256` and actual
`exit_code`. Upload the archive as a release asset in the same repository.

If the Windows CUDA build was skipped, dispatch the [Windows staging workflow](../.github/workflows/release-windows.yml)
on the original annotated RC tag. Supply the frozen candidate SHA, version and
stable launcher inputs, select `backend=cuda`, and use
`staging_label=recovery-<source_run_id>` and `publish_release=false`.
Record the resulting staging run ID.

Dispatch [release resume](../.github/workflows/release-resume.yml) against
`main` with the original `source_run_id`, the manual archive's
`manual_local_evidence=<asset-id>:<sha256>`, and the
`windows_cuda_staging_run_id` when applicable. Supply the original SM120
evidence inputs separately if the candidate requires them. The controller
checks the original jobs, staged bytes, hardware observation, frozen task
results, and the actual Windows producer before publication. Public installer
verification follows publication.

Homebrew installation and startup probes run on the two self-hosted runners.
Each sends its own base64-encoded JSON receipt as a job output. The hosted
`complete` job restores the original bytes and uploads the Metal and CUDA
artifacts. A successful installation requires both receipts for the requested
version. An upload failure leaves the installation results visible separately.

Release delivery always runs the local CUDA lane on the existing RTX 4050
(`ferrum-cuda`, `cuda-sm89`). Windows native staging, device CI and WSL model
execution share a queued physical-host concurrency group so they do not compete
for Panda's RAM/GPU. The small CPU compatibility smoke follows the local CUDA job.

The default local representatives are pinned Qwen3.5-4B Q4_K_M GGUF,
Qwen3.5-0.8B SafeTensors and Llama-3.2-1B-Instruct SafeTensors. Non-Quick-Start
functional tasks (the 0.8B and 1B profiles) use context 2048, one sequence, up to
512 output tokens and an explicit 4 GiB runtime memory budget. The 4B Q4 profile
is the CUDA Quick Start: its combined basic/state/protocol task retains product
capacity defaults rather than repeating a second, capacity-overridden model task.
This is a test configuration, not measured performance or a promise that every
selected semantic check has already passed on 6 GiB hardware.

`workflow_dispatch.run_cloud_cuda` defaults to **false**; pushes also disable
cloud execution. No rental occurs and no cloud secret is needed on this path.
The plan discloses extended large-model coverage as `extended_not_run`, never
as passed. Local model failures block publication and never trigger a rental.
Device numerical and safety obligations remain required across the full declared
target inventory; small dense models do not certify large-model, MoE or other
precision end-to-end behavior or capacity.

To request extended large-model acceptance, manually enable `run_cloud_cuda`.
Both local and cloud lanes must then succeed; cloud failures, cancellation or
cleanup errors block publication. Only with that opt-in may `reuse_cuda_run_id`
reverify a previous cloud lane's binary, runner and task identities to avoid a
new lease. Reuse never substitutes for the mandatory local lane.

During development, use existing hosts for affected checks. Freeze the release
source, version, binaries and model tasks before release acceptance; publish the
accepted binaries without rebuilding them. Development or old-candidate capacity
preflights do not certify a different release binary.

Opt-in rental limits: one 48 GB sm89 GPU, 300 GiB disk, $0.75/hour maximum,
$0.004 per transfer GB, three hours per lease, 15 minutes to bootstrap and one
hour per model task. Storage and transfer still contribute to the bill.
[Expired-lease cleanup](../.github/workflows/release-cloud-reaper.yml) is scheduled,
but delays or provider failures prevent a hard billing cap. Check cleanup results
and the Vast account after a failed run.
