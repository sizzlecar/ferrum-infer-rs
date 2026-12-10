//! Delivery wiring for a second CUDA architecture. Runtime evidence remains
//! independent even when both archives implement the same model profile IDs.
#[cfg(unix)]
use super::key;
use super::Value;
use std::{fs, path::Path};

fn workflow(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../.github/workflows")
        .join(name);
    serde_yaml::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

fn steps(job: &Value) -> &[Value] {
    job["steps"].as_sequence().expect("job steps")
}

fn script<'a>(job: &'a Value, command: &str) -> &'a str {
    steps(job)
        .iter()
        .filter_map(|step| step["run"].as_str())
        .find(|script| script.contains(command))
        .unwrap_or_else(|| panic!("missing workflow command: {command}"))
}

fn needs(job: &Value, dependency: &str) -> bool {
    job["needs"].as_sequence().is_some_and(|values| {
        values
            .iter()
            .any(|value| value.as_str() == Some(dependency))
    })
}

fn downloads(job: &Value, reference: &str) -> bool {
    steps(job).iter().any(|step| {
        step["uses"]
            .as_str()
            .is_some_and(|action| action.starts_with("actions/download-artifact@"))
            && step["with"]["artifact-ids"]
                .as_str()
                .is_some_and(|ids| ids.contains(reference))
    })
}

#[cfg(unix)]
#[test]
fn native_archive_guard_rejects_unbound_digest_and_wrong_source() {
    use std::process::Command;
    let staging = workflow("release-cuda.yml");
    let job = &staging["jobs"]["linux-x86_64-cuda-sm120"];
    let guard = script(job, "SM120 native archive SHA256 has not been bound");
    let url = job["env"]["NATIVE_OPERATOR_SET_ARCHIVE_URL"]
        .as_str()
        .unwrap();
    // Only execute the committed input validation, never its download/build.
    let run = |url: &str, digest: &str| {
        Command::new("bash")
            .args(["--noprofile", "--norc", "-e", "-o", "pipefail", "-c", guard])
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .env("NATIVE_OPERATOR_SET_ARCHIVE_URL", url)
            .env("NATIVE_OPERATOR_SET_ARCHIVE_SHA256", digest)
            .output()
            .unwrap()
            .status
            .success()
    };
    assert!(run(url, &"a".repeat(64)));
    for digest in ["", "PENDING_REAL_ARCHIVE_SHA256", "not-hex"] {
        assert!(!run(url, digest));
    }
    assert!(!run(
        "https://example.invalid/other-native.tar.zst",
        &"a".repeat(64)
    ));
    assert!(!run(url, &"a".repeat(63)));
}

#[test]
fn cuda_staging_keeps_architecture_inputs_and_package_metadata_separate() {
    let staging = workflow("release-cuda.yml");
    let old = &staging["jobs"]["linux-x86_64-cuda-sm89"];
    let production = &staging["jobs"]["linux-x86_64-cuda-sm120"];
    for job in [old, production] {
        assert_cuda_production_features(job);
    }
    assert_ne!(old["container"]["image"], production["container"]["image"]);
    // Source plans may share a complete reference baseline. The destination
    // architecture is explicit, and every linked native archive is rebuilt.
    let rebuild = script(old, "release_cuda_native build --architecture sm89");
    assert!(rebuild.contains("--reference-architecture sm120"));
    let image = production["container"]["image"].as_str().unwrap();
    let (_, digest) = image.split_once("@sha256:").expect("pinned build image");
    assert!(digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit()));
    let package = script(production, "release_candidate manifest");
    assert!(
        package.contains(image),
        "ABI must record the actual build image"
    );
    assert!(package.contains("--cargo-features cuda,cuda-production,cuda-cutlass-fp8"));
    assert!(package.contains("--cuda-compute-capability \"$CUDA_COMPUTE_CAP\""));
    assert!(package.contains("${NATIVE_OPERATOR_SET_ARCHIVE_SHA256}"));
    // The automatic installer owns a strict archive member allowlist. Changing
    // the native build input does not add a runtime lock file to the product.
    let archive_members = |job: &Value| {
        script(job, "release_candidate manifest")
            .lines()
            .find_map(|line| line.trim().strip_prefix("tar -C dist -czf \"$asset\" "))
            .unwrap()
            .to_owned()
    };
    assert_eq!(archive_members(production), archive_members(old));
    let materialize = script(production, "zstd --decompress");
    assert!(materialize.contains("lock=\"$root/native-operator-set.lock.json\""));
    let check = materialize.find("sha256sum --check --strict").unwrap();
    let extract = materialize.find("zstd --decompress").unwrap();
    assert!(
        check < extract,
        "unverified native bytes must not be extracted"
    );
    assert!(staging["jobs"]["windows-x86_64-cuda-sm89"]["uses"].is_string());
}

// Resolve the actual CLI feature graph: a release may spell the production
// bundle explicitly or expand it, but must not omit its quantized operators.
fn assert_cuda_production_features(job: &Value) {
    use std::collections::BTreeSet;
    let manifest =
        fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../ferrum-cli/Cargo.toml"))
            .unwrap()
            .parse::<toml_edit::DocumentMut>()
            .unwrap();
    let expand = |roots: Vec<String>| {
        let mut pending = roots;
        let mut found = BTreeSet::new();
        while let Some(feature) = pending.pop() {
            if !found.insert(feature.clone()) {
                continue;
            }
            if let Some(children) = manifest["features"]
                .get(&feature)
                .and_then(toml_edit::Item::as_array)
            {
                pending.extend(children.iter().map(|v| v.as_str().unwrap().to_owned()));
            }
        }
        found
    };
    let argument = |text: &str, flag: &str| -> Vec<String> {
        let mut words = text.split_whitespace();
        words.find(|word| *word == flag).expect("feature argument");
        words
            .next()
            .unwrap()
            .split(',')
            .map(str::to_owned)
            .collect()
    };
    let build = argument(
        script(job, "cargo build --release --locked -p ferrum-cli"),
        "--features",
    );
    let package = argument(
        script(job, "release_candidate manifest"),
        "--cargo-features",
    );
    assert_eq!(expand(build.clone()), expand(package));
    let mut required = expand(vec!["cuda".into(), "cuda-production".into()]);
    required.remove("cuda-production");
    assert!(
        required.is_subset(&expand(build)),
        "CUDA releases must include the production operator feature closure"
    );
}

#[test]
fn sm120_rebuilds_verified_production_sources_with_fp8_before_linking() {
    let staging = workflow("release-cuda.yml");
    let job = &staging["jobs"]["linux-x86_64-cuda-sm120"];
    let prepare = script(job, "lock-source-dependencies");
    assert!(prepare.contains("release_cuda_native reference"));
    assert!(prepare.contains("cutlass_fp8_catalog_declaration"));
    assert!(prepare.contains("\"$work/base-catalog.json\""));
    assert!(
        prepare.find("$CUTLASS_ARCHIVE_SHA256").unwrap()
            < prepare.find("tar -xzf \"$work/cutlass.tar.gz\"").unwrap()
    );
    assert!(prepare.contains("--source-root \"$work/fp8-source\" --depfile \"$work/fp8.d\""));
    let native = script(job, "release_cuda_native build");
    assert!(native.contains("--reference-lock \"$SM120_REFERENCE_LOCK\""));
    assert!(native.contains("--object-cache \"$RUNNER_TEMP/sm120-native-object-cache\""));
    assert!(
        native.find("release_cuda_native verify").unwrap()
            < native.find("FERRUM_NATIVE_OPERATOR_SET_LOCK=").unwrap()
    );
    let position = |needle: &str| {
        steps(job)
            .iter()
            .position(|step| step["run"].as_str().is_some_and(|run| run.contains(needle)))
            .unwrap()
    };
    assert!(
        position("release_cuda_native build")
            < position("cargo build --release --locked -p ferrum-cli")
    );
    // The old archive is provenance, never the feature-expanded link input.
    assert!(!script(job, "zstd --decompress").contains("FERRUM_NATIVE_OPERATOR_SET_LOCK="));
    assert!(
        script(job, "release_candidate manifest").contains("Native production source baseline:")
    );
    assert!(steps(job).iter().any(|step| {
        step["uses"]
            .as_str()
            .is_some_and(|value| value.starts_with("actions/upload-artifact@"))
            && step["with"]["name"]
                .as_str()
                .is_some_and(|name| name.starts_with("native-sm120-production-fp8-"))
    }));
    let sm89 = &staging["jobs"]["linux-x86_64-cuda-sm89"];
    assert!(
        script(sm89, "cargo build --release --locked -p ferrum-cli").contains("cuda-cutlass-fp8")
    );
}

#[test]
fn staging_preserves_sm120_identity_and_requires_manual_runtime_before_publication() {
    let delivery = workflow("release-delivery.yml");
    let tasks = &delivery["jobs"]["tasks"];
    let publish = &delivery["jobs"]["publish"];
    let asset = "needs.stage-cuda-linux.outputs.cuda_sm120_asset_id";
    assert!(downloads(tasks, asset));
    assert!(downloads(publish, asset));
    assert!(needs(publish, "cuda-models"));
    let inspect = script(tasks, "extracted-cuda-sm120");
    assert!(inspect
        .contains("--abi \"$RUNNER_TEMP/staged/ferrum-linux-x86_64-cuda-sm120.tar.gz.abi.json\""));
    assert!(inspect.contains(
        "--candidate-sha \"$GITHUB_SHA\" --extract-dir \"$RUNNER_TEMP/extracted-cuda-sm120\""
    ));
    assert!(
        inspect.contains("--output \"$RUNNER_TEMP/installation/cuda-sm120.json\" --extract-only")
    );
    let prepare_sm120 = steps(tasks)
        .iter()
        .find(|step| {
            step["name"] == "Prepare required SM120 tasks against the final archive binary"
        })
        .unwrap();
    assert_eq!(
        prepare_sm120["if"],
        "needs.prepare.outputs.sm120_runtime_required == 'true'"
    );
    let command = prepare_sm120["run"].as_str().unwrap();
    assert!(command.contains("--backend cuda --cuda-lane local"));
    assert!(command
        .contains("--abi \"$RUNNER_TEMP/staged/ferrum-linux-x86_64-cuda-sm120.tar.gz.abi.json\""));
    assert!(steps(tasks).iter().any(|step| {
        step["with"]["name"] == "release-cuda-sm120-tasks"
            && step["with"]["path"] == "${{ runner.temp }}/tasks-sm120/"
    }));
    assert!(publish["if"]
        .as_str()
        .unwrap()
        .contains("needs.prepare.outputs.sm120_runtime_required == 'false'"));
    let accept = script(publish, "gate_args=(");
    assert!(accept.contains("--tasks \"$RUNNER_TEMP/tasks/tasks.json\""));
    assert!(!accept.contains("release-cuda-sm120-evidence"));
    for (name, job) in delivery["jobs"].as_mapping().unwrap() {
        assert!(
            !serde_yaml::to_string(&job["runs-on"])
                .unwrap()
                .contains("ferrum-cuda-sm120"),
            "{name:?}"
        );
    }
    assert!(delivery["jobs"]["cuda-models-sm120"].is_null());
    assert!(delivery["jobs"]["install-bootstrap-sm120"].is_null());
    let preparation = steps(&delivery["jobs"]["prepare"]);
    let notes_step = preparation
        .iter()
        .position(|step| {
            step["run"]
                .as_str()
                .is_some_and(|run| run.contains("SM120 validation scope"))
        })
        .unwrap();
    let archive_step = preparation
        .iter()
        .position(|step| {
            step["with"]["name"].as_str() == Some("release-plan")
                && step["uses"]
                    .as_str()
                    .is_some_and(|action| action.starts_with("actions/upload-artifact@"))
        })
        .unwrap();
    assert!(notes_step < archive_step);
    assert!(preparation[archive_step]["with"]["path"]
        .as_str()
        .unwrap()
        .contains("release-notes.md"));
    assert!(accept.contains("--notes \"$RUNNER_TEMP/plan/release-notes.md\""));
    let notes = preparation[notes_step]["run"].as_str().unwrap();
    assert!(notes.contains("Model execution and public SM120 installation/startup are not run"));
    assert!(notes.contains(
        "Text-model tasks do not establish image generation or image editing validation"
    ));
    assert!(script(&delivery["jobs"]["complete"], "test \"$PREPARE\"")
        .contains("SM120 model execution and public installation/startup: not_run"));
}

#[cfg(unix)]
fn read_capability(
    source: Option<&str>,
    current: Option<&str>,
    resume: bool,
    verify: bool,
) -> (std::process::Output, String) {
    use std::process::Command;
    let workflow = workflow(if resume {
        "release-resume.yml"
    } else {
        "release-delivery.yml"
    });
    let command = steps(&workflow["jobs"][if resume { "publish" } else { "prepare" }])
        .iter()
        .find(|step| step["id"].as_str() == Some("cuda-capability"))
        .unwrap()["run"]
        .as_str()
        .unwrap();
    // GitHub evaluates expression delimiters before invoking the shell, even
    // inside quoted Ruby strings. This reader receives all inputs via env/ARGV
    // and must be a literal script for the exercised rejection rules to apply.
    assert!(
        !command.contains("${{"),
        "candidate reader accidentally opens an Actions expression"
    );
    let dir = tempfile::tempdir().unwrap();
    for (relative, contents) in [
        (
            if resume {
                "candidate/.github/workflows"
            } else {
                ".github/workflows"
            },
            source,
        ),
        (".github/workflows", if resume { current } else { None }),
    ] {
        if let Some(contents) = contents {
            let path = dir.path().join(relative);
            fs::create_dir_all(&path).unwrap();
            fs::write(path.join("release-cuda.yml"), contents).unwrap();
        }
    }
    let outputs = dir.path().join("outputs");
    let result = Command::new("bash")
        .args([
            "--noprofile",
            "--norc",
            "-e",
            "-o",
            "pipefail",
            "-c",
            command,
        ])
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .env("GITHUB_WORKSPACE", dir.path())
        .env("GITHUB_OUTPUT", &outputs)
        .env(
            "VERIFY_PUBLISHED_VERSION",
            if verify { "1.2.3" } else { "" },
        )
        .output()
        .unwrap();
    (result, fs::read_to_string(outputs).unwrap_or_default())
}

#[cfg(unix)]
#[test]
fn candidate_policy_preserves_legacy_scope_and_allows_required_archive_staging() {
    let staging = workflow("release-cuda.yml");
    let current = serde_yaml::to_string(&staging).unwrap();
    let mut required = staging.clone();
    let outputs = required["on"]["workflow_call"]["outputs"]
        .as_mapping_mut()
        .unwrap();
    outputs.remove(key("cuda_sm120_runtime_policy"));
    outputs.remove(key("cuda_sm120_runtime_reason"));
    let mut legacy = required.clone();
    legacy["on"]["workflow_call"]["outputs"]
        .as_mapping_mut()
        .unwrap()
        .remove(key("cuda_sm120_asset_id"));
    let required = serde_yaml::to_string(&required).unwrap();
    let legacy = serde_yaml::to_string(&legacy).unwrap();
    let unavailable = "'on': {workflow_call: {outputs: {cuda_sm120_asset_id: {value: asset}, cuda_sm120_runtime_policy: {value: not_run_hardware_unavailable}, cuda_sm120_runtime_reason: {value: 'No approved device.'}}}}\n";
    for verify in [false, true] {
        let (result, output) = read_capability(Some(&current), None, false, verify);
        assert!(result.status.success());
        let reason = staging["on"]["workflow_call"]["outputs"]["cuda_sm120_runtime_reason"]
            ["value"]
            .as_str()
            .unwrap();
        assert!(!reason.trim().is_empty());
        assert_eq!(output, format!("sm120_required=true\nsm120_runtime_required=false\nsm120_runtime_policy=not_run_hardware_unavailable\nsm120_runtime_reason={reason}\n"));
        let (result, output) = read_capability(Some(&required), None, false, verify);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert_eq!(output, "sm120_required=true\nsm120_runtime_required=true\nsm120_runtime_policy=required\nsm120_runtime_reason=\n");
        let (result, output) = read_capability(Some(unavailable), None, false, verify);
        assert!(result.status.success());
        assert_eq!(output, "sm120_required=true\nsm120_runtime_required=false\nsm120_runtime_policy=not_run_hardware_unavailable\nsm120_runtime_reason=No approved device.\n");
    }
    for source in [Some(legacy.as_str()), None] {
        let (result, output) = read_capability(source, None, false, true);
        assert!(result.status.success());
        assert_eq!(output, "sm120_required=false\nsm120_runtime_required=false\nsm120_runtime_policy=required\nsm120_runtime_reason=\n");
        assert!(!read_capability(source, None, false, false)
            .0
            .status
            .success());
    }
    // The source under candidate/, not the executing workflow checkout, owns
    // historical requirements. Missing policy on 0.13 remains Required.
    let (result, output) = read_capability(Some(&required), Some(unavailable), true, false);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(output, "sm120_required=true\nsm120_runtime_required=true\nsm120_runtime_policy=required\nsm120_runtime_reason=\n");
    let (result, output) = read_capability(Some(unavailable), Some(&required), true, false);
    assert!(result.status.success());
    assert!(output.contains("sm120_required=true\nsm120_runtime_required=false\n"));
    let (result, output) = read_capability(Some(&legacy), Some(&required), true, false);
    assert!(result.status.success());
    assert!(output.starts_with("sm120_required=false\nsm120_runtime_required=false\n"));
}

#[cfg(unix)]
#[test]
fn candidate_runtime_policy_rejects_ambiguous_or_injectable_declarations() {
    let valid = "'on': {workflow_call: {outputs: {cuda_sm120_asset_id: {value: '${{ jobs.stage.outputs.id }}'}, cuda_sm120_runtime_policy: {value: not_run_hardware_unavailable}, cuda_sm120_runtime_reason: {value: 'No approved device.'}}}}\n";
    for resume in [false, true] {
        assert!(read_capability(Some(valid), None, resume, true)
            .0
            .status
            .success());
        for (before, after) in [
            ("value: not_run_hardware_unavailable", "value: unknown"),
            ("value: not_run_hardware_unavailable", "value: '${{ inputs.policy }}'"),
            ("value: not_run_hardware_unavailable", "value: true"),
            ("value: not_run_hardware_unavailable", "value: required"),
            ("value: 'No approved device.'", "value: ''"),
            ("value: 'No approved device.'", "value: ' trailing space '"),
            ("value: 'No approved device.'", "value: '\u{a0}No approved device.'"),
            ("value: 'No approved device.'", "value: '${{ inputs.reason }}'"),
            ("value: 'No approved device.'", "value: true"),
            ("value: 'No approved device.'", "value: 123"),
            ("value: 'No approved device.'", "value: null"),
            ("value: 'No approved device.'", "value: [reason]"),
            ("value: 'No approved device.'", "value: \"line\\nsm120_runtime_required=false\""),
            ("value: 'No approved device.'", "value: \"control\\u007f\""),
            ("cuda_sm120_asset_id:", "other_asset:"),
            ("cuda_sm120_runtime_reason:", "unrelated_reason:"),
            ("cuda_sm120_runtime_policy: {value: not_run_hardware_unavailable},", "cuda_sm120_runtime_policy: {value: not_run_hardware_unavailable}, cuda_sm120_runtime_policy: {value: required},"),
        ] {
            let invalid = valid.replace(before, after);
            assert!(!read_capability(Some(&invalid), None, resume, true).0.status.success(), "accepted {after:?}, resume={resume}");
        }
        for invalid in [
            "on: [unfinished",
            "on: {workflow_call: {outputs: {cuda_sm120_asset_id: {}}}}",
            "on: {workflow_call: {outputs: {cuda_sm120_asset_id: {value: one}, cuda_sm120_asset_id: {value: two}}}}",
        ] {
            assert!(!read_capability(Some(invalid), None, resume, true).0.status.success());
        }
    }
}

#[cfg(unix)]
#[test]
fn resume_keeps_required_sm120_task_and_installation_evidence() {
    use std::process::Command;
    let resume = workflow("release-resume.yml");
    let accept = script(&resume["jobs"]["publish"], "gate_args=(");
    let start = accept.find("sm120_evidence=\"").unwrap();
    let end = start + accept[start..].find("esac").unwrap() + "esac".len();
    let condition = &accept[start..end];
    let command = format!("gate_args=(--tasks original/tasks.json)\n{condition}\nprintf '%s\\n' \"${{gate_args[@]}}\"");
    let run = |required: &str, manual_asset: &str| {
        Command::new("bash")
            .args([
                "--noprofile",
                "--norc",
                "-e",
                "-o",
                "pipefail",
                "-c",
                &command,
            ])
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .env("SM120_RUNTIME_REQUIRED", required)
            .env("MANUAL_SM120_ASSET_ID", manual_asset)
            .env("RUNNER_TEMP", "/release-fixture")
            .output()
            .unwrap()
    };
    let not_run = run("false", "");
    assert!(not_run.status.success());
    assert_eq!(
        String::from_utf8(not_run.stdout).unwrap(),
        "--tasks\noriginal/tasks.json\n"
    );
    let required = run("true", "");
    assert!(required.status.success());
    assert_eq!(String::from_utf8(required.stdout).unwrap(), "--tasks\noriginal/tasks.json\n--tasks\n/release-fixture/evidence/release-cuda-sm120-evidence/tasks/tasks.json\n--installation\n/release-fixture/evidence/release-cuda-sm120-evidence/installation-cuda-sm120.json\n");
    let manual = run("true", "123");
    assert!(manual.status.success());
    assert_eq!(String::from_utf8(manual.stdout).unwrap(), "--tasks\noriginal/tasks.json\n--sm120-runtime-source\nmanual\n--tasks\n/release-fixture/manual-sm120-evidence/tasks/tasks.json\n--installation\n/release-fixture/manual-sm120-evidence/installation-cuda-sm120.json\n");
    assert!(!run("false", "123").status.success());
    assert!(!run("", "").status.success());
    assert!(!run("unknown", "").status.success());
}

#[cfg(unix)]
#[test]
fn resume_replaces_extract_only_sm120_receipt_only_when_runtime_is_required() {
    use std::process::Command;
    let resume = workflow("release-resume.yml");
    let accept = script(&resume["jobs"]["publish"], "gate_args=(");
    let start = accept.find("for install in ").unwrap();
    let end = start + accept[start..].find("\ndone").unwrap() + "\ndone".len();
    let command = format!(
        "gate_args=()\n{}\nprintf '%s\\n' \"${{gate_args[@]}}\"",
        &accept[start..end]
    );
    let dir = tempfile::tempdir().unwrap();
    let installation = dir.path().join("installation");
    fs::create_dir(&installation).unwrap();
    for name in ["cpu.json", "cuda.json", "cuda-sm120.json"] {
        fs::write(installation.join(name), "{}").unwrap();
    }
    for required in ["true", "false"] {
        let output = Command::new("bash")
            .args([
                "--noprofile",
                "--norc",
                "-e",
                "-o",
                "pipefail",
                "-c",
                &command,
            ])
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .env("SM120_RUNTIME_REQUIRED", required)
            .env("RUNNER_TEMP", dir.path())
            .output()
            .unwrap();
        assert!(output.status.success());
        let output = String::from_utf8(output.stdout).unwrap();
        let receipts: Vec<_> = output
            .lines()
            .filter(|arg| *arg != "--installation")
            .map(|arg| Path::new(arg).file_name().unwrap().to_str().unwrap())
            .collect();
        assert!(receipts.contains(&"cpu.json"));
        assert!(!receipts.contains(&"cuda.json"));
        assert_eq!(receipts.contains(&"cuda-sm120.json"), required == "false");
    }
}

#[cfg(unix)]
#[test]
fn required_sm120_cannot_complete_without_runtime_or_public_installation_evidence() {
    use std::process::Command;
    let delivery = workflow("release-delivery.yml");
    let command = script(&delivery["jobs"]["complete"], "test \"$PREPARE\"");
    let dir = tempfile::tempdir().unwrap();
    let summary = dir.path().join("summary.md");
    for (verify_only, public_sm120) in [
        (false, "success"),
        (true, "skipped"),
        (true, "failure"),
        (true, "success"),
    ] {
        fs::write(&summary, "").unwrap();
        let output = Command::new("bash")
            .args([
                "--noprofile",
                "--norc",
                "-e",
                "-o",
                "pipefail",
                "-c",
                command,
            ])
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .env("PREPARE", "success")
            .env("ACTIVE", if verify_only { "false" } else { "true" })
            .env("VERIFY_ONLY", if verify_only { "true" } else { "false" })
            .env("PUBLISH", "skipped")
            .env("VERSION", "2.3.4")
            .env("SM120_REQUIRED", "true")
            .env("SM120_RUNTIME_REQUIRED", "true")
            .env("SM120_RUNTIME_POLICY", "required")
            .env("SM120_RUNTIME_REASON", "")
            .env("CARGO_INSTALL", "success")
            .env("BREW_INSTALL", "success")
            .env("UNIX_BOOTSTRAP", "success")
            .env("WINDOWS_BOOTSTRAP", "success")
            .env("PUBLIC_SM120", public_sm120)
            .env("GITHUB_STEP_SUMMARY", &summary)
            .output()
            .unwrap();
        assert_eq!(
            output.status.success(),
            verify_only && public_sm120 == "success"
        );
        let summary = fs::read_to_string(&summary).unwrap();
        if verify_only && public_sm120 == "success" {
            assert!(summary.contains("Verified the public SM120 bootstrap"));
        } else if verify_only {
            assert!(summary.contains("Public SM120 installation/startup still requires"));
        } else {
            assert!(
                summary.contains("Publication is blocked pending required SM120 runtime evidence")
            );
            assert!(summary.contains("image generation/editing"));
        }
    }
}

#[cfg(unix)]
#[test]
fn resume_manual_inputs_are_paired_and_only_publication_checkpoint_is_optional() {
    use std::process::Command;
    let resume = workflow("release-resume.yml");
    let job = &resume["jobs"]["publish"];
    let input = script(job, "if [ -n \"$MANUAL_SM120_ASSET_ID\" ] ||");
    let run_input = |id: &str, sha: &str| {
        Command::new("bash")
            .args(["--noprofile", "--norc", "-e", "-o", "pipefail", "-c", input])
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .env("MANUAL_SM120_ASSET_ID", id)
            .env("MANUAL_SM120_SHA256", sha)
            .output()
            .unwrap()
            .status
            .success()
    };
    assert!(run_input("", ""));
    assert!(run_input("123", &"a".repeat(64)));
    for (id, sha) in [
        ("123", ""),
        ("", "a"),
        ("0", "a"),
        ("1;exit 0", "a"),
        ("123", "not-a-digest"),
    ] {
        assert!(!run_input(id, sha));
    }
    let source = script(job, "artifact_id() {");
    let start = source.find("artifact_id() {").unwrap();
    let end = start + source[start..].find("\nfor name ").unwrap();
    let command = format!(
        "{}\nartifact_id \"$REQUESTED_ARTIFACT\"",
        &source[start..end]
    );
    let dir = tempfile::tempdir().unwrap();
    let run_lookup = |artifacts: &str, name: &str| {
        fs::write(dir.path().join("source-artifacts.json"), artifacts).unwrap();
        Command::new("bash")
            .args([
                "--noprofile",
                "--norc",
                "-e",
                "-o",
                "pipefail",
                "-c",
                &command,
            ])
            .env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap())
            .env("RUNNER_TEMP", dir.path())
            .env("REQUESTED_ARTIFACT", name)
            .output()
            .unwrap()
    };
    let missing = run_lookup("[]", "publication-state");
    assert!(missing.status.success());
    assert!(String::from_utf8(missing.stdout).unwrap().trim().is_empty());
    assert!(!run_lookup("[]", "release-tasks").status.success());
    assert!(!run_lookup(
        r#"[{"name":"publication-state","id":1},{"name":"publication-state","id":2}]"#,
        "publication-state"
    )
    .status
    .success());
    let existing = run_lookup(
        r#"[{"name":"publication-state","id":17}]"#,
        "publication-state",
    );
    assert!(existing.status.success());
    assert_eq!(String::from_utf8(existing.stdout).unwrap().trim(), "17");
    assert!(downloads(job, "outputs.windows_cpu"));
    assert!(downloads(job, "outputs.windows_cuda"));
    let recovery = steps(job)
        .iter()
        .find(|step| {
            step["env"]["WINDOWS_RUN"].as_str() == Some("${{ inputs.windows_cuda_staging_run_id }}")
        })
        .unwrap();
    assert_eq!(
        recovery["if"].as_str(),
        Some("inputs.windows_cuda_staging_run_id != ''")
    );
    for step in steps(job) {
        if let Some(ids) = step["with"]["artifact-ids"].as_str() {
            if ids.contains("outputs.publication_state") {
                assert_eq!(
                    step["if"].as_str(),
                    Some("steps.source.outputs.publication_state != ''")
                );
            } else if ids.contains("outputs.windows_cuda") {
                assert_eq!(
                    step["if"].as_str(),
                    Some("inputs.windows_cuda_staging_run_id == ''")
                );
                assert_eq!(
                    step["with"]["run-id"].as_str(),
                    Some("${{ inputs.source_run_id }}")
                );
            } else {
                assert!(
                    step["if"].is_null(),
                    "required evidence cannot depend on a publication checkpoint"
                );
                if ids.contains("outputs.windows_cpu") {
                    assert_eq!(
                        step["with"]["run-id"].as_str(),
                        Some("${{ inputs.source_run_id }}")
                    );
                }
            }
        }
    }
}

#[cfg(unix)]
#[test]
fn resume_checks_the_downloaded_windows_receipt_against_its_producer() {
    let workflow = workflow("release-resume.yml");
    let download = script(&workflow["jobs"]["publish"], "unzip -q windows-cuda.zip");
    let check_start = download
        .rfind("\njq ")
        .expect("download ends by checking the extracted staging receipt");
    let check = &download[check_start..];
    let dir = tempfile::tempdir().unwrap();
    let staged = dir.path().join("staged-windows");
    fs::create_dir(&staged).unwrap();
    let receipt = serde_json::json!({
        "candidate_sha": "a".repeat(40), "candidate_tag": "v1.2.3-rc.4",
        "staging_label": "recovery-71", "workflow_run_id": 82, "workflow_run_attempt": 2
    });
    fs::write(staged.join("windows-staging.json"), receipt.to_string()).unwrap();
    let verify = |attempt: &str| {
        std::process::Command::new("bash")
            .args(["-eu", "-c", check])
            .current_dir(dir.path())
            .env("CANDIDATE", receipt["candidate_sha"].as_str().unwrap())
            .env("tag", receipt["candidate_tag"].as_str().unwrap())
            .env("SOURCE_RUN", "71")
            .env("WINDOWS_RUN", "82")
            .env("attempt", attempt)
            .output()
            .unwrap()
    };
    let matched = verify("2");
    assert!(
        matched.status.success(),
        "{}",
        String::from_utf8_lossy(&matched.stderr)
    );
    assert!(!verify("3").status.success());
}

#[cfg(unix)]
#[test]
fn resume_keeps_the_original_windows_cpu_and_only_recovers_a_missing_cuda_package() {
    use std::process::Command;
    let resume = workflow("release-resume.yml");
    let source = script(&resume["jobs"]["publish"], "artifact_id() {");
    let start = source.find("for backend in cpu cuda; do").unwrap();
    let end = start + source[start..].find("\nevidence_ids=").unwrap();
    let dir = tempfile::tempdir().unwrap();
    let output = dir.path().join("outputs");
    let select = |backends: &[&str], recovery: &str| {
        let records: Vec<_> = backends.iter().enumerate().map(|(index, backend)| {
            serde_json::json!({"id":index+1,"name":format!("ferrum-windows-x86_64-{backend}-run-17-1-commit")})
        }).collect();
        fs::write(
            dir.path().join("staged-artifacts.json"),
            serde_json::to_vec(&records).unwrap(),
        )
        .unwrap();
        fs::write(&output, "").unwrap();
        let result = Command::new("bash")
            .args([
                "--noprofile",
                "--norc",
                "-e",
                "-o",
                "pipefail",
                "-c",
                &source[start..end],
            ])
            .env("RUNNER_TEMP", dir.path())
            .env("GITHUB_OUTPUT", &output)
            .env("WINDOWS_CUDA_RUN", recovery)
            .output()
            .unwrap();
        result
            .status
            .success()
            .then(|| fs::read_to_string(&output).unwrap())
    };
    assert_eq!(
        select(&["cpu", "cuda"], "").as_deref(),
        Some("windows_cpu=1\nwindows_cuda=2\n")
    );
    assert_eq!(select(&["cpu"], "73").as_deref(), Some("windows_cpu=1\n"));
    assert!(select(&["cpu"], "").is_none());
    assert!(select(&["cpu", "cuda"], "73").is_none());
    for recovery in ["", "73"] {
        assert!(select(&["cuda"], recovery).is_none());
        assert!(select(&["cpu", "cpu"], recovery).is_none());
    }
}

#[cfg(unix)]
#[test]
fn resume_distribution_selection_ignores_logs_but_rejects_ambiguous_packages() {
    use std::{collections::BTreeSet, process::Command};
    let resume = workflow("release-resume.yml");
    let source = script(&resume["jobs"]["publish"], "artifact_id() {");
    let start = source
        .find("jq -e --arg run \"$SOURCE_RUN\" --arg candidate \"$candidate\" '")
        .unwrap();
    let end = start + source[start..].find("\nunix_ids=").unwrap();
    let command = &source[start..end];
    let dir = tempfile::tempdir().unwrap();
    let candidate = "a".repeat(40);
    let artifact = |name: &str, attempt: u32, run: &str, sha: &str| serde_json::json!({"name": format!("{name}-run-{run}-{attempt}-{sha}")});
    let packages = vec![
        artifact("ferrum-linux-x86_64", 2, "123", &candidate),
        artifact("ferrum-linux-x86_64-cuda-sm89", 2, "123", &candidate),
        artifact("ferrum-linux-x86_64-cuda-sm120", 2, "123", &candidate),
        artifact("ferrum-macos-aarch64", 2, "123", &candidate),
        artifact("ferrum-windows-x86_64-cpu", 2, "123", &candidate),
        artifact("ferrum-windows-x86_64-cuda", 3, "123", &candidate),
    ];
    let logs = vec![
        artifact("ferrum-windows-cuda-build-evidence", 2, "123", &candidate),
        artifact("ferrum-windows-cuda-build-evidence", 3, "123", &candidate),
    ];
    let foreign = vec![
        artifact("ferrum-windows-x86_64-cuda", 3, "124", &candidate),
        artifact("ferrum-windows-x86_64-cuda", 3, "123", &"b".repeat(40)),
    ];
    let run = |artifacts: &[serde_json::Value]| {
        fs::write(
            dir.path().join("source-artifacts.json"),
            serde_json::to_vec(artifacts).unwrap(),
        )
        .unwrap();
        let output = Command::new("bash")
            .args([
                "--noprofile",
                "--norc",
                "-e",
                "-o",
                "pipefail",
                "-c",
                command,
            ])
            .env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap())
            .env("RUNNER_TEMP", dir.path())
            .env("SOURCE_RUN", "123")
            .env("candidate", &candidate)
            .output()
            .unwrap();
        let selected = output.status.success().then(|| {
            serde_json::from_slice::<Vec<serde_json::Value>>(
                &fs::read(dir.path().join("staged-artifacts.json")).unwrap(),
            )
            .unwrap()
        });
        (output, selected)
    };
    let names = |artifacts: &[serde_json::Value]| {
        artifacts
            .iter()
            .map(|artifact| artifact["name"].as_str().unwrap().to_owned())
            .collect::<BTreeSet<_>>()
    };
    let mut inventory = packages.clone();
    inventory.extend(logs.iter().cloned());
    inventory.extend(foreign.iter().cloned());
    let (output, selected) = run(&inventory);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(names(&selected.unwrap()), names(&packages));
    inventory.push(artifact("ferrum-windows-x86_64-cuda", 2, "123", &candidate));
    assert!(!run(&inventory).0.status.success());
    for missing_packages in [vec![], logs, foreign] {
        assert!(!run(&missing_packages).0.status.success());
    }
}

#[cfg(unix)]
#[test]
fn resume_manual_archive_preserves_raw_bytes_and_rejects_bad_hash_links_and_missing_evidence() {
    use sha2::{Digest, Sha256};
    use std::{
        io::Write,
        process::{Command, Stdio},
    };
    let resume = workflow("release-resume.yml");
    let download = script(&resume["jobs"]["publish"], "<<'RUBY_EVIDENCE'");
    let ruby = download
        .split_once("<<'RUBY_EVIDENCE'\n")
        .unwrap()
        .1
        .split_once("\nRUBY_EVIDENCE")
        .unwrap()
        .0;
    assert!(
        !ruby.contains("${{"),
        "Actions must pass the verifier as literal Ruby"
    );
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("source");
    fs::create_dir_all(source.join("tasks")).unwrap();
    fs::create_dir_all(source.join("model-cuda-sm120/task-0")).unwrap();
    fs::write(
        source.join("tasks/tasks.json"),
        b"{\"original_tasks\":true}\n",
    )
    .unwrap();
    fs::write(
        source.join("installation-cuda-sm120.json"),
        b"{\"original_installation\":true}\n",
    )
    .unwrap();
    let raw = b"{\"original_report\":\"transport does not assert semantic success\"}\n";
    fs::write(source.join("model-cuda-sm120/task-0/report.json"), raw).unwrap();
    let archive = dir.path().join("evidence.tar.gz");
    let pack = || {
        let result = Command::new("tar")
            .args(["--format=ustar", "-czf"])
            .arg(&archive)
            .arg("-C")
            .arg(&source)
            .args(["tasks", "installation-cuda-sm120.json", "model-cuda-sm120"])
            .env("COPYFILE_DISABLE", "1")
            .env("LC_ALL", "C")
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        format!("{:x}", Sha256::digest(fs::read(&archive).unwrap()))
    };
    let extract = |sha: &str, name: &str| {
        let mut child = Command::new("ruby")
            .args([
                "-rdigest",
                "-rzlib",
                "-rrubygems/package",
                "-rfileutils",
                "-",
            ])
            .arg(&archive)
            .arg(dir.path().join(name))
            .arg(sha)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(ruby.as_bytes())
            .unwrap();
        child.wait_with_output().unwrap()
    };
    let sha = pack();
    let valid = extract(&sha, "accepted");
    assert!(
        valid.status.success(),
        "{}",
        String::from_utf8_lossy(&valid.stderr)
    );
    assert_eq!(
        fs::read(
            dir.path()
                .join("accepted/model-cuda-sm120/task-0/report.json")
        )
        .unwrap(),
        raw
    );
    assert!(!extract(&"0".repeat(64), "wrong-hash").status.success());
    assert!(
        !dir.path().join("wrong-hash").exists(),
        "SHA must be checked before extraction"
    );
    std::os::unix::fs::symlink("../../outside", source.join("model-cuda-sm120/link")).unwrap();
    let linked = pack();
    assert!(!extract(&linked, "linked").status.success());
    assert!(!dir.path().join("outside").exists());
    fs::remove_file(source.join("model-cuda-sm120/link")).unwrap();
    fs::remove_file(source.join("tasks/tasks.json")).unwrap();
    let missing = pack();
    assert!(!extract(&missing, "missing").status.success());
}

#[cfg(unix)]
#[test]
fn cuda_packaging_rejects_failed_or_empty_dynamic_dependency_inspection() {
    let staging = workflow("release-cuda.yml");
    for job in ["linux-x86_64-cuda-sm89", "linux-x86_64-cuda-sm120"] {
        let package = script(&staging["jobs"][job], "release_candidate manifest");
        for status in [0, 1] {
            let dir = tempfile::tempdir().unwrap();
            // Simulate an ELF inspection tool that fails, or succeeds without
            // finding any shared libraries. Neither may produce an archive.
            let command = format!("readelf() {{ return {status}; }}\n{package}");
            let result = std::process::Command::new("bash")
                .args([
                    "--noprofile",
                    "--norc",
                    "-e",
                    "-o",
                    "pipefail",
                    "-c",
                    &command,
                ])
                .env_clear()
                .env("PATH", "/usr/bin:/bin")
                .current_dir(dir.path())
                .output()
                .unwrap();
            assert!(!result.status.success());
            assert!(!dir.path().join("dist").exists());
        }
    }
}

#[cfg(unix)]
#[test]
fn cuda_distributions_preserve_project_and_native_package_license_texts() {
    use std::process::Command;
    let staging = workflow("release-cuda.yml");
    for job in ["linux-x86_64-cuda-sm89", "linux-x86_64-cuda-sm120"] {
        let production = &staging["jobs"][job];
        let collect = script(production, "for native_license in");
        let dir = tempfile::tempdir().unwrap();
        let ggml = dir.path().join("crates/ferrum-kernels/src/gguf_blocks");
        fs::create_dir_all(&ggml).unwrap();
        fs::write(dir.path().join("LICENSE"), "project MIT fixture\n").unwrap();
        fs::write(ggml.join("LICENSE.ggml"), "GGML copyright fixture\n").unwrap();
        let native = dir.path().join("portable native set");
        let licenses = native.join("packages/marlin/licenses");
        fs::create_dir_all(&licenses).unwrap();
        let third_party = [
            ("Apache-2.0.txt", "Apache native distribution fixture\n"),
            ("llama-MIT.txt", "llama copyright fixture\n"),
            ("Ferrum-MIT.txt", "native Ferrum MIT fixture\n"),
        ];
        for (name, text) in third_party {
            fs::write(licenses.join(name), text).unwrap();
        }
        let run = || {
            Command::new("bash")
                .args([
                    "--noprofile",
                    "--norc",
                    "-e",
                    "-o",
                    "pipefail",
                    "-c",
                    collect,
                ])
                .env_clear()
                .env("PATH", "/usr/bin:/bin")
                .env(
                    "FERRUM_NATIVE_OPERATOR_SET_LOCK",
                    native.join("native-operator-set.lock.json"),
                )
                .current_dir(dir.path())
                .output()
                .unwrap()
        };
        let result = run();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let combined = fs::read_to_string(dir.path().join("dist/LICENSE")).unwrap();
        assert!(combined.starts_with("project MIT fixture\nGGML copyright fixture\n"));
        for (name, text) in third_party {
            assert!(combined.contains(&format!("packages/marlin/licenses/{name}")));
            assert!(
                combined.contains(text),
                "native license content must be preserved"
            );
        }
        fs::remove_dir_all(licenses).unwrap();
        assert!(
            !run().status.success(),
            "missing native license inputs must not silently pass packaging"
        );
    }
}
