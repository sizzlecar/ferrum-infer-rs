//! Exercise the committed installation guards over job outcomes, including the
//! implicit Actions success() that otherwise suppresses skipped-ancestor jobs.
use serde_yaml::Value;
use std::collections::{BTreeMap, BTreeSet};
use syn::{BinOp, Expr, Lit, Member, UnOp};

const INSTALLERS: &[&str] = &[
    "install-cargo",
    "install-homebrew",
    "install-bootstrap-unix",
    "install-bootstrap-windows",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResultState {
    Success,
    Failure,
    Cancelled,
    Skipped,
}

impl ResultState {
    const ALL: [Self; 4] = [Self::Success, Self::Failure, Self::Cancelled, Self::Skipped];

    fn text(self) -> &'static str {
        match self {
            Self::Success => "success",
            Self::Failure => "failure",
            Self::Cancelled => "cancelled",
            Self::Skipped => "skipped",
        }
    }
}

#[derive(Clone, Debug)]
struct State {
    cancelled: bool,
    ancestors_succeeded: bool,
    active: &'static str,
    verify_only: &'static str,
    git_ref: &'static str,
    public_sm120_evidence: &'static str,
    sm120_required: &'static str,
    sm120_runtime_required: &'static str,
    sm120_runtime_policy: &'static str,
    sm120_runtime_reason: &'static str,
    results: BTreeMap<String, ResultState>,
}

impl State {
    fn new(active: &'static str, verify_only: &'static str) -> Self {
        Self {
            cancelled: false,
            ancestors_succeeded: false, // optional cloud ancestor was skipped
            active,
            verify_only,
            git_ref: "refs/heads/main",
            public_sm120_evidence: "",
            sm120_required: "true",
            sm120_runtime_required: "false",
            sm120_runtime_policy: "not_run_hardware_unavailable",
            sm120_runtime_reason: "No approved SM120 runtime hardware is available.",
            results: BTreeMap::from([
                ("prepare".into(), ResultState::Success),
                ("public-sm120".into(), ResultState::Skipped),
                (
                    "publish".into(),
                    if verify_only == "true" {
                        ResultState::Skipped
                    } else {
                        ResultState::Success
                    },
                ),
            ]),
        }
    }

    fn operand(&self, name: &str) -> Result<String, String> {
        let value = match name {
            "github.r#ref" => self.git_ref,
            "inputs.public_sm120_install_evidence" => self.public_sm120_evidence,
            "needs.prepare.outputs.active" => self.active,
            "needs.prepare.outputs.verify_only" => self.verify_only,
            "needs.prepare.outputs.sm120_required" => self.sm120_required,
            "needs.prepare.outputs.sm120_runtime_required" => self.sm120_runtime_required,
            "needs.prepare.outputs.sm120_runtime_policy" => self.sm120_runtime_policy,
            "needs.prepare.outputs.sm120_runtime_reason" => self.sm120_runtime_reason,
            "needs.prepare.outputs.cloud_cuda" => "false",
            "needs.prepare.outputs.version" => "0.10.0",
            _ => {
                let job = name
                    .strip_prefix("needs.")
                    .and_then(|s| s.strip_suffix(".result"))
                    .ok_or_else(|| format!("unsupported operand {name}"))?;
                self.results
                    .get(&job.replace('_', "-"))
                    .ok_or_else(|| format!("missing job outcome {job}"))?
                    .text()
            }
        };
        Ok(value.into())
    }
}

fn workflow() -> Value {
    serde_yaml::from_str(include_str!(
        "../../../.github/workflows/release-delivery.yml"
    ))
    .unwrap()
}

fn field_path(expr: &Expr) -> Result<String, String> {
    match expr {
        Expr::Path(path) if path.path.segments.len() == 1 => {
            Ok(path.path.segments[0].ident.to_string())
        }
        Expr::Field(field) => match &field.member {
            Member::Named(name) => Ok(format!("{}.{name}", field_path(&field.base)?)),
            _ => Err("indexed workflow operand is not supported".into()),
        },
        _ => Err("unsupported workflow operand".into()),
    }
}

// Reuse the existing Rust expression parser, not a second Actions grammar. Only
// the finite boolean/equality subset used by these guards is accepted below.
fn expression(source: &str) -> Result<Expr, String> {
    let source = source.trim();
    let source = source
        .strip_prefix("${{")
        .and_then(|s| s.strip_suffix("}}"))
        .unwrap_or(source);
    let mut normalized = source
        .replace('\'', "\"")
        .replace("github.ref", "github.r#ref");
    for (job, _) in workflow()["jobs"].as_mapping().unwrap() {
        let job = job.as_str().unwrap();
        normalized = normalized.replace(
            &format!("needs.{job}."),
            &format!("needs.{}.", job.replace('-', "_")),
        );
    }
    syn::parse_str(&normalized).map_err(|error| error.to_string())
}

fn operand(expr: &Expr, state: &State) -> Result<String, String> {
    match expr {
        Expr::Field(_) => state.operand(&field_path(expr)?),
        Expr::Lit(expr) => match &expr.lit {
            Lit::Str(value) => Ok(value.value()),
            _ => Err("equality requires string operands".into()),
        },
        _ => Err("unsupported equality operand".into()),
    }
}

fn evaluate(expr: &Expr, state: &State, explicit_status: &mut bool) -> Result<bool, String> {
    match expr {
        Expr::Paren(expr) => evaluate(&expr.expr, state, explicit_status),
        Expr::Lit(expr) => match &expr.lit {
            Lit::Bool(value) => Ok(value.value),
            _ => Err("unsupported guard literal".into()),
        },
        Expr::Unary(expr) if matches!(expr.op, UnOp::Not(_)) => {
            Ok(!evaluate(&expr.expr, state, explicit_status)?)
        }
        Expr::Binary(expr) if matches!(expr.op, BinOp::Eq(_) | BinOp::Ne(_)) => {
            let equal = operand(&expr.left, state)? == operand(&expr.right, state)?;
            Ok(if matches!(expr.op, BinOp::Eq(_)) {
                equal
            } else {
                !equal
            })
        }
        Expr::Binary(expr) => {
            // Visit both branches even when the left value would short-circuit:
            // unknown operands must fail closed and status detection is syntactic.
            let left = evaluate(&expr.left, state, explicit_status)?;
            let right = evaluate(&expr.right, state, explicit_status)?;
            Ok(match expr.op {
                BinOp::And(_) => left && right,
                BinOp::Or(_) => left || right,
                _ => return Err("unsupported guard operator".into()),
            })
        }
        Expr::Call(expr) if expr.args.is_empty() => {
            let value = match field_path(&expr.func)?.as_str() {
                "always" => true,
                "cancelled" => state.cancelled,
                "success" => state.ancestors_succeeded,
                _ => return Err("unsupported status function".into()),
            };
            *explicit_status = true;
            Ok(value)
        }
        _ => Err("unsupported workflow expression".into()),
    }
}

fn scheduled(expr: &Expr, state: &State) -> Result<bool, String> {
    let mut explicit_status = false;
    let condition = evaluate(expr, state, &mut explicit_status)?;
    Ok(condition && (explicit_status || state.ancestors_succeeded))
}

fn expected_install(state: &State) -> bool {
    !state.cancelled
        && state.results["prepare"] == ResultState::Success
        && matches!(
            (state.active, state.verify_only, state.results["publish"]),
            ("true", "false", ResultState::Success) | ("false", "true", ResultState::Skipped)
        )
}

fn verify_installer(job: &Value) -> Result<(), String> {
    let guard = expression(
        job["if"]
            .as_str()
            .ok_or("missing explicit installation guard")?,
    )?;
    for active in ["", "false", "true"] {
        for verify_only in ["", "false", "true"] {
            for cancelled in [false, true] {
                for ancestors_succeeded in [false, true] {
                    for prepare in ResultState::ALL {
                        for publish in ResultState::ALL {
                            let mut state = State::new(active, verify_only);
                            state.cancelled = cancelled;
                            state.ancestors_succeeded = ancestors_succeeded;
                            state.results.insert("prepare".into(), prepare);
                            state.results.insert("publish".into(), publish);
                            for required in ["", "false", "true", "unknown"] {
                                state.sm120_required = required;
                                if scheduled(&guard, &state)? != expected_install(&state) {
                                    return Err(format!(
                                        "installation outcome mismatch: {state:?}"
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn public_installation_guards_handle_optional_skip_and_both_delivery_modes() {
    let workflow = workflow();
    for name in INSTALLERS {
        let job = &workflow["jobs"][*name];
        verify_installer(job).unwrap_or_else(|error| panic!("{name}: {error}"));
        let needs = dependencies(job);
        assert!(needs.contains(&"prepare".into()) && needs.contains(&"publish".into()));
        let checkout = job["steps"]
            .as_sequence()
            .unwrap()
            .iter()
            .find(|step| {
                step["uses"]
                    .as_str()
                    .is_some_and(|action| action.starts_with("actions/checkout@"))
            })
            .expect("public installation must check out its verified source");
        assert_eq!(
            checkout["with"]["ref"].as_str(),
            Some("${{ needs.prepare.outputs.source_ref }}")
        );
    }
}

#[test]
fn installation_regressions_cannot_hide_behind_implicit_success_or_weakened_guards() {
    let original = workflow()["jobs"]["install-cargo"].clone();
    let source = original["if"].as_str().unwrap();
    let mut equivalent = original.clone();
    equivalent["if"] = Value::String(format!("({source}) && always()"));
    verify_installer(&equivalent).unwrap();
    for changed in [
        source
            .replace("always()", "true")
            .replace("!cancelled()", "true"),
        source.replace("!cancelled()", "true"),
        source.replace("needs.prepare.result == 'success'", "true"),
        source.replace("needs.publish.result == 'success'", "true"),
        source.replace("needs.publish.result == 'skipped'", "true"),
    ] {
        let mut job = original.clone();
        job["if"] = Value::String(changed.clone());
        assert!(
            verify_installer(&job).is_err(),
            "accepted weakened guard: {changed}"
        );
    }
    let formal = State::new("true", "false");
    assert!(!scheduled(
        &expression("needs.publish.result == 'success'").unwrap(),
        &formal
    )
    .unwrap());
    assert!(scheduled(&expression(source).unwrap(), &formal).unwrap());
    assert!(expression("unreviewed()")
        .and_then(|expr| scheduled(&expr, &formal))
        .is_err());
    assert!(
        expression("true || needs.prepare.outputs.unreviewed == 'true'")
            .and_then(|expr| scheduled(&expr, &formal))
            .is_err()
    );
}

fn dependencies(job: &Value) -> Vec<String> {
    match &job["needs"] {
        Value::String(name) => vec![name.clone()],
        Value::Sequence(names) => names
            .iter()
            .map(|name| name.as_str().unwrap().into())
            .collect(),
        Value::Null => Vec::new(),
        _ => panic!("unsupported job dependency shape"),
    }
}

#[test]
fn verification_only_cannot_schedule_staging_models_cloud_or_publication() {
    let workflow = workflow();
    let jobs = workflow["jobs"].as_mapping().unwrap();
    for required in ["true", "false"] {
        let mut state = State::new("false", "true");
        state.sm120_required = required;
        if required == "false" {
            state.sm120_runtime_policy = "required";
            state.sm120_runtime_reason = "";
        }
        state.results.remove("publish");
        let mut pending: BTreeSet<String> = jobs
            .keys()
            .map(|key| key.as_str().unwrap().to_owned())
            .filter(|name| {
                name != "prepare" && name != "complete" && !INSTALLERS.contains(&name.as_str())
            })
            .collect();
        while !pending.is_empty() {
            let ready: Vec<_> = pending
                .iter()
                .filter(|name| {
                    dependencies(&jobs[name.as_str()])
                        .iter()
                        .all(|need| state.results.contains_key(need))
                })
                .cloned()
                .collect();
            assert!(
                !ready.is_empty(),
                "cyclic or missing dependencies: {pending:?}"
            );
            for name in ready {
                let job = &jobs[name.as_str()];
                state.ancestors_succeeded = dependencies(job)
                    .iter()
                    .all(|need| state.results[need] == ResultState::Success);
                let guard = expression(job["if"].as_str().unwrap_or("success()")).unwrap();
                assert!(
                    !scheduled(&guard, &state).unwrap(),
                    "verification scheduled heavy job {name}"
                );
                state.results.insert(name.clone(), ResultState::Skipped);
                pending.remove(&name);
            }
        }
        assert_eq!(state.results["publish"], ResultState::Skipped);
        for name in INSTALLERS {
            assert!(scheduled(
                &expression(jobs[*name]["if"].as_str().unwrap()).unwrap(),
                &state
            )
            .unwrap());
        }
    }
}

#[cfg(unix)]
#[test]
fn postpublication_sm120_evidence_is_scheduled_and_required_only_in_its_verification_mode() {
    let workflow = workflow();
    let gate = expression(workflow["jobs"]["public-sm120"]["if"].as_str().unwrap()).unwrap();
    let evidence_asset = "17:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    let mut verify = State::new("false", "true");
    verify.ancestors_succeeded = true;
    verify.sm120_runtime_required = "true";
    verify.sm120_runtime_policy = "required";
    verify.sm120_runtime_reason = "";
    verify.public_sm120_evidence = evidence_asset;
    for installer in INSTALLERS {
        verify
            .results
            .insert((*installer).into(), ResultState::Success);
    }
    assert!(scheduled(&gate, &verify).unwrap());
    for result in ResultState::ALL {
        verify.results.insert("public-sm120".into(), result);
        assert_eq!(
            complete_accepts(&workflow, &verify),
            result == ResultState::Success
        );
    }
    for (version_check, required, evidence, git_ref) in [
        ("false", "true", evidence_asset, "refs/heads/main"),
        ("true", "false", evidence_asset, "refs/heads/main"),
        ("true", "true", "", "refs/heads/main"),
        ("true", "true", evidence_asset, "refs/heads/other"),
    ] {
        verify.verify_only = version_check;
        verify.sm120_runtime_required = required;
        verify.public_sm120_evidence = evidence;
        verify.git_ref = git_ref;
        assert!(!scheduled(&gate, &verify).unwrap());
    }
}

#[cfg(unix)]
fn complete_accepts(workflow: &Value, state: &State) -> bool {
    use std::process::Command;
    let job = &workflow["jobs"]["complete"];
    if !scheduled(&expression(job["if"].as_str().unwrap()).unwrap(), state).unwrap() {
        return false;
    }
    let temporary = tempfile::tempdir().unwrap();
    let step = &job["steps"].as_sequence().unwrap()[0];
    let mut command = Command::new("bash");
    command
        .args([
            "--noprofile",
            "--norc",
            "-e",
            "-o",
            "pipefail",
            "-c",
            step["run"].as_str().unwrap(),
        ])
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .env("GITHUB_STEP_SUMMARY", temporary.path().join("summary"))
        .current_dir(temporary.path());
    for (key, value) in step["env"].as_mapping().unwrap() {
        let field = value
            .as_str()
            .unwrap()
            .trim()
            .strip_prefix("${{")
            .unwrap()
            .strip_suffix("}}")
            .unwrap()
            .trim();
        let value = state.operand(&field.replace('-', "_")).unwrap();
        command.env(key.as_str().unwrap(), value);
    }
    command
        .output()
        .expect("execute only committed completion guard")
        .status
        .success()
}

#[cfg(unix)]
#[test]
fn complete_requires_the_correct_publication_mode_and_every_public_installation() {
    let workflow = workflow();
    for (active, verify_only, required) in [
        ("true", "false", "true"),
        ("false", "true", "true"),
        ("false", "true", "false"),
    ] {
        let mut state = State::new(active, verify_only);
        state.sm120_required = required;
        if required == "false" {
            state.sm120_runtime_policy = "required";
            state.sm120_runtime_reason = "";
        }
        for installer in INSTALLERS {
            state
                .results
                .insert((*installer).into(), ResultState::Success);
        }
        assert!(complete_accepts(&workflow, &state), "{state:?}");
        for name in std::iter::once("prepare")
            .chain(std::iter::once("publish"))
            .chain(INSTALLERS.iter().copied())
        {
            for result in ResultState::ALL {
                if result == state.results[name] {
                    continue;
                }
                let mut failed = state.clone();
                failed.results.insert(name.into(), result);
                assert!(
                    !complete_accepts(&workflow, &failed),
                    "accepted {name}={result:?}, mode={verify_only}"
                );
            }
        }
        state.cancelled = true;
        assert!(
            !complete_accepts(&workflow, &state),
            "cancelled workflow was accepted"
        );
    }
    // An active release may never downgrade its declared requirement. Empty or
    // unrecognized output cannot stand in for a legacy candidate declaration.
    for (active, verify_only, required) in [
        ("true", "false", "false"),
        ("true", "false", ""),
        ("true", "false", "unknown"),
        ("false", "true", ""),
        ("false", "true", "unknown"),
    ] {
        let mut invalid = State::new(active, verify_only);
        invalid.sm120_required = required;
        for installer in INSTALLERS {
            invalid
                .results
                .insert((*installer).into(), ResultState::Success);
        }
        assert!(
            !complete_accepts(&workflow, &invalid),
            "invalid requirement: {invalid:?}"
        );
    }
    // A successful build/install on the approved fleet cannot be promoted to
    // SM120 runtime success, including a legacy candidate that requires it.
    for (runtime_required, policy, reason) in [
        ("true", "required", ""),
        ("false", "required", ""),
        ("", "not_run_hardware_unavailable", "No approved hardware."),
        (
            "unknown",
            "not_run_hardware_unavailable",
            "No approved hardware.",
        ),
        ("false", "not_run_hardware_unavailable", ""),
        ("false", "", "No approved hardware."),
        ("false", "unknown", "No approved hardware."),
    ] {
        let mut invalid = State::new("true", "false");
        invalid.sm120_runtime_required = runtime_required;
        invalid.sm120_runtime_policy = policy;
        invalid.sm120_runtime_reason = reason;
        for installer in INSTALLERS {
            invalid
                .results
                .insert((*installer).into(), ResultState::Success);
        }
        assert!(!complete_accepts(&workflow, &invalid), "{invalid:?}");
    }
    for active in ["", "false", "true"] {
        for verify_only in ["", "false", "true"] {
            if matches!((active, verify_only), ("true", "false") | ("false", "true")) {
                continue;
            }
            let mut invalid = State::new(active, verify_only);
            for installer in INSTALLERS {
                invalid
                    .results
                    .insert((*installer).into(), ResultState::Success);
            }
            assert!(
                !complete_accepts(&workflow, &invalid),
                "ambiguous mode: {invalid:?}"
            );
        }
    }
}

#[cfg(unix)]
#[test]
fn windows_public_script_checkout_preserves_committed_bytes_after_crlf_conversion() {
    use std::{fs, process::Command};

    let workflow = workflow();
    let job = &workflow["jobs"]["install-bootstrap-windows"];
    let steps = job["steps"].as_sequence().unwrap();
    let canonical = steps
        .iter()
        .position(|step| step["id"].as_str() == Some("canonical-source-bytes"))
        .expect("Windows entrypoint comparison needs canonical checkout bytes");
    let checkout = steps
        .iter()
        .position(|step| {
            step["uses"]
                .as_str()
                .is_some_and(|action| action.starts_with("actions/checkout@"))
        })
        .unwrap();
    assert!(
        canonical < checkout,
        "Git configuration must precede checkout"
    );
    let step = &steps[canonical];
    let shell = step["shell"]
        .as_str()
        .or_else(|| job["defaults"]["run"]["shell"].as_str())
        .or_else(|| workflow["defaults"]["run"]["shell"].as_str());
    assert_eq!(shell, Some("bash"));

    let temporary = tempfile::tempdir().unwrap();
    // No HOME or user Git configuration is changed. Even --global in the real
    // workflow step is redirected into this disposable fixture directory.
    let command = |program: &str| {
        let mut command = Command::new(program);
        command
            .env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap_or_default())
            .env("GIT_CONFIG_GLOBAL", temporary.path().join("gitconfig"))
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_CONFIG_COUNT", "0")
            .env("XDG_CONFIG_HOME", temporary.path().join("xdg"))
            .current_dir(temporary.path());
        command
    };
    let git = |args: &[&str]| {
        let output = command("git").args(args).output().unwrap();
        assert!(
            output.status.success(),
            "fixture git {args:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        output.stdout
    };
    git(&["config", "--global", "core.autocrlf", "true"]);
    git(&["init", "--quiet", "source"]);
    fs::create_dir(temporary.path().join("source/scripts")).unwrap();
    let original = b"$ErrorActionPreference = 'Stop'\nWrite-Output 'fixture'\n";
    fs::write(
        temporary.path().join("source/scripts/install.ps1"),
        original,
    )
    .unwrap();
    git(&["-C", "source", "add", "scripts/install.ps1"]);
    git(&[
        "-C",
        "source",
        "-c",
        "user.name=fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "--quiet",
        "-m",
        "LF source",
    ]);
    let blob = git(&["-C", "source", "show", "HEAD:scripts/install.ps1"]);
    assert_eq!(blob, original);
    git(&["clone", "--quiet", "--no-hardlinks", "source", "converted"]);
    let converted = fs::read(temporary.path().join("converted/scripts/install.ps1")).unwrap();
    assert_eq!(
        converted,
        String::from_utf8(blob.clone())
            .unwrap()
            .replace('\n', "\r\n")
            .into_bytes(),
        "autocrlf fixture must reproduce the Windows byte mismatch"
    );
    assert_ne!(converted, blob);

    let output = command("bash")
        .args([
            "--noprofile",
            "--norc",
            "-e",
            "-o",
            "pipefail",
            "-c",
            step["run"].as_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    git(&["clone", "--quiet", "--no-hardlinks", "source", "canonical"]);
    assert_eq!(
        fs::read(temporary.path().join("canonical/scripts/install.ps1")).unwrap(),
        blob,
        "the actual workflow step must make fresh checkout equal the original blob"
    );
}

#[cfg(unix)]
#[test]
fn homebrew_receipts_preserve_each_probe_and_fail_closed_on_missing_or_wrong_evidence() {
    use std::{fs, process::Command};

    let workflow = workflow();
    let jobs = &workflow["jobs"];
    let step = |job: &str, id: &str| {
        jobs[job]["steps"]
            .as_sequence()
            .unwrap()
            .iter()
            .find(|step| step["id"].as_str() == Some(id))
            .unwrap()["run"]
            .as_str()
            .unwrap()
    };
    let run = |script: &str, directory: &std::path::Path, env: &[(&str, &str)]| {
        Command::new("bash")
            .args([
                "--noprofile",
                "--norc",
                "-e",
                "-o",
                "pipefail",
                "-c",
                script,
            ])
            .env_clear()
            .env("PATH", "/usr/bin:/bin:/opt/homebrew/bin:/usr/local/bin")
            .env("RUNNER_TEMP", directory)
            .env("GITHUB_OUTPUT", directory.join("output"))
            .envs(env.iter().copied())
            .current_dir(directory)
            .output()
            .unwrap()
    };
    let produce = |backend: &str, version: &str| {
        let dir = tempfile::tempdir().unwrap();
        let bytes = serde_json::to_vec_pretty(&serde_json::json!({
            "status":"passed", "version":version, "channel":"homebrew",
            "requested_binary": format!("/{backend}/ferrum"),
            "observations":[{"stdout":"usage\nMETAL=fake\n::error::probe output"}]
        }))
        .unwrap();
        fs::write(dir.path().join("public-homebrew.json"), &bytes).unwrap();
        let output = run(
            step("install-homebrew", "receipt"),
            dir.path(),
            &[("BACKEND", backend)],
        );
        assert!(output.status.success(), "{output:?}");
        let line = fs::read_to_string(dir.path().join("output")).unwrap();
        let value = line
            .trim_end()
            .strip_prefix(&format!("{backend}="))
            .unwrap();
        assert!(!value.contains('\n'));
        (value.to_owned(), bytes)
    };
    let collect = |metal: &str, cuda: &str, directory: &std::path::Path| {
        run(
            step("complete", "homebrew-receipts"),
            directory,
            &[
                ("METAL", metal),
                ("CUDA", cuda),
                ("VERSION", "1.2.3"),
                ("BREW_INSTALL", "success"),
            ],
        )
    };
    let (metal, mac_bytes) = produce("metal", "1.2.3");
    let (cuda, linux_bytes) = produce("cuda", "1.2.3");
    let collector = tempfile::tempdir().unwrap();
    let output = collect(&metal, &cuda, collector.path());
    assert!(output.status.success(), "{output:?}");
    for (backend, bytes) in [("metal", mac_bytes), ("cuda", linux_bytes)] {
        assert_eq!(
            fs::read(collector.path().join(backend).join("public-homebrew.json")).unwrap(),
            bytes
        );
    }
    let (stale, _) = produce("metal", "1.2.2");
    for (mac, linux) in [
        ("", cuda.as_str()),
        (&metal, ""),
        (&stale, &cuda),
        (&metal, "!"),
    ] {
        assert!(!collect(mac, linux, tempfile::tempdir().unwrap().path())
            .status
            .success());
    }
}
