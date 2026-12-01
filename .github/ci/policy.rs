//! Small CI policy tool. Built directly with rustc so planning and the final
//! required check do not compile Ferrum or download Cargo dependencies.
use std::{
    env,
    io::{self, Read, Write},
    process::ExitCode,
};

pub mod checks;
pub mod release_reuse;
mod reuse;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scope {
    Docs,
    Code,
}

impl Scope {
    fn parse(value: &str) -> Result<Self, String> {
        match value {
            "docs" => Ok(Self::Docs),
            "code" => Ok(Self::Code),
            _ => Err(format!("unknown change scope: {value:?}")),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Docs => "docs",
            Self::Code => "code",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    Success,
    Skipped,
    Failure,
    Cancelled,
}

impl Outcome {
    fn parse(value: &str) -> Result<Self, String> {
        match value {
            "success" => Ok(Self::Success),
            "skipped" => Ok(Self::Skipped),
            "failure" => Ok(Self::Failure),
            "cancelled" => Ok(Self::Cancelled),
            _ => Err(format!("unknown job result: {value:?}")),
        }
    }
}

fn has_safe_segments(relative: &str) -> bool {
    !relative.is_empty()
        && relative
            .split('/')
            .all(|part| !part.is_empty() && !part.starts_with('.'))
}

fn is_documentation(path: &str) -> bool {
    if matches!(path, "README.md" | "README_zh.md" | "CHANGELOG.md") {
        return true;
    }
    if let Some(relative) = path.strip_prefix("docs/") {
        return relative.ends_with(".md") && has_safe_segments(relative);
    }
    if let Some(relative) = path.strip_prefix("assets/") {
        let is_image = [".svg", ".png", ".jpg", ".jpeg", ".webp", ".gif"]
            .iter()
            .any(|ext| relative.ends_with(ext));
        return is_image && has_safe_segments(relative);
    }
    false
}

fn classify(input: &[u8]) -> Scope {
    // git -z output must retain the final separator. Empty/truncated/unknown
    // input never authorizes skipping the code checks.
    let Some(paths) = input.strip_suffix(&[0]) else {
        return Scope::Code;
    };
    let Ok(paths) = std::str::from_utf8(paths) else {
        return Scope::Code;
    };
    if paths
        .split('\0')
        .all(|path| !path.is_empty() && is_documentation(path))
    {
        Scope::Docs
    } else {
        Scope::Code
    }
}

const REQUIRED_JOBS: [&str; 5] = [
    "CPU",
    "Metal",
    "CUDA",
    "GPU runtime",
    "Windows MSVC contracts",
];

fn aggregate(prepare: &str, scope: &str, jobs: [&str; REQUIRED_JOBS.len()]) -> Result<(), String> {
    if Outcome::parse(prepare)? != Outcome::Success {
        return Err(format!("prepare must succeed, got {prepare:?}"));
    }
    if scope.starts_with("v1:") {
        return checks::Plan::parse(scope)?.aggregate(jobs);
    }
    let expected = match Scope::parse(scope)? {
        Scope::Docs => Outcome::Skipped,
        Scope::Code => Outcome::Success,
    };
    for (name, value) in REQUIRED_JOBS.into_iter().zip(jobs) {
        let actual = Outcome::parse(value).map_err(|error| format!("{name}: {error}"))?;
        if actual != expected {
            return Err(format!(
                "{scope} changes require {name}={expected:?}, got {actual:?}"
            ));
        }
    }
    Ok(())
}

fn run(args: &[String]) -> Result<(), String> {
    match args {
        [command] if command == "plan" || command == "full-plan" || command == "release-plan" => {
            let required = if command != "plan" { checks::Checks::ALL } else {
                let mut input = Vec::new();
                io::stdin().read_to_end(&mut input).map_err(|e| e.to_string())?;
                checks::affected(&input)
            };
            let mut plan = checks::Plan::fresh(required);
            let mut notes = Vec::new();
            let mut release = None;
            if command == "release-plan" {
                let selected = release_reuse::from_environment(&mut notes).unwrap_or_else(|error| {
                    notes.clear();
                    notes.push(format!("Prior release evidence unavailable; run fresh checks: {error}."));
                    release_reuse::ReleasePlan::fresh()
                });
                plan = selected.plan;
                release = Some(selected);
            }
            if command == "plan" && required.0 != 0 {
                if let Err(error) = reuse::reuse(&mut plan, &mut notes) {
                    plan = checks::Plan::fresh(required);
                    notes.clear();
                    notes.push(format!("Prior check evidence unavailable; run the required scope: {error}."));
                }
            }
            reuse::write_origin()?;
            if let Some(release) = release {
                release_reuse::save(&release)?;
                release_reuse::write_producer()?;
                println!("cpu_source_run_id={}", release.source(checks::Check::Cpu).map(|source| source.run_id.clone()).unwrap_or(env::var("GITHUB_RUN_ID").map_err(|_| "run ID missing")?));
            }
            if let Ok(path) = env::var("GITHUB_STEP_SUMMARY") {
                let mut summary = std::fs::OpenOptions::new().create(true).append(true).open(path).map_err(|e| e.to_string())?;
                writeln!(summary, "\nCI check plan: `{}`\n", plan.encode()).map_err(|e| e.to_string())?;
                for check in checks::Check::ALL {
                    let state = if plan.reused.has(check) { "reuse verified success" } else if plan.required.has(check) { "run" } else { "unaffected" };
                    writeln!(summary, "- {}: {state}", check.name()).map_err(|e| e.to_string())?;
                }
                for note in notes { writeln!(summary, "\n{note}").map_err(|e| e.to_string())?; }
            }
            plan.output();
            Ok(())
        }
        [command] if command == "classify" => {
            let mut input = Vec::new();
            io::stdin().read_to_end(&mut input).map_err(|e| format!("reading changed paths: {e}"))?;
            println!("{}", classify(&input).as_str());
            Ok(())
        }
        [command, prepare, scope, cpu, metal, cuda, gpu, windows] if command == "aggregate" => {
            eprintln!("prepare={prepare:?}, scope={scope:?}, CPU={cpu:?}, Metal={metal:?}, CUDA={cuda:?}, GPU runtime={gpu:?}, Windows MSVC contracts={windows:?}");
            aggregate(prepare, scope, [cpu, metal, cuda, gpu, windows])?;
            if scope.starts_with("v1:") {
                let accepted = checks::Plan::parse(scope)?;
                if accepted.reused.0 != 0 {
                    if env::var("RELEASE_CANDIDATE").is_ok_and(|value| !value.is_empty()) {
                        let directory = env::var("RUNNER_TEMP").map_err(|_| "RUNNER_TEMP missing")?;
                        let frozen = release_reuse::ReleasePlan::parse(&std::fs::read_to_string(std::path::Path::new(&directory).join("ci-plan/release-plan.txt")).map_err(|e| e.to_string())?)?;
                        if frozen.plan != accepted { return Err("frozen release plan differs from selected checks".into()); }
                        release_reuse::verify(&frozen, &env::var("GITHUB_REPOSITORY").map_err(|_| "repository missing")?, &env::var("GITHUB_RUN_ID").map_err(|_| "run missing")?, env::var("GITHUB_RUN_ATTEMPT").map_err(|_| "attempt missing")?.parse().map_err(|_| "invalid attempt")?, ".")?;
                        return Ok(());
                    }
                    // A source job may have been rerun since prepare. Recheck
                    // the latest outcomes before admitting its earlier success.
                    let mut current = checks::Plan::fresh(accepted.required);
                    let mut notes = Vec::new();
                    let result = reuse::reuse(&mut current, &mut notes);
                    for note in notes {
                        eprintln!("CI evidence: {note}");
                    }
                    result?;
                    if current.reused.0 & accepted.reused.0 != accepted.reused.0 {
                        return Err("a reused check no longer has valid successful evidence; rerun the CI plan".into());
                    }
                }
            }
            Ok(())
        }
        _ => Err("usage: policy classify < changed-paths.z; policy aggregate PREPARE SCOPE CPU METAL CUDA GPU WINDOWS".to_owned()),
    }
}

fn main() -> ExitCode {
    match run(&env::args().skip(1).collect::<Vec<_>>()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("CI policy: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_docs_can_skip_code_checks() {
        assert_eq!(
            classify(b"README.md\0README_zh.md\0CHANGELOG.md\0docs/guide.md\0docs/nested/guide with spaces.md\0assets/benchmarks/rtx5090-highlights.svg\0assets/demo.png\0"),
            Scope::Docs
        );
    }

    #[test]
    fn code_fixtures_configuration_and_unknown_paths_require_code_checks() {
        for path in [
            "crates/ferrum-engine/src/lib.rs",
            "crates/ferrum-server/tests/fixture.md",
            "Cargo.lock",
            ".github/workflows/ci.yml",
            "AGENTS.md",
            "docs/sample.json",
            "README.MD",
            "docs/.hidden.md",
            "docs/../crates/fixture.md",
            "docs//guide.md",
            "/docs/guide.md",
            "assets/brand/inference.js",
            "assets/.hidden.svg",
            "assets/../crates/chart.svg",
            "assets//chart.svg",
            "/assets/chart.svg",
        ] {
            let mut paths = b"README.md\0".to_vec();
            paths.extend_from_slice(path.as_bytes());
            paths.push(0);
            assert_eq!(classify(&paths), Scope::Code, "{path}");
        }
    }

    #[test]
    fn incomplete_or_unknown_path_input_does_not_skip_checks() {
        for paths in [
            &b""[..],
            b"\0",
            b"README.md",
            b"README.md\0\0",
            b"README.md\0docs/guide.md",
            b"docs/\xff.md\0",
        ] {
            assert_eq!(classify(paths), Scope::Code, "{paths:?}");
        }
    }

    #[test]
    fn code_renamed_into_docs_still_requires_code_checks() {
        // --no-renames emits both the removed source and added destination.
        assert_eq!(
            classify(b"crates/fixture.md\0docs/fixture.md\0"),
            Scope::Code
        );
        assert_eq!(classify(b"docs/old.md\0docs/new.md\0"), Scope::Docs);
    }

    #[test]
    fn accepts_successful_code_and_expected_documentation_skips() {
        assert!(aggregate("success", "code", ["success"; REQUIRED_JOBS.len()]).is_ok());
        assert!(aggregate("success", "docs", ["skipped"; REQUIRED_JOBS.len()]).is_ok());
    }

    #[test]
    fn every_required_job_must_have_its_expected_result() {
        for (scope, expected) in [("code", "success"), ("docs", "skipped")] {
            for index in 0..REQUIRED_JOBS.len() {
                for wrong in [
                    "success",
                    "skipped",
                    "failure",
                    "cancelled",
                    "neutral",
                    "",
                    "unknown",
                ] {
                    if wrong == expected {
                        continue;
                    }
                    let mut jobs = [expected; REQUIRED_JOBS.len()];
                    jobs[index] = wrong;
                    assert!(
                        aggregate("success", scope, jobs).is_err(),
                        "{scope}: {jobs:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn failed_prepare_and_unknown_scope_cannot_be_hidden_by_skipped_jobs() {
        for prepare in ["failure", "cancelled", "skipped", "neutral", "", "unknown"] {
            assert!(aggregate(prepare, "docs", ["skipped"; REQUIRED_JOBS.len()]).is_err());
            assert!(aggregate(prepare, "code", ["success"; REQUIRED_JOBS.len()]).is_err());
        }
        for scope in ["", "unknown", "docs\n"] {
            assert!(aggregate("success", scope, ["success"; REQUIRED_JOBS.len()]).is_err());
            assert!(aggregate("success", scope, ["skipped"; REQUIRED_JOBS.len()]).is_err());
        }
    }
}
