use super::super::{Job, Step, SUBMISSION_JOB, SUBMISSION_UPLOAD};
use super::verify_log;
use serde_json::json;

const LOG: &str = "2026-09-06T00:00:04.1200000Z ##[group]Run actions/upload-artifact@v4
2026-09-06T00:00:04.1300000Z with:
2026-09-06T00:00:04.1400000Z   name: backend-numerics-metal
2026-09-06T00:00:04.1500000Z ##[endgroup]
2026-09-06T00:00:05.2500000Z SHA256 digest of uploaded artifact zip is 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
2026-09-06T00:00:05.2600000Z Finalizing artifact upload
2026-09-06T00:00:06.3700000Z Artifact backend-numerics-metal.zip successfully finalized. Artifact ID 91
2026-09-06T00:00:06.3800000Z Artifact backend-numerics-metal has been successfully uploaded! Final size is 123 bytes. Artifact ID is 91
2026-09-06T00:00:06.3900000Z Artifact download URL: https://github.com/owner/repo/actions/runs/17/artifacts/91
";

fn verify(log: &str) -> Result<(), String> {
    let metadata = json!({
        "id":91, "name":"backend-numerics-metal", "size_in_bytes":123,
        "digest":format!("sha256:{}", "0123456789abcdef".repeat(4)),
        "workflow_run":{"id":17}
    });
    let job = Job {
        id: 21,
        run_id: 17,
        run_attempt: 1,
        head_sha: "a".repeat(40),
        name: SUBMISSION_JOB.into(),
        status: "completed".into(),
        conclusion: Some("success".into()),
        started_at: Some("2026-09-06T00:00:00Z".into()),
        completed_at: Some("2026-09-06T00:00:10Z".into()),
        steps: vec![Step {
            name: SUBMISSION_UPLOAD.into(),
            number: 2,
            status: "completed".into(),
            conclusion: Some("success".into()),
            started_at: Some("2026-09-06T00:00:04Z".into()),
            completed_at: Some("2026-09-06T00:00:06Z".into()),
        }],
    };
    verify_log(log.as_bytes(), "owner/repo", &metadata, &job)
}

#[test]
fn receipt_requires_one_complete_upload_in_the_producer_step() {
    verify(LOG).unwrap();
    verify(&format!(
        "\u{feff}{LOG}2026-09-06T00:00:06.4Z Post job cleanup.\r\n"
    ))
    .unwrap();
    for field in [
        "Run actions/upload-artifact",
        "  name:",
        "SHA256 digest",
        "successfully finalized",
        "Final size is",
        "Artifact download URL",
    ] {
        let line = LOG
            .split_inclusive('\n')
            .find(|line| line.contains(field))
            .unwrap();
        assert!(verify(&LOG.replace(line, "")).is_err(), "missing {field}");
        assert!(
            verify(&LOG.replace(line, &line.repeat(2))).is_err(),
            "duplicate {field}"
        );
    }
}

#[test]
fn receipt_rejects_conflicting_identity_and_cross_step_records() {
    for (from, to) in [
        ("upload-artifact@v4", "other-action@v4"),
        (
            "name: backend-numerics-metal",
            "name: backend-numerics-cuda",
        ),
        ("metal.zip", "cuda.zip"),
        ("metal has", "cuda has"),
        ("zip is 0", "zip is f"),
        ("ID 91", "ID 92"),
        ("ID is 91", "ID is 92"),
        ("123 bytes", "124 bytes"),
        ("owner/repo", "other/repo"),
        ("runs/17", "runs/18"),
        ("artifacts/91", "artifacts/92"),
        ("04.1200000Z", "03.1200000Z"),
        ("06.3900000Z", "07.3900000Z"),
        ("05.2500000Z", "06.4500000Z"),
        ("Finalizing artifact upload", "##[group]Run another action"),
    ] {
        assert!(verify(&LOG.replace(from, to)).is_err(), "accepted {to}");
    }
}
