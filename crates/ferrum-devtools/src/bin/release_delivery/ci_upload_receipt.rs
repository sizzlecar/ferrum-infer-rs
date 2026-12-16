//! Cross-check a late numerical artifact registration against the original
//! producer's upload action. Never echo the job log in release diagnostics.
use super::{interval, step, timestamp, Job, SUBMISSION_UPLOAD};
use serde_json::Value;

const ACTION: &str = "##[group]Run actions/upload-artifact@v4";
const DIGEST: &str = "SHA256 digest of uploaded artifact zip is ";

pub(super) fn verify_log(
    bytes: &[u8],
    repo: &str,
    metadata: &Value,
    job: &Job,
) -> Result<(), String> {
    let upload = step(job, SUBMISSION_UPLOAD)?;
    let (start, end) = interval(upload.started_at.as_deref(), upload.completed_at.as_deref())?;
    let name = metadata["name"].as_str().ok_or("missing artifact name")?;
    let id = metadata["id"].as_u64().ok_or("missing artifact ID")?;
    let size = metadata["size_in_bytes"]
        .as_u64()
        .ok_or("missing artifact size")?;
    let digest = metadata["digest"]
        .as_str()
        .and_then(|d| d.strip_prefix("sha256:"))
        .ok_or("missing numerical artifact digest")?;
    let expected = [
        ACTION.to_owned(),
        "with:".to_owned(),
        format!("  name: {name}"),
        "##[endgroup]".to_owned(),
        format!("{DIGEST}{digest}"),
        format!("Artifact {name}.zip successfully finalized. Artifact ID {id}"),
        format!("Artifact {name} has been successfully uploaded! Final size is {size} bytes. Artifact ID is {id}"),
        format!("Artifact download URL: https://github.com/{repo}/actions/runs/{}/artifacts/{id}", job.run_id),
    ];
    let log = std::str::from_utf8(bytes).map_err(|_| "invalid CI job log encoding")?;
    let mut receipt = expected.iter().map(String::as_str);
    let mut previous = None;
    for line in log.trim_start_matches('\u{feff}').lines() {
        let Some((time, message)) = line.split_once(' ') else {
            continue;
        };
        if previous.is_none() && message != ACTION {
            continue;
        }
        // Each job contains other steps. The action group covers its inputs,
        // while the digest and finalization records follow the endgroup.
        let marker = message.starts_with("##[group]")
            || matches!(message, "with:" | "##[endgroup]" | "Post job cleanup.")
            || message.starts_with("  name:")
            || message.starts_with(DIGEST)
            || message.starts_with("Artifact download URL:")
            || (message.starts_with("Artifact ") && message.contains("Artifact ID"));
        if !marker {
            continue;
        }
        let at = timestamp(time)?;
        if !(start..=end).contains(&at.timestamp()) {
            continue;
        }
        if receipt.len() == 0 && message == "Post job cleanup." {
            continue;
        }
        if previous.is_some_and(|last| at < last) || receipt.next() != Some(message) {
            return Err(format!(
                "conflicting upload receipt for {name} in job {}",
                job.id
            ));
        }
        previous = Some(at);
    }
    if receipt.next().is_some() {
        return Err(format!(
            "incomplete upload receipt for {name} in job {}",
            job.id
        ));
    }
    Ok(())
}

#[cfg(test)]
#[path = "ci_upload_receipt_tests.rs"]
mod tests;
