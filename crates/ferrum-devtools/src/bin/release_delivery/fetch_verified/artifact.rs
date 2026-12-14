//! Reuse the verified byte cache for a manual release transfer. Never send
//! GitHub credentials to the signed storage URL or interpret ZIP contents here.
use super::{fetch_from, FetchArgs};
use clap::Args;
use reqwest::{header::LOCATION, redirect::Policy, Client, RequestBuilder, StatusCode, Url};
use serde::Deserialize;
use std::{path::PathBuf, time::Duration};

#[derive(Args, Debug)]
pub struct ArtifactArgs {
    /// Original Ferrum Actions run (not the resume run).
    #[arg(long)]
    run_id: u64,
    #[arg(long)]
    candidate_sha: String,
    #[arg(long)]
    artifact_id: u64,
    /// Exact name from the producer, including any staging label.
    #[arg(long)]
    name: String,
    #[arg(long)]
    cache_dir: PathBuf,
    /// New ZIP location outside the digest cache. Never overwrites existing files.
    #[arg(long)]
    output: PathBuf,
    /// Transfer deadline after metadata lookup (separate 30s timeout).
    /// Includes cache verification and publication.
    #[arg(long, default_value_t = 600)]
    timeout_secs: u64,
}

#[derive(Debug, Deserialize)]
struct Metadata {
    id: u64,
    name: String,
    expired: bool,
    digest: String,
    workflow_run: Origin,
}

#[derive(Debug, Deserialize)]
struct Origin {
    id: u64,
    head_sha: String,
    repository_id: u64,
    head_repository_id: u64,
}

fn hex(value: &str, length: usize) -> bool {
    value.len() == length
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

impl Metadata {
    fn expected_digest(&self, args: &ArtifactArgs) -> Result<&str, String> {
        let origin = &self.workflow_run;
        if self.expired
            || self.id != args.artifact_id
            || self.name != args.name
            || origin.id != args.run_id
            || origin.head_sha != args.candidate_sha
            || !hex(&origin.head_sha, 40)
            || origin.repository_id == 0
            || origin.repository_id != origin.head_repository_id
        {
            return Err(
                "expired artifact or wrong artifact ID, name, source run, repository or candidate"
                    .into(),
            );
        }
        self.digest
            .strip_prefix("sha256:")
            .filter(|s| hex(s, 64))
            .ok_or_else(|| "Actions artifact is missing its SHA-256".into())
    }
}

pub(super) struct ArtifactSource {
    client: Client,
    endpoint: String,
    token: String,
}

impl ArtifactSource {
    fn request(&self, suffix: &str) -> RequestBuilder {
        self.client
            .get(format!("{}{suffix}", self.endpoint))
            .header("Accept", "application/vnd.github+json")
            .bearer_auth(&self.token)
    }

    async fn metadata(&self) -> Result<Metadata, String> {
        let mut response = self
            .request("")
            .send()
            .await
            .map_err(|_| "could not read GitHub artifact metadata")?;
        if response.status() != StatusCode::OK {
            return Err(format!(
                "GitHub artifact metadata returned HTTP {}",
                response.status()
            ));
        }
        let mut bytes = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|_| "incomplete artifact metadata")?
        {
            if bytes.len() + chunk.len() > 64 * 1024 {
                return Err("GitHub artifact metadata exceeds 64 KiB".into());
            }
            bytes.extend_from_slice(&chunk);
        }
        serde_json::from_slice(&bytes).map_err(|_| "invalid GitHub artifact metadata".into())
    }

    pub(super) async fn signed_url(&self) -> Result<Url, String> {
        let response = self
            .request("/zip")
            .send()
            .await
            .map_err(|_| "could not request GitHub artifact URL")?;
        if response.status() != StatusCode::FOUND {
            return Err(format!(
                "expected GitHub artifact redirect, got HTTP {}",
                response.status()
            ));
        }
        response
            .headers()
            .get(LOCATION)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| Url::parse(value).ok())
            .filter(|url| {
                url.scheme() == "https"
                    && url.username().is_empty()
                    && url.password().is_none()
                    && url.fragment().is_none()
            })
            .ok_or_else(|| "missing or unsafe GitHub artifact redirect".into())
    }
}

pub async fn execute(args: ArtifactArgs) -> Result<(), String> {
    let source = ArtifactSource {
        client: Client::builder()
            .redirect(Policy::none())
            .user_agent("ferrum-release-delivery")
            .timeout(Duration::from_secs(30))
            .build()
            .map_err(|e| e.to_string())?,
        endpoint: format!(
            "https://api.github.com/repos/sizzlecar/ferrum-infer-rs/actions/artifacts/{}",
            args.artifact_id
        ),
        token: std::env::var("GITHUB_TOKEN")
            .ok()
            .filter(|token| !token.is_empty())
            .ok_or("fetch-artifact requires GITHUB_TOKEN with Actions read access")?,
    };
    let metadata = source.metadata().await?;
    let sha256 = metadata.expected_digest(&args)?.to_owned();
    let receipt = fetch_from(
        FetchArgs {
            url: source.endpoint.clone(),
            sha256,
            cache_dir: args.cache_dir,
            output: args.output,
            connect_timeout_secs: 15,
            read_timeout_secs: 30,
            timeout_secs: args.timeout_secs,
            max_attempts: 1,
        },
        Some(&source),
    )
    .await?;
    println!(
        "{}",
        serde_json::json!({
            "run_id":args.run_id,"candidate_sha":args.candidate_sha,
            "artifact_id":args.artifact_id,"name":args.name,"transfer":receipt
        })
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovery_never_replaces_a_previous_artifact() {
        let root = tempfile::tempdir().unwrap();
        let args = FetchArgs {
            url: "https://api.github.com/".into(),
            sha256: "c".repeat(64),
            cache_dir: root.path().join("cache"),
            output: root.path().join("plan.zip"),
            connect_timeout_secs: 1,
            read_timeout_secs: 1,
            timeout_secs: 1,
            max_attempts: 1,
        };
        std::fs::write(&args.output, b"previous").unwrap();
        assert!(super::super::prepare_paths(&args, false).is_err());
        assert_eq!(std::fs::read(&args.output).unwrap(), b"previous");
    }

    #[test]
    fn artifact_must_match_the_requested_origin_and_digest_before_cache_lookup() {
        let args = ArtifactArgs {
            run_id: 1,
            candidate_sha: "a".repeat(40),
            artifact_id: 2,
            name: "release-plan".into(),
            cache_dir: "cache".into(),
            output: "plan.zip".into(),
            timeout_secs: 60,
        };
        let good = serde_json::json!({
            "id":2,"name":"release-plan","expired":false,"digest":format!("sha256:{}", "b".repeat(64)),
            "workflow_run":{"id":1,"head_sha":args.candidate_sha,"repository_id":3,"head_repository_id":3}
        });
        let metadata: Metadata = serde_json::from_value(good.clone()).unwrap();
        assert_eq!(metadata.expected_digest(&args).unwrap(), "b".repeat(64));
        for (path, value) in [
            ("/id", serde_json::json!(7)),
            ("/name", serde_json::json!("another-plan")),
            ("/expired", serde_json::json!(true)),
            ("/digest", serde_json::json!("sha256:123")),
            ("/workflow_run/id", serde_json::json!(9)),
            ("/workflow_run/head_sha", serde_json::json!("b".repeat(40))),
            ("/workflow_run/head_repository_id", serde_json::json!(5)),
        ] {
            let mut bad = good.clone();
            *bad.pointer_mut(path).unwrap() = value;
            let metadata: Metadata = serde_json::from_value(bad).unwrap();
            assert!(metadata.expected_digest(&args).is_err(), "{path}");
        }
    }
}
