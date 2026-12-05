use super::{Client, Instant, Observation, Request, Result};
use crate::input::{read_bounded, sha256, write_json_atomic};
use base64::{engine::general_purpose::STANDARD, Engine};
use reqwest::{
    multipart::{Form, Part},
    Url,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::BTreeSet, path::Path};

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Workflow {
    request_sha256: String,
    prompt: Value,
    upload_ports: Vec<Port>,
    output_node: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Port {
    node: String,
    input: String,
    /// When supplied, fetch these bytes inside the timed operation. The request's
    /// data URL is the frozen reference used to validate length and SHA-256.
    #[serde(default)]
    source_url: Option<String>,
    #[serde(skip)]
    expected_source: Option<(usize, String)>,
}

impl Workflow {
    pub fn load(path: &Path, identity: &str, request: &Value, limit: usize) -> Result<Self> {
        let mut flow: Self = serde_json::from_slice(&read_bounded(path, limit)?)?;
        let references = media_references(request)?;
        if flow.request_sha256 != identity || flow.upload_ports.len() != references.len() {
            return Err("ComfyUI workflow request hash or number of upload ports differs".into());
        }
        let outputs = flow
            .prompt
            .as_object()
            .ok_or("expected ComfyUI API prompt nodes")?;
        if !outputs.contains_key(&flow.output_node) {
            return Err("ComfyUI output node missing from prompt".into());
        }
        let mut ports = BTreeSet::new();
        for (port, (_, _, encoded)) in flow.upload_ports.iter_mut().zip(references) {
            if let Some(source) = &port.source_url {
                let url = Url::parse(source).map_err(|_| "invalid ComfyUI media source URL")?;
                if !matches!(url.scheme(), "http" | "https")
                    || url.host_str().is_none()
                    || !url.username().is_empty()
                    || url.password().is_some()
                    || url.fragment().is_some()
                {
                    return Err(
                        "expected HTTP(S) media source without credentials or fragment".into(),
                    );
                }
                let bytes = STANDARD.decode(encoded)?;
                if bytes.is_empty() {
                    return Err("empty reference for a remote ComfyUI media source".into());
                }
                port.expected_source = Some((bytes.len(), sha256(&bytes)));
            }
            if !ports.insert((&port.node, &port.input))
                || !flow.prompt[&port.node]["inputs"][&port.input].is_string()
            {
                return Err("ComfyUI media port is absent, duplicated or not a filename".into());
            }
        }
        Ok(flow)
    }

    pub(super) async fn execute(
        &self,
        client: &Client,
        request: &Request,
        output: &Path,
        start: Instant,
        observation: &mut Observation,
    ) -> Result<()> {
        let mut prompt = self.prompt.clone();
        for ((mime, ext, encoded), port) in media_references(&request.body)?
            .into_iter()
            .zip(&self.upload_ports)
        {
            let (bytes, digest) = match (&port.source_url, &port.expected_source) {
                (Some(url), Some((len, hash))) => {
                    let bytes = fetch_reference(&client.media_http, url, *len, hash).await?;
                    (bytes, hash.clone())
                }
                (None, None) => {
                    let bytes = STANDARD.decode(encoded)?;
                    let hash = sha256(&bytes);
                    (bytes, hash)
                }
                _ => return Err("unverified ComfyUI media source".into()),
            };
            let name = format!("{digest}.{ext}");
            let part = Part::bytes(bytes).file_name(name).mime_str(mime)?;
            let form = Form::new()
                .part("image", part)
                .text("type", "input")
                .text("subfolder", "ferrum-benchmark");
            let response = client
                .http
                .post(client.endpoint.join("/upload/image")?)
                .multipart(form)
                .send()
                .await?;
            let upload = client.json(response).await?;
            let name = upload["name"]
                .as_str()
                .ok_or("missing uploaded media name")?;
            let folder = upload["subfolder"]
                .as_str()
                .ok_or("missing uploaded media subfolder")?;
            if name.is_empty()
                || name.contains(['/', '\\'])
                || upload["type"] != "input"
                || folder != "ferrum-benchmark"
            {
                return Err("ComfyUI upload receipt differs from input destination".into());
            }
            prompt[&port.node]["inputs"][&port.input] = json!(format!("{folder}/{name}"));
        }
        observation.remote_terminal_unknown = true;
        let response = client
            .http
            .post(client.endpoint.join("/prompt")?)
            .json(&json!({"prompt":prompt}))
            .send()
            .await?;
        if response.status().is_client_error() {
            observation.remote_terminal_unknown = false;
        }
        let receipt = client.json(response).await?;
        observation.submission_seconds = Some(start.elapsed().as_secs_f64());
        observation.last_job = Some(receipt.clone());
        let id = receipt["prompt_id"]
            .as_str()
            .ok_or("ComfyUI returned no prompt ID")?;
        let mut history_url = client.endpoint.join("/history/")?;
        history_url
            .path_segments_mut()
            .map_err(|_| "invalid history endpoint")?
            .pop_if_empty()
            .push(id);
        if id.is_empty()
            || !id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            return Err("ComfyUI returned an invalid prompt ID".into());
        }
        observation.job_id = Some(id.to_owned());
        if let Err(error) =
            write_json_atomic(&output.with_extension("submission.json"), &receipt).await
        {
            observation.evidence_error = Some(error.to_string());
            return Err(error);
        }
        loop {
            let history = client
                .json(client.http.get(history_url.clone()).send().await?)
                .await?;
            observation.polls += 1;
            if let Some(record) = history.get(id) {
                let status = &record["status"];
                observation.last_job = Some(status.clone());
                if status["status_str"] == "error" || status["completed"] == true {
                    observation.terminal_observed_seconds = Some(start.elapsed().as_secs_f64());
                    observation.remote_terminal_unknown = false;
                    if status["status_str"] != "success" {
                        return Err(format!("ComfyUI execution failed: {status}").into());
                    }
                    let node = &record["outputs"][&self.output_node];
                    let files = node["images"]
                        .as_array()
                        .ok_or("ComfyUI video output missing")?;
                    let [file] = files.as_slice() else {
                        return Err("expected one ComfyUI video output".into());
                    };
                    let filename = file["filename"].as_str().ok_or("output filename missing")?;
                    let subfolder = file["subfolder"]
                        .as_str()
                        .ok_or("output subfolder missing")?;
                    if file["type"] != "output" || !filename.to_ascii_lowercase().ends_with(".mp4")
                    {
                        return Err("ComfyUI output is not a saved MP4".into());
                    }
                    let mut url = client.endpoint.join("/view")?;
                    url.query_pairs_mut()
                        .append_pair("type", "output")
                        .append_pair("filename", filename)
                        .append_pair("subfolder", subfolder);
                    return client
                        .download_from(client.http.get(url), output, start, observation)
                        .await;
                }
            }
            tokio::time::sleep(client.poll_interval).await;
        }
    }
}

async fn fetch_reference(
    client: &reqwest::Client,
    url: &str,
    expected_len: usize,
    expected_sha: &str,
) -> Result<Vec<u8>> {
    let mut response = client.get(url).send().await.map_err(|e| e.without_url())?;
    if !response.status().is_success() {
        return Err(format!("media source returned HTTP {}", response.status()).into());
    }
    if response
        .content_length()
        .is_some_and(|n| n != expected_len as u64)
    {
        return Err("media source Content-Length differs from frozen input".into());
    }
    let mut bytes = Vec::with_capacity(expected_len);
    while let Some(chunk) = response.chunk().await.map_err(|e| e.without_url())? {
        if chunk.len() > expected_len - bytes.len() {
            return Err("media source exceeds frozen input length".into());
        }
        bytes.extend_from_slice(&chunk);
    }
    if bytes.len() != expected_len || sha256(&bytes) != expected_sha {
        return Err("media source differs from frozen input".into());
    }
    Ok(bytes)
}

fn media_references(request: &Value) -> Result<Vec<(&str, &str, &str)>> {
    let mut media = Vec::new();
    if let Some(references) = request.get("references") {
        for reference in references
            .as_array()
            .ok_or("media references must be an array")?
        {
            media.push(media_data(
                reference["type"].as_str(),
                reference["data_url"].as_str(),
            )?);
        }
    }
    if let Some(image) = crate::input::continuation(request)? {
        media.push(media_data(Some("image"), Some(image))?);
    }
    Ok(media)
}

fn media_data<'a>(
    kind: Option<&str>,
    data_url: Option<&'a str>,
) -> Result<(&'a str, &'static str, &'a str)> {
    let (mime, encoded) = data_url
        .and_then(|s| s.strip_prefix("data:"))
        .and_then(|s| s.split_once(";base64,"))
        .ok_or("expected base64 data URL for ComfyUI upload")?;
    let extension = match (kind, mime) {
        (Some("image"), "image/png") => "png",
        (Some("image"), "image/jpeg") => "jpg",
        (Some("image"), "image/webp") => "webp",
        (Some("video"), "video/mp4") => "mp4",
        (Some("video"), "video/webm") => "webm",
        (Some("video"), "video/quicktime") => "mov",
        _ => return Err("unsupported or mismatched media type for ComfyUI upload".into()),
    };
    Ok((mime, extension, encoded))
}

#[cfg(test)]
mod source_tests {
    use super::*;

    #[tokio::test]
    async fn a_changed_public_reference_is_rejected_before_upload() {
        let (origin, server) = super::super::tests::mock(vec![
            ("200 OK", "wrong", std::time::Duration::ZERO),
            ("200 OK", "A", std::time::Duration::ZERO),
        ])
        .await;
        let url = origin.endpoint.as_str();
        let hash = sha256(b"B");
        for expected in ["Content-Length", "differs from frozen input"] {
            let err = fetch_reference(&origin.media_http, url, 1, &hash)
                .await
                .unwrap_err();
            assert!(err.to_string().contains(expected), "{err}");
        }
        assert_eq!(server.await.unwrap().len(), 2);
    }
}
