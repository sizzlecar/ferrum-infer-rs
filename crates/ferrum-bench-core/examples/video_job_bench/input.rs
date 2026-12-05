use super::{Arguments, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

pub fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub fn file_sha256(path: &Path) -> Result<String> {
    use std::io::Read;
    let mut input = std::fs::File::open(path)?;
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 65536];
    loop {
        let count = input.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
    }
    Ok(format!("{:x}", hash.finalize()))
}

pub async fn write_json_atomic(path: &Path, value: &impl Serialize) -> Result<()> {
    let temporary = path.with_extension("json.tmp");
    tokio::fs::write(&temporary, serde_json::to_vec_pretty(value)?).await?;
    tokio::fs::rename(&temporary, path).await?;
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Expected {
    pub width: u64,
    pub height: u64,
    pub frames: u64,
    pub fps: f64,
}

pub(super) fn continuation(body: &Value) -> Result<Option<&str>> {
    match body.pointer("/motion_control/continue_motion") {
        None | Some(Value::Null) => Ok(None),
        Some(value) => Ok(Some(
            value
                .as_str()
                .ok_or("continue_motion must be a PNG data URL")?,
        )),
    }
}

impl Expected {
    fn from_request(body: &Value) -> Result<Self> {
        // Both public request forms declare the same geometry. Validate their
        // agreement rather than selecting behavior by server/model identity.
        let dimensions = match (body.get("width"), body.get("height")) {
            (None, None) => None,
            (Some(width), Some(height)) => Some((
                width.as_u64().ok_or("width must be an unsigned integer")?,
                height
                    .as_u64()
                    .ok_or("height must be an unsigned integer")?,
            )),
            _ => return Err("width and height must be declared together".into()),
        };
        let size = body
            .get("size")
            .map(|size| -> Result<(u64, u64)> {
                let size = size.as_str().ok_or("size must be WIDTHxHEIGHT")?;
                let (width, height) = size.split_once('x').ok_or("size must be WIDTHxHEIGHT")?;
                Ok((width.parse()?, height.parse()?))
            })
            .transpose()?;
        let (width, height) = match (dimensions, size) {
            (Some(dimensions), Some(size)) if dimensions != size => {
                return Err("explicit width/height and size disagree".into())
            }
            (Some(dimensions), _) | (_, Some(dimensions)) => dimensions,
            _ => return Err("request requires width/height or size".into()),
        };
        let value = Self {
            width,
            height,
            frames: body
                .get("num_frames")
                .and_then(Value::as_u64)
                .ok_or("request requires explicit num_frames")?
                .checked_sub(u64::from(continuation(body)?.is_some()))
                .ok_or("continuation requires a frame after the overlap")?,
            fps: body
                .get("fps")
                .and_then(Value::as_f64)
                .ok_or("request requires explicit fps")?,
        };
        if value.width == 0
            || value.height == 0
            || value.frames == 0
            || !value.fps.is_finite()
            || value.fps <= 0.0
        {
            return Err("dimensions, frames and fps must be positive".into());
        }
        Ok(value)
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Request {
    pub path: PathBuf,
    pub sha256: String,
    pub body: Value,
    pub expected: Expected,
    #[serde(skip)]
    pub comfy: Option<super::client::comfy::Workflow>,
}

#[derive(Serialize)]
pub struct ConfigIdentity {
    pub path: PathBuf,
    pub sha256: String,
    pub bytes: usize,
}

#[derive(Serialize)]
pub struct Inputs {
    pub provenance: Value,
    pub provenance_sha256: String,
    pub configurations: Vec<ConfigIdentity>,
    pub requests: Vec<Request>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warmup_request: Option<Request>,
}

pub(super) fn read_bounded(path: &Path, limit: usize) -> Result<Vec<u8>> {
    use std::io::Read;
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(limit as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        return Err(format!("{} exceeds {limit} bytes", path.display()).into());
    }
    Ok(bytes)
}

impl Inputs {
    pub fn for_phase(&self, phase: &str) -> &[Request] {
        if phase == "warmup" {
            if let Some(request) = &self.warmup_request {
                return std::slice::from_ref(request);
            }
        }
        &self.requests
    }

    pub fn load(arguments: &Arguments) -> Result<Self> {
        let provenance = read_bounded(&arguments.provenance, arguments.maximum_json_bytes)?;
        let load_request = |path: &PathBuf, workflow: Option<&PathBuf>| -> Result<Request> {
            let bytes = read_bounded(path, arguments.maximum_json_bytes)?;
            let body: Value = serde_json::from_slice(&bytes)?;
            if !body.is_object() {
                return Err("request JSON must be an object".into());
            }
            let identity = sha256(&bytes);
            let comfy = workflow
                .map(|path| {
                    super::client::comfy::Workflow::load(
                        path,
                        &identity,
                        &body,
                        arguments.maximum_json_bytes,
                    )
                })
                .transpose()?;
            Ok(Request {
                comfy,
                path: path.clone(),
                sha256: identity,
                expected: Expected::from_request(&body)?,
                body,
            })
        };
        let requests = arguments
            .request_json
            .iter()
            .enumerate()
            .map(|(index, path)| load_request(path, arguments.comfy_workflow.get(index)))
            .collect::<Result<Vec<_>>>()?;
        let warmup_request = arguments
            .warmup_request_json
            .as_ref()
            .map(|path| load_request(path, arguments.warmup_comfy_workflow.as_ref()))
            .transpose()?;
        if let Some(warmup) = &warmup_request {
            if requests.iter().any(|r| r.body == warmup.body) {
                return Err("dedicated warmup request matches a timed request".into());
            }
        }
        let configurations = arguments
            .server_config
            .iter()
            .chain(&arguments.comfy_workflow)
            .chain(&arguments.warmup_comfy_workflow)
            .map(|path| {
                let bytes = read_bounded(path, arguments.maximum_json_bytes)?;
                Ok(ConfigIdentity {
                    path: path.clone(),
                    sha256: sha256(&bytes),
                    bytes: bytes.len(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            provenance: serde_json::from_slice(&provenance)?,
            provenance_sha256: sha256(&provenance),
            configurations,
            requests,
            warmup_request,
        })
    }
}

impl Arguments {
    pub fn validate(&self) -> Result<()> {
        if self.concurrency.is_empty()
            || self.concurrency.contains(&0)
            || self.repetitions == 0
            || self.requests_per_repeat == 0
            || self.timeout_seconds == 0
            || self.poll_interval_ms == 0
            || self.validation_timeout_seconds == 0
            || self.maximum_artifact_bytes == 0
            || self.maximum_json_bytes == 0
            || !self.latency_slo_p99_seconds.is_finite()
            || self.latency_slo_p99_seconds <= 0.0
        {
            return Err("counts, limits and SLO must be positive and finite".into());
        }
        if !self.comfy_workflow.is_empty() && self.comfy_workflow.len() != self.request_json.len() {
            return Err(
                "pass one ComfyUI workflow for each request-json, in the same order".into(),
            );
        }
        if self.warmup_request_json.is_some()
            && (self.warmup_requests == 0
                || (!self.comfy_workflow.is_empty() && self.warmup_comfy_workflow.is_none()))
        {
            return Err("dedicated warmup requires positive warmup-requests and a matching workflow for a ComfyUI cell".into());
        }
        if self.output.exists() {
            return Err(
                "output directory already exists; choose a fresh artifact directory".into(),
            );
        }
        let unique: std::collections::BTreeSet<_> = self.concurrency.iter().collect();
        if unique.len() != self.concurrency.len() {
            return Err("concurrency values must be distinct".into());
        }
        if self
            .concurrency
            .iter()
            .any(|width| *width > self.requests_per_repeat)
        {
            return Err("requests-per-repeat must cover the largest client concurrency".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dedicated_warmup_uses_a_separate_payload_and_cannot_repeat_a_timed_request() {
        use clap::Parser;
        let directory = tempfile::tempdir().unwrap();
        let timed = directory.path().join("timed.json");
        let warm = directory.path().join("warm.json");
        let config = directory.path().join("config.json");
        std::fs::write(&config, "{}").unwrap();
        let mut body =
            serde_json::json!({"width":32,"height":16,"num_frames":5,"fps":24,"seed":31});
        std::fs::write(&timed, serde_json::to_vec(&body).unwrap()).unwrap();
        body["seed"] = 19.into();
        std::fs::write(&warm, serde_json::to_vec(&body).unwrap()).unwrap();
        let mut args = Arguments::try_parse_from([
            "bench",
            "--request-json",
            timed.to_str().unwrap(),
            "--warmup-request-json",
            warm.to_str().unwrap(),
            "--server-config",
            config.to_str().unwrap(),
            "--provenance",
            config.to_str().unwrap(),
            "--base-url",
            "http://127.0.0.1:1",
            "--output",
            directory.path().join("output").to_str().unwrap(),
        ])
        .unwrap();
        args.validate().unwrap();
        let input = Inputs::load(&args).unwrap();
        assert_eq!(input.for_phase("warmup")[0].body["seed"], 19);
        assert_eq!(input.for_phase("measurement")[0].body["seed"], 31);
        std::fs::write(
            &warm,
            serde_json::to_string_pretty(&input.requests[0].body).unwrap(),
        )
        .unwrap();
        assert!(Inputs::load(&args).is_err());
        args.warmup_request_json = None;
        let legacy = Inputs::load(&args).unwrap();
        assert_eq!(
            legacy.for_phase("warmup")[0].sha256,
            legacy.requests[0].sha256
        );
    }

    #[test]
    fn expected_requires_real_frame_count_not_rounded_seconds() {
        let body = serde_json::json!({"size":"832x480", "seconds":"5", "num_frames":124, "fps":24});
        assert_eq!(Expected::from_request(&body).unwrap().frames, 124);
        let mut missing = body;
        missing.as_object_mut().unwrap().remove("num_frames");
        assert!(Expected::from_request(&missing).is_err());
    }

    #[test]
    fn continuation_excludes_the_supplied_overlap_frame_from_the_delivered_media() {
        let mut body = serde_json::json!({"size":"480x832","fps":24,"num_frames":9,
            "motion_control":{"continue_motion":"data:image/png;base64,AA==","video_frame_offset":81}});
        assert_eq!(Expected::from_request(&body).unwrap().frames, 8);
        body["motion_control"]["continue_motion"] = Value::Null;
        assert_eq!(Expected::from_request(&body).unwrap().frames, 9);
    }

    #[test]
    fn explicit_dimensions_and_legacy_size_have_one_unambiguous_expected_geometry() {
        let mut body = serde_json::json!({"width":832,"height":480,"num_frames":124,"fps":24});
        let expected = Expected::from_request(&body).unwrap();
        assert_eq!(
            (
                expected.width,
                expected.height,
                expected.frames,
                expected.fps
            ),
            (832, 480, 124, 24.0)
        );
        body["size"] = serde_json::json!("832x480");
        assert!(Expected::from_request(&body).is_ok());
        body["size"] = serde_json::json!("480x832");
        assert!(Expected::from_request(&body).is_err());
        body.as_object_mut().unwrap().remove("width");
        assert!(Expected::from_request(&body).is_err());
    }

    #[tokio::test]
    async fn failed_atomic_report_update_preserves_previous_complete_report() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("report.json");
        write_json_atomic(&path, &serde_json::json!({"state":"active"}))
            .await
            .unwrap();
        std::fs::create_dir(path.with_extension("json.tmp")).unwrap();
        assert!(
            write_json_atomic(&path, &serde_json::json!({"state":"complete"}))
                .await
                .is_err()
        );
        let retained: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(retained["state"], "active");
    }
}
