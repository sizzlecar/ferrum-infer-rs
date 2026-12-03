use super::{
    internal,
    registry::{Snapshot, Status},
    ServerError,
};
use ferrum_engine::video_generation::{VideoDurationGeometry, VideoOutputGeometry};
use ferrum_output::mp4::VideoAudioSpec;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use uuid::Uuid;

/// Older persisted jobs predate wire-format and geometry metadata.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct Presentation {
    pub sdk: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(super) queued: bool,
    model: String,
    size: String,
    seconds: String,
    /// Stored inside extensible, non-wire metadata so older jobs-v1 readers can roll back.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) publication: Option<super::registry::ObjectPublication>,
}
impl Presentation {
    pub(super) fn new(
        model: &str,
        output: VideoAudioSpec,
        sdk: bool,
        geometry: VideoDurationGeometry,
    ) -> Self {
        Self::from_geometry(model, output.into(), sdk, geometry)
    }

    pub(super) fn from_geometry(
        model: &str,
        output: VideoOutputGeometry,
        sdk: bool,
        geometry: VideoDurationGeometry,
    ) -> Self {
        let seconds = geometry.seconds(output.frames, output.frame_rate);
        Self {
            sdk,
            queued: false,
            model: model.to_owned(),
            size: format!("{}x{}", output.width, output.height),
            seconds: seconds.to_string(),
            publication: None,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::axum_server) struct ListQuery {
    pub after: Option<Uuid>,
    pub limit: Option<usize>,
    pub(super) order: Option<Order>,
}
#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Order {
    Asc,
    Desc,
}

pub(super) fn view(snapshot: Snapshot, sdk: bool) -> Result<Value, ServerError> {
    let mut value = serde_json::to_value(&snapshot).map_err(internal)?;
    let data = value
        .as_object_mut()
        .expect("snapshot serializes as an object");
    data.remove("presentation");
    if !sdk {
        return Ok(value);
    }
    data.insert("object".into(), json!("video"));
    data.insert(
        "progress".into(),
        json!(if snapshot.status == Status::Completed {
            100
        } else {
            0
        }),
    );
    data.insert(
        "completed_at".into(),
        json!(snapshot
            .finished_at
            .filter(|_| snapshot.status == Status::Completed)),
    );
    if let Some(meta) = &snapshot.presentation {
        data.insert("model".into(), json!(meta.model));
        data.insert("size".into(), json!(meta.size));
        data.insert("seconds".into(), json!(meta.seconds));
    }
    if snapshot.status == Status::Cancelled {
        data.insert("status".into(), json!("failed"));
        data.insert(
            "error".into(),
            json!({"code":"cancelled","message":"Video generation was cancelled"}),
        );
    } else if let Some(error) = snapshot.error {
        data.insert(
            "error".into(),
            json!({"code":"video_generation_failed","message":error}),
        );
    }
    Ok(value)
}
