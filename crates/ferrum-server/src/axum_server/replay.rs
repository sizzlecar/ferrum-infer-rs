//! Replay bundles, token evidence and generation failure diagnostics.

use super::*;

pub(super) fn write_chat_request_replay_bundle(
    state: &AppState,
    headers: &HeaderMap,
    openai_request: &ChatCompletionsRequest,
    inference_request: &InferenceRequest,
) -> std::result::Result<(), String> {
    let Some(root) = state.request_dump_dir.as_ref() else {
        return Ok(());
    };
    let request_id = inference_request.id.to_string();
    let bundle_dir = root.join(&request_id);
    fs::create_dir_all(&bundle_dir).map_err(|err| err.to_string())?;

    let sanitized_body = sanitized_chat_request_body(openai_request);
    let replay_body_path = bundle_dir.join("replay_body.json");
    write_json_value(&replay_body_path, &sanitized_body)?;
    let engine_replay_argv = replay_bundle_argv(&bundle_dir);
    let output_text_body = format!(
        "[server request replay emitted before response]\nsha256={}\nchars=0\n",
        sha256_hex(b"")
    );

    let request = serde_json::json!({
        "schema_version": OBSERVABILITY_PROFILE_SCHEMA_VERSION,
        "entrypoint": "serve",
        "request_id": request_id,
        "model": openai_request.model.clone(),
        "backend": "actual",
        "endpoint": "/v1/chat/completions",
        "method": "POST",
        "stream": openai_request.stream.unwrap_or(false),
        "actual_model_smoke": true,
        "sanitized": true,
        "http": {
            "method": "POST",
            "path": "/v1/chat/completions",
            "headers": sanitized_replay_headers(headers),
            "body": sanitized_body
        }
    });
    let files = [
        ("request.json", request),
        (
            "prompt_token_ids.json",
            serde_json::json!({
                "schema_version": OBSERVABILITY_PROFILE_SCHEMA_VERSION,
                "request_id": request_id,
                "model": openai_request.model.clone(),
                "tokenizer_or_model": openai_request.model.clone(),
                "token_ids": null,
                "token_count": null,
                "unavailable_reason": "server request replay captures the OpenAI body before prompt token ids are retained",
                "sanitized": true
            }),
        ),
        (
            "sampling_params.json",
            serde_json::json!({
                "schema_version": OBSERVABILITY_PROFILE_SCHEMA_VERSION,
                "request_id": request_id,
                "sampling_params": inference_request.sampling_params.clone(),
                "unavailable_reason": null
            }),
        ),
        (
            "runtime_effective_config.json",
            serde_json::json!({
                "schema_version": OBSERVABILITY_PROFILE_SCHEMA_VERSION,
                "request_id": request_id,
                "entrypoint": "serve",
                "endpoint": "/v1/chat/completions",
                "stream": openai_request.stream.unwrap_or(false),
                "request_dump_dir": root.to_string_lossy(),
                "sanitized": true
            }),
        ),
        (
            "backend_selection.json",
            serde_json::json!({
                "schema_version": OBSERVABILITY_PROFILE_SCHEMA_VERSION,
                "request_id": request_id,
                "backend": "actual",
                "model": openai_request.model.clone(),
                "actual_model_smoke": true
            }),
        ),
        (
            "output_token_ids.json",
            serde_json::json!({
                "schema_version": OBSERVABILITY_PROFILE_SCHEMA_VERSION,
                "request_id": request_id,
                "token_ids": [],
                "token_count": 0,
                "finish_reason": null,
                "unavailable_reason": "server request replay bundle is emitted at request admission in this WP9 slice"
            }),
        ),
        (
            "bad_output_scan.json",
            serde_json::json!({
                "schema_version": OBSERVABILITY_PROFILE_SCHEMA_VERSION,
                "request_id": request_id,
                "bad_output": false,
                "bad_text_count": 0,
                "reasons": [],
                "first_bad_text_span": null,
                "failure_kind": null,
                "output_chars": 0,
                "classified_output_sha256": sha256_hex(b""),
                "output_sha256": sha256_hex(output_text_body.as_bytes())
            }),
        ),
        (
            "replay.command.json",
            serde_json::json!({
                "schema_version": OBSERVABILITY_PROFILE_SCHEMA_VERSION,
                "request_id": request_id,
                "entrypoint": "serve",
                "command": replay_curl_command(&bundle_dir),
                "argv": replay_curl_argv(&bundle_dir),
                "bundle_dir": bundle_dir.to_string_lossy(),
                "requires_running_server": true,
                "engine_replay": {
                    "mode": "bundle_offline",
                    "requires_http_server": false,
                    "command": shell_command(&engine_replay_argv),
                    "argv": engine_replay_argv
                },
                "sanitized": true
            }),
        ),
    ];
    for (name, value) in files {
        write_json_value(&bundle_dir.join(name), &value)?;
    }
    fs::write(bundle_dir.join("output_text.txt"), output_text_body)
        .map_err(|err| err.to_string())?;
    Ok(())
}

pub(super) fn write_chat_request_failure_diagnostics(
    state: &AppState,
    request_id: &str,
    failure_kind: &str,
    phase: &str,
    error_kind: &str,
    message: &str,
    engine_status: Option<&EngineStatus>,
) -> std::result::Result<(), String> {
    let admission_summary = state
        .auto_config
        .as_ref()
        .map(|config| config.admission_summary_document());
    write_chat_request_failure_diagnostics_at_root(
        state.request_dump_dir.as_ref().map(|root| root.as_path()),
        admission_summary.as_ref(),
        engine_status,
        request_id,
        failure_kind,
        phase,
        error_kind,
        message,
    )
}

pub(super) fn write_chat_request_completion_replay_bundle(
    request_dump_dir: Option<&Path>,
    request_id: &str,
    output_text: &str,
    output_token_ids: &[TokenId],
    finish_reason: Option<&str>,
) -> std::result::Result<(), String> {
    let Some(root) = request_dump_dir else {
        return Ok(());
    };
    let bundle_dir = root.join(request_id);
    fs::create_dir_all(&bundle_dir).map_err(|err| err.to_string())?;
    let token_ids = output_token_ids
        .iter()
        .map(|token| token.get())
        .collect::<Vec<_>>();
    let output_text_body = format!(
        "[redacted actual output]\nsha256={}\nchars={}\n",
        sha256_hex(output_text.as_bytes()),
        output_text.chars().count()
    );
    write_json_value(
        &bundle_dir.join("output_token_ids.json"),
        &serde_json::json!({
            "schema_version": OBSERVABILITY_PROFILE_SCHEMA_VERSION,
            "request_id": request_id,
            "token_ids": token_ids,
            "token_count": output_token_ids.len(),
            "finish_reason": finish_reason,
            "unavailable_reason": null
        }),
    )?;
    write_json_value(
        &bundle_dir.join("bad_output_scan.json"),
        &bad_output_scan_json(request_id, output_text, None, output_text_body.as_bytes()),
    )?;
    fs::write(bundle_dir.join("output_text.txt"), output_text_body)
        .map_err(|err| err.to_string())?;
    Ok(())
}

pub(super) fn write_chat_prompt_token_evidence(
    request_dump_dir: Option<&Path>,
    request_id: &str,
    model: &str,
    execution_evidence: Option<&InferenceExecutionEvidence>,
) -> std::result::Result<(), String> {
    let (Some(root), Some(evidence)) = (request_dump_dir, execution_evidence) else {
        return Ok(());
    };
    let bundle_dir = root.join(request_id);
    fs::create_dir_all(&bundle_dir).map_err(|err| err.to_string())?;
    let prompt_token_ids = evidence
        .prompt_token_ids
        .iter()
        .map(|token| token.get())
        .collect::<Vec<_>>();
    write_json_value(
        &bundle_dir.join("prompt_token_ids.json"),
        &serde_json::json!({
            "schema_version": OBSERVABILITY_PROFILE_SCHEMA_VERSION,
            "request_id": request_id,
            "model": model,
            "tokenizer_or_model": model,
            "token_ids": prompt_token_ids,
            "token_count": evidence.prompt_token_ids.len(),
            "unavailable_reason": null,
            "sanitized": true
        }),
    )
}

pub(super) fn write_chat_request_failure_diagnostics_at_root(
    request_dump_dir: Option<&Path>,
    admission_summary: Option<&serde_json::Value>,
    engine_status: Option<&EngineStatus>,
    request_id: &str,
    failure_kind: &str,
    phase: &str,
    error_kind: &str,
    message: &str,
) -> std::result::Result<(), String> {
    let Some(root) = request_dump_dir else {
        return Ok(());
    };
    let bundle_dir = root.join(request_id);
    fs::create_dir_all(&bundle_dir).map_err(|err| err.to_string())?;
    let message = sanitize_diagnostic_text(message);
    let now = chrono::Utc::now();

    let bad_scan_path = bundle_dir.join("bad_output_scan.json");
    let mut bad_scan = fs::read_to_string(&bad_scan_path)
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .filter(|value| value.is_object())
        .unwrap_or_else(|| serde_json::json!({}));
    let bad_scan_obj = bad_scan
        .as_object_mut()
        .expect("bad scan fallback should be an object");
    bad_scan_obj.insert(
        "schema_version".to_string(),
        serde_json::json!(OBSERVABILITY_PROFILE_SCHEMA_VERSION),
    );
    bad_scan_obj.insert("request_id".to_string(), serde_json::json!(request_id));
    bad_scan_obj
        .entry("bad_output".to_string())
        .or_insert_with(|| serde_json::json!(false));
    bad_scan_obj
        .entry("bad_text_count".to_string())
        .or_insert_with(|| serde_json::json!(0));
    bad_scan_obj
        .entry("reasons".to_string())
        .or_insert_with(|| serde_json::json!([]));
    bad_scan_obj
        .entry("first_bad_text_span".to_string())
        .or_insert(serde_json::Value::Null);
    bad_scan_obj.insert("failure_kind".to_string(), serde_json::json!(failure_kind));
    bad_scan_obj.insert("failure_phase".to_string(), serde_json::json!(phase));
    bad_scan_obj.insert("error_kind".to_string(), serde_json::json!(error_kind));
    bad_scan_obj
        .entry("output_chars".to_string())
        .or_insert_with(|| serde_json::json!(0));
    bad_scan_obj
        .entry("output_sha256".to_string())
        .or_insert_with(|| serde_json::json!(sha256_hex(b"")));
    write_json_value(&bad_scan_path, &bad_scan)?;

    let diagnostics = if chat_resource_failure_kind(failure_kind) {
        chat_resource_failure_diagnostics(
            request_id,
            failure_kind,
            phase,
            error_kind,
            &message,
            now.timestamp_millis(),
            admission_summary,
            engine_status,
        )
    } else {
        serde_json::json!({
            "schema_version": OBSERVABILITY_PROFILE_SCHEMA_VERSION,
            "entrypoint": "serve",
            "request_id": request_id,
            "failure_kind": failure_kind,
            "phase": phase,
            "first_failure_event": {
                "schema_version": OBSERVABILITY_PROFILE_SCHEMA_VERSION,
                "entrypoint": "serve",
                "request_id": request_id,
                "phase": phase,
                "error_kind": error_kind,
                "message": message,
                "timestamp_unix_ms": now.timestamp_millis()
            },
            "nearest_request_id": request_id,
            "log_excerpt": format!("{phase}: {message}"),
            "backtrace_excerpt": null,
            "nearest_resource_event": null,
            "nearest_memory_snapshot": null
        })
    };
    write_json_value(&bundle_dir.join("failure_diagnostics.json"), &diagnostics)?;
    Ok(())
}

pub(super) fn chat_resource_failure_diagnostics(
    request_id: &str,
    failure_kind: &str,
    phase: &str,
    error_kind: &str,
    message: &str,
    timestamp_unix_ms: i64,
    admission_summary: Option<&serde_json::Value>,
    engine_status: Option<&EngineStatus>,
) -> serde_json::Value {
    let resource_kind = chat_resource_kind_for_failure(failure_kind);
    let memory = engine_status
        .and_then(|status| status.memory_usage.known())
        .map(|memory| {
            let current = memory.used_bytes as i64;
            let high_water = current.max(0);
            serde_json::json!({
                "scope": "serve_failure",
                "backend": "engine_status",
                "current_bytes": current.max(0),
                "high_water_bytes": high_water,
                "total_bytes": memory.total_bytes,
                "free_bytes": memory.free_bytes,
                "gpu_memory_bytes": memory.gpu_memory_bytes,
                "cpu_memory_bytes": memory.cpu_memory_bytes,
                "source": "engine_status"
            })
        })
        .unwrap_or_else(|| {
            serde_json::json!({
                "scope": "serve_failure",
                "backend": "engine_status",
                "current_bytes": null,
                "high_water_bytes": null,
                "source": "unavailable"
            })
        });
    let capacity = chat_failure_capacity(resource_kind, admission_summary, engine_status, message);
    let needed = capacity
        .get("needed")
        .cloned()
        .unwrap_or(serde_json::Value::Null);
    let capacity_value = capacity
        .get("capacity")
        .cloned()
        .unwrap_or(serde_json::Value::Null);
    serde_json::json!({
        "schema_version": OBSERVABILITY_PROFILE_SCHEMA_VERSION,
        "entrypoint": "serve",
        "request_id": request_id,
        "failure_kind": failure_kind,
        "phase": phase,
        "first_failure_event": {
            "schema_version": OBSERVABILITY_PROFILE_SCHEMA_VERSION,
            "entrypoint": "serve",
            "request_id": request_id,
            "phase": phase,
            "error_kind": error_kind,
            "message": message,
            "timestamp_unix_ms": timestamp_unix_ms
        },
        "nearest_request_id": request_id,
        "log_excerpt": format!("{phase}: {message}"),
        "capacity": capacity,
        "nearest_resource_event": {
            "owner_kind": "request",
            "owner_id": request_id,
            "resource_kind": resource_kind,
            "action": "reject",
            "amount": needed,
            "before": capacity_value,
            "after": capacity_value,
            "capacity": capacity_value,
            "reason": message
        },
        "nearest_memory_snapshot": memory
    })
}

fn chat_failure_capacity(
    resource_kind: &str,
    admission_summary: Option<&serde_json::Value>,
    engine_status: Option<&EngineStatus>,
    reason: &str,
) -> serde_json::Value {
    if resource_kind == "device_memory" {
        let Some(memory) = engine_status.and_then(|status| status.memory_usage.known()) else {
            return serde_json::json!({
                "resource_kind": resource_kind,
                "needed": null,
                "available": null,
                "capacity": null,
                "source": "unavailable",
                "reason": reason,
            });
        };
        let (needed, available, capacity) = {
            let used = memory.used_bytes as i64;
            let available = memory.free_bytes as i64;
            let capacity = memory.total_bytes as i64;
            (
                used.saturating_add(1).max(1),
                available.max(0),
                capacity.max(0),
            )
        };
        return serde_json::json!({
            "resource_kind": resource_kind,
            "needed": needed,
            "available": available,
            "capacity": capacity,
            "reason": reason
        });
    }
    let capacity = admission_summary
        .and_then(|summary| summary.get("effective_max_concurrent"))
        .and_then(|value| {
            value
                .as_i64()
                .or_else(|| value.as_u64().map(|value| value as i64))
        })
        .unwrap_or_else(|| {
            engine_status
                .map(|status| {
                    (status.active_requests as i64)
                        .saturating_add(status.queued_requests as i64)
                        .saturating_add(1)
                })
                .unwrap_or(0)
        })
        .max(0);
    let used = engine_status
        .map(|status| (status.active_requests as i64).saturating_add(status.queued_requests as i64))
        .unwrap_or(0)
        .max(0);
    serde_json::json!({
        "resource_kind": resource_kind,
        "needed": 1,
        "available": capacity.saturating_sub(used),
        "capacity": capacity,
        "reason": reason
    })
}

pub(super) fn chat_resource_failure_kind(failure_kind: &str) -> bool {
    matches!(
        failure_kind,
        "oom" | "prevented_oom" | "admission" | "admission_reject" | "oom_admission"
    )
}

fn chat_resource_kind_for_failure(failure_kind: &str) -> &'static str {
    match failure_kind {
        "oom" | "prevented_oom" => "device_memory",
        _ => "admission_capacity",
    }
}

fn sanitize_diagnostic_text(message: &str) -> String {
    let trimmed = message.trim();
    if trimmed.is_empty() {
        return "generation failed without an error message".to_string();
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.contains("authorization")
        || lower.contains("cookie")
        || lower.contains("api_key")
        || lower.contains("access_token")
        || lower.contains("refresh_token")
        || lower.contains("password")
        || trimmed.contains("sk-")
    {
        return "[redacted diagnostic message]".to_string();
    }
    trimmed.chars().take(2048).collect()
}

fn sanitized_replay_headers(headers: &HeaderMap) -> serde_json::Value {
    let mut result = serde_json::Map::new();
    for key in ["content-type", "traceparent", "tracestate"] {
        if let Some(value) = headers.get(key).and_then(|value| value.to_str().ok()) {
            result.insert(key.to_string(), serde_json::json!(value));
        }
    }
    result.insert("authorization".to_string(), serde_json::json!("[redacted]"));
    result.insert("cookie".to_string(), serde_json::json!("[redacted]"));
    serde_json::Value::Object(result)
}

pub(super) fn sanitized_chat_request_body(request: &ChatCompletionsRequest) -> serde_json::Value {
    let mut value = serde_json::to_value(request).unwrap_or_else(|_| {
        serde_json::json!({
            "model": request.model.clone(),
            "stream": request.stream.unwrap_or(false),
            "messages": []
        })
    });
    redact_json_value(&mut value, None);
    value
}

fn redact_json_value(value: &mut serde_json::Value, key: Option<&str>) {
    if key.is_some_and(is_secret_key) {
        *value = serde_json::json!("[redacted]");
        return;
    }
    if (matches!(key, Some("content" | "arguments")) && value.is_string())
        || (key == Some("content") && value.is_array())
    {
        *value = serde_json::json!("[redacted]");
        return;
    }
    match value {
        serde_json::Value::Object(map) => {
            for field in ["content", "arguments"] {
                if let Some(chars) = map
                    .get(field)
                    .and_then(|child| child.as_str())
                    .map(|text| text.chars().count())
                {
                    map.insert(field.to_string(), serde_json::json!("[redacted]"));
                    map.insert(format!("{field}_redacted"), serde_json::json!(true));
                    map.insert(format!("{field}_chars"), serde_json::json!(chars));
                }
            }
            for (child_key, child) in map.iter_mut() {
                redact_json_value(child, Some(child_key.as_str()));
            }
        }
        serde_json::Value::Array(items) => {
            for child in items {
                redact_json_value(child, None);
            }
        }
        _ => {}
    }
}

fn is_secret_key(key: &str) -> bool {
    let normalized = key
        .chars()
        .filter(|ch| *ch != '-' && *ch != '_')
        .flat_map(char::to_lowercase)
        .collect::<String>();
    matches!(
        normalized.as_str(),
        "authorization"
            | "cookie"
            | "secret"
            | "apikey"
            | "password"
            | "accesstoken"
            | "refreshtoken"
            | "idtoken"
    )
}

fn replay_curl_argv(bundle_dir: &Path) -> Vec<String> {
    vec![
        "curl".to_string(),
        "-sS".to_string(),
        "-X".to_string(),
        "POST".to_string(),
        "http://127.0.0.1:8000/v1/chat/completions".to_string(),
        "-H".to_string(),
        "content-type: application/json".to_string(),
        "--data-binary".to_string(),
        format!("@{}", bundle_dir.join("replay_body.json").display()),
    ]
}

pub(super) fn replay_curl_command(bundle_dir: &Path) -> String {
    shell_command(&replay_curl_argv(bundle_dir))
}

fn replay_bundle_argv(bundle_dir: &Path) -> Vec<String> {
    vec![
        "cargo".to_string(),
        "run".to_string(),
        "-p".to_string(),
        "ferrum-cli".to_string(),
        "--".to_string(),
        "replay-bundle".to_string(),
        bundle_dir.to_string_lossy().to_string(),
        "--out".to_string(),
        bundle_dir
            .join("engine_replay")
            .to_string_lossy()
            .to_string(),
        "--json".to_string(),
    ]
}

fn shell_command(argv: &[String]) -> String {
    argv.iter()
        .map(|part| shell_quote(part))
        .collect::<Vec<_>>()
        .join(" ")
}

fn shell_quote(value: &str) -> String {
    if value
        .chars()
        .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '/' | '.' | '_' | '-' | ':' | '@'))
    {
        value.to_string()
    } else {
        format!("'{}'", value.replace('\'', "'\\''"))
    }
}

fn write_json_value(path: &Path, value: &serde_json::Value) -> std::result::Result<(), String> {
    let bytes = serde_json::to_vec_pretty(value).map_err(|err| err.to_string())?;
    fs::write(path, [bytes, b"\n".to_vec()].concat()).map_err(|err| err.to_string())
}

fn bad_output_scan_json(
    request_id: &str,
    text: &str,
    failure_kind: Option<&str>,
    output_artifact_bytes: &[u8],
) -> serde_json::Value {
    let mut reasons = Vec::new();
    let mut first_span: Option<serde_json::Value> = None;
    for (needle, reason) in [
        ("<unk>", "reserved_token"),
        ("[PAD", "reserved_token"),
        ("<pad>", "reserved_token"),
        ("<|endoftext|>", "reserved_token"),
        ("<|im_start|>", "reserved_token"),
        ("<|im_end|>", "reserved_token"),
        ("<|reserved_special_token", "reserved_token"),
        ("\u{fffd}", "invalid_utf8"),
    ] {
        if let Some(index) = text.find(needle) {
            reasons.push(reason);
            first_span.get_or_insert_with(|| {
                serde_json::json!({
                    "byte_start": index,
                    "byte_end": index + needle.len(),
                    "text": needle,
                    "reason": reason
                })
            });
        }
    }
    if let Some(index) = first_mojibake_index(text) {
        reasons.push("mojibake");
        first_span.get_or_insert_with(|| {
            serde_json::json!({
                "byte_start": index,
                "byte_end": index + 1,
                "reason": "mojibake"
            })
        });
    }
    reasons.sort_unstable();
    reasons.dedup();
    let bad_output = !reasons.is_empty();
    serde_json::json!({
        "schema_version": OBSERVABILITY_PROFILE_SCHEMA_VERSION,
        "request_id": request_id,
        "bad_output": bad_output,
        "bad_text_count": if bad_output { 1 } else { 0 },
        "reasons": reasons,
        "first_bad_text_span": first_span,
        "failure_kind": failure_kind,
        "output_chars": text.chars().count(),
        "classified_output_sha256": sha256_hex(text.as_bytes()),
        "output_sha256": sha256_hex(output_artifact_bytes)
    })
}

fn first_mojibake_index(text: &str) -> Option<usize> {
    let mut chars = text.char_indices().peekable();
    while let Some((index, ch)) = chars.next() {
        match ch {
            '\u{00c2}' | '\u{00c3}' => {
                if chars.peek().is_some_and(|(_, next)| !next.is_ascii()) {
                    return Some(index);
                }
            }
            '\u{00e2}' => {
                if chars.peek().is_some_and(|(_, next)| *next == '\u{20ac}') {
                    return Some(index);
                }
            }
            _ => {}
        }
    }
    None
}

pub(super) fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}
