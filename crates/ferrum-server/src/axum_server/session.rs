//! Conversation history, token limits and session cache metrics.

use super::*;

const FERRUM_SESSION_HEADER: &str = "x-ferrum-session";

#[derive(Debug, Clone)]
pub(super) struct CachePolicy {
    pub(super) session_cache_mode: String,
    pub(super) session_cache_max_entries: usize,
    pub(super) session_cache_max_tokens: usize,
}

impl CachePolicy {
    pub(super) fn current() -> Self {
        Self {
            session_cache_mode: std::env::var("FERRUM_SESSION_CACHE")
                .unwrap_or_else(|_| "off".to_string())
                .to_ascii_lowercase(),
            session_cache_max_entries: env_usize("FERRUM_SESSION_CACHE_MAX_ENTRIES").unwrap_or(128),
            session_cache_max_tokens: env_usize("FERRUM_SESSION_CACHE_MAX_TOKENS").unwrap_or(4096),
        }
    }

    fn session_memory_enabled(&self) -> bool {
        self.session_cache_mode == "memory"
    }
}

fn env_usize(key: &str) -> Option<usize> {
    std::env::var(key).ok()?.parse().ok()
}

#[derive(Default)]
pub(super) struct CacheRuntimeState {
    stats: Mutex<CacheStats>,
    pub(super) sessions: Mutex<HashMap<String, Vec<SessionMessage>>>,
}

#[derive(Debug, Clone, Default)]
struct CacheStats {
    session_hits: u64,
    session_misses: u64,
    session_evictions: u64,
    session_entries: u64,
    session_tokens: u64,
}

#[derive(Clone)]
pub(super) enum SessionMessage {
    Input(ChatMessage),
    Assistant(ChatSyncOutput),
}
impl SessionMessage {
    pub(super) fn message(&self) -> &ChatMessage {
        match self {
            Self::Input(message) => message,
            Self::Assistant(output) => output.value().choices[0]
                .message
                .as_ref()
                .expect("cached assistant message"),
        }
    }
}

pub(super) struct SessionContext {
    pub(super) id: String,
    pub(super) prior_messages: Vec<SessionMessage>,
    pub(super) incoming_messages: Vec<ChatMessage>,
    pub(super) _request_copies: Vec<ferrum_output::OutputSemanticLease>,
}

impl CacheRuntimeState {
    pub(super) fn prepare_session_request(
        &self,
        request: &mut ChatCompletionsRequest,
        headers: &HeaderMap,
        policy: &CachePolicy,
    ) -> std::result::Result<Option<SessionContext>, ServerError> {
        let Some(session_id) = request_session_id(headers, request) else {
            return Ok(None);
        };
        if !policy.session_memory_enabled() {
            return Ok(None);
        }

        let incoming_messages = request.messages.clone();
        let prior_messages = {
            let sessions = self.sessions.lock().expect("session cache lock");
            sessions.get(&session_id).cloned().unwrap_or_default()
        };
        let mut request_copies = Vec::new();
        {
            let mut stats = self.stats.lock().expect("cache stats lock");
            if prior_messages.is_empty() {
                stats.session_misses += 1;
            } else {
                stats.session_hits += 1;
                let mut merged = Vec::with_capacity(prior_messages.len() + request.messages.len());
                for prior in &prior_messages {
                    if let SessionMessage::Assistant(output) = prior {
                        request_copies.push(
                            output
                                .output_session()
                                .try_reserve_semantic(
                                    ferrum_output::semantic_cost(prior.message())
                                        .map_err(server_error_from_ferrum_error)?,
                                )
                                .map_err(server_error_from_ferrum_error)?,
                        );
                    }
                    merged.push(prior.message().clone());
                }
                merged.extend(request.messages.clone());
                request.messages = merged;
            }
        }

        Ok(Some(SessionContext {
            id: session_id,
            prior_messages,
            incoming_messages,
            _request_copies: request_copies,
        }))
    }

    pub(super) fn update_session(
        &self,
        context: Option<SessionContext>,
        assistant_message: ChatSyncOutput,
        policy: &CachePolicy,
    ) {
        let Some(context) = context else {
            return;
        };
        if !policy.session_memory_enabled() {
            return;
        }

        let mut history = context.prior_messages;
        history.extend(
            context
                .incoming_messages
                .into_iter()
                .map(SessionMessage::Input),
        );
        history.push(SessionMessage::Assistant(assistant_message));
        trim_messages_to_token_budget(&mut history, policy.session_cache_max_tokens);

        let mut sessions = self.sessions.lock().expect("session cache lock");
        if !sessions.contains_key(&context.id)
            && sessions.len() >= policy.session_cache_max_entries.max(1)
        {
            if let Some(evict_key) = sessions.keys().next().cloned() {
                sessions.remove(&evict_key);
                self.stats
                    .lock()
                    .expect("cache stats lock")
                    .session_evictions += 1;
            }
        }
        sessions.insert(context.id, history);

        let entries = sessions.len() as u64;
        let tokens = sessions
            .values()
            .map(|messages| {
                messages
                    .iter()
                    .map(|msg| approx_tokens(&msg.message().content))
                    .sum::<usize>()
            })
            .sum::<usize>() as u64;
        let mut stats = self.stats.lock().expect("cache stats lock");
        stats.session_entries = entries;
        stats.session_tokens = tokens;
    }

    fn stats(&self) -> CacheStats {
        let mut stats = self.stats.lock().expect("cache stats lock").clone();
        let sessions = self.sessions.lock().expect("session cache lock");
        stats.session_entries = sessions.len() as u64;
        stats.session_tokens = sessions
            .values()
            .map(|messages| {
                messages
                    .iter()
                    .map(|msg| approx_tokens(&msg.message().content))
                    .sum::<usize>()
            })
            .sum::<usize>() as u64;
        stats
    }

    pub(super) fn health_json(
        &self,
        policy: &CachePolicy,
        engine_prefix_cache: Option<&serde_json::Value>,
    ) -> serde_json::Value {
        let stats = self.stats();
        // Only the execution owner can observe physical KV reuse. Preserve its
        // snapshot, including absent or null fields, without text-based estimates.
        serde_json::json!({
            "prefix_cache": engine_prefix_cache,
            "session_cache": {
                "mode": policy.session_cache_mode,
                "entries": stats.session_entries,
                "hits": stats.session_hits,
                "misses": stats.session_misses,
                "evictions": stats.session_evictions,
                "tokens": stats.session_tokens,
                "max_entries": policy.session_cache_max_entries,
                "max_tokens": policy.session_cache_max_tokens,
            }
        })
    }

    pub(super) fn prometheus_metrics(
        &self,
        engine_prefix_cache: Option<&serde_json::Value>,
    ) -> String {
        let stats = self.stats();
        let mut output = String::new();
        for (field, metric) in [
            ("hits", "ferrum_prefix_cache_hits_total"),
            ("misses", "ferrum_prefix_cache_misses_total"),
            ("evictions", "ferrum_prefix_cache_evictions_total"),
            (
                "saved_prefill_tokens",
                "ferrum_prefix_cache_saved_prefill_tokens_total",
            ),
            ("entries", "ferrum_prefix_cache_entries"),
            ("bytes", "ferrum_prefix_cache_bytes"),
        ] {
            if let Some(value) = engine_u64(engine_prefix_cache, field) {
                output.push_str(&format!("{metric} {value}\n"));
            }
        }
        output.push_str(&format!(
            concat!(
                "ferrum_session_cache_hits_total {}\n",
                "ferrum_session_cache_misses_total {}\n",
                "ferrum_session_cache_evictions_total {}\n",
                "ferrum_session_cache_entries {}\n",
                "ferrum_session_cache_tokens {}\n"
            ),
            stats.session_hits,
            stats.session_misses,
            stats.session_evictions,
            stats.session_entries,
            stats.session_tokens,
        ));
        output
    }
}

fn engine_u64(snapshot: Option<&serde_json::Value>, key: &str) -> Option<u64> {
    snapshot?.get(key)?.as_u64()
}

fn request_session_id(headers: &HeaderMap, request: &ChatCompletionsRequest) -> Option<String> {
    headers
        .get(FERRUM_SESSION_HEADER)
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .or_else(|| {
            request
                .metadata
                .as_ref()
                .and_then(|metadata| metadata.get("ferrum_session_id"))
                .and_then(|value| value.as_str())
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_string)
        })
}

fn approx_tokens(text: &str) -> usize {
    approx_tokens_for_chars(text.chars().count())
}

fn approx_tokens_for_chars(chars: usize) -> usize {
    (chars / 4).max(1)
}

fn trim_messages_to_token_budget(messages: &mut Vec<SessionMessage>, max_tokens: usize) {
    let max_tokens = max_tokens.max(1);
    while messages.len() > 1
        && messages
            .iter()
            .map(|msg| approx_tokens(&msg.message().content))
            .sum::<usize>()
            > max_tokens
    {
        messages.remove(0);
    }
}
