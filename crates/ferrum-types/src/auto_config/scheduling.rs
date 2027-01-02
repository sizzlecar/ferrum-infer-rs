//! Resolve scheduler, prefix cache and sampling decisions.

use super::{
    AutoConfigDecision, AutoConfigError, AutoConfigSource, FerrumConfigBuilder, ResolvedValue,
};
use crate::{parse_usize_env_value, RuntimeConfigEffect};

impl FerrumConfigBuilder {
    pub(super) fn scheduler_decision(
        &self,
        default_prefill_first_until_active: Option<ResolvedValue<usize>>,
        default_active_decode_prefill_chunk: Option<ResolvedValue<usize>>,
    ) -> Result<AutoConfigDecision, AutoConfigError> {
        let entries = self.entries();
        let prompt_scheduler =
            || -> Result<(String, AutoConfigSource, Option<String>), AutoConfigError> {
                let prompt_token_estimate = self.bool_value(
                    "FERRUM_SCHED_PROMPT_TOKEN_ESTIMATE",
                    true,
                    AutoConfigSource::Default,
                )?;
                let selected = if prompt_token_estimate.value {
                    "prompt_token_estimate"
                } else {
                    "continuous_default"
                };
                Ok((
                    selected.to_string(),
                    prompt_token_estimate.source,
                    prompt_token_estimate.source_key,
                ))
            };
        let explicit_prefill_first = entries.get("FERRUM_SCHED_PREFILL_FIRST_UNTIL_ACTIVE");
        let explicit_prefill_first_present = explicit_prefill_first.is_some();
        let implicit_prefill_first = if explicit_prefill_first.is_none()
            && !entries.contains_key("FERRUM_SCHED_PROMPT_TOKEN_ESTIMATE")
        {
            default_prefill_first_until_active
                .as_ref()
                .map(|until| until.value.to_string())
        } else {
            None
        };
        let prefill_first = explicit_prefill_first
            .copied()
            .or(implicit_prefill_first.as_deref());
        let explicit_active_decode_chunk = entries.get("FERRUM_ACTIVE_DECODE_PREFILL_CHUNK");
        let implicit_active_decode_chunk = default_active_decode_prefill_chunk
            .as_ref()
            .map(|chunk| chunk.value.to_string());
        let active_decode_chunk = explicit_active_decode_chunk
            .copied()
            .or(implicit_active_decode_chunk.as_deref());
        let active_decode_chunk_source = if explicit_active_decode_chunk.is_some() {
            let key = "FERRUM_ACTIVE_DECODE_PREFILL_CHUNK";
            (
                self.source_for_key(key, AutoConfigSource::Default),
                Some(key.to_owned()),
            )
        } else {
            (AutoConfigSource::Default, None)
        };
        if let Some(chunk) = active_decode_chunk {
            let chunk_value = parse_usize_env_value(chunk).map_err(|reason| {
                AutoConfigError::InvalidOverride {
                    key: "FERRUM_ACTIVE_DECODE_PREFILL_CHUNK".to_string(),
                    reason,
                }
            })?;
            self.unsupported_if(
                chunk_value == 0,
                "scheduler_admission_policy",
                "active decode prefill chunk must be greater than zero",
            )?;
        }
        let explicit_prefill_step_chunk = entries.get("FERRUM_SCHED_PREFILL_STEP_CHUNK");
        let explicit_prefill_step_chunk_present = explicit_prefill_step_chunk.is_some();
        let prefill_step_chunk = explicit_prefill_step_chunk.copied();
        if let Some(chunk) = prefill_step_chunk {
            let chunk_value = parse_usize_env_value(chunk).map_err(|reason| {
                AutoConfigError::InvalidOverride {
                    key: "FERRUM_SCHED_PREFILL_STEP_CHUNK".to_string(),
                    reason,
                }
            })?;
            self.unsupported_if(
                chunk_value == 0,
                "scheduler_admission_policy",
                "scheduler prefill step chunk must be greater than zero",
            )?;
        }
        let (mut selected, mut source, mut source_key) = if let (Some(until), Some(chunk)) =
            (prefill_first, active_decode_chunk)
        {
            parse_usize_env_value(until).map_err(|reason| AutoConfigError::InvalidOverride {
                key: "FERRUM_SCHED_PREFILL_FIRST_UNTIL_ACTIVE".to_string(),
                reason,
            })?;
            parse_usize_env_value(chunk).map_err(|reason| AutoConfigError::InvalidOverride {
                key: "FERRUM_ACTIVE_DECODE_PREFILL_CHUNK".to_string(),
                reason,
            })?;
            let (source, source_key) =
                if explicit_active_decode_chunk.is_none() && explicit_prefill_first_present {
                    let key = "FERRUM_SCHED_PREFILL_FIRST_UNTIL_ACTIVE";
                    (
                        self.source_for_key(key, AutoConfigSource::Default),
                        Some(key.to_owned()),
                    )
                } else {
                    active_decode_chunk_source.clone()
                };
            (
                format!("prefill_first_until_active:{until}+active_decode_prefill_chunk:{chunk}"),
                source,
                source_key,
            )
        } else if let Some(chunk) = active_decode_chunk {
            parse_usize_env_value(chunk).map_err(|reason| AutoConfigError::InvalidOverride {
                key: "FERRUM_ACTIVE_DECODE_PREFILL_CHUNK".to_string(),
                reason,
            })?;
            (
                format!("active_decode_prefill_chunk:{chunk}"),
                active_decode_chunk_source.0,
                active_decode_chunk_source.1,
            )
        } else if let Some(until) = prefill_first {
            parse_usize_env_value(until).map_err(|reason| AutoConfigError::InvalidOverride {
                key: "FERRUM_SCHED_PREFILL_FIRST_UNTIL_ACTIVE".to_string(),
                reason,
            })?;
            let key = "FERRUM_SCHED_PREFILL_FIRST_UNTIL_ACTIVE";
            let (source, source_key) = if explicit_prefill_first_present {
                (
                    self.source_for_key(key, AutoConfigSource::Default),
                    Some(key.to_string()),
                )
            } else if let Some(default) = default_prefill_first_until_active.as_ref() {
                (default.source, default.source_key.clone())
            } else {
                (AutoConfigSource::Default, None)
            };
            (
                format!("prefill_first_until_active:{until}"),
                source,
                source_key,
            )
        } else if !entries.contains_key("FERRUM_SCHED_PROMPT_TOKEN_ESTIMATE") {
            if let Some(until) = default_prefill_first_until_active.as_ref() {
                (
                    format!("prefill_first_until_active:{}", until.value),
                    until.source,
                    until.source_key.clone(),
                )
            } else {
                prompt_scheduler()?
            }
        } else {
            prompt_scheduler()?
        };
        if let Some(chunk) = prefill_step_chunk {
            selected.push_str(&format!("+prefill_step_chunk:{chunk}"));
            if explicit_prefill_step_chunk_present && source_key.is_none() {
                let key = "FERRUM_SCHED_PREFILL_STEP_CHUNK";
                source = self.source_for_key(key, AutoConfigSource::Default);
                source_key = Some(key.to_string());
            }
        } else if default_prefill_first_until_active.is_some()
            && !entries.contains_key("FERRUM_SCHED_PROMPT_TOKEN_ESTIMATE")
        {
            selected.push_str("+prefill_token_budget:elastic");
        }
        let budget_key = "FERRUM_ACTIVE_DECODE_PREFILL_TOKEN_BUDGET";
        if let Some(value) = entries.get(budget_key) {
            let budget = parse_usize_env_value(value).map_err(|reason| {
                AutoConfigError::InvalidOverride {
                    key: budget_key.to_owned(),
                    reason,
                }
            })?;
            if budget == 0 {
                selected.push_str("+active_decode_prefill_token_budget:disabled");
            } else {
                selected.push_str(&format!("+active_decode_prefill_token_budget:{budget}"));
            }
            if source_key.is_none() {
                source = self.source_for_key(budget_key, AutoConfigSource::Default);
                source_key = Some(budget_key.to_owned());
            }
        }
        Ok(self.decision(
            "scheduler_admission_policy",
            &selected,
            source,
            source_key,
            [
                "continuous_default",
                "prompt_token_estimate",
                "prefill_first_until_active",
                "prefill_first_until_active+active_decode_prefill_chunk",
                "active_decode_prefill_chunk",
                "active_decode_prefill_token_budget",
                "prefill_step_chunk",
                "prefill_token_budget:elastic",
            ],
            Vec::new(),
            vec![RuntimeConfigEffect::Performance],
        ))
    }

    pub(super) fn prefix_cache_decision(
        &self,
        prefix_cache: ResolvedValue<bool>,
    ) -> AutoConfigDecision {
        let selected = if prefix_cache.value {
            "prefix_cache_enabled"
        } else {
            "prefix_cache_disabled"
        };
        self.decision(
            "prefix_cache_policy",
            selected,
            prefix_cache.source,
            prefix_cache.source_key,
            ["prefix_cache_enabled", "prefix_cache_disabled"],
            self.rejected_except(
                selected,
                [
                    ("prefix_cache_enabled", "prefix cache not selected"),
                    ("prefix_cache_disabled", "prefix cache enabled"),
                ],
            ),
            vec![
                RuntimeConfigEffect::Correctness,
                RuntimeConfigEffect::Performance,
                RuntimeConfigEffect::Memory,
            ],
        )
    }

    pub(super) fn sampling_decision(&self, greedy: ResolvedValue<bool>) -> AutoConfigDecision {
        let selected = if greedy.value {
            "gpu_greedy_argmax"
        } else {
            "logits_readback"
        };
        self.decision(
            "sampling_readback_path",
            selected,
            greedy.source,
            greedy.source_key,
            ["gpu_greedy_argmax", "logits_readback"],
            self.rejected_except(
                selected,
                [
                    ("gpu_greedy_argmax", "GPU argmax not selected"),
                    ("logits_readback", "logits readback not selected"),
                ],
            ),
            vec![
                RuntimeConfigEffect::Performance,
                RuntimeConfigEffect::Correctness,
            ],
        )
    }
}
