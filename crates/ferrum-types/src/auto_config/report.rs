//! Publish effective settings, admission limits and decision traces.

use super::{
    capacity_defaults::kv_cache_bytes_per_token_for_model,
    overrides::auto_config_source_from_runtime, AutoConfigDecision, ResolvedFerrumConfig,
    SelectedKvCacheLayout, DEFAULT_KV_BLOCK_SIZE_TOKENS,
};
use crate::{
    AttentionExecutionPolicy, ExecutionPlanningModel, RuntimeConfigEffect, RuntimeConfigSource,
    CUDA_NATIVE_ADAPTIVE_V1_MAX_SEQUENCE_TOKENS,
};

impl ResolvedFerrumConfig {
    /// Publish the same selected limits that the compiled executor and engine
    /// use. Preserve explicit provenance; only inferred values become memory
    /// profile decisions.
    pub fn apply_startup_memory_plan(&mut self, plan: &crate::StartupMemoryPlan) {
        for (key, selection, value) in [
            (
                "FERRUM_MAX_MODEL_LEN",
                "max_model_len",
                plan.selected.context_tokens as u64,
            ),
            (
                "FERRUM_PAGED_MAX_SEQS",
                "max_sequences",
                plan.selected.max_sequences as u64,
            ),
            (
                "FERRUM_MAX_BATCHED_TOKENS",
                "max_batched_tokens",
                plan.selected.max_batch_tokens as u64,
            ),
            (
                "FERRUM_RUNTIME_MEMORY_BUDGET_BYTES",
                "runtime_memory_budget_bytes",
                plan.request.usable_capacity_bytes,
            ),
        ] {
            let source = self
                .runtime_config
                .entries
                .iter()
                .find(|entry| entry.key == key)
                .map(|entry| entry.source)
                .filter(|source| {
                    matches!(
                        source,
                        RuntimeConfigSource::Cli
                            | RuntimeConfigSource::Env
                            | RuntimeConfigSource::ConfigFile
                            | RuntimeConfigSource::ScriptCase
                    )
                })
                .unwrap_or(RuntimeConfigSource::MemoryProfile);
            self.runtime_config.upsert(key, value.to_string(), source);
            self.decisions
                .retain(|decision| decision.selection != selection);
            self.decisions.push(AutoConfigDecision {
                schema_version: 1,
                selection: selection.to_owned(),
                selected: value.to_string(),
                source: auto_config_source_from_runtime(source),
                source_key: Some(key.to_owned()),
                candidates: vec![value.to_string()],
                rejected: Vec::new(),
                affects: vec![
                    RuntimeConfigEffect::Memory,
                    RuntimeConfigEffect::Performance,
                ],
            });
        }
        self.startup_memory_plan = Some(plan.clone());
    }

    pub fn effective_config_document(&self) -> serde_json::Value {
        let backend = self.hardware_capabilities.backend.clone();
        let requested_gpu_devices = self
            .runtime_csv_usize("FERRUM_REQUESTED_GPU_DEVICES")
            .or_else(|| default_gpu_devices_for_backend(&backend));
        let selected_gpu_devices = self
            .runtime_csv_usize("FERRUM_SELECTED_GPU_DEVICES")
            .or_else(|| requested_gpu_devices.clone())
            .or_else(|| default_gpu_devices_for_backend(&backend));
        let cuda_device_count = self
            .runtime_usize("FERRUM_CUDA_DEVICE_COUNT")
            .or_else(|| {
                backend.eq_ignore_ascii_case("cuda").then(|| {
                    selected_gpu_devices
                        .as_ref()
                        .map(|devices| devices.len())
                        .unwrap_or(1)
                })
            })
            .unwrap_or(0);
        let selected_distributed_strategy = self
            .runtime_entry_value("FERRUM_SELECTED_DISTRIBUTED_STRATEGY")
            .unwrap_or_else(|| {
                if selected_gpu_devices
                    .as_ref()
                    .map(|devices| devices.len() > 1)
                    .unwrap_or(false)
                {
                    "layer_split".to_string()
                } else if backend.eq_ignore_ascii_case("cuda") {
                    "single_gpu".to_string()
                } else {
                    "none".to_string()
                }
            });
        let selected_layer_split_plan =
            self.runtime_entry_value("FERRUM_SELECTED_LAYER_SPLIT_PLAN");
        let selected_layer_split_stages =
            self.runtime_json_value("FERRUM_SELECTED_LAYER_SPLIT_STAGES");
        let selected_layer_split_stage_count = selected_layer_split_stages
            .as_ref()
            .and_then(|value| value.as_array().map(|stages| stages.len()))
            .or_else(|| {
                selected_layer_split_plan
                    .as_ref()
                    .and_then(|_| selected_gpu_devices.as_ref().map(Vec::len))
            });
        let requested_pipeline_mode = self.runtime_entry_value("FERRUM_LAYER_SPLIT_PIPELINE_MODE");
        let selected_pipeline_mode = if selected_layer_split_plan.is_some() {
            requested_pipeline_mode.unwrap_or_else(|| {
                if selected_layer_split_stage_count == Some(2) {
                    "overlapped".to_string()
                } else {
                    "batch".to_string()
                }
            })
        } else {
            "sequential".to_string()
        };
        let selected_max_sequences = self.selected_usize("max_sequences");
        let selected_microbatch_size = if selected_layer_split_plan.is_some() {
            selected_max_sequences.map(|max_sequences| {
                if selected_pipeline_mode == "overlapped" {
                    max_sequences.div_ceil(2).max(1)
                } else {
                    max_sequences
                }
            })
        } else {
            Some(1)
        };
        let selected_stage_bridge = selected_layer_split_plan.as_ref().map(|_| "host");
        let selected_max_model_len = self.selected_usize("max_model_len");
        let selected_kv_capacity = self.runtime_usize("FERRUM_KV_CAPACITY");
        let selected_max_batched_tokens = self.selected_usize("max_batched_tokens");
        // This is the declared protocol ceiling, not a model-state capacity estimate.
        let selected_admission_limit = selected_max_sequences;
        let selected_attention_policy = self.selected_string("attention_execution_policy");
        let selected_attention_impl = self.selected_string("attention_decode_backend");
        serde_json::json!({
            "schema_version": 1,
            "preset": self.preset,
            "env_hash": self.runtime_env_hash(),
            "backend": backend.clone(),
            "execution_resource_authority": self.execution_planning_model,
            "startup_memory_plan": self.startup_memory_plan,
            "requested_gpu_devices": requested_gpu_devices.clone(),
            "selected_gpu_devices": selected_gpu_devices.clone(),
            "cuda_device_count": cuda_device_count,
            "selected_distributed_strategy": selected_distributed_strategy.clone(),
            "selected_layer_split_plan": selected_layer_split_plan.clone(),
            "selected_layer_split_stages": selected_layer_split_stages,
            "selected_pipeline_mode": selected_pipeline_mode,
            "selected_microbatch_size": selected_microbatch_size,
            "selected_stage_bridge": selected_stage_bridge,
            "selected_weight_placement": if selected_layer_split_plan.is_some() { "layer_split" } else { "single_device" },
            "selected_kv_layout": match self.selected_kv_cache_layout {
                SelectedKvCacheLayout::Unknown => "unknown",
                SelectedKvCacheLayout::Contiguous => "contiguous",
                SelectedKvCacheLayout::Paged { .. } => "paged",
            },
            "selected_attention_impl": selected_attention_impl,
            "selected_attention_policy": selected_attention_policy,
            "attention_execution": self.attention_execution_document(),
            "selected_graph_mode": self.selected_graph_mode(),
            "selected_max_sequences": selected_max_sequences,
            "selected_max_model_len": selected_max_model_len,
            "selected_kv_capacity": selected_kv_capacity,
            "selected_kv_capacity_source": "configured_token_limit",
            "selected_max_batched_tokens": selected_max_batched_tokens,
            "selected_admission_limit": selected_admission_limit,
            "entries": self.runtime_config.entries,
            "model_capabilities": self.model_capabilities,
            "hardware_capabilities": self.hardware_capabilities,
            "workload_profile": self.workload_profile,
            "admission": self.admission_summary_document(),
            "decisions": self.decisions,
        })
    }

    pub fn admission_summary_document(&self) -> serde_json::Value {
        let max_sequences = self.selected_usize("max_sequences");
        let effective_max_concurrent = max_sequences;
        let kv_blocks = self.selected_usize("kv_block_count");
        let max_batched_tokens = self.selected_usize("max_batched_tokens");
        let max_model_len = self.selected_usize("max_model_len");
        let block_size = self.selected_kv_cache_layout.block_size_tokens();
        // Preserve the explicitly labelled geometry estimate for old reports;
        // applicability is true only when the actual selector supplied Paged.
        let kv_capacity_tokens = kv_blocks.map(|blocks| {
            blocks.saturating_mul(block_size.unwrap_or(DEFAULT_KV_BLOCK_SIZE_TOKENS))
        });
        let kv_bytes_per_token = kv_cache_bytes_per_token_for_model(&self.model_capabilities);
        let scheduler_policy = self
            .selected_string("scheduler_admission_policy")
            .unwrap_or_else(|| "unknown".to_string());
        let memory_estimate = serde_json::json!({
            "source": "legacy_f16_geometry_estimate",
            "applies_to_selected_state_layout": false,
            "is_resident_usage": false,
            "selected_state_evidence_source": if self.execution_planning_model == ExecutionPlanningModel::CompiledPlan { "executor.kv_storage.logical_sequence_state" } else { "legacy_runtime" },
            "vram_bytes": self.hardware_capabilities.vram_bytes,
            "estimated_weight_bytes": self.model_capabilities.estimated_weight_bytes,
            "kv_bytes_per_token": kv_bytes_per_token,
            "recurrent_state_bytes_per_sequence": self.model_capabilities.recurrent_state_bytes_per_sequence,
            "kv_capacity_bytes": match (kv_capacity_tokens, kv_bytes_per_token) {
                (Some(tokens), Some(bytes_per_token)) => {
                    (tokens as u64).checked_mul(bytes_per_token)
                }
                _ => None,
            },
        });
        serde_json::json!({
            "schema_version": 1,
            "backend": self.hardware_capabilities.backend,
            "model_architecture": self.model_capabilities.architecture,
            "resource_authority": self.execution_planning_model,
            "source": "startup_preflight",
            "scheduler_policy": scheduler_policy,
            "effective_max_concurrent": effective_max_concurrent,
            "maximum_active_sequences": max_sequences,
            "maximum_scheduled_tokens": max_batched_tokens,
            "queue_depth": 0u64,
            "active_prefill": 0u64,
            "active_decode": 0u64,
            "current_batch_size": 0u64,
            "rejected_requests_total": 0u64,
            "failed_requests_total": 0u64,
            "completed_requests_total": 0u64,
            "max_sequences": max_sequences,
            "kv_capacity_source": "legacy_block_preflight_estimate",
            "selected_kv_cache_layout": self.selected_kv_cache_layout,
            "kv_capacity_applies_to_selected_state_layout": block_size.is_some(),
            "kv_capacity_is_resident_usage": false,
            "kv_block_count": kv_blocks,
            "kv_block_size_tokens": block_size.unwrap_or(DEFAULT_KV_BLOCK_SIZE_TOKENS),
            "kv_capacity_tokens": kv_capacity_tokens,
            "max_model_length": max_model_len,
            "max_batched_tokens": max_batched_tokens,
            "memory_estimate": memory_estimate,
        })
    }

    pub fn decision_trace_jsonl(&self) -> Result<String, serde_json::Error> {
        let mut out = String::new();
        for decision in &self.decisions {
            out.push_str(&serde_json::to_string(decision)?);
            out.push('\n');
        }
        Ok(out)
    }

    pub fn runtime_env_hash(&self) -> String {
        use sha2::{Digest, Sha256};

        let bytes = serde_json::to_vec(&self.runtime_config.entries).unwrap_or_default();
        let digest = Sha256::digest(bytes);
        format!("sha256:{digest:x}")
    }

    pub(super) fn selected_usize(&self, selection: &str) -> Option<usize> {
        self.selected_string(selection)?.parse().ok()
    }

    fn selected_string(&self, selection: &str) -> Option<String> {
        self.decisions
            .iter()
            .find(|decision| decision.selection == selection)
            .map(|decision| decision.selected.clone())
    }

    fn selected_graph_mode(&self) -> Option<String> {
        self.selected_string("decode_graph_policy")
    }

    fn attention_execution_document(&self) -> serde_json::Value {
        let compiled_policy = self
            .compiled_attention_policy
            .map(AttentionExecutionPolicy::as_runtime_value);
        let requested_policy = self
            .requested_attention_policy
            .map(AttentionExecutionPolicy::as_runtime_value);
        if self.execution_planning_model != ExecutionPlanningModel::CompiledPlan {
            return serde_json::json!({
                "schema_version": 1,
                "resource_authority": self.execution_planning_model,
                "requested_policy": null,
                "compiled_policy": null,
                "selection_scope": "legacy_runtime",
                "observed_variant_source": "legacy_backend_profile",
                "legacy_attention_keys_apply": true,
            });
        }
        let native_adaptive =
            compiled_policy == Some(AttentionExecutionPolicy::NativeAdaptive.as_runtime_value());
        serde_json::json!({
            "schema_version": 1,
            "resource_authority": self.execution_planning_model,
            "requested_policy": requested_policy,
            "compiled_policy": compiled_policy,
            "selection_scope": "per_invocation",
            "observed_variant_source": "vnext.device_native_work",
            "legacy_attention_keys_apply": false,
            "decode": if native_adaptive && self.hardware_capabilities.backend.eq_ignore_ascii_case("cuda") {
                serde_json::json!({
                    "selector": "sequence_frontier",
                    "short_variant": "vllm_paged_attention_v1_addressed",
                    "long_variant": "vllm_paged_attention_v2_addressed",
                    "short_max_sequence_tokens": CUDA_NATIVE_ADAPTIVE_V1_MAX_SEQUENCE_TOKENS,
                })
            } else {
                serde_json::json!({
                    "selector": "compiled_provider",
                })
            },
            "prefill": {
                "selector": "admitted_shape",
                "variants_are_observed_at_runtime": true,
            },
        })
    }

    fn runtime_entry_value(&self, key: &str) -> Option<String> {
        self.runtime_config
            .entries
            .iter()
            .find(|entry| entry.key == key)
            .map(|entry| entry.effective_value.clone())
    }

    fn runtime_usize(&self, key: &str) -> Option<usize> {
        self.runtime_entry_value(key)?.parse().ok()
    }

    fn runtime_csv_usize(&self, key: &str) -> Option<Vec<usize>> {
        let raw = self.runtime_entry_value(key)?;
        let mut out = Vec::new();
        for part in raw.split(',') {
            let value = part.trim();
            if value.is_empty() {
                return None;
            }
            out.push(value.parse().ok()?);
        }
        Some(out)
    }

    fn runtime_json_value(&self, key: &str) -> Option<serde_json::Value> {
        serde_json::from_str(&self.runtime_entry_value(key)?).ok()
    }
}

fn default_gpu_devices_for_backend(backend: &str) -> Option<Vec<usize>> {
    backend.eq_ignore_ascii_case("cuda").then(|| vec![0])
}
