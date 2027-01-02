//! Choose concurrency, prefill and KV budgets before applying explicit overrides.

use super::{
    AutoConfigSource, FerrumConfigBuilder, ModelCapabilities, ResolvedValue,
    DEFAULT_KV_BLOCK_SIZE_TOKENS, GIB, QWEN25_72B_GPTQ_INT4_2X4090_LAYER_SPLIT_PRESET,
};
use crate::ExecutionPlanningModel;

const DEFAULT_KV_BLOCKS: usize = 2048;

pub(super) fn kv_cache_bytes_per_token_for_model(model: &ModelCapabilities) -> Option<u64> {
    let layers = model.num_hidden_layers? as u64;
    let kv_heads = model.kv_heads? as u64;
    let head_dim = model.head_dim? as u64;
    layers
        .checked_mul(2)?
        .checked_mul(kv_heads)?
        .checked_mul(head_dim)?
        .checked_mul(2)
}

pub(super) fn vram_default_max_sequences(vram_bytes: u64) -> usize {
    match vram_bytes {
        bytes if bytes >= 20 * GIB => 32,
        bytes if bytes >= 12 * GIB => 16,
        bytes if bytes >= 8 * GIB => 8,
        _ => 4,
    }
}

fn ceil_div(value: usize, divisor: usize) -> usize {
    value.div_ceil(divisor)
}

impl FerrumConfigBuilder {
    pub(super) fn default_max_sequences(&self) -> ResolvedValue<usize> {
        let target = self.workload.target_concurrency.max(1);
        let mut selected = target;
        if self.workload.is_m3_preset() {
            if let Some(sm_count) = self.hardware.sm_count {
                // The M3 throughput preset assumes a large GPU. On smaller
                // known GPUs, avoid auto-selecting a c32-sized admission
                // window before memory profiling has a chance to refine KV.
                selected = selected.min((sm_count as usize / 4).max(1));
            }
            if let Some(vram_bytes) = self.hardware.vram_bytes {
                selected = selected.min(vram_default_max_sequences(vram_bytes));
            }
        }
        ResolvedValue {
            value: selected.max(1),
            source: if selected < target {
                AutoConfigSource::HardwareCapability
            } else {
                AutoConfigSource::WorkloadPreset
            },
            source_key: None,
        }
    }

    pub(super) fn default_max_batched_tokens(
        &self,
        max_sequences: &ResolvedValue<usize>,
        kv_blocks: &ResolvedValue<usize>,
    ) -> ResolvedValue<usize> {
        let kv_token_capacity = self
            .selected_kv_cache_layout
            .block_size_tokens()
            .map(|block_size| kv_blocks.value.saturating_mul(block_size));
        let target = if self
            .workload
            .is_preset(QWEN25_72B_GPTQ_INT4_2X4090_LAYER_SPLIT_PRESET)
        {
            1536
        } else {
            max_sequences.value.max(1).saturating_mul(64)
        };
        // Only the selected paged allocator turns this block count into token
        // capacity. Contiguous and unqualified layouts retain the workload target.
        let value = kv_token_capacity
            .map_or(target, |capacity| target.min(capacity))
            .max(max_sequences.value.max(1));
        ResolvedValue {
            value,
            source: if max_sequences.source == AutoConfigSource::HardwareCapability
                || (kv_token_capacity.is_some()
                    && kv_blocks.source == AutoConfigSource::HardwareCapability)
            {
                AutoConfigSource::HardwareCapability
            } else {
                AutoConfigSource::WorkloadPreset
            },
            source_key: None,
        }
    }

    pub(super) fn default_prefill_first_until_active(
        &self,
        max_sequences: &ResolvedValue<usize>,
    ) -> Option<ResolvedValue<usize>> {
        if max_sequences.value <= 1 || !self.is_accelerator_backend() {
            return None;
        }
        Some(ResolvedValue {
            value: max_sequences.value,
            source: AutoConfigSource::Default,
            source_key: None,
        })
    }

    pub(super) fn default_active_decode_prefill_chunk(
        &self,
        max_sequences: &ResolvedValue<usize>,
    ) -> Option<ResolvedValue<usize>> {
        if self.execution_planning_model != ExecutionPlanningModel::CompiledPlan
            || max_sequences.value <= 1
        {
            return None;
        }
        let value = if self.hardware.backend.eq_ignore_ascii_case("metal") {
            128
        } else if self.is_cuda_backend() && self.hardware.compiled_features.cuda {
            256
        } else {
            return None;
        };
        // Bound mixed-prefill work even with only one active decoder. Cold
        // prefills keep their elastic token budget; explicit limits still win.
        Some(ResolvedValue {
            value,
            source: AutoConfigSource::Default,
            source_key: None,
        })
    }

    pub(super) fn default_kv_blocks(
        &self,
        max_sequences: &ResolvedValue<usize>,
    ) -> ResolvedValue<usize> {
        let min_blocks = ceil_div(max_sequences.value.max(1), DEFAULT_KV_BLOCK_SIZE_TOKENS);
        if self
            .workload
            .is_preset(QWEN25_72B_GPTQ_INT4_2X4090_LAYER_SPLIT_PRESET)
        {
            return ResolvedValue {
                value: 1024.max(min_blocks),
                source: AutoConfigSource::WorkloadPreset,
                source_key: None,
            };
        }
        let target = DEFAULT_KV_BLOCKS.max(min_blocks);
        let selected = match (
            self.hardware.vram_bytes,
            self.model.estimated_weight_bytes,
            self.kv_cache_bytes_per_token(),
        ) {
            (Some(vram_bytes), Some(weight_bytes), Some(kv_bytes_per_token))
                if kv_bytes_per_token > 0 =>
            {
                let headroom = (vram_bytes / 10).max(2 * GIB);
                let available = vram_bytes.saturating_sub(weight_bytes.saturating_add(headroom));
                let kv_token_budget = (available / kv_bytes_per_token) as usize;
                let block_budget = kv_token_budget / DEFAULT_KV_BLOCK_SIZE_TOKENS;
                target.min(block_budget.max(min_blocks))
            }
            _ => target,
        };
        ResolvedValue {
            value: selected.max(1),
            source: if selected < target {
                AutoConfigSource::HardwareCapability
            } else {
                AutoConfigSource::WorkloadPreset
            },
            source_key: None,
        }
    }

    fn kv_cache_bytes_per_token(&self) -> Option<u64> {
        kv_cache_bytes_per_token_for_model(&self.model)
    }
}
