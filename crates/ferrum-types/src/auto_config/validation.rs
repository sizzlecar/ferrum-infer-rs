//! Reject incompatible capabilities, conflicting overrides and invalid resource limits.

use super::{
    AutoConfigError, FerrumConfigBuilder, ResolvedValue, FA2_NATIVE_ARTIFACT_KEY,
    FA2_NATIVE_INPUTS_SHA256_KEY, FA2_NATIVE_MANIFEST_KEY, FA2_NATIVE_SOURCE_SHA256_KEY,
};
use crate::is_sha256_digest;

impl FerrumConfigBuilder {
    pub(super) fn validate_attention(
        &self,
        use_vllm_paged_attn: bool,
        fa_layout: bool,
        fa2_source: bool,
        fa2_direct_ffi: bool,
        shim_present: bool,
        vllm_v1_short: bool,
    ) -> Result<(), AutoConfigError> {
        if use_vllm_paged_attn && !self.hardware.compiled_features.vllm_paged_attn {
            return self.invalid(
                "FERRUM_USE_VLLM_PAGED_ATTN",
                "vLLM paged attention is not compiled",
            );
        }
        if use_vllm_paged_attn && !self.is_cuda_backend() {
            return self.invalid(
                "FERRUM_USE_VLLM_PAGED_ATTN",
                "vLLM paged attention requires CUDA backend",
            );
        }
        if fa_layout && !use_vllm_paged_attn {
            return self.invalid(
                "FERRUM_FA_LAYOUT_VARLEN",
                "FA layout requires vLLM paged attention layout",
            );
        }
        if fa2_source {
            return self.invalid(
                "FERRUM_FA2_SOURCE",
                "source-linked FA2 path has been removed; use a native operator artifact",
            );
        }
        if fa2_direct_ffi && !self.hardware.compiled_features.fa2_direct_ffi {
            return self.invalid(
                "FERRUM_FA2_DIRECT_FFI",
                "direct FA2 FFI shim support is not compiled",
            );
        }
        if fa2_direct_ffi && !self.is_cuda_backend() {
            return self.invalid(
                "FERRUM_FA2_DIRECT_FFI",
                "direct FA2 FFI shim requires CUDA backend",
            );
        }
        if fa2_direct_ffi && self.cuda_compute_capability_at_least(8, 0) == Some(false) {
            return self.invalid(
                "FERRUM_FA2_DIRECT_FFI",
                "direct FA2 FFI shim requires CUDA compute capability >= 8.0",
            );
        }
        if fa2_direct_ffi && !shim_present {
            return self.invalid(
                "FERRUM_FA2_DIRECT_FFI",
                "requires FERRUM_FA2_DIRECT_FFI_SHIM",
            );
        }
        if fa2_source && fa2_direct_ffi {
            return self.unsupported(
                "attention_prefill_mixed_backend",
                "FA2 source and direct FFI shim cannot both own the prefill path",
            );
        }
        if vllm_v1_short && !use_vllm_paged_attn {
            return self.invalid(
                "FERRUM_VLLM_PAGED_ATTN_V1_SHORT",
                "short-context v1 requires vLLM paged attention",
            );
        }
        Ok(())
    }

    pub(super) fn validate_fa2_native_artifact(
        &self,
        manifest: Option<&ResolvedValue<String>>,
        artifact: Option<&ResolvedValue<String>>,
        source_sha256: Option<&ResolvedValue<String>>,
        inputs_sha256: Option<&ResolvedValue<String>>,
        fa2_source: bool,
        fa2_direct_ffi: bool,
    ) -> Result<(), AutoConfigError> {
        let configured = manifest.is_some() || artifact.is_some();
        if manifest.is_some() != artifact.is_some() {
            let key = if manifest.is_none() {
                FA2_NATIVE_MANIFEST_KEY
            } else {
                FA2_NATIVE_ARTIFACT_KEY
            };
            return self.invalid(
                key,
                "FA2 native operator manifest and artifact must be configured together",
            );
        }
        for (key, value) in [
            (FA2_NATIVE_SOURCE_SHA256_KEY, source_sha256),
            (FA2_NATIVE_INPUTS_SHA256_KEY, inputs_sha256),
        ] {
            if let Some(value) = value {
                if !is_sha256_digest(&value.value) {
                    return self.invalid(key, "must be a lowercase hex sha256 digest");
                }
                if !configured {
                    return self.invalid(
                        key,
                        "sha256 pins require FA2 native operator manifest and artifact",
                    );
                }
            }
        }
        if configured && !self.is_cuda_backend() {
            return self.invalid(
                FA2_NATIVE_MANIFEST_KEY,
                "FA2 native operator artifacts require CUDA backend",
            );
        }
        if configured && !self.hardware.compiled_features.fa2_native_operator_artifact {
            return self.invalid(
                FA2_NATIVE_MANIFEST_KEY,
                "FA2 native operator artifact config requires a binary built with a validated native operator artifact",
            );
        }
        if configured {
            let metadata = self
                .hardware
                .compiled_features
                .fa2_native_operator_artifact_metadata
                .as_ref()
                .ok_or_else(|| AutoConfigError::InvalidOverride {
                    key: FA2_NATIVE_MANIFEST_KEY.to_string(),
                    reason: "FA2 native operator artifact capability is missing build metadata"
                        .to_string(),
                })?;
            let manifest = manifest.expect("configured manifest is present");
            let artifact = artifact.expect("configured artifact is present");
            if manifest.value != metadata.manifest_path {
                return self.invalid(
                    FA2_NATIVE_MANIFEST_KEY,
                    "FA2 native operator manifest does not match the artifact linked into this binary",
                );
            }
            if artifact.value != metadata.artifact_path {
                return self.invalid(
                    FA2_NATIVE_ARTIFACT_KEY,
                    "FA2 native operator artifact does not match the artifact linked into this binary",
                );
            }
            if let Some(source_sha256) = source_sha256 {
                if source_sha256.value != metadata.source_package_sha256 {
                    return self.invalid(
                        FA2_NATIVE_SOURCE_SHA256_KEY,
                        "FA2 native operator source_package sha256 does not match the artifact linked into this binary",
                    );
                }
            }
            if let Some(inputs_sha256) = inputs_sha256 {
                if inputs_sha256.value != metadata.inputs_sha256 {
                    return self.invalid(
                        FA2_NATIVE_INPUTS_SHA256_KEY,
                        "FA2 native operator inputs sha256 does not match the artifact linked into this binary",
                    );
                }
            }
        }
        if configured && fa2_source {
            return self.unsupported(
                "attention_prefill_mixed_backend",
                "FA2 native operator artifact cannot be combined with removed source-linked FA2",
            );
        }
        if configured && fa2_direct_ffi {
            return self.unsupported(
                "attention_prefill_mixed_backend",
                "FA2 native operator artifact and diagnostic direct FFI shim cannot both own the prefill path",
            );
        }
        Ok(())
    }

    pub(super) fn validate_moe(
        &self,
        vllm_moe: bool,
        pair_ids: bool,
    ) -> Result<(), AutoConfigError> {
        if vllm_moe && !self.hardware.compiled_features.vllm_moe_marlin {
            return self.invalid("FERRUM_VLLM_MOE", "vLLM Marlin MoE is not compiled");
        }
        if vllm_moe && !self.is_cuda_backend() {
            return self.invalid("FERRUM_VLLM_MOE", "vLLM Marlin MoE requires CUDA backend");
        }
        if pair_ids && !vllm_moe {
            return self.invalid(
                "FERRUM_VLLM_MOE_PAIR_IDS",
                "pair-id routing requires vLLM MoE",
            );
        }
        Ok(())
    }

    pub(super) fn validate_batched_graph(&self, graph: bool) -> Result<(), AutoConfigError> {
        if !graph {
            return Ok(());
        }
        if self.model.moe.is_some() {
            return self.invalid(
                "FERRUM_BATCHED_GRAPH",
                "legacy batched decode graph does not apply to MoE models",
            );
        }
        if !self.is_cuda_backend() {
            return self.invalid(
                "FERRUM_BATCHED_GRAPH",
                "legacy batched decode graph requires CUDA backend",
            );
        }
        if !self.hardware.graph_support {
            return self.invalid(
                "FERRUM_BATCHED_GRAPH",
                "hardware/backend does not support CUDA graph replay",
            );
        }
        if !self.hardware.compiled_features.cuda_graph {
            return self.invalid("FERRUM_BATCHED_GRAPH", "CUDA graph support is not compiled");
        }
        Ok(())
    }

    pub(super) fn validate_unified_graph(
        &self,
        graph: bool,
        layers_only: bool,
        lm_head_eager: bool,
    ) -> Result<(), AutoConfigError> {
        if layers_only && !graph {
            return self.invalid(
                "FERRUM_UNIFIED_GRAPH_LAYERS_ONLY",
                "layers-only unified graph capture requires FERRUM_UNIFIED_GRAPH=1",
            );
        }
        if lm_head_eager && !graph {
            return self.invalid(
                "FERRUM_UNIFIED_GRAPH_LM_HEAD_EAGER",
                "lm-head-eager unified graph capture requires FERRUM_UNIFIED_GRAPH=1",
            );
        }
        if layers_only && lm_head_eager {
            return self.invalid(
                "FERRUM_UNIFIED_GRAPH_LM_HEAD_EAGER",
                "lm-head-eager unified graph capture conflicts with layers-only capture",
            );
        }
        if !graph {
            return Ok(());
        }
        if self.model.moe.is_some() {
            return self.invalid(
                "FERRUM_UNIFIED_GRAPH",
                "unified decode graph does not apply to MoE models",
            );
        }
        if self.model.architecture.eq_ignore_ascii_case("gemma3") && !layers_only && !lm_head_eager
        {
            return self.invalid(
                "FERRUM_UNIFIED_GRAPH",
                "full unified decode graph is disabled for Gemma3 sandwich-norm models",
            );
        }
        if !self.is_cuda_backend() {
            return self.invalid(
                "FERRUM_UNIFIED_GRAPH",
                "unified decode graph requires CUDA backend",
            );
        }
        if !self.hardware.graph_support {
            return self.invalid(
                "FERRUM_UNIFIED_GRAPH",
                "hardware/backend does not support CUDA graph replay",
            );
        }
        if !self.hardware.compiled_features.cuda_graph {
            return self.invalid("FERRUM_UNIFIED_GRAPH", "CUDA graph support is not compiled");
        }
        Ok(())
    }

    pub(super) fn validate_sampling(&self, greedy: bool) -> Result<(), AutoConfigError> {
        if greedy && !self.hardware.compiled_features.greedy_argmax {
            return self.invalid("FERRUM_GREEDY_ARGMAX", "GPU argmax is not compiled");
        }
        if greedy
            && !(self.is_cuda_backend() || self.hardware.backend.eq_ignore_ascii_case("metal"))
        {
            return self.invalid(
                "FERRUM_GREEDY_ARGMAX",
                "greedy argmax requires CUDA or Metal backend",
            );
        }
        Ok(())
    }

    pub(super) fn validate_memory(
        &self,
        kv_blocks: usize,
        max_sequences: usize,
        max_batched_tokens: usize,
        requested_max_model_len: Option<usize>,
    ) -> Result<(), AutoConfigError> {
        if kv_blocks == 0 {
            return self.invalid("FERRUM_KV_MAX_BLOCKS", "must be greater than zero");
        }
        if max_sequences == 0 {
            return self.invalid("FERRUM_PAGED_MAX_SEQS", "must be greater than zero");
        }
        if max_batched_tokens < max_sequences {
            return self.invalid(
                "FERRUM_MAX_BATCHED_TOKENS",
                "must be at least FERRUM_PAGED_MAX_SEQS",
            );
        }
        let kv_token_capacity = self
            .selected_kv_cache_layout
            .block_size_tokens()
            .map(|block_size| kv_blocks.saturating_mul(block_size));
        if kv_token_capacity.is_some_and(|capacity| max_batched_tokens > capacity) {
            return self.invalid(
                "FERRUM_MAX_BATCHED_TOKENS",
                "exceeds KV cache token capacity",
            );
        }
        if let Some(max_model_len) = requested_max_model_len {
            if max_model_len == 0 {
                return self.invalid("FERRUM_MAX_MODEL_LEN", "must be greater than zero");
            }
            if let Some(model_max) = self.model.max_context_len {
                if max_model_len > model_max {
                    return self.invalid(
                        "FERRUM_MAX_MODEL_LEN",
                        "exceeds model metadata max context length",
                    );
                }
            }
            if kv_token_capacity.is_some_and(|capacity| max_model_len > capacity) {
                return self.invalid(
                    "FERRUM_KV_MAX_BLOCKS",
                    "KV cache token capacity is smaller than FERRUM_MAX_MODEL_LEN",
                );
            }
        }
        Ok(())
    }

    pub(super) fn validate_dtypes(&self) -> Result<(), AutoConfigError> {
        if let Some(dtype) = self.raw("FERRUM_DTYPE") {
            let dtype = dtype.to_ascii_lowercase();
            if !self.hardware.supported_dtypes.iter().any(|d| d == &dtype) {
                return self.invalid("FERRUM_DTYPE", "dtype is not supported by hardware profile");
            }
        }
        if let Some(dtype) = self.raw("FERRUM_KV_DTYPE") {
            let dtype = crate::KvCacheDtype::parse(dtype).ok_or_else(|| {
                AutoConfigError::InvalidOverride {
                    key: "FERRUM_KV_DTYPE".into(),
                    reason: format!("unknown KV dtype {dtype}"),
                }
            })?;
            if !self
                .hardware
                .supported_kv_dtypes
                .iter()
                .any(|d| d == dtype.as_str())
            {
                return self.invalid(
                    "FERRUM_KV_DTYPE",
                    "KV dtype is not supported by hardware profile",
                );
            }
        }
        Ok(())
    }

    pub(super) fn validate_layer_split_pipeline_mode(&self) -> Result<(), AutoConfigError> {
        let Some(mode) = self.raw("FERRUM_LAYER_SPLIT_PIPELINE_MODE") else {
            return Ok(());
        };
        match mode.trim().to_ascii_lowercase().as_str() {
            "batch" | "overlapped" => Ok(()),
            _ => self.invalid(
                "FERRUM_LAYER_SPLIT_PIPELINE_MODE",
                "must be batch or overlapped",
            ),
        }
    }
}
