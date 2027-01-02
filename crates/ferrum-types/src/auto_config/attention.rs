//! Resolve compiled attention policy and describe compiled or legacy attention paths.

use super::{
    overrides::auto_config_source_from_runtime, AutoConfigDecision, AutoConfigError,
    AutoConfigSource, FerrumConfigBuilder, ResolvedValue,
};
use crate::{AttentionExecutionPolicy, RuntimeConfigEffect};

impl FerrumConfigBuilder {
    pub(super) fn resolve_plan_attention_policy(
        &self,
    ) -> Result<
        (
            ResolvedValue<AttentionExecutionPolicy>,
            ResolvedValue<AttentionExecutionPolicy>,
        ),
        AutoConfigError,
    > {
        let requested = match self.entry("FERRUM_ATTENTION_POLICY") {
            Some(entry) => ResolvedValue {
                value: AttentionExecutionPolicy::parse_runtime_value(&entry.effective_value)
                    .map_err(|reason| AutoConfigError::InvalidOverride {
                        key: "FERRUM_ATTENTION_POLICY".to_owned(),
                        reason,
                    })?,
                source: auto_config_source_from_runtime(entry.source),
                source_key: Some("FERRUM_ATTENTION_POLICY".to_owned()),
            },
            None => ResolvedValue {
                value: AttentionExecutionPolicy::Auto,
                source: AutoConfigSource::Default,
                source_key: None,
            },
        };
        let kv_dtype = self
            .raw("FERRUM_KV_DTYPE")
            .map(|raw| {
                crate::KvCacheDtype::parse(raw).ok_or_else(|| AutoConfigError::InvalidOverride {
                    key: "FERRUM_KV_DTYPE".to_owned(),
                    reason: format!("unknown KV dtype {raw}"),
                })
            })
            .transpose()?
            .unwrap_or_default();
        let kv_storage = crate::KvStorageFormat::try_from(kv_dtype).map_err(|reason| {
            AutoConfigError::InvalidOverride {
                key: "FERRUM_KV_DTYPE".to_owned(),
                reason,
            }
        })?;
        // The native CUDA ABI consumes F16 pages. Resolve Auto within the
        // requested typed storage before materializing a default policy into
        // the runtime snapshot, or a later stage mistakes that default for an
        // explicit incompatible NativeAdaptive request.
        if kv_storage != crate::KvStorageFormat::F16
            && requested.value == AttentionExecutionPolicy::NativeAdaptive
        {
            return Err(AutoConfigError::UnsupportedCombination {
                selection: "attention_execution_policy".to_owned(),
                reason: format!(
                    "native-adaptive attention requires FP16 KV storage. Use auto or portable for {} KV",
                    kv_dtype.as_str().to_ascii_uppercase()
                ),
            });
        }
        let native_adaptive_supported = self.is_cuda_backend()
            && self.hardware.compiled_features.vllm_paged_attn
            && kv_storage == crate::KvStorageFormat::F16;
        let compiled = requested
            .value
            .resolve(native_adaptive_supported)
            .map_err(|reason| AutoConfigError::UnsupportedCombination {
                selection: "attention_execution_policy".to_owned(),
                reason,
            })?;
        Ok((
            requested.clone(),
            ResolvedValue {
                value: compiled,
                source: if requested.value == AttentionExecutionPolicy::Auto {
                    AutoConfigSource::CompiledFeature
                } else {
                    requested.source
                },
                source_key: requested.source_key.clone(),
            },
        ))
    }

    pub(super) fn plan_attention_execution_decision(
        &self,
        compiled: &ResolvedValue<AttentionExecutionPolicy>,
    ) -> AutoConfigDecision {
        let selected = compiled.value.as_runtime_value();
        self.decision(
            "attention_execution_policy",
            selected,
            compiled.source,
            compiled.source_key.clone(),
            ["native-adaptive", "portable"],
            self.rejected_except(
                selected,
                [
                    (
                        "native-adaptive",
                        "native adaptive provider is not selected or compiled",
                    ),
                    ("portable", "portable provider is not selected"),
                ],
            ),
            vec![
                RuntimeConfigEffect::Correctness,
                RuntimeConfigEffect::Performance,
            ],
        )
    }

    pub(super) fn plan_attention_phase_decision(
        &self,
        selection: &str,
        compiled: &ResolvedValue<AttentionExecutionPolicy>,
    ) -> AutoConfigDecision {
        let selected = match (
            self.hardware.backend.to_ascii_lowercase().as_str(),
            compiled.value,
        ) {
            ("cuda", AttentionExecutionPolicy::NativeAdaptive) => "cuda_native_adaptive",
            ("metal", AttentionExecutionPolicy::NativeAdaptive) => "metal_native_adaptive",
            (_, AttentionExecutionPolicy::Portable) => "portable",
            (_, AttentionExecutionPolicy::Auto) => "unresolved",
            _ => "portable",
        };
        self.decision(
            selection,
            selected,
            compiled.source,
            compiled.source_key.clone(),
            ["cuda_native_adaptive", "metal_native_adaptive", "portable"],
            self.rejected_except(
                selected,
                [
                    (
                        "cuda_native_adaptive",
                        "CUDA native adaptive provider is not selected",
                    ),
                    (
                        "metal_native_adaptive",
                        "Metal native adaptive provider is not selected",
                    ),
                    ("portable", "portable provider is not selected"),
                ],
            ),
            vec![
                RuntimeConfigEffect::Correctness,
                RuntimeConfigEffect::Performance,
            ],
        )
    }

    pub(super) fn attention_prefill_decision(
        &self,
        use_vllm_paged_attn: ResolvedValue<bool>,
        fa_layout: ResolvedValue<bool>,
        fa2_source: ResolvedValue<bool>,
        fa2_direct_ffi: ResolvedValue<bool>,
    ) -> AutoConfigDecision {
        let (selected, source, source_key) = if fa2_source.value {
            ("fa2_source", fa2_source.source, fa2_source.source_key)
        } else if fa2_direct_ffi.value {
            (
                "fa2_direct_ffi",
                fa2_direct_ffi.source,
                fa2_direct_ffi.source_key,
            )
        } else if fa_layout.value {
            ("fa_layout_varlen", fa_layout.source, fa_layout.source_key)
        } else if use_vllm_paged_attn.value {
            (
                "vllm_paged_varlen",
                use_vllm_paged_attn.source,
                use_vllm_paged_attn.source_key,
            )
        } else {
            ("legacy_paged_varlen", AutoConfigSource::Default, None)
        };
        self.decision(
            "attention_prefill_mixed_backend",
            selected,
            source,
            source_key,
            [
                "fa2_source",
                "fa2_direct_ffi",
                "fa_layout_varlen",
                "vllm_paged_varlen",
                "legacy_paged_varlen",
            ],
            self.rejected_except(
                selected,
                [
                    ("fa2_source", "source-linked FA2 path not selected"),
                    ("fa2_direct_ffi", "diagnostic direct FFI shim not selected"),
                    ("fa_layout_varlen", "FA-compatible layout not selected"),
                    ("vllm_paged_varlen", "vLLM paged varlen bridge not selected"),
                    (
                        "legacy_paged_varlen",
                        "a higher-priority attention path was selected",
                    ),
                ],
            ),
            vec![
                RuntimeConfigEffect::Performance,
                RuntimeConfigEffect::Memory,
            ],
        )
    }

    pub(super) fn fa2_native_artifact_decision(
        &self,
        manifest: Option<&ResolvedValue<String>>,
        artifact: Option<&ResolvedValue<String>>,
    ) -> AutoConfigDecision {
        let configured = manifest.is_some() && artifact.is_some();
        let selected = if configured {
            "configured"
        } else {
            "not_configured"
        };
        let (source, source_key) = manifest
            .map(|manifest| (manifest.source, manifest.source_key.clone()))
            .unwrap_or((AutoConfigSource::Default, None));
        self.decision(
            "fa2_native_operator_artifact",
            selected,
            source,
            source_key,
            ["configured", "not_configured"],
            self.rejected_except(
                selected,
                [
                    (
                        "configured",
                        "no typed FA2 native operator manifest/artifact was configured",
                    ),
                    (
                        "not_configured",
                        "typed FA2 native operator manifest/artifact is present",
                    ),
                ],
            ),
            vec![
                RuntimeConfigEffect::Correctness,
                RuntimeConfigEffect::Performance,
            ],
        )
    }

    pub(super) fn fa2_native_runtime_selection_decision(
        &self,
        manifest: Option<&ResolvedValue<String>>,
        artifact: Option<&ResolvedValue<String>>,
    ) -> AutoConfigDecision {
        let configured = manifest.is_some() && artifact.is_some();
        let selected = if configured {
            "not_selected"
        } else {
            "not_configured"
        };
        let (source, source_key) = manifest
            .map(|manifest| (manifest.source, manifest.source_key.clone()))
            .unwrap_or((AutoConfigSource::Default, None));
        self.decision(
            "fa2_native_operator_runtime_selection",
            selected,
            source,
            source_key,
            ["selected", "not_selected", "not_configured"],
            self.rejected_except(
                selected,
                [
                    (
                        "selected",
                        "FA2 native runtime dispatch requires artifact-selected actual model smoke and retention evidence",
                    ),
                    (
                        "not_selected",
                        "typed FA2 native operator manifest/artifact is present",
                    ),
                    (
                        "not_configured",
                        "no typed FA2 native operator manifest/artifact was configured",
                    ),
                ],
            ),
            vec![
                RuntimeConfigEffect::Correctness,
                RuntimeConfigEffect::Performance,
            ],
        )
    }

    pub(super) fn attention_decode_decision(
        &self,
        use_vllm_paged_attn: ResolvedValue<bool>,
        vllm_v1_short: ResolvedValue<bool>,
    ) -> AutoConfigDecision {
        let (selected, source, source_key) = if use_vllm_paged_attn.value {
            if vllm_v1_short.value {
                (
                    "vllm_paged_attn_v1_short",
                    vllm_v1_short.source,
                    vllm_v1_short.source_key,
                )
            } else {
                (
                    "vllm_paged_attn_v2",
                    vllm_v1_short.source,
                    vllm_v1_short.source_key,
                )
            }
        } else {
            ("legacy_paged_decode", use_vllm_paged_attn.source, None)
        };
        self.decision(
            "attention_decode_backend",
            selected,
            source,
            source_key,
            [
                "vllm_paged_attn_v1_short",
                "vllm_paged_attn_v2",
                "legacy_paged_decode",
            ],
            self.rejected_except(
                selected,
                [
                    (
                        "vllm_paged_attn_v1_short",
                        "short-context v1 decode not selected",
                    ),
                    ("vllm_paged_attn_v2", "v2 decode not selected"),
                    ("legacy_paged_decode", "legacy decode not selected"),
                ],
            ),
            vec![RuntimeConfigEffect::Performance],
        )
    }
}
