//! Test files reached only through reviewed `#[cfg(test)]` modules.
//! A new file in the same directory retains the default component scope
//! until its import sites have been reviewed.

pub(super) fn is_reviewed_test_module(component: &str, relative: &str) -> bool {
    match component {
        "ferrum-engine" => matches!(
            relative,
            "src/continuous_engine/tests.rs"
                | "src/continuous_engine/tests/admission_executor.rs"
                | "src/continuous_engine/tests/auto_tools_json.rs"
                | "src/continuous_engine/tests/batch_decode_executor.rs"
                | "src/continuous_engine/tests/chunked_prefill_executor.rs"
                | "src/continuous_engine/tests/completion_boundary.rs"
                | "src/continuous_engine/tests/context_budget.rs"
                | "src/continuous_engine/tests/decode.rs"
                | "src/continuous_engine/tests/lifecycle.rs"
                | "src/continuous_engine/tests/maintenance.rs"
                | "src/continuous_engine/tests/maintenance_executor.rs"
                | "src/continuous_engine/tests/prefill.rs"
                | "src/continuous_engine/tests/profiling.rs"
                | "src/continuous_engine/tests/protocol_tokens.rs"
                | "src/continuous_engine/tests/readiness.rs"
                | "src/continuous_engine/tests/resource_trace.rs"
                | "src/continuous_engine/tests/sampling_policy.rs"
                | "src/continuous_engine/tests/schema_sampling.rs"
                | "src/continuous_engine/tests/sequence_state.rs"
                | "src/continuous_engine/tests/token_validity.rs"
        ),
        "ferrum-execution" => matches!(
            relative,
            "src/driver/bounded_decode_replay_policy_tests.rs" | "src/driver/tests.rs"
        ),
        "ferrum-models" => matches!(
            relative,
            "src/vnext/qwen35/tests.rs"
                | "src/vnext/qwen35/tests/derived_fp8.rs"
                | "src/vnext/qwen35/tests/derived_fp8/dense.rs"
                | "src/vnext/qwen35/tests/derived_fp8/moe.rs"
                | "src/vnext/qwen35/tests/fixtures.rs"
                | "src/vnext/qwen35/tests/gguf.rs"
                | "src/vnext/qwen35/tests/moe.rs"
                | "src/vnext/qwen35/tests/program_contract.rs"
                | "src/vnext/qwen35/tests/quantization.rs"
                | "src/vnext/qwen35/tests/source_metadata.rs"
        ),
        "ferrum-scheduler" => matches!(
            relative,
            "src/implementations/continuous/tests.rs"
                | "src/implementations/continuous/tests/backpressure.rs"
                | "src/implementations/continuous/tests/capacity_retry.rs"
                | "src/implementations/continuous/tests/capacity_yield.rs"
                | "src/implementations/continuous/tests/decode_fairness.rs"
                | "src/implementations/continuous/tests/dynamic_admission.rs"
                | "src/implementations/continuous/tests/fill_first.rs"
                | "src/implementations/continuous/tests/mixed_recompute.rs"
                | "src/implementations/continuous/tests/prefill_admission.rs"
                | "src/implementations/continuous/tests/prefill_chunks.rs"
                | "src/implementations/continuous/tests/pressure_replay.rs"
                | "src/implementations/continuous/tests/readiness.rs"
                | "src/implementations/continuous/tests/recompute_budget.rs"
        ),
        "ferrum-server" => matches!(
            relative,
            "src/axum_server/tests.rs"
                | "src/axum_server/tests/chat_options.rs"
                | "src/axum_server/tests/completions.rs"
                | "src/axum_server/tests/diagnostics.rs"
                | "src/axum_server/tests/engine_stop_contract.rs"
                | "src/axum_server/tests/engine_stop_contract/executor.rs"
                | "src/axum_server/tests/engine_stop_contract/structured.rs"
                | "src/axum_server/tests/engine_stop_contract/tools.rs"
                | "src/axum_server/tests/health.rs"
                | "src/axum_server/tests/history.rs"
                | "src/axum_server/tests/json_output.rs"
                | "src/axum_server/tests/models.rs"
                | "src/axum_server/tests/multimodal.rs"
                | "src/axum_server/tests/reasoning_json.rs"
                | "src/axum_server/tests/responses_routes.rs"
                | "src/axum_server/tests/streaming.rs"
                | "src/axum_server/tests/tool_calls.rs"
                | "src/axum_server/tests/tool_requests.rs"
                | "src/axum_server/tests/tool_stream.rs"
                | "src/axum_server/tests/validation.rs"
        ),
        _ => false,
    }
}
