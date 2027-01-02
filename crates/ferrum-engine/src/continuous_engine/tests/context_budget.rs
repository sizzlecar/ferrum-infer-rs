use super::*;

#[test]
fn request_context_capacity_uses_executor_kv_capacity_when_smaller() {
    let mut config = EngineConfig::default();
    config.runtime.max_model_len = Some(2048);
    let runtime = ContinuousEngineRuntimeConfig::from_engine_config(&config);

    assert_eq!(
        effective_request_context_capacity(&config, &runtime, Some(512)),
        Some(512)
    );
}

#[test]
fn request_context_capacity_does_not_treat_physical_blocks_as_tokens() {
    let mut config = EngineConfig::default();
    config.kv_cache.max_blocks = 64;
    config.model.model_info = None;
    config.runtime.kv_capacity = None;
    config.runtime.max_model_len = Some(1024);
    let runtime = ContinuousEngineRuntimeConfig::from_engine_config(&config);
    assert_eq!(
        effective_request_context_capacity(&config, &runtime, None),
        Some(1024)
    );
    assert_eq!(
        effective_request_context_capacity(&config, &runtime, Some(512)),
        Some(512)
    );

    config.runtime.max_model_len = None;
    let runtime = ContinuousEngineRuntimeConfig::from_engine_config(&config);
    assert_eq!(
        effective_request_context_capacity(&config, &runtime, None),
        None
    );
}

#[test]
fn advertised_context_capacity_matches_the_request_admission_boundary() {
    let mut config = EngineConfig::default();
    config.runtime.max_model_len = Some(512);
    let engine = test_continuous_engine_with_config(config);
    let capacity = engine.context_capacity().expect("known engine capacity");
    assert!(capacity <= 512);
    let mut request = InferenceRequest::new("test", "test").with_sampling_params(SamplingParams {
        max_tokens: 1,
        ..SamplingParams::default()
    });
    validate_request_context_budget(
        &request,
        capacity - 1,
        &engine.config,
        &engine
            .active_inner()
            .expect("engine execution is open")
            .runtime_config,
        engine
            .active_inner()
            .expect("engine execution is open")
            .model_executor
            .kv_capacity(),
    )
    .expect("advertised capacity must be accepted");
    request.sampling_params.max_tokens = 2;
    assert!(matches!(
        validate_request_context_budget(
            &request,
            capacity - 1,
            &engine.config,
            &engine.active_inner().expect("engine execution is open").runtime_config,
            engine.active_inner().expect("engine execution is open").model_executor.kv_capacity(),
        ),
        Err(FerrumError::ContextLengthExceeded { capacity: actual, .. }) if actual == capacity
    ));
}

#[test]
fn explicit_request_budget_accepts_exact_capacity_and_rejects_one_token_over() {
    let capacity = 512;
    let prompt_tokens = 59;
    let config = EngineConfig::default();
    let runtime = ContinuousEngineRuntimeConfig::from_env_vars(None, Vec::<(&str, &str)>::new());
    let mut request = InferenceRequest::new("test", "test").with_sampling_params(SamplingParams {
        max_tokens: capacity - prompt_tokens,
        ..SamplingParams::default()
    });

    validate_request_context_budget(&request, prompt_tokens, &config, &runtime, Some(capacity))
        .expect("an explicit budget may exactly fill the available context");

    request.sampling_params.max_tokens += 1;
    clamp_default_max_tokens_to_context(
        &mut request,
        prompt_tokens,
        &config,
        &runtime,
        Some(capacity),
    );
    assert_eq!(
        request.sampling_params.max_tokens,
        capacity - prompt_tokens + 1
    );
    let error =
        validate_request_context_budget(&request, prompt_tokens, &config, &runtime, Some(capacity))
            .expect_err("one explicit output token beyond the context must be rejected");
    assert!(matches!(
        error,
        FerrumError::ContextLengthExceeded {
            capacity: 512,
            input_tokens: 59,
            output_tokens: 454,
        }
    ));
}

#[test]
fn opencode_sized_prompt_rejects_an_explicit_4096_context() {
    const INPUT_TOKENS: usize = 7_470;
    const OUTPUT_TOKENS: usize = 512;

    let config = EngineConfig::default();
    let runtime = ContinuousEngineRuntimeConfig::from_env_vars(None, [(MAX_MODEL_LEN_ENV, "4096")]);
    let request = InferenceRequest::new("test", "test").with_sampling_params(SamplingParams {
        max_tokens: OUTPUT_TOKENS,
        ..SamplingParams::default()
    });

    let error =
        validate_request_context_budget(&request, INPUT_TOKENS, &config, &runtime, Some(262_144))
            .expect_err("an explicit 4096-token product ceiling cannot admit the prompt");

    assert!(error.to_string().contains(
        "This model context is limited to 4096 tokens, but this request needs 7470 input tokens + 512 output tokens"
    ));
}

#[test]
fn opencode_sized_prompt_fits_default_model_context_and_explicit_8192_context() {
    const INPUT_TOKENS: usize = 7_470;
    const OUTPUT_TOKENS: usize = 512;

    let config = EngineConfig::default();
    let request = InferenceRequest::new("test", "test").with_sampling_params(SamplingParams {
        max_tokens: OUTPUT_TOKENS,
        ..SamplingParams::default()
    });
    let default_runtime =
        ContinuousEngineRuntimeConfig::from_env_vars(None, Vec::<(&str, &str)>::new());
    validate_request_context_budget(
        &request,
        INPUT_TOKENS,
        &config,
        &default_runtime,
        Some(262_144),
    )
    .expect("the model-derived default context must admit the prompt");

    let bounded_runtime =
        ContinuousEngineRuntimeConfig::from_env_vars(None, [(MAX_MODEL_LEN_ENV, "8192")]);
    validate_request_context_budget(
        &request,
        INPUT_TOKENS,
        &config,
        &bounded_runtime,
        Some(262_144),
    )
    .expect("an explicit 8192-token context must admit the prompt and output budget");
}

#[test]
fn opencode_sized_prompt_clamps_only_an_automatic_output_budget() {
    const INPUT_TOKENS: usize = 7_470;

    let config = EngineConfig::default();
    let runtime = ContinuousEngineRuntimeConfig::from_env_vars(None, [(MAX_MODEL_LEN_ENV, "8192")]);
    let mut request = InferenceRequest::new("test", "test")
        .with_sampling_params(SamplingParams {
            max_tokens: 4_096,
            ..SamplingParams::default()
        })
        .with_metadata(
            DEFAULT_MAX_TOKENS_METADATA_KEY.to_string(),
            serde_json::json!(true),
        );

    clamp_default_max_tokens_to_context(
        &mut request,
        INPUT_TOKENS,
        &config,
        &runtime,
        Some(262_144),
    );

    assert_eq!(request.sampling_params.max_tokens, 722);
    validate_request_context_budget(&request, INPUT_TOKENS, &config, &runtime, Some(262_144))
        .unwrap();
}

#[test]
fn automatic_output_budget_clamps_to_remaining_executor_capacity() {
    let config = EngineConfig::default();
    let runtime = ContinuousEngineRuntimeConfig::from_env_vars(None, Vec::<(&str, &str)>::new());
    let mut request = InferenceRequest::new("test", "test")
        .with_sampling_params(SamplingParams {
            max_tokens: 4096,
            ..SamplingParams::default()
        })
        .with_metadata(
            DEFAULT_MAX_TOKENS_METADATA_KEY.to_string(),
            serde_json::json!(true),
        );

    clamp_default_max_tokens_to_context(&mut request, 100, &config, &runtime, Some(4096));

    assert_eq!(request.sampling_params.max_tokens, 3996);
    validate_request_context_budget(&request, 100, &config, &runtime, Some(4096)).unwrap();
}

#[test]
fn explicit_output_budget_is_not_silently_clamped() {
    let config = EngineConfig::default();
    let runtime = ContinuousEngineRuntimeConfig::from_env_vars(None, Vec::<(&str, &str)>::new());
    let mut request = InferenceRequest::new("test", "test").with_sampling_params(SamplingParams {
        max_tokens: 4096,
        ..SamplingParams::default()
    });

    clamp_default_max_tokens_to_context(&mut request, 100, &config, &runtime, Some(4096));

    assert_eq!(request.sampling_params.max_tokens, 4096);
    let error = validate_request_context_budget(&request, 100, &config, &runtime, Some(4096))
        .expect_err("explicit output budget must remain a hard request contract");
    assert!(error
        .to_string()
        .contains("100 input tokens + 4096 output tokens"));
}
