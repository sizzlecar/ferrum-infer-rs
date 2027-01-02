use super::*;

#[test]
fn schema_guided_sampling_masks_extended_stop_tokens_before_accept() {
    let mut tokenizer = PolicyTokenizer::new(
        6,
        &[
            ("{", 0),
            (" ", 1),
            ("x", 2),
            ("</s>", 3),
            ("}", 4),
            ("\"", 5),
            ("<|eot_id|>", 8),
        ],
    );
    tokenizer.special.bos_token = None;
    tokenizer.special.unk_token = None;
    tokenizer.special.pad_token = None;
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(tokenizer);
    for user_stop in [None, Some("</s>"), Some("<|eot_id|>")] {
        let mut request = policy_request();
        request.sampling_params.stop_sequences =
            user_stop.into_iter().map(str::to_string).collect();
        request.sampling_params.response_format = ferrum_types::ResponseFormat::JsonSchema(
            r#"{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}"#
                .to_string(),
        );
        let mut state = SequenceState::new_with_tokenizer_and_model_vocab_size(
            request,
            vec![TokenId::new(0)],
            Some(Arc::clone(&tokenizer)),
            Some(9),
        );

        assert!(state.structured_output_processor.is_some());
        assert!(
            state.stop_token_ids.contains(&8),
            "common eot token should be a resolved stop token"
        );

        let mut logits = vec![f32::NEG_INFINITY; 9];
        logits[0] = 1.0;
        logits[1] = 0.5;
        logits[3] = 200.0;
        logits[8] = 100.0;

        let token = state
            .sample_and_commit_with_processors(&mut logits)
            .unwrap();

        assert_eq!(token.get(), 0);
        for eos in [3, 8] {
            assert!(
                logits[eos].is_infinite() && logits[eos].is_sign_negative(),
                "hard JSON must mask EOS {eos} before acceptance even with user stop {user_stop:?}"
            );
        }
    }
}

#[test]
fn schema_guided_sampling_masks_extended_control_tokens_before_accept() {
    let mut tokenizer = PolicyTokenizer::new(
        6,
        &[
            ("{", 0),
            (" ", 1),
            ("x", 2),
            ("</s>", 3),
            ("}", 4),
            ("\"", 5),
            ("<think>", 7),
            ("<|eot_id|>", 8),
        ],
    );
    tokenizer.special.bos_token = None;
    tokenizer.special.unk_token = None;
    tokenizer.special.pad_token = None;
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(tokenizer);
    let mut request = policy_request();
    request.sampling_params.response_format = ferrum_types::ResponseFormat::JsonSchema(
        r#"{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}"#
            .to_string(),
    );
    let mut state = SequenceState::new_with_tokenizer_and_model_vocab_size(
        request,
        vec![TokenId::new(0)],
        Some(tokenizer),
        Some(9),
    );

    assert!(state.structured_output_processor.is_some());
    assert!(
        state.allowed_extended_token_ids.contains(&7),
        "think token should be an allowed generated control token outside base vocab"
    );
    assert!(
        !state.stop_token_ids.contains(&7),
        "think token should not be treated as a terminator"
    );

    let mut logits = vec![f32::NEG_INFINITY; 9];
    logits[0] = 1.0;
    logits[1] = 0.5;
    logits[7] = 100.0;
    logits[8] = 90.0;

    let token = state
        .sample_and_commit_with_processors(&mut logits)
        .unwrap();

    assert_eq!(token.get(), 0);
    assert!(
        logits[7].is_infinite() && logits[7].is_sign_negative(),
        "schema-guided generation must not sample invisible control tokens before accept"
    );
    assert!(
        logits[8].is_infinite() && logits[8].is_sign_negative(),
        "schema-guided generation must not sample stop tokens before accept"
    );
}

#[test]
fn schema_guided_sampling_preserves_required_reasoning_delimiter_control() {
    let mut tokenizer = PolicyTokenizer::new(
        6,
        &[
            ("{", 0),
            (" ", 1),
            ("x", 2),
            ("</s>", 3),
            ("}", 4),
            ("\"", 5),
            ("</think>", 7),
            ("<think>", 8),
        ],
    );
    tokenizer.special.bos_token = None;
    tokenizer.special.unk_token = None;
    tokenizer.special.pad_token = None;
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(tokenizer);
    let mut request = policy_request();
    request.sampling_params.response_format = ferrum_types::ResponseFormat::JsonObject;
    request.sampling_params.structured_output_start =
        ferrum_types::StructuredOutputStart::AfterDelimiter("</think>".to_string());
    let mut state = SequenceState::new_with_tokenizer_and_model_vocab_size(
        request,
        vec![TokenId::new(0)],
        Some(Arc::clone(&tokenizer)),
        Some(9),
    );

    let mut reasoning_logits = vec![f32::NEG_INFINITY; 9];
    reasoning_logits[0] = 1.0;
    reasoning_logits[7] = 100.0;
    reasoning_logits[8] = 90.0;
    let delimiter = state
        .sample_and_commit_with_processors_and_tokenizer(
            &mut reasoning_logits,
            Some(tokenizer.as_ref()),
        )
        .expect("the activation delimiter must remain selectable");
    assert_eq!(delimiter, TokenId::new(7));
    assert_eq!(reasoning_logits[7], 100.0);
    assert_eq!(reasoning_logits[8], f32::NEG_INFINITY);

    let mut grammar_logits = vec![0.0; 9];
    grammar_logits[0] = 1.0;
    grammar_logits[7] = 100.0;
    grammar_logits[8] = 90.0;
    let first_json_token = state
        .sample_and_commit_with_processors(&mut grammar_logits)
        .expect("the grammar must activate after the delimiter");
    assert_eq!(first_json_token, TokenId::new(0));
    assert_eq!(grammar_logits[7], f32::NEG_INFINITY);
    assert_eq!(grammar_logits[8], f32::NEG_INFINITY);
}

#[test]
fn schema_guided_sampling_scopes_penalties_to_visible_output_after_reasoning() {
    let mut tokenizer = PolicyTokenizer::new(
        6,
        &[
            ("{", 0),
            (" ", 1),
            ("x", 2),
            ("</s>", 3),
            ("}", 4),
            ("\"", 5),
            ("</think>", 7),
            ("<think>", 8),
        ],
    );
    tokenizer.special.bos_token = None;
    tokenizer.special.unk_token = None;
    tokenizer.special.pad_token = None;
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(tokenizer);
    let mut request = policy_request();
    request.sampling_params.repetition_penalty = 2.0;
    request.sampling_params.presence_penalty = 1.5;
    request.sampling_params.response_format = ferrum_types::ResponseFormat::JsonObject;
    request.sampling_params.structured_output_start =
        ferrum_types::StructuredOutputStart::AfterDelimiter("</think>".to_string());
    let mut state = SequenceState::new_with_tokenizer_and_model_vocab_size(
        request,
        vec![TokenId::new(0)],
        Some(Arc::clone(&tokenizer)),
        Some(9),
    );

    // The hidden reasoning domain deliberately repeats the same opening token
    // that the visible JSON grammar will need later. User-facing penalties are
    // scoped away from hidden reasoning, so neither hidden step is changed.
    for _ in 0..2 {
        let mut reasoning_logits = vec![f32::NEG_INFINITY; 9];
        reasoning_logits[0] = 3.0;
        let reasoning_token = state
            .sample_and_commit_with_processors_and_tokenizer(
                &mut reasoning_logits,
                Some(tokenizer.as_ref()),
            )
            .unwrap();
        assert_eq!(reasoning_token, TokenId::new(0));
        assert_eq!(reasoning_logits[0], 3.0);
        assert_eq!(
            state.sampling_history.scope(),
            SequenceSamplingHistoryScope::HiddenStructuredOutput
        );
        assert!(state.sampling_history.token_frequencies().is_empty());
    }
    assert_eq!(state.generated_tokens.len(), 2);

    let mut delimiter_logits = vec![f32::NEG_INFINITY; 9];
    delimiter_logits[7] = 3.0;
    let delimiter = state
        .sample_and_commit_with_processors_and_tokenizer(
            &mut delimiter_logits,
            Some(tokenizer.as_ref()),
        )
        .unwrap();
    assert_eq!(delimiter, TokenId::new(7));
    assert_eq!(
        state.sampling_history.scope(),
        SequenceSamplingHistoryScope::HiddenStructuredOutput
    );
    assert!(state.sampling_history.token_frequencies().is_empty());
    assert_eq!(state.generated_tokens.len(), 3);

    let mut grammar_logits = vec![f32::NEG_INFINITY; 9];
    grammar_logits[0] = 1.0;
    let first_json_token = state
        .sample_and_commit_with_processors_and_tokenizer(
            &mut grammar_logits,
            Some(tokenizer.as_ref()),
        )
        .unwrap();
    assert_eq!(first_json_token, TokenId::new(0));
    assert_eq!(state.generated_tokens.len(), 4);
    assert_eq!(
        grammar_logits[0], 1.0,
        "hidden reasoning must not apply repetition or presence penalty to visible JSON"
    );
    assert_eq!(
        state.sampling_history.scope(),
        SequenceSamplingHistoryScope::VisibleStructuredOutput {
            start_token_index: 3
        }
    );
    assert_eq!(
        state.sampling_history.token_frequencies().len(),
        1,
        "the active penalty table must contain only visible JSON tokens"
    );
    assert_eq!(
        state
            .sampling_history
            .token_frequencies()
            .get(&TokenId::new(0)),
        Some(&1)
    );
    assert!(!state
        .sampling_history
        .token_frequencies()
        .contains_key(&TokenId::new(7)));

    // A replay reset reconstructs the same typed scope from generated history
    // instead of leaking hidden-token counts back into the visible domain.
    state.reset_guided_processors().unwrap();
    assert_eq!(
        state.sampling_history.scope(),
        SequenceSamplingHistoryScope::HiddenStructuredOutput
    );
    assert!(state.sampling_history.token_frequencies().is_empty());
    let mut close_logits = vec![f32::NEG_INFINITY; 9];
    close_logits[4] = 1.0;
    let close = state
        .sample_and_commit_with_processors_and_tokenizer(
            &mut close_logits,
            Some(tokenizer.as_ref()),
        )
        .unwrap();
    assert_eq!(close, TokenId::new(4));
    assert_eq!(state.generated_tokens.len(), 5);
    assert_eq!(
        state.sampling_history.scope(),
        SequenceSamplingHistoryScope::VisibleStructuredOutput {
            start_token_index: 3
        }
    );
    assert_eq!(
        state
            .sampling_history
            .previous_tokens(&state.generated_tokens)
            .unwrap(),
        &[TokenId::new(0), TokenId::new(4)]
    );
    assert_eq!(
        state
            .sampling_history
            .token_frequencies()
            .get(&TokenId::new(0)),
        Some(&1)
    );
    assert_eq!(
        state
            .sampling_history
            .token_frequencies()
            .get(&TokenId::new(4)),
        Some(&1)
    );
    assert_eq!(
        state
            .sampling_history
            .token_frequencies()
            .values()
            .sum::<usize>(),
        2
    );
}

#[test]
fn schema_guided_sampling_suppresses_penalties_through_multi_token_delimiter() {
    let mut tokenizer = PolicyTokenizer::new(
        9,
        &[
            ("{", 0),
            (" ", 1),
            ("x", 2),
            ("</s>", 3),
            ("}", 4),
            ("\"", 5),
            ("END", 7),
            ("THINK", 8),
        ],
    );
    tokenizer.special.bos_token = None;
    tokenizer.special.unk_token = None;
    tokenizer.special.pad_token = None;
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(tokenizer);
    let mut request = policy_request();
    request.sampling_params.repetition_penalty = 2.0;
    request.sampling_params.presence_penalty = 1.5;
    request.sampling_params.response_format = ferrum_types::ResponseFormat::JsonObject;
    request.sampling_params.structured_output_start =
        ferrum_types::StructuredOutputStart::AfterDelimiter("END THINK".to_string());
    let mut state = SequenceState::new_with_tokenizer_and_model_vocab_size(
        request,
        vec![TokenId::new(0)],
        Some(Arc::clone(&tokenizer)),
        Some(9),
    );

    let mut reasoning_logits = vec![f32::NEG_INFINITY; 9];
    reasoning_logits[0] = 3.0;
    let reasoning = state
        .sample_and_commit_with_processors_and_tokenizer(
            &mut reasoning_logits,
            Some(tokenizer.as_ref()),
        )
        .unwrap();
    assert_eq!(reasoning, TokenId::new(0));

    for delimiter_token in [TokenId::new(7), TokenId::new(8)] {
        let mut delimiter_logits = vec![f32::NEG_INFINITY; 9];
        delimiter_logits[delimiter_token.get() as usize] = 3.0;
        let token = state
            .sample_and_commit_with_processors_and_tokenizer(
                &mut delimiter_logits,
                Some(tokenizer.as_ref()),
            )
            .unwrap();
        assert_eq!(token, delimiter_token);
        assert_eq!(
            state.sampling_history.scope(),
            SequenceSamplingHistoryScope::HiddenStructuredOutput
        );
        assert!(state.sampling_history.token_frequencies().is_empty());
    }

    let mut grammar_logits = vec![f32::NEG_INFINITY; 9];
    grammar_logits[0] = 1.0;
    let first_json_token = state
        .sample_and_commit_with_processors_and_tokenizer(
            &mut grammar_logits,
            Some(tokenizer.as_ref()),
        )
        .unwrap();
    assert_eq!(first_json_token, TokenId::new(0));
    assert_eq!(grammar_logits[0], 1.0);
    assert_eq!(
        state.sampling_history.scope(),
        SequenceSamplingHistoryScope::VisibleStructuredOutput {
            start_token_index: 3
        }
    );
}

#[test]
fn schema_guided_sampling_forces_reasoning_delimiter_at_budget() {
    let mut tokenizer = PolicyTokenizer::new(
        6,
        &[
            ("{", 0),
            (" ", 1),
            ("x", 2),
            ("</s>", 3),
            ("}", 4),
            ("\"", 5),
            ("</think>", 7),
            ("<think>", 8),
        ],
    );
    tokenizer.special.bos_token = None;
    tokenizer.special.unk_token = None;
    tokenizer.special.pad_token = None;
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(tokenizer);
    let mut request = policy_request();
    request.sampling_params.max_tokens = 40;
    request.sampling_params.temperature = 0.8;
    request.sampling_params.top_p = 0.5;
    request.sampling_params.top_k = Some(1);
    request.sampling_params.repetition_penalty = 1.2;
    request.sampling_params.seed = Some(9271);
    request.sampling_params.response_format = ferrum_types::ResponseFormat::JsonObject;
    request.sampling_params.structured_output_start =
        ferrum_types::StructuredOutputStart::AfterDelimiter("</think>".to_string());
    let mut state = SequenceState::new_with_tokenizer_and_model_vocab_size(
        request,
        vec![TokenId::new(0)],
        Some(Arc::clone(&tokenizer)),
        Some(9),
    );
    state.generated_tokens = vec![TokenId::new(0); 7];

    let mut reasoning_logits = vec![f32::NEG_INFINITY; 9];
    reasoning_logits[0] = 100.0;
    let delimiter = state
        .sample_and_commit_with_processors_and_tokenizer(
            &mut reasoning_logits,
            Some(tokenizer.as_ref()),
        )
        .expect("the output budget must force the reasoning delimiter");
    assert_eq!(delimiter, TokenId::new(7));
    assert_eq!(reasoning_logits[7], 0.0);
    assert!(reasoning_logits
        .iter()
        .enumerate()
        .all(|(token, logit)| token == 7 || !logit.is_finite()));

    let mut grammar_logits = vec![0.0; 9];
    grammar_logits[0] = 1.0;
    grammar_logits[7] = 100.0;
    grammar_logits[8] = 90.0;
    let first_json_token = state
        .sample_and_commit_with_processors(&mut grammar_logits)
        .expect("the grammar must activate after the forced delimiter");
    assert_eq!(first_json_token, TokenId::new(0));
    assert_eq!(grammar_logits[7], f32::NEG_INFINITY);
    assert_eq!(grammar_logits[8], f32::NEG_INFINITY);
}

#[test]
fn schema_guided_sampling_allows_extended_stop_after_accept() {
    let mut tokenizer = PolicyTokenizer::new(
        6,
        &[
            ("{", 0),
            (" ", 1),
            ("x", 2),
            ("</s>", 3),
            ("}", 4),
            ("\"", 5),
            ("<think>", 7),
            ("<|eot_id|>", 8),
        ],
    );
    tokenizer.special.bos_token = None;
    tokenizer.special.unk_token = None;
    tokenizer.special.pad_token = None;
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(tokenizer);
    let mut request = policy_request();
    request.sampling_params.response_format =
        ferrum_types::ResponseFormat::JsonSchema(r#"{"enum":["x"]}"#.to_string());
    let mut state = SequenceState::new_with_tokenizer_and_model_vocab_size(
        request,
        vec![TokenId::new(0)],
        Some(tokenizer),
        Some(9),
    );
    state.generated_tokens = vec![TokenId::new(5), TokenId::new(2), TokenId::new(5)];

    let mut logits = vec![f32::NEG_INFINITY; 9];
    logits[1] = 80.0;
    logits[7] = 100.0;
    logits[8] = 90.0;

    let token = state
        .sample_and_commit_with_processors(&mut logits)
        .unwrap();

    assert_eq!(token.get(), 8);
    assert!(state
        .structured_output_processor
        .as_ref()
        .unwrap()
        .is_accepting_with_terminals(&state.generated_tokens, &state.stop_token_ids)
        .unwrap());
    assert!(
        logits[7].is_infinite() && logits[7].is_sign_negative(),
        "completed schema output should still reject non-stop control tokens"
    );
    assert!(
        logits[8].is_finite(),
        "completed schema output should allow the resolved stop token"
    );
}

#[test]
fn structured_output_terminal_error_reports_privacy_safe_lexical_progress() {
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> =
        Arc::new(FragmentedUtf8PolicyTokenizer::new());
    let mut request = policy_request();
    request.sampling_params.response_format = ferrum_types::ResponseFormat::JsonSchema(
        r#"{"type":"object","properties":{"value":{"type":"integer"}},"required":["value"],"additionalProperties":false}"#
            .to_string(),
    );
    let mut state = SequenceState::new_with_tokenizer(
        request,
        vec![TokenId::new(b'0' as u32)],
        Some(tokenizer),
    );
    state.generated_tokens =
        br#"{"value":12777"#.iter().map(|byte| TokenId::new(*byte as u32)).collect();

    let error = state
        .structured_output_terminal_error(FinishReason::Length)
        .expect("an incomplete number must produce a terminal error")
        .to_string();

    assert!(error.contains("grammar_tokens=14"), "{error}");
    assert!(
        error.contains("sampling_history_scope=FullGeneration"),
        "{error}"
    );
    assert!(error.contains("sampling_history_tokens=14"), "{error}");
    assert!(
        error.contains("sampling_history_unique_tokens=0"),
        "{error}"
    );
    assert!(error.contains("trailing_class=Some(Number)"), "{error}");
    assert!(error.contains("trailing_class_tokens=5"), "{error}");
    assert!(
        error.contains(&format!("trailing_token_id=Some({})", b'7')),
        "{error}"
    );
    assert!(error.contains("trailing_identical_tokens=3"), "{error}");
    assert!(error.contains("liveness_identical_token_limit="), "{error}");
    assert!(error.contains("liveness_interventions=0"), "{error}");
    assert!(!error.contains(r#"{"value":12777"#), "{error}");
}
