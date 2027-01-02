use super::*;

fn response_completion_tokenizer() -> Arc<dyn Tokenizer + Send + Sync> {
    Arc::new(PolicyTokenizer::new(
        8,
        &[
            ("reason", 0),
            ("<s>", 1),
            ("<unk>", 2),
            ("<eos>", 3),
            ("<pad>", 4),
            ("END", 5),
            ("\n", 6),
            ("answer", 7),
        ],
    ))
}

fn response_completion_request() -> InferenceRequest {
    let mut request = policy_request();
    request.sampling_params.response_completion_boundary =
        ferrum_types::ResponseCompletionBoundary::AfterDelimiterAndPayload {
            delimiter: "END".to_string(),
            alternate_envelope: None,
        };
    request
}

fn response_completion_tool_tokenizer() -> Arc<dyn Tokenizer + Send + Sync> {
    Arc::new(PolicyTokenizer::new(
        10,
        &[
            ("reason", 0),
            ("<s>", 1),
            ("<unk>", 2),
            ("<eos>", 3),
            ("<pad>", 4),
            ("END", 5),
            ("\n", 6),
            ("<tool_call>", 7),
            ("</tool_call>", 8),
            ("answer", 9),
        ],
    ))
}

fn response_completion_multitoken_tool_tokenizer() -> Arc<dyn Tokenizer + Send + Sync> {
    Arc::new(PolicyTokenizer::new(
        12,
        &[
            ("reason", 0),
            ("<s>", 1),
            ("<unk>", 2),
            ("<eos>", 3),
            ("<pad>", 4),
            ("END", 5),
            ("\\n", 6),
            ("OPEN", 7),
            ("START", 8),
            ("CLOSE", 9),
            ("FINISH", 10),
            ("answer", 11),
        ],
    ))
}

fn response_completion_tool_request(tool_choice: ferrum_types::ApiToolChoice) -> InferenceRequest {
    let mut request = policy_tool_request(
        ferrum_types::ApiToolCallProtocol::FunctionParameterXml,
        tool_choice,
    );
    let alternate_envelope = request
        .api_request
        .as_ref()
        .and_then(ferrum_types::ApiRequest::generated_response_envelope);
    request.sampling_params.response_completion_boundary =
        ferrum_types::ResponseCompletionBoundary::AfterDelimiterAndPayload {
            delimiter: "END".to_string(),
            alternate_envelope,
        };
    request
}

#[test]
fn response_completion_boundary_masks_eos_until_delimiter_and_payload() {
    let tokenizer = response_completion_tokenizer();
    let mut state = SequenceState::new_with_tokenizer(
        response_completion_request(),
        vec![TokenId::new(0)],
        Some(Arc::clone(&tokenizer)),
    );

    for token_id in [0u32, 5, 6, 7] {
        let mut logits = vec![f32::NEG_INFINITY; 8];
        logits[3] = 100.0;
        logits[token_id as usize] = 10.0;
        let token = state
            .sample_and_commit_with_processors_and_tokenizer(&mut logits, Some(tokenizer.as_ref()))
            .unwrap();
        assert_eq!(token, TokenId::new(token_id));
        assert_eq!(logits[3], f32::NEG_INFINITY);
    }

    let mut eos_logits = vec![f32::NEG_INFINITY; 8];
    eos_logits[3] = 100.0;
    let eos = state
        .sample_and_commit_with_processors_and_tokenizer(&mut eos_logits, Some(tokenizer.as_ref()))
        .unwrap();
    assert_eq!(eos, TokenId::new(3));
}

#[test]
fn response_completion_boundary_accepts_complete_typed_tool_envelope() {
    let tokenizer = response_completion_tool_tokenizer();
    let mut state = SequenceState::new_with_tokenizer(
        response_completion_tool_request(ferrum_types::ApiToolChoice::Mode("auto".to_string())),
        vec![TokenId::new(0)],
        Some(Arc::clone(&tokenizer)),
    );

    for token_id in [7u32, 0, 8] {
        let mut logits = vec![f32::NEG_INFINITY; 10];
        logits[3] = 100.0;
        logits[token_id as usize] = 10.0;
        let token = state
            .sample_and_commit_with_processors_and_tokenizer(&mut logits, Some(tokenizer.as_ref()))
            .unwrap();
        assert_eq!(token, TokenId::new(token_id));
        assert_eq!(logits[3], f32::NEG_INFINITY);
    }

    assert_eq!(state.stop_reason(Some(tokenizer.as_ref())), None);
    let LogitsReturnPolicy::GreedyArgmax {
        token_mask: Some(mask),
        ..
    } = state.model_decode_logits_policy()
    else {
        panic!("completed tool envelope must retain model-side greedy argmax");
    };
    assert_eq!(mask.valid_token_mask[3], 1);

    let mut second_envelope_logits = vec![f32::NEG_INFINITY; 10];
    second_envelope_logits[3] = 10.0;
    second_envelope_logits[7] = 100.0;
    let second_open = state
        .sample_and_commit_with_processors_and_tokenizer(
            &mut second_envelope_logits,
            Some(tokenizer.as_ref()),
        )
        .unwrap();
    assert_eq!(
        second_open,
        TokenId::new(7),
        "completion capability must not force-stop a legal following envelope"
    );

    let LogitsReturnPolicy::GreedyArgmax {
        token_mask: Some(open_mask),
        ..
    } = state.model_decode_logits_policy()
    else {
        panic!("open second envelope must retain model-side greedy argmax");
    };
    assert_eq!(open_mask.valid_token_mask[3], 0);

    for token_id in [0u32, 8] {
        let mut logits = vec![f32::NEG_INFINITY; 10];
        logits[3] = 100.0;
        logits[token_id as usize] = 10.0;
        let token = state
            .sample_and_commit_with_processors_and_tokenizer(&mut logits, Some(tokenizer.as_ref()))
            .unwrap();
        assert_eq!(token, TokenId::new(token_id));
        assert_eq!(logits[3], f32::NEG_INFINITY);
    }

    let mut eos_logits = vec![f32::NEG_INFINITY; 10];
    eos_logits[3] = 100.0;
    let eos = state
        .sample_and_commit_with_processors_and_tokenizer(&mut eos_logits, Some(tokenizer.as_ref()))
        .unwrap();
    assert_eq!(eos, TokenId::new(3));
    assert!(matches!(
        state.stop_reason(Some(tokenizer.as_ref())),
        Some(FinishReason::Stop | FinishReason::EOS)
    ));
}

#[test]
fn response_completion_boundary_keeps_eos_masked_inside_tool_after_reasoning_close() {
    let tokenizer = response_completion_tool_tokenizer();
    let mut state = SequenceState::new_with_tokenizer(
        response_completion_tool_request(ferrum_types::ApiToolChoice::Mode("auto".to_string())),
        vec![TokenId::new(0)],
        Some(Arc::clone(&tokenizer)),
    );

    for token_id in [5u32, 6, 7, 0] {
        let mut logits = vec![f32::NEG_INFINITY; 10];
        logits[3] = 100.0;
        logits[token_id as usize] = 10.0;
        let token = state
            .sample_and_commit_with_processors_and_tokenizer(&mut logits, Some(tokenizer.as_ref()))
            .unwrap();
        assert_eq!(token, TokenId::new(token_id));
        assert_eq!(
            logits[3],
            f32::NEG_INFINITY,
            "EOS must remain masked until the opened tool envelope closes"
        );
    }

    let mut close_logits = vec![f32::NEG_INFINITY; 10];
    close_logits[3] = 100.0;
    close_logits[8] = 10.0;
    let close = state
        .sample_and_commit_with_processors_and_tokenizer(
            &mut close_logits,
            Some(tokenizer.as_ref()),
        )
        .unwrap();
    assert_eq!(close, TokenId::new(8));
    assert_eq!(close_logits[3], f32::NEG_INFINITY);

    let LogitsReturnPolicy::GreedyArgmax {
        token_mask: Some(mask),
        ..
    } = state.model_decode_logits_policy()
    else {
        panic!("completed tool envelope must retain model-side greedy argmax");
    };
    assert_eq!(mask.valid_token_mask[3], 1);
}

#[test]
fn response_completion_boundary_tracks_multitoken_envelope_without_false_payload() {
    let tokenizer = response_completion_multitoken_tool_tokenizer();
    let mut request =
        response_completion_tool_request(ferrum_types::ApiToolChoice::Mode("auto".to_string()));
    let ferrum_types::ResponseCompletionBoundary::AfterDelimiterAndPayload {
        alternate_envelope: Some(envelope),
        ..
    } = &mut request.sampling_params.response_completion_boundary
    else {
        panic!("tool request must carry its typed completion envelope");
    };
    envelope.open_token_text = "OPEN START".to_string();
    envelope.close_token_text = "CLOSE FINISH".to_string();
    let mut state = SequenceState::new_with_tokenizer(
        request,
        vec![TokenId::new(0)],
        Some(Arc::clone(&tokenizer)),
    );

    for token_id in [5u32, 7, 8, 0, 9, 10] {
        let mut logits = vec![f32::NEG_INFINITY; 12];
        logits[3] = 100.0;
        logits[token_id as usize] = 10.0;
        let token = state
            .sample_and_commit_with_processors_and_tokenizer(&mut logits, Some(tokenizer.as_ref()))
            .unwrap();
        assert_eq!(token, TokenId::new(token_id));
        assert_eq!(logits[3], f32::NEG_INFINITY);
    }

    let LogitsReturnPolicy::GreedyArgmax {
        token_mask: Some(mask),
        ..
    } = state.model_decode_logits_policy()
    else {
        panic!("completed multi-token envelope must retain model-side greedy argmax");
    };
    assert_eq!(mask.valid_token_mask[3], 1);
}

#[test]
fn response_completion_boundary_rejects_tool_envelopes_beyond_typed_limit() {
    let tokenizer = response_completion_multitoken_tool_tokenizer();
    let mut request =
        response_completion_tool_request(ferrum_types::ApiToolChoice::Mode("auto".to_string()));
    let ferrum_types::ResponseCompletionBoundary::AfterDelimiterAndPayload {
        alternate_envelope: Some(envelope),
        ..
    } = &mut request.sampling_params.response_completion_boundary
    else {
        panic!("tool request must carry its typed completion envelope");
    };
    envelope.open_token_text = "OPEN START".to_string();
    envelope.close_token_text = "CLOSE FINISH".to_string();
    envelope.max_envelopes = 1;
    let mut state = SequenceState::new_with_tokenizer(
        request,
        vec![TokenId::new(0)],
        Some(Arc::clone(&tokenizer)),
    );

    for token_id in [7u32, 8, 0, 9, 10, 7] {
        let mut logits = vec![f32::NEG_INFINITY; 12];
        logits[token_id as usize] = 100.0;
        let token = state
            .sample_and_commit_with_processors_and_tokenizer(&mut logits, Some(tokenizer.as_ref()))
            .unwrap();
        assert_eq!(token, TokenId::new(token_id));
    }

    let committed_len = state.generated_tokens.len();
    for _ in 0..2 {
        let mut repeated_open_finish = vec![f32::NEG_INFINITY; 12];
        repeated_open_finish[8] = 100.0;
        let error = state
            .sample_and_commit_with_processors_and_tokenizer(
                &mut repeated_open_finish,
                Some(tokenizer.as_ref()),
            )
            .unwrap_err();
        assert!(
            error.to_string().contains("1-envelope protocol limit"),
            "{error}"
        );
        assert_eq!(
            state.generated_tokens.len(),
            committed_len,
            "a rejected envelope token must not commit or advance its matcher"
        );
    }
}

#[test]
fn response_completion_boundary_rejects_unopened_or_disabled_tool_envelope() {
    let tokenizer = response_completion_tool_tokenizer();
    let mut unopened = SequenceState::new_with_tokenizer(
        response_completion_tool_request(ferrum_types::ApiToolChoice::Mode("auto".to_string())),
        vec![TokenId::new(0)],
        Some(Arc::clone(&tokenizer)),
    );
    let mut close_logits = vec![f32::NEG_INFINITY; 10];
    close_logits[3] = 100.0;
    close_logits[8] = 10.0;
    let close = unopened
        .sample_and_commit_with_processors_and_tokenizer(
            &mut close_logits,
            Some(tokenizer.as_ref()),
        )
        .unwrap();
    assert_eq!(close, TokenId::new(8));
    assert_eq!(close_logits[3], f32::NEG_INFINITY);

    let mut still_blocked = vec![f32::NEG_INFINITY; 10];
    still_blocked[3] = 100.0;
    still_blocked[0] = 10.0;
    let fallback = unopened
        .sample_and_commit_with_processors_and_tokenizer(
            &mut still_blocked,
            Some(tokenizer.as_ref()),
        )
        .unwrap();
    assert_eq!(fallback, TokenId::new(0));
    assert_eq!(still_blocked[3], f32::NEG_INFINITY);

    let mut disabled = SequenceState::new_with_tokenizer(
        response_completion_tool_request(ferrum_types::ApiToolChoice::Mode("none".to_string())),
        vec![TokenId::new(0)],
        Some(Arc::clone(&tokenizer)),
    );
    for token_id in [7u32, 0, 8] {
        let mut logits = vec![f32::NEG_INFINITY; 10];
        logits[3] = 100.0;
        logits[token_id as usize] = 10.0;
        let token = disabled
            .sample_and_commit_with_processors_and_tokenizer(&mut logits, Some(tokenizer.as_ref()))
            .unwrap();
        assert_eq!(token, TokenId::new(token_id));
        assert_eq!(logits[3], f32::NEG_INFINITY);
    }
}

#[test]
fn token_sequence_matcher_handles_overlaps_reuse_and_empty_input() {
    assert!(TokenSequenceMatcher::new(Vec::new(), "empty matcher").is_err());

    let mut matcher = TokenSequenceMatcher::new(vec![1, 2, 1], "overlapping matcher").unwrap();
    assert!(!matcher.observe(1));
    assert!(!matcher.observe(2));
    assert!(matcher.observe(1));
    assert!(
        !matcher.observe(2),
        "successful matches must retain their KMP overlap"
    );
    assert!(matcher.observe(1));
    matcher.reset();
    assert!(matcher.is_at_boundary());
}

#[test]
fn response_completion_boundary_updates_greedy_mask_at_phase_transition() {
    let tokenizer = response_completion_tokenizer();
    let mut state = SequenceState::new_with_tokenizer(
        response_completion_request(),
        vec![TokenId::new(0)],
        Some(Arc::clone(&tokenizer)),
    );

    let LogitsReturnPolicy::GreedyArgmax {
        token_mask: Some(initial_mask),
        ..
    } = state.model_decode_logits_policy()
    else {
        panic!("completion boundary must preserve model-side greedy argmax");
    };
    assert_eq!(initial_mask.valid_token_mask[3], 0);
    assert!(state.generated_tokens.is_empty());
    assert!(state.sampling_history.token_frequencies().is_empty());
    assert!(state
        .validate_and_commit_model_greedy_argmax_token(Some(tokenizer.as_ref()), TokenId::new(3))
        .unwrap_err()
        .to_string()
        .contains("before satisfying the response completion boundary"));
    assert!(
        state.generated_tokens.is_empty(),
        "a rejected greedy token must not partially commit generated history"
    );
    assert!(
        state.sampling_history.token_frequencies().is_empty(),
        "a rejected greedy token must not partially commit sampling history"
    );

    for token_id in [0u32, 5, 6, 7] {
        let token = TokenId::new(token_id);
        state
            .validate_and_commit_model_greedy_argmax_token(Some(tokenizer.as_ref()), token)
            .unwrap();
    }
    assert_eq!(state.generated_tokens, [0u32, 5, 6, 7].map(TokenId::new));
    assert_eq!(
        state.sampling_history.token_count(&state.generated_tokens),
        state.generated_tokens.len()
    );

    let LogitsReturnPolicy::GreedyArgmax {
        token_mask: Some(completed_mask),
        ..
    } = state.model_decode_logits_policy()
    else {
        panic!("completed boundary must retain model-side greedy argmax");
    };
    assert_eq!(completed_mask.valid_token_mask[3], 1);
    assert_ne!(completed_mask.fingerprint, initial_mask.fingerprint);
    state
        .validate_and_commit_model_greedy_argmax_token(Some(tokenizer.as_ref()), TokenId::new(3))
        .unwrap();
}

#[test]
fn response_completion_boundary_preserves_explicit_user_stop() {
    let tokenizer = response_completion_tokenizer();
    let mut request = response_completion_request();
    request.sampling_params.stop_sequences = vec!["reason".to_string()];
    let mut state = SequenceState::new_with_tokenizer(
        request,
        vec![TokenId::new(0)],
        Some(Arc::clone(&tokenizer)),
    );

    let mut logits = vec![f32::NEG_INFINITY; 8];
    logits[0] = 10.0;
    logits[3] = 100.0;
    let token = state
        .sample_and_commit_with_processors_and_tokenizer(&mut logits, Some(tokenizer.as_ref()))
        .unwrap();
    assert_eq!(token, TokenId::new(0));
    assert_eq!(
        state.stop_reason(Some(tokenizer.as_ref())),
        Some(FinishReason::Stop)
    );
}

#[test]
fn response_completion_boundary_preserves_user_stop_colliding_with_model_eos() {
    let tokenizer = response_completion_tokenizer();
    for ignore_eos in [false, true] {
        for model_argmax in [false, true] {
            let mut request = response_completion_request();
            request.sampling_params.stop_sequences = vec!["<eos>".to_string()];
            request.metadata.insert(
                "ferrum_ignore_eos".to_string(),
                serde_json::json!(ignore_eos),
            );
            if !model_argmax {
                request.sampling_params.presence_penalty = 1.0;
            }
            let mut state = SequenceState::new_with_tokenizer(
                request,
                vec![TokenId::new(0)],
                Some(Arc::clone(&tokenizer)),
            );
            if model_argmax {
                let LogitsReturnPolicy::GreedyArgmax {
                    token_mask: Some(mask),
                    ..
                } = state.model_decode_logits_policy()
                else {
                    panic!("ordinary greedy sampling must retain its model argmax path");
                };
                assert_eq!(
                    mask.valid_token_mask[3], 1,
                    "an explicit stop must remain selectable before the completion boundary"
                );
                state
                    .validate_and_commit_model_greedy_argmax_token(
                        Some(tokenizer.as_ref()),
                        TokenId::new(3),
                    )
                    .unwrap();
            } else {
                assert!(matches!(
                    state.model_decode_logits_policy(),
                    LogitsReturnPolicy::FullLogits
                ));
                let mut logits = vec![f32::NEG_INFINITY; tokenizer.vocab_size()];
                logits[0] = 1.0;
                logits[3] = 100.0;
                let token = state
                    .sample_and_commit_with_processors_and_tokenizer(
                        &mut logits,
                        Some(tokenizer.as_ref()),
                    )
                    .unwrap();
                assert_eq!(token, TokenId::new(3));
            }
            let stop = state.stop_reason(Some(tokenizer.as_ref()));
            assert_eq!(stop, Some(FinishReason::Stop));
            assert!(!state.should_stream_generated_token(
                Some(tokenizer.as_ref()),
                TokenId::new(3),
                stop
            ));
        }
    }
}

#[test]
fn response_completion_boundary_preserves_ignore_eos() {
    let tokenizer = response_completion_tokenizer();
    let mut request = response_completion_request();
    request
        .metadata
        .insert("ferrum_ignore_eos".to_string(), serde_json::json!(true));
    let mut state = SequenceState::new_with_tokenizer(
        request,
        vec![TokenId::new(0)],
        Some(Arc::clone(&tokenizer)),
    );

    let LogitsReturnPolicy::GreedyArgmax {
        token_mask: Some(mask),
        ..
    } = state.model_decode_logits_policy()
    else {
        panic!("ignore_eos must retain model-side greedy argmax");
    };
    assert_eq!(mask.valid_token_mask[3], 1);
    state
        .validate_and_commit_model_greedy_argmax_token(Some(tokenizer.as_ref()), TokenId::new(3))
        .unwrap();
    assert_eq!(state.stop_reason(Some(tokenizer.as_ref())), None);
}
