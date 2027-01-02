use super::*;

#[test]
fn tool_protocol_allows_only_its_added_tokens_for_auto_calls() {
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(PolicyTokenizer::new(
        6,
        &[
            ("normal", 0),
            ("<s>", 1),
            ("<unk>", 2),
            ("</s>", 3),
            ("ok", 4),
            ("x", 5),
            ("<tool_call>", 7),
            ("</tool_call>", 8),
            ("<|fim_prefix|>", 9),
        ],
    ));
    let request = policy_tool_request(
        ferrum_types::ApiToolCallProtocol::FunctionParameterXml,
        ferrum_types::ApiToolChoice::Mode("auto".to_string()),
    );
    let mut state = SequenceState::new_with_tokenizer_and_model_vocab_size(
        request,
        vec![TokenId::new(0)],
        Some(tokenizer),
        Some(10),
    );

    assert!(state.allowed_extended_token_ids.contains(&7));
    assert!(state.allowed_extended_token_ids.contains(&8));
    assert!(
        !state.allowed_extended_token_ids.contains(&9),
        "unrelated added-vocabulary controls must remain masked"
    );

    let mut logits = vec![f32::NEG_INFINITY; 10];
    logits[5] = 1.0;
    logits[7] = 90.0;
    logits[9] = 100.0;

    let token = state
        .sample_and_commit_with_processors(&mut logits)
        .unwrap();

    assert_eq!(token.get(), 7);
    assert_eq!(logits[7], 90.0);
    assert_eq!(logits[9], f32::NEG_INFINITY);
}

#[test]
fn harmony_protocol_allows_only_its_typed_generation_controls() {
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(PolicyTokenizer::new(
        6,
        &[
            ("normal", 0),
            ("<s>", 1),
            ("<unk>", 2),
            ("</s>", 3),
            ("ok", 4),
            ("x", 5),
            ("<|channel|>", 7),
            ("<|message|>", 8),
            ("<|fim_prefix|>", 9),
        ],
    ));
    let mut request = policy_request();
    request.sampling_params.model_output_protocol =
        ferrum_types::ModelOutputProtocol::HarmonyGptOss;
    let mut state = SequenceState::new_with_tokenizer_and_model_vocab_size(
        request,
        vec![TokenId::new(0)],
        Some(tokenizer),
        Some(10),
    );

    assert!(state.allowed_extended_token_ids.contains(&7));
    assert!(state.allowed_extended_token_ids.contains(&8));
    assert!(!state.allowed_extended_token_ids.contains(&9));
    let mut logits = vec![f32::NEG_INFINITY; 10];
    logits[5] = 1.0;
    logits[7] = 90.0;
    logits[9] = 100.0;
    let token = state
        .sample_and_commit_with_processors(&mut logits)
        .unwrap();
    assert_eq!(token.get(), 7);
    assert_eq!(logits[9], f32::NEG_INFINITY);
}

fn gemma_thought_policy_tokenizer() -> Arc<dyn Tokenizer + Send + Sync> {
    let mut tokenizer = PolicyTokenizer::new(
        9,
        &[
            ("{", 0),
            ("}", 1),
            ("<|channel>", 2),
            ("<turn|>", 3),
            ("<channel|>", 4),
            ("thought", 5),
            ("\n", 6),
            ("x", 7),
            ("\"", 8),
            // The unrelated control exercises extended-vocabulary rejection;
            // the native channel controls remain below the base vocabulary.
            ("<|fim_prefix|>", 9),
        ],
    );
    tokenizer.special.bos_token = None;
    tokenizer.special.unk_token = None;
    tokenizer.special.pad_token = None;
    tokenizer.encoded_sequences.insert(
        "<|channel>thought\n".to_string(),
        [2, 5, 6].into_iter().map(TokenId::new).collect(),
    );
    Arc::new(tokenizer)
}

#[test]
fn gemma_thought_sampling_allows_native_controls_below_base_vocab() {
    let tokenizer = gemma_thought_policy_tokenizer();
    let mut request = policy_request();
    request.sampling_params.model_output_protocol = ferrum_types::ModelOutputProtocol::GemmaThought;
    let mut state = SequenceState::new_with_tokenizer_and_model_vocab_size(
        request,
        vec![TokenId::new(7)],
        Some(Arc::clone(&tokenizer)),
        Some(10),
    );
    for native_control in [2, 4] {
        assert!((native_control as usize) < tokenizer.vocab_size());
        assert!(state.allowed_extended_token_ids.contains(&native_control));
    }
    assert!(!state.allowed_extended_token_ids.contains(&9));

    for expected in [2, 5, 6, 4, 7, 3] {
        let mut logits = vec![f32::NEG_INFINITY; 10];
        logits[expected] = 1.0;
        logits[9] = 100.0;
        let token = state
            .sample_and_commit_with_processors_and_tokenizer(&mut logits, Some(tokenizer.as_ref()))
            .unwrap();
        assert_eq!(token, TokenId::new(expected as u32));
        assert_eq!(logits[9], f32::NEG_INFINITY);
        let stop = state.stop_reason(Some(tokenizer.as_ref()));
        if expected == 3 {
            assert_eq!(stop, Some(FinishReason::EOS));
            assert!(!state.should_stream_generated_token(Some(tokenizer.as_ref()), token, stop));
        } else {
            assert_eq!(stop, None);
            assert!(state.should_stream_generated_token(Some(tokenizer.as_ref()), token, stop));
        }
    }
}

#[test]
fn gemma_thought_structured_sampling_preserves_header_controls_and_turn_eos() {
    // Both markers are below base_vocab_size, as in Gemma's real tokenizer.
    // Exercise the SequenceState processor chain shared by run and serve:
    // protocol controls must be selectable before JSON and masked within it.
    let tokenizer = gemma_thought_policy_tokenizer();
    for allow_reasoning in [true, false] {
        let mut request = policy_request();
        request.sampling_params.max_tokens = 64;
        request.sampling_params.repetition_penalty = 2.0;
        request.sampling_params.presence_penalty = 1.5;
        request.sampling_params.model_output_protocol =
            ferrum_types::ModelOutputProtocol::GemmaThought;
        request.sampling_params.structured_output_start =
            ferrum_types::StructuredOutputStart::AfterReasoningEnvelope {
                opening: "<|channel>thought\n".to_string(),
                closing: "<channel|>".to_string(),
                allow_reasoning,
            };
        request.sampling_params.response_format = ferrum_types::ResponseFormat::JsonSchema(
            r#"{"type":"object","maxProperties":0}"#.to_string(),
        );
        let mut state = SequenceState::new_with_tokenizer_and_model_vocab_size(
            request,
            vec![TokenId::new(7)],
            Some(Arc::clone(&tokenizer)),
            Some(10),
        );
        assert!(matches!(
            state.model_decode_logits_policy(),
            LogitsReturnPolicy::FullLogits
        ));

        let sample = |state: &mut SequenceState, expected: usize, forced: bool, grammar: bool| {
            let mut logits = vec![f32::NEG_INFINITY; 10];
            logits[if forced { 7 } else { expected }] = 1.0;
            logits[9] = 400.0;
            logits[3] = 300.0;
            if grammar {
                logits[2] = 200.0;
                logits[4] = 200.0;
            }
            let token = state
                .sample_and_commit_with_processors_and_tokenizer(
                    &mut logits,
                    Some(tokenizer.as_ref()),
                )
                .unwrap();
            assert_eq!(token, TokenId::new(expected as u32));
            assert_eq!(logits[9], f32::NEG_INFINITY);
            if expected != 3 {
                assert_eq!(logits[3], f32::NEG_INFINITY);
            }
            if grammar {
                assert_eq!(logits[2], f32::NEG_INFINITY);
                assert_eq!(logits[4], f32::NEG_INFINITY);
            }
            logits
        };

        // The ordinary thought/newline tokens are part of the required header,
        // even when the model assigns them negative-infinity logits.
        for token in [2, 5, 6] {
            sample(&mut state, token, true, false);
            assert_eq!(state.stop_reason(Some(tokenizer.as_ref())), None);
        }
        if allow_reasoning {
            sample(&mut state, 0, false, false);
        }
        sample(&mut state, 4, !allow_reasoning, false);
        assert!(state.sampling_history.token_frequencies().is_empty());
        assert!(state
            .structured_output_terminal_error(FinishReason::Length)
            .is_some());

        let grammar_start = state.generated_tokens.len();
        let logits = sample(&mut state, 0, false, true);
        assert_eq!(
            logits[0], 1.0,
            "reasoning must not penalize the visible JSON opener"
        );
        assert_eq!(
            state.sampling_history.scope(),
            SequenceSamplingHistoryScope::VisibleStructuredOutput {
                start_token_index: grammar_start
            }
        );
        state.reset_guided_processors().unwrap();
        sample(&mut state, 1, false, true);
        assert_eq!(
            tokenizer
                .decode(&state.generated_tokens[grammar_start..], true)
                .unwrap(),
            "{}"
        );
        assert!(state
            .structured_output_terminal_error(FinishReason::Length)
            .is_none());
        sample(&mut state, 3, false, true);
        let stop = state.stop_reason(Some(tokenizer.as_ref()));
        assert_eq!(stop, Some(FinishReason::EOS));
        assert!(!state.should_stream_generated_token(
            Some(tokenizer.as_ref()),
            TokenId::new(3),
            stop
        ));
        assert!(state
            .structured_output_terminal_error(FinishReason::EOS)
            .is_none());
    }
}

#[test]
fn harmony_structured_sampling_preserves_framing_budget_history_and_terminal() {
    const CHANNEL: u32 = 9;
    const MESSAGE: u32 = 10;
    const START: u32 = 11;
    const END: u32 = 12;
    const RETURN: u32 = 13;
    const CALL: u32 = 14;
    const UNRELATED_CONTROL: u32 = 16;
    const MODEL_VOCAB: usize = 17;
    let mut tokenizer = PolicyTokenizer::new(
        9,
        &[
            ("{", 0),
            (" ", 1),
            ("x", 2),
            ("<eos>", 3),
            ("}", 4),
            ("\"", 5),
            ("analysis", 6),
            ("final", 7),
            ("assistant", 8),
            ("<|channel|>", CHANNEL),
            ("<|message|>", MESSAGE),
            ("<|start|>", START),
            ("<|end|>", END),
            ("<|return|>", RETURN),
            ("<|call|>", CALL),
            ("<|constrain|>", 15),
            ("<|fim_prefix|>", UNRELATED_CONTROL),
        ],
    );
    tokenizer.special.bos_token = None;
    tokenizer.special.unk_token = None;
    tokenizer.special.pad_token = None;
    tokenizer.special.extra_eos_tokens = vec![TokenId::new(RETURN), TokenId::new(CALL)];
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(tokenizer);
    let mut request = policy_request();
    request.sampling_params.max_tokens = 64;
    request.sampling_params.repetition_penalty = 2.0;
    request.sampling_params.presence_penalty = 1.5;
    request.sampling_params.model_output_protocol =
        ferrum_types::ModelOutputProtocol::HarmonyGptOss;
    request.sampling_params.structured_output_start =
        ferrum_types::StructuredOutputStart::HarmonyFinal;
    request.sampling_params.response_format = ferrum_types::ResponseFormat::JsonSchema(
        r#"{"type":"object","maxProperties":0}"#.to_string(),
    );
    let mut state = SequenceState::new_with_tokenizer_and_model_vocab_size(
        request,
        vec![TokenId::new(8)],
        Some(Arc::clone(&tokenizer)),
        Some(MODEL_VOCAB),
    );
    assert!(matches!(
        state.model_decode_logits_policy(),
        LogitsReturnPolicy::FullLogits
    ));

    let sample = |state: &mut SequenceState, expected: u32, forcing: bool| {
        let mut logits = vec![f32::NEG_INFINITY; MODEL_VOCAB];
        logits[UNRELATED_CONTROL as usize] = 400.0;
        logits[3] = 300.0;
        logits[CALL as usize] = 250.0;
        // A forced boundary must become finite even when the model insists
        // on more reasoning. Ordinary steps retain the requested logit.
        logits[if forcing { 0 } else { expected as usize }] = 1.0;
        let token = state
            .sample_and_commit_with_processors_and_tokenizer(&mut logits, Some(tokenizer.as_ref()))
            .unwrap();
        assert_eq!(token, TokenId::new(expected));
        assert_eq!(logits[UNRELATED_CONTROL as usize], f32::NEG_INFINITY);
        assert_eq!(logits[3], f32::NEG_INFINITY);
        assert_eq!(logits[CALL as usize], f32::NEG_INFINITY);
        logits
    };
    for token in [CHANNEL, 6, MESSAGE] {
        sample(&mut state, token, false);
    }
    let reasoning_limit = state
        .structured_output_processor
        .as_ref()
        .unwrap()
        .progress_with_terminals(&state.generated_tokens, &state.stop_token_ids)
        .unwrap()
        .budget
        .unwrap()
        .reasoning_token_limit;
    while state.generated_tokens.len() < reasoning_limit {
        sample(&mut state, 0, false);
        assert_eq!(state.stop_reason(Some(tokenizer.as_ref())), None);
        assert!(state.sampling_history.token_frequencies().is_empty());
    }
    for token in [END, START, 8, CHANNEL, 7, MESSAGE] {
        sample(&mut state, token, true);
        assert_eq!(state.stop_reason(Some(tokenizer.as_ref())), None);
    }
    assert!(state
        .structured_output_terminal_error(FinishReason::Length)
        .is_some());
    let grammar_start = state.generated_tokens.len();
    let logits = sample(&mut state, 0, false);
    assert_eq!(logits[0], 1.0, "analysis must not penalize the JSON opener");
    assert_eq!(
        state.sampling_history.scope(),
        SequenceSamplingHistoryScope::VisibleStructuredOutput {
            start_token_index: grammar_start
        }
    );

    state.reset_guided_processors().unwrap();
    sample(&mut state, 4, false);
    assert_eq!(
        state
            .sampling_history
            .previous_tokens(&state.generated_tokens)
            .unwrap(),
        &[TokenId::new(0), TokenId::new(4)]
    );
    assert!(state
        .structured_output_terminal_error(FinishReason::Length)
        .is_none());
    assert_eq!(state.stop_reason(Some(tokenizer.as_ref())), None);

    sample(&mut state, RETURN, false);
    let stop = state.stop_reason(Some(tokenizer.as_ref()));
    assert_eq!(stop, Some(FinishReason::EOS));
    assert!(state.should_stream_generated_token(
        Some(tokenizer.as_ref()),
        TokenId::new(RETURN),
        stop,
    ));
    assert!(state
        .structured_output_terminal_error(FinishReason::EOS)
        .is_none());
    assert!(state.generated_tokens.len() <= state.sampling_params.max_tokens);
    let output = tokenizer.decode(&state.generated_tokens, true).unwrap();
    let parsed = ferrum_types::parse_harmony_response(&output).unwrap();
    assert_eq!(parsed.content, "{}");
    assert!(!parsed.reasoning_content.unwrap().is_empty());
}

#[test]
fn harmony_call_and_return_terminals_are_sent_to_the_incremental_stream() {
    let mut tokenizer = PolicyTokenizer::new(
        9,
        &[
            ("normal", 0),
            ("<s>", 1),
            ("<unk>", 2),
            ("<eos>", 3),
            ("<pad>", 4),
            ("<|call|>", 7),
            ("<|return|>", 8),
        ],
    );
    tokenizer.special.extra_eos_tokens = vec![TokenId::new(7), TokenId::new(8)];
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(tokenizer);
    let mut request = policy_request();
    request.sampling_params.model_output_protocol =
        ferrum_types::ModelOutputProtocol::HarmonyGptOss;
    let mut state = SequenceState::new_with_tokenizer(
        request,
        vec![TokenId::new(0)],
        Some(Arc::clone(&tokenizer)),
    );

    for (token, marker) in [
        (TokenId::new(7), "<|call|>"),
        (TokenId::new(8), "<|return|>"),
    ] {
        state.generated_tokens.clear();
        state.generated_tokens.push(token);
        let stop_reason = state.stop_reason(Some(tokenizer.as_ref()));

        assert_eq!(stop_reason, Some(FinishReason::EOS));
        assert!(state.should_stream_generated_token(Some(tokenizer.as_ref()), token, stop_reason,));
        assert_eq!(
            tokenizer.decode(&state.generated_tokens, true).unwrap(),
            marker
        );
    }
}

#[test]
fn ordinary_eos_and_untyped_harmony_terminal_are_not_sent_to_the_stream() {
    let mut tokenizer = PolicyTokenizer::new(
        8,
        &[
            ("normal", 0),
            ("<s>", 1),
            ("<unk>", 2),
            ("<eos>", 3),
            ("<pad>", 4),
            ("<|return|>", 7),
        ],
    );
    tokenizer.special.extra_eos_tokens = vec![TokenId::new(7)];
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(tokenizer);

    let mut text_state = SequenceState::new_with_tokenizer(
        policy_request(),
        vec![TokenId::new(0)],
        Some(Arc::clone(&tokenizer)),
    );
    for token in [TokenId::new(3), TokenId::new(7)] {
        text_state.generated_tokens.clear();
        text_state.generated_tokens.push(token);
        let stop_reason = text_state.stop_reason(Some(tokenizer.as_ref()));
        assert_eq!(stop_reason, Some(FinishReason::EOS));
        assert!(
            !text_state
                .should_stream_generated_token(Some(tokenizer.as_ref()), token, stop_reason,),
            "text protocol must not leak decoded stop token {:?}",
            tokenizer.decode(&[token], true).unwrap()
        );
    }

    let mut harmony_request = policy_request();
    harmony_request.sampling_params.model_output_protocol =
        ferrum_types::ModelOutputProtocol::HarmonyGptOss;
    let mut harmony_state = SequenceState::new_with_tokenizer(
        harmony_request,
        vec![TokenId::new(0)],
        Some(Arc::clone(&tokenizer)),
    );
    harmony_state.generated_tokens.push(TokenId::new(3));
    let stop_reason = harmony_state.stop_reason(Some(tokenizer.as_ref()));
    assert_eq!(stop_reason, Some(FinishReason::EOS));
    assert!(
        !harmony_state.should_stream_generated_token(
            Some(tokenizer.as_ref()),
            TokenId::new(3),
            stop_reason,
        ),
        "Harmony must not expose an ordinary model EOS token"
    );
}

#[test]
fn tool_protocol_does_not_widen_sampling_when_tool_choice_is_none() {
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(PolicyTokenizer::new(
        6,
        &[
            ("normal", 0),
            ("<s>", 1),
            ("<unk>", 2),
            ("</s>", 3),
            ("ok", 4),
            ("x", 5),
            ("<tool_call>", 7),
            ("</tool_call>", 8),
        ],
    ));
    let request = policy_tool_request(
        ferrum_types::ApiToolCallProtocol::FunctionParameterXml,
        ferrum_types::ApiToolChoice::Mode("none".to_string()),
    );
    let state = SequenceState::new_with_tokenizer_and_model_vocab_size(
        request,
        vec![TokenId::new(0)],
        Some(tokenizer),
        Some(9),
    );

    assert!(!state.allowed_extended_token_ids.contains(&7));
    assert!(!state.allowed_extended_token_ids.contains(&8));
}

#[test]
fn json_tool_protocol_does_not_allow_xml_added_tokens() {
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(PolicyTokenizer::new(
        6,
        &[
            ("normal", 0),
            ("<s>", 1),
            ("<unk>", 2),
            ("</s>", 3),
            ("ok", 4),
            ("x", 5),
            ("<tool_call>", 7),
            ("</tool_call>", 8),
        ],
    ));
    let request = policy_tool_request(
        ferrum_types::ApiToolCallProtocol::Json,
        ferrum_types::ApiToolChoice::Mode("auto".to_string()),
    );
    let state = SequenceState::new_with_tokenizer_and_model_vocab_size(
        request,
        vec![TokenId::new(0)],
        Some(tokenizer),
        Some(9),
    );

    assert!(!state.allowed_extended_token_ids.contains(&7));
    assert!(!state.allowed_extended_token_ids.contains(&8));
}

#[test]
fn sample_resamples_hidden_non_stop_control_tokens_above_base_vocab() {
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(PolicyTokenizer::new(
        6,
        &[
            ("normal", 0),
            ("<s>", 1),
            ("<unk>", 2),
            ("</s>", 3),
            ("ok", 4),
            ("x", 5),
            ("<think>", 7),
        ],
    ));
    let mut state = SequenceState::new_with_tokenizer(
        policy_request(),
        vec![TokenId::new(0)],
        Some(tokenizer.clone()),
    );
    state.generated_tokens.push(TokenId::new(4));
    state.decoded_text_len = tokenizer
        .decode(&state.generated_tokens, true)
        .expect("generated prefix decodes")
        .len();

    assert!(
        state.allowed_extended_token_ids.contains(&7),
        "think token should be whitelisted as a generated control token"
    );
    assert!(
        !state.stop_token_ids.contains(&7),
        "think token should not be treated as a stop token"
    );

    let mut logits = vec![f32::NEG_INFINITY; 8];
    logits[5] = 1.0;
    logits[7] = 100.0;

    let token = state
        .sample_and_commit_with_processors_and_tokenizer(&mut logits, Some(tokenizer.as_ref()))
        .unwrap();

    assert_eq!(token.get(), 5);
    assert_eq!(logits[7], f32::NEG_INFINITY);
}

#[test]
fn sample_masks_metadata_initial_token_text_only_before_first_generation() {
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(PolicyTokenizer::new(
        6,
        &[
            ("normal", 0),
            ("<s>", 1),
            ("<unk>", 2),
            ("</s>", 3),
            ("ok", 4),
            ("blocked-once", 5),
        ],
    ));
    let mut request = policy_request();
    request.metadata.insert(
        "ferrum_initial_forbidden_token_texts".to_string(),
        serde_json::json!(["blocked-once"]),
    );
    let mut state =
        SequenceState::new_with_tokenizer(request, vec![TokenId::new(0)], Some(tokenizer));
    let LogitsReturnPolicy::GreedyArgmax {
        token_mask: Some(mask),
        repetition_penalty: None,
    } = state.model_decode_logits_policy()
    else {
        panic!("first greedy decode should use the initial token mask");
    };
    assert_eq!(mask.valid_token_mask[5], 0);

    let mut first_logits = vec![0.0f32; 6];
    first_logits[0] = 1.0;
    first_logits[5] = 100.0;
    let first = state
        .sample_and_commit_with_processors(&mut first_logits)
        .unwrap();
    assert_eq!(first.get(), 0);
    assert_eq!(first_logits[5], f32::NEG_INFINITY);

    let LogitsReturnPolicy::GreedyArgmax {
        token_mask: Some(mask),
        repetition_penalty: None,
    } = state.model_decode_logits_policy()
    else {
        panic!("subsequent greedy decode should use the regular token mask");
    };
    assert_eq!(mask.valid_token_mask[5], 1);
    let mut next_logits = vec![0.0f32; 6];
    next_logits[0] = 1.0;
    next_logits[5] = 100.0;
    let next = state
        .sample_and_commit_with_processors(&mut next_logits)
        .unwrap();
    assert_eq!(next.get(), 5);
    assert_eq!(next_logits[5], 100.0);
}
