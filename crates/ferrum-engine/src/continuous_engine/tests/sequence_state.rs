use super::*;

#[test]
fn test_sequence_state() {
    let request = InferenceRequest {
        id: RequestId::new(),
        prompt: "test".to_string(),
        model_id: ferrum_types::ModelId::new("test"),
        sampling_params: SamplingParams::default(),
        stream: false,
        priority: Priority::Normal,
        client_id: None,
        session_id: None,
        created_at: chrono::Utc::now(),
        ingress: None,
        prompt_media: Vec::new(),
        api_request: None,
        evidence_request: Default::default(),
        metadata: HashMap::new(),
    };

    let tokens = vec![TokenId::new(1), TokenId::new(2)];
    let state = SequenceState::new(request, tokens);

    assert_eq!(state.phase, RequestPhase::Waiting);
    assert_eq!(state.total_tokens(), 2);
    assert!(!state.prefill_complete);
}

#[test]
fn sequence_terminal_token_trace_is_bounded_and_stable() {
    let request = policy_request();
    let prompt = (0..300).map(TokenId::new).collect::<Vec<_>>();
    let mut state = SequenceState::new(request, prompt);
    state.generated_tokens = (1_000..1_400).map(TokenId::new).collect();

    let first = SequenceTokenTraceEvidence::capture(&state);
    let second = SequenceTokenTraceEvidence::capture(&state);

    assert_eq!(first, second);
    assert_eq!(first.prompt_token_count, 300);
    assert_eq!(
        first.prompt_token_prefix.len(),
        TOKEN_TRACE_PROMPT_PREFIX_LIMIT
    );
    assert_eq!(first.prompt_token_prefix.first(), Some(&0));
    assert_eq!(first.prompt_token_tail.len(), TOKEN_TRACE_PROMPT_TAIL_LIMIT);
    assert_eq!(first.prompt_token_tail.first(), Some(&172));
    assert_eq!(first.prompt_token_tail.last(), Some(&299));
    assert_eq!(first.generated_token_count, 400);
    assert_eq!(
        first.generated_token_prefix.len(),
        TOKEN_TRACE_GENERATED_PREFIX_LIMIT
    );
    assert_eq!(first.generated_token_prefix.first(), Some(&1_000));
    assert_eq!(first.generated_token_prefix.last(), Some(&1_255));
    assert_eq!(
        first.generated_token_tail.len(),
        TOKEN_TRACE_GENERATED_TAIL_LIMIT
    );
    assert_eq!(first.generated_token_tail.first(), Some(&1_368));
    assert_eq!(first.generated_token_tail.last(), Some(&1_399));

    state.generated_tokens[0] = TokenId::new(2_000);
    let changed = SequenceTokenTraceEvidence::capture(&state);
    assert_ne!(first.generated_token_sha256, changed.generated_token_sha256);
}

#[test]
fn sequence_state_detects_closed_run_and_serve_receivers() {
    let mut run_sequence = SequenceState::new(policy_request(), vec![TokenId::new(1)]);
    let (response_sender, response_receiver) = tokio::sync::oneshot::channel();
    run_sequence.response_sender = Some(response_sender);
    assert!(!run_sequence.client_receiver_closed());
    drop(response_receiver);
    assert!(run_sequence.client_receiver_closed());

    let mut serve_sequence = SequenceState::new(policy_request(), vec![TokenId::new(1)]);
    let budget = OutputBudget::new(ferrum_types::OutputConfig::default()).unwrap();
    let (stream_sender, stream_receiver) = OutputSender::new(
        Weak::new(),
        serve_sequence.original_request.id.clone(),
        budget.try_open_session().unwrap(),
        1,
    );
    serve_sequence.stream_sender = Some(stream_sender);
    assert!(!serve_sequence.client_receiver_closed());
    drop(stream_receiver);
    assert!(serve_sequence.client_receiver_closed());
}

#[test]
fn sequence_stop_reason_distinguishes_user_stop_from_natural_eos() {
    let mut tokenizer = PolicyTokenizer::new(
        8,
        &[
            ("prompt", 0),
            ("<eos>", 3),
            ("STOP", 6),
            ("answerSTOPtail", 7),
        ],
    );
    tokenizer.special.extra_eos_tokens = vec![TokenId::new(7)];
    tokenizer.hidden_decode_token_ids.insert(3);
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(tokenizer);
    assert_eq!(tokenizer.decode(&[TokenId::new(3)], true).unwrap(), "");
    for (label, ignore_eos, stops, token, max_tokens, expected) in [
        (
            "natural EOS precedes length",
            false,
            vec![],
            3,
            1,
            Some(FinishReason::EOS),
        ),
        ("ignored natural EOS", true, vec![], 3, 2, None),
        (
            "ignored EOS reaches length",
            true,
            vec![],
            3,
            1,
            Some(FinishReason::Length),
        ),
        (
            "user stop precedes length",
            false,
            vec!["STOP"],
            6,
            1,
            Some(FinishReason::Stop),
        ),
        (
            "hidden EOS is explicitly a user stop",
            false,
            vec!["<eos>"],
            3,
            1,
            Some(FinishReason::Stop),
        ),
        (
            "ignore EOS preserves colliding user stop",
            true,
            vec!["<eos>"],
            3,
            1,
            Some(FinishReason::Stop),
        ),
        (
            "text stop inside EOS precedes EOS and length",
            false,
            vec!["STOP"],
            7,
            1,
            Some(FinishReason::Stop),
        ),
    ] {
        let mut request = policy_request();
        request.sampling_params.stop_sequences = stops.into_iter().map(str::to_string).collect();
        request.sampling_params.max_tokens = max_tokens;
        request.metadata.insert(
            "ferrum_ignore_eos".to_string(),
            serde_json::json!(ignore_eos),
        );
        let mut state = SequenceState::new_with_tokenizer(
            request,
            vec![TokenId::new(0)],
            Some(Arc::clone(&tokenizer)),
        );
        state.generated_tokens.push(TokenId::new(token));
        assert_eq!(
            state.stop_reason(Some(tokenizer.as_ref())),
            expected,
            "{label}"
        );
    }
}

#[test]
fn sequence_state_detects_text_stop_before_length() {
    let tokenizer = PolicyTokenizer::new(8, &[("OK", 5), ("<END>", 6), ("TAIL", 7)]);
    let mut request = policy_request();
    request.sampling_params.max_tokens = 3;
    let mut state = SequenceState::new(request, vec![TokenId::new(0)]);
    state.generated_tokens = vec![TokenId::new(5), TokenId::new(6), TokenId::new(7)];
    state.stop_text_seqs = vec!["<END>".to_string()];

    assert_eq!(
        state.stop_reason(Some(&tokenizer)),
        Some(FinishReason::Stop)
    );
}

#[test]
fn model_decode_metadata_marks_structured_requests_for_full_logits() {
    let plain = SequenceState::new(policy_request(), vec![TokenId::new(0)]);
    assert_eq!(
        plain
            .model_decode_metadata()
            .get("ferrum_require_full_logits")
            .and_then(|value| value.as_bool()),
        None
    );
    assert_eq!(
        plain
            .model_decode_metadata()
            .get("ferrum_kv_capacity_hint")
            .and_then(|value| value.as_u64()),
        Some((1 + plain.sampling_params.max_tokens.saturating_sub(1)) as u64)
    );
    assert_eq!(
        plain
            .model_decode_metadata()
            .get("ferrum_kv_admission_target_len")
            .and_then(|value| value.as_u64()),
        Some(plain.prefill_context_len() as u64)
    );

    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(PolicyTokenizer::new(
        4,
        &[("normal", 0), ("<s>", 1), ("<unk>", 2), ("ok", 3)],
    ));
    let mut request = policy_request();
    request.sampling_params.response_format = ferrum_types::ResponseFormat::JsonObject;
    let structured = SequenceState::new_with_tokenizer(
        request,
        vec![TokenId::new(0)],
        Some(Arc::clone(&tokenizer)),
    );
    assert_eq!(
        structured
            .model_decode_metadata()
            .get("ferrum_require_full_logits")
            .and_then(|value| value.as_bool()),
        Some(true)
    );

    let mut request = policy_request();
    request.sampling_params.response_format = ferrum_types::ResponseFormat::JsonSchema(
        r#"{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}"#
            .to_string(),
    );
    let json_schema =
        SequenceState::new_with_tokenizer(request, vec![TokenId::new(0)], Some(tokenizer));
    assert_eq!(
        json_schema
            .model_decode_metadata()
            .get("ferrum_require_full_logits")
            .and_then(|value| value.as_bool()),
        Some(true)
    );
}

#[test]
fn structured_sequence_requires_a_tokenizer_aware_grammar_factory() {
    let mut request = policy_request();
    request.sampling_params.response_format = ferrum_types::ResponseFormat::JsonObject;

    let error = SequenceState::try_new_with_tokenizer_model_vocab_and_structured_factory(
        request,
        vec![TokenId::new(0)],
        None,
        None,
        None,
        OutputBudget::new(Default::default())
            .unwrap()
            .try_open_session()
            .unwrap(),
    )
    .unwrap_err()
    .to_string();

    assert!(
        error.contains("structured output requires a tokenizer-aware grammar factory"),
        "{error}"
    );
}

#[test]
fn sequence_state_prefill_context_preserves_generated_tokens_for_kv_recompute() {
    let mut state = SequenceState::new(policy_request(), vec![TokenId::new(10), TokenId::new(11)]);
    state.generated_tokens = vec![TokenId::new(12), TokenId::new(13)];

    assert_eq!(
        state.prefill_context_tokens(),
        vec![
            TokenId::new(10),
            TokenId::new(11),
            TokenId::new(12),
            TokenId::new(13)
        ]
    );
    assert_eq!(state.prefill_context_len(), 4);
    assert!(
        state
            .model_decode_metadata()
            .get("ferrum_kv_capacity_hint")
            .and_then(|value| value.as_u64())
            .unwrap()
            >= state.prefill_context_len() as u64
    );
    assert_eq!(
        state
            .model_decode_metadata()
            .get("ferrum_kv_admission_target_len")
            .and_then(|value| value.as_u64()),
        Some(state.prefill_context_len() as u64)
    );
}

/// Recompute resumes from token history, not from serialized/swapped KV. The
/// scheduler/deferral tests above cover requeueing; this exercises the actual CPU
/// model cache and logical token history. The common close-registry tests cover
/// the actual Engine requeue transition and exact incarnation ownership.
#[test]
fn cpu_kv_recompute_matches_uninterrupted_logits_and_preserves_peer() {
    use ferrum_models::test_support::{tiny_llama_model, TinyLlamaConfig};

    fn assert_logits_equal(label: &str, expected: &[f32], actual: &[f32], vocab: usize) {
        assert_eq!(expected.len(), vocab, "{label}: reference vocabulary");
        assert_eq!(actual.len(), vocab, "{label}: actual vocabulary");
        for (index, (&expected, &actual)) in expected.iter().zip(actual).enumerate() {
            assert!(
                expected.is_finite() && actual.is_finite(),
                "{label}: nonfinite logit at {index}: {expected} vs {actual}"
            );
            assert!(
                (expected - actual).abs() <= 1e-5,
                "{label}: logit {index} differs: {expected} vs {actual}"
            );
        }
    }

    // Both the first sampled token and a later decode boundary leave one
    // generated token outside KV. Neither may be omitted when rebuilding it.
    for completed_decodes in [0, 2] {
        let cfg = TinyLlamaConfig::default();
        let mut model = tiny_llama_model(&cfg);
        let mut reference = tiny_llama_model(&cfg);
        let mut peer_reference = tiny_llama_model(&cfg);
        let cache_id = "recompute-request";
        let peer_id = "independent-request";
        let prompt = [3, 11, 6];
        let peer_prompt = [7, 2, 13, 5];
        let mut state = SequenceState::new(
            policy_request(),
            prompt.iter().copied().map(TokenId::new).collect(),
        );

        let mut logits = model.prefill(cache_id, &prompt);
        assert_logits_equal(
            "initial prefill",
            &reference.prefill(cache_id, &prompt),
            &logits,
            cfg.vocab_size,
        );
        let mut pending = state
            .sample_and_commit_with_processors(&mut logits)
            .expect("sample initial CPU logits");
        for offset in 0..completed_decodes {
            let position = (prompt.len() + offset) as u32;
            logits = model.decode(cache_id, pending.get(), position);
            assert_logits_equal(
                "decode before preemption",
                &reference.decode(cache_id, pending.get(), position),
                &logits,
                cfg.vocab_size,
            );
            pending = state
                .sample_and_commit_with_processors(&mut logits)
                .expect("sample CPU decode logits");
        }

        assert_logits_equal(
            "peer prefill",
            &peer_reference.prefill(peer_id, &peer_prompt),
            &model.prefill(peer_id, &peer_prompt),
            cfg.vocab_size,
        );
        let peer_position = peer_prompt.len() as u32;
        assert_logits_equal(
            "peer decode before release",
            &peer_reference.decode(peer_id, 17, peer_position),
            &model.decode(peer_id, 17, peer_position),
            cfg.vocab_size,
        );
        let peer_len = model.cache_len(peer_id);
        let cached_len = model.cache_len(cache_id);
        assert_eq!(cached_len, prompt.len() + completed_decodes);
        assert_eq!(state.prefill_context_len(), cached_len + 1);
        assert_eq!(state.generated_tokens.last(), Some(&pending));
        let generated_before = state.generated_tokens.clone();
        state.tokens_this_iteration = 1;

        model.release(cache_id);
        assert_eq!(model.cache_len(cache_id), 0, "old physical KV must be gone");
        assert_eq!(
            model.cache_len(peer_id),
            peer_len,
            "release must be isolated"
        );
        assert_eq!(state.generated_tokens, generated_before);

        // An independent request continues while the first has no physical KV.
        assert_logits_equal(
            "peer decode while request is released",
            &peer_reference.decode(peer_id, 19, peer_len as u32),
            &model.decode(peer_id, 19, peer_len as u32),
            cfg.vocab_size,
        );
        assert_eq!(model.cache_len(cache_id), 0);
        let history: Vec<u32> = state
            .prefill_context_tokens()
            .iter()
            .map(|token| token.get())
            .collect();
        assert_eq!(history.len(), cached_len + 1);
        assert_eq!(history.last(), Some(&pending.get()));
        let expected = reference.decode(cache_id, pending.get(), cached_len as u32);
        logits = model.prefill(cache_id, &history);
        assert_logits_equal("recomputed prefill", &expected, &logits, cfg.vocab_size);
        assert_eq!(model.cache_len(cache_id), history.len());
        assert_eq!(model.cache_len(peer_id), peer_len + 1);

        // Compare the whole distribution after further autoregressive steps,
        // not merely the greedy choice at the restoration point.
        for _ in 0..2 {
            let next = state
                .sample_and_commit_with_processors(&mut logits)
                .expect("sample resumed CPU logits");
            let position = (state.prefill_context_len() - 1) as u32;
            logits = model.decode(cache_id, next.get(), position);
            assert_logits_equal(
                "decode after recompute",
                &reference.decode(cache_id, next.get(), position),
                &logits,
                cfg.vocab_size,
            );
        }
        assert_logits_equal(
            "peer decode after recompute",
            &peer_reference.decode(peer_id, 23, (peer_len + 1) as u32),
            &model.decode(peer_id, 23, (peer_len + 1) as u32),
            cfg.vocab_size,
        );
        let peer_len = model.cache_len(peer_id);
        model.release(cache_id);
        assert_eq!(model.cache_len(cache_id), 0);
        assert_eq!(model.cache_len(peer_id), peer_len);
        model.release(peer_id);
        reference.release(cache_id);
        peer_reference.release(peer_id);
        assert_eq!(model.cache_len(peer_id), 0);
    }
}

#[test]
fn model_decode_metadata_keeps_sampling_masks_on_model_argmax_path() {
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(PolicyTokenizer::new(
        4,
        &[("normal", 0), ("<s>", 1), ("<unk>", 2), ("ok", 3)],
    ));
    let state =
        SequenceState::new_with_tokenizer(policy_request(), vec![TokenId::new(0)], Some(tokenizer));

    assert_eq!(
        state
            .model_decode_metadata()
            .get("ferrum_require_full_logits")
            .and_then(|value| value.as_bool()),
        None
    );
    let LogitsReturnPolicy::GreedyArgmax {
        token_mask: Some(mask),
        repetition_penalty: None,
    } = state.model_decode_logits_policy()
    else {
        panic!("plain greedy decode should use a masked model-side argmax policy");
    };
    assert_eq!(mask.valid_token_mask[0], 1);
    assert_eq!(mask.valid_token_mask[2], 0);
}

#[test]
fn model_decode_argmax_mask_uses_model_vocab_for_extended_stop_tokens() {
    let mut tok = PolicyTokenizer::new(
        4,
        &[
            ("normal", 0),
            ("<s>", 1),
            ("<unk>", 2),
            ("ok", 3),
            ("<pad>", 4),
            ("<|im_end|>", 5),
        ],
    );
    tok.special.eos_token = Some(TokenId::new(5));
    tok.special.pad_token = Some(TokenId::new(4));
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(tok);

    let state = SequenceState::new_with_tokenizer_and_model_vocab_size(
        policy_request(),
        vec![TokenId::new(0)],
        Some(tokenizer),
        Some(6),
    );

    let LogitsReturnPolicy::GreedyArgmax {
        token_mask: Some(mask),
        repetition_penalty: None,
    } = state.model_decode_logits_policy()
    else {
        panic!("plain greedy decode should use a model-side argmax policy");
    };
    assert_eq!(mask.len(), 6);
    assert_eq!(
        mask.valid_token_mask[5], 1,
        "extended EOS must remain selectable"
    );
    assert_eq!(
        mask.valid_token_mask[4], 0,
        "unallowed extended PAD must stay masked"
    );
}
