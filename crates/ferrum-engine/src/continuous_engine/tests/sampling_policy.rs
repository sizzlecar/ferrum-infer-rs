use super::*;

#[test]
fn model_decode_logits_policy_keeps_repetition_penalty_on_greedy_argmax_path() {
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(PolicyTokenizer::new(
        4,
        &[("normal", 0), ("<s>", 1), ("<unk>", 2), ("ok", 3)],
    ));
    let mut request = policy_request();
    request.sampling_params.repetition_penalty = 1.1;
    let mut state =
        SequenceState::new_with_tokenizer(request, vec![TokenId::new(0)], Some(tokenizer));
    state.generated_tokens = vec![TokenId::new(3), TokenId::new(3), TokenId::new(0)];

    let LogitsReturnPolicy::GreedyArgmax {
        token_mask: Some(mask),
        repetition_penalty: Some(penalty),
    } = state.model_decode_logits_policy()
    else {
        panic!("greedy repetition penalty should use model-side argmax policy");
    };
    assert_eq!(mask.valid_token_mask[2], 0);
    assert_eq!(penalty.penalty(), 1.1);
    assert_eq!(penalty.token_ids(), &[3, 0]);
}

#[test]
fn request_sampling_plan_applies_presence_and_frequency_penalties() {
    let mut request = policy_request();
    request.sampling_params.temperature = 0.0;
    request.sampling_params.repetition_penalty = 1.0;
    request.sampling_params.presence_penalty = 1.5;
    request.sampling_params.frequency_penalty = 0.5;
    let mut state = SequenceState::new(request, vec![TokenId::new(0)]);
    state.generated_tokens = vec![TokenId::new(1), TokenId::new(1)];
    state
        .sampling_history
        .record(TokenId::new(1), &mut state.output_semantic)
        .unwrap();
    state
        .sampling_history
        .record(TokenId::new(1), &mut state.output_semantic)
        .unwrap();

    assert_eq!(
        state.sampling_plan.processor_chain.processor_names(),
        vec!["presence_frequency_penalty"]
    );

    let mut logits = vec![0.0, 3.0, 2.0];
    let token = state
        .sample_and_commit_with_processors(&mut logits)
        .unwrap();

    assert_eq!(token, TokenId::new(2));
    assert_eq!(
        state.generated_tokens,
        [TokenId::new(1), TokenId::new(1), token]
    );
    assert!((logits[1] - 0.5).abs() < 1e-6);
    assert_eq!(
        state
            .sampling_history
            .token_frequencies()
            .get(&TokenId::new(2)),
        Some(&1)
    );
}

#[test]
fn sampling_history_transitions_keep_scope_and_frequency_table_consistent() {
    let mut credit = OutputBudget::new(Default::default())
        .unwrap()
        .try_open_session()
        .unwrap()
        .try_reserve_semantic(0)
        .unwrap();
    let mut history = SequenceSamplingHistory::default();
    let generated = vec![
        TokenId::new(1),
        TokenId::new(1),
        TokenId::new(2),
        TokenId::new(3),
    ];
    for &token in &generated {
        history.record(token, &mut credit).unwrap();
    }
    assert_eq!(
        history.scope(),
        SequenceSamplingHistoryScope::FullGeneration
    );
    assert_eq!(history.previous_tokens(&generated).unwrap(), &generated);
    assert_eq!(history.token_frequencies().get(&TokenId::new(1)), Some(&2));

    assert_eq!(
        credit.bytes(),
        3 * (std::mem::size_of::<TokenId>() + std::mem::size_of::<usize>())
    );
    assert!(history.enter_hidden_structured_output(&mut credit).unwrap());
    assert_eq!(history.previous_tokens(&generated).unwrap(), &[]);
    assert!(history.token_frequencies().is_empty());
    assert_eq!(credit.bytes(), 0);
    history.record(TokenId::new(4), &mut credit).unwrap();
    assert!(history.token_frequencies().is_empty());

    assert!(history
        .activate_visible_structured_output(2, &generated, &mut credit)
        .unwrap());
    assert_eq!(
        history.scope(),
        SequenceSamplingHistoryScope::VisibleStructuredOutput {
            start_token_index: 2
        }
    );
    assert_eq!(
        history.previous_tokens(&generated).unwrap(),
        &[TokenId::new(2), TokenId::new(3)]
    );
    assert_eq!(history.token_frequencies().len(), 2);
    assert_eq!(
        credit.bytes(),
        2 * (std::mem::size_of::<TokenId>() + std::mem::size_of::<usize>())
    );
    assert!(!history
        .activate_visible_structured_output(2, &generated, &mut credit)
        .unwrap());
    assert!(history
        .activate_visible_structured_output(generated.len() + 1, &generated, &mut credit)
        .is_err());
}

#[test]
fn sequence_rejects_unrepresented_sampling_modes_before_execution() {
    let mut request = policy_request();
    request.sampling_params.typical_p = Some(0.9);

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

    assert!(error.contains("tfs, typical_p, and mirostat are not supported"));
}

#[test]
fn model_decode_logits_policy_requires_full_for_structured_output() {
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(PolicyTokenizer::new(
        4,
        &[("normal", 0), ("<s>", 1), ("<unk>", 2), ("ok", 3)],
    ));
    let mut request = policy_request();
    request.sampling_params.response_format = ferrum_types::ResponseFormat::JsonObject;
    let state = SequenceState::new_with_tokenizer(request, vec![TokenId::new(0)], Some(tokenizer));

    assert!(matches!(
        state.model_decode_logits_policy(),
        LogitsReturnPolicy::FullLogits
    ));
    assert!(state.has_structured_output_constraint());
}

#[test]
fn token_policy_cache_keeps_request_control_allowances_isolated() {
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(PolicyTokenizer::new(
        8,
        &[
            ("normal", 0),
            ("<s>", 1),
            ("<unk>", 2),
            ("</s>", 3),
            ("<pad>", 4),
        ],
    ));
    let no_allowances = HashSet::new();
    let forbidden = cached_forbidden_generation_tokens(&tokenizer, &no_allowances);
    assert!(forbidden.contains(&2));

    let allowed = HashSet::from([2]);
    let request_forbidden = cached_forbidden_generation_tokens(&tokenizer, &allowed);
    assert!(!request_forbidden.contains(&2));

    let next_request_forbidden = cached_forbidden_generation_tokens(&tokenizer, &no_allowances);
    assert!(
        next_request_forbidden.contains(&2),
        "one request's allowed controls must not mutate the shared base policy"
    );
}

#[test]
fn token_policy_cache_rejects_an_expired_tokenizer_identity() {
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(PolicyTokenizer::new(
        9,
        &[
            ("normal", 0),
            ("<s>", 1),
            ("<unk>", 2),
            ("</s>", 3),
            ("<pad>", 4),
        ],
    ));
    let expired_tokenizer: Arc<dyn Tokenizer + Send + Sync> =
        Arc::new(PolicyTokenizer::new(9, &[("stale", 0)]));
    let expired_identity = Arc::downgrade(&expired_tokenizer);
    drop(expired_tokenizer);

    let key = (tokenizer_cache_key(&tokenizer), tokenizer.vocab_size());
    let cache = TOKEN_POLICY_CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
    cache.lock().expect("token policy cache poisoned").insert(
        key,
        TokenPolicyCacheEntry {
            tokenizer: expired_identity,
            forbidden: HashSet::from([u32::MAX]),
            model_greedy_forbidden: HashSet::from([u32::MAX]),
        },
    );

    let forbidden = cached_forbidden_generation_tokens(&tokenizer, &HashSet::new());
    assert!(
        !forbidden.contains(&u32::MAX),
        "an expired tokenizer identity must not return stale policy data"
    );
    assert!(forbidden.contains(&2));

    cache
        .lock()
        .expect("token policy cache poisoned")
        .remove(&key);
}

#[test]
fn model_greedy_argmax_output_accepts_masked_policy_token_and_tracks_frequency() {
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(PolicyTokenizer::new(
        4,
        &[("normal", 0), ("<s>", 1), ("<unk>", 2), ("ok", 3)],
    ));
    let mut state = SequenceState::new_with_tokenizer(
        policy_request(),
        vec![TokenId::new(0)],
        Some(tokenizer.clone()),
    );

    assert!(state.requires_full_logits_for_sampling());
    state
        .validate_and_commit_model_greedy_argmax_token(Some(tokenizer.as_ref()), TokenId::new(0))
        .unwrap();
    assert_eq!(
        state
            .sampling_history
            .token_frequencies()
            .get(&TokenId::new(0)),
        Some(&1)
    );
    let err = state
        .validate_and_commit_model_greedy_argmax_token(Some(tokenizer.as_ref()), TokenId::new(2))
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("model greedy argmax returned a forbidden token"),
        "model-side greedy argmax must not bypass forbidden token masks: {err}"
    );
    assert!(err.contains("token_id=2"), "{err}");
    assert!(err.contains("token_text=\"<unk>\""), "{err}");
    assert!(err.contains("forbidden_count="), "{err}");
    assert!(err.contains("argmax_mask="), "{err}");
    assert!(err.contains("value=0"), "{err}");
}

#[test]
fn model_greedy_argmax_output_rejects_non_greedy_request() {
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(PolicyTokenizer::new(
        4,
        &[("normal", 0), ("<s>", 1), ("<unk>", 2), ("ok", 3)],
    ));
    let mut request = policy_request();
    request.sampling_params.top_p = 0.8;
    let mut state =
        SequenceState::new_with_tokenizer(request, vec![TokenId::new(0)], Some(tokenizer.clone()));

    assert!(state
        .validate_and_commit_model_greedy_argmax_token(Some(tokenizer.as_ref()), TokenId::new(0))
        .is_err());
}

#[test]
fn single_token_stop_sequence_also_matches_composite_decoded_token() {
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(PolicyTokenizer::new(
        8,
        &[("OK", 5), ("\n", 6), ("OK \n\n", 7)],
    ));
    let mut request = policy_request();
    request.sampling_params.stop_sequences = vec!["\n".to_string()];
    let mut state =
        SequenceState::new_with_tokenizer(request, vec![TokenId::new(0)], Some(tokenizer.clone()));

    assert!(state.stop_token_ids.contains(&6));
    assert!(state.stop_text_seqs.contains(&"\n".to_string()));

    state.generated_tokens.push(TokenId::new(7));

    assert_eq!(
        state.stop_reason(Some(tokenizer.as_ref())),
        Some(FinishReason::Stop)
    );
}
