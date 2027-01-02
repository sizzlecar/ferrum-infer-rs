use super::*;

#[test]
fn sample_masks_unknown_pad_reserved_and_bos_tokens() {
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(PolicyTokenizer::new(
        10,
        &[
            ("normal", 0),
            ("<s>", 1),
            ("<unk>", 2),
            ("</s>", 3),
            ("[PAD151935]", 4),
            ("<|reserved_special_token_0|>", 5),
            ("ok", 6),
            ("other", 7),
            ("byte-fallback", 8),
            ("\u{00ef}\u{00bf}\u{00bd}", 9),
        ],
    ));
    let mut state =
        SequenceState::new_with_tokenizer(policy_request(), vec![TokenId::new(0)], Some(tokenizer));
    let mut logits = vec![0.0f32; 10];
    logits[1] = 100.0;
    logits[2] = 99.0;
    logits[4] = 98.0;
    logits[5] = 97.0;
    logits[8] = 96.0;
    logits[9] = 95.0;
    logits[6] = 1.0;

    let token = state
        .sample_and_commit_with_processors(&mut logits)
        .unwrap();

    assert_eq!(token.get(), 6);
    for token_id in [1usize, 2, 4, 5, 8, 9] {
        assert_eq!(logits[token_id], f32::NEG_INFINITY);
    }
}

#[test]
fn sample_masks_tokenizer_vocab_holes() {
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(PolicyTokenizer::new(
        12,
        &[
            ("normal", 0),
            ("<s>", 1),
            ("<unk>", 2),
            ("</s>", 3),
            ("<pad>", 4),
            ("ok", 6),
        ],
    ));
    let mut state =
        SequenceState::new_with_tokenizer(policy_request(), vec![TokenId::new(0)], Some(tokenizer));
    let mut logits = vec![0.0f32; 12];
    logits[11] = 100.0;
    logits[6] = 1.0;

    let token = state
        .sample_and_commit_with_processors(&mut logits)
        .unwrap();

    assert_eq!(token.get(), 6);
    assert_eq!(logits[11], f32::NEG_INFINITY);
}

#[test]
fn sampling_rejects_when_engine_masks_remove_the_last_finite_candidate() {
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(PolicyTokenizer::new(
        6,
        &[
            ("normal", 0),
            ("<s>", 1),
            ("<unk>", 2),
            ("</s>", 3),
            ("<pad>", 4),
            ("ok", 5),
        ],
    ));
    let mut state =
        SequenceState::new_with_tokenizer(policy_request(), vec![TokenId::new(0)], Some(tokenizer));
    let mut logits = vec![f32::NEG_INFINITY; 6];
    logits[2] = 100.0;

    let error = state
        .sample_and_commit_with_processors(&mut logits)
        .expect_err("a forbidden token must not become an arbitrary greedy fallback");

    assert_eq!(logits[2], f32::NEG_INFINITY);
    assert!(
        error
            .to_string()
            .contains("engine sampling policies have no finite token"),
        "{error}"
    );
}

#[test]
fn structured_sampling_preserves_split_utf8_fragments_and_masks_model_vocab_holes() {
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> =
        Arc::new(FragmentedUtf8PolicyTokenizer::new());
    let fire_head = TokenId::new(FragmentedUtf8PolicyTokenizer::FIRE_HEAD);
    let fire_tail = TokenId::new(FragmentedUtf8PolicyTokenizer::FIRE_TAIL);
    assert!(tokenizer
        .decode(&[fire_head], true)
        .unwrap()
        .contains('\u{FFFD}'));
    assert!(tokenizer
        .decode(&[fire_tail], true)
        .unwrap()
        .contains('\u{FFFD}'));
    assert_eq!(
        tokenizer.decode(&[fire_head, fire_tail], true).unwrap(),
        "🔥"
    );

    let forbidden = cached_forbidden_generation_tokens(&tokenizer, &HashSet::new());
    assert!(!forbidden.contains(&fire_head.get()));
    assert!(!forbidden.contains(&fire_tail.get()));
    assert!(forbidden.contains(&FragmentedUtf8PolicyTokenizer::REPLACEMENT));

    let mut request = policy_request();
    request.sampling_params.response_format = ferrum_types::ResponseFormat::JsonSchema(
        r#"{"type":"object","properties":{"value":{"const":"\ud83d\udd25"}},"required":["value"],"additionalProperties":false}"#
            .to_string(),
    );
    let mut state = SequenceState::new_with_tokenizer_and_model_vocab_size(
        request,
        vec![TokenId::new(0)],
        Some(Arc::clone(&tokenizer)),
        Some(FragmentedUtf8PolicyTokenizer::MODEL_VOCAB_SIZE),
    );
    let prefix = "{\"value\":\"";
    state.generated_tokens = tokenizer.encode(prefix, false).unwrap();

    let hole = FragmentedUtf8PolicyTokenizer::MODEL_VOCAB_SIZE - 1;
    let mut head_logits = vec![f32::NEG_INFINITY; FragmentedUtf8PolicyTokenizer::MODEL_VOCAB_SIZE];
    head_logits[usize::from(fire_head)] = 10.0;
    head_logits[hole] = 100.0;
    let sampled_head = state
        .sample_and_commit_with_processors_and_tokenizer(&mut head_logits, Some(tokenizer.as_ref()))
        .expect("the legal UTF-8 head fragment must remain selectable");
    assert_eq!(sampled_head, fire_head);
    assert_eq!(head_logits[hole], f32::NEG_INFINITY);

    let mut tail_logits = vec![f32::NEG_INFINITY; FragmentedUtf8PolicyTokenizer::MODEL_VOCAB_SIZE];
    tail_logits[usize::from(fire_tail)] = 10.0;
    tail_logits[hole] = 100.0;
    let sampled_tail = state
        .sample_and_commit_with_processors_and_tokenizer(&mut tail_logits, Some(tokenizer.as_ref()))
        .expect("the legal UTF-8 tail fragment must remain selectable");
    assert_eq!(sampled_tail, fire_tail);
    assert_eq!(tail_logits[hole], f32::NEG_INFINITY);

    assert_eq!(
        tokenizer.decode(&state.generated_tokens, true).unwrap(),
        format!("{prefix}🔥")
    );
}

#[test]
fn utf8_fragment_classifier_rejects_bytes_that_cannot_form_valid_text() {
    for bytes in [
        &[0xF0, 0x9F][..],
        &[0x94, 0xA5][..],
        &[0x94, b'x'][..],
        &[0xF0, 0x9F, 0x94, 0xA5][..],
        b"Ferrum".as_slice(),
    ] {
        assert!(is_potential_utf8_fragment(bytes), "bytes={bytes:?}");
    }

    for bytes in [
        &[][..],
        &[0xFF][..],
        &[0xC0, 0x80][..],
        &[0xF0, 0x80][..],
        &[0xED, 0xA0][..],
        &[0xF4, 0x90][..],
        &[0x80, 0x80, 0x80, 0x80][..],
        &[0xF0, 0x9F, b'x'][..],
    ] {
        assert!(!is_potential_utf8_fragment(bytes), "bytes={bytes:?}");
    }
}

#[test]
fn sample_resamples_candidate_that_would_flush_replacement_char() {
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(PolicyTokenizer::new(
        8,
        &[
            ("normal", 0),
            ("<s>", 1),
            ("<unk>", 2),
            ("</s>", 3),
            ("<pad>", 4),
            ("bad-byte-lead", 5),
            ("ok", 6),
            ("valid-byte-cont", 7),
        ],
    ));
    let mut state = SequenceState::new_with_tokenizer(
        policy_request(),
        vec![TokenId::new(0)],
        Some(tokenizer.clone()),
    );
    state.generated_tokens.push(TokenId::new(5));

    let mut logits = vec![0.0f32; 8];
    logits[6] = 100.0;
    logits[7] = 1.0;

    let token = state
        .sample_and_commit_with_processors_and_tokenizer(&mut logits, Some(tokenizer.as_ref()))
        .unwrap();

    assert_eq!(token.get(), 7);
    assert_eq!(logits[6], f32::NEG_INFINITY);
}

#[test]
fn sample_resamples_orphan_utf8_continuation_without_pending_lead() {
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> =
        Arc::new(FragmentedUtf8PolicyTokenizer::new());
    let orphan_continuation = TokenId::new(FragmentedUtf8PolicyTokenizer::FIRE_TAIL);
    let normal = TokenId::new(b'x' as u32);
    let mut state = SequenceState::new_with_tokenizer_and_model_vocab_size(
        policy_request(),
        vec![TokenId::new(0)],
        Some(Arc::clone(&tokenizer)),
        Some(FragmentedUtf8PolicyTokenizer::MODEL_VOCAB_SIZE),
    );
    let mut logits = vec![f32::NEG_INFINITY; FragmentedUtf8PolicyTokenizer::MODEL_VOCAB_SIZE];
    logits[usize::from(orphan_continuation)] = 100.0;
    logits[usize::from(normal)] = 1.0;

    let sampled = state
        .sample_and_commit_with_processors_and_tokenizer(&mut logits, Some(tokenizer.as_ref()))
        .expect("full-logits sampling must recover from an orphan UTF-8 continuation");

    assert_eq!(sampled, normal);
    assert_eq!(logits[usize::from(orphan_continuation)], f32::NEG_INFINITY);
}

#[test]
fn pending_utf8_fragment_temporarily_requires_full_logits_for_resampling() {
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> =
        Arc::new(FragmentedUtf8PolicyTokenizer::new());
    let fire_head = TokenId::new(FragmentedUtf8PolicyTokenizer::FIRE_HEAD);
    let fire_tail = TokenId::new(FragmentedUtf8PolicyTokenizer::FIRE_TAIL);
    let mut state = SequenceState::new_with_tokenizer_and_model_vocab_size(
        policy_request(),
        vec![TokenId::new(0)],
        Some(Arc::clone(&tokenizer)),
        Some(FragmentedUtf8PolicyTokenizer::MODEL_VOCAB_SIZE),
    );

    let LogitsReturnPolicy::GreedyArgmax {
        token_mask: Some(mask),
        repetition_penalty: None,
    } = state.model_decode_logits_policy()
    else {
        panic!("initial greedy decode must carry the byte-validity mask");
    };
    assert_eq!(
        mask.valid_token_mask[usize::from(fire_head)],
        1,
        "a UTF-8 lead fragment must remain selectable"
    );
    assert_eq!(
        mask.valid_token_mask[usize::from(fire_tail)],
        0,
        "an orphan UTF-8 continuation must be masked without a pending lead"
    );

    state
        .validate_and_commit_model_greedy_argmax_token(Some(tokenizer.as_ref()), fire_head)
        .expect("the first half of a valid UTF-8 token pair must remain selectable");
    assert!(state.pending_decoded_utf8_fragment);
    assert_eq!(state.pending_decoded_utf8_bytes, vec![0xF0, 0x9F]);
    assert!(matches!(
        state.model_decode_logits_policy(),
        LogitsReturnPolicy::FullLogits
    ));

    let mut logits = vec![f32::NEG_INFINITY; FragmentedUtf8PolicyTokenizer::MODEL_VOCAB_SIZE];
    logits[b'x' as usize] = 100.0;
    logits[usize::from(fire_tail)] = 1.0;
    let sampled = state
        .sample_and_commit_with_processors_and_tokenizer(&mut logits, Some(tokenizer.as_ref()))
        .expect("full-logits fallback must resample the UTF-8 continuation");

    assert_eq!(sampled, fire_tail);
    assert_eq!(logits[b'x' as usize], f32::NEG_INFINITY);
    assert!(!state.pending_decoded_utf8_fragment);
    assert!(state.pending_decoded_utf8_bytes.is_empty());
    assert!(matches!(
        state.model_decode_logits_policy(),
        LogitsReturnPolicy::GreedyArgmax { .. }
    ));
    assert_eq!(
        tokenizer.decode(&state.generated_tokens, true).unwrap(),
        "🔥"
    );
}

#[test]
fn sample_candidate_checks_from_streamed_text_boundary() {
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(PolicyTokenizer::new(
        7,
        &[
            ("normal", 0),
            ("<s>", 1),
            ("<unk>", 2),
            ("</s>", 3),
            ("<pad>", 4),
            ("byte-fallback", 5),
            ("ok", 6),
        ],
    ));
    let mut state = SequenceState::new_with_tokenizer(
        policy_request(),
        vec![TokenId::new(0)],
        Some(tokenizer.clone()),
    );
    state.generated_tokens.push(TokenId::new(5));
    state.streamed_text_len = 0;

    assert!(state.sample_candidate_decodes_to_forbidden_output(
        Some(tokenizer.as_ref()),
        state.streamed_text_len,
        TokenId::new(6),
        None,
    ));
}

#[test]
fn sample_allows_generated_control_tokens_above_base_vocab() {
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(PolicyTokenizer::new(
        6,
        &[
            ("normal", 0),
            ("<s>", 1),
            ("<unk>", 2),
            ("</s>", 3),
            ("ok", 4),
            ("</think>", 5),
            ("[PAD151935]", 6),
        ],
    ));
    let mut state =
        SequenceState::new_with_tokenizer(policy_request(), vec![TokenId::new(0)], Some(tokenizer));
    assert!(
        state.requires_full_logits_for_sampling(),
        "extended control-token masks require full logits; GPU argmax would bypass them"
    );
    let mut logits = vec![0.0f32; 7];
    logits[4] = 1.0;
    logits[5] = 90.0;
    logits[6] = 100.0;

    let token = state
        .sample_and_commit_with_processors(&mut logits)
        .unwrap();

    assert_eq!(token.get(), 5);
    assert_eq!(logits[5], 90.0);
    assert_eq!(logits[6], f32::NEG_INFINITY);
}
