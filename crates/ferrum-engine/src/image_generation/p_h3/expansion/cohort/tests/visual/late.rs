//! A real visual prefix uses the reserved executor before later peers arrive.
use super::*;
use crate::image_generation::continuous_trace::{
    ImageContinuousTraceLimits, ImageContinuousTraceRecorder,
};
use crate::image_generation::p_h3::expansion::{
    DiagnosticContext, PH3ImagePromptExpansionCohortSelection,
    PH3ImagePromptExpansionDiagnosticPolicy, PH3ImagePromptExpansionWeightResidency,
};

fn opted_in_fixture() -> VisualFixture {
    let mut fixture = VisualFixture::new();
    let assets = Arc::get_mut(&mut fixture.assets).unwrap();
    assets.cohort_selection = PH3ImagePromptExpansionCohortSelection::BeforePrefillWithLateJoin;
    assets.weight_residency = PH3ImagePromptExpansionWeightResidency::Adaptive;
    fixture
}

#[test]
fn late_window_bounds_decode_progress_and_rejects_overflow() {
    assert!(within_late_window(0, 1002, 256, 2048));
    assert!(within_late_window(1002, 1002, 256, 2048));
    assert!(within_late_window(1066, 1002, 256, 2048));
    assert!(!within_late_window(1067, 1002, 256, 2048));
    assert!(!within_late_window(1003, 1002, 2, 2048));
    assert!(within_late_window(1005, 1002, 256, 7));
    assert!(!within_late_window(1006, 1002, 256, 7));
    assert!(!within_late_window(0, usize::MAX, 4, 2));
}

fn sizing(fixture: &VisualFixture, first: &PreparedTextExpansion) -> PreparedExpansionCohort {
    cohort(
        fixture,
        vec![
            first.candidate_metadata().unwrap(),
            first.candidate_metadata().unwrap(),
        ],
    )
}

#[test]
fn sizing_metadata_cannot_execute_or_replace_a_different_head() {
    let fixture = VisualFixture::new();
    let first = fixture.prepare(MIXED);
    let limit = first.engine.runtime.max_model_len.unwrap();
    let mut bounded = sizing(&fixture, &first);
    bounded.reserve_late_members(1, usize::MAX).unwrap();
    assert_eq!(
        bounded.engine.runtime.max_model_len,
        Some(limit + first.tokens.len())
    );
    let mut plan = sizing(&fixture, &first);
    assert!(plan.reserve_late_members(1, limit - 1).is_err());
    plan.reserve_late_members(1, limit).unwrap();
    assert_eq!(plan.engine.runtime.max_model_len, Some(limit));
    assert!(plan.validate_late_seat(&fixture.assets).is_err());
    let mut unbound = cohort(&fixture, vec![first]);
    assert!(plan.try_reserve_prefix(&mut unbound).is_err());
    let host = host();
    let foreign = VisualFixture::new();
    let mut other = foreign.prepare(MIXED);
    bind(&mut other, &host, MIXED);
    let mut other = cohort(&foreign, vec![other]);
    assert!(plan.try_reserve_prefix(&mut other).is_err());
    assert_eq!(other.engine.scheduler.max_running_requests, 1);
    assert!(!other.has_late_reservation());
    bind(&mut unbound.requests[0], &host, MIXED);
    let original = unbound.requests[0].retained_causal_inputs().unwrap();
    plan.try_reserve_prefix(&mut unbound).unwrap();
    assert!(unbound.has_late_reservation());
    // Even a correctly sized plan cannot open a native seat in a default pipeline.
    assert!(unbound.validate_late_seat(&fixture.assets).is_err());
    assert_eq!(unbound.len(), 1);
    assert_eq!(unbound.engine.scheduler.max_running_requests, 2);
    assert!(Arc::ptr_eq(
        &original,
        unbound.requests[0].causal_inputs.as_ref().unwrap()
    ));
    assert!(plan.validate_late_seat(&fixture.assets).is_err());
}

#[tokio::test]
async fn late_visual_admission_preserves_the_first_frontier_and_actual_wave_membership() {
    verify_late_visual_admission(
        PH3ImagePromptExpansionCohortSelection::BeforePrefillWithLateJoin,
        None,
    )
    .await;
}

#[tokio::test]
async fn late_visual_admission_pauses_and_resumes_unfinished_prefill() {
    verify_late_visual_admission(
        PH3ImagePromptExpansionCohortSelection::BeforePrefillWithLateJoin,
        Some(MIXED.chunk),
    )
    .await;
}

#[tokio::test]
async fn multi_join_separates_late_prefill_from_a_single_leader_at_the_decode_boundary() {
    verify_late_visual_admission(
        PH3ImagePromptExpansionCohortSelection::BeforePrefillWithMultiJoin,
        None,
    )
    .await;
}

async fn verify_late_visual_admission(
    policy: PH3ImagePromptExpansionCohortSelection,
    append_at: Option<usize>,
) {
    let mut fixture = opted_in_fixture();
    Arc::get_mut(&mut fixture.assets).unwrap().cohort_selection = policy;
    let (composition, runtime) = composition();
    let host = host();
    let case = VisualCase {
        chunk: MIXED.chunk,
        ..OTHER
    };
    let mut peer = fixture.prepare(case);
    let peer_prompt = peer.tokens.len();
    let limit = peer.engine.runtime.max_model_len.unwrap();
    let mut first = fixture.prepare(MIXED);
    let prompt = first.tokens.len();
    let paused = append_at.unwrap_or(prompt);
    assert!(first.engine.runtime.max_model_len.unwrap() < limit);
    let mut plan = sizing(&fixture, &first);
    plan.reserve_late_members(1, limit).unwrap();
    let (recorder, trace) = ImageContinuousTraceRecorder::new(
        &host,
        ImageContinuousTraceLimits {
            maximum_bytes: 512 * 1024,
        },
    )
    .unwrap();
    let requirements = fixture
        .assets
        .cohort_host_requirements(&composition, &plan, &host)
        .unwrap();
    let phase = host.reserve_scope(&requirements.claims()).unwrap();
    bind(&mut first, &phase.account(), MIXED);
    let mut head = cohort(&fixture, vec![first]);
    plan.try_reserve_prefix(&mut head).unwrap();
    let diagnostic = |job| {
        Some(DiagnosticContext {
            policy: PH3ImagePromptExpansionDiagnosticPolicy::Summary,
            trace: trace.clone(),
            job,
            request_id: Some(uuid::Uuid::new_v4()),
        })
    };
    let mut owner = NativeExpansionCohort::initialize_with_diagnostics(
        fixture.assets.clone(),
        &composition,
        head,
        phase,
        vec![diagnostic(1)],
    )
    .unwrap();
    assert!(owner.accepts_late_member());
    let original = owner.participants[0].request.clone();
    advance_until(&mut owner, &[false], |c| {
        matches!(&c.participants[0].state, Some(ParticipantState::Tokens(cursor))
            if cursor.frontier_tokens() == paused)
    });
    assert!(owner.can_append_late_member(&peer));
    assert!(!owner.can_append_late_member(&fixture.prepare(OTHER)));
    assert!(!owner.can_append_late_member(&VisualFixture::new().prepare(case)));
    let mut changed = fixture.prepare(case);
    changed.engine.numerical_execution = ferrum_types::NumericalExecutionPolicy::Auto;
    assert!(!owner.can_append_late_member(&changed));
    let larger = fixture.prepare(VisualCase {
        signs: &[1.; 6],
        ..case
    });
    assert!(!owner.can_append_late_member(&larger));
    let changed = fixture.prepare_with_limit(case, ferrum_types::Device::CPU, 1);
    assert!(!owner.can_append_late_member(&changed));
    assert!(owner
        .append_late_member(fixture.prepare(case), None)
        .is_err());
    assert!(owner.accepts_late_member());
    let extra = host
        .reserve_scope(&[(
            HostMemoryClass::InputPreprocess,
            peer.retained_visual_input_bytes(&host).unwrap(),
        )])
        .unwrap();
    bind(&mut peer, &extra.account(), case);
    let before = runtime.resident_bytes();
    owner.append_late_member(peer, diagnostic(2)).unwrap();
    assert_eq!(runtime.resident_bytes(), before);
    assert!(!owner.accepts_late_member());
    assert!(!owner.can_append_late_member(&fixture.prepare(case)));
    assert_eq!(owner.participants[0].request, original);
    assert!(
        matches!(&owner.participants[0].state, Some(ParticipantState::Tokens(cursor))
        if cursor.frontier_tokens() == paused)
    );
    assert!(matches!(
        owner.participants[1].state,
        Some(ParticipantState::Admission(None))
    ));
    let results = complete(&mut owner, &[false, false]).await.unwrap();
    assert!(
        matches!(&results[0], ExpansionParticipantResult::Expanded(text) if text == NEGATIVE_TEXT)
    );
    assert!(
        matches!(&results[1], ExpansionParticipantResult::Expanded(text) if text == POSITIVE_TEXT)
    );
    drop(owner);
    extra.close().unwrap();
    assert_eq!(runtime.resident_bytes(), 0);
    recorder.seal();
    assert!(!trace.status().truncated);
    let mut bytes = Vec::new();
    trace.write_jsonl(&mut bytes).unwrap();
    let events = bytes
        .split(|&b| b == b'\n')
        .filter(|row| !row.is_empty())
        .map(|row| serde_json::from_slice::<serde_json::Value>(row).unwrap()["event"].clone())
        .collect::<Vec<_>>();
    let waves = events
        .iter()
        .filter(|e| e["kind"] == "prompt_expansion_token_wave")
        .collect::<Vec<_>>();
    let id = &waves[0]["shared_owner"]["id"];
    assert!(id.is_string());
    assert_eq!(waves[0]["participants"], 1);
    assert_eq!(waves[0]["shared_owner"]["participants"], 1);
    let arrival = waves
        .iter()
        .find(|e| e["job"] == 2)
        .expect("late member must prefill");
    assert_eq!(arrival["before_consumed_tokens"], 0);
    assert_eq!(arrival["participants"], 1);
    let start = paused.div_ceil(MIXED.chunk);
    let resume = start + peer_prompt.div_ceil(case.chunk);
    assert_eq!(arrival["wave"], start);
    for (index, row) in waves[start..resume].iter().enumerate() {
        assert_eq!(row["job"], 2);
        assert_eq!(row["participants"], 1);
        assert_eq!(row["wave"], start + index);
        assert_eq!(row["before_consumed_tokens"], index * case.chunk);
    }
    assert_eq!(waves[resume]["job"], 1);
    assert_eq!(waves[resume]["before_consumed_tokens"], paused);
    let shared = waves
        .iter()
        .filter(|e| e["participants"] == 2)
        .collect::<Vec<_>>();
    assert_eq!(shared.len(), 2);
    assert_eq!(shared[0]["wave"], shared[1]["wave"]);
    assert_eq!(shared[0]["before_consumed_tokens"], prompt);
    assert_eq!(shared[1]["before_consumed_tokens"], peer_prompt);
    let observed = events
        .iter()
        .filter(|e| e["kind"] == "prompt_expansion_observed")
        .collect::<Vec<_>>();
    assert_eq!(observed.len(), 2);
    assert!(observed
        .iter()
        .all(|e| &e["shared_owner"]["id"] == id && e["shared_owner"]["participants"] == 2));
    drop((trace, recorder, requirements));
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[tokio::test]
async fn late_visual_prefix_grows_twice_without_restarting_or_sharing_request_state() {
    let mut fixture = opted_in_fixture();
    Arc::get_mut(&mut fixture.assets).unwrap().cohort_selection =
        PH3ImagePromptExpansionCohortSelection::BeforePrefillWithMultiJoin;
    assert_eq!(fixture.assets.late_capacity(1), 2);
    assert_eq!(fixture.assets.late_capacity(2), 4);
    assert_eq!(fixture.assets.late_capacity(3), 5);
    let positive = VisualCase {
        chunk: MIXED.chunk,
        ..OTHER
    };
    for cancel in [None, Some(0), Some(1), Some(2), Some(3)] {
        let (composition, runtime) = composition();
        let host = host();
        let mut plan = cohort(
            &fixture,
            [MIXED, positive, MIXED, MIXED]
                .map(|case| fixture.prepare(case))
                .into(),
        );
        let context = plan.engine.runtime.max_model_len;
        plan.reserve_late_members(2, usize::MAX).unwrap();
        assert_eq!(plan.engine.runtime.max_model_len, context);
        assert!(plan.validate_late_seat(&fixture.assets).is_err());
        let requirements = fixture
            .assets
            .cohort_host_requirements(&composition, &plan, &host)
            .unwrap();
        let phase = host.reserve_scope(&requirements.claims()).unwrap();
        let mut prefix = cohort(
            &fixture,
            [MIXED, positive]
                .map(|case| {
                    let mut request = fixture.prepare(case);
                    bind(&mut request, &phase.account(), case);
                    request
                })
                .into(),
        );
        prefix.requests.swap(0, 1);
        assert!(plan.try_reserve_prefix(&mut prefix).is_err());
        assert!(!prefix.has_late_reservation());
        prefix.requests.swap(0, 1);
        plan.try_reserve_prefix(&mut prefix).unwrap();
        let mut owner =
            NativeExpansionCohort::initialize(fixture.assets.clone(), &composition, prefix, phase)
                .unwrap();
        let frontier = |member: &ExpansionParticipant| match &member.state {
            Some(ParticipantState::Tokens(cursor)) => cursor.frontier_tokens(),
            _ => 0,
        };
        for case in [positive, MIXED] {
            let width = owner.participants.len();
            advance_until_observed(&mut owner, &vec![false; width], |c| {
                c.participants.iter().all(|m| frontier(m) > 0) && c.accepts_late_member()
            })
            .await;
            let positions = |c: &NativeExpansionCohort| {
                c.participants[..width]
                    .iter()
                    .map(|m| (m.request.clone(), frontier(m)))
                    .collect::<Vec<_>>()
            };
            let before = positions(&owner);
            let mut next = fixture.prepare(case);
            assert!(!owner.can_append_late_member(&fixture.prepare(OTHER)));
            bind(&mut next, &host, case);
            owner.append_late_member(next, None).unwrap();
            assert_eq!(positions(&owner), before);
            advance_until_observed(&mut owner, &vec![false; width + 1], |c| {
                frontier(&c.participants[width]) > 0
            })
            .await;
            // The original pair keeps its prompt geometry. Any earlier
            // arrival must finish prefill in FIFO order without decoding.
            let after = positions(&owner);
            assert_eq!(after[..2], before[..2]);
            for i in 2..width {
                assert_eq!(after[i].0, before[i].0);
                assert_eq!(after[i].1, owner.participants[i].prepared.tokens.len());
            }
        }
        assert!(!owner.accepts_late_member());
        let cancelled = [0, 1, 2, 3].map(|i| cancel == Some(i));
        let results = complete(&mut owner, &cancelled).await.unwrap();
        assert_eq!(results.len(), 4);
        for (i, result) in results.iter().enumerate() {
            if cancelled[i] {
                assert!(matches!(result, ExpansionParticipantResult::Cancelled));
            } else {
                let expected = [NEGATIVE_TEXT, POSITIVE_TEXT, POSITIVE_TEXT, NEGATIVE_TEXT][i];
                assert!(
                    matches!(result, ExpansionParticipantResult::Expanded(text) if text == expected)
                );
            }
        }
        drop((owner, requirements));
        assert_eq!(runtime.resident_bytes(), 0);
        assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    }
}

#[tokio::test]
async fn multi_join_finishes_longer_prompts_without_decoding_shorter_members() {
    use PH3ImagePromptExpansionCohortSelection::{
        BeforePrefillWithLateJoin, BeforePrefillWithMultiJoin,
    };
    let short = VisualCase { chunk: 4, ..MIXED };
    let long = VisualCase { chunk: 4, ..OTHER };
    let cases = [short, long, short];
    for (policy, cancel) in [
        (BeforePrefillWithLateJoin, None),
        (BeforePrefillWithMultiJoin, None),
        (BeforePrefillWithMultiJoin, Some(0)),
        (BeforePrefillWithMultiJoin, Some(1)),
    ] {
        let mut fixture = opted_in_fixture();
        Arc::get_mut(&mut fixture.assets).unwrap().cohort_selection = policy;
        let (composition, runtime) = composition();
        let host = host();
        let mut plan = cohort(&fixture, cases.map(|case| fixture.prepare(case)).into());
        let requirements = fixture
            .assets
            .cohort_host_requirements(&composition, &plan, &host)
            .unwrap();
        let phase = host.reserve_scope(&requirements.claims()).unwrap();
        for (request, case) in plan.requests.iter_mut().zip(cases) {
            bind(request, &phase.account(), case);
        }
        let mut owner =
            NativeExpansionCohort::initialize(fixture.assets.clone(), &composition, plan, phase)
                .unwrap();
        advance_until_observed(&mut owner, &[false; 3], |c| {
            c.participants
                .iter()
                .all(|m| matches!(m.state, Some(ParticipantState::Tokens(_))))
                && !c.participants[0].needs_prefill()
        })
        .await;
        assert!(owner.participants[1].needs_prefill());
        assert!(!owner.participants[2].needs_prefill());
        let expected = if policy == BeforePrefillWithMultiJoin {
            vec![1]
        } else {
            vec![0, 1, 2]
        };
        assert_eq!(owner.wave_members(), expected);
        let cancelled = [0, 1, 2].map(|i| Some(i) == cancel);
        let results = complete(&mut owner, &cancelled).await.unwrap();
        assert_eq!(results.len(), 3);
        for (index, result) in results.iter().enumerate() {
            if cancelled[index] {
                assert!(matches!(result, ExpansionParticipantResult::Cancelled));
            } else {
                let text = [NEGATIVE_TEXT, POSITIVE_TEXT, NEGATIVE_TEXT][index];
                assert!(matches!(result, ExpansionParticipantResult::Expanded(s) if s == text));
            }
        }
        drop((owner, requirements));
        assert_eq!(host.usage().unwrap().committed_bytes(), 0);
        assert_eq!(runtime.resident_bytes(), 0);
    }
}

#[tokio::test]
async fn multi_join_rejects_a_peer_after_first_decode_without_touching_the_pair() {
    check_join_during_decode(&[OTHER, MIXED], DecodeJoin::Finish).await;
}

#[tokio::test]
async fn multi_join_singleton_after_first_decode_prefills_peer_alone_and_cancels_either() {
    for action in [
        DecodeJoin::Finish,
        DecodeJoin::CancelAfterPrefill(0),
        DecodeJoin::CancelAfterPrefill(1),
    ] {
        check_join_during_decode(&[OTHER], action).await;
    }
}

#[tokio::test]
async fn multi_join_cancels_during_late_prefill_without_moving_the_survivor() {
    for cancelled in [[false, true], [true, false], [true, true]] {
        check_join_during_decode(&[OTHER], DecodeJoin::CancelDuringPrefill(cancelled)).await;
    }
}

#[derive(Clone, Copy)]
enum DecodeJoin {
    Finish,
    CancelDuringPrefill([bool; 2]),
    CancelAfterPrefill(usize),
}

async fn check_join_during_decode(original: &[VisualCase], action: DecodeJoin) {
    let mut fixture = VisualFixture::with_decode_tail(true);
    let assets = Arc::get_mut(&mut fixture.assets).unwrap();
    assets.cohort_selection = PH3ImagePromptExpansionCohortSelection::BeforePrefillWithMultiJoin;
    assets.weight_residency = PH3ImagePromptExpansionWeightResidency::Adaptive;
    let (composition, runtime) = composition();
    let host = host();
    // Keep a common chunk below both prompt lengths. Both sequences
    // prefill in two waves and have a real decode step left to observe.
    let start = original
        .iter()
        .map(|&case| VisualCase { chunk: 8, ..case })
        .collect::<Vec<_>>();
    let cancelled = vec![false; start.len()];
    let right = VisualCase { chunk: 8, ..MIXED };
    let prepare = |case| fixture.prepare_with_limit(case, ferrum_types::Device::CPU, 4);
    let mut plan = cohort(
        &fixture,
        start
            .iter()
            .copied()
            .chain([start[0]])
            .map(prepare)
            .collect(),
    );
    plan.reserve_late_members(start.len(), usize::MAX).unwrap();
    let requirements = fixture
        .assets
        .cohort_host_requirements(&composition, &plan, &host)
        .unwrap();
    let phase = host.reserve_scope(&requirements.claims()).unwrap();
    let mut prefix = cohort(
        &fixture,
        start
            .iter()
            .copied()
            .map(|case| {
                let mut request = prepare(case);
                bind(&mut request, &phase.account(), case);
                request
            })
            .collect(),
    );
    plan.try_reserve_prefix(&mut prefix).unwrap();
    let mut owner =
        NativeExpansionCohort::initialize(fixture.assets.clone(), &composition, prefix, phase)
            .unwrap();
    let at = |c: &NativeExpansionCohort, n: usize| {
        c.participants.iter().all(|m| {
            matches!(&m.state, Some(ParticipantState::Tokens(cursor))
            if cursor.frontier_tokens() == m.prepared.tokens.len() + n)
        })
    };
    let mut peer = prepare(right);
    advance_until_observed(&mut owner, &cancelled, |c| at(c, 0)).await;
    assert!(owner.can_append_late_member(&peer));
    advance_until_observed(&mut owner, &cancelled, |c| at(c, 1)).await;
    bind(&mut peer, &host, right);
    if start.len() == 2 {
        assert!(!owner.accepts_late_member());
        assert!(owner.append_late_member(peer, None).is_err());
        assert_eq!(owner.participants.len(), start.len());
        assert!(at(&owner, 1));
    } else {
        assert!(owner.can_append_late_member(&peer));
        let leader = owner.participants[0].request.clone();
        let paused = owner.participants[0].prepared.tokens.len() + 1;
        let prompt = peer.tokens.len();
        owner.append_late_member(peer, None).unwrap();
        assert!(!owner.accepts_late_member());
        for consumed in [right.chunk, prompt] {
            advance_until_observed(&mut owner, &[false; 2], |c| {
                matches!(&c.participants[1].state, Some(ParticipantState::Tokens(cursor))
                    if cursor.frontier_tokens() == consumed)
            })
            .await;
            assert_eq!(owner.participants[0].request, leader);
            assert!(
                matches!(&owner.participants[0].state, Some(ParticipantState::Tokens(cursor))
                if cursor.frontier_tokens() == paused)
            );
            if consumed < prompt {
                assert_eq!(owner.wave_members(), [1]);
                if let DecodeJoin::CancelDuringPrefill(cancelled) = action {
                    advance_until_observed(&mut owner, &cancelled, |c| {
                        c.participants
                            .iter()
                            .zip(cancelled)
                            .all(|(m, cancel)| !cancel || m.ended.is_some())
                    })
                    .await;
                    for (i, member) in owner.participants.iter().enumerate() {
                        if cancelled[i] {
                            assert!(matches!(
                                member.result,
                                Some(ExpansionParticipantResult::Cancelled)
                            ));
                        } else {
                            assert!(
                                matches!(&member.state, Some(ParticipantState::Tokens(cursor))
                                if cursor.frontier_tokens() == [paused, consumed][i])
                            );
                        }
                    }
                    assert!(!owner.accepts_late_member());
                    break;
                }
            }
        }
        if !matches!(action, DecodeJoin::CancelDuringPrefill(_)) {
            assert_eq!(owner.wave_members(), [0, 1]);
        }
    }
    let cancelled = match action {
        DecodeJoin::Finish => [false; 2],
        DecodeJoin::CancelAfterPrefill(index) => [0, 1].map(|i| i == index),
        DecodeJoin::CancelDuringPrefill(mask) => mask,
    };
    let results = complete(&mut owner, &cancelled).await.unwrap();
    assert_eq!(results.len(), 2);
    for (index, prompt) in [POSITIVE_TEXT, NEGATIVE_TEXT].iter().enumerate() {
        if cancelled[index] {
            assert!(matches!(
                results[index],
                ExpansionParticipantResult::Cancelled
            ));
        } else {
            assert!(
                matches!(&results[index], ExpansionParticipantResult::Expanded(text)
                if *text == format!("{prompt} Keep details."))
            );
        }
    }
    assert_eq!(
        owner.cleanup().snapshot().phase(),
        ExecutorShutdownPhase::Retired
    );
    drop((owner, requirements));
    assert_eq!(runtime.resident_bytes(), 0);
    assert_eq!(host.usage().unwrap().allocated_bytes(), 0);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

fn reserved_visual_head<R: DeviceRuntime>(
    fixture: &VisualFixture,
    composition: &RuntimeComposition<R>,
    host: &HostMemoryAccount,
) -> (NativeExpansionCohort, ExpansionHostRequirements) {
    let mut first = fixture.prepare(MIXED);
    let mut plan = sizing(fixture, &first);
    plan.reserve_late_members(1, first.engine.runtime.max_model_len.unwrap())
        .unwrap();
    let requirements = fixture
        .assets
        .cohort_host_requirements(composition, &plan, host)
        .unwrap();
    let phase = host.reserve_scope(&requirements.claims()).unwrap();
    bind(&mut first, &phase.account(), MIXED);
    let mut head = cohort(fixture, vec![first]);
    plan.try_reserve_prefix(&mut head).unwrap();
    let owner = NativeExpansionCohort::initialize(fixture.assets.clone(), composition, head, phase)
        .unwrap();
    (owner, requirements)
}

#[tokio::test]
async fn reserved_head_pending_admission_blocks_append_then_reopens_until_full() {
    let fixture = opted_in_fixture();
    let (composition, runtime) = composition();
    let host = host();
    let (mut owner, _requirements) = reserved_visual_head(&fixture, &composition, &host);
    let mut peer = fixture.prepare(MIXED);
    assert!(owner.can_append_late_member(&peer));

    // Exercise the owned retry state without depending on whether this
    // allocator needs maintenance on its first admission.
    let member = &mut owner.participants[0];
    let admission = execute::ExpansionAdmission::new(
        owner.scope.as_ref().unwrap(),
        &member.request,
        &member.prepared.tokens,
        member.prepared.generation,
        member.prepared.prefill_chunk_tokens,
        &owner.host,
    )
    .unwrap()
    .with_inputs(member.prepared.causal_inputs.clone())
    .unwrap();
    member.state = Some(ParticipantState::Admission(Some(admission)));
    assert_eq!(
        owner.late_member_window(),
        LateMemberWindow::PendingAdmission
    );
    assert!(!owner.accepts_late_member());
    assert!(!owner.can_append_late_member(&peer));
    advance_until_observed(&mut owner, &[false], |c| {
        matches!(c.participants[0].state, Some(ParticipantState::Tokens(_)))
    })
    .await;
    assert_eq!(owner.late_member_window(), LateMemberWindow::Open);
    bind(&mut peer, &host, MIXED);
    owner.append_late_member(peer, None).unwrap();
    assert_eq!(owner.late_member_window(), LateMemberWindow::Closed);
    assert!(!owner.accepts_late_member());
    complete(&mut owner, &[true, true]).await.unwrap();
    drop(owner);
    assert_eq!(runtime.resident_bytes(), 0);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[tokio::test]
async fn cancelled_reserved_head_retires_without_admitting_a_placeholder() {
    let fixture = opted_in_fixture();
    let (composition, runtime) = composition();
    let host = host();
    let (mut owner, _requirements) = reserved_visual_head(&fixture, &composition, &host);
    assert!(owner.accepts_late_member());
    assert!(matches!(
        complete(&mut owner, &[true]).await.unwrap().as_slice(),
        [ExpansionParticipantResult::Cancelled]
    ));
    assert!(!owner.accepts_late_member());
    assert_eq!(owner.late_member_window(), LateMemberWindow::Closed);
    assert!(owner.participants[0].ended.is_none());
    drop(owner);
    assert_eq!(runtime.resident_bytes(), 0);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}
