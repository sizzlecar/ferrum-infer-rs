//! One real visual head uses the reserved executor before its peer arrives.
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
    bounded.reserve_late_member(usize::MAX).unwrap();
    assert_eq!(
        bounded.engine.runtime.max_model_len,
        Some(limit + first.tokens.len())
    );
    let mut plan = sizing(&fixture, &first);
    assert!(plan.reserve_late_member(limit - 1).is_err());
    plan.reserve_late_member(limit).unwrap();
    assert_eq!(plan.engine.runtime.max_model_len, Some(limit));
    assert!(plan.validate_late_seat(&fixture.assets).is_err());
    let mut unbound = cohort(&fixture, vec![first]);
    assert!(plan.try_reserve_head(&mut unbound).is_err());
    let host = host();
    let foreign = VisualFixture::new();
    let mut other = foreign.prepare(MIXED);
    bind(&mut other, &host, MIXED);
    let mut other = cohort(&foreign, vec![other]);
    assert!(plan.try_reserve_head(&mut other).is_err());
    assert_eq!(other.engine.scheduler.max_running_requests, 1);
    assert!(!other.has_late_reservation());
    bind(&mut unbound.requests[0], &host, MIXED);
    let original = unbound.requests[0].retained_causal_inputs().unwrap();
    plan.try_reserve_head(&mut unbound).unwrap();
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
    let fixture = opted_in_fixture();
    let (composition, runtime) = composition();
    let host = host();
    let case = VisualCase {
        chunk: MIXED.chunk,
        ..OTHER
    };
    let mut peer = fixture.prepare(case);
    let limit = peer.engine.runtime.max_model_len.unwrap();
    let mut first = fixture.prepare(MIXED);
    let prompt = first.tokens.len();
    assert!(first.engine.runtime.max_model_len.unwrap() < limit);
    let mut plan = sizing(&fixture, &first);
    plan.reserve_late_member(limit).unwrap();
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
    plan.try_reserve_head(&mut head).unwrap();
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
            if cursor.frontier_tokens() == prompt)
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
        if cursor.frontier_tokens() == prompt)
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
    let mixed = waves
        .iter()
        .filter(|e| e["participants"] == 2)
        .collect::<Vec<_>>();
    assert_eq!(mixed.len(), 2);
    assert_eq!(mixed[0]["wave"], mixed[1]["wave"]);
    assert_eq!(mixed[0]["before_consumed_tokens"], prompt);
    assert_eq!(mixed[1]["before_consumed_tokens"], 0);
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
async fn cancelled_reserved_head_retires_without_admitting_a_placeholder() {
    let fixture = opted_in_fixture();
    let (composition, runtime) = composition();
    let host = host();
    let mut first = fixture.prepare(MIXED);
    let mut plan = sizing(&fixture, &first);
    plan.reserve_late_member(first.engine.runtime.max_model_len.unwrap())
        .unwrap();
    let requirements = fixture
        .assets
        .cohort_host_requirements(&composition, &plan, &host)
        .unwrap();
    let phase = host.reserve_scope(&requirements.claims()).unwrap();
    bind(&mut first, &phase.account(), MIXED);
    let mut head = cohort(&fixture, vec![first]);
    plan.try_reserve_head(&mut head).unwrap();
    let mut owner =
        NativeExpansionCohort::initialize(fixture.assets.clone(), &composition, head, phase)
            .unwrap();
    assert!(owner.accepts_late_member());
    assert!(matches!(
        complete(&mut owner, &[true]).await.unwrap().as_slice(),
        [ExpansionParticipantResult::Cancelled]
    ));
    assert!(!owner.accepts_late_member());
    assert!(owner.participants[0].ended.is_none());
    drop(owner);
    assert_eq!(runtime.resident_bytes(), 0);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}
