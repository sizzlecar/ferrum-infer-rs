use super::*;
use crate::image_generation::continuous_trace::{
    ImageContinuousTraceLimits, ImageContinuousTraceRecorder,
};
use ferrum_runtime::{HostMemoryAccount, HostMemoryClassLimits, HostMemoryLimits};

#[test]
fn prompt_expansion_diagnostics_policy_is_explicit_bounded_and_rejects_unknown_controls() {
    assert_eq!(
        PH3ImagePromptExpansionDiagnosticPolicy::default(),
        PH3ImagePromptExpansionDiagnosticPolicy::Disabled
    );
    for bytes in [0, PH3_IMAGE_PROMPT_EXPANSION_MAX_CAPTURE_BYTES + 1] {
        assert!(
            PH3ImagePromptExpansionDiagnosticPolicy::CaptureEffectivePrompt {
                maximum_utf8_bytes: bytes
            }
            .validate()
            .is_err()
        );
    }
    PH3ImagePromptExpansionDiagnosticPolicy::CaptureEffectivePrompt {
        maximum_utf8_bytes: PH3_IMAGE_PROMPT_EXPANSION_MAX_CAPTURE_BYTES,
    }
    .validate()
    .unwrap();
    for wire in [
        r#"{"mode":"disabled","unknown":true}"#,
        r#"{"mode":"summary","maximum_utf8_bytes":1}"#,
        r#"{"mode":"summary","thinking":true}"#,
        r#"{"mode":"capture_effective_prompt"}"#,
        r#"{"mode":"capture_effective_prompt","maximum_utf8_bytes":-1}"#,
    ] {
        assert!(serde_json::from_str::<PH3ImagePromptExpansionDiagnosticPolicy>(wire).is_err());
    }
}

fn trace() -> (
    HostMemoryAccount,
    ImageContinuousTraceRecorder,
    ImageContinuousTraceHandle,
) {
    let host = HostMemoryAccount::new(
        HostMemoryLimits::new(
            65536,
            HostMemoryClassLimits {
                input_preprocess_bytes: 0,
                output_bytes: 65536,
                transfer_staging_bytes: 0,
                weight_backing_bytes: 0,
            },
        )
        .unwrap(),
    );
    let (recorder, handle) = ImageContinuousTraceRecorder::new(
        &host,
        ImageContinuousTraceLimits {
            maximum_bytes: 65536,
        },
    )
    .unwrap();
    (host, recorder, handle)
}

#[test]
fn executor_summary_counts_shared_waves_once_and_keeps_partial_histories_explicit() {
    let (_host, _recorder, handle) = trace();
    let owner = SharedOwner {
        id: Uuid::new_v4(),
        participants: 3,
    };
    let phase = |samples: u64, ns: u64| {
        serde_json::json!({
            "clock": "host_monotonic",
            "submitted_wave_total": {"samples": samples, "total_ns": ns},
            "resource_prepare_attempt": {"total_ns": 31}
        })
    };
    let snapshot = serde_json::json!({
        "wave_timing_by_phase": {
            "prefill": phase(1, 301),
            "mixed": phase(2, 420),
            "decode": phase(3, 880)
        }
    });
    let mut summary = CohortSummary::default();
    for job in 0..3 {
        let mut observation = PhaseObservation::new(
            DiagnosticContext {
                policy: PH3ImagePromptExpansionDiagnosticPolicy::Summary,
                trace: handle.clone(),
                job,
                request_id: None,
            },
            8,
            2,
            Instant::now(),
        )
        .with_shared_owner(owner);
        if job == 0 {
            summary.observe(&observation, "cancelled");
            assert_eq!(summary.decode.samples, None);
        } else {
            observation.tokens(&[9, 2], FinishReason::EOS);
            observation.set_metrics(snapshot.clone());
            summary.observe(&observation, "expanded");
        }
    }
    assert_eq!(
        (summary.observed, summary.cancelled, summary.expanded),
        (3, 1, 2)
    );
    assert_eq!(
        (
            summary.prompt_tokens,
            summary.histories,
            summary.output_tokens
        ),
        (24, 2, 4)
    );
    assert_eq!(summary.prefill.samples, Some(1));
    assert_eq!(summary.prefill.submitted_ns, Some(301));
    assert_eq!(summary.mixed.samples, Some(2));
    assert_eq!(summary.mixed.submitted_ns, Some(420));
    assert_eq!(summary.decode.samples, Some(3));
    assert_eq!(summary.decode.submitted_ns, Some(880));
    assert_eq!(summary.decode.prepare_ns, Some(31));
}

#[test]
fn executor_summary_distinguishes_zero_samples_from_an_unavailable_host_clock() {
    let mut phase = serde_json::json!({
        "clock": "device",
        "submitted_wave_total": {"samples": 0, "total_ns": 0}
    });
    assert_eq!(WaveTiming::from_phase(&phase).samples, None);
    phase["clock"] = "host_monotonic".into();
    let timing = WaveTiming::from_phase(&phase);
    assert_eq!(timing.samples, Some(0));
    assert_eq!(timing.submitted_ns, Some(0));
    assert_eq!(timing.prepare_ns, None);
}

#[test]
fn prompt_expansion_vision_receipts_preserve_producer_identity_in_original_trace_backing() {
    let (host, recorder, handle) = trace();
    let producer = Uuid::new_v4();
    let receipts = [
        None,
        Some(VisionBindingReceipt {
            reused: false,
            producer_job: 19,
            producer_request_id: Some(producer),
            output_bytes: 8192,
        }),
        Some(VisionBindingReceipt {
            reused: true,
            producer_job: 19,
            producer_request_id: Some(producer),
            output_bytes: 8192,
        }),
    ];
    for (index, receipt) in receipts.iter().copied().enumerate() {
        let mut observation = PhaseObservation::new(
            DiagnosticContext {
                policy: PH3ImagePromptExpansionDiagnosticPolicy::Summary,
                trace: handle.clone(),
                job: if index == 2 { 20 } else { 19 },
                request_id: Some(if index == 2 { Uuid::new_v4() } else { producer }),
            },
            8,
            2,
            Instant::now(),
        )
        .with_vision_binding(receipt);
        observation.tokens(&[9, 2], FinishReason::EOS);
        observation.retiring(None);
        observation.record(true, "expanded", Some("Observed answer."));
    }
    recorder.seal();
    let mut bytes = Vec::new();
    let status = handle.write_jsonl(&mut bytes).unwrap();
    assert!(!status.truncated);
    let events = bytes
        .split(|&b| b == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_slice::<Value>(line).unwrap())
        .filter_map(|mut value| value.as_object_mut().unwrap().remove("event"))
        .collect::<Vec<_>>();
    assert_eq!(events.len(), receipts.len());
    assert!(events[0].get("vision_binding").is_none());
    for (event, receipt) in events[1..].iter().zip(&receipts[1..]) {
        assert_eq!(
            event["vision_binding"],
            serde_json::to_value(receipt).unwrap()
        );
    }
    assert_eq!(
        host.usage().unwrap().committed_bytes(),
        status.backing_bytes
    );
    drop(handle);
    drop(recorder);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}
