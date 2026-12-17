use super::*;
use ferrum_bench_core::images::continuous_trace::*;
use serde_json::json;

fn interval(start: u64, end: u64) -> ImageTraceInterval {
    ImageTraceInterval {
        start_ns: start * 1_000_000,
        end_ns: end * 1_000_000,
        duration_ns: (end - start) * 1_000_000,
    }
}

#[test]
fn shared_spans_nested_intervals_and_gaps_have_distinct_coverage_and_span() {
    let spans = [
        interval(40, 42),
        interval(5, 20),
        interval(7, 9),
        interval(3, 20),
    ];
    let mut samples = Samples::default();
    for span in &spans {
        samples.add(span);
    }
    assert_eq!(samples.coverage(), Some((19_000_000, 39_000_000)));
    let mut row = Vec::new();
    samples.row(&mut row, "prompt_expansion").unwrap();
    let values: Vec<_> = std::str::from_utf8(&row)
        .unwrap()
        .split_whitespace()
        .skip(1)
        .map(|number| number.parse::<f64>().unwrap())
        .collect();
    assert_eq!(values, [4., 2., 17., 17., 19., 39.]);
}

const REQUEST: &str = "10000000-0000-4000-9000-000000000001";
const SESSION: &str = "10000000-0000-4000-9000-000000000002";

fn trace(truncated: bool) -> Vec<u8> {
    let text = "private prompt";
    let events = [
        json!({"kind":"header","device":{"name":"fixture"},"device_opaque_allowance_bytes":0,
            "assets":{"model":"private model"},"host":{"bytes":1024},"noise_profile":"host",
            "pipeline":{"maximum_batch_size":2,"device_capacity_bytes":1024, "main_vision_reuse":"off"},
            "context":{"image":"private image"},
            "prompt_expansion":{"identity":{"vision_reuse":"exact_image_within_cohort"}}}),
        json!({"kind":"request_queued","correlation":{"request_id":REQUEST,"client_attempt_id":null}}),
        json!({"kind":"request_dequeued","request_id":REQUEST}),
        json!({"kind":"request_requeued","request_id":REQUEST}),
        json!({"kind":"request_dequeued","request_id":REQUEST}),
        json!({"kind":"phase_started","request_id":REQUEST,"phase":"prompt_expansion_weight_installation"}),
        json!({"kind":"phase_finished","start_sequence":6,"outcome":"completed"}),
        json!({"kind":"phase_started","request_id":REQUEST,"phase":"prompt_expansion"}),
        json!({"kind":"phase_finished","start_sequence":8,"outcome":"completed"}),
        json!({"kind":"prompt_expansion_observed","job":2,"request_id":REQUEST,
            "policy":{"mode":"capture_effective_prompt","maximum_utf8_bytes":4096},
            "prompt_tokens":9,"protocol_eos_token_id":42,"executor_retired":true,"outcome":"expanded",
            "vision_binding":{"producer_job":1,"producer_request_id":null,"output_bytes":512,"reused":true},
            "token_history":{"output_tokens_including_eos":2,"last_token_id":42,"protocol_eos_observed":true,"finish":"EOS"},
            "effective_prompt_utf8_bytes":text.len(),
            "effective_prompt_sha256":ferrum_bench_core::images::sha256(text.as_bytes()),
            "capture":{"status":"captured","text":text}}),
        json!({"kind":"phase_started","request_id":REQUEST,"phase":"text_encoder"}),
        json!({"kind":"phase_finished","start_sequence":11,"outcome":"failed"}),
        json!({"kind":"request_service_finished","request_id":REQUEST,"outcome":"failed"}),
    ];
    let mut bytes = Vec::new();
    for (i, event) in events.iter().enumerate() {
        let ns = i * 1_000_000;
        writeln!(
            bytes,
            "{}",
            json!({"schema_version":2,"session_uuid":SESSION,"event":event,
            "event_ns":ns,"monotonic_ns":ns,"sequence":i+1})
        )
        .unwrap();
    }
    let footer = json!({"schema_version":2,"session_uuid":SESSION,"footer":{
        "sealed":true,"truncated":truncated,"recorded":events.len(),"dropped":u64::from(truncated),
        "used_bytes":bytes.len(),"maximum_bytes":1<<20,"backing_bytes":1<<20}});
    writeln!(bytes, "{footer}").unwrap();
    bytes
}

fn summarize(analysis: &ImageContinuousTraceAnalysis) -> String {
    let mut out = Vec::new();
    write(&mut out, analysis, None).unwrap();
    String::from_utf8(out).unwrap()
}

#[test]
fn truncated_timings_cannot_become_zero_or_complete_measurements() {
    let analysis = analyze_image_continuous_trace_bytes(&trace(true), &Default::default()).unwrap();
    assert!(!analysis.timing.phases.is_empty());
    let text = summarize(&analysis);
    assert!(text.contains("ProducerTruncated"));
    assert!(!text.contains("queue_per_request") && !text.contains("private"));
}

#[test]
fn request_local_reuse_and_unjoined_timings_show_their_scope() {
    let mut analysis =
        analyze_image_continuous_trace_bytes(&trace(false), &Default::default()).unwrap();
    analysis.identity.as_mut().unwrap().pipeline["main_vision_reuse"] =
        json!("exact_image_within_request");
    let text = summarize(&analysis);
    let main = text
        .lines()
        .find(|line| line.starts_with("Main vision reuse"))
        .unwrap();
    assert!(main.contains("within request") && main.contains("n/a"));
    assert!(main.contains("ferrum.h3.main_vision") && !main.contains("hits="));
    assert!(text.contains("entire trace") && text.contains("warmup"));
    // This request was requeued, completed expansion and then failed in the encoder.
    for name in [
        "queue_per_request",
        "prompt_expansion_weight_installation",
        "prompt_expansion",
    ] {
        let row = text
            .lines()
            .find(|line| line.split_whitespace().next() == Some(name))
            .unwrap();
        assert_eq!(row.split_whitespace().nth(1), Some("1"));
    }
    assert!(text.contains("all queued requests") && text.contains("request later failed"));
    assert!(text.contains("each participant"));
    assert!(!text.contains("private"));
}

#[test]
fn shared_steps_are_sampled_per_wave_even_with_multiple_members() {
    let mut analysis =
        analyze_image_continuous_trace_bytes(&trace(false), &Default::default()).unwrap();
    analysis.timing.steps.push(ImageTraceStepTiming {
        start_sequence: 14,
        commit_sequence: 15,
        cohort_job: 1,
        interval: interval(12, 19),
        members: ["private first", "private second"]
            .into_iter()
            .map(|request| ImageTraceStepMemberTiming {
                request: request.into(),
                step_index: 0,
                previous_commit_ns: None,
                wait_ns: None,
            })
            .collect(),
    });
    let text = summarize(&analysis);
    let step = text
        .lines()
        .find(|line| line.starts_with("packed_step"))
        .unwrap();
    assert_eq!(step.split_whitespace().nth(1), Some("1"));
    assert!(!text.contains("private"));
}

#[test]
fn cli_preserves_default_join_and_omits_private_fields_in_summary() {
    use crate::{run, Args};
    use clap::Parser;
    use std::fs;
    let temp = tempfile::tempdir().unwrap();
    let input = temp.path().join("trace.jsonl");
    let bench = temp.path().join("bench.json");
    let output = temp.path().join("out.json");
    fs::write(&input, trace(false)).unwrap();
    fs::write(&bench, json!({"dataset":{"prompt":"private request"},"endpoints":[{"endpoint_index":0,
        "requests":[{"sample_index":1,"repetition":0,"phase":"measured","server_request_id":REQUEST}]}]}).to_string()).unwrap();
    let args = Args::parse_from([
        "image_trace",
        "--input",
        input.to_str().unwrap(),
        "--bench-report",
        bench.to_str().unwrap(),
        "--output",
        output.to_str().unwrap(),
    ]);
    run(args).unwrap();
    let report: serde_json::Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
    assert_eq!(report["analysis"]["timing"]["status"], "observed");
    assert_eq!(report["benchmark_join"][0]["status"], "matched");
    let summary = temp.path().join("summary.txt");
    let args = || {
        Args::parse_from([
            "image_trace",
            "--summary",
            "--input",
            input.to_str().unwrap(),
            "--bench-report",
            bench.to_str().unwrap(),
            "--output",
            summary.to_str().unwrap(),
        ])
    };
    run(args()).unwrap();
    let text = fs::read_to_string(&summary).unwrap();
    assert!(text.contains("entire trace") && text.contains("unmatched requests"));
    assert!(!text.contains("private") && !text.contains(REQUEST) && !text.contains(SESSION));
    assert!(text.contains("1/1 attempts") && text.contains("hits=1"));
    let row = |name: &str| {
        text.lines()
            .find(|s| s.starts_with(name))
            .unwrap()
            .split_whitespace()
            .collect::<Vec<_>>()
    };
    assert_eq!(
        row("queue_per_request"),
        [
            "queue_per_request",
            "1",
            "2.000",
            "2.000",
            "2.000",
            "2.000",
            "3.000"
        ]
    );
    assert_eq!(row("text_encoder")[1], "n/a");
    assert!(
        run(args()).is_err(),
        "summary must not overwrite an existing file"
    );
    fs::write(&bench, br#"{"endpoints":"private malformed input"}"#).unwrap();
    assert!(!format!("{:#}", run(args()).unwrap_err()).contains("private"));
}
