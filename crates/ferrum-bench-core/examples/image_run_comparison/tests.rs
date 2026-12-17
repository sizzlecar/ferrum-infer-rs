use super::*;
use ferrum_bench_core::images::{
    sha256, ImageArrivalRecord, ImageDataset, ImageFailureKind, ImageMetrics, ImageRequestMode,
    ImageRequestPhase, ImageRequestRecord, ImageResponseLimits, ImageSample, ValidatedImage,
};
use input::*;

fn fixture(repetitions: usize) -> (Workload, BenchInput) {
    let dataset = ImageDataset {
        schema_version: 1,
        mode: ImageRequestMode::Generate,
        samples: vec![ImageSample {
            id: "one".into(),
            prompt: "fixture".into(),
            seed: 7,
            width: 1,
            height: 1,
            num_inference_steps: Some(2),
            mode: None,
        }],
    };
    let arm = || Arm {
        concurrency: 1,
        model: "fixture".into(),
        server_config_sha256: sha256(b"frozen"),
    };
    let workload = Workload {
        id: "chosen-workload".into(),
        dataset_sha256: dataset.fingerprint().unwrap(),
        dataset_samples: 1,
        repetitions,
        warmup_repetitions: 1,
        timeout_seconds: 60,
        latency_slo_p99_ms: 100.0,
        capture_enabled: false,
        capture_durability: None,
        planned_pairs: 3,
        baseline: arm(),
        candidate: arm(),
        pairs: vec![],
    };
    let mut requests = Vec::new();
    let mut rounds = Vec::new();
    for (phase, count) in [
        (ImageRequestPhase::Warmup, 1),
        (ImageRequestPhase::Measured, repetitions),
    ] {
        for repetition in 0..count {
            let record = ImageRequestRecord {
                sample_index: 0,
                sample_id: "one".into(),
                phase,
                repetition,
                dispatch_index: 0,
                client_attempt_id: None,
                server_request_id: None,
                trace_session_uuid: None,
                http_status: Some(200),
                e2e_ms: 10.0,
                validation_ms: 1.0,
                response_bytes: 100,
                image: Some(ValidatedImage {
                    width: 1,
                    height: 1,
                    png_bytes: 70,
                    rgba8_bytes: 4,
                    png_sha256: sha256(b"png"),
                    rgba8_sha256: sha256(b"rgba"),
                }),
                failure: None,
                error: None,
            };
            let metrics = ImageMetrics::from_records(
                2.0,
                std::slice::from_ref(&record),
                (phase == ImageRequestPhase::Measured).then_some(100.0),
            );
            requests.push(record);
            rounds.push(Repetition {
                phase,
                repetition,
                metrics,
            });
        }
    }
    let measured: Vec<_> = requests
        .iter()
        .filter(|r| r.phase == ImageRequestPhase::Measured)
        .cloned()
        .collect();
    let report = BenchInput {
        schema_version: 1,
        complete: Some(true),
        client_version: "fixture-client".into(),
        started_unix_ms: 1,
        dataset_sha256: dataset.fingerprint().unwrap(),
        dataset,
        configuration: Configuration {
            endpoints: vec![Endpoint {
                model: "fixture".into(),
                server_config_declaration: "frozen".into(),
            }],
            concurrency: 1,
            arrival: Arrival::ClosedLoop,
            maximum_in_flight: None,
            repetitions,
            warmup_repetitions: 1,
            timeout_seconds: 60,
            latency_slo_p99_ms: Some(100.0),
            limits: ImageResponseLimits::default(),
            capture: None,
        },
        endpoints: vec![EndpointReport {
            endpoint_index: 0,
            arrivals: Vec::new(),
            measured: ImageMetrics::from_records(2.0 * repetitions as f64, &measured, Some(100.0)),
            repetitions: rounds,
            requests,
        }],
        reference_image: None,
        reference_images: Vec::new(),
        sample_reference_indices: Vec::new(),
        sample_references: Vec::new(),
        retained_reference_image_bytes: None,
        capture: None,
    };
    (workload, report)
}
fn source(path: PathBuf) -> RunSource {
    RunSource {
        report: path,
        endpoint_index: 0,
        fresh_instance_evidence: vec!["external-run.log".into()],
    }
}

#[test]
fn capture_durability_is_frozen_across_arms_and_legacy_reports_default_to_sync() {
    let (mut workload, mut report) = fixture(1);
    workload.capture_enabled = true;
    report.capture = Some(CaptureSummary {
        complete: true,
        failed: 0,
        not_produced: 0,
    });
    let mut legacy = serde_json::to_value(report).unwrap();
    legacy["configuration"]["capture"] = serde_json::json!({
        "directory": "images", "maximum_capture_bytes": 1024
    });
    let mut buffered = legacy.clone();
    buffered["configuration"]["capture"]["durability"] = serde_json::json!("buffered");
    let check = |w: &Workload, value: &serde_json::Value, arm: &Arm| {
        validate_report(serde_json::from_value(value.clone()).unwrap(), 0, w, arm)
    };
    assert!(
        check(&workload, &legacy, &workload.baseline)
            .unwrap()
            .eligible
    );
    assert!(check(&workload, &buffered, &workload.candidate).is_err());
    workload.capture_durability = Some(CaptureDurability::Buffered);
    assert!(
        check(&workload, &buffered, &workload.candidate)
            .unwrap()
            .eligible
    );
    assert!(check(&workload, &legacy, &workload.baseline).is_err());
    buffered["configuration"]["capture"]["durability"] = serde_json::json!("unknown");
    assert!(serde_json::from_value::<BenchInput>(buffered).is_err());
    let mut plan = Plan {
        schema_version: 1,
        workloads: vec![workload],
    };
    plan.validate().unwrap();
    plan.workloads[0].capture_enabled = false;
    assert!(plan.validate().is_err());
}

#[test]
fn fieller_matches_constant_denominator_student_interval() {
    let result = fieller::analyze(&[(10.0, 19.0), (10.0, 20.0), (10.0, 21.0)]);
    assert_eq!(result.status, fieller::Status::AtLeastParity);
    let statistics = result.statistics.unwrap();
    let interval = result.interval.unwrap();
    let half = statistics.t_critical / (10.0 * 3.0_f64.sqrt());
    assert!((interval.lower - (2.0 - half)).abs() < 1e-12);
    assert!((interval.upper - (2.0 + half)).abs() < 1e-12);
    assert_eq!(statistics.independent_pairs, 3);
}

#[test]
fn pairing_covariance_and_common_units_affect_only_the_correct_quantities() {
    let pairs = [(10.0, 20.0), (11.0, 22.2), (12.0, 23.8), (13.0, 26.1)];
    let a = fieller::analyze(&pairs);
    let b = fieller::analyze(&[(10.0, 26.1), (11.0, 23.8), (12.0, 22.2), (13.0, 20.0)]);
    assert!(
        (a.statistics.as_ref().unwrap().ratio_of_means
            - b.statistics.as_ref().unwrap().ratio_of_means)
            .abs()
            < 1e-12
    );
    let a = a.interval.unwrap();
    let b = b.interval.unwrap();
    assert!(b.upper - b.lower > a.upper - a.lower);
    for scale in [1e-150, 1e150] {
        let scaled: Vec<_> = pairs.iter().map(|&(x, y)| (x * scale, y * scale)).collect();
        let c = fieller::analyze(&scaled).interval.unwrap();
        assert!((a.lower - c.lower).abs() < 1e-11);
        assert!((a.upper - c.upper).abs() < 1e-11);
    }
}

#[test]
fn unbounded_invalid_small_samples_and_below_target_are_distinct() {
    let unbounded = fieller::analyze(&[(0.001, 1.0), (0.001, 1.0), (10.0, 1.0)]);
    assert_eq!(unbounded.status, fieller::Status::Insufficient);
    assert!(unbounded.interval.is_none());
    assert!(unbounded.statistics.is_some());
    for bad in [f64::NAN, f64::INFINITY, 0.0, -1.0] {
        assert!(fieller::analyze(&[(1.0, 1.0), (1.0, 1.0), (bad, 1.0)])
            .interval
            .is_none());
    }
    assert!(fieller::analyze(&[(1.0, 1.0); 2]).interval.is_none());
    assert!(fieller::analyze(&[(1.0, 1.0); 31]).interval.is_none());
    assert_eq!(
        fieller::analyze(&[(10.0, 8.0), (10.0, 8.01), (10.0, 7.99)]).status,
        fieller::Status::BelowTarget
    );
    assert_eq!(
        fieller::analyze(&[(10.0, 9.0), (10.0, 10.0), (10.0, 11.0)]).status,
        fieller::Status::Insufficient
    );
}

#[test]
fn workload_dispatch_checks_actual_bounds_and_arrival_including_legacy_reports() {
    let (workload, report) = fixture(1);
    let arm = &workload.baseline;
    let mut legacy = serde_json::to_value(report).unwrap();
    let config = legacy["configuration"].as_object_mut().unwrap();
    config.remove("arrival");
    config.remove("maximum_in_flight");
    let observe = |arrival: Option<Arrival>, bound| {
        let mut r: BenchInput = serde_json::from_value(legacy.clone()).unwrap();
        if let Some(arrival) = arrival {
            r.configuration.arrival = arrival;
        }
        r.configuration.maximum_in_flight = bound;
        validate_report(r, 0, &workload, arm).unwrap()
    };
    let mut dispatch = WorkloadDispatch::default();
    dispatch.check(arm, &observe(None, None)).unwrap();
    dispatch
        .check(arm, &observe(Some(Arrival::ClosedLoop), None))
        .unwrap();
    assert!(dispatch
        .check(arm, &observe(Some(Arrival::Burst), Some(8)))
        .is_err());

    let mut dispatch = WorkloadDispatch::default();
    let fixed = |interval_ms, bound| observe(Some(Arrival::FixedInterval { interval_ms }), bound);
    dispatch.check(arm, &fixed(2.0, None)).unwrap();
    dispatch.check(arm, &fixed(2.0, Some(1))).unwrap();
    assert!(dispatch.check(arm, &fixed(2.0, Some(8))).is_err());
    assert!(dispatch.check(arm, &fixed(3.0, None)).is_err());
}

#[test]
fn offset_replay_binds_arrival_evidence_and_clock_across_arms() {
    let (workload, mut report) = fixture(1);
    let arm = &workload.baseline;
    let observe = |report| validate_report(report, 0, &workload, arm);
    let mut dispatch = WorkloadDispatch::default();
    for ms in [0.0, 138.5] {
        report.configuration.arrival = Arrival::Offsets {
            offsets_ms: vec![ms],
            tasks: vec![],
        };
        let endpoint = &mut report.endpoints[0];
        for attempt in &mut endpoint.requests {
            attempt.client_attempt_id = Some(uuid::Uuid::new_v4());
        }
        endpoint.arrivals = endpoint
            .requests
            .iter()
            .map(|r| ImageArrivalRecord {
                sample_index: r.sample_index,
                phase: r.phase,
                repetition: r.repetition,
                scheduled_offset_ms: Some(ms),
                dispatched_offset_ms: Some(ms + 1.0),
                dispatch_lag_ms: Some(1.0),
            })
            .collect();
        let reload =
            || serde_json::from_slice::<BenchInput>(&serde_json::to_vec(&report).unwrap()).unwrap();
        let valid = observe(reload()).unwrap();
        assert!(valid.eligible);
        assert_eq!(valid.measured_delivery.len(), 1);
        assert_eq!(valid.measured_delivery[&0].decoded_tasks, 1);
        assert!(valid.measured_delivery[&0].deadlines.is_none());
        for complete in [Some(false), None] {
            let mut interrupted = reload();
            interrupted.complete = complete;
            let observation = observe(interrupted).unwrap();
            assert_eq!(observation.measured.errors, 0);
            assert!(!observation.eligible);
        }
        assert_eq!(dispatch.check(arm, &valid).is_ok(), ms == 0.0);
        let mut wrong = reload();
        wrong.endpoints[0].arrivals[0].scheduled_offset_ms = Some(ms + 1.0);
        assert!(observe(wrong).is_err());
        let mut missing = reload();
        missing.endpoints[0].arrivals.pop();
        assert!(observe(missing).is_err());
    }
}

#[test]
fn typed_reader_excludes_warmup_and_checks_complete_records_and_summary() {
    let (w, mut r) = fixture(2);
    r.complete = None; // Legacy reports predate graceful cancellation.
    r.endpoints[0].requests[0].e2e_ms = 999.0;
    r.endpoints[0].repetitions[0].metrics =
        ImageMetrics::from_records(2.0, &r.endpoints[0].requests[..1], None);
    let o = validate_report(r, 0, &w, &w.baseline).unwrap();
    assert!(o.eligible);
    assert_eq!(o.measured.attempted, 2);
    assert_eq!(o.measured.e2e_p99_ms, Some(10.0));
    let (w, mut r) = fixture(2);
    r.endpoints[0].requests[2] = r.endpoints[0].requests[1].clone();
    assert!(validate_report(r, 0, &w, &w.baseline).is_err());
    let (w, mut r) = fixture(2);
    r.endpoints[0].measured.images_per_second = Some(123.0);
    assert!(validate_report(r, 0, &w, &w.baseline).is_err());
}

#[test]
fn failures_remain_observations_and_block_qualification() {
    let (w, mut r) = fixture(2);
    let ep = &mut r.endpoints[0];
    ep.requests[1].image = None;
    ep.requests[1].failure = Some(ImageFailureKind::Timeout);
    ep.requests[1].http_status = None;
    ep.requests[1].error = Some("timeout".into());
    ep.repetitions[1].metrics = ImageMetrics::from_records(2.0, &ep.requests[1..2], Some(100.0));
    ep.measured = ImageMetrics::from_records(4.0, &ep.requests[1..], Some(100.0));
    let o = validate_report(r, 0, &w, &w.baseline).unwrap();
    assert!(!o.eligible);
    assert_eq!(o.measured.errors, 1);
    assert_eq!(o.measured.images_per_second, Some(0.25));
}

#[test]
fn edit_identity_is_bound_to_the_actual_reference_hash() {
    for tampered in [false, true] {
        let (mut w, mut r) = fixture(1);
        let reference = r.endpoints[0].requests[0].image.clone().unwrap();
        r.schema_version = 2;
        r.dataset.schema_version = 2;
        r.dataset.mode = ImageRequestMode::Edit {
            image: ferrum_bench_core::images::ImageReference {
                path: "reference.png".into(),
                encoded_sha256: Some(reference.png_sha256.clone()),
            },
        };
        r.dataset_sha256 = r.dataset.fingerprint().unwrap();
        w.dataset_sha256 = r.dataset_sha256.clone();
        r.reference_image = Some(reference);
        if tampered {
            r.reference_image.as_mut().unwrap().png_sha256 = sha256(b"different reference");
        }
        assert_eq!(validate_report(r, 0, &w, &w.baseline).is_err(), tampered);
    }
}

#[test]
fn v3_report_matches_per_sample_reference_identity() {
    let (mut w, mut r) = fixture(1);
    let reference = r.endpoints[0].requests[0].image.clone().unwrap();
    r.schema_version = 3;
    r.dataset.schema_version = 3;
    r.dataset.samples[0].mode = Some(ImageRequestMode::Edit {
        image: ferrum_bench_core::images::ImageReference {
            path: "reference.png".into(),
            encoded_sha256: Some(reference.png_sha256.clone()),
        },
    });
    r.dataset_sha256 = r.dataset.fingerprint().unwrap();
    w.dataset_sha256 = r.dataset_sha256.clone();
    r.sample_reference_indices.push(Some(0));
    r.reference_images.push(reference);
    validate_report(r, 0, &w, &w.baseline).unwrap();
}

#[test]
fn ordered_references_bind_every_position_and_account_for_repeated_bytes() {
    let (mut w, mut r) = fixture(1);
    let a = r.endpoints[0].requests[0].image.clone().unwrap();
    let mut b = a.clone();
    b.png_sha256 = sha256(b"other");
    b.png_bytes += 1;
    let image = |path: &str, png: &ValidatedImage| ferrum_bench_core::images::ImageReference {
        path: path.into(),
        encoded_sha256: Some(png.png_sha256.clone()),
    };
    r.schema_version = 4;
    r.dataset.schema_version = 4;
    r.dataset.mode = ImageRequestMode::EditMany {
        images: vec![image("a.png", &a), image("b.png", &b), image("a.png", &a)],
    };
    r.dataset_sha256 = r.dataset.fingerprint().unwrap();
    w.dataset_sha256 = r.dataset_sha256.clone();
    r.sample_references
        .push(ferrum_bench_core::images::ImageSampleReferences {
            indices: vec![0, 1, 0],
            encoded_bytes: a.png_bytes * 2 + b.png_bytes,
        });
    r.retained_reference_image_bytes = Some(a.png_bytes + b.png_bytes);
    r.reference_images = vec![a, b];
    let valid = serde_json::to_vec(&r).unwrap();
    let check = |report| validate_report(report, 0, &w, &w.baseline);
    check(r).unwrap();
    let mut swapped: BenchInput = serde_json::from_slice(&valid).unwrap();
    swapped.sample_references[0].indices.swap(1, 2);
    assert!(check(swapped).is_err());
    let mut short: BenchInput = serde_json::from_slice(&valid).unwrap();
    short.sample_references[0].encoded_bytes = short.retained_reference_image_bytes.unwrap();
    assert!(check(short).is_err());
}

#[test]
fn duplicating_an_original_report_never_creates_independent_runs() {
    let directory = tempfile::tempdir().unwrap();
    let (mut w, r) = fixture(1);
    let path = directory.path().join("original.json");
    std::fs::write(&path, serde_json::to_vec(&r).unwrap()).unwrap();
    for index in 0..w.planned_pairs {
        w.pairs.push(Pair {
            id: format!("claimed-independent-{index}"),
            order: if index % 2 == 0 {
                Order::BaselineFirst
            } else {
                Order::CandidateFirst
            },
            baseline: source(path.clone()),
            candidate: source(path.clone()),
        });
    }
    let plan = Plan {
        schema_version: 1,
        workloads: vec![w],
    };
    plan.validate().unwrap();
    let report = analyze(plan, "digest".into(), directory.path(), 1024 * 1024);
    assert_eq!(
        report.workloads[0].analysis.status,
        fieller::Status::Insufficient
    );
    assert_eq!(report.workloads[0].complete_pairs, 0);
    let reused = &report.workloads[0].pairs[0].candidate;
    assert!(reused.problem.as_ref().unwrap().contains("reused"));
    assert!(reused.observation.is_some());
}

#[test]
fn missing_pair_is_not_a_complete_case_analysis_and_all_paths_are_retained() {
    let directory = tempfile::tempdir().unwrap();
    let (mut w, _) = fixture(1);
    w.pairs.push(Pair {
        id: "declared-pair".into(),
        order: Order::BaselineFirst,
        baseline: source("missing-baseline.json".into()),
        candidate: source("missing-candidate.json".into()),
    });
    let plan = Plan {
        schema_version: 1,
        workloads: vec![w],
    };
    plan.validate().unwrap();
    let report = analyze(plan, "plan-digest".into(), directory.path(), 1024);
    let w = &report.workloads[0];
    assert_eq!(w.analysis.status, fieller::Status::Insufficient);
    assert_eq!(w.complete_pairs, 0);
    assert_eq!(w.pairs.len(), 1);
    assert!(w.pairs[0].baseline.problem.is_some());
    assert!(w.pairs[0].candidate.problem.is_some());
}

#[test]
fn original_reports_are_independent_units_even_with_more_in_process_repetitions() {
    for repetitions in [1, 5] {
        let directory = tempfile::tempdir().unwrap();
        let (mut w, _) = fixture(repetitions);
        for pair in 0..w.planned_pairs {
            let mut sources = Vec::new();
            for arm in 0..2 {
                let (_, mut r) = fixture(repetitions);
                r.started_unix_ms = (pair * 2 + arm + 1) as u128;
                // Vary measured whole-round time, independently of warmup.
                let elapsed = if arm == 0 {
                    2.0
                } else {
                    1.0 + pair as f64 * 0.01
                };
                let e = &mut r.endpoints[0];
                for round in e
                    .repetitions
                    .iter_mut()
                    .filter(|r| r.phase == ImageRequestPhase::Measured)
                {
                    let records: Vec<_> = e
                        .requests
                        .iter()
                        .filter(|r| r.phase == round.phase && r.repetition == round.repetition)
                        .cloned()
                        .collect();
                    round.metrics = ImageMetrics::from_records(elapsed, &records, Some(100.0));
                }
                let records: Vec<_> = e
                    .requests
                    .iter()
                    .filter(|r| r.phase == ImageRequestPhase::Measured)
                    .cloned()
                    .collect();
                e.measured =
                    ImageMetrics::from_records(elapsed * repetitions as f64, &records, Some(100.0));
                let path = directory.path().join(format!("pair{pair}-arm{arm}.json"));
                std::fs::write(&path, serde_json::to_vec(&r).unwrap()).unwrap();
                sources.push(source(path));
            }
            w.pairs.push(Pair {
                id: format!("pair{pair}"),
                order: if pair % 2 == 0 {
                    Order::BaselineFirst
                } else {
                    Order::CandidateFirst
                },
                baseline: sources.remove(0),
                candidate: sources.remove(0),
            });
        }
        let plan = Plan {
            schema_version: 1,
            workloads: vec![w],
        };
        plan.validate().unwrap();
        let report = analyze(plan, "digest".into(), directory.path(), 1024 * 1024);
        let a = &report.workloads[0].analysis;
        assert_eq!(a.statistics.as_ref().unwrap().independent_pairs, 3);
        assert_eq!(a.status, fieller::Status::AtLeastParity);
    }
}
