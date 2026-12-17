use super::*;

/// Two overlapping attempts for A, one late task B and one dropped task C.
struct Replay {
    dataset: ImageDataset,
    policy: ImageArrivalPolicy,
    records: Vec<ImageRequestRecord>,
    arrivals: Vec<ImageArrivalRecord>,
}

impl Replay {
    fn new() -> Self {
        let body = response(&png(png::ColorType::Rgb, &[0; 6]));
        let image = validate_image_response(&body, 2, 1, &ImageResponseLimits::default()).unwrap();
        let dataset = ImageDataset {
            schema_version: 1,
            mode: ImageRequestMode::Generate,
            samples: (0..4)
                .map(|i| ImageSample {
                    id: format!("attempt-{i}"),
                    prompt: "a red kite".into(),
                    seed: 1,
                    width: 2,
                    height: 1,
                    num_inference_steps: None,
                    mode: None,
                })
                .collect(),
        };
        let offsets_ms = vec![100.0, 120.0, 133.0, 150.0];
        let tasks = [("a", 145.0), ("b", 141.0), ("a", 145.0), ("c", 202.0)]
            .into_iter()
            .map(|(id, end)| ImageTaskPlan {
                task_id: Some(id.into()),
                deadline_offset_ms: Some(end),
            })
            .collect();
        let mut arrivals = Vec::new();
        let mut records = Vec::new();
        for (index, &offset) in offsets_ms.iter().enumerate() {
            let sent = index != 3;
            let phase = ImageRequestPhase::Measured;
            arrivals.push(ImageArrivalRecord {
                sample_index: index,
                phase,
                repetition: 0,
                scheduled_offset_ms: Some(offset),
                dispatched_offset_ms: sent.then_some(offset + 2.0),
                dispatch_lag_ms: sent.then_some(2.0),
            });
            records.push(ImageRequestRecord {
                sample_index: index,
                sample_id: dataset.samples[index].id.clone(),
                phase,
                repetition: 0,
                dispatch_index: index,
                client_attempt_id: sent.then(uuid::Uuid::new_v4),
                server_request_id: None,
                trace_session_uuid: None,
                http_status: sent.then_some(200),
                e2e_ms: [70.0, 20.0, 10.0, 0.0][index],
                validation_ms: 8.0,
                response_bytes: if sent { body.len() } else { 0 },
                image: sent.then(|| image.clone()),
                failure: (!sent).then_some(ImageFailureKind::ClientCapacity),
                error: None,
            });
        }
        Self {
            dataset,
            policy: ImageArrivalPolicy::Offsets { offsets_ms, tasks },
            records,
            arrivals,
        }
    }

    fn tasks(&mut self) -> &mut [ImageTaskPlan] {
        let ImageArrivalPolicy::Offsets { tasks, .. } = &mut self.policy else {
            unreachable!()
        };
        tasks
    }

    fn report(&self) -> Result<ImageDeliveryDiagnostics, ImageBenchError> {
        Ok(
            image_delivery_diagnostics(&self.policy, &self.dataset, &self.records, &self.arrivals)?
                .unwrap(),
        )
    }
}

#[test]
fn first_valid_receipt_wins_without_resetting_first_submission_or_deadline() {
    let summary = Replay::new().report().unwrap();
    assert!(!summary.content_reviewed);
    assert_eq!(
        (
            summary.tasks,
            summary.scheduled_retries,
            summary.dispatched_retries
        ),
        (3, 1, 1)
    );
    assert_eq!(
        (
            summary.decoded_tasks,
            summary.undelivered_tasks,
            summary.unsent_attempts
        ),
        (2, 1, 1)
    );
    let a = &summary.receipts[0];
    assert_eq!(a.received_sample_index, Some(2));
    assert_eq!(a.first_dispatch_offset_ms, Some(102.0));
    assert_eq!(a.received_offset_ms, Some(145.0));
    assert_eq!(a.e2e_ms, Some(43.0));
    let metrics = summary.deadlines.unwrap();
    assert_eq!(
        (
            metrics.on_time_tasks,
            metrics.late_tasks,
            metrics.not_on_time_tasks
        ),
        (1, 1, 2)
    );
    assert_eq!(metrics.window_ms, 100.0);
    assert_eq!(metrics.on_time_decoded_images_per_minute, Some(600.0));
    assert_eq!(metrics.on_time_e2e_p95_ms, Some(43.0));
    assert_eq!(metrics.on_time_nearest_rank_e2e_p95_ms, Some(43.0));
    assert_eq!(summary.decoded_nearest_rank_e2e_p95_ms, Some(43.0));
}

#[test]
fn three_task_p95_reports_the_observed_maximum_alongside_interpolation() {
    let mut replay = Replay::new();
    replay.dataset.samples.truncate(3);
    replay.arrivals.truncate(3);
    replay.records.truncate(3);
    let ImageArrivalPolicy::Offsets { offsets_ms, tasks } = &mut replay.policy else {
        unreachable!()
    };
    offsets_ms.truncate(3);
    tasks.truncate(3);
    tasks[2].task_id = Some("third".into());
    tasks[1].deadline_offset_ms = Some(145.0);
    replay.records[0].e2e_ms = 40.0;
    let summary = replay.report().unwrap();
    let metrics = summary.deadlines.unwrap();
    assert_eq!(metrics.on_time_tasks, 3);
    assert_eq!(metrics.on_time_nearest_rank_e2e_p95_ms, Some(40.0));
    assert_eq!(summary.decoded_nearest_rank_e2e_p95_ms, Some(40.0));
    assert!((metrics.on_time_e2e_p95_ms.unwrap() - 38.0).abs() < 1e-9);
    assert_eq!(summary.decoded_e2e_p95_ms, metrics.on_time_e2e_p95_ms);

    // The slowest receipt now misses its deadline by one millisecond.
    replay.records[0].e2e_ms = 44.0;
    let summary = replay.report().unwrap();
    let metrics = summary.deadlines.unwrap();
    assert_eq!(metrics.on_time_tasks, 2);
    assert_eq!(metrics.on_time_nearest_rank_e2e_p95_ms, Some(20.0));
    assert_eq!(summary.decoded_nearest_rank_e2e_p95_ms, Some(44.0));
}

#[test]
fn legacy_delivery_reports_do_not_invent_nearest_rank_values() {
    let mut legacy = serde_json::to_value(Replay::new().report().unwrap()).unwrap();
    legacy
        .as_object_mut()
        .unwrap()
        .remove("decoded_nearest_rank_e2e_p95_ms")
        .unwrap();
    legacy["deadlines"]
        .as_object_mut()
        .unwrap()
        .remove("on_time_nearest_rank_e2e_p95_ms")
        .unwrap();
    let restored: ImageDeliveryDiagnostics = serde_json::from_value(legacy.clone()).unwrap();
    assert!(restored.decoded_nearest_rank_e2e_p95_ms.is_none());
    assert!(restored
        .deadlines
        .as_ref()
        .unwrap()
        .on_time_nearest_rank_e2e_p95_ms
        .is_none());
    assert_eq!(serde_json::to_value(restored).unwrap(), legacy);
}

#[test]
fn fractional_milliseconds_at_the_original_deadline_are_on_time() {
    let mut replay = Replay::new();
    replay.dataset.samples.truncate(1);
    replay.arrivals.truncate(1);
    replay.records.truncate(1);
    replay.policy = ImageArrivalPolicy::Offsets {
        offsets_ms: vec![0.0],
        tasks: vec![ImageTaskPlan {
            task_id: Some("a".into()),
            deadline_offset_ms: Some(0.3),
        }],
    };
    replay.arrivals[0].scheduled_offset_ms = Some(0.0);
    replay.arrivals[0].dispatched_offset_ms = Some(0.1);
    replay.arrivals[0].dispatch_lag_ms = Some(0.1);
    replay.records[0].e2e_ms = 0.2;
    assert_eq!(replay.report().unwrap().deadlines.unwrap().on_time_tasks, 1);
    // A genuine one-nanosecond miss must remain late.
    replay.records[0].e2e_ms = 0.200001;
    let metrics = replay.report().unwrap().deadlines.unwrap();
    assert_eq!(metrics.late_tasks, 1);
    assert!(metrics.on_time_nearest_rank_e2e_p95_ms.is_none());
}

#[test]
fn stopped_round_retains_attempts_without_projecting_delivery_until_future_deadlines() {
    let mut replay = Replay::new();
    replay.records[3].failure = Some(ImageFailureKind::ClientStopped);
    let stopped = replay.report().unwrap();
    assert_eq!(stopped.stopped_before_dispatch, 1);
    assert_eq!(stopped.unsent_attempts, 1);
    assert!(stopped.deadlines.is_none());

    replay.records[3].failure = Some(ImageFailureKind::ClientCapacity);
    replay.records[0].image = None;
    replay.records[0].failure = Some(ImageFailureKind::ClientCancelled);
    let interrupted = replay.report().unwrap();
    assert_eq!(interrupted.client_cancelled_attempts, 1);
    assert_eq!(interrupted.stopped_before_dispatch, 0);
    assert_eq!(interrupted.http_499_attempts, 0);
    assert_eq!(interrupted.decoded_tasks, 2);
    assert!(interrupted.deadlines.is_none());
}

#[test]
fn missing_evidence_withholds_deadline_metrics_and_keeps_failed_tasks() {
    let mut replay = Replay::new();
    replay.tasks()[1].deadline_offset_ms = None;
    for (r, (failure, status)) in replay.records.iter_mut().zip([
        (ImageFailureKind::Timeout, None),
        (ImageFailureKind::HttpStatus, Some(429)),
        (ImageFailureKind::HttpStatus, Some(499)),
    ]) {
        r.failure = Some(failure);
        r.http_status = status;
        r.image = None;
    }
    let report = replay.report().unwrap();
    assert_eq!(report.undelivered_tasks, 3);
    assert_eq!(report.tasks_without_deadline, 1);
    assert_eq!(
        (
            report.timeout_attempts,
            report.http_429_attempts,
            report.http_499_attempts
        ),
        (1, 1, 1)
    );
    assert!(report.deadlines.is_none());
    assert!(report.decoded_e2e_p95_ms.is_none());
    assert!(report.decoded_nearest_rank_e2e_p95_ms.is_none());
    replay.tasks()[1].deadline_offset_ms = Some(141.0);
    replay.tasks()[1].task_id = None;
    assert!(replay.report().unwrap().deadlines.is_none());
}

#[test]
fn rejects_deadline_resets_cross_round_records_and_invalid_image_evidence() {
    let mut replay = Replay::new();
    replay.tasks()[2].deadline_offset_ms = Some(160.0);
    assert!(replay.report().is_err());
    replay.tasks()[2].deadline_offset_ms = Some(145.0);
    replay.records[1].repetition = 1;
    assert!(replay.report().is_err());
    replay.records[1].repetition = 0;
    replay.records[1].client_attempt_id = replay.records[0].client_attempt_id;
    assert!(replay.report().is_err());
    replay.records[1].client_attempt_id = Some(uuid::Uuid::new_v4());
    replay.records[1].image.as_mut().unwrap().width = 1;
    assert!(replay.report().is_err());
}
