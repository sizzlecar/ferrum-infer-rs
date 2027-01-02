use super::*;
use ferrum_runtime::{CapacityAvailabilitySource, CapacityWaitCondition};
use ferrum_types::{ModelId, SamplingParams};

mod active_decode_budget;
mod allocator_capacity;
mod backpressure;
mod capacity_release;
mod capacity_retry;
mod capacity_yield;
mod decode_fairness;
mod dynamic_admission;
mod fill_first;
mod mixed_recompute;
mod prefill_admission;
mod prefill_chunks;
mod pressure_replay;
mod readiness;
mod recompute_budget;
mod request_clock;
mod slo_policy;
mod token_admission;

fn create_test_request(priority: Priority) -> InferenceRequest {
    InferenceRequest {
        id: RequestId::new(),
        prompt: "test".to_string(),
        model_id: ModelId::new("test-model"),
        sampling_params: SamplingParams::default(),
        stream: false,
        priority,
        client_id: None,
        session_id: None,
        created_at: chrono::Utc::now(),
        ingress: None,
        prompt_media: Vec::new(),
        api_request: None,
        evidence_request: Default::default(),
        metadata: std::collections::HashMap::new(),
    }
}

fn create_test_request_with_prompt_tokens(
    priority: Priority,
    prompt_tokens: usize,
) -> InferenceRequest {
    create_test_request(priority).with_metadata(
        PROMPT_TOKENS_METADATA_KEY,
        serde_json::Value::from(prompt_tokens as u64),
    )
}

fn enqueue_waiting(scheduler: &ContinuousBatchScheduler, request: InferenceRequest) {
    let request_id = request.id.clone();
    let mut waiting = scheduler.waiting_queue.write();
    let ticket = waiting
        .enqueue(ContinuousBatchRequest::new(request))
        .unwrap();
    waiting
        .request_mut(ticket)
        .unwrap()
        .waiting_admission_ticket = Some(ticket);
    drop(waiting);
    scheduler
        .request_index
        .write()
        .insert(request_id, RequestPhase::Waiting);
}

fn execution_capacity_release_snapshot<'a>(
    request_ids: impl IntoIterator<Item = &'a RequestId>,
    condition: &CapacityWaitCondition,
) -> ExecutionCapacityReleaseSnapshot {
    let sources = condition
        .observed()
        .iter()
        .map(|observed| observed.source())
        .collect::<Vec<_>>();
    ExecutionCapacityReleaseSnapshot::new(
        request_ids
            .into_iter()
            .map(|request_id| (request_id.clone(), sources.clone())),
    )
}

fn activate_decode_requests(scheduler: &ContinuousBatchScheduler, count: usize) -> Vec<RequestId> {
    let mut request_ids = Vec::with_capacity(count);
    for _ in 0..count {
        let request = create_test_request_with_prompt_tokens(Priority::Normal, 1);
        request_ids.push(request.id.clone());
        enqueue_waiting(scheduler, request);
    }
    let batch = scheduler
        .create_iteration_batch(BatchHint::simple(count.max(1)))
        .expect("test requests should enter prefill");
    assert_eq!(batch.requests.len(), count);
    for request_id in &request_ids {
        scheduler.mark_prefill_complete(request_id, 1);
    }
    request_ids
}

#[tokio::test]
async fn test_scheduler_creation() {
    let config = SchedulerConfig::default();
    let scheduler = ContinuousBatchScheduler::new(config);
    assert_eq!(scheduler.waiting_count(), 0);
    assert_eq!(scheduler.active_count(), 0);
}

#[test]
fn slo_first_output_marker_survives_recompute_and_stays_disabled_by_default() {
    for enabled in [false, true] {
        let scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
            slo: enabled.then_some(ferrum_types::SchedulerSloConfig {
                ttft_ms: 1000.0,
                tpot_ms: 100.0,
                itl_ms: 120.0,
                reference: Default::default(),
                unknown_cost: Default::default(),
            }),
            ..SchedulerConfig::default()
        });
        let request = activate_decode_requests(&scheduler, 1).remove(0);
        assert_eq!(
            scheduler.decode_queue.read().requests[&request].slo_first_token_emitted,
            enabled
        );
        scheduler.update_decode_progress(&request, 8);
        assert!(scheduler.defer_decode_to_waiting_for_capacity(&request, 1));
        assert!(scheduler.promote_to_prefill_with_empty_retry(&request, None));
        assert_eq!(
            scheduler
                .prefill_queue
                .read()
                .iter()
                .find(|entry| entry.inner.request.id == request)
                .unwrap()
                .slo_first_token_emitted,
            enabled
        );
        scheduler.mark_prefill_complete(&request, 18);
        assert_eq!(
            scheduler.decode_queue.read().requests[&request].slo_first_token_emitted,
            enabled
        );
        scheduler.update_decode_progress(&request, 9);
        assert_eq!(
            scheduler.decode_queue.read().requests[&request].slo_first_token_emitted,
            enabled
        );
    }
}

#[test]
fn admission_phase_counts_are_mutually_exclusive_per_request() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig::default());
    let phases = [
        RequestPhase::Waiting,
        RequestPhase::Prefilling,
        RequestPhase::Decoding,
        RequestPhase::Decoding,
        RequestPhase::Completed,
        RequestPhase::Cancelled,
    ];
    {
        let mut request_index = scheduler.request_index.write();
        for phase in phases {
            request_index.insert(RequestId::new(), phase);
        }
    }

    let counts = scheduler.admission_phase_counts();
    assert_eq!(counts.waiting_requests, 1);
    assert_eq!(counts.active_prefill_sequences, 1);
    assert_eq!(counts.active_decode_sequences, 2);
    assert_eq!(
        counts.waiting_requests + counts.active_prefill_sequences + counts.active_decode_sequences,
        4
    );
}

#[tokio::test]
async fn test_submit_and_counts() {
    let config = SchedulerConfig::default();
    let scheduler = ContinuousBatchScheduler::new(config);

    scheduler
        .submit(create_test_request(Priority::Normal))
        .await
        .unwrap();
    scheduler
        .submit(create_test_request(Priority::High))
        .await
        .unwrap();

    assert_eq!(scheduler.waiting_count(), 2);
    assert_eq!(scheduler.active_count(), 0);
}

#[tokio::test]
async fn trace_snapshot_reports_queue_counters_and_phase() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig::default());
    let request = create_test_request(Priority::Normal);
    let request_id = request.id.clone();
    scheduler.submit(request).await.unwrap();

    let before = scheduler.trace_snapshot();
    assert_eq!(before.waiting_queue_len, 1);
    assert_eq!(before.active_len, 0);
    assert_eq!(before.admitted_total, 0);
    assert_eq!(before.capacity_release_epoch, 0);
    assert_eq!(before.capacity_mixed_recompute_epoch, 0);
    assert_eq!(before.capacity_mixed_recompute_blocked_until_epoch, 0);
    assert_eq!(
        before.capacity_mixed_recompute_required_blocks_per_slot,
        None
    );
    assert_eq!(before.capacity_mixed_recompute_observed_free_blocks, None);
    assert_eq!(before.decode_capacity_backpressure_admit_limit, None);
    assert_eq!(
        scheduler.trace_phase(&request_id),
        Some(RequestPhase::Waiting)
    );

    let batch = scheduler.next_batch(BatchHint::simple(4)).await.unwrap();
    assert_eq!(batch.size(), 1);

    let after = scheduler.trace_snapshot();
    assert_eq!(after.waiting_queue_len, 0);
    assert_eq!(after.prefill_queue_len, 1);
    assert_eq!(after.active_len, 1);
    assert_eq!(after.admitted_total, 1);
    assert_eq!(
        scheduler.trace_phase(&request_id),
        Some(RequestPhase::Prefilling)
    );
}

#[test]
fn trace_snapshot_releases_prefill_read_before_later_snapshot_work() {
    use std::sync::{mpsc::sync_channel, Arc, Barrier};
    use std::time::Duration;

    const WRITER_WAIT: Duration = Duration::from_millis(250);

    let scheduler = Arc::new(ContinuousBatchScheduler::new(SchedulerConfig::default()));
    let writer_scheduler = Arc::clone(&scheduler);
    let writer_start = Arc::new(Barrier::new(2));
    let writer_barrier = Arc::clone(&writer_start);
    let (attempting_tx, attempting_rx) = sync_channel(1);
    let (acquired_tx, acquired_rx) = sync_channel(1);
    let writer = std::thread::spawn(move || {
        writer_barrier.wait();
        attempting_tx.send(()).unwrap();
        let acquired = writer_scheduler
            .prefill_queue
            .try_write_for(WRITER_WAIT)
            .is_some();
        acquired_tx.send(acquired).unwrap();
    });

    let snapshot = scheduler.trace_snapshot_with_prefill_read_observer(|| {
        writer_start.wait();
        attempting_rx
            .recv_timeout(Duration::from_secs(1))
            .expect("bounded writer must begin its fair-lock attempt");
        std::thread::sleep(Duration::from_millis(20));
    });
    let writer_acquired = acquired_rx
        .recv_timeout(Duration::from_secs(1))
        .expect("bounded writer must finish its fair-lock attempt");
    writer.join().expect("bounded snapshot writer must join");

    assert!(
        writer_acquired,
        "trace snapshot must release its first prefill read before later snapshot work"
    );
    assert_eq!(snapshot.prefill_queue_len, 0);
    assert_eq!(snapshot.execution_capacity_blocked_prefill_len, 0);
    assert_eq!(snapshot.execution_readiness_blocked_prefill_len, 0);
}

#[tokio::test]
async fn test_cancel_waiting() {
    let config = SchedulerConfig::default();
    let scheduler = ContinuousBatchScheduler::new(config);

    let request = create_test_request(Priority::Normal);
    let id = request.id.clone();
    scheduler.submit(request).await.unwrap();

    assert_eq!(scheduler.waiting_count(), 1);

    let result = scheduler.cancel(id).await.unwrap();
    assert!(result);
    assert_eq!(scheduler.waiting_count(), 0);
}

#[tokio::test]
async fn test_metrics() {
    let config = SchedulerConfig::default();
    let scheduler = ContinuousBatchScheduler::new(config);

    scheduler
        .submit(create_test_request(Priority::Normal))
        .await
        .unwrap();

    let metrics = scheduler.metrics();
    assert_eq!(metrics.waiting_requests, 1);
}

#[tokio::test]
async fn metrics_track_queue_wait_time_on_admission() {
    let scheduler = ContinuousBatchScheduler::new(SchedulerConfig::default());
    scheduler
        .submit(create_test_request(Priority::Normal))
        .await
        .unwrap();
    std::thread::sleep(std::time::Duration::from_millis(5));

    let batch = scheduler.next_batch(BatchHint::simple(1)).await;
    assert!(batch.is_some());

    let metrics = scheduler.metrics();
    assert_eq!(metrics.waiting_requests, 0);
    assert_eq!(metrics.running_requests, 1);
    assert!(
        metrics.avg_wait_time_ms >= 1.0,
        "expected non-zero wait time, got {}",
        metrics.avg_wait_time_ms
    );
}

#[test]
fn test_cb_request_states() {
    let request = create_test_request(Priority::Normal);
    let cb_req = ContinuousBatchRequest::new(request);

    assert_eq!(cb_req.phase, RequestPhase::Waiting);
    assert!(!cb_req.is_active());
    assert!(!cb_req.is_finished());
}
