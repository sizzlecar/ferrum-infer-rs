use super::*;
use std::collections::BTreeMap;
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};

#[derive(Default)]
struct Fields(BTreeMap<String, String>);
impl Visit for Fields {
    fn record_str(&mut self, field: &Field, value: &str) {
        self.0.insert(field.name().into(), value.into());
    }
    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        self.record_str(field, &format!("{value:?}"));
    }
}
#[derive(Default, Clone)]
struct Capture(Arc<Mutex<Vec<Fields>>>);
impl tracing::Subscriber for Capture {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        matches!(
            metadata.target(),
            crate::iterative_service::admission::TARGET
                | crate::iterative_service::progress::TARGET
        )
    }
    fn new_span(&self, _: &Attributes<'_>) -> Id {
        Id::from_u64(1)
    }
    fn record(&self, _: &Id, _: &Record<'_>) {}
    fn record_follows_from(&self, _: &Id, _: &Id) {}
    fn enter(&self, _: &Id) {}
    fn exit(&self, _: &Id) {}
    fn event(&self, event: &tracing::Event<'_>) {
        let mut fields = Fields::default();
        event.record(&mut fields);
        self.0.lock().unwrap().push(fields);
    }
}

/// Drive the production step loop on the subscriber's thread with the same
/// owners and output delivery used by the finite run entrypoint.
fn decisions(mode: Refusal, incompatible: bool) -> (Vec<String>, Vec<Fields>) {
    let (_, released) = mpsc::channel();
    let worker = worker(mode, None, released);
    let service = ServiceCore::unstarted(
        &worker,
        ServiceConfig {
            batching: BatchPolicy::Auto,
            ..config()
        },
        None,
    );
    let capture = Capture::default();
    // Keep multiple dispatchers registered to avoid a parallel test with no
    // subscriber caching Interest::never on shared tracing callsites.
    let _guard = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let (first, second) = tracing::subscriber::with_default(capture.clone(), || {
        let first = service
            .try_submit(TimelineRequest {
                transitions: 5,
                ..request(1)
            })
            .unwrap();
        let second = service.try_submit(request(2)).unwrap();
        if incompatible {
            service.shared.lock().queue[1].preparation_group = Some(Arc::new(()));
        }
        assert!(service
            .run_to_completion(Box::new(worker))
            .failure
            .is_none());
        (first, second)
    });
    let blocker = first.correlation.request_id.to_string();
    let subject = second.correlation.request_id.to_string();
    assert_eq!(first.completed().unwrap().id, 1);
    assert_eq!(second.completed().unwrap().id, 2);
    let events = std::mem::take(&mut *capture.0.lock().unwrap());
    let mut previous = 0;
    let mut evaluations = Vec::new();
    let transitions = events
        .into_iter()
        .filter(|f| f.0["request_id"] == subject && f.0.contains_key("decision"))
        .filter_map(|f| {
            if let Some(elapsed) = f.0.get("since_enqueue_us") {
                let elapsed = elapsed.parse::<u64>().unwrap();
                assert!(elapsed >= previous);
                previous = elapsed;
            }
            Some(match f.0["decision"].as_str() {
                "cohort_decision" | "cohort_prefix" => {
                    if let Some(id) = f.0.get("blocker_request_id") {
                        assert_eq!(*id, blocker);
                    }
                    evaluations.push(f);
                    return None;
                }
                "waiting" => {
                    assert_eq!(f.0["blocker_request_id"], blocker);
                    f.0["reason"].clone()
                }
                "queued" => {
                    assert_eq!(f.0["queue_predecessor_id"], blocker);
                    "queued".into()
                }
                other => other.to_owned(),
            })
        })
        .collect();
    (transitions, evaluations)
}

#[test]
fn ready_survives_refused_membership_without_reporting_a_wider_forward() {
    let (_, release) = mpsc::channel();
    let worker = worker(Refusal::Plan, None, release);
    let service = ServiceCore::unstarted(&worker, config(), None);
    let capture = Capture::default();
    let _guard = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let (first, second) = tracing::subscriber::with_default(capture.clone(), || {
        let first = service.try_submit(request(1)).unwrap();
        let second = service.try_submit(request(2)).unwrap();
        assert!(service
            .run_to_completion(Box::new(worker))
            .failure
            .is_none());
        (first, second)
    });
    let subject = second.correlation.request_id.to_string();
    assert_eq!(first.completed().unwrap().id, 1);
    assert_eq!(second.completed().unwrap().id, 2);
    let events = capture.0.lock().unwrap();
    let mut ready = false;
    let mut refused = false;
    let mut admitted = false;
    let mut wait_closed = false;
    let mut advanced = false;
    for Fields(event) in events.iter().filter(|f| f.0["request_id"] == subject) {
        match event.get("phase").map(String::as_str) {
            Some("denoising_ready") => {
                assert!(!ready);
                ready = true;
            }
            Some("denoising_admission") => {
                assert!(ready && !admitted);
                if event["outcome"] == "device_capacity" {
                    assert_eq!(event["width"], "2");
                    refused = true;
                } else {
                    assert!(refused);
                    assert_eq!(event["outcome"], "admitted");
                    assert_eq!(event["width"], "1");
                    admitted = true;
                }
            }
            Some("observed_wait") if event["reason"] == "device_capacity" => {
                assert!(refused && !wait_closed);
                assert_eq!(event["boundary"], "denoising_admitted");
                wait_closed = true;
            }
            Some("denoising_forward") => {
                assert!(admitted && wait_closed);
                assert_eq!(event["width"], "1");
                assert!(
                    event["elapsed_us"].parse::<u64>().unwrap()
                        <= event["since_enqueue_us"].parse::<u64>().unwrap()
                );
                advanced = true;
            }
            _ => {}
        }
    }
    assert!(advanced);
}

#[test]
fn wait_reasons_keep_original_job_ids_and_distinguish_proved_from_opaque_refusals() {
    for (mode, incompatible, reason) in [
        (Refusal::Plan, false, "device_capacity"),
        (
            Refusal::RolledBackDynamic,
            false,
            "denoising_admission_pending",
        ),
        (Refusal::Plan, true, "running_incompatible"),
    ] {
        let (decisions, evaluations) = decisions(mode, incompatible);
        assert!(evaluations.is_empty());
        let waited = decisions.iter().position(|event| event == reason).unwrap();
        assert_eq!(
            decisions.iter().filter(|event| **event == reason).count(),
            1
        );
        assert!(decisions[waited..]
            .iter()
            .any(|event| event == "denoising_admitted"));
        assert_eq!(decisions.last().unwrap(), "finished");
    }
}

#[test]
fn sealed_owner_then_policy_deferral_then_tail_have_distinct_boundaries() {
    let (trace, evaluations) = decisions(Refusal::Drain, false);
    assert_eq!(
        trace,
        [
            "queued",
            "sealed_cohort_active",
            "metadata_started",
            "defer_cohort_for_denoising",
            "final_step_before_auxiliary",
            "completion_pending",
            "cohort_sealed",
            "initialization_admitted",
            "cohort_retired",
            "denoising_admitted",
            "denoising_completed",
            "finished",
        ]
    );
    // The wait transition is deduplicated. Each remaining eligible boundary
    // still observes the original head once, without inspecting any peers.
    let mut events = evaluations.into_iter().map(|f| f.0);
    for remaining in [4, 3, 2] {
        let fields = events.next().unwrap();
        assert_eq!(fields["decision"], "cohort_decision");
        assert_eq!(fields["action"], "defer");
        assert_eq!(fields["reason"], "defer_cohort_for_denoising");
        assert_eq!(fields["sample_status"], "resident_release");
        assert_eq!(fields["running_width"], "1");
        assert_eq!(fields["min_remaining_steps"], remaining.to_string());
        assert_eq!(fields["max_remaining_steps"], remaining.to_string());
        assert!(!fields.contains_key("forward_us"));
    }
    let idle = events.next().unwrap();
    assert_eq!(idle["action"], "attempt");
    assert_eq!(idle["reason"], "idle");
    assert_eq!(idle["running_width"], "0");
    let prefix = events.next().unwrap();
    assert_eq!(prefix["decision"], "cohort_prefix");
    assert_eq!(prefix["selection"], "ordinary");
    assert_eq!(prefix["prefix_limit"], "1");
    assert_eq!(prefix["inspected"], "1");
    assert_eq!(prefix["candidates"], "1");
    assert!(events.next().is_none());
}

/// A single-lane auxiliary owner guarantees the second job must wait for
/// the first, then reach the adapter's actual defer-for-denoising hook.
impl InitializationCohortGenerator for CapacityWorker {
    type Request = TimelineRequest;
    fn maximum_initialization_cohort_members(
        &mut self,
        _: &mut BatchPreparation,
    ) -> Result<usize, BatchError> {
        Ok(1)
    }
    fn defer_cohort_for_denoising(&mut self, _: &mut BatchPreparation) -> bool {
        true
    }
    fn initialization_cohort_compatible(
        &mut self,
        _: &mut BatchPreparation,
        _: &mut BatchPreparation,
    ) -> Result<bool, BatchError> {
        unreachable!()
    }
    fn prepare_initialization_cohort(
        &mut self,
        mut members: Vec<InitializationCohortMember>,
    ) -> Result<BatchPreparation, BatchError> {
        let prepared = members.pop().unwrap().preparation;
        Ok(BatchPreparation::new(Some(prepared.into_inner::<Lane>()?)))
    }
    fn try_admit_initialization_cohort_at_boundary(
        &mut self,
        _: &mut BatchPreparation,
        _: Option<&mut DenoisingBatch>,
        _: &mut [&mut DenoisingRequest],
    ) -> Result<bool, BatchError> {
        Ok(true)
    }
    fn begin_initialization_cohort(
        &mut self,
        prepared: &mut BatchPreparation,
        _: &[InitializationCohortRequest<'_, TimelineRequest>],
    ) -> Result<RequestInitialization, BatchError> {
        Ok(RequestInitialization::new(
            prepared.get_mut::<Option<Lane>>()?.take(),
        ))
    }
    fn advance_initialization_cohort(
        &mut self,
        init: &mut RequestInitialization,
        members: &[InitializationCohortRequest<'_, TimelineRequest>],
        _: &std::task::Waker,
    ) -> Result<InitializationCohortProgress, BatchError> {
        Ok(InitializationCohortProgress {
            made_progress: true,
            finished: true,
            completed: vec![InitializationCohortCompletion {
                request_id: members[0].request_id,
                outcome: InitializationCohortOutcome::Ready(DenoisingRequest::new(
                    init.get_mut::<Option<Lane>>()?.take().unwrap(),
                )),
            }],
        })
    }
    fn initialization_cohort_blocks_denoising(&mut self, _: &RequestInitialization) -> bool {
        false
    }
}
