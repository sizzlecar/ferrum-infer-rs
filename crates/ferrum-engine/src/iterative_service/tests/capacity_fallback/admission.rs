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
        metadata.target() == crate::iterative_service::admission::TARGET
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
fn decisions(mode: Refusal, incompatible: bool) -> Vec<String> {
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
    let events = capture.0.lock().unwrap();
    let mut previous = 0;
    events
        .iter()
        .filter(|f| f.0["request_id"] == subject)
        .map(|f| {
            if let Some(elapsed) = f.0.get("since_enqueue_us") {
                let elapsed = elapsed.parse::<u64>().unwrap();
                assert!(elapsed >= previous);
                previous = elapsed;
            }
            match f.0["decision"].as_str() {
                "waiting" => {
                    assert_eq!(f.0["blocker_request_id"], blocker);
                    f.0["reason"].clone()
                }
                "queued" => {
                    assert_eq!(f.0["queue_predecessor_id"], blocker);
                    "queued".into()
                }
                other => other.to_owned(),
            }
        })
        .collect()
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
        let decisions = decisions(mode, incompatible);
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
    let trace = decisions(Refusal::Drain, false);
    assert_eq!(
        trace,
        [
            "queued",
            "sealed_cohort_active",
            "metadata_started",
            "defer_cohort_for_denoising",
            "final_step_before_auxiliary",
            "cohort_sealed",
            "initialization_admitted",
            "cohort_retired",
            "denoising_admitted",
            "denoising_completed",
            "finished",
        ]
    );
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
