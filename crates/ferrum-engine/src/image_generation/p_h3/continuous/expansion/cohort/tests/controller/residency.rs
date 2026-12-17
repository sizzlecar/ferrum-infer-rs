//! Exercise product admission and real CPU causal executors. The CPU fixture
//! stops at the downstream handoff, before unsupported H3 image operations.
use super::*;

fn adaptive_pipeline() -> (Pipeline, MergedExpansionFixture) {
    pipeline_with_policies(
        Default::default(),
        ImageResidencyPolicy::Adaptive,
        PH3ImagePromptExpansionWeightResidency::Adaptive,
    )
}

#[test]
fn optional_installation_defers_only_clean_start_failures() {
    use crate::image_generation::{ImageGenerationFailure as Failure, ImageStage};
    let defer =
        crate::image_generation::p_h3::continuous::expansion::defer_unsubmitted_installation::<
            CpuDeviceRuntime,
        >;
    assert!(defer(Failure::Preflight(anyhow::anyhow!("unavailable source"))).is_ok());
    assert!(defer(Failure::CapacityRejected {
        stage: ImageStage::Denoiser,
        additional_bytes: 4097,
        available_bytes: 4096,
    })
    .is_ok());
    assert!(matches!(
        defer(Failure::Unavailable),
        Err(Failure::Unavailable)
    ));
}

fn snapshot(pipeline: &Pipeline) -> &SharedComponentWeightsEvidence {
    let weights = pipeline
        .execution
        .resident_stages
        .auxiliary
        .ready()
        .unwrap();
    // Every request-local allocation must already have retired here.
    assert_eq!(
        pipeline.runtime().resident_bytes(),
        weights.evidence().physical_bytes()
    );
    assert_ne!(weights.evidence().physical_bytes(), 0);
    weights.evidence()
}

fn hold_cold_host_budget(pipeline: &Pipeline) -> HostMemoryScope {
    let host = pipeline.host_account();
    host.reserve_scope(
        &[
            HostMemoryClass::WeightBacking,
            HostMemoryClass::TransferStaging,
        ]
        .map(|class| (class, host.limits().class_bytes(class))),
    )
    .unwrap()
}

async fn expand(
    pipeline: &mut Pipeline,
    requests: &[ImageGenerationRequest],
    cancel_after_start: Option<usize>,
) -> Vec<Option<String>> {
    let host = pipeline.host_account().clone();
    let original = host.usage().unwrap().committed_bytes();
    let (mut prepared, ids) = prepare(pipeline, requests);
    let mut inputs = views(requests, &ids, &vec![false; requests.len()]);
    let mut owner = pipeline
        .begin_initialization_cohort(&mut prepared, &inputs)
        .unwrap();
    assert!(pipeline.initialization_cohort_blocks_denoising(&owner));
    if let Some(index) = cancel_after_start {
        let progress = pipeline
            .advance_initialization_cohort(&mut owner, &inputs, &futures::task::noop_waker())
            .unwrap();
        assert!(!progress.finished);
        inputs[index].cancelled = true;
    }
    let result = advance(pipeline, &mut owner, &inputs).await;
    assert!(!pipeline.initialization_cohort_blocks_denoising(&owner));
    assert_eq!(result.completed.len(), inputs.len());
    let mut prompts = Vec::new();
    for (index, completion) in result.completed.into_iter().enumerate() {
        assert_eq!(completion.request_id, ids[index]);
        if inputs[index].cancelled {
            assert!(matches!(
                completion.outcome,
                ImageInitializationCohortOutcome::Cancelled
            ));
            prompts.push(None);
            continue;
        }
        let ImageInitializationCohortOutcome::Pending(initialization) = completion.outcome else {
            panic!("expected an independently owned downstream handoff");
        };
        let state = initialization
            .get::<Initialization<CpuDeviceRuntime>>()
            .unwrap();
        assert!(state.identity.matches(inputs[index].request));
        let InitializationState::PrepareDownstream { effective, .. } = &state.state else {
            panic!("a completed expansion must not keep its native owner");
        };
        let ImageRequestRef::Generate(output) = effective.as_ref() else {
            panic!("a generation request cannot become an edit");
        };
        assert_eq!(output.seed, requests[index].seed);
        assert!(!output.prompt.is_empty());
        prompts.push(Some(output.prompt.clone()));
    }
    drop((owner, prepared));
    assert!(!pipeline.is_stopped());
    assert_eq!(host.usage().unwrap().committed_bytes(), original);
    prompts
}

#[tokio::test]
async fn metadata_only_peer_cancels_without_replacing_the_retired_expansion_weights() {
    use crate::image_generation::service::ImageDenoisingGenerator;

    let (mut pipeline, _fixture) = adaptive_pipeline();
    let requests = [
        request(),
        ImageGenerationRequest {
            seed: 43,
            ..request()
        },
    ];
    let (mut prepared, ids) = prepare(&mut pipeline, &requests);
    let views = views(&requests, &ids, &[false, false]);
    let mut cohort = pipeline
        .begin_initialization_cohort(&mut prepared, &views)
        .unwrap();
    let mut result = advance(&mut pipeline, &mut cohort, &views).await;
    drop((cohort, prepared));
    let peer = result.completed.pop().unwrap();
    assert_eq!(peer.request_id, ids[1]);
    let ImageInitializationCohortOutcome::Pending(mut owner) = peer.outcome else {
        panic!("peer must retain its own unstarted recipe");
    };
    let original = snapshot(&pipeline).clone();
    let wake = futures::task::noop_waker();
    assert!(matches!(
        pipeline
            .advance_image_initialization_metadata(&mut owner, views[1].request, false, &wake)
            .unwrap(),
        ImageInitializationProgress::Pending {
            made_progress: true
        }
    ));
    assert_eq!(snapshot(&pipeline), &original);
    // Cancellation is an ordinary FIFO-independent retirement, not another
    // metadata-only turn. Rejoin the CPU worker before dropping its owner.
    assert!(matches!(
        pipeline
            .advance_image_initialization(&mut owner, views[1].request, true, &wake)
            .unwrap(),
        ImageInitializationProgress::Cancelled
    ));
    assert_eq!(snapshot(&pipeline), &original);
    assert!(pipeline.execution.execution_host.is_none());
    drop((result, owner));
    pipeline.shutdown().unwrap();
}

#[tokio::test]
async fn adaptive_expansion_shares_one_installation_across_sizes_and_live_cancellation() {
    let (mut pipeline, _fixture) = adaptive_pipeline();
    let (mut private, _baseline_fixture) = super::pipeline();
    let pair = [
        request(),
        ImageGenerationRequest {
            prompt: "dog".into(),
            seed: 43,
            ..request()
        },
    ];
    let expected = expand(&mut private, &pair, None).await;
    private.shutdown().unwrap();
    assert_eq!(expand(&mut pipeline, &pair[..1], None).await, expected[..1]);
    let first = snapshot(&pipeline).clone();
    // Exhaust both cold-only Host classes. A fresh installation cannot pass
    // this boundary, even if it would upload identical bytes into a new owner.
    let held = hold_cold_host_budget(&pipeline);
    assert_eq!(expand(&mut pipeline, &pair, None).await, expected);
    assert_eq!(snapshot(&pipeline), &first);
    assert_eq!(expand(&mut pipeline, &pair[1..], None).await, expected[1..]);
    assert_eq!(snapshot(&pipeline), &first);
    assert_eq!(
        expand(&mut pipeline, &pair, Some(0)).await,
        [None, expected[1].clone()]
    );
    assert_eq!(snapshot(&pipeline), &first);
    assert_eq!(expand(&mut pipeline, &pair[..1], None).await, expected[..1]);
    assert_eq!(snapshot(&pipeline), &first);
    held.close().unwrap();
    pipeline.shutdown().unwrap();
    assert_eq!(pipeline.runtime().resident_bytes(), 0);
    assert_eq!(
        pipeline.host_account().usage().unwrap().committed_bytes(),
        0
    );
}

#[tokio::test]
async fn adaptive_expansion_needs_both_policies() {
    for (image, expansion) in [
        (
            ImageResidencyPolicy::Cold,
            PH3ImagePromptExpansionWeightResidency::Adaptive,
        ),
        (
            ImageResidencyPolicy::Adaptive,
            PH3ImagePromptExpansionWeightResidency::Private,
        ),
    ] {
        let (mut pipeline, _fixture) = pipeline_with_policies(Default::default(), image, expansion);
        expand(&mut pipeline, &[request()], None).await;
        assert!(pipeline
            .execution
            .resident_stages
            .auxiliary
            .ready()
            .is_none());
        assert_eq!(pipeline.runtime().resident_bytes(), 0);
        pipeline.shutdown().unwrap();
    }
}

#[tokio::test]
async fn retained_installation_is_evicted_only_when_the_producer_would_exceed_capacity() {
    let (mut pipeline, _fixture) = adaptive_pipeline();
    let request = request();
    let prompts = expand(&mut pipeline, std::slice::from_ref(&request), None).await;
    let original = snapshot(&pipeline).clone();
    let mut prepared = pipeline
        .prepare_initialization(ImageRequestRef::Generate(&request))
        .unwrap();
    let PreparedInitialization::Expansion(expansion) = prepared
        .get_mut::<PreparedInitialization<CpuDeviceRuntime>>()
        .unwrap()
    else {
        panic!("expected native expansion");
    };
    // Use the real compiled program peak and physical installation. Only the
    // preceding producer demand is synthetic on this causal-only CPU backend.
    let peak = expansion.requirements.peak;
    drop(prepared);
    let available = pipeline.execution.config.device_capacity_bytes
        - pipeline.execution.device_opaque_allowance_bytes;
    let limit = available - original.physical_bytes();
    let admit = |pipeline: &mut Pipeline, producer| {
        pipeline
            .execution
            .admit_program_peak(AuxiliaryPeak { producer, ..peak }, true, &mut Vec::new())
            .unwrap_or_else(|_| panic!("unexpected admission failure"))
    };
    assert!(!admit(&mut pipeline, available + 1));
    assert_eq!(snapshot(&pipeline), &original);
    assert!(admit(&mut pipeline, limit));
    assert_eq!(snapshot(&pipeline), &original);
    // A tentative extension cannot evict the preinstalled head. Even a
    // one-byte shortfall or a mismatched plan must leave its owner intact.
    for (producer, compatible, expected) in [
        (limit, true, true),
        (limit + 1, true, false),
        (limit, false, false),
    ] {
        let accepted = pipeline
            .execution
            .admit_program_extension(
                AuxiliaryPeak { producer, ..peak },
                compatible,
                &mut Vec::new(),
            )
            .unwrap_or_else(|_| panic!("unexpected extension error"));
        assert_eq!(accepted, expected);
        assert_eq!(snapshot(&pipeline), &original);
    }
    assert!(admit(&mut pipeline, limit + 1));
    assert!(pipeline
        .execution
        .resident_stages
        .auxiliary
        .ready()
        .is_none());
    assert_eq!(pipeline.runtime().resident_bytes(), 0);
    assert_eq!(expand(&mut pipeline, &[request], None).await, prompts);
    assert_eq!(
        snapshot(&pipeline).physical_bytes(),
        original.physical_bytes()
    );
    pipeline.shutdown().unwrap();
    assert_eq!(pipeline.runtime().resident_bytes(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn run_singleton_and_cohort_need_cold_host_capacity_only_once() {
    let (mut pipeline, _fixture) = adaptive_pipeline();
    let requests = [
        request(),
        ImageGenerationRequest {
            seed: 12,
            ..request()
        },
    ];
    let inputs = requests.each_ref().map(ImageRequestRef::Generate);
    let mut prepared = pipeline.prepare_initialization(inputs[0]).unwrap();
    let held = hold_cold_host_budget(&pipeline);
    assert!(!pipeline
        .admit_initialization_at_boundary(&mut prepared, 0, None, &mut [])
        .unwrap());
    assert_eq!(pipeline.runtime().resident_bytes(), 0);
    held.close().unwrap();
    assert!(pipeline
        .admit_initialization_at_boundary(&mut prepared, 0, None, &mut [])
        .unwrap());
    // The real run singleton retires expansion before trying the unsupported
    // downstream H3 recipe. This bounded refusal leaves a reusable pipeline.
    assert!(matches!(
        pipeline.start_initialization_blocking(prepared, inputs[0]),
        Err(ImageBatchError::Rejected(_))
    ));
    let first = snapshot(&pipeline).clone();
    let held = hold_cold_host_budget(&pipeline);
    let preparations = inputs
        .iter()
        .map(|&input| pipeline.prepare_initialization(input).unwrap())
        .collect();
    let results = pipeline
        .prepare_run_initializations(preparations, &inputs)
        .unwrap();
    assert_eq!(results.len(), inputs.len());
    assert!(results
        .iter()
        .all(|owner| matches!(owner, PreparedRunInitialization::Expanded(_))));
    drop(results);
    assert_eq!(snapshot(&pipeline), &first);
    let mut prepared = pipeline.prepare_initialization(inputs[1]).unwrap();
    assert!(pipeline
        .admit_initialization_at_boundary(&mut prepared, 0, None, &mut [])
        .unwrap());
    assert!(matches!(
        pipeline.start_initialization_blocking(prepared, inputs[1]),
        Err(ImageBatchError::Rejected(_))
    ));
    assert_eq!(snapshot(&pipeline), &first);
    held.close().unwrap();
    pipeline.shutdown().unwrap();
    assert!(pipeline.is_stopped());
    assert_eq!(pipeline.runtime().resident_bytes(), 0);
    assert_eq!(
        pipeline.host_account().usage().unwrap().committed_bytes(),
        0
    );
}
