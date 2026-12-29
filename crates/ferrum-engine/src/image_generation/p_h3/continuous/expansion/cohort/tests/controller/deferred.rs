use super::*;
use crate::image_generation::p_h3::PH3ImageMainVisionReuse;

#[test]
fn downstream_reference_preparation_preserves_backend_validation_without_an_actor() {
    let (mut pipeline, _fixture) = pipeline();
    let original_error = pipeline
        .compile_reference_encoder(32, 32)
        .err()
        .expect("CPU backend has no H3 reference encoder")
        .to_string();
    let fork = pipeline
        .execution
        .preparation_fork(pipeline.execution.config.device_capacity_bytes);
    let original = std::mem::replace(&mut pipeline.execution, fork);
    // A metadata fork must still be unavailable for device execution.
    assert!(pipeline.is_stopped());
    let prepared_error = pipeline
        .compile_reference_encoder(32, 32)
        .err()
        .expect("metadata preparation must retain backend validation")
        .to_string();
    assert_eq!(prepared_error, original_error);
    pipeline.execution.stopped = true;
    let stopped_error = pipeline
        .compile_reference_encoder(32, 32)
        .err()
        .expect("an explicitly stopped fork cannot prepare")
        .to_string();
    assert_ne!(stopped_error, original_error);
    pipeline.execution = original;
    pipeline.shutdown().unwrap();
}

#[tokio::test]
async fn closed_member_prepares_metadata_before_retirement_without_device_handoff() {
    use crate::image_generation::p_h3::PH3ImagePromptExpansionDownstreamPreparation::AfterMember;
    #[derive(Clone, Copy, PartialEq)]
    enum CancelAt {
        BeforeRetirement,
        OnHandoff,
        BeforeRetry,
        Never,
    }
    for cancel in [
        CancelAt::BeforeRetirement,
        CancelAt::OnHandoff,
        CancelAt::BeforeRetry,
        CancelAt::Never,
    ] {
        let (mut pipeline, fixture) = pipeline_with_preparation(
            Default::default(),
            Default::default(),
            Default::default(),
            AfterMember,
        );
        let host = pipeline.host_account().clone();
        let requests = [
            request(),
            ImageGenerationRequest {
                seed: 43,
                ..request()
            },
        ];
        let ids = [Uuid::new_v4(), Uuid::new_v4()];
        // Vary actual prefill chunk sizes so the second member finishes first.
        let members = requests
            .iter()
            .enumerate()
            .map(|(index, request)| {
                let mut preparation = pipeline
                    .prepare_initialization(ImageRequestRef::Generate(request))
                    .unwrap();
                let mut engine = ferrum_types::EngineConfig::default();
                engine.backend.device = ferrum_types::Device::CPU;
                cohort_preparation::<CpuDeviceRuntime>(&mut preparation)
                    .unwrap()
                    .unwrap()
                    .prepared = fixture
                    .expansion
                    .prepare_text(
                        &request.prompt,
                        request.width,
                        request.height,
                        2,
                        [1, 8][index],
                        engine,
                    )
                    .unwrap();
                ImageInitializationCohortMember {
                    request_id: ids[index],
                    preparation,
                    resources: Default::default(),
                }
            })
            .collect();
        let mut prepared = pipeline.prepare_initialization_cohort(members).unwrap();
        assert!(pipeline
            .try_admit_initialization_cohort_at_boundary(&mut prepared, None, &mut [])
            .unwrap());
        let inputs = views(&requests, &ids, &[false, false]);
        let mut owner = pipeline
            .begin_initialization_cohort(&mut prepared, &inputs)
            .unwrap();
        tokio::time::timeout(
            std::time::Duration::from_secs(10),
            std::future::poll_fn(|cx| {
                let progress = pipeline
                    .advance_initialization_cohort(&mut owner, &inputs, cx.waker())
                    .unwrap();
                assert!(!progress.finished && progress.completed.is_empty());
                if let Some(id) = owner
                    .get::<Cohort<CpuDeviceRuntime>>()
                    .unwrap()
                    .preparing_member()
                {
                    assert_eq!(id, ids[1]);
                    return Poll::Ready(());
                }
                if progress.made_progress {
                    cx.waker().wake_by_ref();
                }
                Poll::Pending
            }),
        )
        .await
        .unwrap();
        assert!(pipeline.initialization_cohort_blocks_denoising(&owner));
        assert!(pipeline.runtime().resident_bytes() > 0);
        let inputs = views(
            &requests,
            &ids,
            &[false, cancel == CancelAt::BeforeRetirement],
        );
        let mut result = advance(&mut pipeline, &mut owner, &inputs).await;
        assert_eq!(pipeline.runtime().resident_bytes(), 0);
        assert_eq!(result.completed.len(), 2);
        assert_eq!(result.completed[1].request_id, ids[1]);
        match &mut result.completed[1].outcome {
            ImageInitializationCohortOutcome::Cancelled => {
                assert!(cancel == CancelAt::BeforeRetirement);
            }
            ImageInitializationCohortOutcome::Pending(init) => {
                assert!(cancel != CancelAt::BeforeRetirement);
                assert!(matches!(
                    init.get::<Initialization<CpuDeviceRuntime>>()
                        .unwrap()
                        .state,
                    InitializationState::PreparingDownstream {
                        retry_after_retirement: Some(_),
                        ..
                    }
                ));
                // This CPU fixture cannot compile the downstream recipe. An
                // early failure can retry once after retirement. Cancellation
                // on either side of that transition must suppress the retry.
                let mut retries = 0;
                let terminal = tokio::time::timeout(
                    std::time::Duration::from_secs(10),
                    std::future::poll_fn(|cx| {
                        let retry = matches!(
                            init.get::<Initialization<CpuDeviceRuntime>>()
                                .unwrap()
                                .state,
                            InitializationState::PrepareDownstream { .. }
                        );
                        let cancelled = cancel == CancelAt::OnHandoff
                            || (retry && cancel == CancelAt::BeforeRetry);
                        let progress = pipeline
                            .advance_initialization(
                                init,
                                ImageRequestRef::Generate(&requests[1]),
                                cancelled,
                                cx.waker(),
                            )
                            .unwrap();
                        if cancelled {
                            assert!(matches!(progress, ImageInitializationProgress::Cancelled));
                        }
                        if let ImageInitializationProgress::Pending { made_progress } = progress {
                            if made_progress {
                                if retry {
                                    retries += 1;
                                    assert_eq!(retries, 1);
                                    assert!(matches!(
                                        init.get::<Initialization<CpuDeviceRuntime>>()
                                            .unwrap()
                                            .state,
                                        InitializationState::PreparingDownstream {
                                            retry_after_retirement: None,
                                            ..
                                        }
                                    ));
                                }
                                cx.waker().wake_by_ref();
                            }
                            Poll::Pending
                        } else {
                            Poll::Ready(progress)
                        }
                    }),
                )
                .await
                .expect("metadata handoff did not wake the downstream waiter");
                if cancel == CancelAt::Never {
                    assert_eq!(retries, 1);
                    assert!(matches!(
                        terminal,
                        ImageInitializationProgress::Rejected { .. }
                    ));
                } else {
                    assert_eq!(retries, 0);
                    assert!(matches!(terminal, ImageInitializationProgress::Cancelled));
                }
            }
            _ => panic!("wrong outcome for the closed member"),
        }
        assert!(!pipeline.is_stopped());
        assert_eq!(pipeline.runtime().resident_bytes(), 0);
        assert_eq!(result.completed[0].request_id, ids[0]);
        assert!(matches!(
            result.completed[0].outcome,
            ImageInitializationCohortOutcome::Pending(_)
        ));
        drop((result, owner, prepared));
        pipeline.shutdown().unwrap();
        drop(pipeline);
        assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    }
}

#[tokio::test]
async fn retired_cohort_defers_recipes_and_keeps_cancellation_request_local() {
    let (mut pipeline, _fixture) = pipeline();
    let host = pipeline.host_account().clone();
    let runtime = pipeline.runtime().clone();
    let requests = [
        request(),
        ImageGenerationRequest {
            seed: 43,
            ..request()
        },
    ];
    let (mut prepared, ids) = prepare(&mut pipeline, &requests);
    let original_jobs = {
        let cohort = prepared
            .get_mut::<PreparedCohort<CpuDeviceRuntime>>()
            .unwrap();
        for (index, member) in cohort.members.iter_mut().enumerate() {
            member.correlation = Some(ferrum_types::ImageRequestCorrelation {
                request_id: ids[index],
                client_attempt_id: Some(Uuid::new_v4()),
            });
            member.output_credit = 64 + index;
        }
        cohort
            .members
            .iter()
            .map(|member| (member.job, member.correlation))
            .collect::<Vec<_>>()
    };
    let inputs = views(&requests, &ids, &[false, false]);
    let mut owner = pipeline
        .begin_initialization_cohort(&mut prepared, &inputs)
        .unwrap();
    let result = advance(&mut pipeline, &mut owner, &inputs).await;
    assert_eq!(runtime.resident_bytes(), 0);
    assert!(!pipeline.initialization_cohort_blocks_denoising(&owner));
    let mut pending = result
        .completed
        .into_iter()
        .enumerate()
        .map(|(index, completion)| {
            assert_eq!(completion.request_id, ids[index]);
            let ImageInitializationCohortOutcome::Pending(initialization) = completion.outcome
            else {
                panic!("retirement must not compile the unsupported downstream H3 recipes");
            };
            let state = initialization
                .get::<Initialization<CpuDeviceRuntime>>()
                .unwrap();
            assert!(matches!(
                state.state,
                InitializationState::PrepareDownstream { .. }
            ));
            assert!(state
                .identity
                .matches(ImageRequestRef::Generate(&requests[index])));
            assert!(Arc::ptr_eq(
                &state.pipeline,
                &pipeline.execution.service_preparation_identity
            ));
            assert_eq!((state.job, state.correlation), original_jobs[index]);
            assert_eq!(state.output_credit, 64 + index);
            assert!(!pipeline.initialization_has_auxiliary_owner(&initialization));
            initialization
        })
        .collect::<Vec<_>>();
    let charged = host.usage().unwrap().committed_bytes();
    // Cancel before downstream compilation: this CPU backend would reject a
    // recipe if cancellation incorrectly fell through to preparation.
    assert!(matches!(
        pipeline
            .advance_initialization(
                &mut pending[0],
                ImageRequestRef::Generate(&requests[0]),
                true,
                &futures::task::noop_waker(),
            )
            .unwrap(),
        ImageInitializationProgress::Cancelled
    ));
    assert!(matches!(
        pending[1]
            .get::<Initialization<CpuDeviceRuntime>>()
            .unwrap()
            .state,
        InitializationState::PrepareDownstream { .. }
    ));
    assert_eq!(host.usage().unwrap().committed_bytes(), charged);
    assert_eq!(runtime.resident_bytes(), 0);
    let terminal = futures::future::poll_fn(|cx| {
        match pipeline
            .advance_initialization(
                &mut pending[1],
                ImageRequestRef::Generate(&requests[1]),
                false,
                cx.waker(),
            )
            .unwrap()
        {
            ImageInitializationProgress::Pending { made_progress } => {
                if made_progress {
                    cx.waker().wake_by_ref();
                }
                std::task::Poll::Pending
            }
            terminal => std::task::Poll::Ready(terminal),
        }
    })
    .await;
    assert!(matches!(
        terminal,
        ImageInitializationProgress::Rejected { .. }
    ));
    assert!(!pipeline.is_stopped());
    assert_eq!(runtime.resident_bytes(), 0);
    drop((pending, owner, prepared));
    pipeline.shutdown().unwrap();
    drop(pipeline);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn run_cohort_drives_the_same_deferred_rejection_without_parking() {
    let (mut pipeline, _fixture) = pipeline();
    let host = pipeline.host_account().clone();
    let runtime = pipeline.runtime().clone();
    let requests = [
        request(),
        ImageGenerationRequest {
            seed: 43,
            ..request()
        },
    ];
    let inputs = requests
        .iter()
        .map(ImageRequestRef::Generate)
        .collect::<Vec<_>>();
    let preparations = inputs
        .iter()
        .map(|&input| pipeline.prepare_initialization(input).unwrap())
        .collect();
    let initializations = pipeline
        .prepare_run_initializations(preparations, &inputs)
        .unwrap();
    for (initialization, input) in initializations.into_iter().zip(inputs) {
        let PreparedRunInitialization::Expanded(initialization) = initialization else {
            panic!("compatible run requests must retain their retired cohort handoff");
        };
        assert!(matches!(
            initialization
                .get::<Initialization<CpuDeviceRuntime>>()
                .unwrap()
                .state,
            InitializationState::PrepareDownstream { .. }
        ));
        assert!(matches!(
            pipeline.continue_initialization_blocking(initialization, input),
            Err(ImageBatchError::Rejected(_))
        ));
    }
    assert!(!pipeline.is_stopped());
    assert_eq!(runtime.resident_bytes(), 0);
    pipeline.shutdown().unwrap();
    drop(pipeline);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[tokio::test]
async fn run_reuse_cohort_rejects_invalid_expanded_recipes_before_starting_any_lane() {
    let (mut pipeline, _fixture) =
        pipeline_with_main_vision_reuse(PH3ImageMainVisionReuse::ExactImageWithinCohort);
    let host = pipeline.host_account().clone();
    let runtime = pipeline.runtime().clone();
    let requests = [
        request(),
        ImageGenerationRequest {
            seed: 43,
            ..request()
        },
    ];
    let inputs = requests.each_ref().map(ImageRequestRef::Generate);
    let preparations = inputs
        .iter()
        .map(|&input| pipeline.prepare_initialization(input).unwrap())
        .collect();
    // The CPU fixture cannot compile a downstream image recipe. With reuse
    // enabled, run must reject the whole group before it can start a peer.
    assert!(matches!(
        pipeline.prepare_run_initializations(preparations, &inputs),
        Err(ImageBatchError::Rejected(message))
            if message.contains("expanded prompt cannot prepare image")
    ));
    assert!(!pipeline.is_stopped());
    assert_eq!(runtime.resident_bytes(), 0);
    pipeline.shutdown().unwrap();
    drop(pipeline);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[tokio::test]
async fn explicit_main_vision_reuse_defers_generation_without_a_shared_slot() {
    let (mut pipeline, _fixture) =
        pipeline_with_main_vision_reuse(PH3ImageMainVisionReuse::ExactImageWithinCohort);
    let host = pipeline.host_account().clone();
    let runtime = pipeline.runtime().clone();
    let requests = [
        request(),
        ImageGenerationRequest {
            seed: 43,
            ..request()
        },
    ];
    let (mut prepared, ids) = prepare(&mut pipeline, &requests);
    let inputs = views(&requests, &ids, &[false, false]);
    let mut owner = pipeline
        .begin_initialization_cohort(&mut prepared, &inputs)
        .unwrap();
    let result = advance(&mut pipeline, &mut owner, &inputs).await;
    for (completion, input) in result.completed.into_iter().zip(inputs) {
        let ImageInitializationCohortOutcome::Pending(initialization) = completion.outcome else {
            panic!("a generation cohort must defer downstream validation")
        };
        assert!(matches!(
            initialization
                .get::<Initialization<CpuDeviceRuntime>>()
                .unwrap()
                .state,
            InitializationState::PrepareDownstream {
                main_vision: None,
                ..
            }
        ));
        // The unsupported backend still rejects each recipe when it is driven.
        assert!(matches!(
            pipeline.continue_initialization_blocking(initialization, input.request),
            Err(ImageBatchError::Rejected(_))
        ));
    }
    assert_eq!(runtime.resident_bytes(), 0);
    assert!(!pipeline.is_stopped());
    drop((owner, prepared));
    pipeline.shutdown().unwrap();
    drop(pipeline);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}
