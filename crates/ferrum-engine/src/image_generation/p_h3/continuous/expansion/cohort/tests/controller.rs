//! Real causal installation through the product cohort interface. CPU covers
//! text-only cohorts. CUDA also exercises the H3 vision and causal union.
use super::*;
use crate::image_generation::p_h3::{
    expansion::{ConfiguredTextExpansion, MergedExpansionFixture},
    PH3ImagePipelineOptions,
};
use crate::image_generation::{
    service::ImagePreparationResources, ImagePipelineConfig, ImageResidencyPolicy,
};
use ferrum_kernels::backend::cpu::{
    vnext_ops::CpuVNextComposition, vnext_runtime::CpuDeviceRuntime,
};
use std::task::Poll;

mod deferred;
mod residency;

type Pipeline = PH3ImagePipeline<CpuDeviceRuntime>;
fn pipeline() -> (Pipeline, MergedExpansionFixture) {
    pipeline_with_main_vision_reuse(Default::default())
}
fn pipeline_with_main_vision_reuse(
    reuse: crate::image_generation::p_h3::PH3ImageMainVisionReuse,
) -> (Pipeline, MergedExpansionFixture) {
    pipeline_with_policies(reuse, Default::default(), Default::default())
}
fn pipeline_with_policies(
    reuse: crate::image_generation::p_h3::PH3ImageMainVisionReuse,
    residency: ImageResidencyPolicy,
    expansion_residency: PH3ImagePromptExpansionWeightResidency,
) -> (Pipeline, MergedExpansionFixture) {
    pipeline_with_preparation(reuse, residency, expansion_residency, Default::default())
}
fn pipeline_with_preparation(
    reuse: crate::image_generation::p_h3::PH3ImageMainVisionReuse,
    residency: ImageResidencyPolicy,
    expansion_residency: PH3ImagePromptExpansionWeightResidency,
    preparation: crate::image_generation::p_h3::PH3ImagePromptExpansionDownstreamPreparation,
) -> (Pipeline, MergedExpansionFixture) {
    let mut fixture = MergedExpansionFixture::new();
    let complete = crate::image_generation::p_h3::tests::fixture::CompleteFixture::new().unwrap();
    let mut assets = complete.assets().unwrap();
    assets.main_vision_reuse = reuse;
    let mut engine = ferrum_types::EngineConfig::default();
    engine.backend.device = ferrum_types::Device::CPU;
    assets.expansion = Some(ConfiguredTextExpansion {
        assets: fixture.expansion,
        options: MergedExpansionFixture::native_options(engine),
    });
    let assets = assets
        .with_prompt_expansion_downstream_preparation(preparation)
        .unwrap()
        .with_prompt_expansion_weight_residency(expansion_residency)
        .unwrap();
    fixture.expansion = assets.expansion.as_ref().unwrap().assets.clone();
    let (runtime, registry, materializers, _, catalog) = CpuVNextComposition::create(
        DeviceId::new("fixture.h3.product.cohort.cpu").unwrap(),
        16 << 20,
    )
    .unwrap()
    .into_parts()
    .unwrap();
    let host = HostMemoryAccount::with_allocation_alignment(
        HostMemoryLimits::new(
            4 << 20,
            HostMemoryClassLimits {
                input_preprocess_bytes: 1 << 20,
                output_bytes: 1 << 20,
                transfer_staging_bytes: 1 << 20,
                weight_backing_bytes: 1 << 20,
            },
        )
        .unwrap(),
        16,
    )
    .unwrap();
    let config = ImagePipelineConfig {
        device_capacity_bytes: 16 << 20,
        maximum_user_tokens: 512,
        maximum_width: 32,
        maximum_height: 32,
        maximum_batch_size: 2,
        weight_arena_target_bytes: None,
        decoder_batch_policy: Default::default(),
        edit_prefix_policy: Default::default(),
        plan_cache: Default::default(),
        residency,
        dynamic_residency: Default::default(),
        static_initialization: StaticInitializationPolicy::new(64 << 10, 8).unwrap(),
        executor: Default::default(),
    };
    let options = PH3ImagePipelineOptions::comfy_f32(
        NumericalProfileId::new("fixture.h3.product.noise").unwrap(),
        16,
    )
    .unwrap();
    (
        Pipeline::new(
            runtime,
            host,
            registry,
            catalog,
            materializers,
            assets,
            config,
            options,
        )
        .unwrap(),
        fixture,
    )
}
fn prepare(
    pipeline: &mut Pipeline,
    requests: &[ImageGenerationRequest],
) -> (ImageBatchPreparation, Vec<Uuid>) {
    let ids = (0..requests.len())
        .map(|_| Uuid::new_v4())
        .collect::<Vec<_>>();
    let members = requests
        .iter()
        .zip(&ids)
        .map(|(request, &request_id)| ImageInitializationCohortMember {
            request_id,
            preparation: pipeline
                .prepare_initialization(ImageRequestRef::Generate(request))
                .unwrap(),
            resources: ImagePreparationResources::default(),
        })
        .collect();
    let mut prepared = pipeline.prepare_initialization_cohort(members).unwrap();
    assert!(pipeline
        .try_admit_initialization_cohort_at_boundary(&mut prepared, None, &mut [])
        .unwrap());
    (prepared, ids)
}
fn views<'a>(
    requests: &'a [ImageGenerationRequest],
    ids: &[Uuid],
    cancelled: &[bool],
) -> Vec<ImageInitializationCohortRequest<'a>> {
    requests
        .iter()
        .zip(ids)
        .zip(cancelled)
        .map(
            |((request, &request_id), &cancelled)| ImageInitializationCohortRequest {
                request_id,
                request: ImageRequestRef::Generate(request),
                cancelled,
            },
        )
        .collect()
}
async fn advance<R: DeviceRuntime>(
    pipeline: &mut PH3ImagePipeline<R>,
    owner: &mut ImageRequestInitialization,
    requests: &[ImageInitializationCohortRequest<'_>],
) -> ImageInitializationCohortProgress {
    tokio::time::timeout(
        std::time::Duration::from_secs(10),
        std::future::poll_fn(|cx| {
            let result = pipeline
                .advance_initialization_cohort(owner, requests, cx.waker())
                .unwrap();
            if result.finished {
                Poll::Ready(result)
            } else {
                assert!(result.completed.is_empty());
                if result.made_progress {
                    cx.waker().wake_by_ref();
                }
                Poll::Pending
            }
        }),
    )
    .await
    .expect("actual native retirement must wake its original waiter")
}

#[cfg(feature = "cuda")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires CUDA visual and causal operators, pinned native set and explicit cuDNN9 paths"]
async fn cuda_visual_late_join_retries_same_edit_after_wrong_id() -> anyhow::Result<()> {
    use crate::image_generation::p_h3::PH3ImagePromptExpansionCohortSelection::BeforePrefillWithLateJoin;
    cuda_visual_extend(BeforePrefillWithLateJoin, 1, 2, CancelAt::Never).await
}

#[cfg(feature = "cuda")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires CUDA visual and causal operators, pinned native set and explicit cuDNN9 paths"]
async fn cuda_visual_late_join_grows_a_staged_pair_twice() -> anyhow::Result<()> {
    use crate::image_generation::p_h3::PH3ImagePromptExpansionCohortSelection::BeforePrefillWithMultiJoin;
    cuda_visual_extend(BeforePrefillWithMultiJoin, 2, 4, CancelAt::Never).await
}

#[cfg(feature = "cuda")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires CUDA visual and causal operators, pinned native set and explicit cuDNN9 paths"]
async fn cuda_visual_late_join_shorter_edit_before_install_preserves_survivors(
) -> anyhow::Result<()> {
    use crate::image_generation::p_h3::PH3ImagePromptExpansionCohortSelection::BeforePrefillWithShortJoin;
    for cancel in [
        CancelAt::Never,
        CancelAt::AfterAppend(0),
        CancelAt::AfterAppend(1),
        CancelAt::AfterAppend(2),
        CancelAt::AllAfterAppend,
    ] {
        cuda_visual_extend(BeforePrefillWithShortJoin, 2, 3, cancel).await?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CancelAt {
    Never,
    BeforeBegin(usize),
    BeforeVisual(usize),
    WithFreeSeat(usize),
    AfterAppend(usize),
    AllAfterAppend,
    OnHandoff(usize),
}

#[cfg(feature = "cuda")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires CUDA visual and causal operators, pinned native set and explicit cuDNN9 paths"]
async fn cuda_visual_late_join_cancel_releases_plan_with_one_free_seat() -> anyhow::Result<()> {
    use crate::image_generation::p_h3::PH3ImagePromptExpansionCohortSelection::BeforePrefillWithMultiJoin;
    for index in [0, 2] {
        cuda_visual_extend(
            BeforePrefillWithMultiJoin,
            2,
            4,
            CancelAt::WithFreeSeat(index),
        )
        .await?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires CUDA visual and causal operators, pinned native set and explicit cuDNN9 paths"]
async fn cuda_visual_late_join_cancellation_preserves_other_edits() -> anyhow::Result<()> {
    use crate::image_generation::p_h3::PH3ImagePromptExpansionCohortSelection::BeforePrefillWithMultiJoin;
    // Exercise both original edits, an appended edit that has already made
    // progress and the newest edit before the cohort advances again.
    for index in 0..4 {
        for cancel in [CancelAt::AfterAppend(index), CancelAt::OnHandoff(index)] {
            cuda_visual_extend(BeforePrefillWithMultiJoin, 2, 4, cancel).await?;
        }
    }
    cuda_visual_extend(BeforePrefillWithMultiJoin, 2, 4, CancelAt::AllAfterAppend).await
}

#[cfg(feature = "cuda")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires CUDA visual and causal operators, pinned native set and explicit cuDNN9 paths"]
async fn cuda_visual_late_join_retire_unstarted_original_without_renumbering_survivors(
) -> anyhow::Result<()> {
    use crate::image_generation::p_h3::PH3ImagePromptExpansionCohortSelection::BeforePrefillWithMultiJoin;
    for index in [1, 3] {
        cuda_visual_extend(
            BeforePrefillWithMultiJoin,
            4,
            4,
            CancelAt::BeforeBegin(index),
        )
        .await?;
        cuda_visual_extend(
            BeforePrefillWithMultiJoin,
            4,
            4,
            CancelAt::BeforeVisual(index),
        )
        .await?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
async fn cuda_visual_extend(
    selection: crate::image_generation::p_h3::PH3ImagePromptExpansionCohortSelection,
    initial: usize,
    capacity: usize,
    cancel: CancelAt,
) -> anyhow::Result<()> {
    use crate::image_generation::p_h3::tests::{cuda_pipeline, fixture::CompleteFixture};
    use crate::image_generation::p_h3::PH3ImagePromptExpansionCohortSelection::BeforePrefillWithShortJoin;
    use crate::image_generation::p_h3::PH3ImagePromptExpansionDownstreamPreparation::AfterMember;
    use crate::image_generation::service::ImageDenoisingGenerator;
    use ferrum_kernels::backend::cuda::vnext_runtime::CudaDeviceRuntime;
    use ferrum_kernels::backend::cuda::CudaDenseF16CausalProfile;
    use ferrum_types::{Device, EngineConfig, ImageRequestCorrelation};

    let fixture = CompleteFixture::new()?;
    let expansion = MergedExpansionFixture::new();
    let mut engine = EngineConfig::default();
    engine.backend.device = Device::CUDA(0);
    engine.runtime.max_model_len = Some(64);
    let assets = fixture
        .assets_with_cuda_prompt_expansion(
            &expansion,
            MergedExpansionFixture::native_options(engine),
        )?
        .with_prompt_expansion_weight_residency(PH3ImagePromptExpansionWeightResidency::Adaptive)?
        .with_prompt_expansion_cohort_selection(selection)?;
    let assets = if cancel == CancelAt::Never {
        assets
    } else {
        assets.with_prompt_expansion_downstream_preparation(AfterMember)?
    };
    let mut config = cuda_pipeline::config()?;
    config.pipeline.maximum_batch_size = capacity;
    config.pipeline.residency = ImageResidencyPolicy::Adaptive;
    if matches!(cancel, CancelAt::WithFreeSeat(_)) {
        // The default LastPerStage policy does not measure encoded metadata.
        // Exercise the bounded policy so this case also checks the refund.
        config.pipeline.plan_cache = crate::image_generation::ImagePlanCachePolicy::MultiShape {
            maximum_entries_per_stage: 4,
            maximum_encoded_metadata_bytes: 64 << 20,
        };
    }
    config.prompt_expansion_causal = Some(
        CudaDenseF16CausalProfile::new(64 << 20, "unqualified-tiny-h3-visual-causal-modules-v1")
            .map_err(anyhow::Error::msg)?
            .with_visual_prompt_v1(),
    );
    let (mut pipeline, _) = config.create_pipeline_with_receipt(assets)?;
    let host = pipeline.host_account().clone();
    let short_join = selection == BeforePrefillWithShortJoin;
    let count = capacity - usize::from(matches!(cancel, CancelAt::WithFreeSeat(_)));
    let edits = (0..count)
        .map(|index| {
            let mut edit = cuda_pipeline::edit(&host, 42 + index as u64)?;
            if short_join && index < initial {
                // Another real picture adds vision tokens even with the tiny
                // fixture's word-level tokenizer.
                edit.references
                    .push(cuda_pipeline::edit(&host, 72 + index as u64)?.image);
            }
            Ok(edit)
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let mut members = edits
        .iter()
        // Give the same-length probe its own identity and preparation.
        .chain(short_join.then_some(&edits[0]))
        .map(|edit| {
            let correlation = ImageRequestCorrelation::new(None);
            let mut preparation = pipeline
                .prepare_initialization(ImageRequestRef::Edit(edit))
                .unwrap();
            pipeline.bind_initialization_correlation(&mut preparation, correlation);
            ImageInitializationCohortMember {
                request_id: correlation.request_id,
                preparation,
                resources: ImagePreparationResources::default(),
            }
        })
        .collect::<Vec<_>>();
    let mut equal = short_join.then(|| {
        let mut probe = members.pop().unwrap();
        let waves = |member: &mut ImageInitializationCohortMember| {
            cohort_preparation::<CudaDeviceRuntime>(&mut member.preparation)
                .unwrap()
                .unwrap()
                .prepared
                .prefill_waves()
                .unwrap()
        };
        let same = waves(&mut probe);
        let shorter = waves(&mut members[initial]);
        assert!(shorter < same);
        for original in &mut members[..initial] {
            assert_eq!(waves(original), same);
        }
        probe
    });
    let ids = members.iter().map(|m| m.request_id).collect::<Vec<_>>();
    let mut first = members.remove(0);
    let (prefix, arrivals) = members.split_at_mut(initial - 1);
    let mut views = edits
        .iter()
        .enumerate()
        .map(|(index, edit)| ImageInitializationCohortRequest {
            request_id: ids[index],
            request: ImageRequestRef::Edit(edit),
            cancelled: false,
        })
        .collect::<Vec<_>>();
    assert!(pipeline.stage_before_cohort_selection(&mut first.preparation));
    assert!(pipeline
        .stage_initialization_candidate(&mut first.preparation, first.resources)
        .unwrap());
    let resident = &pipeline.execution.resident_stages;
    assert!(resident.auxiliary.ready().is_some());
    assert!(resident.producer.evidence().is_some());
    let original_slot = pipeline.expansion_preflight.clone();
    let (mut prepared, additional) = pipeline.prepare_staged_cohort(&mut first, prefix).unwrap();
    assert_eq!(additional, initial - 1);
    assert!(pipeline.expansion_preflight.upgrade().is_none());
    if short_join {
        let staged = prepared
            .get_mut::<PreparedCohort<CudaDeviceRuntime>>()
            .unwrap();
        assert!(matches!(
            staged.requirements.late,
            Some(LatePlan::BeforeInstall)
        ));
    }
    if let CancelAt::BeforeBegin(index) = cancel {
        views[index].cancelled = true;
    }
    let mut owner = pipeline
        .begin_initialization_cohort(&mut prepared, &views[..initial])
        .unwrap();
    if short_join {
        assert!(owner.get::<Cohort<CudaDeviceRuntime>>().unwrap().stage == CohortPhase::Visuals);
        assert!(!pipeline.accepts_late_member(&owner));
    }
    for (offset, late) in arrivals.iter_mut().enumerate() {
        let width = initial + offset;
        // Finish outstanding visual producers and advance the previously
        // appended sequence before attempting the next extension.
        if width > 1 {
            tokio::time::timeout(
                std::time::Duration::from_secs(30),
                std::future::poll_fn(|cx| {
                    let progress = pipeline
                        .advance_initialization_cohort(&mut owner, &views[..width], cx.waker())
                        .unwrap();
                    assert!(!progress.finished && progress.completed.is_empty());
                    if pipeline.accepts_late_member(&owner) {
                        return Poll::Ready(());
                    }
                    if progress.made_progress {
                        cx.waker().wake_by_ref();
                    }
                    Poll::Pending
                }),
            )
            .await?;
        }
        assert!(pipeline.accepts_late_member(&owner));
        if !short_join && cancel == CancelAt::Never {
            // Repeat the actual worker order: the candidate is prepared only
            // after the native owner has opened its reserved FIFO seat.
            let correlation = cohort_preparation::<CudaDeviceRuntime>(&mut late.preparation)
                .unwrap()
                .unwrap()
                .correlation
                .unwrap();
            let mut preparation = pipeline
                .prepare_late_image_request(&owner, ImageRequestRef::Edit(&edits[width]))
                .unwrap();
            let candidate = cohort_preparation::<CudaDeviceRuntime>(&mut preparation)
                .unwrap()
                .unwrap();
            assert_eq!(
                original_slot.strong_count(),
                1,
                "owner lost at width {width}"
            );
            assert!(
                candidate.reused_preflight && candidate.preflight.is_none(),
                "late candidate missed the owner's plan at width {width}"
            );
            pipeline.bind_initialization_correlation(&mut preparation, correlation);
            late.preparation = preparation;
        }
        if let Some(mut probe) = equal.take() {
            assert!(
                owner.get::<Cohort<CudaDeviceRuntime>>().unwrap().stage == CohortPhase::Install
            );
            assert!(!pipeline
                .try_append_late_member(&mut owner, &mut probe)
                .unwrap());
            assert!(
                cohort_preparation::<CudaDeviceRuntime>(&mut probe.preparation)
                    .unwrap()
                    .is_some()
            );
            assert!(pipeline.accepts_late_member(&owner));
        }
        // A duplicate ID and a fresh ID unrelated to the prepared edit must
        // both preserve the original reservation and the real candidate.
        for wrong_id in [ids[width - 1], Uuid::new_v4()] {
            late.request_id = wrong_id;
            assert!(!pipeline.try_append_late_member(&mut owner, late).unwrap());
            assert!(pipeline.accepts_late_member(&owner));
        }
        late.request_id = ids[width];
        if cancel == CancelAt::Never {
            // Withdraw after planning or visual preparation. A retry must
            // still own the same slot, edit and output lease.
            let preparing = std::cell::Cell::new(false);
            assert!(!pipeline
                .try_append_late_member_if_current(&mut owner, late, &|| preparing.replace(true),)
                .unwrap());
            assert!(pipeline.accepts_late_member(&owner));
            if short_join {
                // Trigger withdrawal on the actual scope exchange, irrespective
                // of how many times the implementation probes cancellation.
                let prior = owner
                    .get::<Cohort<CudaDeviceRuntime>>()
                    .unwrap()
                    .visual_account();
                let exchanged = || {
                    matches!(
                        prior.reserve(HostMemoryClass::InputPreprocess, 1),
                        Err(ferrum_runtime::HostMemoryError::ScopeClosed)
                    )
                };
                assert!(!exchanged());
                assert!(!pipeline
                    .try_append_late_member_if_current(&mut owner, late, &exchanged)
                    .unwrap());
                assert!(exchanged());
                assert!(pipeline.accepts_late_member(&owner));
                let prefix = owner.get::<Cohort<CudaDeviceRuntime>>().unwrap();
                assert_eq!(prefix.members.len(), initial);
                assert!(prefix.stage == CohortPhase::Install);
                assert!(
                    cohort_preparation::<CudaDeviceRuntime>(&mut late.preparation)
                        .unwrap()
                        .is_some()
                );
            }
        }
        assert!(pipeline.try_append_late_member(&mut owner, late).unwrap());
        if short_join {
            let cohort = owner.get::<Cohort<CudaDeviceRuntime>>().unwrap();
            assert!(cohort.stage == CohortPhase::Visuals);
            assert_eq!(cohort.members.len(), width + 1);
        }
    }
    if let CancelAt::WithFreeSeat(index) = cancel {
        // Cancel either the leader or the newly admitted peer while the
        // owner still has a real reservation for another arrival.
        assert!(pipeline.accepts_late_member(&owner));
        assert_eq!(original_slot.strong_count(), 1);
        assert!(pipeline.execution.plan_cache.active_preflight_bytes() > 0);
        views[index].cancelled = true;
        let progress = pipeline
            .advance_initialization_cohort(&mut owner, &views, std::task::Waker::noop())
            .unwrap();
        assert!(!progress.finished && progress.completed.is_empty());
        assert_eq!(pipeline.execution.plan_cache.active_preflight_bytes(), 0);
    }
    assert!(!pipeline.accepts_late_member(&owner));
    assert!(original_slot.upgrade().is_none());

    match cancel {
        CancelAt::BeforeBegin(index) | CancelAt::BeforeVisual(index) => {
            assert!(arrivals.is_empty());
            assert!(!pipeline.try_retire_unstarted_member(&mut owner, ids[0]));
            assert!(!pipeline.try_retire_unstarted_member(&mut owner, Uuid::new_v4()));
            assert!(pipeline.try_retire_unstarted_member(&mut owner, ids[index]));
            assert!(!pipeline.try_retire_unstarted_member(&mut owner, ids[index]));
            views.remove(index);
        }
        CancelAt::AfterAppend(index) => views[index].cancelled = true,
        CancelAt::AllAfterAppend => views.iter_mut().for_each(|view| view.cancelled = true),
        CancelAt::OnHandoff(_) | CancelAt::WithFreeSeat(_) | CancelAt::Never => {}
    }
    let mut result = advance(&mut pipeline, &mut owner, &views).await;
    assert_eq!(result.completed.len(), views.len());
    if let CancelAt::OnHandoff(index) = cancel {
        let ImageInitializationCohortOutcome::Pending(init) = &mut result.completed[index].outcome
        else {
            panic!("missing handoff for edit {index}");
        };
        assert!(matches!(
            pipeline
                .advance_initialization(init, views[index].request, true, std::task::Waker::noop())
                .unwrap(),
            ImageInitializationProgress::Cancelled
        ));
    }
    for (index, (completion, view)) in result.completed.iter().zip(&views).enumerate() {
        assert_eq!(completion.request_id, view.request_id, "{cancel:?}");
        if view.cancelled {
            assert!(
                matches!(
                    completion.outcome,
                    ImageInitializationCohortOutcome::Cancelled
                ),
                "{cancel:?}"
            );
            continue;
        }
        let ImageInitializationCohortOutcome::Pending(init) = &completion.outcome else {
            panic!("lost edit {index} during {cancel:?}");
        };
        assert!(!pipeline.initialization_has_auxiliary_owner(init));
        let state = init.get::<Initialization<CudaDeviceRuntime>>().unwrap();
        assert!(state.identity.matches(view.request), "{cancel:?}");
        assert_eq!(
            matches!(state.state, InitializationState::Done),
            cancel == CancelAt::OnHandoff(index),
            "{cancel:?}"
        );
    }
    assert!(!pipeline.execution.stopped);
    drop((result, owner, prepared, first, members, edits));
    pipeline.shutdown().unwrap();
    drop(pipeline);
    assert_eq!(host.usage()?.committed_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn product_cohort_cancelled_members_keep_original_ids_and_zero_one_many_native_survivors() {
    for cancelled in [[true, true], [true, false], [false, true], [false, false]] {
        let (mut pipeline, _fixture) = pipeline();
        let host = pipeline.host_account().clone();
        let runtime = pipeline.runtime().clone();
        let requests = [
            request(),
            ImageGenerationRequest {
                seed: 43,
                prompt: "dog".into(),
                ..request()
            },
        ];
        let (mut prepared, ids) = prepare(&mut pipeline, &requests);
        let views = views(&requests, &ids, &cancelled);
        let mut owner = pipeline
            .begin_initialization_cohort(&mut prepared, &views)
            .unwrap();
        if cancelled.iter().all(|c| *c) {
            assert_eq!(runtime.peak_resident_bytes(), 0);
        } else {
            assert!(runtime.resident_bytes() > 0);
        }
        let result = advance(&mut pipeline, &mut owner, &views).await;
        assert!(result.made_progress && result.finished);
        assert_eq!(result.completed.len(), 2);
        for (index, completion) in result.completed.iter().enumerate() {
            assert_eq!(completion.request_id, ids[index]);
            if cancelled[index] {
                assert!(matches!(
                    completion.outcome,
                    ImageInitializationCohortOutcome::Cancelled
                ));
            } else {
                assert!(matches!(
                    completion.outcome,
                    ImageInitializationCohortOutcome::Pending(_)
                ));
            }
        }
        assert!(!pipeline.initialization_cohort_blocks_denoising(&owner));
        assert_eq!(runtime.resident_bytes(), 0);
        assert!(!pipeline.is_stopped());
        drop((result, owner, prepared));
        pipeline.shutdown().unwrap();
        drop(pipeline);
        assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    }
}
#[tokio::test]
async fn product_cohort_live_identity_failure_returns_original_native_and_host_custody() {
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
    let views = views(&requests, &ids, &[false, false]);
    let mut owner = pipeline
        .begin_initialization_cohort(&mut prepared, &views)
        .unwrap();
    assert!(runtime.resident_bytes() > 0);
    let charged = host.usage().unwrap().committed_bytes();
    assert!(charged > 0);
    let mut changed = requests.clone();
    changed[1].seed += 1;
    let changed = views_for_changed(&changed, &ids);
    let error = pipeline
        .advance_initialization_cohort(&mut owner, &changed, &futures::task::noop_waker())
        .err()
        .expect("changed ingress after installation must retain original owner");
    assert!(matches!(error, ImageBatchError::Fatal(_)));
    assert!(pipeline.is_stopped());
    drop((owner, prepared));
    assert!(
        runtime.resident_bytes() > 0,
        "returned error owns original live installation"
    );
    assert_eq!(host.usage().unwrap().committed_bytes(), charged);
    let ImageBatchError::Fatal(original) = &error else {
        unreachable!("fatal custody checked above")
    };
    let cleanup = original
        .downcast_ref::<CohortFailure<CpuDeviceRuntime>>()
        .expect("original typed cohort failure")
        .cleanup()
        .expect("installed native cohort has its original close observer");

    // Hold a real Host scope on that same retirement channel. Its destructor
    // starts only after native close, so device zero cannot certify Host refund.
    struct RetainedHost {
        entered: Option<tokio::sync::oneshot::Sender<()>>,
        release: std::sync::mpsc::Receiver<()>,
        _scope: ferrum_runtime::HostMemoryScope,
    }
    impl Drop for RetainedHost {
        fn drop(&mut self) {
            let _ = self.entered.take().unwrap().send(());
            let _ = self.release.recv();
        }
    }
    let (entered, retiring) = tokio::sync::oneshot::channel();
    let (release, released) = std::sync::mpsc::channel::<()>();
    cleanup.retain_until_retired(RetainedHost {
        entered: Some(entered),
        release: released,
        _scope: host
            .reserve_scope(&[(HostMemoryClass::Output, 16)])
            .unwrap(),
    });
    drop(error);
    let retired = tokio::time::timeout(std::time::Duration::from_secs(10), async {
        retiring.await.expect("original retention release started");
        assert_eq!(runtime.resident_bytes(), 0);
        assert_ne!(cleanup.snapshot().phase(), ExecutorShutdownPhase::Retired);
        assert!(host.usage().unwrap().committed_bytes() > 0);
        // Disconnect also releases the destructor if this test unwinds.
        drop(release);
        cleanup.wait().await
    })
    .await
    .expect("original native and Host cleanup reaches its retirement boundary");
    assert_eq!(retired.phase(), ExecutorShutdownPhase::Retired);
    retired.result().unwrap();
    assert_eq!(runtime.resident_bytes(), 0);
    pipeline.shutdown().unwrap();
    drop(pipeline);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}
fn views_for_changed<'a>(
    requests: &'a [ImageGenerationRequest],
    ids: &[Uuid],
) -> Vec<ImageInitializationCohortRequest<'a>> {
    views(requests, ids, &[false, false])
}

#[tokio::test]
async fn expansion_kernel_timing_pipeline_flag_reaches_actual_b2_summary() {
    use crate::image_generation::p_h3::PH3ImagePromptExpansionDiagnosticPolicy;
    use ferrum_runtime::DeviceTimingMode;

    for mode in [DeviceTimingMode::Off, DeviceTimingMode::Kernel] {
        let (pipeline, _fixture) = pipeline();
        let mut pipeline = pipeline.with_device_timing_mode(mode).unwrap();
        let host = pipeline.host_account().clone();
        let runtime = pipeline.runtime().clone();
        let trace = pipeline
            .enable_continuous_trace(
                ImageContinuousTraceLimits {
                    maximum_bytes: 512 << 10,
                },
                &serde_json::json!({"device_timing":mode}),
            )
            .unwrap();
        pipeline
            .set_prompt_expansion_diagnostics(PH3ImagePromptExpansionDiagnosticPolicy::Summary)
            .unwrap();
        let requests = [
            request(),
            ImageGenerationRequest {
                prompt: "dog".into(),
                ..request()
            },
        ];
        let (mut prepared, ids) = prepare(&mut pipeline, &requests);
        let views = views(&requests, &ids, &[false, false]);
        let mut owner = pipeline
            .begin_initialization_cohort(&mut prepared, &views)
            .unwrap();
        let result = advance(&mut pipeline, &mut owner, &views).await;
        assert!(result.finished);
        assert_eq!(runtime.resident_bytes(), 0);
        let records = trace_records(&trace);
        let observed = records
            .iter()
            .map(|record| &record["event"])
            .filter(|event| event["kind"] == "prompt_expansion_observed")
            .collect::<Vec<_>>();
        assert_eq!(observed.len(), 2);
        assert_eq!(
            observed[0]["shared_owner"]["id"],
            observed[1]["shared_owner"]["id"]
        );
        for event in observed {
            assert_eq!(event["outcome"], "expanded");
            assert_eq!(event["token_history"]["protocol_eos_observed"], true);
            let timing = &event["executor_metrics"]["wave_timing_by_phase"]["decode"];
            let samples = timing["host_encode_submit_breakdown"]["provider_encode_submit"]
                ["samples"]
                .as_u64()
                .unwrap();
            assert_eq!(samples > 0, mode == DeviceTimingMode::Kernel);
        }
        assert!(!pipeline.is_stopped());
        drop((result, owner, prepared));
        pipeline.shutdown().unwrap();
        drop((pipeline, trace));
        assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    }
}
