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
    use crate::image_generation::p_h3::{
        tests::{cuda_pipeline, fixture::CompleteFixture},
        PH3ImagePromptExpansionCohortSelection::BeforePrefillWithLateJoin,
    };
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
        .with_prompt_expansion_cohort_selection(BeforePrefillWithLateJoin)?;
    let mut config = cuda_pipeline::config()?;
    config.pipeline.maximum_batch_size = 2;
    config.pipeline.residency = ImageResidencyPolicy::Adaptive;
    config.prompt_expansion_causal = Some(
        CudaDenseF16CausalProfile::new(64 << 20, "unqualified-tiny-h3-visual-causal-modules-v1")
            .map_err(anyhow::Error::msg)?
            .with_visual_prompt_v1(),
    );
    let (mut pipeline, _) = config.create_pipeline_with_receipt(assets)?;
    let host = pipeline.host_account().clone();
    let edits = [
        cuda_pipeline::edit(&host, 42)?,
        cuda_pipeline::edit(&host, 43)?,
    ];
    let [mut first, mut late] = edits.each_ref().map(|edit| {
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
    });
    let ids = [first.request_id, late.request_id];
    assert_ne!(ids[0], ids[1]);
    let views = [0, 1].map(|index| ImageInitializationCohortRequest {
        request_id: ids[index],
        request: ImageRequestRef::Edit(&edits[index]),
        cancelled: false,
    });
    assert!(pipeline.stage_before_cohort_selection(&mut first.preparation));
    assert!(pipeline
        .stage_initialization_candidate(&mut first.preparation, first.resources)
        .unwrap());
    let resident = &pipeline.execution.resident_stages;
    assert!(resident.auxiliary.ready().is_some());
    assert!(resident.producer.evidence().is_some());
    let (mut prepared, additional) = pipeline.prepare_staged_cohort(&mut first, &mut []).unwrap();
    assert_eq!(additional, 0);
    let mut owner = pipeline
        .begin_initialization_cohort(&mut prepared, &views[..1])
        .unwrap();
    assert!(pipeline.accepts_late_member(&owner));

    // A duplicate ID and a fresh ID unrelated to the prepared edit must both
    // leave the real candidate and the owner's original reservation intact.
    for wrong_id in [ids[0], Uuid::new_v4()] {
        late.request_id = wrong_id;
        assert!(!pipeline
            .try_append_late_member(&mut owner, &mut late)
            .unwrap());
        assert!(pipeline.accepts_late_member(&owner));
    }
    late.request_id = ids[1];
    assert!(pipeline
        .try_append_late_member(&mut owner, &mut late)
        .unwrap());
    assert!(!pipeline.accepts_late_member(&owner));

    let result = advance(&mut pipeline, &mut owner, &views).await;
    assert_eq!(result.completed.len(), 2);
    for (completion, id) in result.completed.iter().zip(ids) {
        assert_eq!(completion.request_id, id);
        assert!(matches!(
            completion.outcome,
            ImageInitializationCohortOutcome::Pending(_)
        ));
    }
    drop((result, owner, prepared, first, late, edits));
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
