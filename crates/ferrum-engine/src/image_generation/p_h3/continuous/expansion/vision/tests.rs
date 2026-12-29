//! Real Reference visual producer and original Host grants. No CUDA or
//! full-model numerical claim is made by these diagnostic boundary tests.
use super::*;
use crate::image_generation::continuous_trace::{
    ImageContinuousTraceHandle, ImageContinuousTraceLimits,
};
use crate::image_generation::p_h3::{
    expansion::MergedExpansionFixture, tests::fixture::CompleteFixture, PH3ImagePipelineOptions,
};
use crate::image_generation::{ImageGenerationRequest, ImagePipelineConfig};
use ferrum_kernels::backend::reference::{
    reference_vnext_operation_registry, ReferenceDeviceRuntime, ReferenceDeviceRuntimeSnapshot,
    ReferenceVNextComposition,
};
use ferrum_output::png::{write_rgba8_png, PngDimensions, PngLimits};
use serde_json::{json, Value};

pub(in crate::image_generation::p_h3::continuous::expansion) fn pipeline(
) -> PH3ImagePipeline<ReferenceDeviceRuntime> {
    let composition = ReferenceVNextComposition::create_with_capacity(
        DeviceId::new("device.reference.visual.phase").unwrap(),
        32 << 20,
    )
    .unwrap();
    let runtime = composition.runtime().clone();
    let host = HostMemoryAccount::with_allocation_alignment(
        HostMemoryLimits::new(
            32 << 20,
            HostMemoryClassLimits {
                input_preprocess_bytes: 16 << 20,
                output_bytes: 4 << 20,
                transfer_staging_bytes: 4 << 20,
                weight_backing_bytes: 8 << 20,
            },
        )
        .unwrap(),
        64,
    )
    .unwrap();
    PH3ImagePipeline::new(
        runtime.clone(),
        host,
        reference_vnext_operation_registry(&runtime).unwrap(),
        composition.catalog().clone(),
        WeightMaterializerRegistry::identity_only().unwrap(),
        CompleteFixture::new().unwrap().assets().unwrap(),
        ImagePipelineConfig {
            device_capacity_bytes: 32 << 20,
            maximum_user_tokens: 512,
            maximum_width: 32,
            maximum_height: 32,
            maximum_batch_size: 2,
            weight_arena_target_bytes: None,
            decoder_batch_policy: Default::default(),
            edit_prefix_policy: Default::default(),
            plan_cache: Default::default(),
            residency: Default::default(),
            dynamic_residency: Default::default(),
            static_initialization: StaticInitializationPolicy::new(1 << 16, 16).unwrap(),
            executor: Default::default(),
        },
        PH3ImagePipelineOptions::comfy_f32(
            NumericalProfileId::new("fixture.visual.phase.noise").unwrap(),
            16,
        )
        .unwrap(),
    )
    .unwrap()
}

fn events(handle: &ImageContinuousTraceHandle) -> Vec<Value> {
    let mut bytes = Vec::new();
    let status = handle.write_jsonl(&mut bytes).unwrap();
    assert!(!status.truncated && status.dropped == 0);
    bytes
        .split(|&byte| byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_slice::<Value>(line).unwrap())
        .filter(|record| record["event"]["kind"] != "header" && record.get("event").is_some())
        .collect()
}

#[test]
fn prompt_expansion_vision_phase_covers_actual_binding_and_original_grant_retirement() {
    // Compare real submissions/allocations with diagnostics disabled, enabled,
    // and enabled without an original service correlation (direct run).
    let mut baseline = None;
    for (tracing, correlated) in [(false, true), (true, true), (true, false)] {
        let (counts, captured) = exercise(tracing, correlated, false, false);
        if let Some(baseline) = baseline {
            assert_eq!(counts, baseline, "tracing must not submit additional work");
        } else {
            baseline = Some(counts);
        }
        assert_eq!(captured, tracing && correlated);
    }
}

#[test]
fn prompt_expansion_vision_rejections_finish_failed_and_return_the_same_scope() {
    for after_native in [false, true] {
        exercise(true, true, true, after_native);
    }
}

#[test]
fn two_actual_visual_producers_bind_both_picture_inputs_before_causal_installation() {
    for dimensions in [(2, 3), (3, 2)] {
        let (baseline, expected) = bind_both_inputs(dimensions, ImagePlanCachePolicy::Disabled);
        let (candidate, outputs) = bind_both_inputs(dimensions, Default::default());
        assert_eq!(
            outputs, expected,
            "both ordered picture features must match"
        );
        assert!(baseline.dense_linear_launches > 0);
        assert_eq!(
            candidate.dense_linear_launches,
            baseline.dense_linear_launches
        );
        assert_eq!(candidate.readback_bytes, baseline.readback_bytes);
        if dimensions == (3, 2) {
            assert!(candidate.uploaded_bytes < baseline.uploaded_bytes);
            assert!(candidate.allocations < baseline.allocations);
        } else {
            assert_eq!(candidate.uploaded_bytes, baseline.uploaded_bytes);
        }
    }
}

fn bind_both_inputs(
    (w, h): (u64, u64),
    plan_cache: ImagePlanCachePolicy,
) -> (ReferenceDeviceRuntimeSnapshot, Vec<Vec<u8>>) {
    let fixture = MergedExpansionFixture::new();
    let mut pipeline = pipeline();
    pipeline.execution.config.plan_cache = plan_cache;
    let host = pipeline.host_account().clone();
    let runtime = pipeline.runtime().clone();
    let images =
        [(3, 2, [37, 91, 203, 255]), (w, h, [217, 42, 13, 255])].map(|(width, height, pixel)| {
            let mut png = Vec::new();
            write_rgba8_png(
                &mut png,
                PngDimensions::new(width, height).unwrap(),
                PngLimits::default(),
                |writer| writer.write_all(&pixel.repeat((width * height) as usize)),
            )
            .unwrap();
            let mut bytes = host
                .allocate_zeroed(HostMemoryClass::InputPreprocess, png.len())
                .unwrap();
            bytes.as_mut().copy_from_slice(&png);
            bytes.freeze()
        });
    let request = ImageEditRequest {
        generation: ImageGenerationRequest {
            prompt: "cat".into(),
            width: 32,
            height: 32,
            seed: 42,
            n: 1,
        },
        image: images[0].clone(),
        references: vec![images[1].clone()],
    };
    let visual = PreparedVisual::prepare(
        &fixture.expansion,
        &pipeline.expansion_composition(),
        &mut pipeline,
        &request,
    )
    .unwrap();
    assert_eq!(
        Arc::ptr_eq(&visual.producer, &visual.additional[0].producer),
        plan_cache != ImagePlanCachePolicy::Disabled && (w, h) == (3, 2)
    );
    let (mut prepared, report, phase) = prepare_visual_phase(&fixture, &visual, &host);
    let original = phase.account();
    let result = pipeline
        .bind_visual_input(&fixture.expansion, &mut prepared, &visual, phase, 7, None)
        .unwrap();
    let VisualInputBinding::Bound { phase, output } = result else {
        panic!("both images must bind")
    };
    assert_eq!(output.len(), 2);
    assert_ne!(output[0].bytes().bytes(), output[1].bytes().bytes());
    assert!(output.iter().all(|o| original.owns(o.bytes())));
    assert!(prepared.retained_causal_inputs().is_some());
    let snapshot = runtime.snapshot();
    assert_eq!(
        snapshot.live_allocations, 0,
        "visual sessions must close before causal installation"
    );
    let features = output.iter().map(|o| o.bytes().bytes().to_vec()).collect();
    drop((output, prepared, visual, request, images, report, original));
    phase.close().unwrap();
    pipeline
        .shutdown()
        .unwrap_or_else(|e| panic!("shutdown: {e}"));
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    (snapshot, features)
}

// Admit the exact visual peaks and the causal bridge on the reference runtime.
fn prepare_visual_phase(
    fixture: &MergedExpansionFixture,
    visual: &PreparedVisual<ReferenceDeviceRuntime>,
    host: &HostMemoryAccount,
) -> (
    PreparedTextExpansion,
    ExpansionVisionHostRequirements,
    HostMemoryScope,
) {
    let mut engine = ferrum_types::EngineConfig::default();
    engine.backend.device = ferrum_types::Device::CPU;
    let prepared = fixture
        .expansion
        .prepare_edits(
            "cat",
            (32, 32),
            &visual.grids(),
            visual.plan().config().architecture().merge_size(),
            &MergedExpansionFixture::native_options(engine),
        )
        .unwrap();
    let report = visual.requirements(host).unwrap();
    let mut budget = report.budget;
    budget.input += visual.decoded_backing_bytes(host).unwrap()
        + prepared.retained_visual_input_bytes(host).unwrap();
    let phase = host.reserve_scope(&budget.claims()).unwrap();
    (prepared, report, phase)
}

fn single_image(host: &HostMemoryAccount, pixel: [u8; 4]) -> ImageEditRequest {
    let mut png = Vec::new();
    write_rgba8_png(
        &mut png,
        PngDimensions::new(3, 2).unwrap(),
        PngLimits::default(),
        |writer| writer.write_all(&pixel.repeat(6)),
    )
    .unwrap();
    let mut input = host
        .allocate_zeroed(HostMemoryClass::InputPreprocess, png.len())
        .unwrap();
    input.as_mut().copy_from_slice(&png);
    ImageEditRequest {
        references: Vec::new(),
        generation: ImageGenerationRequest {
            prompt: "cat".into(),
            width: 32,
            height: 32,
            seed: 42,
            n: 1,
        },
        image: input.freeze(),
    }
}

#[test]
fn adaptive_visual_static_survives_independent_grants_and_yields_to_program_capacity() {
    let adaptive = || {
        let mut fixture = MergedExpansionFixture::new();
        Arc::get_mut(&mut fixture.expansion)
            .unwrap()
            .weight_residency = PH3ImagePromptExpansionWeightResidency::Adaptive;
        fixture
    };
    let fixture = adaptive();
    let mut pipeline = pipeline();
    pipeline.execution.config.residency = crate::image_generation::ImageResidencyPolicy::Adaptive;
    let host = pipeline.host_account().clone();
    let runtime = pipeline.runtime().clone();
    let run = |pipeline: &mut PH3ImagePipeline<_>, fixture: &MergedExpansionFixture, job, pixel| {
        let request = single_image(&host, pixel);
        let visual = PreparedVisual::prepare(
            &fixture.expansion,
            &pipeline.expansion_composition(),
            pipeline,
            &request,
        )
        .unwrap();
        let (mut prepared, report, phase) = prepare_visual_phase(fixture, &visual, &host);
        let result = pipeline
            .bind_visual_input(&fixture.expansion, &mut prepared, &visual, phase, job, None)
            .unwrap();
        let VisualInputBinding::Bound { phase, output } = result else {
            panic!("independent visual grant rejected")
        };
        assert!(!prepared.vision_binding().unwrap().reused);
        let features = output[0].bytes().bytes().to_vec();
        let startup = report.startup_device_bytes;
        drop((request, visual, report, output, prepared));
        phase.close().unwrap();
        (startup, features)
    };
    let (producer, _) = run(&mut pipeline, &fixture, 7, [37, 91, 203, 255]);
    let original = pipeline
        .execution
        .resident_stages
        .producer
        .evidence()
        .unwrap()
        .clone();
    let first = runtime.snapshot();
    let peak = AuxiliaryPeak {
        producer,
        program: producer + 1,
        program_static: 1,
    };
    let configured = pipeline.execution.config.device_capacity_bytes;
    let margin = pipeline.execution.device_opaque_allowance_bytes;
    let exact = margin + peak.program + original.physical_bytes();
    let admit = |pipeline: &mut PH3ImagePipeline<_>, limit| {
        pipeline.execution.config.device_capacity_bytes = limit;
        pipeline
            .execution
            .admit_program_peak(peak, false, &mut vec![])
            .unwrap_or_else(|failure| panic!("program admission: {failure}"))
    };
    // An impossible cold request cannot evict the saved installation.
    assert!(!admit(&mut pipeline, margin + peak.program - 1));
    // The remaining producer includes the same physical static bytes.
    // Charging them twice would evict this sole installer on extension.
    pipeline.execution.config.device_capacity_bytes = margin + producer;
    assert!(pipeline
        .execution
        .admit_program_extension(
            AuxiliaryPeak {
                program: producer - original.physical_bytes(),
                ..peak
            },
            false,
            &mut vec![],
        )
        .unwrap_or_else(|failure| panic!("visual extension: {failure}")));
    assert!(admit(&mut pipeline, exact));
    assert!(pipeline
        .execution
        .trim_producer_for_program(peak)
        .unwrap_or_else(|failure| panic!("visual handoff: {failure}")));
    assert_eq!(
        pipeline.execution.resident_stages.producer.evidence(),
        Some(&original)
    );
    pipeline.execution.config.device_capacity_bytes = configured;
    let other_pixel = [217, 42, 13, 255];
    let (_, reused) = run(&mut pipeline, &fixture, 8, other_pixel);
    let second = runtime.snapshot();
    assert_eq!(
        pipeline.execution.resident_stages.producer.evidence(),
        Some(&original)
    );
    assert!(second.uploaded_bytes - first.uploaded_bytes < first.uploaded_bytes);
    assert_eq!(
        second.dense_linear_launches - first.dense_linear_launches,
        first.dense_linear_launches
    );

    // A different source domain must perform a real installation, even if
    // its fixture payload happens to be identical.
    let (_, cold) = run(&mut pipeline, &adaptive(), 9, other_pixel);
    assert_eq!(reused, cold);
    assert_ne!(
        pipeline.execution.resident_stages.producer.evidence(),
        Some(&original)
    );
    assert_eq!(
        runtime.snapshot().uploaded_bytes - second.uploaded_bytes,
        first.uploaded_bytes
    );
    // One byte short of coexistence, the unchanged serial work still fits.
    assert!(admit(&mut pipeline, exact - 1));
    assert_eq!(pipeline.execution.resident_stages.producer.bytes(), 0);
    assert_eq!(runtime.snapshot().live_allocations, 0);
    pipeline.execution.config.device_capacity_bytes = configured;
    // Simulate pressure arising after admission but before the causal install.
    // Even retiring every producer byte leaves the serial plan one byte short.
    assert!(admit(&mut pipeline, configured));
    run(&mut pipeline, &fixture, 10, other_pixel);
    assert!(pipeline.execution.resident_stages.producer.bytes() > 0);
    pipeline.execution.config.device_capacity_bytes = margin + peak.program - 1;
    assert!(!pipeline
        .execution
        .trim_producer_for_program(peak)
        .unwrap_or_else(|failure| panic!("visual handoff: {failure}")));
    assert_eq!(runtime.snapshot().live_allocations, 0);
    assert!(!pipeline.is_stopped());
    assert!(admit(&mut pipeline, configured));
    pipeline.shutdown().unwrap();
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[test]
fn corrupt_second_picture_closes_the_live_session_and_returns_the_same_grant() {
    let fixture = MergedExpansionFixture::new();
    let mut pipeline = pipeline();
    let host = pipeline.host_account().clone();
    let runtime = pipeline.runtime().clone();
    let mut request = single_image(&host, [37, 91, 203, 255]);
    let second = single_image(&host, [217, 42, 13, 255]);
    // A complete header passes admission. Truncation must fail strict decode
    // after the first picture has already executed on the shared session.
    let bytes = second.image.bytes();
    let mut corrupt = host
        .allocate_zeroed(HostMemoryClass::InputPreprocess, bytes.len() - 12)
        .unwrap();
    corrupt.as_mut().copy_from_slice(&bytes[..bytes.len() - 12]);
    request.references.push(corrupt.freeze());
    let mut visual = PreparedVisual::prepare(
        &fixture.expansion,
        &pipeline.expansion_composition(),
        &mut pipeline,
        &request,
    )
    .unwrap();
    assert!(Arc::ptr_eq(
        &visual.producer,
        &visual.additional[0].producer
    ));
    let (mut prepared, report, phase) = prepare_visual_phase(&fixture, &visual, &host);
    let account = phase.account();
    let before = account.usage().unwrap().allocated_bytes();
    let result = pipeline
        .bind_visual_input(&fixture.expansion, &mut prepared, &visual, phase, 7, None)
        .unwrap();
    let VisualInputBinding::Rejected { phase, diagnostic } = result else {
        panic!("the bad second picture must reject the request")
    };
    assert!(diagnostic.contains("visual PNG decode"));
    assert!(runtime.snapshot().readback_bytes > 0);
    assert_eq!(runtime.snapshot().live_allocations, 0);
    assert_eq!(account.usage().unwrap().allocated_bytes(), before);
    assert!(prepared.retained_causal_inputs().is_none());
    assert!(!pipeline.execution.stopped);
    // A valid follow-up must still run from the original, unbound grant.
    visual.additional[0].encoded = second.image;
    let result = pipeline
        .bind_visual_input(&fixture.expansion, &mut prepared, &visual, phase, 8, None)
        .unwrap();
    let VisualInputBinding::Bound { phase, output } = result else {
        panic!("a recovered grant must be usable")
    };
    assert!(output.iter().all(|o| account.owns(o.bytes())));
    assert_eq!(runtime.snapshot().live_allocations, 0);
    drop((output, visual, request, report, prepared, account));
    phase.close().unwrap();
    pipeline.shutdown().unwrap();
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[test]
fn active_visual_plan_shares_only_compilation_and_expires_with_its_last_request() {
    let fixture = MergedExpansionFixture::new();
    let mut pipeline = pipeline();
    let host = pipeline.host_account().clone();
    let composition = pipeline.expansion_composition();
    let prepare = |pipeline: &mut PH3ImagePipeline<_>, request: &ImageEditRequest| {
        PreparedVisual::prepare(&fixture.expansion, &composition, pipeline, request).unwrap()
    };
    let left = single_image(&host, [37, 91, 203, 255]);
    let right = single_image(&host, [217, 42, 13, 255]);
    let a = prepare(&mut pipeline, &left);
    let b = prepare(&mut pipeline, &right);
    assert!(Arc::ptr_eq(&a.producer, &b.producer));
    assert!(!a.same_image(&b));
    assert_eq!(
        a.requirements(&host).unwrap().startup_device_bytes,
        b.requirements(&host).unwrap().startup_device_bytes
    );
    let previous = Arc::downgrade(&a.producer);
    drop(a);
    assert!(previous.upgrade().is_some());
    drop(b);
    assert!(previous.upgrade().is_none());
    let fresh = prepare(&mut pipeline, &left);
    assert!(!previous.ptr_eq(&Arc::downgrade(&fresh.producer)));
    assert_eq!(pipeline.runtime().snapshot().submissions, 0);
    drop((fresh, left, right));
    pipeline.shutdown().unwrap();
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[test]
fn retained_visual_plan_outlives_only_inputs_and_is_replaced_or_released() {
    let mut fixture = MergedExpansionFixture::new();
    Arc::get_mut(&mut fixture.expansion)
        .unwrap()
        .retain_vision_plan = true;
    let mut pipeline = pipeline();
    let host = pipeline.host_account().clone();
    let composition = pipeline.expansion_composition();
    let prepare = |pipeline: &mut PH3ImagePipeline<_>, pixel| {
        let request = single_image(&host, pixel);
        let visual =
            PreparedVisual::prepare(&fixture.expansion, &composition, pipeline, &request).unwrap();
        Arc::downgrade(&visual.producer)
    };
    let first = prepare(&mut pipeline, [37, 91, 203, 255]);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    assert!(first.upgrade().is_some());
    assert!(first.ptr_eq(&prepare(&mut pipeline, [217, 42, 13, 255])));
    pipeline.execution.config.device_capacity_bytes -= 1;
    let changed = prepare(&mut pipeline, [37, 91, 203, 255]);
    assert!(first.upgrade().is_none());
    assert!(changed.upgrade().is_some());
    pipeline.execution.config.plan_cache = ImagePlanCachePolicy::Disabled;
    let disabled = prepare(&mut pipeline, [37, 91, 203, 255]);
    assert!(changed.upgrade().is_none());
    assert!(disabled.upgrade().is_none());
    pipeline.execution.config.plan_cache = Default::default();
    let last = prepare(&mut pipeline, [37, 91, 203, 255]);
    assert!(last.upgrade().is_some());
    assert_eq!(pipeline.runtime().snapshot().submissions, 0);
    assert_eq!(pipeline.runtime().snapshot().live_allocations, 0);
    pipeline.shutdown().unwrap();
    assert!(last.upgrade().is_none());
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[test]
fn active_visual_plan_respects_source_domain_capacity_policy_and_input_owner() {
    let fixture = MergedExpansionFixture::new();
    let mut other = pipeline();
    let mut pipeline = pipeline();
    let host = pipeline.host_account().clone();
    let request = single_image(&host, [37, 91, 203, 255]);
    let composition = pipeline.expansion_composition();
    let prepare = |pipeline: &mut PH3ImagePipeline<_>, request: &ImageEditRequest| {
        PreparedVisual::prepare(&fixture.expansion, &composition, pipeline, request)
    };
    let first = prepare(&mut pipeline, &request).unwrap();
    let foreign = single_image(other.host_account(), [37, 91, 203, 255]);
    assert!(prepare(&mut pipeline, &foreign).is_err());
    let config = pipeline.execution.config.clone();
    pipeline.execution.config.device_capacity_bytes = 0;
    assert!(prepare(&mut pipeline, &request).is_err());
    pipeline.execution.config = config.clone();
    pipeline.execution.config.plan_cache = ImagePlanCachePolicy::Disabled;
    let disabled = prepare(&mut pipeline, &request).unwrap();
    assert!(!Arc::ptr_eq(&first.producer, &disabled.producer));
    pipeline.execution.config = config;
    let other_assets = MergedExpansionFixture::new();
    let from_other = PreparedVisual::prepare(
        &other_assets.expansion,
        &composition,
        &mut pipeline,
        &request,
    )
    .unwrap();
    assert!(!Arc::ptr_eq(&first.producer, &from_other.producer));
    drop((disabled, from_other, first, request, foreign));
    other.shutdown().unwrap();
    pipeline.shutdown().unwrap();
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

fn exercise(
    tracing: bool,
    correlated: bool,
    rejected: bool,
    after_native: bool,
) -> ((u64, u64), bool) {
    let fixture = MergedExpansionFixture::new();
    let mut pipeline = pipeline();
    let host = pipeline.host_account().clone();
    let runtime = pipeline.runtime().clone();
    let weak = Arc::downgrade(&runtime);
    let handle = tracing.then(|| {
        pipeline
            .enable_continuous_trace(
                ImageContinuousTraceLimits {
                    maximum_bytes: 32768,
                },
                &json!({"fixture":"actual_reference_visual_binding"}),
            )
            .unwrap()
    });
    let request = single_image(&host, [37, 91, 203, 255]);
    let mut visual = PreparedVisual::prepare(
        &fixture.expansion,
        &pipeline.expansion_composition(),
        &mut pipeline,
        &request,
    )
    .unwrap();
    let mut engine = ferrum_types::EngineConfig::default();
    engine.backend.device = ferrum_types::Device::CPU;
    let mut prepared = fixture
        .expansion
        .prepare_edit(
            "cat",
            (3, 2),
            visual.plan().config().grid(),
            fixture
                .expansion
                .visual_assets()
                .unwrap()
                .architecture()
                .merge_size(),
            &MergedExpansionFixture::native_options(engine),
        )
        .unwrap();
    let requirements = visual.requirements(&host).unwrap();
    let mut budget = requirements.budget;
    // Decode and the existing F32->F16 causal bridge share this original scope.
    // The broad explicit fixture allowance is not a production peak claim.
    budget.input += 1 << 20;
    let phase = host.reserve_scope(&budget.claims()).unwrap();
    let original = phase.account();
    if rejected {
        if after_native {
            // The same actual visual forward retires, then the bridge rejects
            // an already-bound preparation on this second call below.
        } else {
            visual.dimensions = (2, 3);
        }
    }
    if rejected && after_native {
        let first = pipeline
            .bind_visual_input(&fixture.expansion, &mut prepared, &visual, phase, 0, None)
            .unwrap();
        let VisualInputBinding::Bound { phase, output } = first else {
            panic!("first actual binding")
        };
        drop(output);
        return finish_second(
            pipeline,
            fixture,
            prepared,
            visual,
            requirements,
            request,
            phase,
            original,
            host,
            runtime,
            weak,
            handle,
            correlated,
        );
    }
    let correlation = correlated.then(|| ferrum_types::ImageRequestCorrelation::new(None));
    let result = pipeline
        .bind_visual_input(
            &fixture.expansion,
            &mut prepared,
            &visual,
            phase,
            1,
            correlation,
        )
        .unwrap();
    finish(
        pipeline,
        prepared,
        visual,
        requirements,
        request,
        result,
        original,
        host,
        runtime,
        weak,
        handle,
        correlation,
        rejected,
    )
}

#[allow(clippy::too_many_arguments)]
fn finish_second(
    mut pipeline: PH3ImagePipeline<ReferenceDeviceRuntime>,
    fixture: MergedExpansionFixture,
    mut prepared: PreparedTextExpansion,
    visual: PreparedVisual<ReferenceDeviceRuntime>,
    requirements: ExpansionVisionHostRequirements,
    request: ImageEditRequest,
    phase: HostMemoryScope,
    original: HostMemoryAccount,
    host: HostMemoryAccount,
    runtime: Arc<ReferenceDeviceRuntime>,
    weak: std::sync::Weak<ReferenceDeviceRuntime>,
    handle: Option<ImageContinuousTraceHandle>,
    correlated: bool,
) -> ((u64, u64), bool) {
    let correlation = correlated.then(|| ferrum_types::ImageRequestCorrelation::new(None));
    let result = pipeline
        .bind_visual_input(
            &fixture.expansion,
            &mut prepared,
            &visual,
            phase,
            1,
            correlation,
        )
        .unwrap();
    finish(
        pipeline,
        prepared,
        visual,
        requirements,
        request,
        result,
        original,
        host,
        runtime,
        weak,
        handle,
        correlation,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn finish(
    mut pipeline: PH3ImagePipeline<ReferenceDeviceRuntime>,
    prepared: PreparedTextExpansion,
    visual: PreparedVisual<ReferenceDeviceRuntime>,
    requirements: ExpansionVisionHostRequirements,
    request: ImageEditRequest,
    result: VisualInputBinding,
    original: HostMemoryAccount,
    host: HostMemoryAccount,
    runtime: Arc<ReferenceDeviceRuntime>,
    weak: std::sync::Weak<ReferenceDeviceRuntime>,
    handle: Option<ImageContinuousTraceHandle>,
    correlation: Option<ferrum_types::ImageRequestCorrelation>,
    rejected: bool,
) -> ((u64, u64), bool) {
    let phase = match result {
        VisualInputBinding::Bound { phase, output } => {
            assert!(!rejected);
            drop(output);
            phase
        }
        VisualInputBinding::Rejected { phase, diagnostic } => {
            assert!(rejected);
            assert!(!diagnostic.is_empty());
            phase
        }
    };
    let probe = original
        .allocate_zeroed(HostMemoryClass::InputPreprocess, 1)
        .unwrap()
        .freeze();
    assert!(phase.account().owns(&probe));
    drop(probe);
    let snapshot = runtime.snapshot();
    assert_eq!(
        snapshot.live_allocations, 0,
        "native visual owner has retired before span return"
    );
    let captured = handle.as_ref().map(events).unwrap_or_default();
    if let (Some(_), Some(correlation)) = (&handle, correlation) {
        assert_eq!(captured.len(), 2);
        assert_eq!(captured[0]["event"]["phase"], "prompt_expansion_vision");
        assert_eq!(
            captured[0]["event"]["request_id"],
            correlation.request_id.to_string()
        );
        assert!(captured[0]["event"]["request"].is_null());
        assert_eq!(
            captured[1]["event"]["start_sequence"],
            captured[0]["sequence"]
        );
        assert_eq!(
            captured[1]["event"]["outcome"],
            if rejected { "failed" } else { "completed" }
        );
        assert!(
            captured[1]["event_ns"].as_u64().unwrap() >= captured[0]["event_ns"].as_u64().unwrap()
        );
    } else {
        assert!(captured.is_empty());
    }
    drop((prepared, visual, requirements, request));
    phase.close().unwrap();
    assert!(original
        .allocate_zeroed(HostMemoryClass::InputPreprocess, 1)
        .is_err());
    pipeline.shutdown().unwrap();
    drop((pipeline, handle, runtime));
    assert!(weak.upgrade().is_none());
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    (
        (snapshot.allocations, snapshot.submissions),
        !captured.is_empty(),
    )
}
