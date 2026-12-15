//! Execute the real four-port Stored F32 visual component. Text inputs are
//! independently materialized; these tests do not execute quantized TE/DiT.
use super::*;
use crate::image_generation::p_h3::{tests::fixture::CompleteFixture, PH3ImagePipelineOptions};
use crate::image_generation::{
    ImageDynamicResidencyPolicy, ImageGenerationRequest, ImagePipelineConfig, ImageResidencyPolicy,
    ImageStageAttachment,
};
use ferrum_kernels::backend::reference::{
    reference_vnext_operation_registry, ReferenceDeviceRuntime, ReferenceVNextComposition,
};
use ferrum_models::qwen3_vl_text::Qwen3VLTextComfyFamily;
use ferrum_models::qwen_image21::image_input::ImageInputLimits;
use ferrum_output::png::{write_rgba8_png, PngDimensions, PngLimits};

mod reference;

fn pipeline() -> PH3ImagePipeline<ReferenceDeviceRuntime> {
    pipeline_with_reuse(PH3ImageMainVisionReuse::Off)
}

fn pipeline_with_reuse(reuse: PH3ImageMainVisionReuse) -> PH3ImagePipeline<ReferenceDeviceRuntime> {
    let composition = ReferenceVNextComposition::create_with_capacity(
        DeviceId::new("device.reference.main_vision_reuse").unwrap(),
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
        CompleteFixture::new()
            .unwrap()
            .assets()
            .unwrap()
            .with_main_vision_reuse(reuse)
            .unwrap(),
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
            residency: ImageResidencyPolicy::Adaptive,
            dynamic_residency: ImageDynamicResidencyPolicy::Release,
            static_initialization: StaticInitializationPolicy::new(1 << 16, 16).unwrap(),
            executor: Default::default(),
        },
        PH3ImagePipelineOptions::comfy_f32(
            NumericalProfileId::new("fixture.main_vision.noise").unwrap(),
            16,
        )
        .unwrap(),
    )
    .unwrap()
}

fn prepared(
    pipeline: &PH3ImagePipeline<ReferenceDeviceRuntime>,
    prompt: &str,
) -> (
    PreparedVision,
    PreparedImageStage<ReferenceDeviceRuntime>,
    PH3ImageTextConditioningConfig,
    usize,
) {
    let assets = &pipeline.execution.sources.assets;
    let mut recipe = PreparedVision::new(
        assets,
        prompt,
        4,
        4,
        Qwen3VLVisionComfyPixelPolicy::new(16, 16).unwrap(),
    )
    .unwrap();
    // Same F32 graph and original source, explicitly select the Reference backend.
    recipe.family =
        TypedFamilyRegistration::new(Qwen3VLVisionComfyFamily::new(assets.limits.vision).unwrap())
            .prepare_with_profile(
                &serde_json::to_value(recipe.pixels.config()).unwrap(),
                &NumericalProfileId::new(Qwen3VLVisionComfyFamily::REFERENCE_PROFILE_ID).unwrap(),
            )
            .unwrap();
    let stage = pipeline
        .compile_recipe(
            ImageStage::VisionEncoder,
            ImageStageAttachment::MayInitializeStored,
            1,
            recipe.family.clone(),
            &recipe.options,
        )
        .unwrap();
    let text = PH3ImageTextConditioningConfig::from_comfy_checkpoint_with_connector(
        assets.text.clone(),
        recipe.prompt.text().layout().clone(),
        &assets.sources.text_encoder,
        &assets.connector,
    )
    .unwrap()
    .with_visual_inputs(recipe.prompt.visual_rows().clone())
    .unwrap();
    let bytes = crate::image_generation::host_budget::ports(&stage)
        .unwrap()
        .outputs()
        .iter()
        .map(|port| {
            pipeline
                .host_account()
                .backing_bytes(port.tensor().minimum_storage_bytes().unwrap() as usize)
                .unwrap()
        })
        .sum();
    (recipe, stage, text, bytes)
}

fn png(host: &HostMemoryAccount, pixel: [u8; 4]) -> ManagedHostBytes {
    let mut png = Vec::new();
    write_rgba8_png(
        &mut png,
        PngDimensions::new(4, 4).unwrap(),
        PngLimits::default(),
        |writer| writer.write_all(&pixel.repeat(16)),
    )
    .unwrap();
    let mut bytes = host
        .allocate_zeroed(HostMemoryClass::InputPreprocess, png.len())
        .unwrap();
    bytes.as_mut().copy_from_slice(&png);
    bytes.freeze()
}
fn image(host: &HostMemoryAccount, encoded: &ManagedHostBytes) -> ManagedRgba8Image {
    ManagedRgba8Image::decode_png(host, encoded, ImageInputLimits::default()).unwrap()
}
fn compare(left: &[ManagedHostTensor], right: &[ManagedHostTensor]) {
    assert_eq!(left.len(), right.len());
    for (left, right) in left.iter().zip(right) {
        assert_eq!(left.value_id(), right.value_id());
        assert_eq!(left.tensor(), right.tensor());
        assert_eq!(left.bytes().bytes(), right.bytes().bytes());
    }
}

fn request_work(host: &HostMemoryAccount) -> HostMemoryScope {
    host.reserve_scope(&[
        (HostMemoryClass::InputPreprocess, 8 << 20),
        (HostMemoryClass::Output, 0),
        (HostMemoryClass::TransferStaging, 2 << 20),
        (HostMemoryClass::WeightBacking, 4 << 20),
    ])
    .unwrap()
}

#[test]
fn multiple_picture_visual_execution_matches_independent_single_image_features() {
    use PH3ImageMainVisionReuse::{ExactImageWithinRequest, Off};
    let a = [31, 91, 203, 255];
    let b = [217, 42, 13, 255];
    let c = [31, 91, 202, 255];
    check_pictures(Off, &[a, b], 2);
    check_pictures(Off, &[a, b, a], 3);
    check_pictures(ExactImageWithinRequest, &[a, b, a], 2);
    check_pictures(ExactImageWithinRequest, &[a, b, c], 3);
    check_pictures(ExactImageWithinRequest, &[a, b, b, a], 2);
    // The third unique readback first appears in Picture 5. Later uses of C
    // must refer to that readback even after several preceding duplicates.
    check_pictures(ExactImageWithinRequest, &[a, b, a, a, c, b, c, a], 3);
}

fn check_pictures(policy: PH3ImageMainVisionReuse, pixels: &[[u8; 4]], executions: usize) {
    let mut pipeline = pipeline_with_reuse(policy);
    let host = pipeline.host_account().clone();
    let runtime = pipeline.runtime().clone();
    let mut multi = PreparedVision::new_images(
        &pipeline.execution.sources.assets,
        "cat",
        &vec![(4, 4); pixels.len()],
        Qwen3VLVisionComfyPixelPolicy::new(16, 16).unwrap(),
    )
    .unwrap();
    let assets = &pipeline.execution.sources.assets;
    for recipe in std::iter::once(&mut multi).flat_map(|m| {
        let PreparedVision {
            family,
            pixels,
            additional,
            ..
        } = m;
        std::iter::once((family, pixels)).chain(
            additional
                .iter_mut()
                .map(|r| (&mut r.family, &mut r.pixels)),
        )
    }) {
        *recipe.0 = TypedFamilyRegistration::new(
            Qwen3VLVisionComfyFamily::new(assets.limits.vision).unwrap(),
        )
        .prepare_with_profile(
            &serde_json::to_value(recipe.1.config()).unwrap(),
            &NumericalProfileId::new(Qwen3VLVisionComfyFamily::REFERENCE_PROFILE_ID).unwrap(),
        )
        .unwrap();
    }
    let stages = multi
        .images()
        .map(|image| {
            pipeline
                .compile_recipe(
                    ImageStage::VisionEncoder,
                    ImageStageAttachment::MayInitializeStored,
                    1,
                    image.family.clone(),
                    &image.options,
                )
                .unwrap()
        })
        .collect::<Vec<_>>();
    let text = PH3ImageTextConditioningConfig::from_comfy_checkpoint_with_connector(
        assets.text.clone(),
        multi.prompt.text().layout().clone(),
        &assets.sources.text_encoder,
        &assets.connector,
    )
    .unwrap()
    .with_visual_inputs(multi.prompt.visual_rows().clone())
    .unwrap();
    let (single, single_stage, single_text, _) = prepared(&pipeline, "cat");
    let work = host
        .reserve_scope(&[
            (HostMemoryClass::InputPreprocess, 8 << 20),
            (HostMemoryClass::Output, 4 << 20),
            (HostMemoryClass::TransferStaging, 2 << 20),
            (HostMemoryClass::WeightBacking, 4 << 20),
        ])
        .unwrap();
    pipeline.execution.execution_host = Some(work.account());
    let account = work.account();
    let request = ImageEditRequest {
        generation: ImageGenerationRequest {
            prompt: "cat".into(),
            width: 32,
            height: 32,
            seed: 29,
            n: 1,
        },
        image: png(&account, pixels[0]),
        references: pixels[1..]
            .iter()
            .map(|&pixel| png(&account, pixel))
            .collect(),
    };
    let images = request
        .images()
        .map(|encoded| image(&account, encoded))
        .collect::<Vec<_>>();
    let mut receipts = Vec::new();
    let mut expected = Vec::new();
    for (index, image) in images.iter().enumerate() {
        expected.push(
            pipeline
                .execute_vision_inputs(
                    &single,
                    &single_stage,
                    image,
                    &single_text,
                    &RequestIdentity::new(format!("request.single.{index}")).unwrap(),
                    index as u64,
                    &mut receipts,
                    None,
                )
                .unwrap_or_else(|e| panic!("single visual: {e}"))
                .0,
        );
    }
    let feature_ids = std::iter::once(Qwen3VLTextComfyFamily::VISUAL_EMBEDDINGS_ID)
        .chain(Qwen3VLTextComfyFamily::DEEPSTACK_IDS)
        .collect::<Vec<_>>();
    let before = runtime.snapshot().commands;
    let prior = receipts.len();
    let (actual, binding) = pipeline
        .execute_vision_image_inputs(
            &multi,
            &stages.iter().collect::<Vec<_>>(),
            AdmittedVisionImages {
                decoded: &images,
                request: Some(&request),
            },
            &text,
            &RequestIdentity::new("request.multiple").unwrap(),
            3,
            &mut receipts,
            None,
        )
        .unwrap_or_else(|e| panic!("multiple visuals: {e}"));
    assert!(binding.is_none());
    assert!(runtime.snapshot().commands > before);
    assert_eq!(
        receipts[prior..]
            .iter()
            .filter(|stage| stage.execution.plan.stage == ImageStage::VisionEncoder)
            .map(|stage| stage.execution.completed_executions)
            .sum::<usize>(),
        executions,
    );
    for id in feature_ids {
        let parts = expected
            .iter()
            .map(|inputs| {
                inputs
                    .iter()
                    .find(|input| input.value_id().as_str() == id)
                    .unwrap()
                    .bytes()
                    .bytes()
            })
            .collect::<Vec<_>>();
        assert_ne!(
            parts[0], parts[1],
            "second image must carry its own actual features"
        );
        let joined = parts.concat();
        assert_eq!(
            actual
                .iter()
                .find(|input| input.value_id().as_str() == id)
                .unwrap()
                .bytes()
                .bytes(),
            joined
        );
    }
    drop((actual, expected, images, request, account));
    pipeline.execution.execution_host = None;
    work.close().unwrap();
    pipeline
        .shutdown()
        .unwrap_or_else(|e| panic!("shutdown: {e}"));
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    assert_eq!(runtime.snapshot().live_allocations, 0);
}

#[test]
fn main_vision_reuse_real_outputs_survive_producer_release_and_keep_prompt_inputs_independent() {
    for same_image in [true, false] {
        let mut pipeline = pipeline();
        let host = pipeline.host_account().clone();
        let runtime = pipeline.runtime().clone();
        let domain = pipeline.execution.service_preparation_identity.clone();
        let (first, first_stage, first_text, capacity) = prepared(&pipeline, "cat");
        let (second, second_stage, second_text, second_capacity) = prepared(&pipeline, "dog dog");
        assert_eq!(capacity, second_capacity);
        assert_ne!(
            first_text.encoder().text().layout().sequence_length(),
            second_text.encoder().text().layout().sequence_length()
        );
        let encoded = png(&host, [31, 91, 203, 255]);
        let other = if same_image {
            encoded.clone()
        } else {
            png(&host, [193, 41, 11, 255])
        };
        let first_image = image(&host, &encoded);
        let second_image = image(&host, &other);
        let mut receipts = Vec::new();
        let second_id = RequestIdentity::new("request.main_vision.survivor").unwrap();
        let (golden, receipt) = pipeline
            .execute_vision_inputs(
                &second,
                &second_stage,
                &second_image,
                &second_text,
                &second_id,
                20,
                &mut receipts,
                None,
            )
            .unwrap_or_else(|e| panic!("golden visual: {e}"));
        assert!(receipt.is_none());
        let cohort = CohortMainVisionReuse::new(&host, domain.clone(), capacity, 21).unwrap();
        let owner = Arc::downgrade(&cohort);
        assert!(cohort.try_admit(&host, &domain).unwrap());
        let producer = MainVisionReuseBinding {
            cohort: cohort.clone(),
            encoded,
        };
        let survivor = MainVisionReuseBinding {
            cohort,
            encoded: other,
        };
        let producer_id = RequestIdentity::new("request.main_vision.cancelled_producer").unwrap();
        let work = request_work(&host);
        pipeline.execution.execution_host = Some(work.account());
        let (first_inputs, receipt) = pipeline
            .execute_vision_inputs(
                &first,
                &first_stage,
                &first_image,
                &first_text,
                &producer_id,
                21,
                &mut receipts,
                Some(&producer),
            )
            .unwrap_or_else(|e| panic!("producer visual: {e}"));
        let receipt = receipt.unwrap();
        assert!(!receipt.reused);
        assert_eq!(receipt.cohort_first_job, 21);
        assert_eq!(receipt.producer_job, 21);
        assert_eq!(
            host.usage()
                .unwrap()
                .class_allocated_bytes(HostMemoryClass::Output),
            capacity
        );
        // Only the pending survivor keeps the shared readbacks and grant alive.
        drop((first_inputs, producer, first_image));
        pipeline.execution.execution_host = None;
        work.close().unwrap();
        assert!(owner.upgrade().is_some());
        // The producer work grant had no Output allowance and is now closed.
        // Its cached readbacks can only survive in their original shared grant.
        let work = request_work(&host);
        pipeline.execution.execution_host = Some(work.account());
        let before = runtime.snapshot().commands;
        let (actual, receipt) = pipeline
            .execute_vision_inputs(
                &second,
                &second_stage,
                &second_image,
                &second_text,
                &second_id,
                22,
                &mut receipts,
                Some(&survivor),
            )
            .unwrap_or_else(|e| panic!("survivor visual: {e}"));
        let receipt = receipt.unwrap();
        assert_eq!(receipt.reused, same_image);
        assert_eq!(receipt.producer_job, if same_image { 21 } else { 22 });
        if same_image {
            assert_eq!(runtime.snapshot().commands, before);
        } else {
            assert!(runtime.snapshot().commands > before);
        }
        compare(&actual, &golden);
        assert_eq!(
            host.usage()
                .unwrap()
                .class_allocated_bytes(HostMemoryClass::Output),
            capacity
        );
        assert!(survivor.lookup(&Arc::new(()), &second).is_err());
        drop((actual, golden, survivor, second_image));
        assert!(owner.upgrade().is_none());
        pipeline.execution.execution_host = None;
        work.close().unwrap();
        assert_eq!(
            host.usage()
                .unwrap()
                .class_allocated_bytes(HostMemoryClass::Output),
            0
        );
        pipeline.shutdown().unwrap();
        drop((pipeline, first, second, first_stage, second_stage));
        assert_eq!(runtime.snapshot().live_allocations, 0);
        assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    }
}

#[test]
fn main_vision_reuse_requires_real_output_credit_and_refunds_cancelled_pending_binding() {
    let host = HostMemoryAccount::new(
        HostMemoryLimits::new(
            128,
            HostMemoryClassLimits {
                input_preprocess_bytes: 0,
                output_bytes: 64,
                transfer_staging_bytes: 0,
                weight_backing_bytes: 0,
            },
        )
        .unwrap(),
    );
    let domain = Arc::new(());
    assert!(CohortMainVisionReuse::new(&host, domain.clone(), 65, 0).is_err());
    assert!(
        CohortMainVisionReuse::for_cohort(&host, domain.clone(), 65, 0)
            .unwrap()
            .is_none()
    );
    assert!(CohortMainVisionReuse::for_cohort(&host, domain.clone(), 0, 0).is_err());
    let blocked = host
        .reserve_scope(&[(HostMemoryClass::Output, 64)])
        .unwrap();
    let cohort = CohortMainVisionReuse::for_cohort(&host, domain.clone(), 64, 0)
        .unwrap()
        .unwrap();
    assert!(cohort.try_admit(&host, &Arc::new(())).is_err());
    let foreign = HostMemoryAccount::new(host.limits());
    assert!(cohort.try_admit(&foreign, &domain).is_err());
    assert!(!cohort.try_admit(&host, &domain).unwrap());
    assert_eq!(host.usage().unwrap().committed_bytes(), 64);
    assert!(cohort.output_account().is_err());
    drop(blocked);
    assert!(cohort.try_admit(&host, &domain).unwrap());
    let survivor = cohort.clone();
    drop(cohort);
    assert_eq!(host.usage().unwrap().committed_bytes(), 64);
    drop(survivor);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[test]
fn main_vision_reuse_retained_producer_ingress_cannot_create_self_owned_capacity_wait() {
    for later_request_holds_input in [false, true] {
        check_producer_ingress_fallback(later_request_holds_input);
    }
}

fn check_producer_ingress_fallback(later_request_holds_input: bool) {
    let mut pipeline = pipeline();
    let host = pipeline.host_account().clone();
    let runtime = pipeline.runtime().clone();
    let domain = pipeline.execution.service_preparation_identity.clone();
    let (recipe, stage, text, capacity) = prepared(&pipeline, "cat");
    let source = png(&host, [31, 91, 203, 255]);
    let current = png(&host, [31, 91, 203, 255]);
    assert!(!source.same_region(&current));
    assert_eq!(source.bytes(), current.bytes());
    let source_bytes = source.backing_bytes();
    let current_bytes = current.backing_bytes();
    let cohort = CohortMainVisionReuse::new(&host, domain.clone(), capacity, 1).unwrap();
    assert!(cohort.try_admit(&host, &domain).unwrap());
    let producer = MainVisionReuseBinding {
        cohort: cohort.clone(),
        encoded: source,
    };
    let survivor = MainVisionReuseBinding {
        cohort: cohort.clone(),
        encoded: current,
    };
    let pixels = image(&host, &producer.encoded);
    let work = request_work(&host);
    pipeline.execution.execution_host = Some(work.account());
    let (inputs, _) = pipeline
        .execute_vision_inputs(
            &recipe,
            &stage,
            &pixels,
            &text,
            &RequestIdentity::new("request.main_vision.capacity_producer").unwrap(),
            1,
            &mut vec![],
            Some(&producer),
        )
        .unwrap_or_else(|e| panic!("capacity producer: {e}"));
    drop((inputs, pixels));
    pipeline.execution.execution_host = None;
    work.close().unwrap();
    let limit = host.limits().class_bytes(HostMemoryClass::InputPreprocess);
    let before_fix_peak = [
        (HostMemoryClass::InputPreprocess, limit),
        (HostMemoryClass::Output, capacity),
    ];
    // A clone of the exact original region is already included in ingress.
    producer
        .check_request_capacity(&host, &before_fix_peak, 0)
        .unwrap();
    drop((producer, cohort));
    assert_eq!(
        host.usage()
            .unwrap()
            .class_allocated_bytes(HostMemoryClass::InputPreprocess),
        source_bytes + current_bytes
    );
    let original_claim = [(HostMemoryClass::InputPreprocess, limit - current_bytes)];
    host.check_scope_capacity(&before_fix_peak).unwrap();
    assert!(
        host.check_scope_admission(&original_claim)
            .unwrap_err()
            .is_temporary_capacity(),
        "original admission would wait on the survivor's own retained producer PNG"
    );
    let failure = survivor
        .check_request_capacity(&host, &before_fix_peak, 0)
        .unwrap_err();
    assert!(!failure
        .downcast_ref::<HostMemoryError>()
        .unwrap()
        .is_temporary_capacity());
    let fit = limit - current_bytes - source_bytes;
    let fit_peak = [
        (HostMemoryClass::InputPreprocess, fit + current_bytes),
        (HostMemoryClass::Output, capacity),
    ];
    survivor
        .check_request_capacity(&host, &fit_peak, 0)
        .unwrap();
    let blocker = host
        .reserve_scope(&[(HostMemoryClass::InputPreprocess, 64)])
        .unwrap();
    assert!(host
        .check_scope_admission(&[(HostMemoryClass::InputPreprocess, fit)])
        .unwrap_err()
        .is_temporary_capacity());
    let fit_claim = [(HostMemoryClass::InputPreprocess, fit)];
    let blocker = later_request_holds_input.then_some(blocker);
    let (peak, claims) = if later_request_holds_input {
        (&fit_peak[..1], &fit_claim)
    } else {
        (&before_fix_peak[..1], &original_claim)
    };
    assert!(matches!(
        survivor
            .probe_admission(&host, &domain, peak, claims, 0)
            .unwrap(),
        ReuseAdmission::Bypass
    ));
    assert_eq!(
        host.usage()
            .unwrap()
            .class_allocated_bytes(HostMemoryClass::InputPreprocess),
        current_bytes
    );
    assert_eq!(
        host.usage()
            .unwrap()
            .class_committed_bytes(HostMemoryClass::Output),
        0
    );
    let request = host.reserve_scope(claims).unwrap();
    let bytes = request
        .account()
        .allocate_zeroed(HostMemoryClass::InputPreprocess, 16)
        .unwrap();
    drop((bytes, request, survivor, blocker));
    pipeline.shutdown().unwrap();
    drop((pipeline, recipe, stage));
    assert_eq!(runtime.snapshot().live_allocations, 0);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}
