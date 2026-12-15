//! Real main-vision readbacks and managed synthetic normalized F32 latents.
use super::*;

fn key() -> ReferenceLatentKey {
    ReferenceLatentKey {
        source: (4, 4),
        vae: (32, 32),
        encoder: "fixture.encoder".into(),
        noise: "fixture.noise".into(),
        posterior_seed: 42,
        latent: ResolvedTensorSpec::new(
            vec![1, 3, 1, 2, 2],
            ElementType::F32,
            ResolvedTensorLayout::Contiguous,
        )
        .unwrap(),
    }
}

fn latent(host: &HostMemoryAccount, key: &ReferenceLatentKey) -> ManagedHostTensor {
    let mut bytes = host
        .allocate_zeroed(
            HostMemoryClass::InputPreprocess,
            key.latent.minimum_storage_bytes().unwrap() as usize,
        )
        .unwrap();
    bytes.as_mut()[..4].copy_from_slice(&0x3f80_0001_u32.to_le_bytes());
    ManagedHostTensor::new(
        ProgramValueId::new("value.h3.reference.latent").unwrap(),
        key.latent.clone(),
        bytes.freeze(),
    )
    .unwrap()
}

#[test]
fn reference_latent_reuse_bypasses_on_two_live_response_grants() {
    use crate::image_generation::service::ImageOutputLease;
    use HostMemoryClass::Output;

    let mut pipeline = pipeline();
    let host = pipeline.host_account().clone();
    let domain = pipeline.execution.service_preparation_identity.clone();
    let (recipe, stage, text, vision) = prepared(&pipeline, "cat");
    let key = key();
    let latent_bytes = key.backing_bytes(&host).unwrap();
    let slot = vision + latent_bytes;
    let response = 2 * latent_bytes;
    let grants =
        [(); 2].map(|_| ImageOutputLease::new(host.reserve_scope(&[(Output, response)]).unwrap()));
    // Both responses and the original four readbacks fit exactly. The extra
    // normalized latent crosses the limit only when both grants are counted.
    let work_bytes = host.limits().class_bytes(Output) - response * 2 - vision;
    for warm in [false, true] {
        let binding = MainVisionReuseBinding {
            cohort: CohortMainVisionReuse::new(&host, domain.clone(), slot, 1).unwrap(),
            encoded: png(&host, [13, 57, 91, 255]),
        };
        let later = binding.clone();
        let probe = |bytes| {
            binding
                .probe_admission(
                    &host,
                    &domain,
                    &[(Output, bytes + response)],
                    &[(Output, bytes)],
                    0,
                )
                .unwrap()
        };
        assert!(matches!(
            probe(work_bytes - latent_bytes),
            ReuseAdmission::Ready
        ));
        if warm {
            assert!(binding.cohort.try_admit(&host, &domain).unwrap());
            let work = request_work(&host);
            pipeline.execution.execution_host = Some(work.account());
            let _ = pipeline
                .execute_vision_inputs(
                    &recipe,
                    &stage,
                    &image(&host, &binding.encoded),
                    &text,
                    &RequestIdentity::new("request.h3.reference.shared").unwrap(),
                    1,
                    &mut vec![],
                    Some(&binding),
                )
                .unwrap_or_else(|e| panic!("producer visual: {e}"));
            pipeline.execution.execution_host = None;
            work.close().unwrap();
            binding
                .retain_reference(&domain, &binding.encoded, &key, &latent(&host, &key), 1)
                .unwrap();
            assert_eq!(host.usage().unwrap().class_allocated_bytes(Output), slot);
        }
        binding
            .check_request_capacity(&host, &[(Output, work_bytes + response + slot)], 0)
            .unwrap();
        assert!(host
            .check_scope_admission(&[(Output, work_bytes + if warm { 0 } else { slot })])
            .unwrap_err()
            .is_temporary_capacity());
        assert!(matches!(probe(work_bytes), ReuseAdmission::Bypass));
        assert!(matches!(
            later.probe_admission(&host, &domain, &[], &[], 0).unwrap(),
            ReuseAdmission::Bypass
        ));
        assert_eq!(
            host.usage().unwrap().class_committed_bytes(Output),
            2 * response
        );
        let work = host.reserve_scope(&[(Output, work_bytes)]).unwrap();
        // Ordinary uncached vision uses its own work account.
        let _ = work.account().allocate_zeroed(Output, vision).unwrap();
        work.close().unwrap();
    }
    drop(grants);
    pipeline.shutdown().unwrap();
    drop((pipeline, recipe, stage));
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[test]
fn reference_latent_reuse_validates_png_recipe_and_scope_then_evicts_with_main_vision() {
    let mut pipeline = pipeline();
    let host = pipeline.host_account().clone();
    let domain = pipeline.execution.service_preparation_identity.clone();
    let (recipe, stage, text, vision_bytes) = prepared(&pipeline, "cat");
    let key = key();
    let backing = key.backing_bytes(&host).unwrap();
    assert!(backing > key.latent.minimum_storage_bytes().unwrap() as usize);
    let capacity = vision_bytes + backing;
    let cohort = CohortMainVisionReuse::new(&host, domain.clone(), capacity, 1).unwrap();
    let member = |pixel| MainVisionReuseBinding {
        cohort: cohort.clone(),
        encoded: png(&host, pixel),
    };
    let producer = member([13, 57, 91, 255]);
    let survivor = member([13, 57, 91, 255]);
    let different = member([13, 57, 90, 255]);
    assert!(!survivor.encoded.same_region(&producer.encoded));
    assert!(producer
        .lookup_reference(&domain, &producer.encoded, &key, &host, 1)
        .is_err());
    assert!(cohort.try_admit(&host, &domain).unwrap());
    let original = latent(&host, &key);
    // Failed or cancelled before the main vision producer publishes.
    assert!(producer
        .retain_reference(&domain, &producer.encoded, &key, &original, 1)
        .is_err());
    assert!(survivor
        .lookup_reference(&domain, &survivor.encoded, &key, &host, 2)
        .unwrap()
        .is_none());

    let work = request_work(&host);
    pipeline.execution.execution_host = Some(work.account());
    let _ = pipeline
        .execute_vision_inputs(
            &recipe,
            &stage,
            &image(&host, &producer.encoded),
            &text,
            &RequestIdentity::new("request.h3.reference.producer").unwrap(),
            1,
            &mut vec![],
            Some(&producer),
        )
        .unwrap_or_else(|e| panic!("producer visual: {e}"));
    pipeline.execution.execution_host = None;
    work.close().unwrap();

    let output = || {
        host.usage()
            .unwrap()
            .class_allocated_bytes(HostMemoryClass::Output)
    };
    assert_eq!(output(), vision_bytes);
    // No fallback to a parent allocation when the shared output is occupied.
    let blocker = cohort
        .output_account()
        .unwrap()
        .allocate_zeroed(HostMemoryClass::Output, 1)
        .unwrap();
    assert!(producer
        .retain_reference(&domain, &producer.encoded, &key, &original, 1)
        .is_err());
    drop(blocker);
    producer
        .retain_reference(&domain, &producer.encoded, &key, &original, 1)
        .unwrap();
    assert_eq!(output(), capacity);
    assert!(survivor
        .lookup_reference(&domain, &producer.encoded, &key, &host, 2)
        .is_err());
    drop((producer, original));
    assert!(survivor
        .lookup_reference(&Arc::new(()), &survivor.encoded, &key, &host, 2)
        .is_err());
    assert!(different
        .lookup_reference(&domain, &different.encoded, &key, &host, 3)
        .unwrap()
        .is_none());
    for changed in [
        ReferenceLatentKey {
            encoder: "different.encoder".into(),
            ..key.clone()
        },
        ReferenceLatentKey {
            noise: "different.noise".into(),
            ..key.clone()
        },
        ReferenceLatentKey {
            posterior_seed: 43,
            ..key.clone()
        },
        ReferenceLatentKey {
            vae: (16, 64),
            ..key.clone()
        },
        ReferenceLatentKey {
            latent: ResolvedTensorSpec::new(
                vec![1, 3, 1, 1, 4],
                ElementType::F32,
                ResolvedTensorLayout::Contiguous,
            )
            .unwrap(),
            ..key.clone()
        },
    ] {
        assert!(survivor
            .lookup_reference(&domain, &survivor.encoded, &changed, &host, 2)
            .unwrap()
            .is_none());
    }
    let short = host
        .reserve_scope(&[(HostMemoryClass::InputPreprocess, backing - 1)])
        .unwrap();
    assert!(survivor
        .lookup_reference(&domain, &survivor.encoded, &key, &short.account(), 2)
        .is_err());
    drop(short);
    let persistent = host
        .reserve_scope(&[(HostMemoryClass::InputPreprocess, backing)])
        .unwrap();
    let hit = survivor
        .lookup_reference(&domain, &survivor.encoded, &key, &persistent.account(), 2)
        .unwrap()
        .unwrap();
    assert_eq!(hit.tensor(), &key.latent);
    assert_eq!(hit.bytes().class(), HostMemoryClass::InputPreprocess);
    // One-slot replacement under the same grant must free the old backing first.
    let resized = ReferenceLatentKey {
        vae: (16, 64),
        ..key.clone()
    };
    survivor
        .retain_reference(&domain, &survivor.encoded, &resized, &hit, 2)
        .unwrap();
    assert!(survivor
        .lookup_reference(&domain, &survivor.encoded, &key, &host, 2)
        .unwrap()
        .is_none());
    assert_eq!(output(), capacity);
    assert!(different.lookup(&domain, &recipe).unwrap().is_none());
    assert_eq!(output(), 0);
    drop((cohort, survivor, different));
    assert_eq!(&hit.bytes().bytes()[..4], &0x3f80_0001_u32.to_le_bytes());
    drop((persistent, hit));
    pipeline.shutdown().unwrap();
    drop((pipeline, recipe, stage));
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}
