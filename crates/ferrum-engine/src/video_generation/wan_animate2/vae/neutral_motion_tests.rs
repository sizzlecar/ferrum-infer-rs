use super::*;
use ferrum_runtime::{HostMemoryAccount, HostMemoryClassLimits, HostMemoryLimits};

fn host(capacity: usize) -> HostMemoryAccount {
    HostMemoryAccount::new(
        HostMemoryLimits::new(
            capacity,
            HostMemoryClassLimits {
                input_preprocess_bytes: capacity,
                transfer_staging_bytes: capacity,
                output_bytes: capacity,
                weight_backing_bytes: capacity,
            },
        )
        .unwrap(),
    )
}

fn geometry() -> NeutralMotionKey {
    NeutralMotionKey {
        config: WanVaeConfig::new(WanVaeDirection::Encode, 5, 16, 16).unwrap(),
        shape: SpatiotemporalLatentShape::new([1, 16, 2, 2, 2], [1, 1, 1]).unwrap(),
        spatial_attention: Default::default(),
        convolution_workspace_bytes: None,
        reuse_worker: false,
    }
}

#[test]
fn neutral_reuse_is_exact_and_excludes_anchors_and_different_execution_plans() {
    let host = host(8192);
    let key = geometry();
    let mut cache = NeutralMotionCache::default();
    let cancelled = AtomicBool::new(false);
    let encode = |marker| {
        WanLatentBuffer::fill(&host, key.shape, |out| {
            out.fill(marker);
            Ok(())
        })
    };
    drop(
        cache
            .get_or_encode(key, false, &host, 8192, &cancelled, || encode(1.))
            .unwrap(),
    );
    let anchored = cache
        .get_or_encode(key, true, &host, 8192, &cancelled, || encode(-3.))
        .unwrap();
    assert!(anchored.values().iter().all(|&v| v == -3.));
    drop(anchored);
    let cached = cache
        .get_or_encode(key, false, &host, 8192, &cancelled, || {
            panic!("warm neutral sequence was re-encoded")
        })
        .unwrap();
    assert!(cached.values().iter().all(|&v| v == 1.));
    drop(cached);
    for different in [
        NeutralMotionKey {
            reuse_worker: true,
            ..key
        },
        NeutralMotionKey {
            spatial_attention: ferrum_types::SpatialAttentionProfile::CublasF32,
            ..key
        },
        NeutralMotionKey {
            convolution_workspace_bytes: Some(32),
            ..key
        },
        NeutralMotionKey {
            config: WanVaeConfig::new(WanVaeDirection::Encode, 9, 16, 16).unwrap(),
            ..key
        },
    ] {
        let mut recomputed = false;
        let value = cache
            .get_or_encode(different, false, &host, 8192, &cancelled, || {
                recomputed = true;
                encode(5.)
            })
            .unwrap();
        assert!(recomputed);
        assert!(value.values().iter().all(|&v| v == 5.));
    }
    cancelled.store(true, Ordering::Release);
    assert!(cache
        .get_or_encode(key, false, &host, 8192, &cancelled, || panic!())
        .is_err_and(|err| err.downcast_ref::<VideoInputInterruption>().is_some()));
}

#[test]
fn neutral_storage_yields_to_required_host_demand_and_small_limits_skip_caching() {
    let host = host(8192);
    let key = geometry();
    let mut cache = NeutralMotionCache::default();
    let cancelled = AtomicBool::new(false);
    let encode = || WanLatentBuffer::fill(&host, key.shape, |_| Ok(()));
    drop(
        cache
            .get_or_encode(key, false, &host, 1, &cancelled, encode)
            .unwrap(),
    );
    assert_eq!(host.usage().unwrap().allocated_bytes(), 0);
    drop(
        cache
            .get_or_encode(key, false, &host, 8192, &cancelled, encode)
            .unwrap(),
    );
    assert!(host.usage().unwrap().allocated_bytes() > 0);
    let required = host
        .allocate_zeroed(HostMemoryClass::InputPreprocess, 8192)
        .unwrap();
    drop(required);
    assert_eq!(host.usage().unwrap().allocated_bytes(), 0);
    let mut recomputed = false;
    drop(
        cache
            .get_or_encode(key, false, &host, 8192, &cancelled, || {
                recomputed = true;
                encode()
            })
            .unwrap(),
    );
    assert!(recomputed);
    drop(cache);
    assert_eq!(host.usage().unwrap().allocated_bytes(), 0);
}

#[test]
fn alternating_neutral_geometries_reuse_only_what_fits_the_host_budget() {
    use ferrum_models::wan::animate2::conditioning::Animate2LatentLayout;

    let make_key = |width, height, frames| NeutralMotionKey {
        config: WanVaeConfig::new(
            WanVaeDirection::Encode,
            frames as u64,
            height as u64,
            width as u64,
        )
        .unwrap(),
        shape: Animate2LatentLayout::from_video(width, height, frames)
            .unwrap()
            .motion(),
        ..geometry()
    };
    let portrait = make_key(480, 832, 81);
    let landscape = make_key(1024, 576, 121);
    let host = host(128 << 20);
    let cancelled = AtomicBool::new(false);
    let mut cache = NeutralMotionCache::default();
    let mut encodes = Vec::new();
    let portrait_bytes = host
        .backing_bytes(portrait.shape.byte_len::<f32>().unwrap())
        .unwrap();
    let landscape_bytes = host
        .backing_bytes(landscape.shape.byte_len::<f32>().unwrap())
        .unwrap();
    let both = portrait_bytes + landscape_bytes;
    for (key, budget, expected_cache_bytes) in [
        (portrait, both, portrait_bytes),
        (landscape, both, both),
        (portrait, both, both),
        (landscape, both, both),
        (landscape, landscape_bytes, landscape_bytes),
        (portrait, both, both),
    ] {
        let marker = if key == portrait { 1.0 } else { 2.0 };
        let latent = cache
            .get_or_encode(key, false, &host, budget, &cancelled, || {
                encodes.push(key.shape);
                WanLatentBuffer::fill(&host, key.shape, |values| {
                    values.fill(marker);
                    Ok(())
                })
            })
            .unwrap();
        assert!(latent.values().iter().all(|&v| v == marker));
        drop(latent);
        let memory =
            crate::video_generation::memory::VideoMemoryObservation::sample(&host, 0, None, false)
                .unwrap();
        assert_eq!(memory.host.reclaimable_cache_bytes, expected_cache_bytes);
        assert_eq!(memory.host.allocated_bytes, expected_cache_bytes);
    }
    assert_eq!(encodes, [portrait.shape, landscape.shape, portrait.shape]);
}
