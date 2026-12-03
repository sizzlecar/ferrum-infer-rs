use super::*;
use ferrum_runtime::{HostMemoryClassLimits, HostMemoryLimits, NativeHostMemoryRegistration};
use std::sync::atomic::{AtomicUsize, Ordering};

struct Releases(Arc<AtomicUsize>);

// SAFETY: the test registration does not access the allocation.
unsafe impl NativeHostMemoryRegistration for Releases {
    fn release(&mut self) -> bool {
        self.0.fetch_add(1, Ordering::SeqCst);
        true
    }
}

fn host() -> HostMemoryAccount {
    let bytes = 64 << 10;
    HostMemoryAccount::with_allocation_alignment(
        HostMemoryLimits::new(
            bytes,
            HostMemoryClassLimits {
                input_preprocess_bytes: bytes,
                transfer_staging_bytes: 0,
                output_bytes: 0,
                weight_backing_bytes: 0,
            },
        )
        .unwrap(),
        4096,
    )
    .unwrap()
}

fn cache(
    host: &HostMemoryAccount,
    layers: usize,
    capacity: usize,
) -> PoseBranchCache<HostPoseStorage> {
    PoseBranchCache::new(
        HostPoseStorage::new(
            host.clone(),
            ProgramValueId::new("pose.reproject").unwrap(),
            PoseCacheDtype::Int8ConvRot,
        )
        .packed_windows(),
        layers,
        capacity,
    )
    .unwrap()
}

#[test]
fn directed_layers_share_one_accounted_registration_and_retire_after_the_last_transfer() {
    let host = host();
    let layers = 4;
    let key = PoseWindowKey::new([9; 32], vec![4], 1, 256).unwrap();
    let codes = key.elements();
    let block = PoseCacheDtype::Int8ConvRot.block_bytes(&key).unwrap();
    let logical = block * layers;
    let physical = host.backing_bytes(logical).unwrap();
    let mut too_small = cache(&host, layers, physical - 1);
    assert!(too_small.select(key.clone()).is_err());
    let mut cache = cache(&host, layers, physical);
    let PoseCacheSelection::Miss(fill) = cache.select(key.clone()).unwrap() else {
        panic!()
    };
    let releases = Arc::new(AtomicUsize::new(0));
    let mut registrations = 0;
    let mut writer = fill
        .begin_window_with(|_, bytes| {
            bytes.try_register_native(1, |backing, logical_range| {
                assert_eq!(backing.len(), physical);
                assert_eq!(logical_range.len(), logical);
                registrations += 1;
                Ok(Releases(releases.clone()))
            })?;
            Ok(bytes)
        })
        .unwrap();
    let class = HostMemoryClass::InputPreprocess;
    assert_eq!(host.usage().unwrap().class_allocated_bytes(class), physical);
    assert!(writer.layer_target(1).is_err());
    assert!(writer.complete_layer(0).is_err());
    assert!(writer.commit().is_err());
    for layer in 0..layers {
        let (target, dst_codes, dst_scales) = writer.layer_target(layer).unwrap();
        assert_eq!(target.len(), logical);
        assert_eq!(dst_codes, layer * block..layer * block + codes);
        assert_eq!(dst_scales, layer * block + codes..(layer + 1) * block);
        target.as_mut()[dst_codes].fill(layer as u8);
        target.as_mut()[dst_scales].copy_from_slice(&(layer as f32 + 0.5).to_le_bytes());
        assert!(writer.complete_layer(layer + 1).is_err());
        writer.complete_layer(layer).unwrap();
        assert!(writer.complete_layer(layer).is_err());
    }
    assert!(writer.is_complete());
    assert!(writer.layer_target(layers).is_err());
    writer.finish_window().unwrap();
    writer.commit().unwrap();
    drop(writer);
    assert_eq!(cache.resident_bytes(), physical);
    assert_eq!(host.usage().unwrap().class_allocated_bytes(class), physical);
    let PoseCacheSelection::Hit(hit) = cache.select(key).unwrap() else {
        panic!()
    };
    for layer in 0..layers {
        let encoded = hit.encoded(layer).unwrap();
        assert_eq!(encoded.codes().bytes(), vec![layer as u8; codes]);
        assert_eq!(encoded.scales().bytes(), (layer as f32 + 0.5).to_le_bytes());
        assert_eq!(encoded.codes().backing_bytes(), physical);
    }
    let in_flight = hit.encoded(1).unwrap().scales().retained_region().unwrap();
    let mut failed: Vec<_> = cache
        .into_blocks()
        .filter_map(|b| b.try_retire_native().err())
        .flatten()
        .collect();
    assert_eq!(registrations, 1);
    assert_eq!(releases.load(Ordering::SeqCst), 0);
    assert_eq!(failed.len(), 1);
    let owner = failed.pop().unwrap();
    assert_eq!(owner.len(), logical);
    assert_eq!(host.usage().unwrap().allocated_bytes(), physical);
    drop(in_flight);
    owner.try_retire_native().unwrap();
    assert_eq!(releases.load(Ordering::SeqCst), 1);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[test]
fn cancel_incomplete_directed_readback_withdraws_the_entire_owner() {
    let host = host();
    let key = PoseWindowKey::new([1; 32], vec![1, 2], 1, 256).unwrap();
    let mut cache = cache(&host, 3, 32 << 10);
    let PoseCacheSelection::Miss(fill) = cache.select(key.clone()).unwrap() else {
        panic!()
    };
    let mut writer = fill.begin_window().unwrap();
    writer.layer_target(0).unwrap();
    writer.complete_layer(0).unwrap();
    // The second readback wrote only its codes before the step was cancelled.
    let (target, codes, _) = writer.layer_target(1).unwrap();
    target.as_mut()[codes].fill(3);
    assert!(!writer.is_complete());
    assert!(writer.finish_window().is_err());
    let mut retained = writer.into_uncommitted_blocks();
    assert_eq!(retained.len(), 1);
    assert_eq!(cache.resident_bytes(), 0);
    assert!(matches!(
        cache.select(key).unwrap(),
        PoseCacheSelection::Miss(_)
    ));
    assert!(host.usage().unwrap().allocated_bytes() > 0);
    retained.pop().unwrap().try_retire_native().unwrap();
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}
