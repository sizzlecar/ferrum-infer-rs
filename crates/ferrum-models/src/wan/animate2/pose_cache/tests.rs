use super::*;
use ferrum_runtime::{
    HostMemoryAccount, HostMemoryClass, HostMemoryClassLimits, HostMemoryLimits, ManagedHostTensor,
    ProgramValueId,
};
fn account(bytes: usize) -> HostMemoryAccount {
    HostMemoryAccount::new(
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
    )
}
fn input(host: &HostMemoryAccount, key: &PoseWindowKey, bits: u16) -> ManagedHostTensor {
    let mut owned = host
        .allocate_zeroed(HostMemoryClass::InputPreprocess, key.elements() * 2)
        .unwrap();
    for pair in owned.as_mut().chunks_exact_mut(2) {
        pair.copy_from_slice(&bits.to_le_bytes());
    }
    ManagedHostTensor::new(
        ProgramValueId::new("pose.source").unwrap(),
        key.bf16_spec().unwrap(),
        owned.freeze(),
    )
    .unwrap()
}

#[test]
fn reads_only_complete_per_window_block_inputs_and_refunds_owners() {
    let host = account(1024);
    let key = |source, frames: Vec<_>| PoseWindowKey::new([source; 32], frames, 2, 4).unwrap();
    let first = key(1, vec![2, 3]);
    let next = key(1, vec![3, 4]);
    let mut cache = PoseBranchCache::new(
        HostPoseStorage::bf16(host.clone(), ProgramValueId::new("pose.reproject").unwrap()),
        2,
        128,
    )
    .unwrap();
    let x = input(&host, &first, 0x3f80);
    let y = input(&host, &first, 0xbf00);
    let PoseCacheSelection::Miss(mut fill) = cache.select(first.clone()).unwrap() else {
        panic!()
    };
    assert!(fill.put(1, &x).is_err());
    fill.put(0, &x).unwrap();
    assert!(fill.commit().is_err());
    assert_eq!(cache.resident_bytes(), 0);
    for (window, values) in [(first.clone(), [&x, &y]), (next.clone(), [&y, &x])] {
        let PoseCacheSelection::Miss(mut fill) = cache.select(window).unwrap() else {
            panic!()
        };
        for (index, block) in values.into_iter().enumerate() {
            fill.put(index, block).unwrap();
        }
        fill.commit().unwrap();
    }
    let PoseCacheSelection::Hit(hit) = cache.select(first.clone()).unwrap() else {
        panic!()
    };
    let first_read = hit.take(0).unwrap();
    assert_eq!(first_read.bytes().bytes(), x.bytes().bytes());
    assert_eq!(hit.take(1).unwrap().bytes().bytes(), y.bytes().bytes());
    assert_eq!(first_read.value_id().as_str(), "pose.reproject");
    assert!(hit.take(2).is_err());
    let PoseCacheSelection::Miss(fill) = cache.select(key(2, vec![2, 3])).unwrap() else {
        panic!()
    };
    drop(fill);
    assert!(matches!(
        cache.select(next).unwrap(),
        PoseCacheSelection::Miss(_)
    ));
    assert!(matches!(
        cache.select(first).unwrap(),
        PoseCacheSelection::Hit(_)
    ));
    drop((cache, x, y));
    assert_eq!(host.usage().unwrap().committed_bytes(), 32);
    drop(first_read);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[test]
fn int8_hit_uses_each_tokens_scale_and_inverse_rotation() {
    let host = account(64 << 10);
    let key = PoseWindowKey::new([1; 32], vec![5, 6], 1, 5120).unwrap();
    let port = ProgramValueId::new("value.wan.block.x").unwrap();
    let mut cache = PoseBranchCache::new(
        HostPoseStorage::new(host.clone(), port.clone(), PoseCacheDtype::Int8ConvRot),
        1,
        10248,
    )
    .unwrap();
    let mut backing = host
        .allocate_zeroed(HostMemoryClass::InputPreprocess, key.elements() * 2)
        .unwrap();
    for (i, row) in backing.as_mut().chunks_exact_mut(5120 * 2).enumerate() {
        // A single impulse in each H256 group. Two rows differ by a factor
        // of 1024, so sharing their scale would erase the second row.
        for group in row.chunks_exact_mut(512) {
            group[..2].copy_from_slice(&[0x4000_u16, 0x3b00][i].to_le_bytes());
        }
    }
    let x = ManagedHostTensor::new(port, key.bf16_spec().unwrap(), backing.freeze()).unwrap();
    let PoseCacheSelection::Miss(mut miss) = cache.select(key.clone()).unwrap() else {
        panic!()
    };
    miss.put(0, &x).unwrap();
    miss.commit().unwrap();
    assert_eq!(cache.resident_bytes(), 10248);
    let PoseCacheSelection::Hit(hit) = cache.select(key).unwrap() else {
        panic!()
    };
    let encoded = hit.encoded(0).unwrap();
    assert_eq!((encoded.codes().len(), encoded.scales().len()), (10240, 8));
    assert_eq!(
        encoded.codes().backing_bytes(),
        encoded.scales().backing_bytes()
    );
    assert_eq!((encoded.rows(), encoded.width()), (2, 5120));
    let read = hit.take(0).unwrap();
    assert_eq!(read.bytes().bytes(), x.bytes().bytes());
    drop((read, encoded, x, cache));
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[test]
fn retained_readback_storage_charges_both_aligned_owners_and_retires_them_independently() {
    let limit = 64 << 10;
    let host = HostMemoryAccount::with_allocation_alignment(
        HostMemoryLimits::new(
            limit,
            HostMemoryClassLimits {
                input_preprocess_bytes: limit,
                transfer_staging_bytes: 0,
                output_bytes: 0,
                weight_backing_bytes: 0,
            },
        )
        .unwrap(),
        64,
    )
    .unwrap();
    let key = PoseWindowKey::new([4; 32], vec![1], 1, 256).unwrap();
    let store = || {
        HostPoseStorage::new(
            host.clone(),
            ProgramValueId::new("pose.input").unwrap(),
            PoseCacheDtype::Int8ConvRot,
        )
        .retain_packed_readbacks()
    };
    let physical = host.backing_bytes(256).unwrap() + host.backing_bytes(4).unwrap();
    assert_eq!(store().block_bytes(&key).unwrap(), physical);
    let mut small = PoseBranchCache::new(store(), 1, physical - 1).unwrap();
    assert!(small.select(key.clone()).is_err());
    let mut cache = PoseBranchCache::new(store(), 1, physical).unwrap();
    let x = input(&host, &key, 0x3f80);
    let PoseCacheSelection::Miss(mut fill) = cache.select(key.clone()).unwrap() else {
        panic!()
    };
    fill.put(0, &x).unwrap();
    fill.commit().unwrap();
    let PoseCacheSelection::Hit(hit) = cache.select(key).unwrap() else {
        panic!()
    };
    let codes = hit.encoded(0).unwrap().codes().clone();
    assert!(hit.take(0).is_ok());
    drop(x);
    assert_eq!(host.usage().unwrap().allocated_bytes(), physical);
    let mut retained = cache
        .into_blocks()
        .next()
        .unwrap()
        .try_retire_native()
        .unwrap_err();
    assert_eq!(retained.len(), 1);
    assert!(retained[0].same_region(&codes));
    assert_eq!(
        host.usage().unwrap().allocated_bytes(),
        codes.backing_bytes()
    );
    drop(codes);
    retained.pop().unwrap().try_retire_native().unwrap();
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[test]
fn upload_slots_only_transfer_the_retained_cache_dtype_and_publish_bf16() {
    let key = PoseWindowKey::new([7; 32], vec![0, 4], 3, 256).unwrap();
    for dtype in [PoseCacheDtype::Bf16, PoseCacheDtype::Int8ConvRot] {
        let (family, _) = PoseUploadPlan::new(&key, dtype).unwrap().prepare().unwrap();
        assert!(matches!(
            family.weights(),
            ferrum_runtime::ModelWeights::None
        ));
        assert_eq!(family.program().outputs().len(), 1);
        let out = &family.program().outputs()[0];
        assert_eq!(
            family.numerical_profile().boundaries[out],
            ElementType::Bf16
        );
        let ports = family.program().input_tensor_specs();
        match dtype {
            PoseCacheDtype::Bf16 => {
                assert_eq!(ports.len(), 1);
                assert_eq!(
                    ports.values().next().unwrap().element_type,
                    ElementType::Bf16
                );
            }
            PoseCacheDtype::Int8ConvRot => {
                assert_eq!(ports.len(), 2);
                assert_eq!(
                    ports[&ProgramValueId::new(CODES).unwrap()].dimensions,
                    [6, 256]
                );
                assert_eq!(ports[&ProgramValueId::new(SCALES).unwrap()].dimensions, [6]);
            }
        }
    }
}

#[test]
fn incomplete_and_evicted_windows_transfer_their_actual_owners_for_retirement() {
    let host = account(128);
    let key = |frame| PoseWindowKey::new([42; 32], vec![frame], 2, 4).unwrap();
    let mut cache = PoseBranchCache::new(
        HostPoseStorage::bf16(host.clone(), ProgramValueId::new("pose.project").unwrap()),
        2,
        32,
    )
    .unwrap();
    let x = input(&host, &key(1), 0x3f80);
    let PoseCacheSelection::Miss(mut partial) = cache.select(key(1)).unwrap() else {
        panic!()
    };
    partial.put(0, &x).unwrap();
    assert!(!partial.is_complete());
    let abandoned = partial.into_uncommitted_blocks();
    assert_eq!(abandoned.len(), 1);
    abandoned
        .into_iter()
        .next()
        .unwrap()
        .try_retire_native()
        .unwrap();
    assert_eq!(cache.resident_bytes(), 0);
    let PoseCacheSelection::Miss(mut fill) = cache.select(key(1)).unwrap() else {
        panic!()
    };
    fill.put(0, &x).unwrap();
    fill.put(1, &x).unwrap();
    fill.commit().unwrap();
    assert!(cache.take_evictions(&key(1)).unwrap().is_empty());
    let evicted = cache.take_evictions(&key(2)).unwrap();
    assert_eq!(evicted.len(), 2);
    assert_eq!(cache.resident_bytes(), 0);
    assert!(host.usage().unwrap().allocated_bytes() > x.bytes().backing_bytes());
    for b in evicted {
        b.try_retire_native().unwrap();
    }
    assert_eq!(
        host.usage().unwrap().allocated_bytes(),
        x.bytes().backing_bytes()
    );
}
