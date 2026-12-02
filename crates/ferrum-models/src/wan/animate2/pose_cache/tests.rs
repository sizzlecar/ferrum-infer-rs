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
