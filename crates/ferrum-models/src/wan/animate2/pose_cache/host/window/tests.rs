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

fn write_layer(writer: &mut HostPoseWindowFill<'_>, index: usize, marker: u8) {
    let (buf, codes, scales) = writer.layer_target(index).unwrap();
    buf.as_mut()[codes].fill(marker);
    buf.as_mut()[scales].fill(marker + 1);
    writer.complete_layer(index).unwrap();
}

#[test]
fn upcoming_window_is_accounted_once_and_committed_under_its_actual_key() {
    let host = host();
    let a = PoseWindowKey::new([7; 32], vec![0], 1, 256).unwrap();
    let b = PoseWindowKey::new([8; 32], vec![1, 2], 1, 256).unwrap();
    let layers = 2;
    let physical = |key: &PoseWindowKey| {
        host.backing_bytes(layers * PoseCacheDtype::Int8ConvRot.block_bytes(key).unwrap())
            .unwrap()
    };
    let capacity = physical(&a) + physical(&b);
    let mut cache = cache(&host, layers, capacity);
    let PoseCacheSelection::Miss(fill) = cache.select(a.clone()).unwrap() else {
        panic!()
    };
    let mut writer = fill.begin_window().unwrap();
    assert!(writer.next_window_preparation(0..1).is_none());
    assert!(writer.next_window_preparation(2..2).is_none());
    assert!(writer.next_window_preparation(1..100).is_none());
    let plan = writer.next_window_preparation(1..3).unwrap();
    assert!(writer.next_window_preparation(1..3).is_none());
    let registrations = Arc::new(AtomicUsize::new(0));
    let releases = Arc::new(AtomicUsize::new(0));
    let (ready, registered) = std::sync::mpsc::sync_channel(0);
    let (resume, computing) = std::sync::mpsc::sync_channel(0);
    let task = {
        let registrations = registrations.clone();
        let releases = releases.clone();
        std::thread::spawn(move || {
            plan.prepare_with(|_, bytes| {
                bytes.try_register_native(1, |_, _| -> Result<_, WindowAllocationError> {
                    registrations.fetch_add(1, Ordering::SeqCst);
                    ready.send(()).unwrap();
                    computing.recv().unwrap();
                    Ok(Releases(releases))
                })?;
                Ok(())
            })
        })
    };
    registered.recv().unwrap();
    assert_eq!(host.usage().unwrap().allocated_bytes(), capacity);
    for i in 0..layers {
        write_layer(&mut writer, i, 8);
    }
    writer.commit().unwrap();
    drop(writer);
    resume.send(()).unwrap();
    let prepared = task.join().unwrap().unwrap();
    assert_eq!(cache.resident_bytes(), physical(&a));
    assert!(prepared.matches(&b));
    let mut prepared = prepared.claim().unwrap();
    let PoseCacheSelection::Miss(fill) = cache.select(b.clone()).unwrap() else {
        panic!()
    };
    let mut writer = fill.begin_prepared_window(&mut prepared).unwrap();
    assert!(prepared.is_none());
    assert!(writer.next_window_preparation(0..1).is_none());
    assert!(writer.next_window_preparation(3..4).is_none()); // Would require eviction.
    for i in 0..layers {
        write_layer(&mut writer, i, 10 + i as u8);
    }
    writer.commit().unwrap();
    drop(writer);
    assert_eq!(cache.resident_bytes(), capacity);
    assert_eq!(host.usage().unwrap().allocated_bytes(), capacity);
    let PoseCacheSelection::Hit(hit) = cache.select(b.clone()).unwrap() else {
        panic!()
    };
    for i in 0..layers {
        let data = hit.encoded(i).unwrap();
        assert_eq!(data.codes().bytes(), vec![10 + i as u8; b.elements()]);
        assert_eq!(data.scales().bytes(), vec![11 + i as u8; b.rows() * 4]);
    }
    assert_eq!(registrations.load(Ordering::SeqCst), 1);
    for owner in cache.into_blocks() {
        owner.try_retire_native().unwrap();
    }
    assert_eq!(releases.load(Ordering::SeqCst), 1);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[test]
fn failed_or_unused_preparation_preserves_selection_and_refunds_native_owner() {
    let host = host();
    let key = PoseWindowKey::new([7; 32], vec![0], 1, 256).unwrap();
    let mut cache = cache(&host, 2, 32 << 10);
    let PoseCacheSelection::Miss(fill) = cache.select(key.clone()).unwrap() else {
        panic!()
    };
    let mut writer = fill.begin_window().unwrap();
    let one = host.usage().unwrap().allocated_bytes();
    let plan = writer.next_window_preparation(2..4).unwrap();
    let Err(error) = plan.prepare_with(|_, _| Err(HostMemoryError::Poisoned.into())) else {
        panic!("poisoned Host account must stop registration");
    };
    assert!(!error.is_temporary_capacity());
    assert!(matches!(
        error.source,
        WindowAllocationError::Host(HostMemoryError::Poisoned)
    ));
    assert_eq!(host.usage().unwrap().allocated_bytes(), one);
    for owner in writer.into_uncommitted_blocks() {
        owner.try_retire_native().unwrap();
    }
    let PoseCacheSelection::Miss(fill) = cache.select(key.clone()).unwrap() else {
        panic!()
    };
    let mut writer = fill.begin_window().unwrap();
    let plan = writer.next_window_preparation(2..4).unwrap();
    let releases = Arc::new(AtomicUsize::new(0));
    let future = plan
        .prepare_with(|_, bytes| {
            bytes.try_register_native(1, |_, _| {
                Ok::<_, WindowAllocationError>(Releases(releases.clone()))
            })?;
            Ok(())
        })
        .unwrap();
    assert!(!future.matches(&key));
    for owner in writer.into_uncommitted_blocks() {
        owner.try_retire_native().unwrap();
    }
    assert_eq!(cache.resident_bytes(), 0);
    let mut pending = future.claim().unwrap();
    let mut other = self::cache(&host, 2, 32 << 10);
    let matching_frames = PoseWindowKey::new([8; 32], vec![2, 3], 1, 256).unwrap();
    let PoseCacheSelection::Miss(foreign) = other.select(matching_frames).unwrap() else {
        panic!()
    };
    assert!(foreign.begin_prepared_window(&mut pending).is_err());
    let PoseCacheSelection::Miss(wrong) = cache.select(key).unwrap() else {
        panic!()
    };
    assert!(wrong.begin_prepared_window(&mut pending).is_err());
    pending
        .take()
        .unwrap()
        .into_retirement()
        .try_retire_native()
        .unwrap();
    assert_eq!(releases.load(Ordering::SeqCst), 1);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[test]
fn exhausted_host_budget_defers_the_next_window_without_displacing_current() {
    let host = host();
    let mut cache = cache(&host, 2, 32 << 10);
    let key = PoseWindowKey::new([1; 32], vec![0], 1, 256).unwrap();
    let PoseCacheSelection::Miss(fill) = cache.select(key).unwrap() else {
        panic!()
    };
    let mut writer = fill.begin_window().unwrap();
    let current = host.usage().unwrap().allocated_bytes();
    let reserved = host
        .reserve(HostMemoryClass::InputPreprocess, 52 << 10)
        .unwrap();
    let planned = writer.next_window_preparation(1..3).unwrap();
    let Err(pressure) = planned.prepare() else {
        panic!("speculative window exceeded the shared Host limit")
    };
    assert!(pressure.is_temporary_capacity());
    drop(pressure);
    assert_eq!(host.usage().unwrap().allocated_bytes(), current);
    drop(reserved);
    for i in 0..2 {
        write_layer(&mut writer, i, 5);
    }
    writer.commit().unwrap();
    drop(writer);
    let next = PoseWindowKey::new([2; 32], vec![1, 2], 1, 256).unwrap();
    let PoseCacheSelection::Miss(fill) = cache.select(next).unwrap() else {
        panic!()
    };
    for owner in fill
        .begin_window()
        .unwrap()
        .into_uncommitted_blocks()
        .into_iter()
        .chain(cache.into_blocks())
    {
        owner.try_retire_native().unwrap();
    }
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[test]
fn preparation_error_owns_registered_backing_until_all_other_views_retire() {
    let host = host();
    let mut cache = cache(&host, 2, 32 << 10);
    let key = PoseWindowKey::new([5; 32], vec![0], 1, 256).unwrap();
    let PoseCacheSelection::Miss(fill) = cache.select(key).unwrap() else {
        panic!()
    };
    let mut writer = fill.begin_window().unwrap();
    let plan = writer.next_window_preparation(1..3).unwrap();
    let releases = Arc::new(AtomicUsize::new(0));
    let mut readback_view = None;
    let Err(failure) = plan.prepare_with(|_, bytes| {
        bytes.try_register_native(4, |_, _| {
            Ok::<_, WindowAllocationError>(Releases(releases.clone()))
        })?;
        readback_view = Some(bytes.clone());
        Ok(())
    }) else {
        panic!("shared registered storage was published as writable")
    };
    assert!(!failure.is_temporary_capacity());
    for block in writer.into_uncommitted_blocks() {
        block.try_retire_native().unwrap();
    }
    drop(readback_view);
    assert!(host.usage().unwrap().committed_bytes() > 0);
    assert_eq!(releases.load(Ordering::SeqCst), 0);
    drop(failure);
    assert_eq!(releases.load(Ordering::SeqCst), 1);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[test]
fn foreground_rotary_can_reclaim_an_unpublished_window_and_both_misses_still_commit() {
    use crate::wan::{animate2::block::WanWindowRotary, rope::WanPatchGrid};
    let host = host();
    let mut cache = cache(&host, 2, 32 << 10);
    let key = PoseWindowKey::new([1; 32], vec![0], 1, 256).unwrap();
    let PoseCacheSelection::Miss(fill) = cache.select(key).unwrap() else {
        panic!()
    };
    let mut writer = fill.begin_window().unwrap();
    let other = host
        .reserve(HostMemoryClass::InputPreprocess, 36 << 10)
        .unwrap();
    let pose = WanPatchGrid {
        frames: 1,
        height: 1,
        width: 1,
    };
    let generation = WanPatchGrid { frames: 2, ..pose };
    let rotary = || WanWindowRotary::new(&host, generation, Some(pose));
    let releases = Arc::new(AtomicUsize::new(0));
    let future = writer
        .next_window_preparation(1..3)
        .unwrap()
        .prepare_with(|_, bytes| {
            bytes.try_register_native(1, |_, _| {
                Ok::<_, WindowAllocationError>(Releases(releases.clone()))
            })
        })
        .unwrap();
    assert!(future.physical_bytes() > 0);
    let foreground = rotary().unwrap();
    assert_eq!(future.physical_bytes(), 0);
    assert_eq!(releases.load(Ordering::SeqCst), 1);
    drop(foreground);
    for i in 0..2 {
        write_layer(&mut writer, i, 1);
    }
    writer.commit().unwrap();
    drop(writer);
    drop(other);
    let next = PoseWindowKey::new([2; 32], vec![1, 2], 1, 256).unwrap();
    let PoseCacheSelection::Miss(fill) = cache.select(next).unwrap() else {
        panic!()
    };
    let mut admitted = future.claim().unwrap();
    assert!(admitted.is_none());
    let mut writer = fill.begin_prepared_window(&mut admitted).unwrap();
    let _foreground = rotary().unwrap();
    for i in 0..2 {
        write_layer(&mut writer, i, 2);
    }
    writer.commit().unwrap();
    drop(writer);
    drop(_foreground);
    for block in cache.into_blocks() {
        block.try_retire_native().unwrap();
    }
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[test]
fn unconfirmed_pressure_retirement_keeps_charge_and_original_native_owner() {
    struct RefuseOnce(bool);
    // SAFETY: no device work or access. The first release models an unconfirmed unregister.
    unsafe impl NativeHostMemoryRegistration for RefuseOnce {
        fn release(&mut self) -> bool {
            std::mem::replace(&mut self.0, true)
        }
    }
    let host = host();
    let mut cache = cache(&host, 2, 32 << 10);
    let key = PoseWindowKey::new([1; 32], vec![0], 1, 256).unwrap();
    let PoseCacheSelection::Miss(fill) = cache.select(key).unwrap() else {
        panic!()
    };
    let mut writer = fill.begin_window().unwrap();
    let future = writer
        .next_window_preparation(1..3)
        .unwrap()
        .prepare_with(|_, bytes| {
            bytes.try_register_native(1, |_, _| Ok::<_, WindowAllocationError>(RefuseOnce(false)))
        })
        .unwrap();
    assert!(host
        .reserve(HostMemoryClass::InputPreprocess, 48 << 10)
        .is_err());
    let retained = future.physical_bytes();
    assert!(retained > 0);
    let Err(failure) = future.finish_registration() else {
        panic!("unregister failure was discarded")
    };
    assert!(!failure.is_temporary_capacity());
    let WindowAllocationError::Unregister(owner) = failure.source else {
        panic!()
    };
    assert_eq!(owner.backing_bytes(), retained);
    // Retained until explicit recovery confirms unregister.
    owner.try_retire_native().unwrap();
    for block in writer.into_uncommitted_blocks() {
        block.try_retire_native().unwrap();
    }
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[test]
fn first_window_plan_uses_b_physical_extent_without_reserving_or_publishing_anything() {
    use crate::wan::animate2::{
        conditioning::Animate2LatentLayout,
        sampling::{WanContextWindow, WanSamplingConfig},
        BLOCKS, WIDTH,
    };
    let host = host();
    let config = WanSamplingConfig {
        context_window: Some(WanContextWindow {
            length: 9,
            overlap: 3,
        }),
        ..Default::default()
    };
    let first = || {
        config
            .first_pose_window(
                Animate2LatentLayout::from_video(1024, 576, 121).unwrap(),
                0.0,
                1.0,
            )
            .unwrap()
            .unwrap()
    };
    let length = 8 * 2304 * (WIDTH as usize + 4) * BLOCKS;
    let limit = host.backing_bytes(length).unwrap();
    let rejected = cache(&host, BLOCKS, limit - 1);
    assert!(rejected
        .first_window_preparation(first(), WIDTH as usize)
        .is_none());
    let normal = cache(&host, BLOCKS, limit);
    let plan = normal
        .first_window_preparation(first(), WIDTH as usize)
        .unwrap();
    assert_eq!(plan.length, length);
    assert_eq!(plan.physical, limit);
    assert_eq!(normal.resident_bytes(), 0);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}
