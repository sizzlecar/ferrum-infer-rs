use super::*;
use crate::test_support::resource_support::{
    configured_driver, isolated_static_initialization_plan, transaction,
};
use crate::{
    HostMemoryClassLimits, HostMemoryLimits, ImmutableFileMappedHostMemory,
    RetainedHostMemoryRegion, StableHostMemory,
};
use std::io::{Seek, SeekFrom, Write};

const PAGE: usize = 4096;
const PAIR: usize = 2 * (SLOT_BYTES - 1);

#[test]
fn mapped_copy_handles_unaligned_partial_slices_and_disjoint_tail() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    let src: Vec<u8> = (0..=250).cycle().take(MAX_CHUNK + 32).collect();
    for n in [
        2 * MIN_COPY_PER_LANE - 1,
        2 * MIN_COPY_PER_LANE,
        3 * MIN_COPY_PER_LANE + 5,
        MIN_CHUNK - 1,
        MIN_CHUNK,
        MIN_CHUNK + 17,
        MAX_CHUNK,
    ] {
        for workers in [None, Some(&pool)] {
            let mut out = vec![255; n + 2];
            copy_range(&mut out[1..=n], &src[3..3 + n], workers);
            assert_eq!(&out[1..=n], &src[3..3 + n]);
            assert_eq!((out[0], out[n + 1]), (255, 255));
        }
    }
}

fn policy() -> StaticInitializationPolicy {
    StaticInitializationPolicy::new((2 * SLOT_BYTES) as u64, 1)
        .unwrap()
        .with_double_buffered_mapped_upload()
}

fn host() -> HostMemoryAccount {
    HostMemoryAccount::with_allocation_alignment(
        HostMemoryLimits::new(
            PAIR,
            HostMemoryClassLimits {
                input_preprocess_bytes: 0,
                transfer_staging_bytes: PAIR,
                output_bytes: 0,
                weight_backing_bytes: 0,
            },
        )
        .unwrap(),
        PAGE,
    )
    .unwrap()
}

struct Mapping {
    path: std::path::PathBuf,
    map: Option<memmap2::Mmap>,
}
impl Drop for Mapping {
    fn drop(&mut self) {
        drop(self.map.take());
        std::fs::remove_file(&self.path).unwrap();
    }
}
// SAFETY: the private file is closed for writing before mapping. It cannot
// change and is removed only after the last immutable owner unmaps it.
unsafe impl StableHostMemory for Mapping {
    fn stable_bytes(&self) -> &[u8] {
        self.map.as_ref().unwrap()
    }
}
// SAFETY: this is an actual read-only file mapping with the lifetime above.
unsafe impl ImmutableFileMappedHostMemory for Mapping {}

fn mapping() -> ReadOnlyMappedHostMemoryRegion {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "ferrum-mapped-staging-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let mut writer = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    // Exercise nonzero mapping offsets, distinct chunks, a short tail and
    // unaligned input. A sparse file avoids allocating any model payload.
    let length = 2 * MIN_CHUNK + 16;
    writer.set_len((length + 7) as u64).unwrap();
    for (i, offset) in [0, MIN_CHUNK, 2 * MIN_CHUNK, length - 1]
        .into_iter()
        .enumerate()
    {
        writer.seek(SeekFrom::Start((offset + 3) as u64)).unwrap();
        writer.write_all(&[0x71 + i as u8]).unwrap();
    }
    drop(writer);
    let file = std::fs::File::open(&path).unwrap();
    // SAFETY: no writable handles remain. Mapping owns the file lifetime.
    let map = unsafe { memmap2::Mmap::map(&file) }.unwrap();
    let owner = Arc::new(Mapping {
        path,
        map: Some(map),
    });
    RetainedHostMemoryRegion::new_readonly_file_mapping(owner, 3, length)
        .unwrap()
        .readonly_file_mapping()
        .unwrap()
}

#[test]
fn mapped_upload_needs_explicit_budget_and_two_aligned_slots_in_one_scope() {
    let original = StaticInitializationPolicy::new((2 * SLOT_BYTES) as u64, 1).unwrap();
    assert!(!original.double_buffered_mapped_upload());
    assert_eq!(original.mapped_upload_slot_backing_bytes(PAGE), None);
    let short = StaticInitializationPolicy::new((2 * SLOT_BYTES - 1) as u64, 1)
        .unwrap()
        .with_double_buffered_mapped_upload();
    assert_eq!(short.mapped_upload_slot_backing_bytes(PAGE), None);
    assert_eq!(policy().mapped_upload_slot_backing_bytes(3), None);
    assert_eq!(chunk_bytes(2 * MIN_CHUNK - 1), None);
    assert_eq!(chunk_bytes(2 * MIN_CHUNK), Some(MIN_CHUNK));
    assert_eq!(chunk_bytes(SLOT_BYTES), Some(MAX_CHUNK));
    let parent = host();
    let scope = parent
        .reserve_scope(&[(HostMemoryClass::TransferStaging, PAIR - 1)])
        .unwrap();
    assert!(Slots::reserve(&scope.account(), policy())
        .unwrap()
        .is_none());
    assert_eq!(parent.usage().unwrap().allocated_bytes(), 0);
    scope.close().unwrap();
    let scope = parent
        .reserve_scope(&[(HostMemoryClass::TransferStaging, PAIR)])
        .unwrap();
    let slots = Slots::reserve(&scope.account(), policy()).unwrap().unwrap();
    assert_eq!(
        slots.current.backing_bytes(),
        policy().mapped_upload_slot_backing_bytes(PAGE).unwrap()
    );
    assert_eq!(
        slots.alternate.backing_bytes(),
        slots.current.backing_bytes()
    );
    assert_eq!(parent.usage().unwrap().allocated_bytes(), PAIR);
    drop(slots);
    scope.close().unwrap();
    assert_eq!(parent.usage().unwrap().committed_bytes(), 0);
}

#[test]
fn mapped_upload_checks_every_interval_and_never_overwrites_a_retained_alias() {
    let (_, plan) = isolated_static_initialization_plan();
    let (driver, trace) = configured_driver(&plan, &[], &[]);
    let runtime = driver.runtime();
    let mut stream = Some(runtime.create_stream().unwrap());
    let host = host();
    let mapping = mapping();
    let chunk = chunk_bytes(mapping.length_bytes()).unwrap();
    let slots = Slots::reserve(&host, policy()).unwrap().unwrap();
    let mut addresses = Vec::new();
    let mut covered = 0;
    let (slots, timing) = slots
        .upload(runtime, &mut stream, &mapping, chunk, |bytes, offset| {
            assert_eq!(offset as usize, covered);
            assert_eq!(bytes.class(), HostMemoryClass::TransferStaging);
            assert_eq!(
                bytes.bytes(),
                &mapping.bytes()[covered..covered + bytes.len()]
            );
            addresses.push(bytes.bytes().as_ptr());
            covered += bytes.len();
            Ok(())
        })
        .unwrap_or_else(|_| panic!("mapped upload failed"));
    assert_eq!(covered, mapping.length_bytes());
    assert_eq!(timing.copies, 3);
    assert_ne!(addresses[0], addresses[1]);
    assert_eq!(addresses[0], addresses[2]);
    assert_eq!(host.usage().unwrap().allocated_bytes(), PAIR);
    let mut held = None;
    let result = slots.upload(runtime, &mut stream, &mapping, chunk, |bytes, offset| {
        if offset == 0 {
            held = Some(bytes);
        }
        Ok(())
    });
    assert!(matches!(
        result,
        Err(InitializationStepFailure::Quiescent(_))
    ));
    assert_eq!(trace.lock().unwrap().submit_calls, 5);
    assert_eq!(held.as_ref().unwrap().bytes(), &mapping.bytes()[..chunk]);
    drop(held);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[test]
fn mapped_upload_indeterminate_fence_keeps_only_the_submitted_slot_until_recovery() {
    let (_, plan) = isolated_static_initialization_plan();
    let (driver, trace) = configured_driver(&plan, &[], &[]);
    let runtime = Arc::clone(driver.runtime());
    let committed = transaction(&plan, driver, "mapped-staging-recovery")
        .reserve()
        .unwrap()
        .commit()
        .unwrap();
    let mut stream = Some(runtime.create_stream().unwrap());
    let host = host();
    let mapping = mapping();
    let slots = Slots::reserve(&host, policy()).unwrap().unwrap();
    trace.lock().unwrap().static_fence_indeterminate = true;
    let unknown = slots
        .upload(&runtime, &mut stream, &mapping, MIN_CHUNK, |_, _| Ok(()))
        .err()
        .expect("an unknown fence cannot publish the installation");
    drop(mapping);
    let failure = StaticInitializationFailure::new(committed, unknown);
    assert!(failure.is_indeterminate());
    assert_eq!(host.usage().unwrap().allocated_bytes(), PAIR / 2);
    trace.lock().unwrap().synchronize_failures = 1;
    let failure = failure
        .recover()
        .err()
        .expect("the original stream is not quiescent");
    assert_eq!(host.usage().unwrap().allocated_bytes(), PAIR / 2);
    drop(failure.recover().unwrap());
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}
