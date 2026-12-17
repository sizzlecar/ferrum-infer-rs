//! Installation-local staging for immutable mappings. The current command
//! retains one slot and only a CPU copy into the opposite slot can overlap it.
use super::*;
use crate::ReadOnlyMappedHostMemoryRegion;

const SLOT_BYTES: usize = 32 << 20;
const MIN_CHUNK: usize = 4 << 20;
const MAX_CHUNK: usize = 8 << 20;
const MIN_COPY_PER_LANE: usize = 512 << 10;

impl StaticInitializationPolicy {
    /// Physical charge of one eligible mapped staging owner, including padding.
    /// Both slots together must fit the original staging limit.
    pub fn mapped_upload_slot_backing_bytes(self, alignment: usize) -> Option<usize> {
        let logical = self.mapped_upload_slot_bytes(alignment)?;
        // Both the slot size and eligible alignments are powers of two.
        Some(logical + alignment - 1)
    }

    fn mapped_upload_slot_bytes(self, alignment: usize) -> Option<usize> {
        if !self.double_buffered_mapped_upload()
            || self.maximum_staging_bytes() < (2 * SLOT_BYTES) as u64
            || !alignment.is_power_of_two()
        {
            return None;
        }
        let bytes = if alignment == 1 {
            SLOT_BYTES
        } else {
            SLOT_BYTES.checked_sub(alignment)?
        };
        (bytes >= MAX_CHUNK).then_some(bytes)
    }
}

/// At least one original staging chunk must already cover both slots.
/// A tiny plan cannot acquire a larger Host grant by enabling this policy.
pub(super) fn eligible<R: DeviceRuntime>(
    runtime: &R,
    policy: StaticInitializationPolicy,
    placements: &BTreeMap<WeightId, WeightPlacement>,
) -> bool {
    policy.double_buffered_mapped_upload()
        && policy.maximum_staging_bytes() >= (2 * SLOT_BYTES) as u64
        && runtime.static_weight_source_retention()
            == crate::StaticWeightSourceRetention::FencedCopy
        && runtime.supports_readonly_mapped_static_weight_sources()
        && placements
            .values()
            .any(|p| p.length_bytes >= (2 * SLOT_BYTES) as u64)
}

pub(super) fn chunk_bytes(bytes: usize) -> Option<usize> {
    // Require at least two copies and avoid doubling submission count on
    // larger matrices. Short components keep the direct mapped route.
    if bytes >= SLOT_BYTES {
        Some(MAX_CHUNK)
    } else if bytes >= 2 * MIN_CHUNK {
        Some(MIN_CHUNK)
    } else {
        None
    }
}

pub(super) struct Slots {
    current: ManagedHostBytes,
    alternate: ManagedHostBytes,
    copy_workers: Option<rayon::ThreadPool>,
}

#[derive(Default)]
pub(super) struct Timing {
    pub copies: usize,
    pub stage: Duration,
    pub encode: Duration,
    pub wait: Duration,
}

impl Slots {
    pub(super) fn reserve(
        host: &HostMemoryAccount,
        policy: StaticInitializationPolicy,
    ) -> Result<Option<Self>, HostMemoryError> {
        let Some(bytes) = policy.mapped_upload_slot_bytes(host.allocation_alignment()) else {
            return Ok(None);
        };
        let mut reservations =
            match host.reserve_many(&[(HostMemoryClass::TransferStaging, bytes); 2]) {
                Ok(reservations) => reservations,
                // No slot was acquired or used. A tighter invocation grant still
                // permits the original validated mapped upload.
                Err(HostMemoryError::Capacity { .. } | HostMemoryError::ScopeCapacity { .. }) => {
                    return Ok(None);
                }
                Err(error) => return Err(error),
            };
        let mut allocate = || {
            reservations
                .pop()
                .expect("two reservations")
                .allocate_zeroed()
                .map(|buffer| buffer.freeze())
        };
        Ok(Some(Self {
            current: allocate()?,
            alternate: allocate()?,
            copy_workers: copy_workers(),
        }))
    }

    /// Finish every component before its source group can be released.
    /// No retained slice may be thawed, even after terminal device success.
    pub(super) fn upload<R: DeviceRuntime>(
        self,
        runtime: &Arc<R>,
        stream: &mut Option<R::Stream>,
        mapping: &ReadOnlyMappedHostMemoryRegion,
        chunk: usize,
        mut encode: impl FnMut(
            ManagedHostBytes,
            u64,
        ) -> Result<R::Command, InitializationStepFailure<R>>,
    ) -> Result<(Self, Timing), InitializationStepFailure<R>> {
        let mut timing = Timing::default();
        let mut current = self.current;
        let mut alternate = self.alternate;
        let mut chunks = mapping.bytes().chunks(chunk).peekable();
        let started = Instant::now();
        let copy_workers = self.copy_workers;
        current = refill(
            current,
            chunks.peek().expect("eligible nonempty mapping"),
            copy_workers.as_ref(),
        )
        .map_err(contract_failure)?;
        timing.stage += started.elapsed();
        let mut offset = 0u64;
        while let Some(bytes) = chunks.next() {
            let started = Instant::now();
            let source = current.slice(0..bytes.len()).map_err(|error| {
                InitializationStepFailure::Quiescent(resource_failure(
                    "mapped_staging_slice",
                    error,
                ))
            })?;
            let command = encode(source, offset)?;
            timing.encode += started.elapsed();
            let mut length = bytes.len() as u64;
            let (wait, ready) = submit_pending_with_prefetch(
                runtime,
                stream,
                &mut vec![command],
                &mut length,
                Some(current.clone()),
                || {
                    let Some(next) = chunks.peek() else {
                        return Ok(alternate);
                    };
                    let started = Instant::now();
                    let ready = refill(alternate, next, copy_workers.as_ref())?;
                    timing.stage += started.elapsed();
                    Ok(ready)
                },
            )?;
            timing.wait += wait;
            timing.copies += 1;
            offset += bytes.len() as u64;
            alternate = current;
            current = ready;
        }
        Ok((
            Self {
                current,
                alternate,
                copy_workers,
            },
            timing,
        ))
    }
}

// Use at most four CPU lanes per installation. Native submission and fencing
// stay on the actor. A single-core host or failed worker creation uses memcpy.
fn copy_workers() -> Option<rayon::ThreadPool> {
    let lanes = std::thread::available_parallelism().ok()?.get().min(4);
    if lanes == 1 {
        return None;
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(lanes - 1)
        .thread_name(|index| format!("mapped-upload-{index}"))
        .build()
        .ok()
}

fn copy_range(dst: &mut [u8], src: &[u8], workers: Option<&rayon::ThreadPool>) {
    let Some(pool) = workers.filter(|_| src.len() >= 2 * MIN_COPY_PER_LANE) else {
        return dst.copy_from_slice(src);
    };
    // Let the submitting thread copy a full slice while workers handle the
    // remainder. Even a short final chunk keeps each lane above the minimum.
    let lanes = (pool.current_num_threads() + 1).min(src.len() / MIN_COPY_PER_LANE);
    let bytes = src.len().div_ceil(lanes).next_multiple_of(64);
    let (local_dst, others_dst) = dst.split_at_mut(bytes);
    let (local_src, others_src) = src.split_at(bytes);
    pool.in_place_scope(|scope| {
        for (to, from) in others_dst.chunks_mut(bytes).zip(others_src.chunks(bytes)) {
            scope.spawn(move |_| to.copy_from_slice(from));
        }
        local_dst.copy_from_slice(local_src);
    });
}

fn refill(
    slot: ManagedHostBytes,
    bytes: &[u8],
    workers: Option<&rayon::ThreadPool>,
) -> Result<ManagedHostBytes, VNextError> {
    let mut buffer = slot
        .try_thaw()
        .map_err(|_| VNextError::InvalidExecutionPlan {
            reason: "mapped upload staging owner is still referenced".into(),
        })?;
    copy_range(&mut buffer.as_mut()[..bytes.len()], bytes, workers);
    Ok(buffer.freeze())
}

#[cfg(test)]
mod tests;
