//! Optional backing that ordinary Host admission may withdraw until the producer claims it.
use super::*;
use std::sync::Weak;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Admission {
    Required,
    Speculative,
}

#[derive(Debug, Default)]
enum Status {
    #[default]
    Empty,
    Ready(ManagedHostBuffer),
    Unconfirmed(ManagedHostBytes),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Purpose {
    Speculative,
    ReusableCache,
}

#[derive(Debug)]
pub(super) struct Entry {
    purpose: Purpose,
    class: HostMemoryClass,
    origin: Option<u64>,
    slot: Weak<Slot>,
}

#[derive(Debug, Default)]
struct Slot {
    status: Mutex<Status>,
}

impl Entry {
    fn can_refund(
        &self,
        state: &State,
        caller: &HostMemoryAccount,
        error: &HostMemoryError,
    ) -> bool {
        let target_scope = self.origin.and_then(|id| {
            if state.scopes.contains_key(&id) {
                Some(id)
            } else {
                state.scope_refunds.get(&id).map(|refund| refund.target)
            }
        });
        match error {
            HostMemoryError::Capacity { scope, .. } => {
                target_scope.is_none()
                    && (*scope == HostMemoryPressureScope::Total
                        || *scope == HostMemoryPressureScope::Class(self.class))
            }
            HostMemoryError::ScopeCapacity {
                class, requested, ..
            } => {
                *class == self.class
                    && target_scope.is_some_and(|id| {
                        caller.1.as_ref().is_some_and(|scope| scope.id == id)
                            && state.scopes.get(&id).is_some_and(|scope| {
                                *requested <= scope.capacity.classes[self.class.index()]
                            })
                    })
            }
            _ => false,
        }
    }
}

impl Slot {
    fn withdraw(&self) {
        let mut status = self
            .status
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *status = match std::mem::take(&mut *status) {
            Status::Ready(buffer) => match buffer.freeze().try_retire_native() {
                Ok(()) => Status::Empty,
                Err(owner) => Status::Unconfirmed(owner),
            },
            other => other,
        };
    }
}

/// Owns an unpublished allocation. No view can be used for native work until claim succeeds.
pub struct ReclaimableHostBuffer {
    slot: Arc<Slot>,
}

impl Drop for ReclaimableHostBuffer {
    fn drop(&mut self) {
        // Keep the weak ledger entry upgradeable until an abandoned target actually refunds.
        // An unconfirmed release retains the ordinary native failure/closed-account behavior.
        self.slot.withdraw();
    }
}

impl ReclaimableHostBuffer {
    pub fn retained_bytes(&self) -> usize {
        match &*self
            .slot
            .status
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            Status::Empty => 0,
            Status::Ready(b) => b.charge.bytes,
            Status::Unconfirmed(b) => b.backing_bytes(),
        }
    }

    /// Copy into an unpublished buffer while it remains available. Required Host
    /// admission may withdraw it between chunks; `false` discards all prior writes.
    pub fn write_at(&self, offset: usize, bytes: &[u8]) -> Result<bool, HostMemoryError> {
        let end = offset
            .checked_add(bytes.len())
            .ok_or(HostMemoryError::InvalidSlice)?;
        let mut position = offset;
        loop {
            let mut status = self
                .slot
                .status
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let buffer = match &mut *status {
                Status::Empty => return Ok(false),
                Status::Unconfirmed(_) => return Err(HostMemoryError::IncompatibleBacking),
                Status::Ready(buffer) => buffer,
            };
            if end > buffer.len() {
                return Err(HostMemoryError::InvalidSlice);
            }
            // Release the slot regularly even when a caller supplies a large slice.
            let count = (end - position).min(8 << 10);
            buffer.as_mut()[position..position + count]
                .copy_from_slice(&bytes[position - offset..position - offset + count]);
            position += count;
            if position == end {
                return Ok(true);
            }
        }
    }

    /// Report the first unconfirmed withdrawal without promoting a still-reclaimable target.
    pub fn unconfirmed_retirement(&self) -> Option<ManagedHostBytes> {
        match &*self
            .slot
            .status
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            Status::Unconfirmed(owner) => Some(owner.clone()),
            _ => None,
        }
    }

    /// Transfer the exclusive allocation, or None when higher-priority admission retired it.
    /// A failed unregister always returns the original charged native owner.
    pub fn claim(self) -> Result<Option<ManagedHostBuffer>, ManagedHostBytes> {
        let mut status = self
            .slot
            .status
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let claimed = std::mem::take(&mut *status);
        drop(status);
        match claimed {
            Status::Empty => Ok(None),
            Status::Ready(b) => Ok(Some(b)),
            Status::Unconfirmed(b) => Err(b),
        }
    }
}

impl HostMemoryAccount {
    /// Allocate and initialize unpublished, revocable storage. The initializer may register the
    /// buffer with a driver, but must not use ordinary Host admission or submit device work.
    /// Ordinary allocation can wait for this registration's own retirement under pressure.
    pub fn prepare_reclaimable_buffer<E: From<HostMemoryError>>(
        &self,
        class: HostMemoryClass,
        bytes: usize,
        initialize: impl FnOnce(&ManagedHostBytes) -> Result<(), E>,
        shared_error: impl FnOnce(ManagedHostBytes) -> E,
    ) -> Result<ReclaimableHostBuffer, E> {
        self.prepare_reclaimable(class, bytes, Purpose::Speculative, initialize, shared_error)
    }

    /// Retain a pageable copy for reuse across requests. Foreground admission may
    /// withdraw the backing during the copy or before its next use.
    pub fn cache_reclaimable_bytes(
        &self,
        class: HostMemoryClass,
        data: &[u8],
    ) -> Result<Option<ReclaimableHostBuffer>, HostMemoryError> {
        let slot = self.prepare_reclaimable(
            class,
            data.len(),
            Purpose::ReusableCache,
            |_| Ok(()),
            |_| HostMemoryError::IncompatibleBacking,
        )?;
        Ok(slot.write_at(0, data)?.then_some(slot))
    }

    /// Report the physically charged subset owned by available reusable caches.
    /// A slot being written, claimed or withdrawn may be omitted during activity.
    /// Ordinary speculative buffers and unconfirmed releases remain fully visible
    /// in allocated bytes. At rest an available cache includes its alignment charge.
    pub fn usage_with_reclaimable_cache(
        &self,
    ) -> Result<(HostMemoryUsage, usize), HostMemoryError> {
        let state = self.0.state.lock().map_err(|_| HostMemoryError::Poisoned)?;
        let usage = state.usage()?;
        let slots: Vec<_> = state
            .reclaimable
            .iter()
            .filter(|entry| entry.purpose == Purpose::ReusableCache)
            .filter_map(|entry| entry.slot.upgrade())
            .collect();
        let mut bytes = 0;
        for slot in &slots {
            // Registration and retirement may hold a slot while acquiring the ledger.
            if let Ok(status) = slot.status.try_lock() {
                if let Status::Ready(buffer) = &*status {
                    bytes += buffer.charge.bytes;
                }
            }
        }
        // A last strong reference must be free to retire its charge through the ledger.
        drop(state);
        Ok((usage, bytes))
    }

    fn prepare_reclaimable<E: From<HostMemoryError>>(
        &self,
        class: HostMemoryClass,
        bytes: usize,
        purpose: Purpose,
        initialize: impl FnOnce(&ManagedHostBytes) -> Result<(), E>,
        shared_error: impl FnOnce(ManagedHostBytes) -> E,
    ) -> Result<ReclaimableHostBuffer, E> {
        let slot = Arc::new(Slot::default());
        let mut guard = slot
            .status
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        {
            let mut state = self.0.state.lock().map_err(|_| HostMemoryError::Poisoned)?;
            state
                .reclaimable
                .retain(|entry| entry.slot.strong_count() != 0);
            state.reclaimable.push(Entry {
                purpose,
                class,
                origin: self
                    .1
                    .as_ref()
                    .filter(|s| s.classes[class.index()])
                    .map(|s| s.id),
                slot: Arc::downgrade(&slot),
            });
        }
        // A speculative caller never withdraws an existing allocation or its own pending slot.
        let mut reservation =
            self.reserve_many_with_priority(&[(class, bytes)], Admission::Speculative)?;
        let frozen = reservation.remove(0).allocate_zeroed()?.freeze();
        initialize(&frozen)?;
        *guard = Status::Ready(frozen.try_thaw().map_err(shared_error)?);
        drop(guard);
        Ok(ReclaimableHostBuffer { slot })
    }

    pub(super) fn with_admission<T>(
        &self,
        priority: Admission,
        mut admit: impl FnMut(&mut State) -> Result<T, HostMemoryError>,
    ) -> Result<T, HostMemoryError> {
        let mut tried = Vec::<Weak<Slot>>::new();
        loop {
            let mut state = self.0.state.lock().map_err(|_| HostMemoryError::Poisoned)?;
            if state.fail_closed {
                return Err(HostMemoryError::Poisoned);
            }
            let error = match admit(&mut state) {
                Ok(value) => return Ok(value),
                Err(error)
                    if priority == Admission::Required
                        && (error.is_temporary_capacity()
                            || matches!(error, HostMemoryError::ScopeCapacity { .. })) =>
                {
                    error
                }
                Err(error) => return Err(error),
            };
            // Take the competing owner under the same lock as the failed charge. Its initializer
            // cannot disappear and refund the bytes between the capacity decision and this lookup.
            let slot = state
                .reclaimable
                .iter()
                .filter(|entry| !tried.iter().any(|other| other.ptr_eq(&entry.slot)))
                .filter(|entry| entry.can_refund(&state, self, &error))
                .find_map(|entry| entry.slot.upgrade());
            let Some(slot) = slot else {
                return Err(error);
            };
            drop(state);
            tried.push(Arc::downgrade(&slot));
            // A native unregister may block and refunds its charge through this very ledger.
            slot.withdraw();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prepare(
        host: &HostMemoryAccount,
        class: HostMemoryClass,
        bytes: usize,
    ) -> ReclaimableHostBuffer {
        host.prepare_reclaimable_buffer::<HostMemoryError>(
            class,
            bytes,
            |_| Ok(()),
            |_| HostMemoryError::InvalidReservation,
        )
        .unwrap()
    }

    #[test]
    fn observation_separates_live_pageable_cache_from_work_and_includes_alignment() {
        let limits = HostMemoryLimits::new(
            512,
            HostMemoryClassLimits {
                input_preprocess_bytes: 512,
                output_bytes: 512,
                transfer_staging_bytes: 0,
                weight_backing_bytes: 0,
            },
        )
        .unwrap();
        let host = HostMemoryAccount::with_allocation_alignment(limits, 16).unwrap();
        let class = HostMemoryClass::InputPreprocess;
        let cache = host
            .cache_reclaimable_bytes(class, &[7; 41])
            .unwrap()
            .unwrap();
        let speculative = prepare(&host, class, 31);
        let required = host.allocate_zeroed(HostMemoryClass::Output, 17).unwrap();
        let observe = || {
            let (usage, cached) = host.usage_with_reclaimable_cache().unwrap();
            (usage.allocated_bytes(), cached)
        };
        let cache_bytes = host.backing_bytes(41).unwrap();
        let work_bytes = host.backing_bytes(31).unwrap() + host.backing_bytes(17).unwrap();
        assert_eq!(observe(), (cache_bytes + work_bytes, cache_bytes));
        // An in-flight cache operation must never make the snapshot wait on the slot.
        let guard = cache.slot.status.lock().unwrap();
        assert_eq!(observe(), (cache_bytes + work_bytes, 0));
        drop(guard);
        let claimed = cache.claim().unwrap().unwrap();
        assert_eq!(claimed.as_ref(), &[7; 41]);
        assert_eq!(observe(), (cache_bytes + work_bytes, 0));
        drop((claimed, required, speculative));
        assert_eq!(observe(), (0, 0));

        let cache = host
            .cache_reclaimable_bytes(class, &[8; 41])
            .unwrap()
            .unwrap();
        let busy = host.allocate_zeroed(class, 480).unwrap();
        assert_eq!(observe(), (host.backing_bytes(480).unwrap(), 0));
        assert!(cache.claim().unwrap().is_none());
        drop(busy);
        assert_eq!(observe(), (0, 0));
    }

    #[test]
    fn copied_cpu_chunks_remain_revocable_until_claimed() {
        let bytes = 20_000;
        let class = HostMemoryClass::Output;
        let host = HostMemoryAccount::new(
            HostMemoryLimits::new(
                bytes,
                HostMemoryClassLimits {
                    input_preprocess_bytes: bytes,
                    output_bytes: bytes,
                    transfer_staging_bytes: 0,
                    weight_backing_bytes: 0,
                },
            )
            .unwrap(),
        );
        let slot = prepare(&host, class, bytes);
        assert!(slot.write_at(1, &vec![17; bytes - 1]).unwrap());
        assert!(matches!(
            slot.write_at(bytes - 1, &[42, 43]),
            Err(HostMemoryError::InvalidSlice)
        ));
        assert!(matches!(
            slot.write_at(usize::MAX, &[42]),
            Err(HostMemoryError::InvalidSlice)
        ));
        let owned = slot.claim().unwrap().unwrap();
        assert_eq!(owned.as_ref()[0], 0);
        assert!(owned.as_ref()[1..].iter().all(|&v| v == 17));
        drop(owned);
        let slot = prepare(&host, class, bytes);
        assert!(slot.write_at(0, &[3, 4]).unwrap());
        std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    host.allocate_zeroed(HostMemoryClass::InputPreprocess, bytes)
                        .unwrap()
                })
                .join()
                .unwrap();
        });
        assert!(!slot.write_at(2, &[5, 6]).unwrap());
        assert!(slot.claim().unwrap().is_none());
        assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    }

    #[test]
    fn a_sibling_scope_cannot_withdraw_a_window_and_exchanged_credit_is_reclaimable() {
        let class = HostMemoryClass::InputPreprocess;
        let host = HostMemoryAccount::new(
            HostMemoryLimits::new(
                128,
                HostMemoryClassLimits {
                    input_preprocess_bytes: 128,
                    transfer_staging_bytes: 128,
                    output_bytes: 64,
                    weight_backing_bytes: 0,
                },
            )
            .unwrap(),
        );
        let first = host.reserve_scope(&[(class, 64)]).unwrap();
        let second = host.reserve_scope(&[(class, 16)]).unwrap();
        let held = prepare(&first.account(), class, 32);
        assert!(second.account().reserve(class, 32).is_err());
        assert_eq!(held.retained_bytes(), 32);
        let output = host.reserve(HostMemoryClass::Output, 16).unwrap();
        assert!(host.reserve(HostMemoryClass::Output, 64).is_err());
        assert_eq!(held.retained_bytes(), 32);
        let replacement = host.exchange_scope(first, &[(class, 32)]).unwrap();
        let spent = replacement.account().reserve(class, 64).unwrap();
        assert!(held.claim().unwrap().is_none());
        drop((output, spent, second, replacement));
        assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    }
    #[test]
    fn registration_and_foreground_admission_share_the_ledger_until_the_buffer_is_claimed() {
        let class = HostMemoryClass::InputPreprocess;
        let host = HostMemoryAccount::new(
            HostMemoryLimits::new(
                64,
                HostMemoryClassLimits {
                    input_preprocess_bytes: 64,
                    transfer_staging_bytes: 0,
                    output_bytes: 0,
                    weight_backing_bytes: 0,
                },
            )
            .unwrap(),
        );
        std::thread::scope(|scope| {
            let (ready, registered) = std::sync::mpsc::channel();
            let (release, finish) = std::sync::mpsc::channel();
            let registering = scope.spawn(|| {
                host.prepare_reclaimable_buffer::<HostMemoryError>(
                    class,
                    48,
                    move |_| {
                        ready.send(()).unwrap();
                        finish.recv().unwrap();
                        Ok(())
                    },
                    |_| HostMemoryError::InvalidReservation,
                )
                .unwrap()
            });
            registered.recv().unwrap();
            let current = scope.spawn(|| host.reserve(class, 32).unwrap());
            assert_eq!(host.usage().unwrap().allocated_bytes(), 48);
            release.send(()).unwrap();
            let charged = current.join().unwrap();
            let window = registering.join().unwrap();
            assert!(window.claim().unwrap().is_none());
            assert_eq!(host.usage().unwrap().committed_bytes(), 32);
            drop(charged);
        });
        let taken = prepare(&host, class, 48).claim().unwrap().unwrap();
        assert!(host.reserve(class, 32).is_err());
        assert_eq!(host.usage().unwrap().committed_bytes(), 48);
        drop(taken);
        assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    }
    #[test]
    fn foreground_retries_when_in_flight_registration_refunds_after_its_capacity_check() {
        let class = HostMemoryClass::InputPreprocess;
        let host = HostMemoryAccount::new(
            HostMemoryLimits::new(
                64,
                HostMemoryClassLimits {
                    input_preprocess_bytes: 64,
                    transfer_staging_bytes: 0,
                    output_bytes: 0,
                    weight_backing_bytes: 0,
                },
            )
            .unwrap(),
        );
        std::thread::scope(|scope| {
            let (charged, held) = std::sync::mpsc::channel();
            let (release, finish) = std::sync::mpsc::channel();
            let producer = scope.spawn(|| {
                host.prepare_reclaimable_buffer::<HostMemoryError>(
                    class,
                    48,
                    move |_| {
                        charged.send(()).unwrap();
                        finish.recv().unwrap();
                        Err(HostMemoryError::InvalidReservation)
                    },
                    |_| HostMemoryError::InvalidReservation,
                )
            });
            held.recv().unwrap();
            let mut release = Some(release);
            host.with_admission(Admission::Required, |state| {
                let result = host.check_admission(state, Counters::single(class, 32));
                if let Some(once) = release.take() {
                    assert!(result.is_err());
                    once.send(()).unwrap();
                }
                result.map(|_| ())
            })
            .unwrap();
            assert!(matches!(
                producer.join().unwrap(),
                Err(HostMemoryError::InvalidReservation)
            ));
        });
        assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    }
}
