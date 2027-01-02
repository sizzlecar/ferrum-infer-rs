//! Cache token masks by slot and invalidate uncommitted residency on failure.

use super::*;

#[derive(Debug, Clone)]
pub(super) enum VNextProductTokenMaskContent {
    AllValid {
        vocabulary_size: usize,
    },
    Selection {
        vocabulary_size: usize,
        fingerprint: u64,
        valid_token_mask: Arc<[i8]>,
    },
}

impl VNextProductTokenMaskContent {
    pub(super) fn from_policy(
        policy: Option<&LogitsReturnPolicy>,
        output_mode: VNextProductOutputMode,
        vocabulary_size: usize,
    ) -> Self {
        if output_mode == VNextProductOutputMode::GreedyToken {
            if let Some(LogitsReturnPolicy::GreedyArgmax {
                token_mask: Some(token_mask),
                ..
            }) = policy
            {
                return Self::Selection {
                    vocabulary_size,
                    fingerprint: token_mask.fingerprint,
                    valid_token_mask: Arc::clone(&token_mask.valid_token_mask),
                };
            }
        }
        Self::AllValid { vocabulary_size }
    }

    pub(super) fn normalized(&self) -> Vec<u8> {
        match self {
            Self::AllValid { vocabulary_size } => vec![1_u8; *vocabulary_size],
            Self::Selection {
                vocabulary_size,
                valid_token_mask,
                ..
            } => {
                let mut output = vec![0_u8; *vocabulary_size];
                for (destination, source) in output.iter_mut().zip(valid_token_mask.iter().copied())
                {
                    *destination = u8::from(source != 0);
                }
                output
            }
        }
    }
}

#[derive(Debug)]
enum VNextResidentProductTokenMaskContent {
    AllValid {
        vocabulary_size: usize,
    },
    Selection {
        vocabulary_size: usize,
        fingerprint: u64,
        source_len: usize,
        valid_token_mask: Weak<[i8]>,
    },
}

impl VNextResidentProductTokenMaskContent {
    fn from_requested(requested: &VNextProductTokenMaskContent) -> Self {
        match requested {
            VNextProductTokenMaskContent::AllValid { vocabulary_size } => Self::AllValid {
                vocabulary_size: *vocabulary_size,
            },
            VNextProductTokenMaskContent::Selection {
                vocabulary_size,
                fingerprint,
                valid_token_mask,
            } => Self::Selection {
                vocabulary_size: *vocabulary_size,
                fingerprint: *fingerprint,
                source_len: valid_token_mask.len(),
                valid_token_mask: Arc::downgrade(valid_token_mask),
            },
        }
    }

    fn exactly_matches(&self, requested: &VNextProductTokenMaskContent) -> bool {
        match (self, requested) {
            (
                Self::AllValid {
                    vocabulary_size: resident_vocabulary_size,
                },
                VNextProductTokenMaskContent::AllValid {
                    vocabulary_size: requested_vocabulary_size,
                },
            ) => resident_vocabulary_size == requested_vocabulary_size,
            (
                Self::Selection {
                    vocabulary_size: resident_vocabulary_size,
                    fingerprint: resident_fingerprint,
                    source_len,
                    valid_token_mask: resident_mask,
                },
                VNextProductTokenMaskContent::Selection {
                    vocabulary_size: requested_vocabulary_size,
                    fingerprint: requested_fingerprint,
                    valid_token_mask: requested_mask,
                },
            ) => {
                if resident_vocabulary_size != requested_vocabulary_size
                    || resident_fingerprint != requested_fingerprint
                    || *source_len != requested_mask.len()
                {
                    return false;
                }
                resident_mask.upgrade().is_some_and(|resident_mask| {
                    Arc::ptr_eq(&resident_mask, requested_mask)
                        || resident_mask.as_ref() == requested_mask.as_ref()
                })
            }
            _ => false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum VNextProductTokenMaskSlotIdentity {
    LaneStable(Arc<LaneStableArenaSlotIdentity>),
    #[cfg(test)]
    Test(u64),
}

impl VNextProductTokenMaskSlotIdentity {
    fn slot_id(&self) -> u64 {
        match self {
            Self::LaneStable(identity) => identity.slot_id(),
            #[cfg(test)]
            Self::Test(slot_id) => *slot_id,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct VNextProductTokenMaskSlotTarget {
    pub(super) identity: VNextProductTokenMaskSlotIdentity,
    pub(super) participant_index: usize,
}

impl VNextProductTokenMaskSlotTarget {
    fn cache_key(&self) -> (u64, usize) {
        (self.identity.slot_id(), self.participant_index)
    }
}

#[derive(Debug)]
pub(super) struct VNextResidentProductTokenMaskEntry {
    identity: VNextProductTokenMaskSlotIdentity,
    content: VNextResidentProductTokenMaskContent,
}

#[derive(Debug, Clone)]
pub(super) struct VNextProductTokenMaskSubmissionPlan {
    target: Option<VNextProductTokenMaskSlotTarget>,
    pub(super) content: VNextProductTokenMaskContent,
    pub(super) upload_required: bool,
}

#[derive(Debug, Default)]
pub(super) struct VNextProductTokenMaskResidency {
    pub(super) entries: BTreeMap<(u64, usize), VNextResidentProductTokenMaskEntry>,
}

impl VNextProductTokenMaskResidency {
    pub(super) fn prepare(
        &mut self,
        target: Option<VNextProductTokenMaskSlotTarget>,
        content: VNextProductTokenMaskContent,
    ) -> VNextProductTokenMaskSubmissionPlan {
        let upload_required = target.as_ref().is_none_or(|target| {
            let key = target.cache_key();
            let hit = self.entries.get(&key).is_some_and(|entry| {
                entry.identity == target.identity && entry.content.exactly_matches(&content)
            });
            if !hit {
                // An upload becomes resident only after terminal device success
                // publishes it below while the Step slot is still leased.
                self.entries.remove(&key);
            }
            !hit
        });
        VNextProductTokenMaskSubmissionPlan {
            target,
            content,
            upload_required,
        }
    }

    pub(super) fn publish(&mut self, plans: &[VNextProductTokenMaskSubmissionPlan]) {
        let cacheable = plans
            .iter()
            .filter(|plan| plan.upload_required && plan.target.is_some())
            .count();
        if cacheable == 0 {
            return;
        }
        if cacheable > MAX_PRODUCT_TOKEN_MASK_SLOT_CACHE_ENTRIES {
            self.entries.clear();
            return;
        }
        let new_entries = plans
            .iter()
            .filter(|plan| plan.upload_required)
            .filter_map(|plan| plan.target.as_ref())
            .filter(|target| !self.entries.contains_key(&target.cache_key()))
            .count();
        if self.entries.len().saturating_add(new_entries)
            > MAX_PRODUCT_TOKEN_MASK_SLOT_CACHE_ENTRIES
        {
            // Eviction can only turn future hits into uploads. Device contents
            // remain authoritative and are never inferred from a missing entry.
            self.entries.clear();
        }
        for plan in plans {
            if plan.upload_required {
                let Some(target) = &plan.target else {
                    continue;
                };
                self.entries.insert(
                    target.cache_key(),
                    VNextResidentProductTokenMaskEntry {
                        identity: target.identity.clone(),
                        content: VNextResidentProductTokenMaskContent::from_requested(
                            &plan.content,
                        ),
                    },
                );
            }
        }
    }

    pub(super) fn clear(&mut self) {
        self.entries.clear();
    }
}

pub(super) struct VNextProductTokenMaskResidencyTransaction<'a> {
    residency: &'a Mutex<VNextProductTokenMaskResidency>,
    plans: Vec<VNextProductTokenMaskSubmissionPlan>,
    published: bool,
    settled: bool,
}

impl<'a> VNextProductTokenMaskResidencyTransaction<'a> {
    pub(super) fn prepare(
        residency: &'a Mutex<VNextProductTokenMaskResidency>,
        slot_identity: Option<LaneStableArenaSlotIdentity>,
        contents: impl IntoIterator<Item = VNextProductTokenMaskContent>,
    ) -> Self {
        let slot_identity = slot_identity
            .map(Arc::new)
            .map(VNextProductTokenMaskSlotIdentity::LaneStable);
        Self::prepare_with_identity(residency, slot_identity, contents)
    }

    fn prepare_with_identity(
        residency: &'a Mutex<VNextProductTokenMaskResidency>,
        slot_identity: Option<VNextProductTokenMaskSlotIdentity>,
        contents: impl IntoIterator<Item = VNextProductTokenMaskContent>,
    ) -> Self {
        let mut ledger = residency.lock();
        let plans = contents
            .into_iter()
            .enumerate()
            .map(|(participant_index, content)| {
                let target =
                    slot_identity
                        .clone()
                        .map(|identity| VNextProductTokenMaskSlotTarget {
                            identity,
                            participant_index,
                        });
                ledger.prepare(target, content)
            })
            .collect();
        drop(ledger);
        Self {
            residency,
            plans,
            published: false,
            settled: false,
        }
    }

    #[cfg(test)]
    pub(super) fn prepare_for_test(
        residency: &'a Mutex<VNextProductTokenMaskResidency>,
        slot_id: Option<u64>,
        contents: impl IntoIterator<Item = VNextProductTokenMaskContent>,
    ) -> Self {
        Self::prepare_with_identity(
            residency,
            slot_id.map(VNextProductTokenMaskSlotIdentity::Test),
            contents,
        )
    }

    pub(super) fn plans(&self) -> &[VNextProductTokenMaskSubmissionPlan] {
        &self.plans
    }

    pub(super) fn publish(&mut self) {
        debug_assert!(!self.published);
        if self
            .plans
            .iter()
            .any(|plan| plan.upload_required && plan.target.is_some())
        {
            self.residency.lock().publish(&self.plans);
        }
        self.published = true;
    }

    pub(super) fn settle_success(&mut self) {
        debug_assert!(self.published);
        self.settled = true;
    }

    pub(super) fn invalidate_before_slot_release(&mut self) {
        debug_assert!(!self.published);
        self.residency.lock().clear();
        self.settled = true;
    }
}

impl Drop for VNextProductTokenMaskResidencyTransaction<'_> {
    fn drop(&mut self) {
        if !self.settled {
            // Any unclassified submission or host-side terminal failure loses
            // the proof, never the device allocation. The next wave uploads.
            self.residency.lock().clear();
        }
    }
}

#[cfg(test)]
pub(super) fn normalized_product_token_mask(
    policy: Option<&LogitsReturnPolicy>,
    output_mode: VNextProductOutputMode,
    vocabulary_size: usize,
) -> Vec<u8> {
    VNextProductTokenMaskContent::from_policy(policy, output_mode, vocabulary_size).normalized()
}
