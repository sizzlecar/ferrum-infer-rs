//! An expansion cohort shares a plan before any visual recipe exists.
//! Only the original execution owner can bind a validated recipe to it.
use super::*;

pub(in crate::image_generation::p_h3) struct DeferredMainVisionReuse(Mutex<Plan>);

enum Plan {
    Pending {
        parent: HostMemoryAccount,
        domain: Arc<()>,
        first_job: u64,
    },
    Shared(Arc<CohortMainVisionReuse>),
    Bypass,
}

impl DeferredMainVisionReuse {
    pub fn new(parent: &HostMemoryAccount, domain: Arc<()>, first_job: u64) -> Arc<Self> {
        Arc::new(Self(Mutex::new(Plan::Pending {
            parent: parent.clone(),
            domain,
            first_job,
        })))
    }

    /// The first eligible recipe fixes the maximum. Admission still reserves
    /// the actual Output grant together with request-local work and ingress.
    pub fn resolve(&self, bytes: usize) -> Result<Option<Arc<CohortMainVisionReuse>>> {
        let mut plan = self
            .0
            .lock()
            .map_err(|_| anyhow::anyhow!("main vision plan poisoned"))?;
        match &*plan {
            Plan::Pending { .. } if bytes == 0 => Ok(None),
            Plan::Pending {
                parent,
                domain,
                first_job,
            } => {
                // Combined readbacks and latent can exceed the output budget
                // even when the uncached stages fit one at a time.
                let Some(shared) =
                    CohortMainVisionReuse::for_cohort(parent, domain.clone(), bytes, *first_job)?
                else {
                    *plan = Plan::Bypass;
                    return Ok(None);
                };
                *plan = Plan::Shared(shared.clone());
                Ok(Some(shared))
            }
            Plan::Shared(shared)
                if bytes > 0 && bytes <= shared.capacity() && !shared.slot()?.bypassed =>
            {
                Ok(Some(shared.clone()))
            }
            Plan::Shared(_) => {
                // A larger or multi-picture edit uses its own work account.
                // Release the plan's grant before that FIFO member waits for
                // capacity. Later members cannot run to free it on its behalf.
                *plan = Plan::Bypass;
                Ok(None)
            }
            Plan::Bypass => Ok(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn host() -> HostMemoryAccount {
        HostMemoryAccount::new(
            HostMemoryLimits::new(
                128,
                HostMemoryClassLimits {
                    input_preprocess_bytes: 0,
                    output_bytes: 128,
                    transfer_staging_bytes: 0,
                    weight_backing_bytes: 0,
                },
            )
            .unwrap(),
        )
    }

    #[test]
    fn first_valid_recipe_sets_capacity_and_cancellation_returns_credit() {
        let account = host();
        let domain = Arc::new(());
        let producer = DeferredMainVisionReuse::new(&account, domain.clone(), 21);
        let pending = producer.clone();
        assert!(producer.resolve(0).unwrap().is_none());
        let shared = producer.resolve(64).unwrap().unwrap();
        assert_eq!(shared.capacity(), 64);
        assert_eq!(shared.first_job, 21);
        assert_eq!(account.usage().unwrap().committed_bytes(), 0);
        assert!(shared.try_admit(&account, &Arc::new(())).is_err());
        assert!(shared.try_admit(&host(), &domain).is_err());
        assert!(shared.try_admit(&account, &domain).unwrap());
        assert!(Arc::ptr_eq(&shared, &pending.resolve(32).unwrap().unwrap()));
        let separate = DeferredMainVisionReuse::new(&account, domain, 21);
        assert!(!Arc::ptr_eq(
            &shared,
            &separate.resolve(64).unwrap().unwrap()
        ));
        drop((producer, shared));
        assert_eq!(account.usage().unwrap().committed_bytes(), 64);
        drop(pending);
        assert_eq!(account.usage().unwrap().committed_bytes(), 0);
    }

    #[test]
    fn oversized_optional_readbacks_leave_the_full_budget_for_ordinary_execution() {
        let account = host();
        let plan = DeferredMainVisionReuse::new(&account, Arc::new(()), 1);
        assert!(plan.resolve(129).unwrap().is_none());
        assert!(plan.resolve(64).unwrap().is_none());
        let work = account
            .reserve_scope(&[(HostMemoryClass::Output, 128)])
            .unwrap();
        drop(work);
        assert_eq!(account.usage().unwrap().committed_bytes(), 0);
    }

    #[test]
    fn incompatible_fifo_member_releases_the_grant_even_with_later_waiters() {
        for bytes in [0, 128] {
            let host = host();
            let domain = Arc::new(());
            let plan = DeferredMainVisionReuse::new(&host, domain.clone(), 1);
            let later = plan.clone();
            let shared = plan.resolve(64).unwrap().unwrap();
            assert!(shared.try_admit(&host, &domain).unwrap());
            drop(shared);
            let work = [(HostMemoryClass::Output, 128)];
            assert!(host
                .check_scope_admission(&work)
                .unwrap_err()
                .is_temporary_capacity());
            assert!(plan.resolve(bytes).unwrap().is_none());
            let scope = host.reserve_scope(&work).unwrap();
            assert!(later.resolve(64).unwrap().is_none());
            drop(scope);
            assert_eq!(host.usage().unwrap().committed_bytes(), 0);
        }
    }
}
