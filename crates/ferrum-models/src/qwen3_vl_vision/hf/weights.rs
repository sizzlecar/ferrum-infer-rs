use super::*;
use ferrum_quantization::{
    comfy_convrot::ComfyCanonicalWeightSource, ManagedDenseArchiveInstallation,
    ManagedDenseArchiveSource,
};
use std::{
    num::NonZeroUsize,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, OnceLock,
    },
};

struct BackingPlan {
    placed: BTreeSet<WeightId>,
    maximum_group_backing_bytes: usize,
    slot_bytes: Option<NonZeroUsize>,
}

/// Owns the same original-format source, not a dense F32 mirror. Runtime
/// installation borrows the caller's admitted account through the old source.
pub struct Qwen3VLVisionHfWeightAdapter {
    inner: Qwen3VLVisionComfyWeightAdapter,
    identity: ExecutionWeightPlan,
}
impl Qwen3VLVisionHfWeightAdapter {
    pub fn new(
        c: &Qwen3VLVisionHfConfig,
        source: Arc<ComfyCanonicalWeightSource>,
        limits: Qwen3VLVisionHfLimits,
    ) -> Result<Self> {
        c.check()?;
        let inner = Qwen3VLVisionComfyWeightAdapter::new(&c.base, source, limits)?;
        let family = TypedFamilyRegistration::new(Qwen3VLVisionHfFamily::new(limits)?)
            .prepare_with_profile(
                &serde_json::to_value(c)?,
                &NumericalProfileId::new(Qwen3VLVisionHfFamily::REFERENCE_PROFILE_ID)
                    .map_err(invalid)?,
            )?;
        Ok(Self {
            inner,
            identity: ExecutionWeightPlan::identity(&family)?,
        })
    }
    pub fn source(&self) -> &Arc<ComfyCanonicalWeightSource> {
        self.inner.source()
    }
    pub fn stored_bytes(&self) -> Result<u64> {
        self.inner.stored_bytes()
    }
    pub fn weight_source<'a>(
        &'a self,
        host: &'a HostMemoryAccount,
    ) -> Qwen3VLVisionComfyWeightSource<'a> {
        self.inner.weight_source(host)
    }
    /// One invocation only. Core selects the actual import/copy route before
    /// any allocation. Drop this source as soon as initialization returns.
    pub fn installation_source<'a>(
        &'a self,
        host: &'a HostMemoryAccount,
    ) -> impl WeightComponentSource + 'a {
        Installation::new(self, host)
    }
    pub fn component_backing_bytes(
        &self,
        c: &WeightComponentSpec,
        host: &HostMemoryAccount,
    ) -> Result<usize> {
        self.inner.component_backing_bytes(c, host)
    }
    pub fn maximum_group_backing_bytes(
        &self,
        family: &PreparedModelFamily,
        plan: &ExecutionPlan,
        host: &HostMemoryAccount,
    ) -> Result<usize> {
        Ok(self
            .backing_plan(family, plan, host)?
            .maximum_group_backing_bytes)
    }
    fn backing_plan(
        &self,
        family: &PreparedModelFamily,
        plan: &ExecutionPlan,
        host: &HostMemoryAccount,
    ) -> Result<BackingPlan> {
        let p = plan.payload();
        ensure!(
            family.family_id().as_str() == Qwen3VLVisionHfFamily::FAMILY_ID
                && p.family_id() == family.family_id()
                && p.prepared_family_fingerprint() == family.fingerprint()?
                && p.program_fingerprint() == family.program().fingerprint()?
                && family.stored_weight_schema()? == self.identity.schema()
                && p.execution_weights().stored()? == &self.identity,
            "HF visual source requires its exact family/schema/program/identity mapping"
        );
        let placed = p
            .nodes()
            .iter()
            .flat_map(|n| n.values())
            .filter(|v| v.usage() == BufferUsage::Weights)
            .flat_map(|v| v.storage().components())
            .filter_map(|c| c.component_id().cloned())
            .collect::<BTreeSet<_>>();
        ensure!(
            placed.iter().all(|id| self
                .identity
                .schema()
                .components
                .iter()
                .any(|c| &c.id == id)),
            "foreign HF visual static component"
        );
        let mut groups = BTreeMap::<Vec<WeightId>, usize>::new();
        let mut single_source = true;
        let mut largest = 0;
        for c in &self.identity.schema().components {
            if !placed.contains(&c.id) {
                continue;
            }
            let sources = self
                .identity
                .component_sources()
                .get(&c.id)
                .context("HF visual component lacks source mapping")?;
            let n = groups.entry(sources.clone()).or_default();
            // The original checkpoint validator proved one BF16 tensor per
            // component. Only a single F32 promotion may own a group slot.
            single_source &= *n == 0
                && sources.as_slice() == std::slice::from_ref(&c.id)
                && c.external_names.len() == 1
                && c.dense_element_type() == Some(ElementType::F32);
            largest = largest.max(usize::try_from(c.physical_bytes()?)?);
            *n = n
                .checked_add(self.component_backing_bytes(c, host)?)
                .context("HF visual source group physical capacity overflow")?;
        }
        let maximum_group_backing_bytes = groups.into_values().max().unwrap_or(0);
        // The constructor takes logical bytes and charges alignment itself.
        let slot_bytes = if single_source
            && largest > 0
            && host.backing_bytes(largest)? <= maximum_group_backing_bytes
        {
            NonZeroUsize::new(largest)
        } else {
            None
        };
        Ok(BackingPlan {
            placed,
            maximum_group_backing_bytes,
            slot_bytes,
        })
    }
}

struct Installation<'a> {
    adapter: &'a Qwen3VLVisionHfWeightAdapter,
    host: &'a HostMemoryAccount,
    fresh: Qwen3VLVisionComfyWeightSource<'a>,
    claimed: AtomicBool,
    ready: OnceLock<ValidatedBacking<'a>>,
}

struct ValidatedBacking<'a> {
    placed: BTreeSet<WeightId>,
    slot: Option<ManagedDenseArchiveInstallation<'a>>,
}

impl<'a> Installation<'a> {
    fn new(adapter: &'a Qwen3VLVisionHfWeightAdapter, host: &'a HostMemoryAccount) -> Self {
        Self {
            adapter,
            host,
            fresh: adapter.weight_source(host),
            claimed: AtomicBool::new(false),
            ready: OnceLock::new(),
        }
    }

    fn bind(
        &self,
        family: &PreparedModelFamily,
        plan: &ExecutionPlan,
        retention: StaticWeightSourceRetention,
    ) -> std::result::Result<(), VNextError> {
        if self.claimed.swap(true, Ordering::AcqRel) {
            return Err(invalid("HF visual installation already claimed"));
        }
        let backing = self
            .adapter
            .backing_plan(family, plan, self.host)
            .map_err(invalid)?;
        // Imports may retain their sources indefinitely. On FencedCopy core
        // completes each directly retained group before requesting the next.
        // The managed slot also refuses checkout while any alias survives.
        let slot = match (retention, backing.slot_bytes) {
            (StaticWeightSourceRetention::FencedCopy, Some(bytes)) => Some(
                ManagedDenseArchiveSource::new(self.adapter.source().archive(), self.host)
                    .reusable_installation(bytes)?,
            ),
            _ => None,
        };
        self.ready
            .set(ValidatedBacking {
                placed: backing.placed,
                slot,
            })
            .map_err(|_| invalid("HF visual installation already initialized"))
    }
}

impl WeightComponentSource for Installation<'_> {
    fn validate_static_initialization(
        &self,
        context: &StaticWeightSourceContext<'_>,
    ) -> std::result::Result<(), VNextError> {
        if !context.matches_host_account(self.host) {
            return Err(invalid(
                "HF visual installation requires its admitted Host scope",
            ));
        }
        self.bind(context.family(), context.plan(), context.source_retention())
    }

    fn component<'s>(
        &'s self,
        c: &WeightComponentSpec,
    ) -> std::result::Result<WeightComponentPayload<'s>, VNextError> {
        let backing = self
            .ready
            .get()
            .ok_or_else(|| invalid("HF visual installation is not ready"))?;
        if !backing.placed.contains(&c.id) {
            return Err(invalid("HF visual component has no selected placement"));
        }
        if let Some(slot) = &backing.slot {
            self.fresh.validate_component(c)?;
            slot.component(c)
        } else {
            self.fresh.component(c)
        }
    }
}

#[cfg(test)]
mod tests;
