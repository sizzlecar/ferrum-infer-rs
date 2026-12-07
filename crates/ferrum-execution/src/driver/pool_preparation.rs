//! Physical capacity preparation shares the compiled demand formulas and the
//! ordinary pool maintenance authority; it owns no allocator or request lease.

use super::*;

pub(super) fn prepare<R: DeviceRuntime>(
    resources: &Arc<PlanRuntimeResources<R>>,
    memory: &MemoryPlan,
    mode: ferrum_types::RuntimePoolPreparation,
    prepare_contiguous_scratch: bool,
    context_tokens: usize,
    step_tokens: u64,
) -> Result<()> {
    use ferrum_types::RuntimePoolPreparation;
    let scratch_only = mode == RuntimePoolPreparation::Auto;
    if mode == RuntimePoolPreparation::OnDemand
        || (scratch_only
            && (!prepare_contiguous_scratch
                || memory.maximum_active_sequences() < 2
                || step_tokens < 2))
    {
        return Ok(());
    }
    let scratch_pools = if scratch_only {
        let pools: BTreeSet<_> = memory
            .dynamic_pools()
            .iter()
            .filter(|pool| {
                let key = pool.compatibility();
                pool.minimum_invocation_peak_bytes() > 0
                    && key.usage() == BufferUsage::Scratch
                    && key.element_type() == ElementType::U8
                    && key.profile().allocator()
                        == ferrum_runtime::DynamicStorageAllocator::LinearArena
                    && key.profile().view() == ferrum_runtime::DynamicStorageView::Contiguous
            })
            .map(|pool| pool.pool_id())
            .collect();
        if pools.is_empty() {
            return Ok(());
        }
        Some(pools)
    } else {
        None
    };
    let context = u64::try_from(context_tokens)
        .map_err(|_| FerrumError::config("pool preparation context exceeds u64"))?;
    // Automatic preparation considers a shallow concurrent prefill, where the
    // maximum step can occur as soon as the first request chunk is admitted.
    // Sequence pages continue to be charged as their actual frontiers advance.
    let frontier = if scratch_only { 1 } else { context };
    let mut targets = memory
        .startup_workload_pool_bytes(
            context,
            frontier,
            memory.maximum_active_sequences(),
            step_tokens,
        )
        .map_err(|error| FerrumError::config(format!("compiled pool preparation: {error}")))?;
    let requested_total = targets
        .values()
        .try_fold(memory.static_bytes(), |total, bytes| {
            total
                .checked_add(*bytes)
                .ok_or_else(|| FerrumError::config("pool preparation bytes overflow u64"))
        })?;
    // The configured admission limits are not a promise that every live
    // sequence can hold its maximum context simultaneously. An oversized
    // preparation target must leave the original on-demand service runnable.
    if requested_total > memory.usable_capacity_bytes() {
        tracing::info!(target: "ferrum.runtime.pool_preparation",
            outcome = "on_demand", requested_total_bytes = requested_total,
            budget_bytes = memory.usable_capacity_bytes(),
            "compiled pool preparation exceeds budget; retaining on-demand growth");
        return Ok(());
    }
    // Request, sequence and pageable KV pools retain their normal growth policy.
    // The computed wave includes workspace reserved by startup graph captures.
    if let Some(pools) = scratch_pools {
        targets.retain(|id, _| pools.contains(id));
    }
    let phase = StartupPhaseTimer::start("dynamic_pool_preparation");
    match resources.ensure_pool_residency(targets) {
        Ok(receipt) => {
            tracing::info!(target: "ferrum.runtime.pool_preparation",
                outcome = "prepared", mode = mode.as_runtime_value(), requested_total_bytes = requested_total,
                growths = ?receipt.growths(),
                "compiled physical pool capacity prepared before readiness");
        }
        Err(
            error @ (VNextError::DeviceCapacityUnavailable(_)
            | VNextError::DynamicPoolResidentUnavailable(_)),
        ) => {
            // These typed denials precede native allocation. Contention is not
            // permission to evict owners or reject otherwise valid startup.
            tracing::info!(target: "ferrum.runtime.pool_preparation",
                outcome = "on_demand", requested_total_bytes = requested_total,
                reason = %error,
                "optional pool preparation denied; retaining on-demand growth");
        }
        Err(error) => {
            return Err(FerrumError::model(format!(
                "runtime pool preparation failed: {error}"
            )))
        }
    }
    phase.finish();
    Ok(())
}
