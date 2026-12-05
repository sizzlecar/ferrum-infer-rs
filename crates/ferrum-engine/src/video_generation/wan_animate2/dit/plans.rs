//! Immutable plan metadata belongs to the same CUDA composition as its registry and policy.
use super::*;
use ferrum_execution::component::CompiledTensorComponent;
use ferrum_models::wan::animate2::WanBlockPlan;
use std::{collections::VecDeque, ops::Deref, sync::Mutex};

pub(super) struct CachedBlock {
    plan: WanBlockPlan,
    pub(super) compiled: CompiledTensorComponent<CudaDeviceRuntime>,
}
impl Deref for CachedBlock {
    type Target = WanBlockPlan;
    fn deref(&self) -> &Self::Target {
        &self.plan
    }
}

type Entries = Mutex<VecDeque<(WanBlockSpec, Arc<CachedBlock>)>>;
/// Window shapes only compete with other plans of the same physical layer.
pub(crate) struct BlockPlans([Entries; BLOCKS]);
impl Default for BlockPlans {
    fn default() -> Self {
        Self(std::array::from_fn(|_| Mutex::default()))
    }
}
impl BlockPlans {
    pub(super) fn get(
        &self,
        cuda: &WanCudaComposition,
        spec: WanBlockSpec,
    ) -> Result<Arc<CachedBlock>> {
        let spec = if cuda.fuse_modulation_layer_norm {
            spec.with_bf16_io_layer_norm()
        } else {
            spec
        };
        let spec = spec.with_feed_forward_chunk_rows(cuda.feed_forward_chunk_rows);
        let mut entries = self
            .0
            .get(spec.layer())
            .ok_or_else(|| invalid("invalid DiT layer"))?
            .lock()
            .map_err(invalid)?;
        if let Some(index) = entries.iter().position(|(key, _)| *key == spec) {
            let entry = entries.remove(index).expect("located immutable plan");
            let plan = Arc::clone(&entry.1);
            entries.push_front(entry);
            return Ok(plan);
        }
        let plan = spec.prepare().map_err(invalid)?;
        let compiled = CompiledTensorComponent::compile(
            plan.family().clone(),
            &cuda.registry,
            &cuda.catalog,
            &cuda.device.policy,
            &cuda.device.materializers,
            plan.compile_options(),
        )
        .map_err(invalid)?;
        let plan = Arc::new(CachedBlock { plan, compiled });
        // Cold and hot branches for a full and tail window, plus an installation plan.
        // Evict immutable metadata only. Sessions retain independently admitted resources.
        const MAXIMUM_PER_LAYER: usize = 8;
        entries.truncate(MAXIMUM_PER_LAYER - 1);
        entries.push_front((spec, Arc::clone(&plan)));
        Ok(plan)
    }
}
