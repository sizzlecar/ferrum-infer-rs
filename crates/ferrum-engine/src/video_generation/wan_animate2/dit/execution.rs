use super::plans::CachedBlock;
use super::*;
use ferrum_execution::{
    component::{ColdPoolInitializationPolicy, ComponentWeightSource, TensorComponentSession},
    TensorExecutionOutput,
};

pub(super) fn scoped_init(
    init: &ComponentInitializationConfig,
    stage: &str,
) -> Result<ComponentInitializationConfig> {
    Ok(ComponentInitializationConfig {
        run_id: RunId::new(format!("{}.dit.{stage}", init.run_id.as_str())).map_err(invalid)?,
        transaction_id: TransactionId::new(format!("{}.dit.{stage}", init.transaction_id.as_str()))
            .map_err(invalid)?,
        ..init.clone()
    })
}

pub(super) fn output(out: &[TensorExecutionOutput], id: &str) -> Result<ManagedHostBytes> {
    let value = out
        .iter()
        .find(|v| v.value_id().as_str() == id)
        .ok_or_else(|| invalid(format!("missing managed output {id}")))?;
    if value.tensor().element_type() != ElementType::Bf16
        || value.tensor().layout() != &ResolvedTensorLayout::Contiguous
    {
        return Err(invalid(format!(
            "unexpected output dtype or layout for {id}"
        )));
    }
    Ok(value.bytes().clone())
}

pub(super) fn close_session(session: TensorComponentSession<CudaDeviceRuntime>) -> Result<()> {
    match session.close() {
        Ok(PlanRuntimeCloseOutcome::Closed(_)) => Ok(()),
        Ok(PlanRuntimeCloseOutcome::Referenced {
            resources,
            strong_count,
            ..
        }) => Err(ConditioningFailure::retain(
            "Wan DiT session retirement",
            format!("{strong_count} plan references remain"),
            resources,
        )),
        Err(e) => {
            let reason = format!("{:?}", e.failure());
            Err(ConditioningFailure::retain(
                "Wan DiT session retirement",
                reason,
                e,
            ))
        }
    }
}

pub(super) struct WanDitLayer<'a> {
    pub(super) cuda: &'a WanCudaComposition,
    pub(super) checkpoint: &'a Arc<WanAnimate2Checkpoint>,
    pub(super) index: usize,
    pub(super) init: &'a ComponentInitializationConfig,
    pub(super) actor: &'a mut TensorSerialActor<CudaDeviceRuntime>,
    weight: &'a mut Option<SharedComponentWeights<CudaDeviceRuntime>>,
    attention: WanAttentionProfile,
}

impl<'a> WanDitLayer<'a> {
    pub(super) fn new(
        cuda: &'a WanCudaComposition,
        checkpoint: &'a Arc<WanAnimate2Checkpoint>,
        init: &'a ComponentInitializationConfig,
        actor: &'a mut TensorSerialActor<CudaDeviceRuntime>,
        index: usize,
        weight: &'a mut Option<SharedComponentWeights<CudaDeviceRuntime>>,
        attention: WanAttentionProfile,
    ) -> Self {
        Self {
            cuda,
            checkpoint,
            index,
            init,
            actor,
            weight,
            attention,
        }
    }

    pub(super) fn prepare(&self, spec: WanBlockSpec) -> Result<Arc<CachedBlock>> {
        self.cuda
            .block_plans
            .get(self.cuda, spec.resident(self.attention))
    }

    pub(super) fn open(
        &mut self,
        plan: Arc<CachedBlock>,
        label: &str,
    ) -> Result<TensorComponentSession<CudaDeviceRuntime>> {
        let stage = format!("layer.{}.{label}", self.index);
        open_layer(
            self.cuda,
            self.checkpoint,
            self.init,
            self.weight,
            plan,
            &stage,
        )
    }

    pub(super) fn run(
        &mut self,
        plan: Arc<CachedBlock>,
        inputs: Vec<ManagedHostTensor>,
        label: &str,
    ) -> Result<Vec<TensorExecutionOutput>> {
        self.run_to(plan, inputs, label, None)
    }

    pub(super) fn run_to(
        &mut self,
        plan: Arc<CachedBlock>,
        inputs: Vec<ManagedHostTensor>,
        label: &str,
        destination: Option<ferrum_execution::TensorRequestInitialization<'_, CudaDeviceRuntime>>,
    ) -> Result<Vec<TensorExecutionOutput>> {
        let run = RunId::new(format!(
            "{}.dit.layer.{}.{label}.forward",
            self.init.run_id.as_str(),
            self.index
        ))
        .map_err(invalid)?;
        let mut session = self.open(plan, label)?;
        let request = self.init.request_id.clone();
        let result = match destination {
            Some(target) => session.execute_initializing_request_on_actor(
                self.actor,
                run,
                request,
                inputs,
                target.request,
                target.mappings,
            ),
            None => session.execute_on_actor(self.actor, run, request, inputs),
        };
        let out = match result {
            Ok(out) => out,
            Err(e) => {
                return Err(ConditioningFailure::retain(
                    "Wan DiT layer forward",
                    format!(
                        "{} layer {} {label}: {e:?}",
                        self.init.run_id.as_str(),
                        self.index
                    ),
                    (e, session, self.checkpoint.clone()),
                ))
            }
        };
        trace_layer_memory(&session, &self.init.run_id, self.index, label);
        close_session(session)?;
        Ok(out)
    }
}

pub(super) fn trace_layer_memory(
    session: &TensorComponentSession<CudaDeviceRuntime>,
    run: &RunId,
    index: usize,
    label: &str,
) {
    if tracing::enabled!(target: "ferrum_engine::wan_dit_memory", tracing::Level::DEBUG) {
        match session.dynamic_pool_status() {
            Ok(status) => {
                for pool in status.pools() {
                    let contract = pool.contract();
                    tracing::debug!(target: "ferrum_engine::wan_dit_memory",
                            run = %run.as_str(), layer = index, stage = label,
                            usage = ?contract.compatibility().usage(), element = ?contract.compatibility().element_type(),
                            resident_bytes = pool.resident_bytes(), free_bytes = pool.free_bytes(),
                            chunks = pool.resident_chunks(), step_min = contract.minimum_step_bytes(),
                            invocation_peak = contract.minimum_invocation_peak_bytes(),
                            process_claimed = status.process_claimed_bytes(),
                            "completed layer physical pool");
                }
            }
            Err(error) => tracing::debug!(target: "ferrum_engine::wan_dit_memory",
                    layer=index, stage=label, %error, "layer residency observation failed"),
        }
    }
}

/// Install one immutable full-layer owner or attach it to an alternate execution plan.
/// The runtime defers dynamic pool backing until a real invocation is admitted.
pub(super) fn open_layer(
    cuda: &WanCudaComposition,
    checkpoint: &Arc<WanAnimate2Checkpoint>,
    init: &ComponentInitializationConfig,
    slot: &mut Option<SharedComponentWeights<CudaDeviceRuntime>>,
    plan: Arc<CachedBlock>,
    stage: &str,
) -> Result<TensorComponentSession<CudaDeviceRuntime>> {
    let config = scoped_init(init, stage)?;
    let device = &cuda.device;
    let compiled = &plan.compiled;
    if let Some(weights) = &*slot {
        return compiled
            .initialize_with_shared_weights(
                device.runtime.clone(),
                device.host.clone(),
                weights,
                config,
            )
            .map_err(|e| {
                ConditioningFailure::retain(
                    "Wan DiT resident attachment",
                    format!("{stage}: {e:?}"),
                    (e, plan.clone(), checkpoint.clone()),
                )
            });
    }
    let canonical = checkpoint.weight_source();
    let view = canonical.materialization_view().map_err(invalid)?;
    let installed = compiled.initialize_shared_weights_with_pool_policy(
        device.runtime.clone(),
        device.host.clone(),
        ComponentWeightSource::Stored(view.as_ref().unwrap_or(canonical)),
        config,
        ColdPoolInitializationPolicy::OnExecutionAdmission,
    );
    let (session, weights) = installed.map_err(|e| {
        ConditioningFailure::retain(
            "Wan DiT resident installation",
            format!("{stage}: {e:?}"),
            (e, plan.clone(), checkpoint.clone(), view),
        )
    })?;
    *slot = Some(weights);
    Ok(session)
}
