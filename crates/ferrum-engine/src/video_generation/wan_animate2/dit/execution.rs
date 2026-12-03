use super::*;
use ferrum_execution::{
    component::{
        ColdPoolInitializationPolicy, CompiledTensorComponent, ComponentWeightSource,
        TensorComponentSession,
    },
    TensorExecutionOutput,
};
use ferrum_models::wan::animate2::WanBlockPlan;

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
}

impl<'a> WanDitLayer<'a> {
    pub(super) fn new(
        cuda: &'a WanCudaComposition,
        checkpoint: &'a Arc<WanAnimate2Checkpoint>,
        init: &'a ComponentInitializationConfig,
        actor: &'a mut TensorSerialActor<CudaDeviceRuntime>,
        index: usize,
        weight: &'a mut Option<SharedComponentWeights<CudaDeviceRuntime>>,
    ) -> Self {
        Self {
            cuda,
            checkpoint,
            index,
            init,
            actor,
            weight,
        }
    }

    pub(super) fn open(
        &mut self,
        plan: WanBlockPlan,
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
        plan: WanBlockPlan,
        inputs: Vec<ManagedHostTensor>,
        label: &str,
    ) -> Result<Vec<TensorExecutionOutput>> {
        let run = RunId::new(format!(
            "{}.dit.layer.{}.{label}.forward",
            self.init.run_id.as_str(),
            self.index
        ))
        .map_err(invalid)?;
        let mut session = self.open(plan, label)?;
        let out =
            match session.execute_on_actor(self.actor, run, self.init.request_id.clone(), inputs) {
                Ok(out) => out,
                Err(e) => {
                    return Err(ConditioningFailure::retain(
                        "Wan DiT layer forward",
                        format!("layer {} {label}: {e:?}", self.index),
                        (e, session, self.checkpoint.clone()),
                    ))
                }
            };
        close_session(session)?;
        Ok(out)
    }
}

/// Install one immutable full-layer owner or attach it to an alternate execution plan.
/// The runtime defers dynamic pool backing until a real invocation is admitted.
pub(super) fn open_layer(
    cuda: &WanCudaComposition,
    checkpoint: &Arc<WanAnimate2Checkpoint>,
    init: &ComponentInitializationConfig,
    slot: &mut Option<SharedComponentWeights<CudaDeviceRuntime>>,
    plan: WanBlockPlan,
    stage: &str,
) -> Result<TensorComponentSession<CudaDeviceRuntime>> {
    let config = scoped_init(init, stage)?;
    let plan = plan.with_shared_layer_weights().map_err(invalid)?;
    let device = &cuda.device;
    let compiled = CompiledTensorComponent::compile(
        plan.family().clone(),
        &cuda.registry,
        &cuda.catalog,
        &device.policy,
        &device.materializers,
        plan.compile_options(),
    )
    .map_err(invalid)?;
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
                    (e, compiled, checkpoint.clone()),
                )
            });
    }
    let (session, weights) = compiled
        .initialize_shared_weights_with_pool_policy(
            device.runtime.clone(),
            device.host.clone(),
            ComponentWeightSource::Stored(checkpoint.weight_source()),
            config,
            ColdPoolInitializationPolicy::OnExecutionAdmission,
        )
        .map_err(|e| {
            ConditioningFailure::retain(
                "Wan DiT resident installation",
                format!("{stage}: {e:?}"),
                (e, compiled, checkpoint.clone()),
            )
        })?;
    *slot = Some(weights);
    Ok(session)
}
