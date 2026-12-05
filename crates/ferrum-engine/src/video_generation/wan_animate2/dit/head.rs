//! Velocity projection consuming the last transformer's device-resident hidden rows.
use super::{generation::GenerationWindow, *};
use ferrum_execution::{
    component::{
        ColdPoolInitializationPolicy, ComponentWeightSource, RetainedTensorComponentSession,
    },
    TensorRequestSession,
};

pub(super) struct VelocityHead {
    pub(super) request: TensorRequestSession<CudaDeviceRuntime>,
    session: RetainedTensorComponentSession<CudaDeviceRuntime, Arc<WanAnimate2Checkpoint>>,
    modulation: Vec<ManagedHostTensor>,
}

impl VelocityHead {
    pub(super) fn open(dit: &WanDit, window: &GenerationWindow<'_>) -> Result<Self> {
        let cuda = window.cuda;
        let device = &cuda.device;
        let projection = WanProjection::HeadFromState { grid: window.grid };
        let plan = cuda.projection_plans.get(cuda, projection)?;
        let weights = projection
            .weight_source_from_family(&dit.checkpoint, &device.host, plan.family())
            .map_err(invalid)?;
        let modulation = io::head_modulation_inputs(
            window.grid,
            &dit.checkpoint,
            &device.host,
            window.head_time,
        )
        .map_err(invalid)?;
        let config = execution::scoped_init(window.init, "head")?;
        let run = RunId::new(format!("{}.forward", config.run_id)).map_err(invalid)?;
        let session = plan
            .initialize_retained_with_pool_policy(
                device.runtime.clone(),
                device.host.clone(),
                ComponentWeightSource::Stored(&weights),
                config,
                dit.checkpoint.clone(),
                ColdPoolInitializationPolicy::OnExecutionAdmission,
            )
            .map_err(|e| ConditioningFailure::retain("Wan velocity head initialization", e, ()))?;
        let request = match session
            .session()
            .begin_request_from_compiled_shape(run, window.init.request_id.clone())
        {
            Ok(request) => request,
            Err(e) => {
                return Err(ConditioningFailure::retain(
                    "Wan velocity head admission",
                    e,
                    session,
                ))
            }
        };
        Ok(Self {
            request,
            session,
            modulation,
        })
    }

    pub(super) fn execute(
        mut self,
        actor: &mut TensorSerialActor<CudaDeviceRuntime>,
    ) -> Result<ManagedHostBytes> {
        let outputs = match self
            .request
            .execute_on_actor(actor, self.modulation.clone())
        {
            Ok(outputs) => outputs,
            Err(e) => {
                return Err(ConditioningFailure::retain(
                    "Wan velocity head execution",
                    e,
                    self,
                ))
            }
        };
        self.close()?;
        output(&outputs, projection::HEAD_OUTPUT)
    }

    pub(super) fn close(self) -> Result<()> {
        if let Err(e) = self.request.close() {
            return Err(ConditioningFailure::retain(
                "Wan velocity head request retirement",
                e.to_string(),
                (e, self.session, self.modulation),
            ));
        }
        self.session
            .close()
            .map_err(|e| ConditioningFailure::retain("Wan velocity head retirement", e, ()))?;
        Ok(())
    }
}
