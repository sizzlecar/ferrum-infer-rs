//! One generation residual moves between independently compiled, resident layers.
use super::plans::CachedBlock;
use super::*;
use ferrum_execution::{
    component::TensorComponentSession, TensorExecutionOutput, TensorRequestSession,
};

type Session = TensorComponentSession<CudaDeviceRuntime>;
type Request = TensorRequestSession<CudaDeviceRuntime>;

pub(super) struct GenerationWindow<'a> {
    pub(super) cuda: &'a WanCudaComposition,
    pub(super) init: &'a ComponentInitializationConfig,
    pub(super) context: &'a WanProjectedContext,
    pub(super) grid: WanPatchGrid,
    pub(super) time: &'a [bf16],
    pub(super) pose_strength: f32,
    pub(super) device_pose: bool,
    pub(super) reference_strength: f32,
}

impl GenerationWindow<'_> {
    fn run(&self, index: usize) -> Result<RunId> {
        RunId::new(format!(
            "{}.dit.layer.{index}.gen.forward",
            self.init.run_id
        ))
        .map_err(invalid)
    }
}

struct Layer {
    plan: Arc<CachedBlock>,
    request: Option<Request>,
    session: Session,
}
impl Layer {
    fn open(
        dit: &mut WanDit,
        window: &GenerationWindow<'_>,
        index: usize,
        pose: bool,
        device_input: bool,
    ) -> Result<Self> {
        let spec = WanBlockSpec::generation(
            index,
            window.grid,
            window.context.lengths,
            pose,
            window.reference_strength,
        )
        .resident(dit.attention);
        let spec = if device_input {
            spec.with_generation_state()
        } else {
            spec
        };
        let spec = if window.device_pose {
            spec.with_generation_pose_state()
        } else {
            spec
        };
        let plan = window.cuda.block_plans.get(window.cuda, spec)?;
        let session = execution::open_layer(
            window.cuda,
            &dit.checkpoint,
            window.init,
            &mut dit.weights[index],
            Arc::clone(&plan),
            &format!("layer.{index}.gen"),
        )?;
        let mut layer = Self {
            plan,
            request: None,
            session,
        };
        // Each physical block fixes every input extent at compilation. Pose
        // and the preceding generation may publish different state ports.
        if device_input || window.device_pose {
            let run = window.run(index)?;
            let id = window.init.request_id.clone();
            let request = if window.device_pose {
                layer
                    .session
                    .begin_partitioned_request_from_compiled_shape(run, id)
            } else {
                layer.session.begin_request_from_compiled_shape(run, id)
            };
            match request {
                Ok(request) => layer.request = Some(request),
                Err(e) => {
                    return Err(ConditioningFailure::retain(
                        "Wan generation admission",
                        format!("layer {index}: {e:?}"),
                        (e, layer),
                    ))
                }
            }
        }
        Ok(layer)
    }

    fn close(self) -> Result<()> {
        if let Some(r) = self.request {
            if let Err(e) = r.close() {
                return Err(ConditioningFailure::retain(
                    "Wan generation request retirement",
                    e.to_string(),
                    (self.session, e),
                ));
            }
        }
        close_session(self.session)
    }

    fn execute(
        &mut self,
        actor: &mut TensorSerialActor<CudaDeviceRuntime>,
        run: RunId,
        id: RequestIdentity,
        ports: Vec<ManagedHostTensor>,
        next: Option<&mut Request>,
        mappings: &[TensorRequestStateMapping],
    ) -> std::result::Result<
        Vec<TensorExecutionOutput>,
        ferrum_execution::TensorExecutionError<CudaDeviceRuntime>,
    > {
        match (&mut self.request, next) {
            (Some(request), Some(next)) => {
                request.execute_initializing_request_on_actor(actor, ports, next, mappings)
            }
            (None, Some(next)) => self
                .session
                .execute_initializing_request_on_actor(actor, run, id, ports, next, mappings),
            (Some(request), None) => request.execute_on_actor(actor, ports),
            (None, None) => self.session.execute_on_actor(actor, run, id, ports),
        }
    }
}

pub(super) struct GenerationResidual {
    bytes: Option<ManagedHostBytes>,
    layer: Option<Layer>,
}
impl GenerationResidual {
    pub(super) fn new(bytes: ManagedHostBytes) -> Self {
        Self {
            bytes: Some(bytes),
            layer: None,
        }
    }

    /// Open the first target before its pose producer. Later layers already
    /// have their residual from the preceding generation submission.
    pub(super) fn pose_destination(
        &mut self,
        dit: &mut WanDit,
        window: &GenerationWindow<'_>,
        index: usize,
    ) -> Result<Option<&mut Request>> {
        if !window.device_pose {
            return Ok(None);
        }
        if self.layer.is_none() {
            self.layer = Some(Layer::open(dit, window, index, true, false)?);
        }
        let layer = self.layer.as_mut().expect("generation layer opened");
        Ok(Some(
            layer
                .request
                .as_mut()
                .expect("device pose requires a fixed request"),
        ))
    }

    pub(super) fn step(
        &mut self,
        dit: &mut WanDit,
        window: &GenerationWindow<'_>,
        actor: &mut TensorSerialActor<CudaDeviceRuntime>,
        index: usize,
        kv: Option<(ManagedHostBytes, ManagedHostBytes)>,
    ) -> Result<()> {
        let pose = window.device_pose || kv.is_some();
        if self.layer.is_none() {
            self.layer = Some(Layer::open(dit, window, index, pose, false)?);
        }
        let current = self.layer.as_mut().expect("generation layer opened");
        let ports = current
            .plan
            .generation_inputs(
                &dit.checkpoint,
                &window.cuda.device.host,
                self.bytes.take(),
                window.time,
                window.context.bytes.clone(),
                kv,
                window.pose_strength,
            )
            .map_err(invalid)?;
        let run = window.run(index)?;
        let request = window.init.request_id.clone();
        let mappings = [TensorRequestStateMapping {
            source_output: ProgramValueId::new(block::OUTPUT).map_err(invalid)?,
            destination_state: ProgramValueId::new(block::X).map_err(invalid)?,
            selection: TensorOutputSelection::Whole,
        }];
        let mut next = if index + 1 < BLOCKS {
            Some(Layer::open(dit, window, index + 1, pose, true)?)
        } else {
            None
        };
        let outputs = match current.execute(
            actor,
            run,
            request,
            ports,
            next.as_mut().and_then(|owner| owner.request.as_mut()),
            &mappings,
        ) {
            Ok(outputs) => outputs,
            Err(e) => {
                return Err(ConditioningFailure::retain(
                    "Wan generation layer forward",
                    format!("{} layer {index}: {e:?}", window.init.run_id),
                    (e, self.layer.take(), next, dit.checkpoint.clone()),
                ))
            }
        };
        execution::trace_layer_memory(&current.session, &window.init.run_id, index, "gen");
        let completed =
            std::mem::replace(&mut self.layer, next).expect("completed generation layer");
        completed.close()?;
        if self.layer.is_some() {
            if !outputs.is_empty() {
                return Err(invalid(
                    "mapped generation residual produced a Host readback",
                ));
            }
        } else {
            self.bytes = Some(output(&outputs, block::OUTPUT)?);
        }
        Ok(())
    }

    pub(super) fn finish(self) -> Result<ManagedHostBytes> {
        self.bytes
            .ok_or_else(|| invalid("missing final generation output"))
    }

    pub(super) fn retire_after_failure(self, failure: ConditioningFailure) -> ConditioningFailure {
        if let Some(layer) = self.layer {
            if let Err(close) = layer.close() {
                return ConditioningFailure::retain(
                    "Wan generation interrupted retirement",
                    format!("{failure}; {close}"),
                    (failure, close),
                );
            }
        }
        failure
    }
}
