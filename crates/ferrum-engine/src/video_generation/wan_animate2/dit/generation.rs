//! One generation residual moves between independently compiled, resident layers.
use super::plans::CachedBlock;
use super::*;
use ferrum_execution::{
    component::TensorComponentSession, TensorExecutionOutput, TensorRequestInitialization,
    TensorRequestSession,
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
    request: Request,
    session: Session,
}
impl Layer {
    fn open(
        dit: &mut WanDit,
        window: &GenerationWindow<'_>,
        index: usize,
        pose: bool,
    ) -> Result<Self> {
        let spec = WanBlockSpec::generation(
            index,
            window.grid,
            window.context.lengths,
            pose,
            window.reference_strength,
        )
        .resident(dit.attention)
        .with_generation_state();
        let spec = if window.device_pose {
            spec.with_generation_pose_state()
        } else {
            spec
        };
        let plan = window.cuda.block_plans.get(window.cuda, spec)?;
        let run = window.run(index)?;
        let session = execution::open_layer(
            window.cuda,
            &dit.checkpoint,
            window.init,
            &mut dit.weights[index],
            Arc::clone(&plan),
            &format!("layer.{index}.gen"),
        )?;
        let id = window.init.request_id.clone();
        // Pose and the preceding generation can publish separate state ports.
        let request = if window.device_pose {
            session.begin_partitioned_request_from_compiled_shape(run, id)
        } else {
            session.begin_request_from_compiled_shape(run, id)
        };
        match request {
            Ok(request) => Ok(Self {
                plan,
                request,
                session,
            }),
            Err(e) => Err(ConditioningFailure::retain(
                "Wan generation admission",
                format!("layer {index}: {e:?}"),
                (e, session),
            )),
        }
    }

    fn close(self) -> Result<()> {
        if let Err(e) = self.request.close() {
            return Err(ConditioningFailure::retain(
                "Wan generation request retirement",
                e.to_string(),
                (self.session, e),
            ));
        }
        close_session(self.session)
    }

    fn execute(
        &mut self,
        actor: &mut TensorSerialActor<CudaDeviceRuntime>,
        ports: Vec<ManagedHostTensor>,
        next: Option<&mut Request>,
        mappings: &[TensorRequestStateMapping],
    ) -> std::result::Result<
        Vec<TensorExecutionOutput>,
        ferrum_execution::TensorExecutionError<CudaDeviceRuntime>,
    > {
        match next {
            Some(next) => self
                .request
                .execute_initializing_request_on_actor(actor, ports, next, mappings),
            None => self.request.execute_on_actor(actor, ports),
        }
    }
}

pub(super) struct GenerationResidual {
    bytes: Option<ManagedHostBytes>,
    layer: Option<Layer>,
}
impl GenerationResidual {
    pub(super) fn from_patch(
        dit: &mut WanDit,
        window: &GenerationWindow<'_>,
        actor: &mut TensorSerialActor<CudaDeviceRuntime>,
        raw: &[bf16],
        pose: bool,
    ) -> Result<Self> {
        let port = io::patch_input(window.grid, &window.cuda.device.host, raw).map_err(invalid)?;
        let mapping = TensorRequestStateMapping {
            source_output: ProgramValueId::new(projection::PATCH_OUTPUT).map_err(invalid)?,
            destination_state: ProgramValueId::new(block::X).map_err(invalid)?,
            selection: TensorOutputSelection::Whole,
        };
        let mut layer = Layer::open(dit, window, 0, pose)?;
        let result = dit.project(
            window.cuda,
            window.init,
            actor,
            WanProjection::Patch { grid: window.grid },
            vec![port],
            "gen.patch",
            Some(TensorRequestInitialization {
                request: &mut layer.request,
                mappings: &[mapping],
            }),
        );
        let generation = Self {
            bytes: None,
            layer: Some(layer),
        };
        match result {
            Ok(outputs) if outputs.is_empty() => Ok(generation),
            Ok(_) => {
                Err(generation
                    .retire_after_failure(invalid("mapped patch produced a Host readback")))
            }
            Err(e) if e.has_retirement_owner() => Err(ConditioningFailure::retain(
                "Wan patch publication",
                e.to_string(),
                (e, generation),
            )),
            Err(e) => Err(generation.retire_after_failure(e)),
        }
    }

    pub(super) fn pose_destination(&mut self) -> Option<&mut Request> {
        self.layer.as_mut().map(|layer| &mut layer.request)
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
        let current = self.layer.as_mut().expect("generation layer opened");
        let ports = current
            .plan
            .generation_inputs(
                &dit.checkpoint,
                &window.cuda.device.host,
                None,
                window.time,
                window.context.bytes.clone(),
                kv,
                window.pose_strength,
            )
            .map_err(invalid)?;
        let mappings = [TensorRequestStateMapping {
            source_output: ProgramValueId::new(block::OUTPUT).map_err(invalid)?,
            destination_state: ProgramValueId::new(block::X).map_err(invalid)?,
            selection: TensorOutputSelection::Whole,
        }];
        let mut next = if index + 1 < BLOCKS {
            Some(Layer::open(dit, window, index + 1, pose)?)
        } else {
            None
        };
        let outputs = match current.execute(
            actor,
            ports,
            next.as_mut().map(|owner| &mut owner.request),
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
