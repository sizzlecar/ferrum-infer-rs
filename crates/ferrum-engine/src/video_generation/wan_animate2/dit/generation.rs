//! One generation residual moves between independently compiled, resident layers.
use super::plans::CachedBlock;
use super::*;
use ferrum_execution::{
    component::TensorComponentSession, TensorRequestInitialization, TensorRequestSession,
};

type Session = TensorComponentSession<CudaDeviceRuntime>;
type Request = TensorRequestSession<CudaDeviceRuntime>;

pub(super) struct GenerationWindow<'a> {
    pub(super) cuda: &'a WanCudaComposition,
    pub(super) rotary: &'a WanWindowRotary,
    pub(super) init: &'a ComponentInitializationConfig,
    pub(super) context: &'a WanDitContext,
    pub(super) grid: WanPatchGrid,
    pub(super) time: &'a [bf16],
    pub(super) head_time: &'a [bf16],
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
            window.context.generation.lengths,
            pose,
            window.reference_strength,
        )
        .resident(dit.attention)
        .with_generation_state();
        let spec = if window.context.retain_projected_context {
            spec.with_retained_generation_context()
        } else {
            spec
        };
        let spec = if window.device_pose {
            spec.with_generation_pose_state()
        } else {
            spec
        };
        let plan = window.cuda.block_plans.get(
            window.cuda,
            spec.with_rotary_frequency_layout(window.rotary.layout()),
        )?;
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
}

enum Destination {
    Block(Layer),
    Head(head::VelocityHead),
}
impl Destination {
    fn port(&mut self) -> (&mut Request, &'static str) {
        match self {
            Self::Block(layer) => (&mut layer.request, block::X),
            Self::Head(head) => (&mut head.request, projection::HEAD_INPUT),
        }
    }
    fn close(self) -> Result<()> {
        match self {
            Self::Block(layer) => layer.close(),
            Self::Head(head) => head.close(),
        }
    }
}

pub(super) struct GenerationResidual {
    destination: Option<Destination>,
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
            destination: Some(Destination::Block(layer)),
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
        match self.destination.as_mut() {
            Some(Destination::Block(layer)) => Some(&mut layer.request),
            _ => None,
        }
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
        let Some(Destination::Block(current)) = self.destination.as_mut() else {
            return Err(invalid("no generation block to execute"));
        };
        let ports = current
            .plan
            .generation_inputs(
                &dit.checkpoint,
                window.rotary,
                None,
                window.time,
                (!window.context.retain_projected_context || index == 0)
                    .then(|| window.context.generation.bytes.clone()),
                kv,
                window.pose_strength,
            )
            .map_err(invalid)?;
        let mut next = if index + 1 < BLOCKS {
            Destination::Block(Layer::open(dit, window, index + 1, pose)?)
        } else {
            Destination::Head(head::VelocityHead::open(dit, window)?)
        };
        let forward_context =
            window.context.retain_projected_context && matches!(&next, Destination::Block(_));
        let (request, state) = next.port();
        let mapping = |source, destination| -> Result<TensorRequestStateMapping> {
            Ok(TensorRequestStateMapping {
                source_output: ProgramValueId::new(source).map_err(invalid)?,
                destination_state: ProgramValueId::new(destination).map_err(invalid)?,
                selection: TensorOutputSelection::Whole,
            })
        };
        let residual = mapping(block::OUTPUT, state)?;
        let with_context;
        let mappings = if forward_context {
            with_context = [
                residual,
                mapping(block::IMAGE_CONTEXT_OUTPUT, block::IMAGE_CONTEXT_STATE)?,
                mapping(block::TEXT_CONTEXT_OUTPUT, block::TEXT_CONTEXT_STATE)?,
            ];
            with_context.as_slice()
        } else {
            std::slice::from_ref(&residual)
        };
        let outputs = match current
            .request
            .execute_initializing_request_on_actor(actor, ports, request, mappings)
        {
            Ok(outputs) => outputs,
            Err(e) => {
                return Err(ConditioningFailure::retain(
                    "Wan generation layer forward",
                    format!("{} layer {index}: {e:?}", window.init.run_id),
                    (e, self.destination.take(), next, dit.checkpoint.clone()),
                ))
            }
        };
        execution::trace_layer_memory(&current.session, &window.init.run_id, index, "gen");
        let completed = self
            .destination
            .replace(next)
            .expect("completed generation layer");
        completed.close()?;
        if !outputs.is_empty() {
            return Err(invalid(
                "mapped generation residual produced a Host readback",
            ));
        }
        Ok(())
    }

    pub(super) fn finish(
        self,
        actor: &mut TensorSerialActor<CudaDeviceRuntime>,
    ) -> Result<ManagedHostBytes> {
        match self.destination {
            Some(Destination::Head(head)) => head.execute(actor),
            _ => Err(self.retire_after_failure(invalid("missing final velocity head"))),
        }
    }

    pub(super) fn retire_after_failure(self, failure: ConditioningFailure) -> ConditioningFailure {
        if let Some(destination) = self.destination {
            if let Err(close) = destination.close() {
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
