//! Fill pose caches and forward the uncompressed cold residual between blocks.
use super::super::plans::CachedBlock;
use super::*;

struct PoseLayer {
    plan: Arc<CachedBlock>,
    run: RunId,
    session: Session,
    request: Option<Request>,
}

impl PoseLayer {
    fn open(
        lane: &mut WanDitLayer<'_>,
        grid: WanPatchGrid,
        context: &WanProjectedContext,
        phase: DevicePosePhase,
    ) -> Result<Self> {
        // The final pose input is archived and projected for generation. Its
        // output residual has no consumer.
        let spec = if lane.index + 1 == BLOCKS {
            WanBlockSpec::reproject(lane.index, grid, phase)
        } else {
            WanBlockSpec::pose(lane.index, grid, context.lengths, phase)
        };
        let plan = lane.prepare(if lane.index == 0 {
            spec
        } else {
            spec.with_pose_residual_state()
        })?;
        let run = RunId::new(format!(
            "{}.dit.layer.{}.pose.pack.forward",
            lane.init.run_id, lane.index
        ))
        .map_err(prep)?;
        let session = lane.open(plan.clone(), "pose.pack")?;
        let request = if lane.index == 0 {
            None
        } else {
            match session
                .begin_request_from_compiled_shape(run.clone(), lane.init.request_id.clone())
            {
                Ok(request) => Some(request),
                Err(e) => return Err(retain(e, session)),
            }
        };
        Ok(Self {
            plan,
            run,
            session,
            request,
        })
    }

    fn close(self) -> Result<()> {
        if let Some(request) = self.request {
            if let Err(e) = request.close() {
                return Err(retain(e, self.session));
            }
        }
        close_session(self.session)
    }
}

#[derive(Default)]
pub(super) struct ColdPoseChain {
    phase: DevicePosePhase,
    current: Option<PoseLayer>,
    next: Option<PoseLayer>,
}

impl ColdPoseChain {
    pub(super) fn new(phase: DevicePosePhase) -> Self {
        Self {
            phase,
            ..Self::default()
        }
    }

    pub(super) fn phase(&self) -> DevicePosePhase {
        self.phase
    }

    pub(super) fn prepare_next(
        &mut self,
        lane: &mut WanDitLayer<'_>,
        grid: WanPatchGrid,
        context: &WanProjectedContext,
    ) -> Result<()> {
        if self.next.is_some() {
            return Err(prep(
                "previous pose successor has not received its residual",
            ));
        }
        self.next = Some(PoseLayer::open(lane, grid, context, self.phase)?);
        Ok(())
    }

    pub(super) fn execute<'target>(
        &mut self,
        lane: &mut WanDitLayer<'_>,
        grid: WanPatchGrid,
        context: &WanProjectedContext,
        time: &[bf16],
        patch: &mut Option<ManagedHostBytes>,
        external: impl IntoIterator<Item = TensorRequestInitialization<'target, CudaDeviceRuntime>>,
        readback: Option<TensorHostReadbackTarget<'_>>,
    ) -> Result<Vec<TensorExecutionOutput>> {
        if self.next.is_some() != (lane.index + 1 < BLOCKS) {
            return Err(prep(
                "packed pose successor differs from the block position",
            ));
        }
        if lane.index == 0 {
            self.current = Some(PoseLayer::open(lane, grid, context, self.phase)?);
        }
        let current = self
            .current
            .as_mut()
            .ok_or_else(|| prep("missing published pose residual"))?;
        let ports = if lane.index + 1 == BLOCKS {
            current
                .plan
                .resident_pose_inputs(lane.checkpoint, lane.rotary, time)
        } else {
            current.plan.pose_forward_inputs(
                lane.checkpoint,
                lane.rotary,
                patch.take(),
                time,
                context.bytes.clone(),
            )
        }
        .map_err(prep)?;
        let residual = [TensorRequestStateMapping {
            source_output: ProgramValueId::new(block::OUTPUT).map_err(prep)?,
            destination_state: ProgramValueId::new(block::X).map_err(prep)?,
            selection: TensorOutputSelection::Whole,
        }];
        let mut destinations = Vec::with_capacity(3);
        if let Some(next) = &mut self.next {
            destinations.push(TensorRequestInitialization {
                request: next
                    .request
                    .as_mut()
                    .expect("successor owns its pose residual"),
                mappings: &residual,
            });
        }
        for target in external {
            destinations.push(target);
        }
        let result = match (&mut current.request, readback) {
            (Some(producer), Some(target)) => producer.execute_with_readback_target_on_actor(
                lane.actor,
                ports,
                &mut destinations,
                target,
            ),
            (None, Some(target)) => current.session.execute_with_readback_target_on_actor(
                lane.actor,
                current.run.clone(),
                lane.init.request_id.clone(),
                ports,
                &mut destinations,
                target,
            ),
            (Some(producer), None) if destinations.is_empty() => {
                producer.execute_on_actor(lane.actor, ports)
            }
            (Some(producer), None) => producer.execute_initializing_requests_on_actor(
                lane.actor,
                ports,
                &mut destinations,
            ),
            (None, None) => current.session.execute_initializing_requests_on_actor(
                lane.actor,
                current.run.clone(),
                lane.init.request_id.clone(),
                ports,
                &mut destinations,
            ),
        };
        let outputs = match result {
            Ok(outputs) => outputs,
            Err(e) => return Err(retain(e, (std::mem::take(self), lane.checkpoint.clone()))),
        };
        super::super::execution::trace_layer_memory(
            &current.session,
            &lane.init.run_id,
            lane.index,
            "pose.pack",
        );
        let finished = std::mem::replace(&mut self.current, self.next.take())
            .expect("completed pose producer");
        finished.close()?;
        Ok(outputs)
    }

    pub(super) fn close(&mut self) -> Result<()> {
        if let Some(current) = self.current.take() {
            if let Err(e) = current.close() {
                return Err(retain(e, self.next.take()));
            }
        }
        if let Some(next) = self.next.take() {
            next.close()?;
        }
        Ok(())
    }
}
