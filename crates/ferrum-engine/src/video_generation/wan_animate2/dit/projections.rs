use super::*;
use crate::video_generation::conditioning::with_retained_session;
use ferrum_execution::{
    component::{CompiledTensorComponent, ComponentWeightSource},
    TensorExecutionOutput, TensorRequestInitialization,
};

/// A request's pose projection uses timestep 1. Generation windows at the same
/// denoising step share both the head embedding and the block modulation.
#[derive(Default)]
pub(crate) struct RequestTimestepProjections {
    pose: Option<ManagedHostBytes>,
    generation: Option<(u32, (ManagedHostBytes, ManagedHostBytes))>,
}

impl RequestTimestepProjections {
    pub(super) fn pose(
        &mut self,
        project: impl FnOnce() -> Result<(ManagedHostBytes, ManagedHostBytes)>,
    ) -> Result<ManagedHostBytes> {
        if let Some(value) = &self.pose {
            return Ok(value.clone());
        }
        let (_, value) = project()?;
        self.pose = Some(value.clone());
        Ok(value)
    }

    pub(super) fn generation(
        &mut self,
        timestep: f32,
        project: impl FnOnce() -> Result<(ManagedHostBytes, ManagedHostBytes)>,
    ) -> Result<(ManagedHostBytes, ManagedHostBytes)> {
        let key = timestep.to_bits();
        if let Some((previous, values)) = &self.generation {
            if key == *previous {
                return Ok(values.clone());
            }
        }
        self.generation = None;
        let values = project()?;
        self.generation = Some((key, values.clone()));
        Ok(values)
    }
}

#[cfg(test)]
mod timestep_tests {
    use super::*;

    #[test]
    fn windows_reuse_only_their_step_and_release_failed_replacements() {
        let host = HostMemoryAccount::new(
            HostMemoryLimits::new(
                8,
                HostMemoryClassLimits {
                    output_bytes: 8,
                    input_preprocess_bytes: 0,
                    transfer_staging_bytes: 0,
                    weight_backing_bytes: 0,
                },
            )
            .unwrap(),
        );
        let project = || {
            let output = || {
                host.allocate_zeroed(HostMemoryClass::Output, 1)
                    .unwrap()
                    .freeze()
            };
            Ok((output(), output()))
        };
        let mut request = RequestTimestepProjections::default();
        let pose = request.pose(project).unwrap();
        assert!(pose.same_region(
            &request
                .pose(|| panic!("redundant pose projection"))
                .unwrap()
        ));
        let (head, block) = request.generation(10., project).unwrap();
        let reused = request
            .generation(10., || panic!("redundant generation projection"))
            .unwrap();
        assert!(head.same_region(&reused.0) && block.same_region(&reused.1));
        drop((head, block, reused, pose));
        assert!(request
            .generation(9., || Err(invalid("interrupted projection")))
            .is_err());
        assert_eq!(host.usage().unwrap().allocated_bytes(), 1);
        request.generation(9., project).unwrap();
        assert_eq!(host.usage().unwrap().allocated_bytes(), 3);
        drop(request);
        assert_eq!(host.usage().unwrap().allocated_bytes(), 0);
    }
}

/// A plan entry owns immutable metadata. Loading and retiring original model
/// weights still goes through each call's checkpoint, host account and actor.
#[derive(Default)]
pub(crate) struct ProjectionPlans(
    std::sync::Mutex<
        std::collections::VecDeque<(
            WanProjection,
            Arc<CompiledTensorComponent<CudaDeviceRuntime>>,
        )>,
    >,
);
impl ProjectionPlans {
    pub(super) fn get(
        &self,
        cuda: &WanCudaComposition,
        p: WanProjection,
    ) -> Result<Arc<CompiledTensorComponent<CudaDeviceRuntime>>> {
        let mut plans = self.0.lock().map_err(invalid)?;
        if let Some(index) = plans.iter().position(|entry| entry.0 == p) {
            let entry = plans.remove(index).expect("matched projection position");
            let compiled = entry.1.clone();
            plans.push_front(entry);
            return Ok(compiled);
        }
        let (family, options) = p.prepare().map_err(invalid)?;
        let compiled = Arc::new(
            CompiledTensorComponent::compile(
                family,
                &cuda.registry,
                &cuda.catalog,
                &cuda.device.policy,
                &cuda.device.materializers,
                &options,
            )
            .map_err(invalid)?,
        );
        // A static-window request has up to three patch shapes, two velocity
        // heads, two text row counts (generation/pose) and a timestep plan.
        plans.truncate(7);
        plans.push_front((p, compiled.clone()));
        Ok(compiled)
    }
}

impl WanDit {
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_context(
        &self,
        cuda: &WanCudaComposition,
        init: &ComponentInitializationConfig,
        actor: &mut TensorSerialActor<CudaDeviceRuntime>,
        generation_text: WanTextInput<'_>,
        generation_image: &ManagedHostTensor,
        pose_text: Option<WanTextInput<'_>>,
        pose_image: Option<&ManagedHostTensor>,
    ) -> Result<WanDitContext> {
        let mut project = |text: WanTextInput<'_>,
                           image: &ManagedHostTensor,
                           label: &str|
         -> Result<WanProjectedContext> {
            if image.tensor().dimensions() != [1, 257, 1280]
                || image.tensor().element_type() != ElementType::F32
                || image.tensor().layout() != &ResolvedTensorLayout::Contiguous
            {
                return Err(invalid("CLIP must provide contiguous F32 [1,257,1280]"));
            }
            let text_rows = u32::try_from(text.rows).map_err(invalid)?;
            let host = &cuda.device.host;
            let ports = vec![
                context_port(
                    host,
                    projection::TEXT,
                    text.hidden,
                    u64::from(text_rows),
                    4096,
                )?,
                context_port(host, projection::IMAGE, image.bytes(), 257, 1280)?,
            ];
            let out = self.project(
                cuda,
                init,
                actor,
                WanProjection::Context { text_rows },
                ports,
                label,
                None,
            )?;
            Ok(WanProjectedContext {
                bytes: output(&out, projection::CONTEXT_OUTPUT)?,
                lengths: ContextLengths {
                    image: 257,
                    text: text_rows,
                },
            })
        };
        let generation = project(generation_text, generation_image, "gen.context")?;
        let pose = if pose_text.is_none() && pose_image.is_none() {
            generation.clone()
        } else {
            project(
                pose_text.unwrap_or(generation_text),
                pose_image.unwrap_or(generation_image),
                "pose.context",
            )?
        };
        let pose_identity = Sha256::digest(pose.bytes.bytes()).into();
        Ok(WanDitContext {
            generation,
            pose,
            pose_identity,
            retain_projected_context: false,
            rotary_frequency_layout: Default::default(),
        })
    }

    pub(super) fn project(
        &self,
        cuda: &WanCudaComposition,
        init: &ComponentInitializationConfig,
        actor: &mut TensorSerialActor<CudaDeviceRuntime>,
        p: WanProjection,
        ports: Vec<ManagedHostTensor>,
        label: &str,
        destination: Option<TensorRequestInitialization<'_, CudaDeviceRuntime>>,
    ) -> Result<Vec<TensorExecutionOutput>> {
        let device = &cuda.device;
        let compiled = cuda.projection_plans.get(cuda, p)?;
        let source = p
            .weight_source_from_family(&self.checkpoint, &device.host, compiled.family())
            .map_err(invalid)?;
        let config = execution::scoped_init(init, label)?;
        let run = RunId::new(format!("{}.forward", config.run_id.as_str())).map_err(invalid)?;
        let request = init.request_id.clone();
        with_retained_session(
            compiled,
            device.runtime.clone(),
            &device.host,
            config,
            ComponentWeightSource::Stored(&source),
            (self.checkpoint.clone(), ports.clone()),
            |session| match destination {
                Some(target) => session.execute_initializing_request_on_actor(
                    actor,
                    run,
                    request,
                    ports,
                    target.request,
                    target.mappings,
                ),
                None => session.execute_on_actor(actor, run, request, ports),
            },
        )
    }
    pub(super) fn patch(
        &self,
        cuda: &WanCudaComposition,
        init: &ComponentInitializationConfig,
        actor: &mut TensorSerialActor<CudaDeviceRuntime>,
        grid: WanPatchGrid,
        raw: &[bf16],
        label: &str,
    ) -> Result<ManagedHostBytes> {
        let port = io::patch_input(grid, &cuda.device.host, raw).map_err(invalid)?;
        output(
            &self.project(
                cuda,
                init,
                actor,
                WanProjection::Patch { grid },
                vec![port],
                label,
                None,
            )?,
            projection::PATCH_OUTPUT,
        )
    }
    pub(super) fn project_time(
        &self,
        cuda: &WanCudaComposition,
        init: &ComponentInitializationConfig,
        actor: &mut TensorSerialActor<CudaDeviceRuntime>,
        t: f32,
        label: &str,
    ) -> Result<(ManagedHostBytes, ManagedHostBytes)> {
        let port = io::timestep_input(&cuda.device.host, t).map_err(invalid)?;
        let out = self.project(
            cuda,
            init,
            actor,
            WanProjection::Timestep,
            vec![port],
            label,
            None,
        )?;
        Ok((
            output(&out, projection::TIME_EMBEDDING)?,
            output(&out, projection::TIME_OUTPUT)?,
        ))
    }
}

fn context_port(
    host: &HostMemoryAccount,
    id: &str,
    hidden: &ManagedHostBytes,
    rows: u64,
    width: u64,
) -> Result<ManagedHostTensor> {
    let elements = rows
        .checked_mul(width)
        .ok_or_else(|| invalid("context extent overflow"))?;
    let float_bytes = elements
        .checked_mul(4)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| invalid("context bytes overflow"))?;
    if rows == 0 || hidden.len() != float_bytes || !host.owns(hidden) {
        return Err(invalid(format!(
            "unexpected dimensions or host owner for {id}"
        )));
    }
    let mut cast = host
        .allocate_zeroed(HostMemoryClass::InputPreprocess, float_bytes / 2)
        .map_err(invalid)?;
    for (src, dst) in hidden
        .bytes()
        .chunks_exact(4)
        .zip(cast.as_mut().chunks_exact_mut(2))
    {
        let value = f32::from_le_bytes([src[0], src[1], src[2], src[3]]);
        dst.copy_from_slice(&bf16::from_f32(value).to_le_bytes());
    }
    let spec = ResolvedTensorSpec::new(
        vec![rows, width],
        ElementType::Bf16,
        ResolvedTensorLayout::Contiguous,
    )
    .map_err(invalid)?;
    ManagedHostTensor::new(
        ProgramValueId::new(id).map_err(invalid)?,
        spec,
        cast.freeze(),
    )
    .map_err(invalid)
}
