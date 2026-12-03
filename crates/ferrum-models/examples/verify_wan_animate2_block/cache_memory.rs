//! Dry compile the exact CUDA plans for one real archive geometry. No component
//! is installed and the report keeps modeled pool demand distinct from GPU RSS.
use super::*;
use ferrum_models::wan::animate2::{pose_cache::DevicePosePhase, projections::WanProjection};
pub(crate) fn run(source: &SafetensorsArchive, cudnn: &Path, budget: u64) -> Result<Value> {
    let (g, p, l, _) = full_cache::geometry(source, source)?;
    let r = Runner::with_budget(cudnn, CudaTensorRuntimeOptions::default(), budget)?;
    let plans = [
        ("patch_gen", WanProjection::Patch { grid: g }.prepare()?),
        ("patch_pose", WanProjection::Patch { grid: p }.prepare()?),
        ("time", WanProjection::Timestep.prepare()?),
        (
            "context",
            WanProjection::Context { text_rows: l.text }.prepare()?,
        ),
        ("head", WanProjection::Head { grid: g }.prepare()?),
    ];
    let mut out = json!({"device_capacity":r.runtime.descriptor().total_memory_bytes,"policy_bytes":budget,"grid":g,"plans":{}});
    let mut describe = |label: &str,
                        f: PreparedModelFamily,
                        o: &ProgramPlanCompileOptions|
     -> Result<()> {
        let profile = f.numerical_profile().id.as_str();
        let mut entry = json!({"family":f.family_id().as_str(),"numerical_profile":profile});
        for (label, order) in [
            ("dag", PlanExecutionOrder::DataDependencies),
            ("serial", PlanExecutionOrder::Serial),
        ] {
            let policy = r.policy.clone().with_execution_order(order);
            entry[label] = match CompiledTensorComponent::compile(
                f.clone(),
                &r.registry,
                &r.catalog,
                &policy,
                &r.mat,
                o,
            ) {
                Ok(compiled) => {
                    let m = compiled.executable().execution_plan().payload().memory();
                    let pools:Vec<_>=m.dynamic_pools().iter().map(|p|json!({"compatibility":p.compatibility(),"resources":p.resource_ids(),"request":p.minimum_request_bytes(),"sequence":p.minimum_sequence_bytes(),"step":p.minimum_step_bytes(),"invocation_peak":p.minimum_invocation_peak_bytes()})).collect();
                    json!({"required":m.static_bytes()+m.minimum_runnable_request_bytes(),"static":m.static_bytes(),"pools":pools})
                }
                Err(e) => json!({"error":e.to_string()}),
            };
        }
        out["plans"][label] = entry;
        Ok(())
    };
    for (name, (f, o)) in plans {
        describe(name, f, &o)?;
    }
    for (name, plan) in [
        ("forward_pose", forward_pose(0, p, l)?),
        ("forward_gen", forward_gen(0, g, l, true, 1.)?),
        ("kv_from_input", block::kv_from_input(0, p)?),
        (
            "kv_reproject",
            block::kv_with_device_cache(0, p, DevicePosePhase::Reproject)?,
        ),
    ] {
        describe(name, plan.family().clone(), plan.compile_options())?;
    }
    Ok(out)
}
