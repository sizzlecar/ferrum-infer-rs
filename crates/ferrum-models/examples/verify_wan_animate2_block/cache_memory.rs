//! Dry compile the exact CUDA plans for one real archive geometry. No component
//! is installed and the report keeps modeled pool demand distinct from GPU RSS.
use super::*;
use ferrum_models::wan::animate2::{pose_cache::DevicePosePhase, projections::WanProjection};
pub(crate) fn run(
    source: &SafetensorsArchive,
    cudnn: &Path,
    budget: u64,
    chunk_rows: Option<std::num::NonZeroU32>,
) -> Result<Value> {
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
    let mut out = json!({"device_capacity":r.runtime.descriptor().total_memory_bytes,"policy_bytes":budget,"grid":g,"resident_gen_ffn_chunk_rows":chunk_rows,"plans":{}});
    let mut describe = |label: &str,
                        f: PreparedModelFamily,
                        o: &ProgramPlanCompileOptions|
     -> Result<()> {
        let profile = f.numerical_profile().id.as_str();
        let mut entry = json!({"family":f.family_id().as_str(),"numerical_profile":profile});
        for (order_label, order) in [
            ("dag", PlanExecutionOrder::DataDependencies),
            ("serial", PlanExecutionOrder::Serial),
        ] {
            let policy = r.policy.clone().with_execution_order(order);
            entry[order_label] = match CompiledTensorComponent::compile(
                f.clone(),
                &r.registry,
                &r.catalog,
                &policy,
                &r.mat,
                o,
            ) {
                Ok(compiled) => {
                    let payload = compiled.executable().execution_plan().payload();
                    let memory = payload.memory();
                    let pools: Vec<_> = memory
                        .dynamic_pools()
                        .iter()
                        .map(|pool| {
                            json!({
                                "compatibility": pool.compatibility(),
                                "resources": pool.resource_ids(),
                                "request": pool.minimum_request_bytes(),
                                "sequence": pool.minimum_sequence_bytes(),
                                "step": pool.minimum_step_bytes(),
                                "invocation_peak": pool.minimum_invocation_peak_bytes(),
                            })
                        })
                        .collect();
                    let mut report = json!({
                        "required": memory.static_bytes() + memory.minimum_runnable_request_bytes(),
                        "static": memory.static_bytes(),
                        "pools": pools,
                    });
                    if label == "resident_gen" && order == PlanExecutionOrder::Serial {
                        report["step_slots"] = json!(memory
                            .dynamic_pools()
                            .iter()
                            .map(|p| (p.pool_id(), p.step_resource_slots()))
                            .collect::<Vec<_>>());
                        report["dynamic_descriptors"] =
                            serde_json::to_value(memory.dynamic_descriptors())?;
                        report["nodes"] = json!(payload.nodes().iter().map(|node| json!({
                            "id": node.id(), "op": node.operation_id(), "scratch": node.scratch_resource(),
                            "values": node.values().iter().map(|value| json!({
                                "id": value.value_id(), "role": value.role(), "storage": value.storage()
                            })).collect::<Vec<_>>(),
                        })).collect::<Vec<_>>());
                    }
                    report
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
        (
            "resident_gen",
            block::WanBlockSpec::generation(0, g, l, true, 1.)
                .resident(WanAttentionProfile::Bf16Sdpa)
                .with_feed_forward_chunk_rows(chunk_rows)
                .prepare()?,
        ),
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
