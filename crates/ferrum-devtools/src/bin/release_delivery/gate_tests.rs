use super::*;
use ferrum_bench_core::release_regression::model_basic::{
    ARITHMETIC_PROMPT, MEMORY_PROMPT, RECALL_PROMPT,
};
use ferrum_bench_core::release_regression::{
    model_tasks::ModelRunCapacity, CloudCudaMode, Entrypoint, ExecutionTarget, Impact,
    ModelProfile, PlanCost, ReleaseMetalPolicy, SelectedProfile,
};
use serde_json::json;

fn task() -> ExpectedModelRun {
    ExpectedModelRun {
        profile: ModelProfile {
            gguf: None,
            reasoning_protocol: ferrum_types::ModelReasoningProtocol::PromptOpened,
            id: "quick-start-cuda".into(),
            model: "fixture/model".into(),
            available: true,
            estimate: None,
            target: ExecutionTarget {
                architecture: "dense".into(),
                protocol: ferrum_types::ModelOutputProtocol::Text,
                precision: "bf16".into(),
                backend: Backend::Cuda,
                execution_path: "production-plan".into(),
            },
        },
        binary_sha256: "b".repeat(64),
        version: "2.3.4".into(),
        checks: vec![ModelCheck::Basic],
        disable_thinking: true,
        use_default_backend: true,
        max_tokens: 128,
        runtime_capacity: None,
        reasoning_alias_replay: false,
        stop_prompt: "Write a sentence.".into(),
    }
}
fn make_plan(task: &ExpectedModelRun) -> Plan {
    Plan {
        release_cpu: Default::default(),
        cpu_compatibility_not_run: vec![],
        release_cuda: None,
        release_metal: None,
        extended_not_run: vec![],
        model_limitations_not_run: vec![],
        deferred_performance: None,
        stage: Stage::Release,
        impact: Impact {
            areas: vec![],
            paths: vec![],
            unknown_paths: vec![],
            product_contract_changed: false,
        },
        obligations: vec![Obligation {
            behavior: Behavior::QuickStart,
            layer: EvidenceLayer::ModelRuntime,
            entrypoints: vec![
                Entrypoint::Run,
                Entrypoint::ServeSync,
                Entrypoint::ServeStream,
            ],
            scope: ObligationScope::Profile {
                profile_id: task.profile.id.clone(),
                target: task.profile.target.clone(),
            },
            reason: "declared Quick Start".into(),
            checkers: vec!["model-regression.basic.quick-start".into()],
        }],
        selected: vec![SelectedProfile {
            profile: task.profile.clone(),
            obligations: vec![0],
            reasons: vec![],
        }],
        omitted: vec![],
        gaps: vec![],
        cost: PlanCost::default(),
    }
}
fn plan_document(plan: &Plan) -> Value {
    json!({"schema_version":2,"stage":"release","provenance":{"candidate":"a".repeat(40)},"plan":plan,"model_tasks":model_task_schedule(plan)})
}

#[test]
fn release_policy_requires_committed_membership_and_complete_local_tasks() {
    let mut expected = task();
    expected.profile.model = format!("fixture/small@{}", "a".repeat(40));
    let mut large = expected.profile.clone();
    large.id = "cloud-large".into();
    large.model = format!("fixture/large@{}", "b".repeat(40));
    let policy = ReleaseCudaPolicy {
        model_limitations: Vec::new(),
        cloud: CloudCudaMode::Disabled,
        mandatory_local_profile_ids: vec![expected.profile.id.clone()],
        extended_cloud_profile_ids: vec![large.id.clone()],
        reason: "Always validate local representatives; require cloud only when requested".into(),
    };
    let mut metal = expected.profile.clone();
    metal.id = "metal-local".into();
    metal.target.backend = Backend::Metal;
    let mut extended_metal = metal.clone();
    extended_metal.id = "metal-extended".into();
    extended_metal.model = format!("fixture/extended-metal@{}", "c".repeat(40));
    let metal_policy = ReleaseMetalPolicy {
        model_limitations: Vec::new(),
        mandatory_local_profile_ids: vec![metal.id.clone()],
        extended_profile_ids: vec![extended_metal.id.clone()],
        reason: "Required small-host models; larger Metal profiles are explicitly not run".into(),
    };
    let catalog = json!({"release_cuda":policy, "release_metal":metal_policy,
        "profiles":[expected.profile,large,metal,extended_metal],
        "quick_start_profile_ids":[expected.profile.id,metal.id],
        "release_profile_ids":[large.id,extended_metal.id],
        "required_targets":[expected.profile.target,metal.target]});
    let mut input = catalog.clone();
    input["stage"] = json!("release");
    input["impact"] = serde_json::to_value(make_plan(&expected).impact).unwrap();
    let input: ferrum_bench_core::release_regression::PlanInput =
        serde_json::from_value(input).unwrap();
    let plan = ferrum_bench_core::release_regression::plan(&input).unwrap();
    cuda_gate::verify_policy(&plan, &catalog).unwrap();

    let mut absent = plan.clone();
    absent.release_cuda = None;
    assert!(cuda_gate::verify_policy(&absent, &catalog).is_err());
    absent = plan.clone();
    absent.release_metal = None;
    assert!(cuda_gate::verify_policy(&absent, &catalog).is_err());
    let mut changed_metal = plan.clone();
    changed_metal.release_metal.as_mut().unwrap().reason = "Unreviewed replacement policy".into();
    assert!(cuda_gate::verify_policy(&changed_metal, &catalog)
        .unwrap_err()
        .contains("committed"));
    let mut missing_metal = plan.clone();
    missing_metal
        .selected
        .retain(|selected| selected.profile.target.backend != Backend::Metal);
    assert!(cuda_gate::verify_policy(&missing_metal, &catalog).is_err());
    let mut changed = plan.clone();
    changed
        .release_cuda
        .as_mut()
        .unwrap()
        .mandatory_local_profile_ids
        .clear();
    assert!(cuda_gate::verify_policy(&changed, &catalog).is_err());
    let mut missing_cloud = plan.clone();
    missing_cloud.release_cuda.as_mut().unwrap().cloud = CloudCudaMode::Required;
    assert!(cuda_gate::verify_policy(&missing_cloud, &catalog).is_err());
    let mut unsafe_default = catalog.clone();
    unsafe_default["release_cuda"]["cloud"] = json!("required");
    assert!(cuda_gate::verify_policy(&plan, &unsafe_default).is_err());
    let mut hidden = plan.clone();
    assert!(!hidden.extended_not_run.is_empty());
    hidden.extended_not_run.clear();
    assert!(cuda_gate::verify_policy(&hidden, &catalog).is_err());
    let mut weakened = plan.clone();
    weakened.obligations.remove(0);
    assert!(cuda_gate::verify_policy(&weakened, &catalog).is_err());

    let mut document = plan_document(&plan);
    document["plan"]["release_cuda"]
        .as_object_mut()
        .unwrap()
        .remove("cloud");
    assert!(release_plan(&document).unwrap_err().contains("explicitly"));
}
fn distributions() -> Distributions {
    BTreeMap::from([(
        (
            Backend::Cuda,
            "x86_64-unknown-linux-gnu".into(),
            Some(CudaVariant::Sm89),
        ),
        Distribution {
            backend: Backend::Cuda,
            cuda_variant: Some(CudaVariant::Sm89),
            name: "fixture.tar.gz".into(),
            sha256: "c".repeat(64),
            binary_sha256: "b".repeat(64),
            target: "x86_64-unknown-linux-gnu".into(),
            assets: vec![],
        },
    )])
}
// Runner-result fixture: the release gate rechecks shared semantic assertions;
// the model runner separately checks actual protocol framing.
fn model_report(task: &ExpectedModelRun) -> Value {
    let observation = |answer| {
        json!({"message":{"role":"assistant","content":answer,"reasoning":null},
        "finish_reason":"stop","usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8}})
    };
    let answers: Vec<_> = ["OK", "42", "cobalt-731"]
        .into_iter()
        .map(|answer| {
            let output = observation(answer);
            json!({"content":output["message"]["content"],"reasoning":null,
            "finish_reason":output["finish_reason"],"usage":output["usage"]})
        })
        .collect();
    let observations = json!({"memory_write":observation("OK"),"sync":observation("42"),"stream":observation("42"),
        "recall":observation("cobalt-731"),"stream_recall":observation("cobalt-731")});
    let memory = json!({"role":"user","content":MEMORY_PROMPT});
    let history = vec![
        memory.clone(),
        observations["memory_write"]["message"].clone(),
        json!({"role":"user","content":ARITHMETIC_PROMPT}),
    ];
    let mut sync_recall = history.clone();
    sync_recall.extend([
        observations["sync"]["message"].clone(),
        json!({"role":"user","content":RECALL_PROMPT}),
    ]);
    let mut stream_recall = history.clone();
    stream_recall.extend([
        observations["stream"]["message"].clone(),
        json!({"role":"user","content":RECALL_PROMPT}),
    ]);
    let requests = json!({"memory_write":[memory],"sync":history,"stream":history,"recall":sync_recall,"stream_recall":stream_recall});
    json!({"schema_version":2,"status":"passed","profile_id":task.profile.id,"target":task.profile.target,"binary_sha256":task.binary_sha256,
    "options":{"profile_id":task.profile.id,"model":task.profile.model,"backend":"cuda","checks":task.checks,"disable_thinking":true,"use_default_backend":true,"max_tokens":task.max_tokens,"context_tokens":task.runtime_capacity.as_ref().map(|capacity|capacity.context_tokens),"max_num_seqs":task.runtime_capacity.as_ref().map(|capacity|capacity.max_num_seqs),"reasoning_alias_replay":false,"stop_prompt":task.stop_prompt},
    "sampling":{"temperature":0,"seed":7,"max_tokens":task.max_tokens},"environment_policy":"remove_inherited_ferrum_overrides",
    "cases":[
        {"case":"binary-version","status":"passed","evidence":{"version":format!("ferrum {}",task.version)}},
        {"case":"run-basic","status":"passed","evidence":{"ready":{"event":"ready","requested_model":task.profile.model,"backend":"CUDA(0)"},"answers":answers,"prompts":[MEMORY_PROMPT,ARITHMETIC_PROMPT,RECALL_PROMPT]}},
        {"case":"serve-startup","status":"passed","evidence":{"version":task.version,"status":"healthy","auto_config":{"hardware_capabilities":{"backend":"cuda"}}}},
        {"case":"serve-basic","status":"passed","evidence":{"observations":observations,"requests":requests}},
        {"case":"binary-unchanged","status":"passed","evidence":{"sha256":task.binary_sha256}}
    ]})
}
fn extract_only() -> installation::InstallationReport {
    installation::InstallationReport {
        schema_version: 1,
        status: "not_run".into(),
        version: "2.3.4".into(),
        candidate_sha: "a".repeat(40),
        asset_name: "fixture.tar.gz".into(),
        asset_sha256: "c".repeat(64),
        binary_sha256: "b".repeat(64),
        backend: "cuda".into(),
        target_triple: "x86_64-unknown-linux-gnu".into(),
        binary: PathBuf::from("/other-host/ferrum"),
        observations: vec![],
        error: None,
    }
}

fn cuda_pair() -> (Distributions, Vec<ExpectedModelRun>) {
    let mut distributions = distributions();
    let mut sm120 = distributions.values().next().unwrap().clone();
    sm120.cuda_variant = Some(CudaVariant::Sm120);
    sm120.name = "ferrum-linux-x86_64-cuda-sm120.tar.gz".into();
    sm120.binary_sha256 = "d".repeat(64);
    sm120.sha256 = "e".repeat(64);
    let mut second = task();
    second.binary_sha256 = sm120.binary_sha256.clone();
    distributions.insert(sm120.key(), sm120);
    (distributions, vec![task(), second])
}

fn unavailable_sm120_policy() -> Sm120RuntimePolicy {
    cuda_assets::workflow_delivery_capability(
        br#"on:
  workflow_call:
    outputs:
      cuda_sm120_asset_id: {value: '${{ jobs.sm120.outputs.asset_id }}'}
      cuda_sm120_runtime_policy: {value: not_run_hardware_unavailable}
      cuda_sm120_runtime_reason: {value: 'No approved SM120 executor.'}
"#,
    )
    .unwrap()
    .sm120_runtime
}

#[test]
fn unavailable_sm120_keeps_sm89_tasks_and_forbids_substituted_runtime_claims() {
    let (distributions, tasks) = cuda_pair();
    let mut plan = make_plan(&tasks[0]);
    plan.release_cuda = Some(ReleaseCudaPolicy {
        model_limitations: Vec::new(),
        cloud: CloudCudaMode::Disabled,
        mandatory_local_profile_ids: vec![tasks[0].profile.id.clone()],
        extended_cloud_profile_ids: Vec::new(),
        reason: "Keep approved local CUDA model coverage".into(),
    });
    let schedule = model_task_schedule(&plan);
    let mut prepared = PreparedTasks {
        schema_version: 1,
        expectations: vec![tasks[0].clone()],
        unsupported_obligations: schedule.unsupported_obligations.clone(),
        remaining_plan_gaps: plan.gaps.clone(),
    };
    let policy = unavailable_sm120_policy();
    validate_tasks(
        &plan,
        &schedule,
        &prepared,
        &distributions,
        "2.3.4",
        &policy,
    )
    .unwrap();
    assert!(validate_tasks(
        &plan,
        &schedule,
        &prepared,
        &distributions,
        "2.3.4",
        &Sm120RuntimePolicy::Required
    )
    .is_err());
    let reports = vec![model_report(&tasks[0])];
    let models = VerifiedModels::new(&prepared.expectations, &reports).unwrap();
    verify_sm120_model_device(&distributions, &models, &policy).unwrap();
    assert!(
        verify_sm120_model_device(&distributions, &models, &Sm120RuntimePolicy::Required).is_err()
    );
    prepared.expectations = tasks.clone();
    assert!(validate_tasks(
        &plan,
        &schedule,
        &prepared,
        &distributions,
        "2.3.4",
        &policy
    )
    .unwrap_err()
    .contains("contradict"));
    let mut reports: Vec<_> = tasks.iter().map(model_report).collect();
    reports[1]["cases"][2]["evidence"]["auto_config"]["hardware_capabilities"]
        ["compute_capability"] = json!("12.0");
    let models = VerifiedModels::new(&prepared.expectations, &reports).unwrap();
    assert!(verify_sm120_model_device(&distributions, &models, &policy)
        .unwrap_err()
        .contains("contradict"));
    prepared.expectations = vec![tasks[1].clone()];
    assert!(validate_tasks(
        &plan,
        &schedule,
        &prepared,
        &distributions,
        "2.3.4",
        &policy
    )
    .is_err());
    prepared.expectations.clear();
    assert!(validate_tasks(
        &plan,
        &schedule,
        &prepared,
        &distributions,
        "2.3.4",
        &policy
    )
    .is_err());
}

#[test]
fn unavailable_sm120_still_requires_exact_archive_inspection_without_runtime_claims() {
    let (distributions, tasks) = cuda_pair();
    let reports = vec![model_report(&tasks[0])];
    let models = VerifiedModels::new(&tasks[..1], &reports).unwrap();
    let policy = unavailable_sm120_policy();
    let sm89 = extract_only();
    let asset = distributions
        .values()
        .find(|asset| asset.cuda_variant == Some(CudaVariant::Sm120))
        .unwrap();
    let mut sm120 = sm89.clone();
    sm120.asset_name = asset.name.clone();
    sm120.asset_sha256 = asset.sha256.clone();
    sm120.binary_sha256 = asset.binary_sha256.clone();
    let inspect = |sm120: installation::InstallationReport, policy: &Sm120RuntimePolicy| {
        verify_installations(
            &distributions,
            &[sm89.clone(), sm120],
            &models,
            "2.3.4",
            &"a".repeat(40),
            policy,
        )
    };
    inspect(sm120.clone(), &policy).unwrap();
    assert!(inspect(sm120.clone(), &Sm120RuntimePolicy::Required).is_err());
    assert!(verify_installations(
        &distributions,
        std::slice::from_ref(&sm89),
        &models,
        "2.3.4",
        &"a".repeat(40),
        &policy
    )
    .is_err());
    for field in [
        "asset_name",
        "asset_sha256",
        "binary_sha256",
        "candidate_sha",
        "version",
        "target_triple",
        "backend",
    ] {
        let mut stale = serde_json::to_value(&sm120).unwrap();
        stale[field] = json!("wrong-identity");
        assert!(
            inspect(serde_json::from_value(stale).unwrap(), &policy).is_err(),
            "{field}"
        );
    }
    for status in ["passed", "failed", "skipped"] {
        let mut contradictory = sm120.clone();
        contradictory.status = status.into();
        assert!(inspect(contradictory, &policy).is_err(), "{status}");
    }
    let mut contradictory = sm120.clone();
    contradictory.error = Some("execution failed".into());
    assert!(inspect(contradictory, &policy).is_err());
    let mut contradictory = sm120.clone();
    contradictory.schema_version = 2;
    assert!(inspect(contradictory, &policy).is_err());
    let mut contradictory = sm120.clone();
    contradictory.observations.push(installation::Observation {
        arguments: vec!["--version".into()],
        exit_code: Some(0),
        stdout: "ferrum 2.3.4".into(),
        stderr: String::new(),
    });
    assert!(inspect(contradictory, &policy).is_err());
    // SM89 still needs its own actual model evidence, even with an inspected SM120 archive.
    let other_reports = vec![model_report(&tasks[1])];
    let wrong_models = VerifiedModels::new(&tasks[1..], &other_reports).unwrap();
    assert!(verify_installations(
        &distributions,
        &[sm89, sm120],
        &wrong_models,
        "2.3.4",
        &"a".repeat(40),
        &policy
    )
    .is_err());
}

#[test]
fn accepted_sm120_scope_and_notes_preserve_explicit_not_run() {
    let (distributions, _) = cuda_pair();
    let mut notes = "Candidate release.".to_owned();
    let coverage = sm120_runtime_coverage(
        &distributions,
        &unavailable_sm120_policy(),
        Sm120RuntimeSource::Ci,
        None,
        &mut notes,
    )
    .unwrap()
    .unwrap();
    let serialized = serde_json::to_value(coverage).unwrap();
    assert_eq!(serialized["status"], "not_run");
    assert_eq!(serialized["reason"], "No approved SM120 executor.");
    assert_eq!(
        serialized["asset_name"],
        "ferrum-linux-x86_64-cuda-sm120.tar.gz"
    );
    assert_eq!(serialized["asset_sha256"], "e".repeat(64));
    assert_eq!(serialized["binary_sha256"], "d".repeat(64));
    assert!(notes.contains("**not_run**"));
    assert!(notes.contains("No approved SM120 executor."));
    assert!(notes.contains("SM89 runtime evidence does not validate SM120"));
    let mut required_notes = "Candidate release.".to_owned();
    let coverage = sm120_runtime_coverage(
        &distributions,
        &Sm120RuntimePolicy::Required,
        Sm120RuntimeSource::Ci,
        Some(Sm120CiObservation {
            workflow_run_id: 17,
            job_id: Some(33),
            run_attempt: Some(2),
            status: "completed".into(),
            conclusion: Some("success".into()),
            failed_steps: vec![],
        }),
        &mut required_notes,
    )
    .unwrap()
    .unwrap();
    assert_eq!(serde_json::to_value(coverage).unwrap()["status"], "passed");
    assert_eq!(required_notes, "Candidate release.");
}

#[test]
fn cuda_asset_identity_binds_architecture_toolkit_and_feature_set() {
    for (variant, name, capability, image, features) in [
        (CudaVariant::Sm89, "ferrum-linux-x86_64-cuda-sm89.tar.gz", "89",
         "nvidia/cuda:12.4.0-devel-ubuntu22.04", vec!["cuda", "vllm-moe-marlin", "vllm-paged-attn-v2"]),
        (CudaVariant::Sm89, "ferrum-linux-x86_64-cuda-sm89.tar.gz", "89",
         "nvidia/cuda:12.4.0-devel-ubuntu22.04", vec!["cuda", "vllm-moe-marlin", "vllm-paged-attn-v2", "cuda-cutlass-fp8"]),
        (CudaVariant::Sm89, "ferrum-linux-x86_64-cuda-sm89.tar.gz", "89",
         "nvidia/cuda:12.4.0-devel-ubuntu22.04", vec!["cuda", "cuda-production"]),
        (CudaVariant::Sm89, "ferrum-linux-x86_64-cuda-sm89.tar.gz", "89",
         "nvidia/cuda:12.4.0-devel-ubuntu22.04", vec!["cuda", "cuda-production", "cuda-cutlass-fp8"]),
        (CudaVariant::Sm120, "ferrum-linux-x86_64-cuda-sm120.tar.gz", "120",
         "nvidia/cuda:12.8.1-devel-ubuntu24.04@sha256:520292dbb4f755fd360766059e62956e9379485d9e073bbd2f6e3c20c270ed66", vec!["cuda", "cuda-production"]),
        (CudaVariant::Sm120, "ferrum-linux-x86_64-cuda-sm120.tar.gz", "120",
         "nvidia/cuda:12.8.1-devel-ubuntu24.04@sha256:520292dbb4f755fd360766059e62956e9379485d9e073bbd2f6e3c20c270ed66", vec!["cuda", "cuda-production", "cuda-cutlass-fp8"]),
    ] {
        let mut abi = AbiInput {
            backend: staging::Backend::Cuda,
            target_triple: "x86_64-unknown-linux-gnu".into(),
            cargo_features: features.iter().map(|value| (*value).into()).collect(),
            cuda_compute_capability: Some(capability.into()),
            cuda_toolkit_image: Some(image.into()),
        };
        assert_eq!(CudaVariant::from_abi(name, &abi).unwrap(), Some(variant));
        abi.cargo_features.reverse();
        assert_eq!(CudaVariant::from_abi(name, &abi).unwrap(), Some(variant));
        abi.cargo_features.push("unknown-cuda-feature".into());
        assert!(CudaVariant::from_abi(name, &abi).is_err());
        abi.cargo_features.pop();
        abi.cargo_features.push(abi.cargo_features[0].clone());
        assert!(CudaVariant::from_abi(name, &abi).is_err());
        abi.cargo_features.pop();
        abi.cuda_compute_capability = Some("80".into());
        assert!(CudaVariant::from_abi(name, &abi).is_err());
        abi.cuda_compute_capability = Some(capability.into());
        abi.cuda_toolkit_image = Some("nvidia/cuda:12.4.0-devel-ubuntu22.04:unverified".into());
        assert!(CudaVariant::from_abi(name, &abi).is_err());
        abi.cuda_toolkit_image = Some(image.into());
        abi.cargo_features = vec!["cuda".into()];
        assert!(CudaVariant::from_abi(name, &abi).is_err());
        // A benchmark-only FP8 build is not a full production distribution.
        abi.cargo_features = vec!["cuda".into(), "cuda-cutlass-fp8".into()];
        assert!(CudaVariant::from_abi(name, &abi).is_err());
        abi.cargo_features = features.into_iter().map(str::to_owned).collect();
        abi.target_triple = "x86_64-pc-windows-msvc".into();
        assert!(CudaVariant::from_abi(name, &abi).is_err());
    }
}

#[test]
fn cuda_task_envelopes_require_each_architecture_without_replacing_old_coverage() {
    let (mut distributions, tasks) = cuda_pair();
    let mut plan = make_plan(&tasks[0]);
    plan.release_cuda = Some(ReleaseCudaPolicy {
        model_limitations: Vec::new(),
        cloud: CloudCudaMode::Disabled,
        mandatory_local_profile_ids: vec![tasks[0].profile.id.clone()],
        extended_cloud_profile_ids: Vec::new(),
        reason: "Local model execution for both installed CUDA assets".into(),
    });
    let schedule = model_task_schedule(&plan);
    let envelope = |expectations| PreparedTasks {
        schema_version: 1,
        expectations,
        unsupported_obligations: schedule.unsupported_obligations.clone(),
        remaining_plan_gaps: plan.gaps.clone(),
    };
    let mut combined = combine_tasks(
        &plan,
        &schedule,
        tasks
            .iter()
            .map(|task| envelope(vec![task.clone()]))
            .collect(),
    )
    .unwrap();
    validate_tasks(
        &plan,
        &schedule,
        &combined,
        &distributions,
        "2.3.4",
        &Sm120RuntimePolicy::Required,
    )
    .unwrap();
    combined.expectations.pop();
    assert!(validate_tasks(
        &plan,
        &schedule,
        &combined,
        &distributions,
        "2.3.4",
        &Sm120RuntimePolicy::Required
    )
    .is_err());
    combined.expectations = vec![tasks[0].clone(), tasks[0].clone()];
    assert!(validate_tasks(
        &plan,
        &schedule,
        &combined,
        &distributions,
        "2.3.4",
        &Sm120RuntimePolicy::Required
    )
    .is_err());
    combined.expectations = tasks;
    let sm120 = distributions
        .values_mut()
        .find(|asset| asset.cuda_variant == Some(CudaVariant::Sm120))
        .unwrap();
    sm120.binary_sha256 = combined.expectations[0].binary_sha256.clone();
    assert!(validate_tasks(
        &plan,
        &schedule,
        &combined,
        &distributions,
        "2.3.4",
        &Sm120RuntimePolicy::Required
    )
    .is_err());
    let mut stale = envelope(vec![task()]);
    stale.remaining_plan_gaps.push(Gap::EmptyInventory);
    assert!(combine_tasks(&plan, &schedule, vec![stale]).is_err());
}

#[test]
fn cuda_model_reports_are_verified_per_binary_and_require_actual_sm120_device() {
    let (distributions, tasks) = cuda_pair();
    let mut reports: Vec<_> = tasks.iter().map(model_report).collect();
    let verified = VerifiedModels::new(&tasks, &reports).unwrap();
    assert!(
        verify_sm120_model_device(&distributions, &verified, &Sm120RuntimePolicy::Required)
            .is_err()
    );
    for capability in ["8.9", "12.0"] {
        reports[1]["cases"][2]["evidence"]["auto_config"]["hardware_capabilities"]
            ["compute_capability"] = json!(capability);
        let verified = VerifiedModels::new(&tasks, &reports).unwrap();
        assert_eq!(
            verify_sm120_model_device(&distributions, &verified, &Sm120RuntimePolicy::Required)
                .is_ok(),
            capability == "12.0"
        );
    }
    assert!(VerifiedModels::new(&tasks, &reports[..1]).is_err());
    let replaced = vec![reports[0].clone(), reports[0].clone()];
    assert!(VerifiedModels::new(&tasks, &replaced).is_err());
    let mut wrong_answers = reports.clone();
    wrong_answers[1]["cases"][1]["evidence"]["answers"][1]["content"] = json!("41");
    assert!(VerifiedModels::new(&tasks, &wrong_answers).is_err());
    reports[1]["binary_sha256"] = json!("f".repeat(64));
    assert!(VerifiedModels::new(&tasks, &reports).is_err());
}

#[test]
fn cuda_installation_requires_each_archive_and_actual_sm120_startup() {
    let (distributions, tasks) = cuda_pair();
    let reports: Vec<_> = tasks.iter().map(model_report).collect();
    let verified = VerifiedModels::new(&tasks, &reports).unwrap();
    let old = extract_only();
    assert!(verify_installations(
        &distributions,
        std::slice::from_ref(&old),
        &verified,
        "2.3.4",
        &"a".repeat(40),
        &Sm120RuntimePolicy::Required,
    )
    .is_err());
    let asset = distributions
        .values()
        .find(|asset| asset.cuda_variant == Some(CudaVariant::Sm120))
        .unwrap();
    let mut new = old.clone();
    new.asset_name = asset.name.clone();
    new.asset_sha256 = asset.sha256.clone();
    new.binary_sha256 = asset.binary_sha256.clone();
    assert!(verify_installations(
        &distributions,
        &[old.clone(), new.clone()],
        &verified,
        "2.3.4",
        &"a".repeat(40),
        &Sm120RuntimePolicy::Required,
    )
    .is_err());
    new.status = "passed".into();
    new.observations = [
        vec!["--version"],
        vec!["--help"],
        vec!["run", "--help"],
        vec!["serve", "--help"],
    ]
    .into_iter()
    .map(|arguments| installation::Observation {
        stdout: if arguments == ["--version"] {
            "ferrum 2.3.4".into()
        } else {
            "Usage: ferrum".into()
        },
        arguments: arguments.into_iter().map(str::to_owned).collect(),
        exit_code: Some(0),
        stderr: String::new(),
    })
    .collect();
    verify_installations(
        &distributions,
        &[old.clone(), new.clone()],
        &verified,
        "2.3.4",
        &"a".repeat(40),
        &Sm120RuntimePolicy::Required,
    )
    .unwrap();
    new.binary_sha256 = old.binary_sha256.clone();
    assert!(verify_installations(
        &distributions,
        &[old, new],
        &verified,
        "2.3.4",
        &"a".repeat(40),
        &Sm120RuntimePolicy::Required,
    )
    .is_err());
}

#[test]
fn release_plan_recomputes_schedule_and_rejects_removed_gap_or_stale_assignments() {
    let task = task();
    let plan = make_plan(&task);
    let good = plan_document(&plan);
    release_plan(&good).unwrap();
    let mut stale = good.clone();
    stale["model_tasks"]["runs"] = json!([]);
    assert!(release_plan(&stale).unwrap_err().contains("schedule"));
    let mut gap = good.clone();
    gap["plan"]["gaps"] = json!([{"kind":"empty_inventory"}]);
    assert!(release_plan(&gap).unwrap_err().contains("gaps"));
    let mut schema = good;
    schema["schema_version"] = json!(1);
    assert!(release_plan(&schema).is_err());
    let schedule = model_task_schedule(&plan);
    let mut prepared = PreparedTasks {
        schema_version: 1,
        expectations: vec![task],
        unsupported_obligations: vec![],
        remaining_plan_gaps: vec![],
    };
    validate_tasks(
        &plan,
        &schedule,
        &prepared,
        &distributions(),
        "2.3.4",
        &Sm120RuntimePolicy::Required,
    )
    .unwrap();
    prepared.remaining_plan_gaps.push(Gap::EmptyInventory);
    assert!(validate_tasks(
        &plan,
        &schedule,
        &prepared,
        &distributions(),
        "2.3.4",
        &Sm120RuntimePolicy::Required
    )
    .is_err());
    prepared.remaining_plan_gaps.clear();
    prepared.expectations[0].binary_sha256 = "d".repeat(64);
    assert!(validate_tasks(
        &plan,
        &schedule,
        &prepared,
        &distributions(),
        "2.3.4",
        &Sm120RuntimePolicy::Required
    )
    .unwrap_err()
    .contains("staged bytes"));
    prepared.expectations[0].binary_sha256 = "b".repeat(64);
    prepared.expectations[0].use_default_backend = false;
    assert!(validate_tasks(
        &plan,
        &schedule,
        &prepared,
        &distributions(),
        "2.3.4",
        &Sm120RuntimePolicy::Required
    )
    .is_err());
}

#[test]
fn prepared_capacity_cannot_override_quick_start_or_the_functional_workload() {
    for quick_start in [true, false] {
        let mut expected = task();
        expected.disable_thinking = quick_start;
        expected.use_default_backend = quick_start;
        expected.runtime_capacity = (!quick_start).then_some(DEFAULT_FUNCTIONAL_CAPACITY);
        let mut plan = make_plan(&expected);
        if !quick_start {
            plan.obligations[0].behavior = Behavior::ModelForward;
            plan.obligations[0].checkers = vec!["model-regression.basic.model-forward".into()];
        }
        let schedule = model_task_schedule(&plan);
        assert_eq!(schedule.runs[0].quick_start, quick_start);
        let mut prepared = PreparedTasks {
            schema_version: 1,
            expectations: vec![expected.clone()],
            unsupported_obligations: vec![],
            remaining_plan_gaps: vec![],
        };
        validate_tasks(
            &plan,
            &schedule,
            &prepared,
            &distributions(),
            "2.3.4",
            &Sm120RuntimePolicy::Required,
        )
        .unwrap();
        for capacity in [
            None,
            Some(DEFAULT_FUNCTIONAL_CAPACITY),
            Some(ModelRunCapacity {
                context_tokens: DEFAULT_FUNCTIONAL_CAPACITY.context_tokens * 2,
                ..DEFAULT_FUNCTIONAL_CAPACITY
            }),
            Some(ModelRunCapacity {
                max_num_seqs: DEFAULT_FUNCTIONAL_CAPACITY.max_num_seqs + 1,
                ..DEFAULT_FUNCTIONAL_CAPACITY
            }),
        ] {
            if capacity == expected.runtime_capacity {
                continue;
            }
            prepared.expectations[0].runtime_capacity = capacity;
            assert!(validate_tasks(
                &plan,
                &schedule,
                &prepared,
                &distributions(),
                "2.3.4",
                &Sm120RuntimePolicy::Required
            )
            .unwrap_err()
            .contains("capacity"));
        }
    }
}

#[test]
fn local_metal_capacity_and_backend_are_bound_without_overriding_quick_start() {
    for quick_start in [true, false] {
        let mut expected = task();
        expected.profile.id = "small-metal".into();
        expected.profile.model = format!("fixture/small@{}", "a".repeat(40));
        expected.profile.target.backend = Backend::Metal;
        expected.disable_thinking = quick_start;
        expected.use_default_backend = quick_start;
        expected.runtime_capacity = (!quick_start).then_some(DEFAULT_METAL_FUNCTIONAL_CAPACITY);
        let mut plan = make_plan(&expected);
        plan.release_metal = Some(ReleaseMetalPolicy {
            model_limitations: Vec::new(),
            mandatory_local_profile_ids: vec![expected.profile.id.clone()],
            extended_profile_ids: vec!["large-metal".into()],
            reason: "Small-host functional workloads; larger models are not run".into(),
        });
        if !quick_start {
            plan.obligations[0].behavior = Behavior::ModelForward;
            plan.obligations[0].checkers = vec!["model-regression.basic.model-forward".into()];
        }
        let schedule = model_task_schedule(&plan);
        assert_eq!(schedule.runs[0].metal_lane, Some(MetalModelLane::Local));
        let mut prepared = PreparedTasks {
            schema_version: 1,
            expectations: vec![expected.clone()],
            unsupported_obligations: vec![],
            remaining_plan_gaps: vec![],
        };
        // Even identical binary hashes cannot substitute a CUDA distribution.
        assert!(validate_tasks(
            &plan,
            &schedule,
            &prepared,
            &distributions(),
            "2.3.4",
            &Sm120RuntimePolicy::Required
        )
        .unwrap_err()
        .contains("backend"));
        let mut metal_distribution = distributions().into_values().next().unwrap();
        metal_distribution.backend = Backend::Metal;
        metal_distribution.cuda_variant = None;
        metal_distribution.target = "aarch64-apple-darwin".into();
        let metal = BTreeMap::from([(metal_distribution.key(), metal_distribution)]);
        validate_tasks(
            &plan,
            &schedule,
            &prepared,
            &metal,
            "2.3.4",
            &Sm120RuntimePolicy::Required,
        )
        .unwrap();
        for capacity in [
            None,
            Some(DEFAULT_METAL_FUNCTIONAL_CAPACITY),
            Some(DEFAULT_CUDA_FUNCTIONAL_CAPACITY),
            Some(DEFAULT_FUNCTIONAL_CAPACITY),
            Some(ModelRunCapacity {
                max_num_seqs: DEFAULT_METAL_FUNCTIONAL_CAPACITY.max_num_seqs + 1,
                ..DEFAULT_METAL_FUNCTIONAL_CAPACITY
            }),
        ] {
            if capacity == expected.runtime_capacity {
                continue;
            }
            prepared.expectations[0].runtime_capacity = capacity;
            assert!(validate_tasks(
                &plan,
                &schedule,
                &prepared,
                &metal,
                "2.3.4",
                &Sm120RuntimePolicy::Required
            )
            .unwrap_err()
            .contains("capacity"));
        }
    }
}

#[test]
fn release_gate_rejects_wrong_basic_answers_despite_passed_runner_summaries() {
    let expected = task();
    VerifiedModels::new(std::slice::from_ref(&expected), &[model_report(&expected)]).unwrap();
    for (name, pointer, wrong) in [
        ("run-basic", "/evidence/answers/1/content", json!("43")),
        (
            "serve-basic",
            "/evidence/observations/memory_write",
            Value::Null,
        ),
        (
            "serve-basic",
            "/evidence/observations/stream_recall/message/content",
            json!("other-code"),
        ),
    ] {
        let mut report = model_report(&expected);
        let case = report["cases"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|case| case["case"] == name)
            .unwrap();
        *case.pointer_mut(pointer).unwrap() = wrong;
        assert!(
            VerifiedModels::new(std::slice::from_ref(&expected), &[report]).is_err(),
            "accepted {name} {pointer}"
        );
    }
}

#[test]
fn cuda_extract_only_needs_validated_same_binary_run_and_serve_reports() {
    let task = task();
    let tasks = vec![task.clone()];
    let reports = vec![model_report(&task)];
    let verified = VerifiedModels::new(&tasks, &reports).unwrap();
    let report = extract_only();
    verify_installations(
        &distributions(),
        std::slice::from_ref(&report),
        &verified,
        "2.3.4",
        &"a".repeat(40),
        &Sm120RuntimePolicy::Required,
    )
    .unwrap();
    assert_eq!(report.status, "not_run");
    assert!(verify_installations(
        &distributions(),
        &[],
        &verified,
        "2.3.4",
        &"a".repeat(40),
        &Sm120RuntimePolicy::Required
    )
    .is_err());
    let mut stale = report.clone();
    stale.binary_sha256 = "e".repeat(64);
    assert!(verify_installations(
        &distributions(),
        &[stale],
        &verified,
        "2.3.4",
        &"a".repeat(40),
        &Sm120RuntimePolicy::Required,
    )
    .is_err());
    let mut failed = report;
    failed.status = "failed".into();
    assert!(verify_installations(
        &distributions(),
        &[failed],
        &verified,
        "2.3.4",
        &"a".repeat(40),
        &Sm120RuntimePolicy::Required,
    )
    .is_err());
    for case_name in ["run-basic", "serve-startup"] {
        let mut missing = model_report(&task);
        missing["cases"]
            .as_array_mut()
            .unwrap()
            .retain(|case| case["case"] != case_name);
        assert!(VerifiedModels::new(&tasks, &[missing]).is_err());
        let mut failed = model_report(&task);
        failed["cases"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|case| case["case"] == case_name)
            .unwrap()["status"] = json!("failed");
        assert!(VerifiedModels::new(&tasks, &[failed]).is_err());
    }
    assert!(VerifiedModels::new(
        &tasks,
        &[json!({"status":"passed","profile_id":task.profile.id})]
    )
    .is_err());
}

#[test]
fn green_registered_checks_cannot_satisfy_unknown_numerics_or_performance_obligations() {
    let mut plan = make_plan(&task());
    verify_obligations(&plan).unwrap();
    for layer in [EvidenceLayer::BackendNumerics, EvidenceLayer::Performance] {
        plan.obligations[0].layer = layer;
        plan.obligations[0].behavior = Behavior::KernelNumerics;
        plan.obligations[0].checkers = vec!["rms-norm-only".into()];
        assert!(verify_obligations(&plan).is_err());
    }
    plan = make_plan(&task());
    plan.obligations[0].checkers = vec!["unknown-checker".into()];
    assert!(verify_obligations(&plan).is_err());
    let group = contract_groups().remove(0);
    let contract = ContractReport {
        schema_version: 1,
        status: ferrum_bench_core::release_regression::contracts::ContractStatus::Passed,
        groups: vec![],
    };
    assert!(verify_contract_report(&contract_groups(), &contract).is_err());
    plan.obligations[0] = Obligation {
        behavior: group.behavior,
        layer: EvidenceLayer::Contract,
        entrypoints: group.entrypoints,
        scope: ObligationScope::Global,
        reason: String::new(),
        checkers: vec![group.id],
    };
    verify_obligations(&plan).unwrap();
    plan.obligations[0].behavior = Behavior::KernelNumerics;
    assert!(verify_obligations(&plan).is_err());
}

fn ci_run() -> Value {
    json!({"id":17,"head_sha":"a".repeat(40),"repository":{"full_name":"owner/repo"},"event":"workflow_dispatch","path":".github/workflows/release-delivery.yml","run_attempt":2,"status":"in_progress"})
}
fn ci_job() -> Value {
    json!({"id":21,"run_id":17,"run_attempt":2,"head_sha":"a".repeat(40),"name":"Quality / CI required","status":"completed","conclusion":"success"})
}
async fn ci_fixture(
    run: Value,
    jobs: Vec<Value>,
    status: u16,
    expect_jobs: bool,
) -> Result<(), String> {
    ci_fixture_with_windows(run, jobs, status, expect_jobs, None).await
}
async fn ci_fixture_with_windows(
    run: Value,
    jobs: Vec<Value>,
    status: u16,
    expect_jobs: bool,
    windows_attempt: Option<windows_assets::WindowsAttempts>,
) -> Result<(), String> {
    ci_fixture_with_validation(run, jobs, status, expect_jobs, windows_attempt, None).await
}
async fn ci_fixture_with_validation(
    run: Value,
    jobs: Vec<Value>,
    status: u16,
    expect_jobs: bool,
    windows_attempt: Option<windows_assets::WindowsAttempts>,
    cuda_policy: Option<&ReleaseCudaPolicy>,
) -> Result<(), String> {
    ci_fixture_with_capability(
        run,
        jobs,
        status,
        expect_jobs,
        windows_attempt,
        cuda_policy,
        cuda_policy.is_some(),
    )
    .await
}
async fn ci_fixture_with_capability(
    run: Value,
    jobs: Vec<Value>,
    status: u16,
    expect_jobs: bool,
    windows_attempt: Option<windows_assets::WindowsAttempts>,
    cuda_policy: Option<&ReleaseCudaPolicy>,
    sm120_required: bool,
) -> Result<(), String> {
    ci_fixture_with_runtime_source(
        run,
        jobs,
        status,
        expect_jobs,
        windows_attempt,
        cuda_policy,
        sm120_required,
        Sm120RuntimeSource::Ci,
    )
    .await
    .map(|_| ())
}
async fn ci_fixture_with_runtime_source(
    run: Value,
    jobs: Vec<Value>,
    status: u16,
    expect_jobs: bool,
    windows_attempt: Option<windows_assets::WindowsAttempts>,
    cuda_policy: Option<&ReleaseCudaPolicy>,
    sm120_required: bool,
    source: Sm120RuntimeSource,
) -> Result<Option<Sm120CiObservation>, String> {
    use tokio::{
        io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
        net::TcpListener,
    };
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let mut responses = vec![("/repos/owner/repo/actions/runs/17", run, status)];
    if expect_jobs {
        responses.push((
            "/repos/owner/repo/actions/runs/17/jobs?filter=all&per_page=100&page=1",
            json!({"total_count":jobs.len(),"jobs":jobs}),
            200,
        ));
    }
    // Read complete HTTP header lines asynchronously. Blocking a current-thread
    // Tokio test with a join/read timeout can prevent the client from progressing.
    let worker = tokio::spawn(async move {
        for (path, body, status) in responses {
            let (stream, _) = tokio::time::timeout(Duration::from_secs(3), listener.accept())
                .await
                .expect("missing expected CI request")
                .unwrap();
            let mut stream = BufReader::new(stream);
            let mut request_line = String::new();
            stream.read_line(&mut request_line).await.unwrap();
            assert_eq!(request_line, format!("GET {path} HTTP/1.1\r\n"));
            loop {
                let mut header = String::new();
                let count = stream.read_line(&mut header).await.unwrap();
                assert!(count > 0, "truncated CI request headers");
                if header == "\r\n" {
                    break;
                }
            }
            let body = body.to_string();
            let headers=format!("HTTP/1.1 {status} Fixture\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",body.len());
            stream
                .get_mut()
                .write_all(headers.as_bytes())
                .await
                .unwrap();
            stream.get_mut().write_all(body.as_bytes()).await.unwrap();
            stream.get_mut().shutdown().await.unwrap();
        }
    });
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(3))
        .build()
        .unwrap();
    let result = match (windows_attempt, cuda_policy) {
        (attempt, policy) if attempt.is_some() || policy.is_some() => ci_at_with_windows(
            &client,
            &url,
            "owner/repo",
            17,
            &"a".repeat(40),
            None,
            attempt,
            policy,
            sm120_required,
            source,
            recovery::CiInputs::default(),
        )
        .await
        .map(|(sm120, _)| sm120),
        _ => ci_at(&client, &url, "owner/repo", 17, &"a".repeat(40), None)
            .await
            .map(|_| None),
    };
    tokio::time::timeout(Duration::from_secs(3), worker)
        .await
        .expect("CI fixture did not finish expected requests")
        .unwrap();
    result
}

#[tokio::test]
async fn cuda_jobs_are_bound_to_the_actual_candidate_and_latest_attempt() {
    let mut local = ci_job();
    local["id"] = json!(31);
    local["name"] = json!("cuda-models");
    let mut cloud = ci_job();
    cloud["id"] = json!(32);
    cloud["name"] = json!("cuda-models-cloud");
    cloud["conclusion"] = json!("skipped");
    let policy = ReleaseCudaPolicy {
        model_limitations: Vec::new(),
        cloud: CloudCudaMode::Disabled,
        mandatory_local_profile_ids: vec!["small".into()],
        extended_cloud_profile_ids: vec!["large".into()],
        reason: "Required local model execution and optional cloud extension".into(),
    };
    let mut sm120 = ci_job();
    sm120["id"] = json!(33);
    sm120["name"] = json!("cuda-models-sm120");
    let verify = |mut jobs: Vec<Value>| {
        jobs.push(sm120.clone());
        ci_fixture_with_validation(ci_run(), jobs, 200, true, None, Some(&policy))
    };
    verify(vec![ci_job(), local.clone(), cloud.clone()])
        .await
        .unwrap();
    for field in ["head_sha", "run_id", "run_attempt"] {
        let mut foreign = local.clone();
        foreign[field] = match field {
            "head_sha" => json!("c".repeat(40)),
            "run_id" => json!(18),
            _ => json!(3),
        };
        assert!(verify(vec![ci_job(), foreign, cloud.clone()])
            .await
            .is_err());
    }
    let mut old = local.clone();
    old["id"] = json!(30);
    old["run_attempt"] = json!(1);
    local["conclusion"] = json!("failure");
    assert!(verify(vec![ci_job(), old.clone(), local, cloud.clone()])
        .await
        .is_err());
    assert!(verify(vec![ci_job(), cloud.clone()]).await.is_err());
    cloud["conclusion"] = json!("success");
    assert!(verify(vec![ci_job(), old, cloud]).await.is_err());
}

#[tokio::test]
async fn sm120_job_cannot_be_missing_foreign_or_superseded_by_failure() {
    let mut local = ci_job();
    local["id"] = json!(31);
    local["name"] = json!("cuda-models");
    let mut cloud = ci_job();
    cloud["id"] = json!(32);
    cloud["name"] = json!("cuda-models-cloud");
    cloud["conclusion"] = json!("skipped");
    let mut sm120 = ci_job();
    sm120["id"] = json!(33);
    sm120["name"] = json!("cuda-models-sm120");
    let policy = ReleaseCudaPolicy {
        model_limitations: Vec::new(),
        cloud: CloudCudaMode::Disabled,
        mandatory_local_profile_ids: vec!["small".into()],
        extended_cloud_profile_ids: vec!["large".into()],
        reason: "Both CUDA package architectures require model execution".into(),
    };
    let verify = |mut jobs: Vec<Value>| {
        jobs.extend([ci_job(), local.clone(), cloud.clone()]);
        ci_fixture_with_validation(ci_run(), jobs, 200, true, None, Some(&policy))
    };
    ci_fixture_with_capability(
        ci_run(),
        vec![ci_job(), local.clone(), cloud.clone()],
        200,
        true,
        None,
        Some(&policy),
        false,
    )
    .await
    .unwrap();
    verify(vec![sm120.clone()]).await.unwrap();
    assert!(verify(vec![]).await.is_err());
    let mut foreign = sm120.clone();
    foreign["head_sha"] = json!("c".repeat(40));
    assert!(verify(vec![foreign]).await.is_err());
    let mut old = sm120.clone();
    old["id"] = json!(34);
    old["run_attempt"] = json!(1);
    for conclusion in ["failure", "skipped", "cancelled"] {
        sm120["conclusion"] = json!(conclusion);
        assert!(verify(vec![old.clone(), sm120.clone()]).await.is_err());
    }
}

#[tokio::test]
async fn manual_sm120_preserves_actual_ci_failure_and_all_other_job_requirements() {
    let mut local = ci_job();
    local["id"] = json!(31);
    local["name"] = json!("cuda-models");
    let mut cloud = ci_job();
    cloud["id"] = json!(32);
    cloud["name"] = json!("cuda-models-cloud");
    cloud["conclusion"] = json!("skipped");
    let mut sm120 = ci_job();
    sm120["id"] = json!(33);
    sm120["name"] = json!("cuda-models-sm120");
    sm120["conclusion"] = json!("failure");
    sm120["steps"] = json!([{ "name": "Set up job", "conclusion": "failure" }]);
    let policy = ReleaseCudaPolicy {
        model_limitations: Vec::new(),
        cloud: CloudCudaMode::Disabled,
        mandatory_local_profile_ids: vec!["small".into()],
        extended_cloud_profile_ids: vec!["large".into()],
        reason: "Required actual CUDA runtime validation".into(),
    };
    let verify = |jobs| {
        ci_fixture_with_runtime_source(
            ci_run(),
            jobs,
            200,
            true,
            None,
            Some(&policy),
            true,
            Sm120RuntimeSource::Manual,
        )
    };
    let jobs = vec![ci_job(), local.clone(), cloud.clone(), sm120.clone()];
    let observed = verify(jobs.clone()).await.unwrap().unwrap();
    assert_eq!(observed.job_id, Some(33));
    assert_eq!(observed.run_attempt, Some(2));
    assert_eq!(observed.status, "completed");
    assert_eq!(observed.conclusion.as_deref(), Some("failure"));
    assert_eq!(observed.failed_steps, ["Set up job"]);
    let (distributions, _) = cuda_pair();
    let mut notes = "Candidate release.".to_owned();
    let coverage = sm120_runtime_coverage(
        &distributions,
        &Sm120RuntimePolicy::Required,
        Sm120RuntimeSource::Manual,
        Some(observed),
        &mut notes,
    )
    .unwrap()
    .unwrap();
    let coverage = serde_json::to_value(coverage).unwrap();
    assert_eq!(coverage["status"], "passed");
    assert_eq!(coverage["source"], "manual");
    assert_eq!(coverage["ci_job"]["conclusion"], "failure");
    assert_eq!(coverage["ci_job"]["failed_steps"], json!(["Set up job"]));
    assert!(notes.contains("**manually**"));
    assert!(notes.contains("conclusion: failure"));
    assert!(notes.contains("does not claim CI job success"));
    assert!(ci_fixture_with_capability(
        ci_run(),
        jobs.clone(),
        200,
        true,
        None,
        Some(&policy),
        true
    )
    .await
    .is_err());
    for index in [0, 1] {
        let mut invalid = jobs.clone();
        invalid[index]["conclusion"] = json!("failure");
        assert!(verify(invalid).await.is_err());
    }
    let mut invalid = jobs.clone();
    invalid[3]["head_sha"] = json!("c".repeat(40));
    assert!(verify(invalid).await.is_err());
    let mut invalid = jobs;
    invalid[2]["conclusion"] = json!("success");
    assert!(verify(invalid).await.is_err());
    let absent = verify(vec![ci_job(), local, cloud]).await.unwrap().unwrap();
    assert_eq!(absent.status, "not_observed");
    assert!(absent.job_id.is_none());
    assert!(absent.conclusion.is_none());
}

#[test]
fn manual_sm120_does_not_downgrade_required_models_device_or_archive() {
    validate_sm120_runtime_source(true, Sm120RuntimeSource::Manual).unwrap();
    assert!(validate_sm120_runtime_source(false, Sm120RuntimeSource::Manual).is_err());
    let (distributions, tasks) = cuda_pair();
    let reports: Vec<_> = tasks.iter().map(model_report).collect();
    assert!(VerifiedModels::new(&tasks, &reports[..1]).is_err());
    let models = VerifiedModels::new(&tasks, &reports).unwrap();
    assert!(
        verify_sm120_model_device(&distributions, &models, &Sm120RuntimePolicy::Required).is_err()
    );
    let sm89 = extract_only();
    let asset = distributions
        .values()
        .find(|asset| asset.cuda_variant == Some(CudaVariant::Sm120))
        .unwrap();
    let mut sm120 = sm89.clone();
    sm120.asset_name = asset.name.clone();
    sm120.asset_sha256 = asset.sha256.clone();
    sm120.binary_sha256 = asset.binary_sha256.clone();
    assert!(verify_installations(
        &distributions,
        &[sm89, sm120],
        &models,
        "2.3.4",
        &"a".repeat(40),
        &Sm120RuntimePolicy::Required
    )
    .is_err());
    assert!(sm120_runtime_coverage(
        &distributions,
        &Sm120RuntimePolicy::Required,
        Sm120RuntimeSource::Manual,
        None,
        &mut String::new()
    )
    .is_err());
}

fn windows_ci_job() -> Value {
    let mut windows = ci_job();
    windows["id"] = json!(23);
    windows["name"] = json!("stage-cuda / Stage Windows x86_64 CUDA sm89");
    windows["started_at"] = json!("2026-01-01T00:00:00Z");
    windows["completed_at"] = json!("2026-01-01T00:01:00Z");
    windows["steps"] = json!([{
        "name":"Upload staged assets", "number":1, "status":"completed", "conclusion":"success",
        "started_at":"2026-01-01T00:00:30Z", "completed_at":"2026-01-01T00:01:00Z"
    }]);
    windows
}

fn windows_cpu_ci_job() -> Value {
    let mut job = windows_ci_job();
    job["id"] = json!(25);
    job["name"] = json!("stage-cpu-windows / Stage Windows x86_64 CPU");
    job
}

#[tokio::test]
async fn windows_assets_require_the_latest_successful_staging_attempt() {
    let windows = windows_ci_job();
    ci_fixture_with_windows(
        ci_run(),
        vec![ci_job(), windows_cpu_ci_job(), windows.clone()],
        200,
        true,
        Some(windows_assets::WindowsAttempts { cpu: 2, cuda: 2 }),
    )
    .await
    .unwrap();
    // A publication-only retry may reuse this exact, still-latest staging job.
    let mut retry = ci_run();
    retry["run_attempt"] = json!(3);
    ci_fixture_with_windows(
        retry,
        vec![ci_job(), windows_cpu_ci_job(), windows.clone()],
        200,
        true,
        Some(windows_assets::WindowsAttempts { cpu: 2, cuda: 2 }),
    )
    .await
    .unwrap();
    for changed in [json!("failure"), json!("cancelled")] {
        let mut failure = windows.clone();
        failure["conclusion"] = changed;
        assert!(ci_fixture_with_windows(
            ci_run(),
            vec![ci_job(), windows_cpu_ci_job(), failure],
            200,
            true,
            Some(windows_assets::WindowsAttempts { cpu: 2, cuda: 2 })
        )
        .await
        .is_err());
    }
    assert!(ci_fixture_with_windows(
        ci_run(),
        vec![ci_job(), windows_cpu_ci_job(), windows],
        200,
        true,
        Some(windows_assets::WindowsAttempts { cpu: 2, cuda: 1 })
    )
    .await
    .is_err());
    assert!(ci_fixture_with_windows(
        ci_run(),
        vec![ci_job()],
        200,
        true,
        Some(windows_assets::WindowsAttempts { cpu: 2, cuda: 2 })
    )
    .await
    .is_err());
}

#[tokio::test]
async fn windows_staging_reuses_retry_clones_but_rejects_new_executions() {
    let original = windows_ci_job();
    let mut cloned = original.clone();
    cloned["id"] = json!(24);
    cloned["run_attempt"] = json!(3);
    let mut run = ci_run();
    run["run_attempt"] = json!(3);
    ci_fixture_with_windows(
        run.clone(),
        vec![
            ci_job(),
            windows_cpu_ci_job(),
            original.clone(),
            cloned.clone(),
        ],
        200,
        true,
        Some(windows_assets::WindowsAttempts { cpu: 2, cuda: 2 }),
    )
    .await
    .unwrap();
    for (field, value) in [
        ("started_at", json!("2026-01-01T00:00:01Z")),
        ("completed_at", json!("2026-01-01T00:01:01Z")),
        ("steps", json!([])),
        ("conclusion", json!("failure")),
        ("status", json!("in_progress")),
    ] {
        let mut changed = cloned.clone();
        changed[field] = value;
        assert!(
            ci_fixture_with_windows(
                run.clone(),
                vec![ci_job(), windows_cpu_ci_job(), original.clone(), changed],
                200,
                true,
                Some(windows_assets::WindowsAttempts { cpu: 2, cuda: 2 }),
            )
            .await
            .is_err(),
            "accepted changed {field}"
        );
    }
    assert!(ci_fixture_with_windows(
        run,
        vec![ci_job(), windows_cpu_ci_job(), cloned],
        200,
        true,
        Some(windows_assets::WindowsAttempts { cpu: 2, cuda: 2 }),
    )
    .await
    .is_err());
}

#[tokio::test]
async fn windows_cpu_and_cuda_assets_keep_independent_producer_attempts() {
    let cuda = windows_ci_job();
    let mut cpu = windows_cpu_ci_job();
    cpu["run_attempt"] = json!(1);
    let attempts = windows_assets::WindowsAttempts { cpu: 1, cuda: 2 };
    ci_fixture_with_windows(
        ci_run(),
        vec![ci_job(), cuda.clone(), cpu.clone()],
        200,
        true,
        Some(attempts),
    )
    .await
    .unwrap();
    // A new CPU execution must not invalidate a still-current CUDA receipt.
    let mut newer_cpu = windows_cpu_ci_job();
    newer_cpu["id"] = json!(26);
    newer_cpu["started_at"] = json!("2026-01-01T00:02:00Z");
    newer_cpu["completed_at"] = json!("2026-01-01T00:03:00Z");
    for conclusion in ["failure", "success"] {
        newer_cpu["conclusion"] = json!(conclusion);
        assert!(ci_fixture_with_windows(
            ci_run(),
            vec![ci_job(), cuda.clone(), cpu.clone(), newer_cpu.clone()],
            200,
            true,
            Some(attempts)
        )
        .await
        .is_err());
    }
    ci_fixture_with_windows(
        ci_run(),
        vec![ci_job(), cuda.clone(), newer_cpu],
        200,
        true,
        Some(windows_assets::WindowsAttempts { cpu: 2, cuda: 2 }),
    )
    .await
    .unwrap();
    assert!(ci_fixture_with_windows(
        ci_run(),
        vec![ci_job(), cuda.clone()],
        200,
        true,
        Some(attempts)
    )
    .await
    .is_err());
    assert!(ci_fixture_with_windows(
        ci_run(),
        vec![ci_job(), cuda, cpu],
        200,
        true,
        Some(windows_assets::WindowsAttempts { cpu: 2, cuda: 2 })
    )
    .await
    .is_err());
}

#[tokio::test]
async fn required_ci_job_must_match_workflow_candidate_and_latest_execution() {
    ci_fixture(ci_run(), vec![ci_job()], 200, true)
        .await
        .unwrap();
    let mut push = ci_run();
    push["event"] = json!("push");
    ci_fixture(push, vec![ci_job()], 200, true).await.unwrap();
    for field in ["conclusion", "status", "name", "head_sha"] {
        let mut job = ci_job();
        job[field] = json!(match field {
            "conclusion" => "failure",
            "status" => "in_progress",
            "name" => "Some other green job",
            _ => "another candidate",
        });
        assert!(ci_fixture(ci_run(), vec![job], 200, true).await.is_err());
    }
    for field in ["event", "path", "head_sha"] {
        let mut run = ci_run();
        run[field] = json!(match field {
            "event" => "pull_request",
            "path" => ".github/workflows/ci.yml",
            _ => "another candidate",
        });
        assert!(ci_fixture(run, vec![], 200, false).await.is_err());
    }
    assert!(ci_fixture(ci_run(), vec![], 503, false)
        .await
        .unwrap_err()
        .contains("status unknown"));
}

#[tokio::test]
async fn publication_retry_reuses_unrerun_quality_but_never_hides_a_newer_failure() {
    let mut previous = ci_job();
    previous["id"] = json!(11);
    previous["run_attempt"] = json!(1);
    let publishing = json!({"id":22,"run_id":17,"run_attempt":2,"head_sha":"a".repeat(40),"name":"Publish channels","status":"in_progress","conclusion":null});
    ci_fixture(ci_run(), vec![previous.clone(), publishing], 200, true)
        .await
        .unwrap();
    for (status, conclusion) in [
        ("completed", json!("failure")),
        ("queued", Value::Null),
        ("in_progress", Value::Null),
    ] {
        let mut current = ci_job();
        current["status"] = json!(status);
        current["conclusion"] = conclusion;
        assert!(
            ci_fixture(ci_run(), vec![current, previous.clone()], 200, true)
                .await
                .unwrap_err()
                .contains("latest Quality"),
            "older successful execution cannot replace the most recent Quality job"
        );
    }
    let mut old_failure = previous.clone();
    old_failure["conclusion"] = json!("failure");
    ci_fixture(ci_run(), vec![old_failure, ci_job()], 200, true)
        .await
        .unwrap();
    let mut future = ci_job();
    future["run_attempt"] = json!(3);
    assert!(ci_fixture(ci_run(), vec![previous, future], 200, true)
        .await
        .is_err());
}

#[tokio::test]
async fn distribution_rehashes_embedded_binary_and_reaudits_raw_dependencies() {
    let directory = tempfile::tempdir().unwrap();
    let payload = directory.path().join("payload");
    fs::create_dir(&payload).unwrap();
    fs::write(payload.join("ferrum"), b"tiny binary fixture").unwrap();
    let name = "fixture.tar.gz";
    let archive = directory.path().join(name);
    let output = std::process::Command::new("tar")
        .arg("-czf")
        .arg(&archive)
        .arg("-C")
        .arg(&payload)
        .arg("ferrum")
        .output()
        .unwrap();
    assert!(output.status.success());
    let audit = "ferrum: ELF 64-bit executable\n\tlibc.so.6 => /lib/libc.so.6 (0x00001234)\n";
    let input = CandidateInput {
        version: "2.3.4".into(),
        release_candidate_sha: "a".repeat(40),
        release_candidate_tag: "v2.3.4-rc.1".into(),
        staging_label: "fixture".into(),
        workflow_run_id: "17".into(),
        workflow_run_attempt: "2".into(),
    };
    let abi_input = AbiInput {
        backend: staging::Backend::Cpu,
        target_triple: "x86_64-unknown-linux-gnu".into(),
        cargo_features: vec![],
        cuda_compute_capability: None,
        cuda_toolkit_image: None,
    };
    let generated = staging::generate_manifests(
        &input,
        &abi_input,
        name,
        &fs::read(&archive).unwrap(),
        b"tiny binary fixture",
        "native.dependencies.txt",
        audit,
    )
    .unwrap();
    let abi_path = directory.path().join(format!("{name}.abi.json"));
    for (suffix, value) in [
        (".abi.json", &generated.abi),
        (".version.json", &generated.version),
        (".dependency.json", &generated.dependency),
    ] {
        fs::write(
            directory.path().join(format!("{name}{suffix}")),
            serde_json::to_vec(value).unwrap(),
        )
        .unwrap();
    }
    fs::write(
        directory.path().join(format!("{name}.sha256")),
        generated.asset_checksum,
    )
    .unwrap();
    fs::write(
        directory.path().join(format!("{name}.binary.sha256")),
        generated.binary_checksum,
    )
    .unwrap();
    fs::write(directory.path().join("native.dependencies.txt"), audit).unwrap();
    let capability = cuda_assets::CudaDeliveryCapability::default();
    let accepted = distribution(&abi_path, "2.3.4", &"a".repeat(40), &capability)
        .await
        .unwrap();
    assert!(accepted
        .assets
        .iter()
        .any(|asset| asset.name == "native.dependencies.txt"));
    assert!(!accepted.assets.iter().any(|asset| asset.name == "payload"));
    let mut altered = generated.abi.clone();
    altered["binary_sha256"] = json!("d".repeat(64));
    fs::write(&abi_path, serde_json::to_vec(&altered).unwrap()).unwrap();
    assert!(
        distribution(&abi_path, "2.3.4", &"a".repeat(40), &capability)
            .await
            .unwrap_err()
            .contains("actual archive/binary")
    );
    fs::write(&abi_path, serde_json::to_vec(&generated.abi).unwrap()).unwrap();
    fs::write(
        directory.path().join("native.dependencies.txt"),
        "ferrum: ELF 64-bit executable\n\tlibpython3.so => /lib/libpython3.so (0x00001234)\n",
    )
    .unwrap();
    assert!(
        distribution(&abi_path, "2.3.4", &"a".repeat(40), &capability)
            .await
            .is_err(),
        "a false forbidden-runtime summary must not bypass raw dependency audit"
    );
}

#[test]
fn plan_version_must_advance_its_formal_base_even_when_resuming_the_candidate() {
    let mut document = plan_document(&make_plan(&task()));
    document["provenance"]["release_base_tag"] = json!("v2.3.3");
    verify_plan_version(&document, "2.3.4").unwrap();
    // A published candidate's own tag is not its preceding release base.
    verify_plan_version(&document, "2.3.4").unwrap();
    for base in [
        Value::Null,
        json!("2.3.3"),
        json!("v2.3.4"),
        json!("v2.4.0"),
        json!("v2.3.3-rc.1"),
        json!("native-cuda-v2.3.3"),
        json!("v2.3.3\n"),
    ] {
        document["provenance"]["release_base_tag"] = base;
        assert!(verify_plan_version(&document, "2.3.4").is_err());
    }
}

async fn published_fixture(
    pages: Vec<(u16, Value)>,
    target: &str,
) -> Result<Option<semver::Version>, String> {
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let worker = tokio::spawn(async move {
        for (index, (status, value)) in pages.into_iter().enumerate() {
            let (socket, _) = tokio::time::timeout(Duration::from_secs(3), listener.accept())
                .await
                .expect("missing release inventory request")
                .unwrap();
            let mut socket = BufReader::new(socket);
            let mut line = String::new();
            socket.read_line(&mut line).await.unwrap();
            assert_eq!(
                line,
                format!(
                    "GET /repos/owner/repo/releases?per_page=100&page={} HTTP/1.1\r\n",
                    index + 1
                )
            );
            loop {
                let mut header = String::new();
                assert!(socket.read_line(&mut header).await.unwrap() > 0);
                if header == "\r\n" {
                    break;
                }
            }
            let body = value.to_string();
            let response = format!("HTTP/1.1 {status} Fixture\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            socket
                .get_mut()
                .write_all(response.as_bytes())
                .await
                .unwrap();
            socket.get_mut().shutdown().await.unwrap();
        }
    });
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(3))
        .build()
        .unwrap();
    let result = public_version_at(&client, &url, "owner/repo", target, None).await;
    tokio::time::timeout(Duration::from_secs(3), worker)
        .await
        .unwrap()
        .unwrap();
    result
}

fn published(tag: &str) -> Value {
    json!({"tag_name": tag, "draft": false, "prerelease": false, "published_at": "2026-09-01T00:00:00Z"})
}

#[tokio::test]
async fn published_inventory_rejects_historical_downgrades_but_allows_identical_version_resume() {
    let mut draft = published("v99.0.0");
    draft["draft"] = json!(true);
    let mut prerelease = published("v100.0.0");
    prerelease["prerelease"] = json!(true);
    let rows = json!([
        published("v2.3.9"),
        published("v2.3.10"),
        published("native-cuda-v101"),
        published("v102.0.0-rc.1"),
        draft,
        prerelease
    ]);
    for target in ["2.3.10", "2.3.11", "3.0.0"] {
        published_fixture(vec![(200, rows.clone())], target)
            .await
            .unwrap();
    }
    assert!(published_fixture(vec![(200, rows)], "2.3.9")
        .await
        .unwrap_err()
        .contains("refusing downgrade"));
    // GitHub pages are ordered by release creation, not semantic version. A
    // higher formal release on a later page must not be missed behind native assets.
    let first_page = json!(vec![published("native-operator-assets"); 100]);
    assert!(published_fixture(
        vec![(200, first_page), (200, json!([published("v3.0.0")]))],
        "2.3.10"
    )
    .await
    .unwrap_err()
    .contains("refusing downgrade"));
    published_fixture(vec![(200, json!([]))], "2.3.10")
        .await
        .unwrap();
}

#[tokio::test]
async fn launcher_uses_latest_published_predecessor_even_on_resume() {
    let mut draft = published("v2.3.11");
    draft["draft"] = json!(true);
    let mut preview = published("v2.3.12");
    preview["prerelease"] = json!(true);
    let mut first = vec![published("native-assets"); 100];
    first[..4].clone_from_slice(&[
        published("v2.3.9"),
        draft,
        preview,
        published("v2.3.13-rc.1"),
    ]);
    for resume in [false, true] {
        if resume {
            first[4] = published("v2.3.13");
        }
        let previous = published_fixture(
            vec![(200, json!(first)), (200, json!([published("v2.3.10")]))],
            "2.3.13",
        )
        .await
        .unwrap();
        assert_eq!(
            launcher_tag(previous.clone(), "v2.3.12").unwrap(),
            "v2.3.10"
        );
        assert_eq!(
            launcher_tag(previous.clone(), "v2.3.10").unwrap(),
            "v2.3.10"
        );
        assert!(launcher_tag(previous, "v2.3.9").is_err());
    }
    assert!(launcher_tag(None, "v2.3.12").is_err());
}

#[tokio::test]
async fn unknown_published_inventory_is_never_treated_as_no_previous_release() {
    for (status, body) in [
        (503, json!({"error": "unavailable"})),
        (200, json!({"message": "not an inventory"})),
        (200, json!([{"tag_name": "v1.0.0"}])),
        (
            200,
            json!([{"tag_name": "v1.0.0", "draft": false, "prerelease": false}]),
        ),
    ] {
        assert!(published_fixture(vec![(status, body)], "2.3.10")
            .await
            .is_err());
    }
}

#[test]
fn performance_deferral_requires_the_committed_policy_and_cannot_hide_correctness() {
    use ferrum_bench_core::release_regression::DeferredPerformance;
    let mut plan = make_plan(&task());
    let mut performance = plan.obligations[0].clone();
    performance.behavior = Behavior::Performance;
    performance.layer = EvidenceLayer::Performance;
    let reason = "Complete comparison after the usability release";
    plan.deferred_performance = Some(DeferredPerformance {
        reason: reason.into(),
        obligations: vec![performance],
    });
    assert!(verify_performance_policy(&plan, &json!({})).is_err());
    assert!(
        verify_performance_policy(&plan, &json!({"release_performance":{"mode":"required"}}))
            .is_err()
    );
    let catalog = json!({"release_performance":{"mode":"deferred","reason":reason}});
    verify_performance_policy(&plan, &catalog).unwrap();
    release_plan(&plan_document(&plan)).unwrap();
    assert!(verify_performance_policy(
        &plan,
        &json!({"release_performance":{"mode":"deferred","reason":"unrelated reason"}})
    )
    .is_err());
    plan.deferred_performance
        .as_mut()
        .unwrap()
        .obligations
        .push(plan.obligations[0].clone());
    assert!(verify_performance_policy(&plan, &catalog).is_err());
    assert!(release_plan(&plan_document(&plan)).is_err());
}
