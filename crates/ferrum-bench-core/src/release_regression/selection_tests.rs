use super::*;
use ferrum_types::ModelOutputProtocol;

fn target(
    architecture: &str,
    protocol: ModelOutputProtocol,
    precision: &str,
    backend: Backend,
) -> ExecutionTarget {
    ExecutionTarget {
        architecture: architecture.into(),
        protocol,
        precision: precision.into(),
        backend,
        execution_path: "production-plan-runtime".into(),
    }
}

fn profile(id: &str, target: ExecutionTarget) -> ModelProfile {
    ModelProfile {
        gguf: None,
        reasoning_protocol: ferrum_types::ModelReasoningProtocol::PromptOpened,
        id: id.into(),
        model: format!("fixture/{id}"),
        target,
        available: true,
        estimate: None,
    }
}

fn input(stage: Stage, targets: Vec<ExecutionTarget>, profiles: Vec<ModelProfile>) -> PlanInput {
    PlanInput {
        release_cpu: Default::default(),
        release_cuda: None,
        release_metal: None,
        release_profile_ids: Vec::new(),
        release_performance: Default::default(),
        stage,
        impact: Impact {
            areas: Vec::new(),
            paths: Vec::new(),
            unknown_paths: Vec::new(),
            product_contract_changed: false,
        },
        profiles,
        quick_start_profile_ids: Vec::new(),
        required_targets: targets,
        checks: Vec::new(),
    }
}

fn text_target(precision: &str, backend: Backend) -> ExecutionTarget {
    target("dense", ModelOutputProtocol::Text, precision, backend)
}

fn estimate(duration: u64, rate: Option<u64>, currency: Option<&str>) -> CostEstimate {
    CostEstimate {
        download_ms: 0,
        load_ms: 0,
        check_ms: duration,
        setup_ms: 0,
        cleanup_ms: 0,
        billable_ms: duration,
        hourly_rate_microunits: rate,
        fixed_cost_microunits: Some(0),
        currency: currency.map(str::to_owned),
    }
}

fn selected_ids(plan: &Plan) -> Vec<&str> {
    plan.selected
        .iter()
        .map(|selected| selected.profile.id.as_str())
        .collect()
}

fn obligation_owners(plan: &Plan, obligation: usize) -> Vec<&str> {
    plan.selected
        .iter()
        .filter(|selected| selected.obligations.contains(&obligation))
        .map(|selected| selected.profile.id.as_str())
        .collect()
}

fn cuda_lane_input() -> PlanInput {
    let local_target = text_target("bf16", Backend::Cuda);
    let cloud_target = target(
        "mixture",
        ModelOutputProtocol::HarmonyGptOss,
        "mxfp4",
        Backend::Cuda,
    );
    let mut local = profile("local", local_target.clone());
    local.model = format!("owner/small@{}", "a".repeat(40));
    let mut cloud = profile("cloud", cloud_target.clone());
    cloud.model = format!("owner/large@{}", "b".repeat(40));
    let mut request = input(
        Stage::Release,
        vec![local_target, cloud_target],
        vec![local, cloud],
    );
    request.release_cuda = Some(ReleaseCudaPolicy {
        cloud: CloudCudaMode::Disabled,
        mandatory_local_profile_ids: vec!["local".into()],
        extended_cloud_profile_ids: vec!["cloud".into()],
        model_limitations: Vec::new(),
        reason: "Cloud model behavior is optional, never replaced by numerical contracts.".into(),
    });
    request.release_profile_ids = vec!["cloud".into()];
    request.quick_start_profile_ids = vec!["local".into()];
    request.impact.areas = vec![
        ChangeArea::Kernel,
        ChangeArea::Template,
        ChangeArea::Scheduler,
    ];
    request.release_performance = ReleasePerformancePolicy::Deferred {
        reason: "Comparative performance is separate.".into(),
    };
    request.checks = super::super::model_schedule::model_check_descriptors();
    request
}

#[test]
fn optional_cuda_models_do_not_remove_numerical_safety_or_claim_extended_passes() {
    let mut request = cuda_lane_input();
    let disabled = plan(&request).unwrap();
    disabled.validate_cuda_policy().unwrap();
    assert_eq!(selected_ids(&disabled), ["local"]);
    assert!(!disabled.extended_not_run.is_empty());
    assert!(disabled
        .extended_not_run
        .iter()
        .all(|o| o.layer == EvidenceLayer::ModelRuntime));
    assert!(disabled.extended_not_run.iter().any(
        |o| matches!(&o.scope, ObligationScope::Profile { profile_id, .. } if profile_id == "cloud")
    ));
    assert!(disabled.obligations.iter().any(|o| o.layer == EvidenceLayer::BackendNumerics && matches!(&o.scope, ObligationScope::Target { target } if target.precision == "mxfp4")));
    request.release_cuda.as_mut().unwrap().cloud = CloudCudaMode::Required;
    let enabled = plan(&request).unwrap();
    enabled.validate_cuda_policy().unwrap();
    assert!(enabled.extended_not_run.is_empty());
    assert_eq!(selected_ids(&enabled), ["cloud", "local"]);
    let non_model = |plan: &Plan| {
        plan.obligations
            .iter()
            .filter(|o| o.layer != EvidenceLayer::ModelRuntime)
            .cloned()
            .collect::<Vec<_>>()
    };
    assert_eq!(non_model(&disabled), non_model(&enabled));
    assert_eq!(disabled.deferred_performance, enabled.deferred_performance);
    let schedule = super::super::model_schedule::model_task_schedule(&enabled);
    assert!(schedule.unsupported_obligations.is_empty());
    for run in schedule.runs {
        assert_eq!(
            run.cuda_lane,
            request.release_cuda.as_ref().unwrap().lane(&run.profile.id)
        );
    }
}

#[test]
fn cuda_policy_rejects_unclassified_overlapping_unpinned_and_optional_quick_starts() {
    let request = cuda_lane_input();
    let mut changed = request.clone();
    changed
        .release_cuda
        .as_mut()
        .unwrap()
        .extended_cloud_profile_ids
        .push("local".into());
    assert!(plan(&changed).is_err());
    let mut changed = request.clone();
    changed
        .profiles
        .push(profile("unknown", text_target("q4", Backend::Cuda)));
    assert!(plan(&changed).is_err());
    let mut changed = request.clone();
    changed.profiles[0].model = "owner/unpinned".into();
    assert!(plan(&changed).is_err());
    let mut changed = request;
    changed.quick_start_profile_ids = vec!["cloud".into()];
    assert!(plan(&changed).is_err());
}

#[test]
fn enabled_cloud_never_steals_shared_local_protocol_checks() {
    let mut request = cuda_lane_input();
    request.profiles[1].target = request.profiles[0].target.clone();
    request.required_targets = vec![request.profiles[0].target.clone()];
    request.profiles[1].estimate = Some(estimate(1, None, None));
    let disabled = plan(&request).unwrap();
    request.release_cuda.as_mut().unwrap().cloud = CloudCudaMode::Required;
    let enabled = plan(&request).unwrap();
    let local_checks = |plan: &Plan| {
        super::super::model_schedule::model_task_schedule(plan)
            .runs
            .into_iter()
            .find(|run| run.profile.id == "local")
            .unwrap()
            .checks
    };
    assert_eq!(local_checks(&disabled), local_checks(&enabled));
    let cloud = enabled
        .selected
        .iter()
        .find(|selected| selected.profile.id == "cloud")
        .unwrap();
    assert!(cloud.obligations.iter().all(|index| matches!(&enabled.obligations[*index].scope, ObligationScope::Profile { profile_id, .. } if profile_id == "cloud")));
    let mut forged = disabled;
    forged.extended_not_run[0].layer = EvidenceLayer::BackendNumerics;
    assert!(forged.validate_cuda_policy().is_err());
}

#[test]
fn frozen_cuda_policy_cannot_omit_required_profiles_or_change_their_backend() {
    let mut request = cuda_lane_input();
    request.release_cuda.as_mut().unwrap().cloud = CloudCudaMode::Required;
    let complete = plan(&request).unwrap();
    for id in ["local", "cloud"] {
        let mut omitted = complete.clone();
        omitted
            .selected
            .retain(|selected| selected.profile.id != id);
        assert!(omitted.validate_cuda_policy().is_err());
        let mut wrong_backend = complete.clone();
        wrong_backend
            .selected
            .iter_mut()
            .find(|selected| selected.profile.id == id)
            .unwrap()
            .profile
            .target
            .backend = Backend::Cpu;
        assert!(wrong_backend.validate_cuda_policy().is_err());
    }
}

fn limited_cuda_input() -> PlanInput {
    let mut request = cuda_lane_input();
    request.profiles[1].target = request.profiles[0].target.clone();
    request.required_targets = vec![request.profiles[0].target.clone()];
    request.impact.areas.extend([
        ChangeArea::Architecture,
        ChangeArea::Tools,
        ChangeArea::Structured,
    ]);
    request.release_cuda.as_mut().unwrap().model_limitations = vec![ModelCapabilityLimitation {
        profile_id: "local".into(),
        model_source: request.profiles[0].model.clone(),
        behaviors: vec![
            Behavior::ArchitectureState,
            Behavior::ToolSelection,
            Behavior::ToolHandoff,
            Behavior::ToolContinuation,
        ],
        reason: "Reference execution reproduces the model-dependent semantic failure.".into(),
        evidence: "docs/validation/model-capability-fixture.md".into(),
    }];
    request
}

#[test]
fn model_limitations_disclose_only_unrepresented_semantics_and_keep_hard_checks() {
    let request = limited_cuda_input();
    let limited = plan(&request).unwrap();
    limited.validate_release_policies().unwrap();
    let mut unrestricted = request.clone();
    unrestricted
        .release_cuda
        .as_mut()
        .unwrap()
        .model_limitations
        .clear();
    let unrestricted = plan(&unrestricted).unwrap();
    assert!(!limited.model_limitations_not_run.is_empty());
    let policy = request.release_cuda.as_ref().unwrap();
    for obligation in &limited.model_limitations_not_run {
        assert_eq!(obligation.layer, EvidenceLayer::ModelRuntime);
        assert!(policy.limits("local", obligation.behavior));
        assert!(
            obligation.checkers.is_empty(),
            "not-run is never executed evidence"
        );
    }
    let non_model = |plan: &Plan| {
        plan.obligations
            .iter()
            .filter(|o| o.layer != EvidenceLayer::ModelRuntime)
            .cloned()
            .collect::<Vec<_>>()
    };
    assert_eq!(non_model(&limited), non_model(&unrestricted));
    for behavior in [
        Behavior::ArchitectureState,
        Behavior::ToolSelection,
        Behavior::ToolHandoff,
        Behavior::ToolContinuation,
    ] {
        assert!(limited
            .obligations
            .iter()
            .any(|o| o.layer == EvidenceLayer::Contract && o.behavior == behavior));
        assert!(limited
            .model_limitations_not_run
            .iter()
            .any(|o| o.behavior == behavior));
    }
    assert!(limited
        .obligations
        .iter()
        .any(|o| o.layer == EvidenceLayer::BackendNumerics));
    assert!(limited
        .obligations
        .iter()
        .any(|o| o.layer == EvidenceLayer::ModelRuntime
            && o.behavior == Behavior::StructuredValidity));
    let schedule = super::super::model_schedule::model_task_schedule(&limited);
    assert!(schedule.unsupported_obligations.is_empty());
    let local = schedule
        .runs
        .iter()
        .find(|run| run.profile.id == "local")
        .unwrap();
    assert!(local
        .checks
        .contains(&super::super::model_tasks::ModelCheck::Basic));
    assert!(local
        .checks
        .contains(&super::super::model_tasks::ModelCheck::Structured));
    assert!(!local
        .checks
        .contains(&super::super::model_tasks::ModelCheck::State));
    assert!(!local
        .checks
        .contains(&super::super::model_tasks::ModelCheck::Tools));
    for (index, obligation) in limited
        .obligations
        .iter()
        .enumerate()
        .filter(|(_, o)| o.layer == EvidenceLayer::ModelRuntime)
    {
        assert_eq!(
            obligation_owners(&limited, index),
            ["local"],
            "{obligation:?}"
        );
    }
}

#[test]
fn enabled_cloud_replaces_limited_local_semantics_but_not_its_basic_execution() {
    let mut request = limited_cuda_input();
    request.release_cuda.as_mut().unwrap().cloud = CloudCudaMode::Required;
    let planned = plan(&request).unwrap();
    planned.validate_release_policies().unwrap();
    assert!(planned.model_limitations_not_run.is_empty());
    assert!(planned.extended_not_run.is_empty());
    for (index, obligation) in planned.obligations.iter().enumerate().filter(|(_, o)| {
        o.layer == EvidenceLayer::ModelRuntime
            && request
                .release_cuda
                .as_ref()
                .unwrap()
                .limits("local", o.behavior)
    }) {
        assert_eq!(
            obligation_owners(&planned, index),
            ["cloud"],
            "{obligation:?}"
        );
    }
    let schedule = super::super::model_schedule::model_task_schedule(&planned);
    assert!(schedule.unsupported_obligations.is_empty());
    let checks = |id| {
        &schedule
            .runs
            .iter()
            .find(|run| run.profile.id == id)
            .unwrap()
            .checks
    };
    assert!(checks("local").contains(&super::super::model_tasks::ModelCheck::Basic));
    assert!(checks("cloud").contains(&super::super::model_tasks::ModelCheck::State));
    assert!(checks("cloud").contains(&super::super::model_tasks::ModelCheck::Tools));
}

#[test]
fn model_limitations_do_not_hide_an_enabled_representatives_missing_checker() {
    let mut request = limited_cuda_input();
    request.release_cuda.as_mut().unwrap().cloud = CloudCudaMode::Required;
    request
        .checks
        .retain(|check| check.behavior != Behavior::ToolContinuation);
    let planned = plan(&request).unwrap();
    assert!(planned.model_limitations_not_run.is_empty());
    let index = planned
        .obligations
        .iter()
        .position(|o| {
            o.layer == EvidenceLayer::ModelRuntime && o.behavior == Behavior::ToolContinuation
        })
        .unwrap();
    assert_eq!(obligation_owners(&planned, index), ["cloud"]);
    assert!(planned
        .gaps
        .contains(&Gap::UnassignedCheck { obligation: index }));
}

#[test]
fn model_limitations_do_not_make_unavailable_or_different_execution_paths_representative() {
    let mut request = limited_cuda_input();
    request.release_cuda.as_mut().unwrap().cloud = CloudCudaMode::Required;
    request.profiles[1].available = false;
    let unavailable = plan(&request).unwrap();
    assert!(!unavailable.model_limitations_not_run.is_empty());
    assert!(unavailable.gaps.iter().any(
        |gap| matches!(gap, Gap::MissingReleaseProfile { profile_id } if profile_id == "cloud")
    ));
    assert!(unavailable.validate_release_policies().is_err());
    request.profiles[1].available = true;
    request.profiles[1].target.execution_path = "other-executor".into();
    let different = plan(&request).unwrap();
    assert!(!different.model_limitations_not_run.is_empty());
    assert!(different
        .model_limitations_not_run
        .iter()
        .all(
            |o| profile_covers(&request.profiles[0], o) && !profile_covers(&request.profiles[1], o)
        ));
    request.stage = Stage::PullRequest;
    let pr = plan(&request).unwrap();
    assert!(
        pr.model_limitations_not_run.is_empty(),
        "release declarations must not suppress PR checks"
    );
    assert!(pr.release_cuda.is_none());
}

#[test]
fn model_limitations_reject_invalid_declarations_and_preserve_legacy_absence() {
    let request = limited_cuda_input();
    let invalid: &[fn(&mut ModelCapabilityLimitation)] = &[
        |limit| limit.behaviors = vec![Behavior::ModelForward],
        |limit| limit.behaviors = vec![Behavior::StructuredValidity],
        |limit| limit.behaviors.push(Behavior::ArchitectureState),
        |limit| limit.evidence.clear(),
        |limit| limit.reason.clear(),
        |limit| limit.behaviors = vec![Behavior::ToolSelection],
        |limit| limit.model_source = format!("owner/small@{}", "c".repeat(40)),
        |limit| limit.model_source = "owner/small".into(),
    ];
    for mutate in invalid {
        let mut changed = request.clone();
        mutate(&mut changed.release_cuda.as_mut().unwrap().model_limitations[0]);
        assert!(plan(&changed).is_err());
    }
    let mut duplicate = request.clone();
    let limitations = &mut duplicate.release_cuda.as_mut().unwrap().model_limitations;
    limitations.push(limitations[0].clone());
    assert!(plan(&duplicate).is_err());

    let mut restored = request;
    restored
        .release_cuda
        .as_mut()
        .unwrap()
        .model_limitations
        .clear();
    let mut legacy = serde_json::to_value(&restored).unwrap();
    legacy["release_cuda"]
        .as_object_mut()
        .unwrap()
        .remove("model_limitations");
    let legacy: PlanInput = serde_json::from_value(legacy).unwrap();
    let restored = plan(&restored).unwrap();
    assert_eq!(restored, plan(&legacy).unwrap());
    assert!(restored.model_limitations_not_run.is_empty());
    let schedule = super::super::model_schedule::model_task_schedule(&restored);
    let local = schedule
        .runs
        .iter()
        .find(|run| run.profile.id == "local")
        .unwrap();
    assert!(local
        .checks
        .contains(&super::super::model_tasks::ModelCheck::State));
    assert!(local
        .checks
        .contains(&super::super::model_tasks::ModelCheck::Tools));
}

fn metal_lane_input() -> PlanInput {
    let local_target = text_target("bf16", Backend::Metal);
    let extended_target = target(
        "mixture",
        ModelOutputProtocol::Text,
        "mixed-4bit",
        Backend::Metal,
    );
    let mut local = profile("metal-local", local_target.clone());
    local.model = format!("owner/local@{}", "c".repeat(40));
    let mut extended = profile("metal-extended", extended_target.clone());
    extended.model = format!("owner/extended@{}", "d".repeat(40));
    let mut request = input(
        Stage::Release,
        vec![local_target, extended_target],
        vec![local, extended],
    );
    request.release_metal = Some(ReleaseMetalPolicy {
        mandatory_local_profile_ids: vec!["metal-local".into()],
        extended_profile_ids: vec!["metal-extended".into()],
        model_limitations: Vec::new(),
        reason: "Run bounded local model representatives; larger model coverage is not run.".into(),
    });
    request.quick_start_profile_ids = vec!["metal-local".into()];
    request.impact.areas = vec![
        ChangeArea::Kernel,
        ChangeArea::Template,
        ChangeArea::Scheduler,
    ];
    request.release_performance = ReleasePerformancePolicy::Deferred {
        reason: "Measurements remain separate.".into(),
    };
    request.checks = super::super::model_schedule::model_check_descriptors();
    request
}

fn limited_metal_input() -> PlanInput {
    let mut request = metal_lane_input();
    request.impact.areas.extend([
        ChangeArea::Architecture,
        ChangeArea::Tools,
        ChangeArea::Structured,
        ChangeArea::Build,
    ]);
    request.release_metal.as_mut().unwrap().model_limitations = vec![ModelCapabilityLimitation {
        profile_id: request.profiles[0].id.clone(),
        model_source: request.profiles[0].model.clone(),
        behaviors: vec![Behavior::ArchitectureState],
        reason: "Independent reference evidence identifies this semantic limitation.".into(),
        evidence: "docs/validation/model-capability-fixture.md".into(),
    }];
    request
}

#[test]
fn metal_model_limitations_keep_basic_hard_checks_and_unlimited_semantics() {
    use super::super::model_tasks::ModelCheck;
    let mut request = limited_metal_input();
    assert!(request.release_cuda.is_none());
    let limited = plan(&request).unwrap();
    limited.validate_release_policies().unwrap();
    let mut unrestricted = request.clone();
    unrestricted
        .release_metal
        .as_mut()
        .unwrap()
        .model_limitations
        .clear();
    let full = plan(&unrestricted).unwrap();
    let hard = |plan: &Plan| {
        plan.obligations
            .iter()
            .filter(|o| o.layer != EvidenceLayer::ModelRuntime)
            .cloned()
            .collect::<Vec<_>>()
    };
    assert_eq!(hard(&limited), hard(&full));
    for layer in [
        EvidenceLayer::Contract,
        EvidenceLayer::BackendNumerics,
        EvidenceLayer::Installation,
    ] {
        assert!(limited.obligations.iter().any(|o| o.layer == layer));
    }
    assert!(!limited.model_limitations_not_run.is_empty());
    assert!(limited.model_limitations_not_run.iter().all(|o| {
        o.layer == EvidenceLayer::ModelRuntime
            && o.behavior == Behavior::ArchitectureState
            && o.checkers.is_empty()
            && profile_covers(&request.profiles[0], o)
    }));
    let schedule = super::super::model_schedule::model_task_schedule(&limited);
    assert!(schedule.unsupported_obligations.is_empty());
    let local = schedule
        .runs
        .iter()
        .find(|run| run.profile.id == "metal-local")
        .unwrap();
    for check in [ModelCheck::Basic, ModelCheck::Tools, ModelCheck::Structured] {
        assert!(local.checks.contains(&check));
    }
    assert!(!local.checks.contains(&ModelCheck::State));
    for behavior in [
        Behavior::ModelLoad,
        Behavior::ModelForward,
        Behavior::QuickStart,
    ] {
        let obligation = local
            .obligations
            .iter()
            .map(|index| &limited.obligations[*index])
            .find(|o| o.behavior == behavior)
            .unwrap();
        for entrypoint in [
            Entrypoint::Run,
            Entrypoint::ServeSync,
            Entrypoint::ServeStream,
        ] {
            assert!(obligation.entrypoints.contains(&entrypoint));
        }
    }
    request
        .checks
        .retain(|check| check.behavior != Behavior::ModelForward);
    let missing = plan(&request).unwrap();
    assert_eq!(
        missing.model_limitations_not_run,
        limited.model_limitations_not_run
    );
    assert!(missing
        .gaps
        .iter()
        .any(|gap| matches!(gap, Gap::UnassignedCheck { obligation }
        if missing.obligations[*obligation].behavior == Behavior::ModelForward)));
    request.stage = Stage::PullRequest;
    let pr = plan(&request).unwrap();
    assert!(pr.release_metal.is_none());
    assert!(pr.model_limitations_not_run.is_empty());
    let mut legacy = serde_json::to_value(&unrestricted).unwrap();
    legacy["release_metal"]
        .as_object_mut()
        .unwrap()
        .remove("model_limitations");
    assert_eq!(
        full,
        plan(&serde_json::from_value(legacy).unwrap()).unwrap()
    );
}

#[test]
fn metal_model_limitations_reject_invalid_and_forged_declarations() {
    let request = limited_metal_input();
    let invalid: &[fn(&mut ModelCapabilityLimitation)] = &[
        |limit| limit.behaviors = vec![Behavior::ModelForward],
        |limit| limit.behaviors = vec![Behavior::StructuredValidity],
        |limit| limit.behaviors.push(Behavior::ArchitectureState),
        |limit| limit.behaviors = vec![Behavior::ToolSelection],
        |limit| limit.model_source = format!("owner/local@{}", "e".repeat(40)),
        |limit| limit.model_source = "owner/local".into(),
        |limit| limit.profile_id = "metal-extended".into(),
        |limit| limit.reason.clear(),
        |limit| limit.evidence.clear(),
    ];
    for mutate in invalid {
        let mut changed = request.clone();
        mutate(&mut changed.release_metal.as_mut().unwrap().model_limitations[0]);
        assert!(plan(&changed).is_err());
    }
    let mut duplicate = request.clone();
    let limits = &mut duplicate.release_metal.as_mut().unwrap().model_limitations;
    limits.push(limits[0].clone());
    assert!(plan(&duplicate).is_err());
    let valid = plan(&request).unwrap();
    for layer in [
        EvidenceLayer::Contract,
        EvidenceLayer::BackendNumerics,
        EvidenceLayer::Installation,
    ] {
        let mut forged = valid.clone();
        forged.model_limitations_not_run[0].layer = layer;
        assert!(forged.validate_release_policies().is_err());
    }
    let mut claimed = valid.clone();
    claimed.model_limitations_not_run[0]
        .checkers
        .push("claimed-execution".into());
    assert!(claimed.validate_release_policies().is_err());
    for wrong_backend in [false, true] {
        let mut forged = valid.clone();
        let profile = &mut forged
            .selected
            .iter_mut()
            .find(|selected| selected.profile.id == "metal-local")
            .unwrap()
            .profile;
        if wrong_backend {
            profile.target.backend = Backend::Cuda;
        } else {
            profile.model = format!("owner/local@{}", "e".repeat(40));
        }
        assert!(forged.validate_release_policies().is_err());
    }
}

#[test]
fn metal_model_limitations_yield_to_an_enabled_compatible_representative() {
    use super::super::model_tasks::ModelCheck;
    let mut request = limited_metal_input();
    let mut other = request.profiles[0].clone();
    other.id = "metal-other".into();
    other.model = format!("owner/other@{}", "e".repeat(40));
    request
        .release_metal
        .as_mut()
        .unwrap()
        .mandatory_local_profile_ids
        .push(other.id.clone());
    request.profiles.push(other);
    let complete = plan(&request).unwrap();
    complete.validate_release_policies().unwrap();
    assert!(complete.model_limitations_not_run.is_empty());
    let schedule = super::super::model_schedule::model_task_schedule(&complete);
    assert!(schedule
        .runs
        .iter()
        .find(|run| run.profile.id == "metal-other")
        .unwrap()
        .checks
        .contains(&ModelCheck::State));
    let mut unavailable = request.clone();
    unavailable.profiles.last_mut().unwrap().available = false;
    let unavailable = plan(&unavailable).unwrap();
    assert!(!unavailable.model_limitations_not_run.is_empty());
    assert!(unavailable.gaps.iter().any(|gap| {
        matches!(gap, Gap::MissingRepresentative { obligation }
            if matches!(&unavailable.obligations[*obligation].scope,
                ObligationScope::Profile { profile_id, .. } if profile_id == "metal-other"))
    }));
    assert!(unavailable.validate_release_policies().is_err());
    request
        .checks
        .retain(|check| check.behavior != Behavior::ArchitectureState);
    let missing = plan(&request).unwrap();
    assert!(missing.model_limitations_not_run.is_empty());
    assert!(missing
        .gaps
        .iter()
        .any(|gap| matches!(gap, Gap::UnassignedCheck { obligation }
        if missing.obligations[*obligation].behavior == Behavior::ArchitectureState)));
    for changed_path in [false, true] {
        let mut incompatible = request.clone();
        let other = incompatible.profiles.last_mut().unwrap();
        if changed_path {
            other.target.execution_path = "other-executor".into();
        } else {
            other.target.precision = "gguf-q4_k_m".into();
        }
        assert!(!plan(&incompatible)
            .unwrap()
            .model_limitations_not_run
            .is_empty());
    }
}

#[test]
fn same_source_metal_and_cuda_limitations_remain_backend_scoped() {
    let mut request = limited_cuda_input();
    request.release_cuda.as_mut().unwrap().model_limitations[0].behaviors =
        vec![Behavior::ArchitectureState];
    let mut metal = limited_metal_input();
    metal.profiles[0].model = request.profiles[0].model.clone();
    metal.release_metal.as_mut().unwrap().model_limitations[0].model_source =
        metal.profiles[0].model.clone();
    request.release_metal = metal.release_metal;
    request.profiles.extend(metal.profiles);
    request.required_targets.extend(metal.required_targets);
    request
        .quick_start_profile_ids
        .extend(metal.quick_start_profile_ids);
    let limited = plan(&request).unwrap();
    limited.validate_release_policies().unwrap();
    for backend in [Backend::Metal, Backend::Cuda] {
        assert!(limited
            .model_limitations_not_run
            .iter()
            .any(|o| matches!(&o.scope,
            ObligationScope::Target { target } if target.backend == backend)));
    }
    request.release_cuda.as_mut().unwrap().cloud = CloudCudaMode::Required;
    let cloud = plan(&request).unwrap();
    cloud.validate_release_policies().unwrap();
    assert!(!cloud.model_limitations_not_run.is_empty());
    assert!(cloud
        .model_limitations_not_run
        .iter()
        .all(|o| matches!(&o.scope,
        ObligationScope::Target { target } if target.backend == Backend::Metal)));
    let schedule = super::super::model_schedule::model_task_schedule(&cloud);
    assert!(schedule
        .runs
        .iter()
        .find(|run| run.profile.id == "cloud")
        .unwrap()
        .checks
        .contains(&super::super::model_tasks::ModelCheck::State));
}

fn cpu_compatibility_input() -> PlanInput {
    let profiles = vec![
        profile("cpu-safetensors", text_target("bf16", Backend::Cpu)),
        profile("cpu-gguf", text_target("q4", Backend::Cpu)),
        profile("gpu", text_target("bf16", Backend::Metal)),
    ];
    let mut request = input(
        Stage::Release,
        profiles
            .iter()
            .map(|profile| profile.target.clone())
            .collect(),
        profiles,
    );
    request.release_cpu = ReleaseCpuPolicy::Compatibility {
        reason: "CPU is a compatibility backend; broader model semantics are not run.".into(),
    };
    request.release_performance = ReleasePerformancePolicy::Deferred {
        reason: "Comparative measurements remain independent of compatibility execution.".into(),
    };
    request.release_profile_ids = vec!["cpu-safetensors".into(), "cpu-gguf".into()];
    request.quick_start_profile_ids = vec!["gpu".into()];
    request.impact.areas = vec![
        ChangeArea::Architecture,
        ChangeArea::Template,
        ChangeArea::Tools,
        ChangeArea::Structured,
        ChangeArea::Termination,
    ];
    request.checks = super::super::model_schedule::model_check_descriptors();
    request
}

#[test]
fn cpu_compatibility_keeps_both_basic_formats_and_gpu_semantics_with_explicit_not_run() {
    use super::super::model_tasks::ModelCheck;
    let request = cpu_compatibility_input();
    let compatibility = plan(&request).unwrap();
    compatibility.validate_release_policies().unwrap();
    let mut full = request.clone();
    full.release_cpu = ReleaseCpuPolicy::Full;
    let full = plan(&full).unwrap();
    let hard = |plan: &Plan| {
        plan.obligations
            .iter()
            .filter(|o| o.layer != EvidenceLayer::ModelRuntime)
            .cloned()
            .collect::<Vec<_>>()
    };
    assert_eq!(hard(&compatibility), hard(&full));
    assert!(!compatibility.cpu_compatibility_not_run.is_empty());
    assert!(compatibility.cpu_compatibility_not_run.iter().all(|o| {
        o.layer == EvidenceLayer::ModelRuntime
            && !matches!(
                o.behavior,
                Behavior::ModelLoad
                    | Behavior::ModelForward
                    | Behavior::QuickStart
                    | Behavior::NaturalEnd
                    | Behavior::TemplateHistory
                    | Behavior::ProtocolFraming
                    | Behavior::ReasoningAbsence
            )
            && o.checkers.is_empty()
    }));
    let schedule = super::super::model_schedule::model_task_schedule(&compatibility);
    assert!(schedule.unsupported_obligations.is_empty());
    for id in ["cpu-safetensors", "cpu-gguf"] {
        let run = schedule
            .runs
            .iter()
            .find(|run| run.profile.id == id)
            .unwrap();
        assert_eq!(run.checks, [ModelCheck::Basic]);
        for behavior in [Behavior::ModelLoad, Behavior::ModelForward] {
            assert!(run
                .obligations
                .iter()
                .any(|index| compatibility.obligations[*index].behavior == behavior));
        }
    }
    let gpu = schedule
        .runs
        .iter()
        .find(|run| run.profile.id == "gpu")
        .unwrap();
    for check in [
        ModelCheck::State,
        ModelCheck::Tools,
        ModelCheck::Structured,
        ModelCheck::Stop,
        ModelCheck::Length,
    ] {
        assert!(gpu.checks.contains(&check));
    }
    let mut no_bindings = request;
    no_bindings.checks.clear();
    assert_eq!(
        compatibility.cpu_compatibility_not_run,
        plan(&no_bindings).unwrap().cpu_compatibility_not_run
    );
}

#[test]
fn cpu_compatibility_never_defers_required_basic_or_quick_start_missing_checkers() {
    let mut request = cpu_compatibility_input();
    request
        .quick_start_profile_ids
        .push("cpu-safetensors".into());
    request.checks.retain(|check| {
        !matches!(
            check.behavior,
            Behavior::ModelLoad | Behavior::ModelForward | Behavior::QuickStart
        )
    });
    let planned = plan(&request).unwrap();
    for behavior in [
        Behavior::ModelLoad,
        Behavior::ModelForward,
        Behavior::QuickStart,
    ] {
        let (index, obligation) = planned
            .obligations
            .iter()
            .enumerate()
            .find(|(_, o)| {
                o.behavior == behavior
                    && o.layer == EvidenceLayer::ModelRuntime
                    && profile_covers(&request.profiles[0], o)
            })
            .unwrap();
        assert!(obligation.checkers.is_empty());
        assert!(planned
            .gaps
            .contains(&Gap::UnassignedCheck { obligation: index }));
        assert!(!planned
            .cpu_compatibility_not_run
            .iter()
            .any(|o| o.behavior == behavior));
    }
    let schedule = super::super::model_schedule::model_task_schedule(&planned);
    assert!(
        schedule
            .runs
            .iter()
            .find(|run| run.profile.id == "cpu-safetensors")
            .unwrap()
            .quick_start
    );
}

#[test]
fn cpu_compatibility_freeze_rejects_wrong_layer_scope_behavior_or_policy() {
    let request = cpu_compatibility_input();
    let planned = plan(&request).unwrap();
    let invalid: &[fn(&mut Obligation)] = &[
        |o| o.layer = EvidenceLayer::Contract,
        |o| o.layer = EvidenceLayer::BackendNumerics,
        |o| o.behavior = Behavior::ModelLoad,
        |o| o.behavior = Behavior::ModelForward,
        |o| o.behavior = Behavior::QuickStart,
        |o| o.behavior = Behavior::NaturalEnd,
        |o| o.behavior = Behavior::TemplateHistory,
        |o| o.behavior = Behavior::ProtocolFraming,
        |o| o.behavior = Behavior::ReasoningAbsence,
        |o| o.scope = ObligationScope::Global,
        |o| {
            o.scope = ObligationScope::Backend {
                backend: Backend::Metal,
            }
        },
        |o| o.checkers.push("claimed-execution".into()),
    ];
    for mutate in invalid {
        let mut forged = planned.clone();
        mutate(&mut forged.cpu_compatibility_not_run[0]);
        assert!(forged.validate_release_policies().is_err());
    }
    let mut shared_gpu = planned.clone();
    shared_gpu.cpu_compatibility_not_run[0].scope = ObligationScope::Architecture {
        architecture: request.profiles[2].target.architecture.clone(),
        protocol: request.profiles[2].target.protocol,
        execution_path: request.profiles[2].target.execution_path.clone(),
    };
    assert!(shared_gpu.validate_release_policies().is_err());
    let mut full = planned.clone();
    full.release_cpu = ReleaseCpuPolicy::Full;
    assert!(full.validate_release_policies().is_err());
    let mut wrong_stage = planned;
    wrong_stage.stage = Stage::PullRequest;
    assert!(wrong_stage.validate_release_policies().is_err());
    let mut invalid_reason = request.clone();
    invalid_reason.release_cpu = ReleaseCpuPolicy::Compatibility { reason: " ".into() };
    assert!(plan(&invalid_reason).is_err());
    let mut pr = request.clone();
    pr.stage = Stage::PullRequest;
    let pr = plan(&pr).unwrap();
    assert_eq!(pr.release_cpu, ReleaseCpuPolicy::Full);
    assert!(pr.cpu_compatibility_not_run.is_empty());
    let mut legacy = serde_json::to_value(&request).unwrap();
    legacy.as_object_mut().unwrap().remove("release_cpu");
    let legacy: PlanInput = serde_json::from_value(legacy).unwrap();
    let mut full = request;
    full.release_cpu = ReleaseCpuPolicy::Full;
    assert_eq!(plan(&legacy).unwrap(), plan(&full).unwrap());
}

#[test]
fn bounded_metal_keeps_numerics_and_records_only_unrepresented_model_runtime_as_not_run() {
    let request = metal_lane_input();
    let bounded = plan(&request).unwrap();
    bounded.validate_release_policies().unwrap();
    assert_eq!(selected_ids(&bounded), ["metal-local"]);
    assert!(!bounded.extended_not_run.is_empty());
    assert!(bounded
        .extended_not_run
        .iter()
        .all(|o| o.layer == EvidenceLayer::ModelRuntime));
    assert!(bounded.extended_not_run.iter().any(|o| matches!(&o.scope, ObligationScope::Profile { profile_id, .. } if profile_id == "metal-extended")));
    assert!(bounded.obligations.iter().any(|o| o.layer == EvidenceLayer::BackendNumerics && matches!(&o.scope, ObligationScope::Target { target } if target.architecture == "mixture")));
    let mut unrestricted = request.clone();
    unrestricted.release_metal = None;
    let unrestricted = plan(&unrestricted).unwrap();
    let non_model = |plan: &Plan| {
        plan.obligations
            .iter()
            .filter(|o| o.layer != EvidenceLayer::ModelRuntime)
            .cloned()
            .collect::<Vec<_>>()
    };
    assert_eq!(non_model(&bounded), non_model(&unrestricted));
    assert_eq!(
        bounded.deferred_performance,
        unrestricted.deferred_performance
    );
    let schedule = super::super::model_schedule::model_task_schedule(&bounded);
    assert!(schedule.unsupported_obligations.is_empty());
    assert!(schedule
        .runs
        .iter()
        .all(|run| run.metal_lane == Some(MetalModelLane::Local) && run.cuda_lane.is_none()));
    let mut same_target = request;
    same_target.profiles[1].target = same_target.profiles[0].target.clone();
    same_target.required_targets = vec![same_target.profiles[0].target.clone()];
    let same_target = plan(&same_target).unwrap();
    assert!(same_target.extended_not_run.iter().all(|o| matches!(&o.scope, ObligationScope::Profile { profile_id, .. } if profile_id == "metal-extended")));
}

#[test]
fn bounded_metal_rejects_missing_overlapping_unpinned_wrong_backend_and_optional_quick_start() {
    let request = metal_lane_input();
    let mut changed = request.clone();
    changed
        .release_metal
        .as_mut()
        .unwrap()
        .extended_profile_ids
        .push("metal-local".into());
    assert!(plan(&changed).is_err());
    let mut changed = request.clone();
    changed
        .profiles
        .push(profile("unclassified", text_target("bf16", Backend::Metal)));
    assert!(plan(&changed).is_err());
    let mut changed = request.clone();
    changed.profiles[0].model = "owner/unpinned".into();
    assert!(plan(&changed).is_err());
    let mut changed = request.clone();
    changed.profiles[0].target.backend = Backend::Cuda;
    assert!(plan(&changed).is_err());
    let mut changed = request.clone();
    changed.quick_start_profile_ids = vec!["metal-extended".into()];
    assert!(plan(&changed).is_err());
    let complete = plan(&request).unwrap();
    let mut missing = complete.clone();
    missing.selected.clear();
    assert!(missing.validate_release_policies().is_err());
    let mut forged = complete.clone();
    forged.extended_not_run[0].layer = EvidenceLayer::BackendNumerics;
    assert!(forged.validate_release_policies().is_err());
    let mut forged = complete;
    forged.release_metal = None;
    assert!(forged.validate_release_policies().is_err());
}

#[test]
fn metal_not_run_is_independent_of_both_cuda_cloud_modes_and_never_applies_to_prs() {
    for cloud in [CloudCudaMode::Disabled, CloudCudaMode::Required] {
        let mut request = cuda_lane_input();
        request.release_cuda.as_mut().unwrap().cloud = cloud;
        let cuda_only = plan(&request).unwrap();
        let metal = metal_lane_input();
        request.profiles.extend(metal.profiles);
        request.required_targets.extend(metal.required_targets);
        request
            .quick_start_profile_ids
            .extend(metal.quick_start_profile_ids);
        request.release_metal = metal.release_metal;
        let combined = plan(&request).unwrap();
        combined.validate_release_policies().unwrap();
        let cuda_runs = |plan: &Plan| {
            super::super::model_schedule::model_task_schedule(plan)
                .runs
                .into_iter()
                .filter(|run| run.profile.target.backend == Backend::Cuda)
                .map(|run| (run.profile, run.cuda_lane, run.checks, run.quick_start))
                .collect::<Vec<_>>()
        };
        assert_eq!(cuda_runs(&cuda_only), cuda_runs(&combined));
        assert!(combined.extended_not_run.iter().any(|o| matches!(&o.scope, ObligationScope::Profile { target, .. } if target.backend == Backend::Metal)));
        if cloud == CloudCudaMode::Required {
            assert!(!combined.extended_not_run.iter().any(|o| matches!(&o.scope, ObligationScope::Target { target } | ObligationScope::Profile { target, .. } if target.backend == Backend::Cuda)));
            let mut forged = combined.clone();
            let obligation = forged
                .extended_not_run
                .iter_mut()
                .find(|o| matches!(&o.scope, ObligationScope::Profile { .. }))
                .unwrap();
            if let ObligationScope::Profile { target, .. } = &mut obligation.scope {
                target.backend = Backend::Cuda;
            }
            assert!(forged.validate_release_policies().is_err());
        }
        request.stage = Stage::PullRequest;
        let pr = plan(&request).unwrap();
        assert!(
            pr.release_metal.is_none()
                && pr.release_cuda.is_none()
                && pr.extended_not_run.is_empty()
        );
    }
}

#[test]
fn weight_materialization_binds_cpu_contracts_and_loads_every_declared_target() {
    let targets = vec![
        text_target("gguf-q4_k_m", Backend::Metal),
        text_target("gptq-int4", Backend::Cuda),
        text_target("bf16", Backend::Cuda),
    ];
    let mut request = input(
        Stage::PullRequest,
        targets.clone(),
        targets
            .iter()
            .enumerate()
            .map(|(index, target)| profile(&format!("weight-{index}"), target.clone()))
            .collect(),
    );
    request.impact = super::super::analyze_paths([
        "crates/ferrum-quantization/src/gptq_marlin_source.rs",
        "crates/ferrum-models/src/vnext/qwen3_moe/weights.rs",
    ]);
    request.checks = super::super::contracts::contract_check_descriptors();
    request
        .checks
        .extend(super::super::model_schedule::model_check_descriptors());
    let result = plan(&request).unwrap();
    let materialization = result
        .obligations
        .iter()
        .position(|obligation| {
            obligation.behavior == Behavior::WeightMaterialization
                && obligation.layer == EvidenceLayer::Contract
                && obligation.scope == ObligationScope::Global
        })
        .unwrap();
    assert_eq!(
        result.obligations[materialization].checkers,
        ["cpu-contract.weight-materialization"]
    );
    assert!(!result.gaps.contains(&Gap::UnassignedCheck {
        obligation: materialization
    }));
    for target in &targets {
        for behavior in [Behavior::ModelLoad, Behavior::ModelForward] {
            let index = result
                .obligations
                .iter()
                .position(|obligation| {
                    obligation.behavior == behavior
                        && obligation.layer == EvidenceLayer::ModelRuntime
                        && obligation.scope
                            == ObligationScope::Target {
                                target: target.clone(),
                            }
                })
                .unwrap();
            assert_eq!(obligation_owners(&result, index).len(), 1);
            assert!(!result.obligations[index].checkers.is_empty());
            assert!(!result
                .gaps
                .contains(&Gap::UnassignedCheck { obligation: index }));
        }
    }
    assert!(!result.obligations.iter().any(|obligation| matches!(
        obligation.behavior,
        Behavior::KernelNumerics
            | Behavior::KernelBoundaries
            | Behavior::ArchitectureState
            | Behavior::Performance
    )));
    // A registration is still required: model forward cannot substitute for
    // source numerics merely because the same profile was selected.
    request
        .checks
        .retain(|check| check.behavior != Behavior::WeightMaterialization);
    let unbound = plan(&request).unwrap();
    let index = unbound
        .obligations
        .iter()
        .position(|obligation| obligation.behavior == Behavior::WeightMaterialization)
        .unwrap();
    assert!(unbound
        .gaps
        .contains(&Gap::UnassignedCheck { obligation: index }));
}

#[test]
fn weight_source_classification_preserves_quick_start_and_other_performance_reach() {
    let mut legacy = text_target("gguf-q4_k_m", Backend::Metal);
    legacy.execution_path = "legacy-model-executor".into();
    let cuda = text_target("gptq-int4", Backend::Cuda);
    let mut request = input(
        Stage::Release,
        vec![legacy.clone(), cuda.clone()],
        vec![profile("quick-metal", legacy), profile("quick-cuda", cuda)],
    );
    request.quick_start_profile_ids = vec!["quick-metal".into(), "quick-cuda".into()];
    request.impact =
        super::super::analyze_paths(["crates/ferrum-kernels/src/backend/metal/mod.rs"]);
    mark_submission_proof(&mut request.impact);
    let baseline = plan(&request).unwrap();
    let weight_impact =
        super::super::analyze_paths(["crates/ferrum-models/src/vnext/qwen3_moe/weights.rs"]);
    request.impact.areas.extend(weight_impact.areas);
    request.impact.paths.extend(weight_impact.paths);
    let changed = plan(&request).unwrap();
    for prior in &baseline.obligations {
        assert!(
            changed.obligations.iter().any(|current| {
                current.behavior == prior.behavior
                    && current.layer == prior.layer
                    && current.scope == prior.scope
                    && current.entrypoints == prior.entrypoints
            }),
            "lost baseline obligation {prior:?}"
        );
    }
    for id in &request.quick_start_profile_ids {
        assert!(selected_ids(&changed).contains(&id.as_str()));
    }
    assert!(changed
        .obligations
        .iter()
        .any(|obligation| obligation.behavior == Behavior::Performance));
    assert!(changed
        .obligations
        .iter()
        .any(|obligation| obligation.behavior == Behavior::WeightMaterialization));

    // An actual device implementation contributor still requires device
    // numerical and performance evidence, independently of source decoding.
    let other = super::super::analyze_paths(["crates/ferrum-kernels/src/backend/cuda/quant.rs"]);
    request.impact.areas.extend(other.areas);
    request.impact.paths.extend(other.paths);
    let kernel = plan(&request).unwrap();
    assert!(kernel.obligations.iter().any(|obligation| {
        obligation.behavior == Behavior::KernelNumerics
            && obligation.layer == EvidenceLayer::BackendNumerics
            && matches!(&obligation.scope, ObligationScope::Target { target } if target.backend == Backend::Cuda)
    }));
}

#[test]
fn release_keeps_every_quick_start_and_samples_architecture_with_protocol() {
    let text = text_target("bf16", Backend::Metal);
    let alternate = text_target("int4", Backend::Metal);
    let harmony = target(
        "dense",
        ModelOutputProtocol::HarmonyGptOss,
        "mxfp4",
        Backend::Cuda,
    );
    let mut request = input(
        Stage::Release,
        vec![text.clone(), alternate.clone(), harmony.clone()],
        vec![
            profile("readme", text.clone()),
            profile("cheaper", alternate),
            profile("harmony", harmony.clone()),
        ],
    );
    request.profiles[1].estimate = Some(estimate(1, Some(1), Some("USD")));
    request.quick_start_profile_ids = vec!["readme".into()];
    let result = plan(&request).unwrap();
    assert_eq!(selected_ids(&result), ["harmony", "readme"]);
    assert!(result.obligations.iter().any(|obligation| obligation.behavior == Behavior::QuickStart
        && matches!(&obligation.scope, ObligationScope::Profile { profile_id, .. } if profile_id == "readme")));
    for expected in [text, harmony] {
        assert!(result
            .obligations
            .iter()
            .any(|obligation| obligation.behavior == Behavior::ModelForward
                && obligation.scope
                    == ObligationScope::Architecture {
                        architecture: expected.architecture.clone(),
                        protocol: expected.protocol,
                        execution_path: expected.execution_path.clone()
                    }));
        assert!(result.obligations.iter().any(|obligation| obligation.layer
            == EvidenceLayer::ModelRuntime
            && obligation.scope
                == ObligationScope::Backend {
                    backend: expected.backend
                }));
    }
    assert!(!result
        .obligations
        .iter()
        .any(|obligation| matches!(obligation.scope, ObligationScope::Target { .. })));
    assert!(result
        .gaps
        .iter()
        .any(|gap| matches!(gap, Gap::UnassignedCheck { .. })));
}

#[test]
fn protocol_changes_use_protocol_backend_representatives_not_all_precisions() {
    let metal = text_target("bf16", Backend::Metal);
    let unselected_precision = text_target("int4", Backend::Metal);
    let cuda = text_target("bf16", Backend::Cuda);
    let mut request = input(
        Stage::PullRequest,
        vec![metal.clone(), unselected_precision, cuda.clone()],
        vec![profile("metal", metal), profile("cuda", cuda)],
    );
    request.impact.areas = vec![ChangeArea::Termination];
    let result = plan(&request).unwrap();
    assert_eq!(selected_ids(&result), ["cuda", "metal"]);
    assert!(!result
        .gaps
        .iter()
        .any(|gap| matches!(gap, Gap::MissingRepresentative { .. })));
    assert!(!result
        .obligations
        .iter()
        .any(|obligation| matches!(obligation.scope, ObligationScope::Target { .. })));
    for backend in [Backend::Metal, Backend::Cuda] {
        assert!(result
            .obligations
            .iter()
            .any(|obligation| obligation.behavior == Behavior::UserStop
                && obligation.layer == EvidenceLayer::ModelRuntime
                && obligation.scope
                    == ObligationScope::Protocol {
                        protocol: ModelOutputProtocol::Text,
                        backend,
                        execution_path: "production-plan-runtime".into()
                    }));
    }
}

#[test]
fn compute_change_retains_missing_exact_precision_and_numeric_checker() {
    let available = text_target("bf16", Backend::Cuda);
    let missing = text_target("int4", Backend::Cuda);
    let mut request = input(
        Stage::PullRequest,
        vec![available.clone(), missing.clone()],
        vec![profile("available", available)],
    );
    request.impact.areas = vec![ChangeArea::Kernel];
    request.checks = vec![CheckDescriptor {
        id: "compile".into(),
        behavior: Behavior::WorkspaceChecks,
        layer: EvidenceLayer::Compilation,
        entrypoints: ENTRYPOINTS.to_vec(),
        target: None,
    }];
    let result = plan(&request).unwrap();
    let missing_forward = result
        .obligations
        .iter()
        .position(|obligation| {
            obligation.behavior == Behavior::ModelForward
                && obligation.scope
                    == ObligationScope::Target {
                        target: missing.clone(),
                    }
        })
        .unwrap();
    assert!(result.gaps.contains(&Gap::MissingRepresentative {
        obligation: missing_forward
    }));
    for (index, obligation) in result
        .obligations
        .iter()
        .enumerate()
        .filter(|(_, obligation)| obligation.behavior == Behavior::KernelNumerics)
    {
        assert_eq!(obligation.layer, EvidenceLayer::BackendNumerics);
        assert!(obligation.checkers.is_empty());
        assert!(result
            .gaps
            .contains(&Gap::UnassignedCheck { obligation: index }));
    }
}

#[test]
fn global_contracts_do_not_require_a_model_and_compile_cannot_cover_them() {
    let mut request = input(Stage::PullRequest, Vec::new(), Vec::new());
    request.impact.areas = vec![ChangeArea::Template];
    request.checks = vec![
        CheckDescriptor {
            id: "wrong-layer".into(),
            behavior: Behavior::TemplateHistory,
            layer: EvidenceLayer::Compilation,
            entrypoints: ENTRYPOINTS.to_vec(),
            target: None,
        },
        CheckDescriptor {
            id: "run-only".into(),
            behavior: Behavior::TemplateHistory,
            layer: EvidenceLayer::Contract,
            entrypoints: vec![Entrypoint::Run],
            target: None,
        },
        CheckDescriptor {
            id: "shared-contract".into(),
            behavior: Behavior::TemplateHistory,
            layer: EvidenceLayer::Contract,
            entrypoints: ENTRYPOINTS.to_vec(),
            target: None,
        },
    ];
    let result = plan(&request).unwrap();
    assert!(result.selected.is_empty());
    assert!(result.gaps.contains(&Gap::EmptyInventory));
    assert!(!result
        .gaps
        .iter()
        .any(|gap| matches!(gap, Gap::MissingRepresentative { .. })));
    let obligation = result
        .obligations
        .iter()
        .find(|obligation| obligation.behavior == Behavior::TemplateHistory)
        .unwrap();
    assert_eq!(obligation.scope, ObligationScope::Global);
    assert_eq!(obligation.checkers, ["run-only", "shared-contract"]);
}

#[test]
fn target_specific_checker_cannot_cover_a_different_selected_representative() {
    let selected = text_target("bf16", Backend::Metal);
    let other = text_target("int4", Backend::Metal);
    let mut request = input(
        Stage::PullRequest,
        vec![selected.clone(), other.clone()],
        vec![profile("selected", selected)],
    );
    request.impact.areas = vec![ChangeArea::Termination];
    request.checks = vec![CheckDescriptor {
        id: "other-target".into(),
        behavior: Behavior::UserStop,
        layer: EvidenceLayer::ModelRuntime,
        entrypoints: ENTRYPOINTS.to_vec(),
        target: Some(other),
    }];
    let result = plan(&request).unwrap();
    let (index, obligation) = result
        .obligations
        .iter()
        .enumerate()
        .find(|(_, obligation)| {
            obligation.behavior == Behavior::UserStop
                && obligation.layer == EvidenceLayer::ModelRuntime
        })
        .unwrap();
    assert!(obligation.checkers.is_empty());
    assert!(result
        .gaps
        .contains(&Gap::UnassignedCheck { obligation: index }));
}

#[test]
fn unknown_change_expands_even_if_caller_omits_precomputed_areas() {
    let target = text_target("bf16", Backend::Cpu);
    let mut request = input(
        Stage::PullRequest,
        vec![target.clone()],
        vec![profile("cpu", target)],
    );
    request.impact.unknown_paths = vec!["new-executor/forward.rs".into()];
    request.impact.product_contract_changed = true;
    let result = plan(&request).unwrap();
    assert!(result.gaps.contains(&Gap::UnmappedChange {
        path: "new-executor/forward.rs".into()
    }));
    assert!(result.gaps.contains(&Gap::ProductContractReview));
    for behavior in [
        Behavior::SourceRevision,
        Behavior::UserStop,
        Behavior::StructuredSampling,
        Behavior::ToolContinuation,
        Behavior::KvResume,
        Behavior::KernelNumerics,
    ] {
        assert!(
            result
                .obligations
                .iter()
                .any(|obligation| obligation.behavior == behavior),
            "{behavior:?}"
        );
    }
}

#[test]
fn empty_and_invalid_release_inputs_cannot_vacuously_cover_promises() {
    assert!(plan(&input(Stage::Release, Vec::new(), Vec::new())).is_err());
    let mut request = input(Stage::Release, Vec::new(), Vec::new());
    request.quick_start_profile_ids = vec!["missing-readme".into()];
    let result = plan(&request).unwrap();
    assert!(result.gaps.contains(&Gap::EmptyInventory));
    assert!(result.gaps.contains(&Gap::MissingQuickStart {
        profile_id: "missing-readme".into()
    }));
    let invalid = text_target(" ", Backend::Metal);
    request.required_targets.push(invalid.clone());
    request.profiles.push(profile("missing-readme", invalid));
    let result = plan(&request).unwrap();
    assert!(result
        .gaps
        .iter()
        .any(|gap| matches!(gap, Gap::InvalidTarget { .. })));
    assert!(result.gaps.contains(&Gap::EmptyInventory));
    assert!(result.selected.is_empty());
}

#[test]
fn duplicate_identifiers_and_empty_checker_entrypoints_are_errors() {
    let target = text_target("bf16", Backend::Cpu);
    let one = profile("same", target.clone());
    let mut request = input(Stage::PullRequest, vec![target], vec![one.clone(), one]);
    assert!(plan(&request).is_err());
    request.profiles.pop();
    request.checks.push(CheckDescriptor {
        id: "invalid".into(),
        behavior: Behavior::UserStop,
        layer: EvidenceLayer::Contract,
        entrypoints: Vec::new(),
        target: None,
    });
    assert!(plan(&request).is_err());
}

#[test]
fn empty_pr_diff_is_cheap_but_nightly_still_requires_runtime_coverage() {
    let target = text_target("bf16", Backend::Metal);
    let mut request = input(
        Stage::PullRequest,
        vec![target.clone()],
        vec![profile("metal", target)],
    );
    let result = plan(&request).unwrap();
    assert!(result.obligations.is_empty());
    assert!(result.selected.is_empty());
    request.stage = Stage::Nightly;
    let result = plan(&request).unwrap();
    assert!(result
        .obligations
        .iter()
        .any(|obligation| obligation.layer == EvidenceLayer::ModelRuntime));
    assert_eq!(selected_ids(&result), ["metal"]);
}

#[test]
fn selection_prefers_known_time_then_same_currency_price_and_does_not_convert_currencies() {
    let target = text_target("bf16", Backend::Metal);
    let mut request = input(
        Stage::Nightly,
        vec![target.clone()],
        vec![
            profile("a-unknown", target.clone()),
            profile("z-known", target.clone()),
        ],
    );
    request.profiles[1].estimate = Some(estimate(3_600_000, Some(7), Some("USD")));
    assert_eq!(selected_ids(&plan(&request).unwrap()), ["z-known"]);
    request.profiles[0].estimate = Some(estimate(3_600_000, Some(9), Some("USD")));
    assert_eq!(selected_ids(&plan(&request).unwrap()), ["z-known"]);
    request.profiles[0].estimate = Some(estimate(3_600_000, Some(1_000_000), Some("EUR")));
    assert_eq!(selected_ids(&plan(&request).unwrap()), ["a-unknown"]);
    request.profiles[0].estimate = Some(estimate(3_599_999, None, None));
    assert_eq!(selected_ids(&plan(&request).unwrap()), ["a-unknown"]);
}

#[test]
fn reused_profiles_are_counted_once_and_unknown_prices_remain_unknown() {
    let metal = text_target("bf16", Backend::Metal);
    let cuda = text_target("bf16", Backend::Cuda);
    let mut request = input(
        Stage::Release,
        vec![metal.clone(), cuda.clone()],
        vec![profile("metal", metal), profile("cuda", cuda)],
    );
    request.quick_start_profile_ids = vec!["metal".into(), "cuda".into()];
    request.profiles[0].estimate = Some(estimate(100, None, None));
    let result = plan(&request).unwrap();
    assert_eq!(result.cost.known_total_ms, 100);
    assert_eq!(result.cost.unknown_duration_profiles, ["cuda"]);
    assert_eq!(result.cost.unknown_price_profiles, ["cuda", "metal"]);
    assert!(result.cost.estimated_costs.is_empty());
    assert!(result
        .selected
        .iter()
        .all(|selected| selected.obligations.len() > 1));
}

#[test]
fn invalid_estimate_is_visible_and_total_duration_overflow_fails() {
    let target = text_target("bf16", Backend::Metal);
    let mut request = input(
        Stage::Release,
        vec![target.clone()],
        vec![profile("a", target.clone()), profile("b", target)],
    );
    request.quick_start_profile_ids = vec!["a".into(), "b".into()];
    request.profiles[0].estimate = Some(estimate(u64::MAX, None, None));
    request.profiles[1].estimate = Some(estimate(1, None, None));
    assert!(plan(&request)
        .unwrap_err()
        .contains("duration sum overflow"));
    request.profiles[0].estimate = Some(estimate(1, Some(1), Some(" ")));
    let result = plan(&request).unwrap();
    assert!(result
        .gaps
        .iter()
        .any(|gap| matches!(gap, Gap::InvalidEstimate { profile_id, .. } if profile_id == "a")));
    assert!(result.cost.unknown_price_profiles.contains(&"a".into()));
    assert!(result.cost.estimated_costs.is_empty());
}

#[test]
fn currency_totals_remain_separate_and_same_currency_sum_overflow_fails() {
    let target = text_target("bf16", Backend::Metal);
    let mut request = input(
        Stage::Release,
        vec![target.clone()],
        vec![profile("a", target.clone()), profile("b", target)],
    );
    request.quick_start_profile_ids = vec!["a".into(), "b".into()];
    request.profiles[0].estimate = Some(estimate(3_600_000, Some(u64::MAX), Some("USD")));
    request.profiles[1].estimate = Some(estimate(3_600_000, Some(u64::MAX), Some("EUR")));
    let result = plan(&request).unwrap();
    assert_eq!(
        result.cost.estimated_costs,
        [
            CurrencyEstimate {
                currency: "EUR".into(),
                microunits: u64::MAX
            },
            CurrencyEstimate {
                currency: "USD".into(),
                microunits: u64::MAX
            }
        ]
    );
    request.profiles[1].estimate.as_mut().unwrap().currency = Some("USD".into());
    assert!(plan(&request).unwrap_err().contains("price sum overflow"));
}

#[test]
fn independent_entrypoint_checkers_can_jointly_assign_one_contract() {
    let mut request = input(Stage::PullRequest, Vec::new(), Vec::new());
    request.impact.areas = vec![ChangeArea::Termination];
    request.checks = vec![
        CheckDescriptor {
            id: "run-stop".into(),
            behavior: Behavior::UserStop,
            layer: EvidenceLayer::Contract,
            entrypoints: vec![Entrypoint::Run],
            target: None,
        },
        CheckDescriptor {
            id: "http-stop".into(),
            behavior: Behavior::UserStop,
            layer: EvidenceLayer::Contract,
            entrypoints: vec![Entrypoint::ServeSync, Entrypoint::ServeStream],
            target: None,
        },
    ];
    let complete = plan(&request).unwrap();
    let index = complete
        .obligations
        .iter()
        .position(|obligation| {
            obligation.behavior == Behavior::UserStop && obligation.layer == EvidenceLayer::Contract
        })
        .unwrap();
    assert!(!complete
        .gaps
        .contains(&Gap::UnassignedCheck { obligation: index }));
    assert_eq!(
        complete.obligations[index].checkers,
        ["http-stop", "run-stop"]
    );
    request.checks[1].entrypoints = vec![Entrypoint::ServeSync];
    let incomplete = plan(&request).unwrap();
    assert!(incomplete
        .gaps
        .contains(&Gap::UnassignedCheck { obligation: index }));
}

#[test]
fn unresolved_target_dimensions_never_supply_inventory_or_representative_coverage() {
    for placeholder in [
        "unknown",
        "UNKNOWN",
        "model-native",
        "model_native",
        "unknown-bf16",
        "architecture-TBD",
        " ",
    ] {
        for dimension in 0..3 {
            let mut target = text_target("bf16", Backend::Metal);
            match dimension {
                0 => target.architecture = placeholder.into(),
                1 => target.precision = placeholder.into(),
                _ => target.execution_path = placeholder.into(),
            }
            let request = input(
                Stage::Nightly,
                vec![target.clone()],
                vec![profile("unresolved", target)],
            );
            let result = plan(&request).unwrap();
            assert!(
                result.gaps.contains(&Gap::EmptyInventory),
                "{dimension}: {placeholder}"
            );
            assert!(result
                .gaps
                .iter()
                .any(|gap| matches!(gap, Gap::InvalidTarget { .. })));
            assert!(result.selected.is_empty());
        }
    }
    let target = target(
        "new-concrete-recurrent-layout",
        ModelOutputProtocol::Text,
        "block-fp8-e4m3",
        Backend::Cuda,
    );
    let result = plan(&input(
        Stage::Nightly,
        vec![target.clone()],
        vec![profile("new-layout", target)],
    ))
    .unwrap();
    assert!(!result
        .gaps
        .iter()
        .any(|gap| matches!(gap, Gap::InvalidTarget { .. })));
    assert_eq!(selected_ids(&result), ["new-layout"]);
}

#[test]
fn structured_and_tool_obligations_use_only_exposed_http_entrypoints() {
    let target = text_target("bf16", Backend::Cpu);
    let mut request = input(
        Stage::PullRequest,
        vec![target.clone()],
        vec![profile("cpu", target)],
    );
    request.impact.areas = vec![ChangeArea::Structured, ChangeArea::Tools];
    let result = plan(&request).unwrap();
    for obligation in result.obligations.iter().filter(|obligation| {
        matches!(
            obligation.behavior,
            Behavior::StructuredSampling
                | Behavior::StructuredValidity
                | Behavior::ToolSelection
                | Behavior::ToolHandoff
                | Behavior::ToolContinuation
        )
    }) {
        assert_eq!(
            obligation.entrypoints,
            [Entrypoint::ServeSync, Entrypoint::ServeStream]
        );
    }
    request.checks.push(CheckDescriptor {
        id: "http-structure".into(),
        behavior: Behavior::StructuredValidity,
        layer: EvidenceLayer::ModelRuntime,
        entrypoints: vec![Entrypoint::ServeSync, Entrypoint::ServeStream],
        target: None,
    });
    let complete = plan(&request).unwrap();
    let index = complete
        .obligations
        .iter()
        .position(|obligation| {
            obligation.behavior == Behavior::StructuredValidity
                && obligation.layer == EvidenceLayer::ModelRuntime
        })
        .unwrap();
    assert!(!complete
        .gaps
        .contains(&Gap::UnassignedCheck { obligation: index }));
    request.checks[0].entrypoints = vec![Entrypoint::Run];
    let wrong_entrypoint = plan(&request).unwrap();
    assert!(wrong_entrypoint
        .gaps
        .contains(&Gap::UnassignedCheck { obligation: index }));
}

#[test]
fn compile_and_numerical_bindings_require_a_checker_but_no_product_entrypoint() {
    let target = text_target("bf16", Backend::Cuda);
    let mut request = input(
        Stage::PullRequest,
        vec![target.clone()],
        vec![profile("cuda", target.clone())],
    );
    request.impact.areas = vec![ChangeArea::Kernel];
    request.checks = vec![
        CheckDescriptor {
            id: "compile".into(),
            behavior: Behavior::WorkspaceChecks,
            layer: EvidenceLayer::Compilation,
            entrypoints: Vec::new(),
            target: None,
        },
        CheckDescriptor {
            id: "numerics".into(),
            behavior: Behavior::KernelNumerics,
            layer: EvidenceLayer::BackendNumerics,
            entrypoints: Vec::new(),
            target: Some(target),
        },
    ];
    let complete = plan(&request).unwrap();
    for behavior in [Behavior::WorkspaceChecks, Behavior::KernelNumerics] {
        let (index, obligation) = complete
            .obligations
            .iter()
            .enumerate()
            .find(|(_, obligation)| obligation.behavior == behavior)
            .unwrap();
        assert!(obligation.entrypoints.is_empty());
        assert!(!complete
            .gaps
            .contains(&Gap::UnassignedCheck { obligation: index }));
    }
    request.checks.clear();
    let missing = plan(&request).unwrap();
    for (index, obligation) in missing
        .obligations
        .iter()
        .enumerate()
        .filter(|(_, obligation)| {
            matches!(
                obligation.behavior,
                Behavior::WorkspaceChecks | Behavior::KernelNumerics
            )
        })
    {
        assert!(obligation.entrypoints.is_empty());
        assert!(missing
            .gaps
            .contains(&Gap::UnassignedCheck { obligation: index }));
    }
}

#[test]
fn baseline_architecture_execution_does_not_silently_require_performance_work() {
    let target = text_target("bf16", Backend::Metal);
    let mut request = input(
        Stage::Release,
        vec![target.clone()],
        vec![profile("readme", target)],
    );
    request.quick_start_profile_ids = vec!["readme".into()];
    for stage in [Stage::Release, Stage::Nightly] {
        request.stage = stage;
        let result = plan(&request).unwrap();
        assert!(result
            .obligations
            .iter()
            .any(|obligation| obligation.behavior == Behavior::ModelForward
                && obligation.layer == EvidenceLayer::ModelRuntime));
        assert!(!result
            .obligations
            .iter()
            .any(|obligation| obligation.layer == EvidenceLayer::Performance));
    }
    request.impact.areas = vec![ChangeArea::Kernel];
    let affected = plan(&request).unwrap();
    assert!(affected
        .obligations
        .iter()
        .any(|obligation| obligation.behavior == Behavior::Performance
            && obligation.layer == EvidenceLayer::Performance
            && matches!(obligation.scope, ObligationScope::Target { .. })));
}

#[test]
fn checker_entrypoints_cannot_be_combined_across_different_selected_targets() {
    let first = text_target("bf16", Backend::Metal);
    let second = text_target("int4", Backend::Metal);
    let mut request = input(
        Stage::Release,
        vec![first.clone(), second.clone()],
        vec![
            profile("first", first.clone()),
            profile("second", second.clone()),
        ],
    );
    request.quick_start_profile_ids = vec!["first".into(), "second".into()];
    request.checks = vec![
        CheckDescriptor {
            id: "first-run".into(),
            behavior: Behavior::ModelForward,
            layer: EvidenceLayer::ModelRuntime,
            entrypoints: vec![Entrypoint::Run],
            target: Some(first.clone()),
        },
        CheckDescriptor {
            id: "second-http".into(),
            behavior: Behavior::ModelForward,
            layer: EvidenceLayer::ModelRuntime,
            entrypoints: vec![Entrypoint::ServeSync, Entrypoint::ServeStream],
            target: Some(second.clone()),
        },
    ];
    let incomplete = plan(&request).unwrap();
    let index = incomplete
        .obligations
        .iter()
        .position(|obligation| {
            obligation.behavior == Behavior::ModelForward
                && matches!(obligation.scope, ObligationScope::Architecture { .. })
        })
        .unwrap();
    assert!(incomplete
        .gaps
        .contains(&Gap::UnassignedCheck { obligation: index }));
    request.checks.push(CheckDescriptor {
        id: "first-http".into(),
        behavior: Behavior::ModelForward,
        layer: EvidenceLayer::ModelRuntime,
        entrypoints: vec![Entrypoint::ServeSync, Entrypoint::ServeStream],
        target: Some(first),
    });
    let first_is_fully_bound = plan(&request).unwrap();
    assert!(!first_is_fully_bound
        .gaps
        .contains(&Gap::UnassignedCheck { obligation: index }));
    assert_eq!(obligation_owners(&first_is_fully_bound, index), ["first"]);
    request.checks.push(CheckDescriptor {
        id: "second-run".into(),
        behavior: Behavior::ModelForward,
        layer: EvidenceLayer::ModelRuntime,
        entrypoints: vec![Entrypoint::Run],
        target: Some(second),
    });
    let complete = plan(&request).unwrap();
    assert!(!complete
        .gaps
        .contains(&Gap::UnassignedCheck { obligation: index }));
}

#[test]
fn cheaper_models_cannot_substitute_a_different_execution_path() {
    let production = text_target("bf16", Backend::Metal);
    let mut legacy = production.clone();
    legacy.execution_path = "legacy-model-executor".into();
    let mut small = profile("small-legacy", legacy.clone());
    small.estimate = Some(estimate(1, Some(1), Some("USD")));
    let mut large = profile("large-production", production.clone());
    large.estimate = Some(estimate(10_000, Some(1), Some("USD")));
    for (stage, area) in [
        (Stage::Nightly, None),
        (Stage::PullRequest, Some(ChangeArea::Termination)),
    ] {
        let mut request = input(
            stage,
            vec![legacy.clone(), production.clone()],
            vec![small.clone(), large.clone()],
        );
        request.impact.areas = area.into_iter().collect();
        let complete = plan(&request).unwrap();
        assert_eq!(
            selected_ids(&complete),
            ["large-production", "small-legacy"]
        );
        let production_obligation = complete
            .obligations
            .iter()
            .position(|obligation| {
                matches!(&obligation.scope,
                ObligationScope::Architecture { execution_path, .. }
                | ObligationScope::Protocol { execution_path, .. }
                if execution_path == &production.execution_path)
            })
            .unwrap();
        assert_eq!(
            obligation_owners(&complete, production_obligation),
            ["large-production"]
        );
        // An implementation available only on the cheap executor cannot bind
        // the production-path obligation, even though arch/protocol match.
        let obligation = &complete.obligations[production_obligation];
        request.checks.push(CheckDescriptor {
            id: "legacy-only".into(),
            behavior: obligation.behavior,
            layer: obligation.layer,
            entrypoints: obligation.entrypoints.clone(),
            target: Some(legacy.clone()),
        });
        let wrong_check = plan(&request).unwrap();
        assert!(wrong_check.gaps.contains(&Gap::UnassignedCheck {
            obligation: production_obligation
        }));
        request
            .profiles
            .retain(|profile| profile.id != "large-production");
        let missing = plan(&request).unwrap();
        assert!(missing.gaps.contains(&Gap::MissingRepresentative {
            obligation: production_obligation
        }));
        assert!(obligation_owners(&missing, production_obligation).is_empty());
    }
}

#[test]
fn architecture_sampling_retains_paths_without_forming_a_backend_cartesian_matrix() {
    let production_metal = text_target("bf16", Backend::Metal);
    let mut production_cuda = production_metal.clone();
    production_cuda.backend = Backend::Cuda;
    let mut legacy_metal = production_metal.clone();
    legacy_metal.execution_path = "legacy-model-executor".into();
    let result = plan(&input(
        Stage::Nightly,
        vec![
            production_metal,
            production_cuda.clone(),
            legacy_metal.clone(),
        ],
        vec![
            profile("production-cuda", production_cuda),
            profile("legacy-metal", legacy_metal),
        ],
    ))
    .unwrap();
    for (index, obligation) in result
        .obligations
        .iter()
        .enumerate()
        .filter(|(_, obligation)| obligation.layer == EvidenceLayer::ModelRuntime)
    {
        assert!(!result
            .gaps
            .contains(&Gap::MissingRepresentative { obligation: index }));
        let owner = obligation_owners(&result, index);
        assert_eq!(
            owner.len(),
            1,
            "each runtime obligation has one assigned representative"
        );
        if let ObligationScope::Architecture { execution_path, .. } = &obligation.scope {
            let assigned = result
                .selected
                .iter()
                .find(|selected| selected.profile.id == owner[0])
                .unwrap();
            assert_eq!(&assigned.profile.target.execution_path, execution_path);
        }
    }
    assert!(!result
        .obligations
        .iter()
        .any(|obligation| matches!(obligation.scope, ObligationScope::Target { .. })));
}

#[test]
fn overlapping_quick_starts_keep_their_own_checks_and_share_other_model_work_once() {
    let target = text_target("bf16", Backend::Metal);
    let mut first = profile("first-readme", target.clone());
    first.estimate = Some(estimate(100, Some(1), Some("USD")));
    let mut second = profile("second-readme", target.clone());
    second.estimate = Some(estimate(200, Some(1), Some("USD")));
    let mut alternative = profile("cheapest-extra", target.clone());
    alternative.estimate = Some(estimate(1, Some(1), Some("USD")));
    let mut request = input(
        Stage::Release,
        vec![target],
        vec![first, second, alternative],
    );
    request.quick_start_profile_ids = vec!["first-readme".into(), "second-readme".into()];
    request.impact.areas = vec![ChangeArea::Termination];
    let result = plan(&request).unwrap();
    assert_eq!(selected_ids(&result), ["first-readme", "second-readme"]);
    for (index, obligation) in result
        .obligations
        .iter()
        .enumerate()
        .filter(|(_, obligation)| requires_model(obligation))
    {
        match &obligation.scope {
            ObligationScope::Profile { profile_id, .. } => {
                assert_eq!(obligation.behavior, Behavior::QuickStart);
                assert_eq!(obligation_owners(&result, index), [profile_id.as_str()]);
            }
            _ => assert_eq!(obligation_owners(&result, index), ["first-readme"]),
        }
    }
    for id in &request.quick_start_profile_ids {
        assert!(result.obligations.iter().any(|obligation| {
            obligation.behavior == Behavior::QuickStart
                && matches!(&obligation.scope, ObligationScope::Profile { profile_id, .. } if profile_id == id)
        }));
    }
}

#[test]
fn shared_work_prefers_a_fully_bound_selected_representative_without_combining_targets() {
    let cheap_target = text_target("bf16", Backend::Metal);
    let bound_target = text_target("int4", Backend::Metal);
    let mut cheap = profile("cheap-readme", cheap_target.clone());
    cheap.estimate = Some(estimate(1, Some(1), Some("USD")));
    let mut bound = profile("bound-readme", bound_target.clone());
    bound.estimate = Some(estimate(100, Some(1), Some("USD")));
    let mut request = input(
        Stage::Release,
        vec![cheap_target.clone(), bound_target.clone()],
        vec![cheap, bound],
    );
    request.quick_start_profile_ids = vec!["cheap-readme".into(), "bound-readme".into()];
    request.impact.areas = vec![ChangeArea::Termination];
    request.checks.push(CheckDescriptor {
        id: "complete-bound-target".into(),
        behavior: Behavior::UserStop,
        layer: EvidenceLayer::ModelRuntime,
        entrypoints: ENTRYPOINTS.to_vec(),
        target: Some(bound_target),
    });
    let complete = plan(&request).unwrap();
    let index = complete
        .obligations
        .iter()
        .position(|obligation| {
            obligation.behavior == Behavior::UserStop
                && obligation.layer == EvidenceLayer::ModelRuntime
        })
        .unwrap();
    assert_eq!(obligation_owners(&complete, index), ["bound-readme"]);
    assert!(!complete
        .gaps
        .contains(&Gap::UnassignedCheck { obligation: index }));
    assert_eq!(
        complete.obligations[index].checkers,
        ["complete-bound-target"]
    );
    request.checks[0].entrypoints = vec![Entrypoint::ServeSync, Entrypoint::ServeStream];
    request.checks.push(CheckDescriptor {
        id: "cheap-run-only".into(),
        behavior: Behavior::UserStop,
        layer: EvidenceLayer::ModelRuntime,
        entrypoints: vec![Entrypoint::Run],
        target: Some(cheap_target),
    });
    let incomplete = plan(&request).unwrap();
    assert!(incomplete
        .gaps
        .contains(&Gap::UnassignedCheck { obligation: index }));
    assert_eq!(obligation_owners(&incomplete, index), ["cheap-readme"]);
    assert_eq!(incomplete.obligations[index].checkers, ["cheap-run-only"]);
}

#[test]
fn observability_contract_requires_real_registered_assertions_without_model_sampling() {
    let targets = vec![
        text_target("bf16", Backend::Metal),
        text_target("bf16", Backend::Cuda),
    ];
    let mut request = input(
        Stage::PullRequest,
        targets.clone(),
        targets
            .into_iter()
            .map(|target| profile(&format!("{:?}", target.backend), target))
            .collect(),
    );
    request.impact.areas = vec![ChangeArea::ObservabilityContract];
    request.checks = super::super::contracts::contract_check_descriptors();
    let result = plan(&request).unwrap();
    let (index, obligation) = result
        .obligations
        .iter()
        .enumerate()
        .find(|(_, obligation)| obligation.behavior == Behavior::Observability)
        .unwrap();
    assert_eq!(obligation.layer, EvidenceLayer::Contract);
    assert_eq!(obligation.scope, ObligationScope::Global);
    assert_eq!(obligation.entrypoints, ENTRYPOINTS);
    assert_eq!(obligation.checkers, ["cpu-contract.observability"]);
    assert!(!result
        .gaps
        .contains(&Gap::UnassignedCheck { obligation: index }));
    assert!(result.selected.is_empty());
    assert!(!result.obligations.iter().any(requires_model));

    request
        .checks
        .retain(|check| check.behavior != Behavior::Observability);
    let missing = plan(&request).unwrap();
    let index = missing
        .obligations
        .iter()
        .position(|obligation| obligation.behavior == Behavior::Observability)
        .unwrap();
    assert!(missing
        .gaps
        .contains(&Gap::UnassignedCheck { obligation: index }));
}

#[test]
fn contract_only_observability_cannot_erase_runtime_or_accept_basic_as_profile_evidence() {
    let targets = vec![
        text_target("bf16", Backend::Metal),
        text_target("bf16", Backend::Cuda),
    ];
    let mut request = input(
        Stage::PullRequest,
        targets.clone(),
        targets
            .iter()
            .map(|target| profile(&format!("{:?}", target.backend), target.clone()))
            .collect(),
    );
    request.impact.areas = vec![ChangeArea::ObservabilityContract, ChangeArea::Observability];
    request.checks = super::super::contracts::contract_check_descriptors();
    // Basic and protocol checks do not inspect profile sinks. Only the actual
    // observation runner can provide the separate runtime evidence.
    request.checks.extend(
        super::super::model_schedule::model_check_descriptors()
            .into_iter()
            .filter(|check| check.behavior != Behavior::Observability),
    );
    let result = plan(&request).unwrap();
    for target in targets {
        let (index, obligation) = result
            .obligations
            .iter()
            .enumerate()
            .find(|(_, obligation)| {
                obligation.behavior == Behavior::Observability
                    && obligation.layer == EvidenceLayer::ModelRuntime
                    && obligation.scope
                        == ObligationScope::Backend {
                            backend: target.backend,
                        }
            })
            .unwrap();
        assert!(obligation.checkers.is_empty());
        assert!(result
            .gaps
            .contains(&Gap::UnassignedCheck { obligation: index }));
    }
    request.checks.extend(
        super::super::model_schedule::model_check_descriptors()
            .into_iter()
            .filter(|check| check.behavior == Behavior::Observability),
    );
    let executable = plan(&request).unwrap();
    for (index, obligation) in executable.obligations.iter().enumerate().filter(|(_, o)| {
        o.behavior == Behavior::Observability && o.layer == EvidenceLayer::ModelRuntime
    }) {
        assert_eq!(
            obligation.checkers,
            ["model-regression.observability.request-lifecycle"]
        );
        assert!(!executable
            .gaps
            .contains(&Gap::UnassignedCheck { obligation: index }));
    }
    request.impact.areas.push(ChangeArea::Kernel);
    let mixed = plan(&request).unwrap();
    assert!(mixed.obligations.iter().any(|obligation| {
        obligation.behavior == Behavior::KernelNumerics
            && obligation.layer == EvidenceLayer::BackendNumerics
    }));
}

#[test]
fn observability_requires_metadata_and_sink_checks_without_full_compute_expansion() {
    let metal = text_target("bf16", Backend::Metal);
    let cuda = text_target("bf16", Backend::Cuda);
    let unrelated = target(
        "different-architecture",
        ModelOutputProtocol::Text,
        "int4",
        Backend::Metal,
    );
    let mut quick = profile("small-metal", metal.clone());
    quick.estimate = Some(estimate(1, Some(1), Some("USD")));
    let mut expensive = profile("large-metal", unrelated.clone());
    expensive.estimate = Some(estimate(1000, Some(1), Some("USD")));
    let mut request = input(
        Stage::PullRequest,
        vec![metal, cuda.clone(), unrelated],
        vec![quick, expensive, profile("cuda", cuda)],
    );
    request.impact.areas = vec![ChangeArea::Observability, ChangeArea::Validation];
    let missing = plan(&request).unwrap();
    assert_eq!(selected_ids(&missing), ["cuda", "small-metal"]);
    for (index, obligation) in missing.obligations.iter().enumerate() {
        assert!(!matches!(
            obligation.layer,
            EvidenceLayer::BackendNumerics | EvidenceLayer::Performance
        ));
        assert!(!matches!(
            obligation.scope,
            ObligationScope::Target { .. } | ObligationScope::Architecture { .. }
        ));
        if obligation.behavior == Behavior::Observability {
            assert!(missing
                .gaps
                .contains(&Gap::UnassignedCheck { obligation: index }));
            assert_eq!(obligation.entrypoints, ENTRYPOINTS);
            match obligation.layer {
                EvidenceLayer::Contract => assert_eq!(obligation.scope, ObligationScope::Global),
                EvidenceLayer::ModelRuntime => {
                    assert!(matches!(obligation.scope, ObligationScope::Backend { .. }))
                }
                other => panic!("observability is not {other:?}"),
            }
        }
    }
    for layer in [EvidenceLayer::Contract, EvidenceLayer::ModelRuntime] {
        request.checks.push(CheckDescriptor {
            id: format!("observability-{layer:?}"),
            behavior: Behavior::Observability,
            layer,
            entrypoints: ENTRYPOINTS.to_vec(),
            target: None,
        });
    }
    let bound = plan(&request).unwrap();
    for (index, obligation) in bound
        .obligations
        .iter()
        .enumerate()
        .filter(|(_, obligation)| obligation.behavior == Behavior::Observability)
    {
        assert!(!bound
            .gaps
            .contains(&Gap::UnassignedCheck { obligation: index }));
        if requires_model(obligation) {
            assert_eq!(obligation_owners(&bound, index).len(), 1);
        }
    }
    // Narrow impact does not remove the release's independent promises.
    request.stage = Stage::Release;
    request.quick_start_profile_ids = vec!["small-metal".into(), "cuda".into()];
    let release = plan(&request).unwrap();
    assert!(release
        .selected
        .iter()
        .any(|selected| selected.profile.id == "large-metal"));
    for id in &request.quick_start_profile_ids {
        let index = release.obligations.iter().position(|obligation| {
            matches!(&obligation.scope, ObligationScope::Profile { profile_id, .. } if profile_id == id)
                && obligation.behavior == Behavior::QuickStart
        }).unwrap();
        assert_eq!(obligation_owners(&release, index), [id.as_str()]);
    }
    assert!(release
        .obligations
        .iter()
        .any(|obligation| matches!(obligation.scope, ObligationScope::Architecture { .. })));
    assert!(!release
        .obligations
        .iter()
        .any(|obligation| obligation.layer == EvidenceLayer::Performance));
}

fn observability_contract_bindings() -> Vec<CheckDescriptor> {
    vec![
        CheckDescriptor {
            id: "workspace".into(),
            behavior: Behavior::WorkspaceChecks,
            layer: EvidenceLayer::Compilation,
            entrypoints: Vec::new(),
            target: None,
        },
        CheckDescriptor {
            id: "metadata-contract".into(),
            behavior: Behavior::Observability,
            layer: EvidenceLayer::Contract,
            entrypoints: ENTRYPOINTS.to_vec(),
            target: None,
        },
    ]
}

fn runtime_binding(id: &str, behavior: Behavior, target: ExecutionTarget) -> CheckDescriptor {
    CheckDescriptor {
        id: id.into(),
        behavior,
        layer: EvidenceLayer::ModelRuntime,
        entrypoints: ENTRYPOINTS.to_vec(),
        target: Some(target),
    }
}

#[test]
fn scope_only_greedy_choice_cannot_hide_an_available_complete_checker_binding() {
    let cheap_target = text_target("bf16", Backend::Metal);
    let checked_target = text_target("int4", Backend::Metal);
    let mut cheap = profile("cheap-unbound", cheap_target.clone());
    cheap.estimate = Some(estimate(1, Some(1), Some("USD")));
    let mut checked = profile("checked", checked_target.clone());
    checked.estimate = Some(estimate(100, Some(1), Some("USD")));
    let mut request = input(
        Stage::PullRequest,
        vec![cheap_target, checked_target.clone()],
        vec![cheap, checked],
    );
    request.impact.areas = vec![ChangeArea::Observability];
    request.checks = observability_contract_bindings();
    request.checks.push(runtime_binding(
        "metadata-runtime",
        Behavior::Observability,
        checked_target,
    ));
    let complete = plan(&request).unwrap();
    assert!(complete.gaps.is_empty(), "{:#?}", complete.gaps);
    let index = complete
        .obligations
        .iter()
        .position(|obligation| {
            obligation.behavior == Behavior::Observability
                && obligation.layer == EvidenceLayer::ModelRuntime
        })
        .unwrap();
    assert_eq!(obligation_owners(&complete, index), ["checked"]);
    assert_eq!(selected_ids(&complete), ["checked"]);
    assert_eq!(
        complete.cost.known_total_ms, 100,
        "do not charge the unassigned initial choice"
    );
    request
        .checks
        .retain(|check| check.layer != EvidenceLayer::ModelRuntime);
    let missing = plan(&request).unwrap();
    assert!(missing
        .gaps
        .contains(&Gap::UnassignedCheck { obligation: index }));
    assert_eq!(obligation_owners(&missing, index), ["cheap-unbound"]);
}

#[test]
fn mandatory_quick_start_does_not_prevent_adding_a_bound_shared_representative() {
    let readme_target = text_target("bf16", Backend::Metal);
    let checked_target = text_target("int4", Backend::Metal);
    let mut readme = profile("readme", readme_target.clone());
    readme.estimate = Some(estimate(1, Some(1), Some("USD")));
    let mut checked = profile("checked", checked_target.clone());
    checked.estimate = Some(estimate(100, Some(1), Some("USD")));
    let mut request = input(
        Stage::Release,
        vec![readme_target.clone(), checked_target.clone()],
        vec![readme, checked],
    );
    request.quick_start_profile_ids = vec!["readme".into()];
    request.impact.areas = vec![ChangeArea::Observability];
    request.checks = observability_contract_bindings();
    request.checks.extend([
        runtime_binding("readme-command", Behavior::QuickStart, readme_target),
        runtime_binding(
            "actual-forward",
            Behavior::ModelForward,
            checked_target.clone(),
        ),
        runtime_binding(
            "actual-metadata-sink",
            Behavior::Observability,
            checked_target,
        ),
        CheckDescriptor {
            id: "installation".into(),
            behavior: Behavior::Installation,
            layer: EvidenceLayer::Installation,
            entrypoints: Vec::new(),
            target: None,
        },
    ]);
    let complete = plan(&request).unwrap();
    assert!(complete.gaps.is_empty(), "{:#?}", complete.gaps);
    assert_eq!(selected_ids(&complete), ["checked", "readme"]);
    for (index, obligation) in complete
        .obligations
        .iter()
        .enumerate()
        .filter(|(_, obligation)| requires_model(obligation))
    {
        let expected = if obligation.behavior == Behavior::QuickStart {
            "readme"
        } else {
            "checked"
        };
        assert_eq!(obligation_owners(&complete, index), [expected]);
    }
    // The alternate representative cannot erase a missing mandatory QuickStart
    // check even when its other runtime bindings are complete.
    request
        .checks
        .retain(|check| check.behavior != Behavior::QuickStart);
    let missing = plan(&request).unwrap();
    let quick_start = missing
        .obligations
        .iter()
        .position(|obligation| obligation.behavior == Behavior::QuickStart)
        .unwrap();
    assert!(missing.gaps.contains(&Gap::UnassignedCheck {
        obligation: quick_start
    }));
    assert_eq!(obligation_owners(&missing, quick_start), ["readme"]);
}

#[test]
fn deterministic_resource_mechanisms_do_not_multiply_large_model_checks() {
    let cpu = text_target("bf16", Backend::Cpu);
    let cuda = text_target("int4", Backend::Cuda);
    let mut request = input(
        Stage::PullRequest,
        vec![cpu.clone(), cuda.clone()],
        vec![profile("cpu", cpu.clone()), profile("cuda", cuda.clone())],
    );
    request.impact.areas = vec![ChangeArea::Scheduler, ChangeArea::Kv];
    request.checks = super::super::contracts::contract_check_descriptors();
    request
        .checks
        .extend(super::super::model_schedule::model_check_descriptors());
    let result = plan(&request).unwrap();
    for behavior in [
        Behavior::SchedulingProgress,
        Behavior::Cancellation,
        Behavior::CapacityAdmission,
        Behavior::KvIsolation,
        Behavior::KvRelease,
        Behavior::KvResume,
    ] {
        let (index, obligation) = result
            .obligations
            .iter()
            .enumerate()
            .find(|(_, obligation)| obligation.behavior == behavior)
            .unwrap();
        assert_eq!(obligation.layer, EvidenceLayer::Contract);
        assert_eq!(obligation.scope, ObligationScope::Global);
        assert_eq!(
            result
                .obligations
                .iter()
                .filter(|obligation| obligation.behavior == behavior)
                .count(),
            1
        );
        assert!(!obligation.checkers.is_empty());
        assert!(!result
            .gaps
            .contains(&Gap::UnassignedCheck { obligation: index }));
    }
    for target in [cpu, cuda] {
        for behavior in [Behavior::ModelLoad, Behavior::ModelForward] {
            let obligation = result
                .obligations
                .iter()
                .find(|obligation| {
                    obligation.behavior == behavior
                        && obligation.scope
                            == ObligationScope::Target {
                                target: target.clone(),
                            }
                })
                .unwrap();
            assert_eq!(obligation.layer, EvidenceLayer::ModelRuntime);
            assert_eq!(obligation.entrypoints, ENTRYPOINTS);
            assert!(!obligation.checkers.is_empty());
        }
    }
    assert!(result
        .obligations
        .iter()
        .filter(|obligation| obligation.layer == EvidenceLayer::ModelRuntime)
        .all(|obligation| matches!(
            obligation.behavior,
            Behavior::ModelLoad | Behavior::ModelForward
        )));
    let schedule = super::super::model_schedule::model_task_schedule(&result);
    assert!(schedule.unsupported_obligations.is_empty());
    assert!(schedule
        .runs
        .iter()
        .all(|run| run.checks == [super::super::model_tasks::ModelCheck::Basic]));
}

#[test]
fn structured_masking_keeps_its_real_contract_and_actual_http_validity_sample() {
    let target = text_target("bf16", Backend::Cpu);
    let mut request = input(
        Stage::PullRequest,
        vec![target.clone()],
        vec![profile("cpu", target)],
    );
    request.impact.areas = vec![ChangeArea::Structured];
    request.checks = super::super::contracts::contract_check_descriptors();
    request
        .checks
        .extend(super::super::model_schedule::model_check_descriptors());
    let result = plan(&request).unwrap();
    let sampling: Vec<_> = result
        .obligations
        .iter()
        .enumerate()
        .filter(|(_, obligation)| obligation.behavior == Behavior::StructuredSampling)
        .collect();
    assert_eq!(sampling.len(), 1);
    assert_eq!(sampling[0].1.layer, EvidenceLayer::Contract);
    assert!(sampling[0]
        .1
        .checkers
        .contains(&"cpu-contract.structured-sampling".into()));
    assert!(!result.gaps.contains(&Gap::UnassignedCheck {
        obligation: sampling[0].0
    }));
    assert!(result
        .obligations
        .iter()
        .any(
            |obligation| obligation.behavior == Behavior::StructuredValidity
                && obligation.layer == EvidenceLayer::ModelRuntime
                && obligation.entrypoints == [Entrypoint::ServeSync, Entrypoint::ServeStream]
        ));
}

#[test]
fn protocol_bindings_cannot_substitute_for_state_integration() {
    let target = text_target("bf16", Backend::Cuda);
    let mut request = input(
        Stage::PullRequest,
        vec![target.clone()],
        vec![profile("cuda", target)],
    );
    request.impact.areas = vec![
        ChangeArea::Architecture,
        ChangeArea::Template,
        ChangeArea::Termination,
    ];
    request.checks = super::super::contracts::contract_check_descriptors();
    request.checks.extend(
        super::super::model_schedule::model_check_descriptors()
            .into_iter()
            .filter(|check| check.behavior != Behavior::ArchitectureState),
    );
    let result = plan(&request).unwrap();
    let schedule = super::super::model_schedule::model_task_schedule(&result);
    for behavior in [
        Behavior::ArchitectureState,
        Behavior::ReasoningBoundaries,
        Behavior::LengthLimit,
    ] {
        let (index, obligation) = result
            .obligations
            .iter()
            .enumerate()
            .find(|(_, obligation)| {
                obligation.behavior == behavior && obligation.layer == EvidenceLayer::ModelRuntime
            })
            .unwrap();
        if behavior == Behavior::ArchitectureState {
            assert!(obligation.checkers.is_empty());
            assert!(result
                .gaps
                .contains(&Gap::UnassignedCheck { obligation: index }));
            // The runner can schedule its dedicated state probe, but merely
            // having protocol registrations cannot fill the plan's state gap.
            assert!(schedule.runs.iter().any(|run| run
                .checks
                .contains(&super::super::model_tasks::ModelCheck::State)));
        } else {
            // Dedicated protocol checks are implementations, not evidence that
            // they ran or that another device-state obligation was satisfied.
            assert!(!obligation.checkers.is_empty());
            assert!(!result
                .gaps
                .contains(&Gap::UnassignedCheck { obligation: index }));
            assert!(!schedule.unsupported_obligations.contains(&index));
        }
    }
}

#[test]
fn image_tooling_and_cuda_distribution_do_not_hide_shared_diffusion_obligations() {
    let targets = vec![
        text_target("f32", Backend::Cpu),
        text_target("bf16", Backend::Cuda),
    ];
    let mut request = input(
        Stage::PullRequest,
        targets.clone(),
        vec![
            profile("cpu", targets[0].clone()),
            profile("cuda", targets[1].clone()),
        ],
    );
    let tools = [
        "crates/ferrum-bench-core/src/images/png_response.rs",
        "crates/ferrum-bench-core/examples/compare_png_pixels.rs",
        "crates/ferrum-bench-core/examples/image_run_comparison/fieller.rs",
        "crates/ferrum-bench-core/examples/product_scenes.rs",
        "native-operators/cuda/cutlass-fp8/CUTLASS-BSD-3-Clause.txt",
    ];
    request.impact = super::super::analyze_paths(tools);
    let distribution = plan(&request).unwrap();
    assert!(distribution.impact.unknown_paths.is_empty());
    for (behavior, layer) in [
        (Behavior::Installation, EvidenceLayer::Installation),
        (Behavior::ModelLoad, EvidenceLayer::ModelRuntime),
    ] {
        assert!(distribution.obligations.iter().any(|obligation| {
            obligation.behavior == behavior
                && obligation.layer == layer
                && obligation.scope
                    == ObligationScope::Backend {
                        backend: Backend::Cuda,
                    }
        }));
    }
    assert!(!distribution.obligations.iter().any(|obligation| matches!(
        obligation.layer,
        EvidenceLayer::BackendNumerics | EvidenceLayer::Performance
    )));

    // Shared integration arithmetic must retain every declared backend even
    // when the same diff also contains CUDA-only distribution inputs.
    let diffusion = [
        "crates/ferrum-diffusion/src/flow_match_euler/bf16.rs",
        "crates/ferrum-diffusion/src/spatial_latent.rs",
    ];
    request.impact = super::super::analyze_paths(tools.into_iter().chain(diffusion));
    let shared = plan(&request).unwrap();
    assert!(shared.impact.unknown_paths.is_empty());
    for target in &targets {
        for (behavior, layer) in [
            (Behavior::ModelForward, EvidenceLayer::ModelRuntime),
            (Behavior::KernelNumerics, EvidenceLayer::BackendNumerics),
            (Behavior::KernelBoundaries, EvidenceLayer::BackendNumerics),
            (Behavior::Performance, EvidenceLayer::Performance),
        ] {
            let (index, obligation) = shared
                .obligations
                .iter()
                .enumerate()
                .find(|(_, obligation)| {
                    obligation.behavior == behavior
                        && obligation.layer == layer
                        && obligation.scope
                            == ObligationScope::Target {
                                target: target.clone(),
                            }
                })
                .expect("shared diffusion obligation must remain assigned to each declared target");
            assert!(obligation.checkers.is_empty());
            assert!(shared
                .gaps
                .contains(&Gap::UnassignedCheck { obligation: index }));
        }
    }

    // Reviewed tool/source mappings must not turn arbitrary adjacent files
    // into validation-only changes or silently discard their review gaps.
    for unknown in [
        "crates/ferrum-bench-core/examples/image_run_comparison/unreviewed.rs",
        "crates/ferrum-diffusion/assets/schedule.json",
    ] {
        request.impact =
            super::super::analyze_paths(tools.into_iter().chain(diffusion).chain([unknown]));
        let result = plan(&request).unwrap();
        assert!(result.gaps.contains(&Gap::UnmappedChange {
            path: unknown.into()
        }));
        assert!(result.obligations.iter().any(|obligation| {
            obligation.behavior == Behavior::UserStop && obligation.layer == EvidenceLayer::Contract
        }));
    }
}

#[test]
fn isolated_backend_change_keeps_its_forward_numerics_and_performance_unbound() {
    let targets = vec![
        text_target("f32", Backend::Cpu),
        text_target("bf16", Backend::Metal),
        text_target("bf16", Backend::Cuda),
    ];
    for (path, expected) in [
        ("crates/ferrum-kernels/src/backend/cpu.rs", Backend::Cpu),
        (
            "crates/ferrum-kernels/src/backend/cpu/vnext_ops.rs",
            Backend::Cpu,
        ),
        (
            "crates/ferrum-kernels/src/backend/cpu/vnext_runtime.rs",
            Backend::Cpu,
        ),
        (
            "crates/ferrum-kernels/src/backend/metal/mod.rs",
            Backend::Metal,
        ),
        (
            "crates/ferrum-kernels/src/backend/cuda/fused_silu_mul.rs",
            Backend::Cuda,
        ),
    ] {
        let mut request = input(
            Stage::PullRequest,
            targets.clone(),
            targets
                .iter()
                .enumerate()
                .map(|(index, target)| profile(&format!("backend-{index}"), target.clone()))
                .collect(),
        );
        request.impact = super::super::analyze_paths([path]);
        let result = plan(&request).unwrap();
        assert!(result
            .obligations
            .iter()
            .all(|obligation| obligation.behavior != Behavior::ArchitectureState));
        for (behavior, layer) in [
            (Behavior::ModelForward, EvidenceLayer::ModelRuntime),
            (Behavior::KernelNumerics, EvidenceLayer::BackendNumerics),
            (Behavior::KernelBoundaries, EvidenceLayer::BackendNumerics),
            (Behavior::Performance, EvidenceLayer::Performance),
        ] {
            let obligations: Vec<_> = result
                .obligations
                .iter()
                .enumerate()
                .filter(|(_, obligation)| {
                    obligation.behavior == behavior && obligation.layer == layer
                })
                .collect();
            assert!(!obligations.is_empty(), "missing {behavior:?}");
            for (index, obligation) in obligations {
                let ObligationScope::Target { target } = &obligation.scope else {
                    panic!("exact backend target required")
                };
                assert_eq!(target.backend, expected);
                assert!(obligation.checkers.is_empty());
                assert!(result
                    .gaps
                    .contains(&Gap::UnassignedCheck { obligation: index }));
            }
        }
        assert!(result
            .obligations
            .iter()
            .any(
                |obligation| obligation.behavior == Behavior::KernelBoundaries
                    && obligation.layer == EvidenceLayer::Contract
            ));
        assert!(result
            .selected
            .iter()
            .all(|selected| selected.profile.target.backend == expected));
        request
            .required_targets
            .retain(|target| target.backend != expected);
        assert!(plan(&request)
            .unwrap_err()
            .contains("no target in the declared regression inventory"));
    }
}

#[test]
fn backend_reach_is_per_area_and_preserves_shared_download_protocol_and_quick_starts() {
    let metal = text_target("bf16", Backend::Metal);
    let cuda = text_target("bf16", Backend::Cuda);
    let other = target(
        "hybrid",
        ModelOutputProtocol::GemmaThought,
        "int4",
        Backend::Cuda,
    );
    let mut request = input(
        Stage::Release,
        vec![metal.clone(), cuda.clone(), other.clone()],
        vec![
            profile("metal-quick-start", metal.clone()),
            profile("cuda-quick-start", cuda.clone()),
            profile("other-architecture", other.clone()),
        ],
    );
    request.quick_start_profile_ids = vec!["metal-quick-start".into(), "cuda-quick-start".into()];
    request.impact = super::super::analyze_paths([
        "crates/ferrum-kernels/src/backend/metal/mod.rs",
        "crates/ferrum-types/src/reasoning.rs",
        "crates/ferrum-models/src/hf_download.rs",
    ]);
    let result = plan(&request).unwrap();
    for id in &request.quick_start_profile_ids {
        assert!(result.obligations.iter().any(|obligation| obligation.behavior == Behavior::QuickStart
            && matches!(&obligation.scope, ObligationScope::Profile { profile_id, .. } if profile_id == id)));
        assert!(selected_ids(&result).contains(&id.as_str()));
    }
    for expected in [&metal, &cuda, &other] {
        assert!(result
            .obligations
            .iter()
            .any(
                |obligation| obligation.behavior == Behavior::ReasoningBoundaries
                    && obligation.layer == EvidenceLayer::ModelRuntime
                    && obligation.scope
                        == ObligationScope::Reasoning {
                            protocol: expected.protocol,
                            backend: expected.backend,
                            execution_path: expected.execution_path.clone(),
                            reasoning_protocol: ferrum_types::ModelReasoningProtocol::PromptOpened
                        }
            ));
        assert!(result
            .obligations
            .iter()
            .any(|obligation| obligation.behavior == Behavior::ModelLoad
                && obligation.layer == EvidenceLayer::ModelRuntime
                && obligation.scope
                    == ObligationScope::Architecture {
                        architecture: expected.architecture.clone(),
                        protocol: expected.protocol,
                        execution_path: expected.execution_path.clone()
                    }));
    }
    for obligation in result.obligations.iter().filter(|obligation| {
        obligation.layer == EvidenceLayer::BackendNumerics
            || obligation.layer == EvidenceLayer::Performance
    }) {
        assert!(
            matches!(&obligation.scope, ObligationScope::Target { target } if target.backend == Backend::Metal)
        );
    }
    assert!(!result
        .obligations
        .iter()
        .any(|obligation| obligation.behavior == Behavior::ArchitectureState));
}

#[test]
fn backend_path_union_and_unknown_or_shared_kernel_reach_remain_conservative() {
    let targets = vec![
        text_target("f32", Backend::Cpu),
        text_target("bf16", Backend::Metal),
        text_target("bf16", Backend::Cuda),
    ];
    let mut request = input(
        Stage::PullRequest,
        targets.clone(),
        targets
            .iter()
            .enumerate()
            .map(|(index, target)| profile(&format!("backend-{index}"), target.clone()))
            .collect(),
    );
    let metal = "crates/ferrum-kernels/src/backend/metal/mod.rs";
    request.impact =
        super::super::analyze_paths([metal, "crates/ferrum-kernels/src/backend/cuda/mod.rs"]);
    // Path contributors cannot disappear because the aggregate was incomplete.
    request.impact.areas.clear();
    let result = plan(&request).unwrap();
    let numerical_targets = |result: &Plan| -> Vec<Backend> {
        result
            .obligations
            .iter()
            .filter(|obligation| obligation.behavior == Behavior::KernelNumerics)
            .filter_map(|obligation| match &obligation.scope {
                ObligationScope::Target { target } => Some(target.backend),
                _ => None,
            })
            .collect()
    };
    let mut observed = numerical_targets(&result);
    observed.sort();
    assert_eq!(observed, [Backend::Metal, Backend::Cuda]);
    let cpu = "crates/ferrum-kernels/src/backend/cpu/vnext_runtime.rs";
    request.impact =
        super::super::analyze_paths([cpu, "crates/ferrum-kernels/src/backend/cuda/mod.rs"]);
    let result = plan(&request).unwrap();
    let mut observed = numerical_targets(&result);
    observed.sort();
    assert_eq!(observed, [Backend::Cpu, Backend::Cuda]);
    for shared in [
        "crates/ferrum-kernels/src/backend/traits.rs",
        "crates/ferrum-kernels/src/backend/unreviewed/ops.rs",
        "crates/ferrum-kernels/src/metal/ops.rs",
        "unknown-runtime/forward.rs",
    ] {
        request.impact = super::super::analyze_paths([cpu, metal, shared]);
        let result = plan(&request).unwrap();
        let mut observed = numerical_targets(&result);
        observed.sort();
        assert_eq!(
            observed,
            [Backend::Cpu, Backend::Metal, Backend::Cuda],
            "{shared}"
        );
        assert!(
            result
                .obligations
                .iter()
                .any(|obligation| obligation.behavior == Behavior::ArchitectureState),
            "{shared}"
        );
    }
}

#[test]
fn template_reasoning_modes_have_distinct_runtime_representatives() {
    use ferrum_types::ModelReasoningProtocol as Reasoning;
    let target = text_target("bf16", Backend::Cpu);
    let mut profiles = Vec::new();
    for (id, capability) in [
        ("plain", Reasoning::None),
        ("opened", Reasoning::PromptOpened),
        ("generated", Reasoning::ModelGenerated),
    ] {
        let mut candidate = profile(id, target.clone());
        candidate.reasoning_protocol = capability;
        profiles.push(candidate);
    }
    let mut request = input(Stage::PullRequest, vec![target], profiles);
    request.impact.areas = vec![ChangeArea::Template];
    request.checks = super::super::contracts::contract_check_descriptors();
    request
        .checks
        .extend(super::super::model_schedule::model_check_descriptors());
    let result = plan(&request).unwrap();
    for candidate in &request.profiles {
        let (index, obligation) = result
            .obligations
            .iter()
            .enumerate()
            .find(|(_, obligation)| {
                matches!(&obligation.scope, ObligationScope::Reasoning { reasoning_protocol, .. }
                if *reasoning_protocol == candidate.reasoning_protocol)
            })
            .unwrap();
        assert_eq!(
            obligation.behavior,
            if candidate.reasoning_protocol == Reasoning::None {
                Behavior::ReasoningAbsence
            } else {
                Behavior::ReasoningBoundaries
            }
        );
        let owner = result
            .selected
            .iter()
            .find(|selected| selected.obligations.contains(&index))
            .unwrap();
        assert_eq!(
            owner.profile.reasoning_protocol,
            candidate.reasoning_protocol
        );
    }
    let schedule = super::super::model_schedule::model_task_schedule(&result);
    assert!(schedule.unsupported_obligations.is_empty());
    let plain = schedule
        .runs
        .iter()
        .find(|run| run.profile.reasoning_protocol == Reasoning::None)
        .unwrap();
    assert_eq!(plain.checks, [super::super::model_tasks::ModelCheck::Basic]);
    assert!(schedule
        .runs
        .iter()
        .filter(|run| run.profile.reasoning_protocol.supports_reasoning())
        .all(|run| run
            .checks
            .contains(&super::super::model_tasks::ModelCheck::Reasoning)));
}

#[test]
fn unknown_reasoning_capability_is_a_pre_execution_gap_only_when_affected() {
    let target = text_target("bf16", Backend::Cpu);
    let mut candidate = profile("unresolved", target.clone());
    candidate.reasoning_protocol = ferrum_types::ModelReasoningProtocol::Unknown;
    let mut request = input(Stage::PullRequest, vec![target], vec![candidate]);
    request.impact.areas = vec![ChangeArea::Template];
    let result = plan(&request).unwrap();
    assert!(result.gaps.contains(&Gap::UnknownReasoningCapability {
        profile_id: "unresolved".into()
    }));
    request.impact.areas = vec![ChangeArea::Download];
    assert!(!plan(&request)
        .unwrap()
        .gaps
        .iter()
        .any(|gap| matches!(gap, Gap::UnknownReasoningCapability { .. })));
}

#[test]
fn execution_route_restriction_alone_retains_kernel_obligations() {
    let mut legacy = text_target("f32", Backend::Metal);
    legacy.execution_path = "legacy-model-executor".into();
    let production = text_target("bf16", Backend::Metal);
    let cuda = text_target("bf16", Backend::Cuda);
    let targets = vec![legacy.clone(), production.clone(), cuda.clone()];
    let mut request = input(
        Stage::PullRequest,
        targets.clone(),
        targets
            .iter()
            .enumerate()
            .map(|(index, target)| profile(&format!("route-{index}"), target.clone()))
            .collect(),
    );
    request.impact =
        super::super::analyze_paths(["crates/ferrum-kernels/src/backend/metal/mod.rs"]);
    request.impact.paths[0].execution_paths = Some(vec![legacy.execution_path.clone()]);
    let result = plan(&request).unwrap();
    for (behavior, layer) in [
        (Behavior::ModelForward, EvidenceLayer::ModelRuntime),
        (Behavior::KernelNumerics, EvidenceLayer::BackendNumerics),
        (Behavior::KernelBoundaries, EvidenceLayer::BackendNumerics),
        (Behavior::Performance, EvidenceLayer::Performance),
    ] {
        let obligations: Vec<_> = result
            .obligations
            .iter()
            .enumerate()
            .filter(|(_, obligation)| obligation.behavior == behavior && obligation.layer == layer)
            .collect();
        assert!(!obligations.is_empty(), "{behavior:?}");
        for (index, obligation) in obligations {
            assert_eq!(
                obligation.scope,
                ObligationScope::Target {
                    target: legacy.clone()
                }
            );
            assert!(result
                .gaps
                .contains(&Gap::UnassignedCheck { obligation: index }));
        }
    }
    // Scope restrictions cannot silently succeed when the inventory has only
    // the independent production route, or names a nonexistent/empty route.
    request.required_targets.retain(|target| target != &legacy);
    assert!(plan(&request)
        .unwrap_err()
        .contains("no target in the declared regression inventory"));
    request.required_targets = targets;
    for routes in [
        vec![],
        vec![String::new()],
        vec!["unknown-route".into()],
        vec![legacy.execution_path.clone(), legacy.execution_path.clone()],
    ] {
        request.impact.paths[0].execution_paths = Some(routes);
        assert!(plan(&request).is_err());
    }
}

#[test]
fn execution_reach_unions_each_path_without_narrowing_shared_areas_or_quick_starts() {
    let mut legacy = text_target("f32", Backend::Metal);
    legacy.execution_path = "legacy-model-executor".into();
    let production = text_target("bf16", Backend::Metal);
    let cuda = text_target("bf16", Backend::Cuda);
    let targets = vec![legacy.clone(), production.clone(), cuda.clone()];
    let path = "crates/ferrum-kernels/src/backend/metal/mod.rs";
    let mut request = input(
        Stage::Release,
        targets.clone(),
        vec![
            profile("legacy", legacy.clone()),
            profile("production", production.clone()),
            profile("cuda", cuda.clone()),
        ],
    );
    request.quick_start_profile_ids = vec!["production".into(), "cuda".into()];
    request.impact = super::super::analyze_paths([
        path,
        "crates/ferrum-types/src/reasoning.rs",
        "crates/ferrum-cli/src/source_resolver.rs",
    ]);
    request
        .impact
        .paths
        .iter_mut()
        .find(|entry| entry.path == path)
        .unwrap()
        .execution_paths = Some(vec![legacy.execution_path.clone()]);
    assert_eq!(
        area_targets(&request.impact, ChangeArea::Kernel, &targets).unwrap(),
        [legacy.clone()]
    );
    for area in [
        ChangeArea::Template,
        ChangeArea::Download,
        ChangeArea::Scheduler,
    ] {
        assert_eq!(
            area_targets(&request.impact, area, &targets).unwrap(),
            targets
        );
    }
    let result = plan(&request).unwrap();
    for id in &request.quick_start_profile_ids {
        assert!(result.obligations.iter().any(|obligation| obligation.behavior == Behavior::QuickStart
            && matches!(&obligation.scope, ObligationScope::Profile { profile_id, .. } if profile_id == id)));
    }
    for additional in [
        "crates/ferrum-kernels/src/backend/metal/vnext_runtime.rs",
        "crates/ferrum-kernels/src/backend/metal/quant.rs",
    ] {
        request.impact = super::super::analyze_paths([path, additional]);
        request
            .impact
            .paths
            .iter_mut()
            .find(|entry| entry.path == path)
            .unwrap()
            .execution_paths = Some(vec![legacy.execution_path.clone()]);
        assert_eq!(
            area_targets(&request.impact, ChangeArea::Kernel, &targets).unwrap(),
            [legacy.clone(), production.clone()]
        );
    }
    // Backend reach and execution reach are intersected for each contributor
    // before union, so CUDA cannot broaden the unrelated Metal production route.
    request.impact =
        super::super::analyze_paths([path, "crates/ferrum-kernels/src/backend/cuda/mod.rs"]);
    request
        .impact
        .paths
        .iter_mut()
        .find(|entry| entry.path == path)
        .unwrap()
        .execution_paths = Some(vec![legacy.execution_path.clone()]);
    assert_eq!(
        area_targets(&request.impact, ChangeArea::Kernel, &targets).unwrap(),
        [legacy.clone(), cuda]
    );
    for unknown in [
        "unknown/forward.rs",
        "crates/ferrum-kernels/src/backend/unreviewed/ops.rs",
    ] {
        request.impact = super::super::analyze_paths([path, unknown]);
        request
            .impact
            .paths
            .iter_mut()
            .find(|entry| entry.path == path)
            .unwrap()
            .execution_paths = Some(vec![legacy.execution_path.clone()]);
        assert_eq!(
            area_targets(&request.impact, ChangeArea::Kernel, &targets).unwrap(),
            targets
        );
    }
}

fn submission_scope_set(scopes: &[ObligationScope]) -> BTreeSet<String> {
    scopes
        .iter()
        .map(|scope| serde_json::to_string(scope).unwrap())
        .collect()
}

fn mark_submission_proof(impact: &mut Impact) {
    let entry = impact
        .paths
        .iter_mut()
        .find(|entry| entry.path == "crates/ferrum-kernels/src/backend/metal/mod.rs")
        .unwrap();
    entry.areas = vec![ChangeArea::BackendSubmission];
    entry.execution_paths = Some(vec!["legacy-model-executor".into()]);
    impact.areas = ChangeArea::ALL
        .into_iter()
        .filter(|area| impact.paths.iter().any(|path| path.areas.contains(area)))
        .collect();
}

#[test]
fn submission_completion_is_shared_by_route_while_model_and_performance_targets_remain_exact() {
    let mut floating = text_target("f32", Backend::Metal);
    floating.execution_path = "legacy-model-executor".into();
    let mut quantized = floating.clone();
    quantized.architecture = "attention-moe".into();
    quantized.precision = "gguf-q4_k_m".into();
    let production = text_target("bf16", Backend::Metal);
    let cuda = text_target("bf16", Backend::Cuda);
    let targets = vec![floating.clone(), quantized.clone(), production, cuda];
    let mut request = input(
        Stage::PullRequest,
        targets.clone(),
        targets
            .iter()
            .enumerate()
            .map(|(index, target)| profile(&format!("submission-{index}"), target.clone()))
            .collect(),
    );
    request.impact =
        super::super::analyze_paths(["crates/ferrum-kernels/src/backend/metal/mod.rs"]);
    mark_submission_proof(&mut request.impact);
    let result = plan(&request).unwrap();
    let submission: Vec<_> = result
        .obligations
        .iter()
        .enumerate()
        .filter(|(_, obligation)| obligation.behavior == Behavior::SubmissionCompletion)
        .collect();
    let scopes: Vec<_> = submission
        .iter()
        .map(|(_, obligation)| obligation.scope.clone())
        .collect();
    assert_eq!(
        scopes,
        [ObligationScope::ExecutionPath {
            backend: Backend::Metal,
            execution_path: floating.execution_path.clone()
        }]
    );
    for (index, obligation) in submission {
        assert_eq!(obligation.layer, EvidenceLayer::BackendNumerics);
        assert!(obligation.entrypoints.is_empty());
        assert!(obligation.checkers.is_empty());
        assert!(result
            .gaps
            .contains(&Gap::UnassignedCheck { obligation: index }));
    }
    for (behavior, layer) in [
        (Behavior::ModelLoad, EvidenceLayer::ModelRuntime),
        (Behavior::ModelForward, EvidenceLayer::ModelRuntime),
        (Behavior::Performance, EvidenceLayer::Performance),
    ] {
        let scopes: Vec<_> = result
            .obligations
            .iter()
            .filter(|obligation| obligation.behavior == behavior && obligation.layer == layer)
            .map(|obligation| obligation.scope.clone())
            .collect();
        assert_eq!(
            submission_scope_set(&scopes),
            submission_scope_set(&[
                ObligationScope::Target {
                    target: floating.clone()
                },
                ObligationScope::Target {
                    target: quantized.clone()
                }
            ]),
            "{behavior:?}"
        );
    }
    assert!(!result.obligations.iter().any(|obligation| matches!(
        obligation.behavior,
        Behavior::KernelNumerics | Behavior::KernelBoundaries | Behavior::ArchitectureState
    )));
}

#[test]
fn submission_proof_cannot_replace_any_unproven_kernel_contributor() {
    let mut floating = text_target("f32", Backend::Metal);
    floating.execution_path = "legacy-model-executor".into();
    let mut quantized = floating.clone();
    quantized.precision = "gguf-q4_k_m".into();
    let production = text_target("bf16", Backend::Metal);
    let cuda = text_target("bf16", Backend::Cuda);
    let targets = vec![floating, quantized, production, cuda];
    let mut request = input(
        Stage::PullRequest,
        targets.clone(),
        targets
            .iter()
            .enumerate()
            .map(|(index, target)| profile(&format!("mixed-{index}"), target.clone()))
            .collect(),
    );
    for (additional, affected_backend) in [
        (
            "crates/ferrum-kernels/src/backend/metal/quant.rs",
            Some(Backend::Metal),
        ),
        (
            "crates/ferrum-kernels/src/backend/cuda/mod.rs",
            Some(Backend::Cuda),
        ),
        ("crates/ferrum-kernels/src/backend/traits.rs", None),
        ("crates/ferrum-cli/src/commands/run.rs", None),
        ("unreviewed-runtime/forward.rs", None),
    ] {
        request.impact = super::super::analyze_paths([
            "crates/ferrum-kernels/src/backend/metal/mod.rs",
            additional,
        ]);
        mark_submission_proof(&mut request.impact);
        let result = plan(&request).unwrap();
        for behavior in [Behavior::KernelNumerics, Behavior::KernelBoundaries] {
            let observed: Vec<_> = result
                .obligations
                .iter()
                .filter(|obligation| {
                    obligation.behavior == behavior
                        && obligation.layer == EvidenceLayer::BackendNumerics
                })
                .map(|obligation| obligation.scope.clone())
                .collect();
            let expected: Vec<_> = targets
                .iter()
                .filter(|target| affected_backend.is_none_or(|backend| target.backend == backend))
                .cloned()
                .map(|target| ObligationScope::Target { target })
                .collect();
            assert_eq!(
                submission_scope_set(&observed),
                submission_scope_set(&expected),
                "{additional}: {behavior:?}"
            );
        }
        assert!(result
            .obligations
            .iter()
            .any(|obligation| obligation.behavior == Behavior::SubmissionCompletion));
        assert!(result
            .obligations
            .iter()
            .any(
                |obligation| obligation.behavior == Behavior::KernelBoundaries
                    && obligation.layer == EvidenceLayer::Contract
            ));
    }
}

#[test]
fn submission_scope_distinguishes_backends_and_independent_routes() {
    let mut legacy = text_target("f32", Backend::Metal);
    legacy.execution_path = "legacy-model-executor".into();
    let mut quantized = legacy.clone();
    quantized.precision = "gguf-q4_k_m".into();
    quantized.architecture = "different-architecture".into();
    let production = text_target("bf16", Backend::Metal);
    let cuda = text_target("bf16", Backend::Cuda);
    let targets = vec![
        legacy.clone(),
        quantized.clone(),
        production.clone(),
        cuda.clone(),
    ];
    let mut request = input(
        Stage::PullRequest,
        targets.clone(),
        targets
            .iter()
            .enumerate()
            .map(|(index, target)| profile(&format!("scope-{index}"), target.clone()))
            .collect(),
    );
    request.impact.areas = vec![ChangeArea::BackendSubmission];
    let result = plan(&request).unwrap();
    let scopes: Vec<_> = result
        .obligations
        .iter()
        .filter(|obligation| obligation.behavior == Behavior::SubmissionCompletion)
        .map(|obligation| obligation.scope.clone())
        .collect();
    assert_eq!(
        scopes,
        [
            ObligationScope::ExecutionPath {
                backend: Backend::Metal,
                execution_path: legacy.execution_path.clone()
            },
            ObligationScope::ExecutionPath {
                backend: Backend::Metal,
                execution_path: production.execution_path.clone()
            },
            ObligationScope::ExecutionPath {
                backend: Backend::Cuda,
                execution_path: cuda.execution_path.clone()
            },
        ]
    );
    assert!(scope_matches(&scopes[0], &quantized, None));
    assert!(!scope_matches(&scopes[0], &production, None));
    let mut other_backend = legacy.clone();
    other_backend.backend = Backend::Cuda;
    assert!(!scope_matches(&scopes[0], &other_backend, None));
    let wire = serde_json::to_value(&scopes[0]).unwrap();
    assert_eq!(wire["kind"], "execution_path");
    assert_eq!(
        serde_json::from_value::<ObligationScope>(wire).unwrap(),
        scopes[0]
    );
}

#[test]
fn submission_latency_sample_never_narrows_an_independent_kernel_requirement() {
    let target = text_target("gguf-q4_k_m", Backend::Metal);
    let scope = ObligationScope::Target { target };
    for narrow_first in [true, false] {
        let mut result = plan(&input(Stage::PullRequest, Vec::new(), Vec::new())).unwrap();
        result.obligations.clear();
        let narrow = vec![Entrypoint::ServeStream];
        let broad = ENTRYPOINTS.to_vec();
        let ordered = if narrow_first {
            [narrow, broad]
        } else {
            [broad, narrow]
        };
        for entrypoints in ordered {
            add_with_entrypoints(
                &mut result,
                Behavior::Performance,
                EvidenceLayer::Performance,
                scope.clone(),
                "changed execution path",
                entrypoints,
            );
        }
        assert_eq!(result.obligations.len(), 1);
        assert_eq!(result.obligations[0].entrypoints, ENTRYPOINTS);
    }
    let mut target = text_target("gguf-q4_k_m", Backend::Metal);
    target.execution_path = "legacy-model-executor".into();
    let mut request = input(
        Stage::PullRequest,
        vec![target.clone()],
        vec![profile("sample", target)],
    );
    request.impact =
        super::super::analyze_paths(["crates/ferrum-kernels/src/backend/metal/mod.rs"]);
    mark_submission_proof(&mut request.impact);
    let result = plan(&request).unwrap();
    for obligation in &result.obligations {
        if obligation.behavior == Behavior::Performance {
            assert_eq!(obligation.entrypoints, [Entrypoint::ServeStream]);
        } else if matches!(
            obligation.behavior,
            Behavior::ModelLoad | Behavior::ModelForward
        ) {
            assert_eq!(obligation.entrypoints, ENTRYPOINTS);
        }
    }
}

#[test]
fn release_performance_deferral_preserves_every_correctness_obligation() {
    let target = text_target("bf16", Backend::Cuda);
    let mut request = input(
        Stage::Release,
        vec![target.clone()],
        vec![profile("quick", target)],
    );
    request.quick_start_profile_ids.push("quick".into());
    request.impact.areas.push(ChangeArea::BackendSubmission);
    let required = plan(&request).unwrap();
    let performance: Vec<_> = required
        .obligations
        .iter()
        .filter(|o| o.layer == EvidenceLayer::Performance)
        .cloned()
        .collect();
    let correctness: Vec<_> = required
        .obligations
        .iter()
        .filter(|o| o.layer != EvidenceLayer::Performance)
        .map(|o| (o.behavior, o.layer, o.scope.clone(), o.entrypoints.clone()))
        .collect();
    assert!(!performance.is_empty());
    assert!(correctness
        .iter()
        .any(|o| o.1 == EvidenceLayer::BackendNumerics));
    request.release_performance = ReleasePerformancePolicy::Deferred {
        reason: "Complete measurements after the usability release".into(),
    };
    let deferred = plan(&request).unwrap();
    deferred.validate_performance_deferral().unwrap();
    let actual: Vec<_> = deferred
        .obligations
        .iter()
        .map(|o| (o.behavior, o.layer, o.scope.clone(), o.entrypoints.clone()))
        .collect();
    assert_eq!(actual, correctness);
    let deferred_obligations = &deferred.deferred_performance.as_ref().unwrap().obligations;
    assert_eq!(deferred_obligations.len(), performance.len());
    for (actual, expected) in deferred_obligations.iter().zip(&performance) {
        assert_eq!(
            (
                actual.behavior,
                actual.layer,
                &actual.scope,
                &actual.entrypoints
            ),
            (
                expected.behavior,
                expected.layer,
                &expected.scope,
                &expected.entrypoints
            )
        );
    }
    assert!(
        super::super::performance::performance_task_schedule(&deferred)
            .runs
            .is_empty()
    );
    assert!(
        deferred
            .gaps
            .iter()
            .any(|gap| matches!(gap, Gap::UnassignedCheck { .. })),
        "missing correctness checkers must remain gaps"
    );
    let mut invalid = deferred.clone();
    invalid.deferred_performance.as_mut().unwrap().obligations[0].layer =
        EvidenceLayer::BackendNumerics;
    assert!(invalid.validate_performance_deferral().is_err());
    request.stage = Stage::PullRequest;
    let pr = plan(&request).unwrap();
    assert!(pr.deferred_performance.is_none());
    assert!(pr
        .obligations
        .iter()
        .any(|o| o.layer == EvidenceLayer::Performance));
    request.release_performance = ReleasePerformancePolicy::Deferred { reason: " ".into() };
    assert!(plan(&request).is_err());
}

#[test]
fn explicit_release_models_cannot_be_replaced_by_a_cheaper_same_family_sample() {
    let t = text_target("gguf-q4_k_m", Backend::Cuda);
    let mut request = input(
        Stage::Release,
        vec![t.clone()],
        vec![profile("quick", t.clone()), profile("large", t)],
    );
    request.quick_start_profile_ids = vec!["quick".into()];
    request.release_profile_ids = vec!["large".into()];
    let result = plan(&request).unwrap();
    assert_eq!(selected_ids(&result), ["large", "quick"]);
    assert!(result.obligations.iter().any(|o| o.behavior == Behavior::ModelForward && matches!(&o.scope, ObligationScope::Profile { profile_id, .. } if profile_id == "large")));
    request.profiles[1].available = false;
    assert!(plan(&request)
        .unwrap()
        .gaps
        .contains(&Gap::MissingReleaseProfile {
            profile_id: "large".into()
        }));
    request.stage = Stage::PullRequest;
    assert!(!plan(&request)
        .unwrap()
        .gaps
        .iter()
        .any(|g| matches!(g, Gap::MissingReleaseProfile { .. })));
    request.stage = Stage::Release;
    request.release_profile_ids.push("large".into());
    assert!(plan(&request).is_err());
}

#[test]
fn catalog_cpu_sample_replacement_preserves_scoped_checks_and_precision_boundaries() {
    use super::super::model_schedule::{model_check_descriptors, model_task_schedule};
    use super::super::model_sources::validate_profile_sources;
    use super::super::model_tasks::ModelCheck;

    let mut catalog: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../docs/release-regression-catalog.json"
    ))
    .unwrap();
    catalog.as_object_mut().unwrap().remove("readme_reviews");
    catalog["stage"] = serde_json::json!("release");
    catalog["impact"] = serde_json::to_value(Impact {
        areas: ChangeArea::ALL.to_vec(),
        paths: Vec::new(),
        unknown_paths: Vec::new(),
        product_contract_changed: true,
    })
    .unwrap();
    let mut current: PlanInput = serde_json::from_value(catalog).unwrap();
    // This regression compares source replacement under the original full CPU
    // scope. Compatibility sampling is tested separately and does not erase it.
    current.release_cpu = ReleaseCpuPolicy::Full;
    current.checks = model_check_descriptors();
    let cpu_sample = |profile: &&ModelProfile| {
        profile.target.backend == Backend::Cpu
            && profile.target.architecture == "qwen3_5_dense_hybrid"
    };
    let safetensors = current
        .profiles
        .iter()
        .filter(cpu_sample)
        .find(|profile| profile.target.precision == "safetensors-bf16-f32")
        .unwrap();
    let gguf = current
        .profiles
        .iter()
        .filter(cpu_sample)
        .find(|profile| profile.target.precision == "gguf-q4_k_m")
        .unwrap();
    for profile in [safetensors, gguf] {
        validate_profile_sources(profile).unwrap();
        assert_eq!(profile.target.protocol, ModelOutputProtocol::Text);
        assert_eq!(profile.target.execution_path, "production-plan-runtime");
        assert_eq!(
            profile.reasoning_protocol,
            ferrum_types::ModelReasoningProtocol::PromptOpened
        );
        assert!(!current.quick_start_profile_ids.contains(&profile.id));
    }
    // Both formats must use the same independently pinned semantic model, not
    // the previous larger model's configuration beside new GGUF weights.
    assert_eq!(
        gguf.gguf.as_ref().unwrap().semantic_source,
        safetensors.model
    );

    let mut previous = current.clone();
    for profile in previous.profiles.iter_mut().filter(|profile| {
        profile.target.backend == Backend::Cpu
            && profile.target.architecture == "qwen3_5_dense_hybrid"
    }) {
        let current_id = profile.id.clone();
        let current_model = profile.model.clone();
        if profile.gguf.is_some() {
            profile.id = "release-qwen35-4b-gguf-cpu".into();
            profile.model =
                "unsloth/Qwen3.5-4B-GGUF@e87f176479d0855a907a41277aca2f8ee7a09523".into();
            let source = profile.gguf.as_mut().unwrap();
            source.filename = "Qwen3.5-4B-Q4_K_M.gguf".into();
            source.semantic_source =
                "Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a".into();
        } else {
            profile.id = "release-qwen35-2b-safetensors-cpu".into();
            profile.model = "Qwen/Qwen3.5-2B@15852e8c16360a2fea060d615a32b45270f8a8fc".into();
        }
        assert_ne!(
            profile.model, current_model,
            "exercise a real source replacement"
        );
        for id in &mut previous.release_profile_ids {
            if *id == current_id {
                *id = profile.id.clone();
            }
        }
    }
    let before = plan(&previous).unwrap();
    let after = plan(&current).unwrap();
    // Only the explicit CPU representative commitment changes identity. Do not
    // erase precision, behavior or entrypoints, or reduce backend/safety duties.
    let coverage = |plan: &Plan| {
        let mut obligations: Vec<_> = plan
            .obligations
            .iter()
            .map(|obligation| {
                let mut scope = obligation.scope.clone();
                if let ObligationScope::Profile { profile_id, target } = &mut scope {
                    if target.backend == Backend::Cpu {
                        *profile_id = target.precision.clone();
                    }
                }
                serde_json::to_string(&(
                    obligation.behavior,
                    obligation.layer,
                    scope,
                    &obligation.entrypoints,
                ))
                .unwrap()
            })
            .collect();
        obligations.sort();
        obligations
    };
    assert_eq!(coverage(&before), coverage(&after));
    assert_eq!(before.extended_not_run, after.extended_not_run);
    assert_eq!(before.deferred_performance, after.deferred_performance);

    let schedule = model_task_schedule(&after);
    assert!(schedule.unsupported_obligations.is_empty());
    for profile in [safetensors, gguf] {
        let run = schedule
            .runs
            .iter()
            .find(|run| run.profile == *profile)
            .unwrap();
        assert!(!run.quick_start);
        for (behavior, check) in [
            (Behavior::ModelLoad, ModelCheck::Basic),
            (Behavior::ModelForward, ModelCheck::Basic),
            (Behavior::ArchitectureState, ModelCheck::State),
        ] {
            assert!(run.checks.contains(&check));
            assert!(run.obligations.iter().any(|index| {
                let obligation = &after.obligations[*index];
                obligation.behavior == behavior
                    && obligation.entrypoints == ENTRYPOINTS
                    && matches!(&obligation.scope, ObligationScope::Target { target }
                        if target == &profile.target)
            }));
        }
    }
    // Protocol checks may move from SafeTensors to GGUF. Verify each obligation
    // and its scheduled check instead of fixing a model ID or matrix size.
    for (behavior, check) in [
        (Behavior::TemplateHistory, ModelCheck::Basic),
        (Behavior::ProtocolFraming, ModelCheck::Basic),
        (Behavior::NaturalEnd, ModelCheck::Basic),
        (Behavior::UserStop, ModelCheck::Stop),
        (Behavior::StructuredValidity, ModelCheck::Structured),
        (Behavior::ToolSelection, ModelCheck::Tools),
        (Behavior::ToolHandoff, ModelCheck::Tools),
        (Behavior::ToolContinuation, ModelCheck::Tools),
        (Behavior::ReasoningBoundaries, ModelCheck::Reasoning),
        (Behavior::LengthLimit, ModelCheck::Length),
        (Behavior::Observability, ModelCheck::Observability),
    ] {
        let (index, obligation) = after
            .obligations
            .iter()
            .enumerate()
            .find(|(_, obligation)| {
                obligation.behavior == behavior
                    && obligation.layer == EvidenceLayer::ModelRuntime
                    && matches!(
                        &obligation.scope,
                        ObligationScope::Protocol {
                            backend: Backend::Cpu,
                            ..
                        } | ObligationScope::Reasoning {
                            backend: Backend::Cpu,
                            ..
                        } | ObligationScope::Backend {
                            backend: Backend::Cpu
                        }
                    )
            })
            .unwrap();
        let owner = schedule
            .runs
            .iter()
            .find(|run| run.obligations.contains(&index))
            .unwrap();
        assert_eq!(owner.profile.target.backend, Backend::Cpu);
        assert!(owner.checks.contains(&check));
        let entrypoints = if matches!(
            behavior,
            Behavior::StructuredValidity
                | Behavior::ToolSelection
                | Behavior::ToolHandoff
                | Behavior::ToolContinuation
        ) {
            &ENTRYPOINTS[1..]
        } else {
            ENTRYPOINTS
        };
        assert_eq!(
            obligation.entrypoints, entrypoints,
            "the replacement must retain every affected product entrypoint"
        );
    }
}
