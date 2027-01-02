use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use super::{
    apply_teacher_forced_decision, bounded_wall_anchor, budget_reusable_decode_seed_prefill,
    decode_selected_token, is_language_masked_argmax_operation,
    is_language_token_embedding_operation, journal_clock_anchor_required,
    nonterminal_completion_message, normalized_product_token_mask,
    padded_repetition_token_id_bytes, product_output_mode_for_roles, product_repetition_input,
    reported_allocated_bytes, resolve_reusable_execution_policy,
    resolve_runtime_attention_authority, resolved_sequence_fit_policy,
    reusable_catalog_lookup_allowed, reusable_executable_inventory_matches,
    reusable_execution_program_catalog_is_usable, reusable_execution_requires_eager_fallback,
    reusable_program_identity_required, reusable_startup_case_budget_violation,
    submission_execution_policy_for_timing, validate_sequence_completion_accounting,
    AdmissionFitPolicy, FerrumError, SequenceFitPolicy, VNextDeviceTimingMetrics,
    VNextExecutionWaveKind, VNextParticipantOutputRole, VNextPhysicalSpanTimingMetrics,
    VNextPreparedWaveTopologyMetrics, VNextProductOutputMode, VNextProductTokenMaskContent,
    VNextProductTokenMaskResidency, VNextProductTokenMaskResidencyTransaction,
    VNextProductTokenMaskSlotIdentity, VNextProductTokenMaskSlotTarget,
    VNextReusableExecutionCatalogMissKey, VNextReusableExecutionCatalogMissLedger,
    VNextReusableExecutionCatalogMissReason, VNextReusableExecutionDescriptor,
    VNextReusableExecutionMetrics, VNextReusableExecutionStartupPlan, VNextTeacherForcedDecision,
    VNextWaveTimingMetrics, VNextWaveTimingSink, MAX_PRODUCT_TOKEN_MASK_SLOT_CACHE_ENTRIES,
    MAX_REUSABLE_EXECUTION_CATALOG_MISS_KEYS,
};
use crate::model_executor::{
    ExecutorSamplingOutput, ExecutorSequenceCompletion, GreedyRepetitionPenalty,
    LogitsReturnPolicy, PrefillChunk, TokenSelectionMask,
};
use ferrum_runtime::{
    CompletionReadbackBatchObservation, DeviceComputePathRequirement, DeviceExecutionInterval,
    DeviceExecutionIntervalKind, DeviceExecutionSpanKind, DeviceReusableExecutionObservation,
    DeviceReusableExecutionPlan, DeviceReusableExecutionPreparation,
    DeviceReusableExecutionTopologyFingerprint, DeviceSubmissionExecutionSpan,
    DeviceSubmissionExecutionTiming, DeviceSubmissionTimingSink, DeviceTimingMeasurement,
    DeviceTimingMode, StepResourceAdmissionProfilePhase, DENSE_SWIGLU_OPERATION_ID,
    LAST_TOKEN_MASKED_ARGMAX_F32_OPERATION_ID, LAST_TOKEN_MASKED_ARGMAX_OPERATION_ID,
    TOKEN_EMBEDDING_F32_MASTER_OPERATION_ID, TOKEN_EMBEDDING_OPERATION_ID,
};
use ferrum_types::{AttentionExecutionPolicy, RequestId, ReusableExecutionCaptureConfig, TokenId};

fn resolve_test_reusable_startup_plan(
    maximum_active_sequences: u32,
    maximum_scheduled_tokens: u64,
    maximum_model_tokens: usize,
    prefill_chunks: &[PrefillChunk],
    execution_node_count: usize,
    capture_config: &ReusableExecutionCaptureConfig,
) -> ferrum_types::Result<VNextReusableExecutionStartupPlan> {
    let resolution = resolve_reusable_execution_policy(
        maximum_active_sequences,
        maximum_scheduled_tokens,
        maximum_model_tokens,
        prefill_chunks,
        capture_config,
        ferrum_runtime::ReusableExecutionOnDemandAdmission::AfterWarmup,
        true,
    )?;
    let program_policy = resolution
        .policy
        .program_policy()
        .cloned()
        .ok_or_else(|| FerrumError::internal("test capture policy is missing"))?;
    let maximum_device_executables = u64::try_from(
        execution_node_count
            .checked_mul(program_policy.programs().len())
            .ok_or_else(|| FerrumError::internal("test executable capacity overflowed"))?,
    )
    .map_err(|_| FerrumError::internal("test executable capacity exceeds u64"))?;
    VNextReusableExecutionStartupPlan::resolve(
        &program_policy,
        resolution
            .capture
            .ok_or_else(|| FerrumError::internal("test capture resolution is missing"))?,
        maximum_model_tokens,
        prefill_chunks,
        maximum_device_executables,
    )
}

#[test]
fn language_io_resolution_accepts_declared_causal_precision_contracts() {
    for operation_id in [
        TOKEN_EMBEDDING_OPERATION_ID,
        TOKEN_EMBEDDING_F32_MASTER_OPERATION_ID,
        ferrum_runtime::TOKEN_EMBEDDING_BF16_OPERATION_ID,
    ] {
        assert!(is_language_token_embedding_operation(operation_id));
    }
    for operation_id in [
        LAST_TOKEN_MASKED_ARGMAX_OPERATION_ID,
        LAST_TOKEN_MASKED_ARGMAX_F32_OPERATION_ID,
        ferrum_runtime::LAST_TOKEN_MASKED_ARGMAX_BF16_OPERATION_ID,
    ] {
        assert!(is_language_masked_argmax_operation(operation_id));
    }
    assert!(!is_language_token_embedding_operation(
        DENSE_SWIGLU_OPERATION_ID
    ));
    assert!(!is_language_masked_argmax_operation(
        DENSE_SWIGLU_OPERATION_ID
    ));
}

#[test]
fn runtime_attention_authority_rejects_plan_provider_drift() {
    assert_eq!(
        resolve_runtime_attention_authority(
            AttentionExecutionPolicy::Auto,
            true,
            AttentionExecutionPolicy::NativeAdaptive,
        )
        .unwrap(),
        AttentionExecutionPolicy::NativeAdaptive
    );
    assert!(resolve_runtime_attention_authority(
        AttentionExecutionPolicy::Auto,
        true,
        AttentionExecutionPolicy::Portable,
    )
    .is_err());
    assert!(resolve_runtime_attention_authority(
        AttentionExecutionPolicy::Portable,
        false,
        AttentionExecutionPolicy::Auto,
    )
    .is_err());
}

#[test]
fn verification_timing_selects_typed_eager_submission_without_owning_other_paths() {
    assert_eq!(
        submission_execution_policy_for_timing(DeviceTimingMode::Verification).compute_path(),
        DeviceComputePathRequirement::EagerOnly
    );
    for timing_mode in [
        DeviceTimingMode::Off,
        DeviceTimingMode::Completion,
        DeviceTimingMode::Replay,
        DeviceTimingMode::Kernel,
    ] {
        assert_eq!(
            submission_execution_policy_for_timing(timing_mode).compute_path(),
            DeviceComputePathRequirement::Adaptive
        );
    }
}

#[test]
fn reusable_catalog_lookup_requires_a_startup_plan_and_one_direct_attempt() {
    assert!(reusable_catalog_lookup_allowed(true, true, false));
    assert!(!reusable_catalog_lookup_allowed(false, true, false));
    assert!(!reusable_catalog_lookup_allowed(true, false, false));
    assert!(!reusable_catalog_lookup_allowed(true, true, true));
}

#[test]
fn reusable_program_identity_is_recorded_before_catalog_installation() {
    for timing_mode in [DeviceTimingMode::Kernel, DeviceTimingMode::Verification] {
        assert!(reusable_program_identity_required(
            true,
            false,
            timing_mode.direct_reusable_execution_allowed(),
            false,
        ));
        assert!(!reusable_program_identity_required(
            true,
            true,
            timing_mode.direct_reusable_execution_allowed(),
            false,
        ));
    }
    for timing_mode in [
        DeviceTimingMode::Off,
        DeviceTimingMode::Completion,
        DeviceTimingMode::Replay,
    ] {
        assert_eq!(
            reusable_program_identity_required(
                true,
                true,
                timing_mode.direct_reusable_execution_allowed(),
                false,
            ),
            reusable_catalog_lookup_allowed(
                true,
                timing_mode.direct_reusable_execution_allowed(),
                false,
            ),
        );
    }
    assert!(reusable_program_identity_required(true, false, false, true));
    assert!(!reusable_program_identity_required(
        false, false, true, false
    ));

    assert!(reusable_program_identity_required(true, true, true, false));
    assert!(!reusable_program_identity_required(true, true, true, true));
}

#[test]
fn reusable_startup_case_budget_allows_observed_many_to_one_program_identity() {
    let requested_cases = BTreeSet::from(["prefill-a", "prefill-b"]);
    let shared_program = BTreeSet::from(["physical-program"]);
    let observations = BTreeMap::from([
        ("prefill-a", shared_program.clone()),
        ("prefill-b", shared_program),
    ]);
    assert!(
        reusable_startup_case_budget_violation(&requested_cases, &observations).is_none(),
        "each logical case actually observed the same stable physical program"
    );

    let invalid = BTreeMap::from([(
        "prefill-a",
        BTreeSet::from(["physical-program-a", "physical-program-b"]),
    )]);
    assert!(reusable_startup_case_budget_violation(&requested_cases, &invalid).is_some());
}

#[test]
fn nonterminal_completion_message_preserves_typed_failure_class() {
    assert_eq!(
        nonterminal_completion_message(&CompletionReadbackBatchObservation::ObservationPanicked),
        "vNext completion did not reach a quiescent terminal: ObservationPanicked"
    );
}

#[test]
fn reusable_execution_metrics_aggregate_typed_preparation_outcomes() {
    let mut observation = DeviceReusableExecutionObservation::default();
    observation.observe_candidate_segment();
    observation.observe_captured_segment();
    observation.observe_uploaded_segment();
    observation.observe_cache_hit_segment();
    observation.observe_cached_rejected_segment();
    observation.observe_capture_rejection();
    observation.observe_quiescence_deferred_segment();
    observation.observe_amortization_deferred_segment();
    observation.observe_capacity_deferred_segment();
    observation.observe_outside_preparation_segment();
    observation.observe_evicted_segment();
    observation.observe_replayed_segment(4);
    observation.observe_eager_command();

    let metrics = VNextReusableExecutionMetrics::default();
    metrics.record(observation);
    metrics.record(observation);
    let snapshot = metrics.snapshot();

    for field in [
        "candidate_segments",
        "captured_segments",
        "uploaded_segments",
        "cache_hit_segments",
        "cached_rejected_segments",
        "capture_rejected_segments",
        "quiescence_deferred_segments",
        "amortization_deferred_segments",
        "capacity_deferred_segments",
        "outside_preparation_segments",
        "evicted_segments",
        "replayed_segments",
        "eager_commands",
    ] {
        assert_eq!(snapshot[field], 2, "counter {field} must aggregate");
    }
    assert_eq!(snapshot["replayed_commands"], 8);
    metrics.reset();
    assert_eq!(
        metrics.snapshot(),
        VNextReusableExecutionMetrics::default().snapshot()
    );
}

#[test]
fn reusable_catalog_miss_ledger_is_bounded_and_preserves_overflow_reason() {
    let mut ledger = VNextReusableExecutionCatalogMissLedger::default();
    for width in 1..=(MAX_REUSABLE_EXECUTION_CATALOG_MISS_KEYS + 1) {
        ledger.record(VNextReusableExecutionCatalogMissKey {
            immediate_sequences: u32::try_from(width).unwrap(),
            immediate_tokens: u64::try_from(width).unwrap(),
            immediate_pages: 1,
            topology_fingerprint: DeviceReusableExecutionTopologyFingerprint::static_program(),
            reason: VNextReusableExecutionCatalogMissReason::ProgramAbsent,
        });
    }
    ledger.record(VNextReusableExecutionCatalogMissKey {
        immediate_sequences: 1,
        immediate_tokens: 1,
        immediate_pages: 1,
        topology_fingerprint: DeviceReusableExecutionTopologyFingerprint::static_program(),
        reason: VNextReusableExecutionCatalogMissReason::ProgramAbsent,
    });

    let snapshot = ledger.snapshot();
    assert_eq!(snapshot.maximum_distinct_keys, 64);
    assert_eq!(snapshot.distinct_keys, 64);
    assert_eq!(snapshot.rows[0].count, 2);
    assert_eq!(snapshot.overflow.len(), 1);
    assert_eq!(
        snapshot.overflow[0].reason,
        VNextReusableExecutionCatalogMissReason::ProgramAbsent
    );
    assert_eq!(snapshot.overflow[0].count, 1);

    ledger.reset();
    let empty = ledger.snapshot();
    assert_eq!(empty.distinct_keys, 0);
    assert!(empty.rows.is_empty());
    assert!(empty.overflow.is_empty());
}

#[test]
fn wave_timing_sink_attributes_replay_to_aggregate_and_exact_phase() {
    let aggregate = VNextWaveTimingMetrics::default();
    let decode = VNextWaveTimingMetrics::default();
    let sink = VNextWaveTimingSink {
        aggregate: &aggregate,
        phase: &decode,
    };
    let mut observation = DeviceReusableExecutionObservation::default();
    observation.observe_candidate_segment();
    observation.observe_replayed_segment(3);

    sink.record_reusable_execution(observation);

    assert_eq!(
        aggregate.reusable_execution.snapshot()["candidate_segments"],
        1
    );
    assert_eq!(
        decode.reusable_execution.snapshot()["candidate_segments"],
        1
    );
    assert_eq!(VNextExecutionWaveKind::Prefill.as_str(), "prefill");
    assert_eq!(VNextExecutionWaveKind::Decode.as_str(), "decode");
}

#[test]
fn prepared_wave_topology_metrics_separate_owners_from_node_projections() {
    let metrics = VNextPreparedWaveTopologyMetrics::default();

    metrics.record_counts(131, 1, 131, 1);
    metrics.record_counts(131, 4, 524, 1);
    let snapshot = metrics.snapshot();

    assert_eq!(snapshot["wave_authorities"], 2);
    assert_eq!(snapshot["covered_nodes"], 262);
    assert_eq!(snapshot["participant_flights"], 5);
    assert_eq!(snapshot["node_participant_projections"], 655);
    assert_eq!(snapshot["physical_ledger_entries"], 2);

    metrics.reset();
    assert_eq!(metrics.snapshot()["wave_authorities"], 0);
}

#[test]
fn reusable_execution_startup_plan_is_policy_derived_largest_first_and_bounded() {
    let chunk_64 = PrefillChunk::new(0, 64, 64).unwrap();
    let plan = resolve_test_reusable_startup_plan(
        32,
        2_048,
        128,
        &[chunk_64, chunk_64],
        23,
        &ReusableExecutionCaptureConfig::default(),
    )
    .unwrap();

    assert_eq!(plan.decode_widths(), (1..=32).rev().collect::<Vec<_>>());
    assert_eq!(plan.prefill_token_counts(), [64]);
    assert_eq!(plan.prefill_chunks(), [chunk_64]);
    assert_eq!(plan.maximum_decode_sequence_tokens, 97);
    assert_eq!(plan.device_plan.maximum_executables(), 759);
    assert!(!plan.decode_catalog_omits_admitted_widths());
    assert_eq!(
        plan.descriptors.last(),
        Some(&VNextReusableExecutionDescriptor::prefill(chunk_64))
    );

    let chunk_7 = PrefillChunk::new(0, 7, 7).unwrap();
    let chunk_4 = PrefillChunk::new(0, 4, 4).unwrap();
    let non_power_of_two = resolve_test_reusable_startup_plan(
        7,
        7,
        64,
        &[chunk_7, chunk_4],
        2,
        &ReusableExecutionCaptureConfig::default(),
    )
    .unwrap();
    assert_eq!(
        non_power_of_two.decode_widths(),
        (1..=7).rev().collect::<Vec<_>>()
    );
    assert_eq!(non_power_of_two.prefill_token_counts(), [7, 4]);
    assert_eq!(non_power_of_two.maximum_decode_sequence_tokens, 22);
    assert_eq!(non_power_of_two.device_plan.maximum_executables(), 18);

    let wider_admission = resolve_test_reusable_startup_plan(
        65,
        2_048,
        128,
        &[],
        1,
        &ReusableExecutionCaptureConfig::default(),
    )
    .unwrap();
    assert_eq!(
        wider_admission.decode_widths(),
        (1..=32).rev().collect::<Vec<_>>()
    );
    assert!(wider_admission.decode_catalog_omits_admitted_widths());
    assert!(wider_admission
        .capture_resolution
        .reduction_reason
        .as_deref()
        .is_some_and(|reason| reason.contains("bounded at width 32")));

    let explicit_wide = ReusableExecutionCaptureConfig {
        exact_decode_widths: Some(vec![1, 2, 4, 8, 16, 32, 64, 65]),
        ..ReusableExecutionCaptureConfig::default()
    };
    assert!(resolve_test_reusable_startup_plan(65, 2_048, 128, &[], 1, &explicit_wide).is_err());

    let unbounded_explicit = ReusableExecutionCaptureConfig {
        exact_decode_widths: Some(vec![u32::MAX as usize]),
        ..ReusableExecutionCaptureConfig::default()
    };
    assert!(resolve_reusable_execution_policy(
        u32::MAX,
        u64::MAX,
        usize::MAX,
        &[],
        &unbounded_explicit,
        ferrum_runtime::ReusableExecutionOnDemandAdmission::AfterWarmup,
        true,
    )
    .is_err());

    let short_model = resolve_test_reusable_startup_plan(
        32,
        2_048,
        19,
        &[],
        1,
        &ReusableExecutionCaptureConfig::default(),
    )
    .unwrap();
    assert_eq!(short_model.decode_widths(), [32, 16, 8, 4, 2, 1]);
    assert_eq!(short_model.maximum_decode_sequence_tokens, 19);
    assert_eq!(short_model.device_plan.maximum_executables(), 6);
    assert!(short_model.capture_resolution.reduction_reason.is_some());
    assert!(short_model.decode_catalog_omits_admitted_widths());
    assert!(resolve_test_reusable_startup_plan(
        32,
        2_048,
        18,
        &[],
        1,
        &ReusableExecutionCaptureConfig::default(),
    )
    .is_err());
    let explicit_all = ReusableExecutionCaptureConfig {
        exact_decode_widths: Some((1..=32).collect()),
        ..ReusableExecutionCaptureConfig::default()
    };
    assert!(resolve_test_reusable_startup_plan(32, 2_048, 19, &[], 1, &explicit_all).is_err());
}

#[test]
fn reusable_execution_auto_cost_admission_preserves_explicit_modes_and_startup_scope() {
    use ferrum_runtime::{
        ReusableExecutionOnDemandAdmission as Admission, ReusableExecutionProgramPreparation,
    };
    use ferrum_types::ReusableExecutionPreparationMode as Mode;
    for mode in [
        Mode::Auto,
        Mode::Startup,
        Mode::StartupAndOnDemand,
        Mode::OnDemand,
    ] {
        let resolved = mode.resolve(true).unwrap();
        let admission = super::resolve_reusable_capture_admission(mode, resolved);
        assert_eq!(
            admission,
            if mode == Mode::Auto {
                Admission::AmortizedHostCostV1
            } else {
                Admission::AfterWarmup
            }
        );
        let config = ReusableExecutionCaptureConfig {
            preparation: resolved,
            ..Default::default()
        };
        let resolution =
            resolve_reusable_execution_policy(3, 64, 128, &[], &config, admission, true).unwrap();
        let policy = resolution.policy.program_policy().unwrap();
        let plan = VNextReusableExecutionStartupPlan::resolve(
            policy,
            resolution.capture.unwrap(),
            128,
            &[],
            3,
        )
        .unwrap();
        assert_eq!(plan.device_plan.on_demand_admission(), admission);
        assert_eq!(
            plan.device_plan.preparation(),
            if mode == Mode::OnDemand {
                ReusableExecutionProgramPreparation::OnDemand
            } else {
                ReusableExecutionProgramPreparation::BeforeReadiness
            }
        );
    }
    assert_eq!(
        super::resolve_reusable_capture_admission(Mode::Auto, Mode::Auto.resolve(false).unwrap()),
        Admission::AfterWarmup
    );
}

#[test]
fn reusable_execution_on_demand_keeps_capacity_without_synthetic_token_budget() {
    let config = ReusableExecutionCaptureConfig {
        preparation: ferrum_types::ReusableExecutionPreparationMode::OnDemand,
        ..Default::default()
    };
    let plan = resolve_test_reusable_startup_plan(32, 32, 2, &[], 7, &config).unwrap();
    assert_eq!(plan.maximum_decode_sequence_tokens, 0);
    assert_eq!(plan.decode_widths(), (1..=32).rev().collect::<Vec<_>>());
    assert_eq!(plan.device_plan.maximum_executables(), 32 * 7);
    assert_eq!(
        plan.device_plan.catalog_lifetime(),
        ferrum_runtime::ReusableExecutionCatalogLifetime::OnDemandBounded
    );
    assert_eq!(plan.program_policy.replay_validation_passes(), 0);
    assert!(resolve_test_reusable_startup_plan(
        32,
        32,
        2,
        &[],
        7,
        &ReusableExecutionCaptureConfig::default()
    )
    .is_err());

    let hybrid = ReusableExecutionCaptureConfig {
        preparation: ferrum_types::ReusableExecutionPreparationMode::StartupAndOnDemand,
        ..Default::default()
    };
    assert!(resolve_test_reusable_startup_plan(32, 32, 2, &[], 7, &hybrid).is_err());
    let hybrid_plan = resolve_test_reusable_startup_plan(32, 32, 128, &[], 7, &hybrid).unwrap();
    assert!(hybrid_plan.program_policy.prepares_before_readiness());
    assert_eq!(hybrid_plan.maximum_decode_sequence_tokens, 97);
    assert_eq!(
        hybrid_plan.device_plan.catalog_lifetime(),
        plan.device_plan.catalog_lifetime()
    );
    assert_eq!(
        hybrid_plan.device_plan.maximum_executables(),
        plan.device_plan.maximum_executables()
    );
}

#[test]
fn reusable_execution_lane_cap_requires_enabled_on_demand_and_reaches_policy() {
    use ferrum_types::ReusableExecutionPreparationMode as Mode;
    let resolve = |config: &ReusableExecutionCaptureConfig, enabled| {
        resolve_reusable_execution_policy(
            2,
            64,
            128,
            &[],
            config,
            ferrum_runtime::ReusableExecutionOnDemandAdmission::AfterWarmup,
            enabled,
        )
    };
    let mut config = ReusableExecutionCaptureConfig {
        preparation: Mode::OnDemand,
        maximum_executables_per_lane: Some(64),
        ..Default::default()
    };
    let resolved = resolve(&config, true).unwrap();
    assert_eq!(resolved.policy.maximum_executables_per_lane(), Some(64));
    assert_eq!(resolved.policy.maximum_reusable_lanes(), 1);
    assert!(!resolved
        .policy
        .program_policy()
        .unwrap()
        .prepares_before_readiness());
    assert!(resolve(&config, false).is_err());
    for mode in [Mode::Startup, Mode::StartupAndOnDemand, Mode::Auto] {
        config.preparation = mode;
        assert!(resolve(&config, true).is_err());
    }
    config.preparation = Mode::OnDemand;
    config.maximum_executables_per_lane = Some(0);
    assert!(resolve(&config, true).is_err());
    config.maximum_executables_per_lane = None;
    assert_eq!(
        resolve(&config, true)
            .unwrap()
            .policy
            .maximum_executables_per_lane(),
        None
    );
}

#[test]
fn reusable_execution_startup_plan_preserves_exact_chunk_boundaries() {
    let chunk_single = PrefillChunk::new(0, 1, 1).unwrap();
    let chunk_multi = PrefillChunk::new(0, 4, 4).unwrap();
    let chunk_boundary = PrefillChunk::new(4, 4, 8).unwrap();
    let plan = resolve_test_reusable_startup_plan(
        32,
        2_048,
        128,
        &[chunk_single, chunk_multi, chunk_boundary],
        23,
        &ReusableExecutionCaptureConfig::default(),
    )
    .unwrap();

    assert_eq!(
        plan.prefill_chunks(),
        [chunk_multi, chunk_boundary, chunk_single]
    );
    assert_eq!(plan.prefill_token_counts(), [4, 1]);
    assert_eq!(plan.prefill_wave_shapes(), 4);
    assert_eq!(plan.device_plan.maximum_executables(), 828);
}

#[test]
fn reusable_execution_product_policy_budgets_decode_seed_prefill() {
    let seed = PrefillChunk::new(0, 1, 1).unwrap();
    let mut enabled_chunks = Vec::new();
    budget_reusable_decode_seed_prefill(&mut enabled_chunks, true).unwrap();
    assert_eq!(enabled_chunks, [seed]);

    let plan = resolve_test_reusable_startup_plan(
        32,
        2_048,
        128,
        &enabled_chunks,
        23,
        &ReusableExecutionCaptureConfig::default(),
    )
    .unwrap();
    assert!(plan
        .descriptors
        .contains(&VNextReusableExecutionDescriptor::prefill(seed)));

    let mut disabled_chunks = Vec::new();
    budget_reusable_decode_seed_prefill(&mut disabled_chunks, false).unwrap();
    assert!(disabled_chunks.is_empty());
}

#[test]
fn reusable_execution_safe_misses_use_eager_fallback_without_inventory_drift() {
    let plan = DeviceReusableExecutionPlan::new(4).unwrap();
    let captured =
        DeviceReusableExecutionPreparation::preparing_with_progress(plan, 2, 1, 2, 2, 0).unwrap();
    let replayed =
        DeviceReusableExecutionPreparation::preparing_with_progress(plan, 2, 1, 2, 2, 3).unwrap();
    let sealed = DeviceReusableExecutionPreparation::ready(plan, 2, 1, 2, 2, 3).unwrap();

    assert!(reusable_executable_inventory_matches(captured, replayed));
    assert!(reusable_executable_inventory_matches(replayed, sealed));
    assert!(reusable_execution_requires_eager_fallback(sealed));
}

#[test]
fn reusable_execution_complete_preparation_needs_no_eager_fallback() {
    let plan = DeviceReusableExecutionPlan::new(4).unwrap();
    let prepared = DeviceReusableExecutionPreparation::ready(plan, 2, 0, 2, 2, 0).unwrap();
    let drifted = DeviceReusableExecutionPreparation::ready(plan, 1, 0, 2, 2, 0).unwrap();

    assert!(!reusable_execution_requires_eager_fallback(prepared));
    assert!(!reusable_executable_inventory_matches(prepared, drifted));
}

#[test]
fn resident_reusable_segments_require_a_typed_program_catalog() {
    let plan = DeviceReusableExecutionPlan::new(4).unwrap();
    let resident = DeviceReusableExecutionPreparation::ready(plan, 2, 0, 2, 2, 0).unwrap();
    let eager_only = DeviceReusableExecutionPreparation::ready(plan, 0, 0, 0, 0, 0).unwrap();

    assert!(!reusable_execution_program_catalog_is_usable(resident, 0));
    assert!(reusable_execution_program_catalog_is_usable(resident, 1));
    assert!(reusable_execution_program_catalog_is_usable(eager_only, 0));
}

#[test]
fn reusable_workspace_policy_is_backend_neutral_and_bucketed() {
    let chunks = [
        PrefillChunk::new(0, 128, 128).unwrap(),
        PrefillChunk::new(0, 64, 64).unwrap(),
    ];
    let resolution = resolve_reusable_execution_policy(
        16,
        2_048,
        4_096,
        &chunks,
        &ReusableExecutionCaptureConfig::default(),
        ferrum_runtime::ReusableExecutionOnDemandAdmission::AfterWarmup,
        true,
    )
    .unwrap();
    let policy = resolution.policy;
    let decode_widths = policy
        .buckets()
        .iter()
        .filter(|bucket| bucket.class_id().as_str() == super::UNIFORM_QUERY_REUSABLE_CLASS)
        .map(|bucket| bucket.capacity().maximum_sequences())
        .collect::<Vec<_>>();
    let prefill_tokens = policy
        .buckets()
        .iter()
        .filter(|bucket| bucket.class_id().as_str() == super::PACKED_TOKEN_REUSABLE_CLASS)
        .map(|bucket| bucket.capacity().maximum_tokens())
        .collect::<Vec<_>>();

    assert_eq!(policy.maximum_reusable_lanes(), 1);
    assert_eq!(decode_widths, [1, 2, 4, 8, 16]);
    assert_eq!(prefill_tokens, [64, 128]);
}

#[test]
fn wave_timing_snapshot_exposes_honest_host_boundaries() {
    let snapshot = VNextWaveTimingMetrics::default().snapshot();

    assert_eq!(snapshot["clock"], "host_monotonic");
    assert_eq!(snapshot["resource_prepare_attempt"]["samples"], 0);
    assert_eq!(
        snapshot["resource_prepare_breakdown"]["collection"],
        "profile_attached_only"
    );
    assert_eq!(
        snapshot["resource_prepare_breakdown"]["step_request_prepare"]["samples"],
        0
    );
    assert_eq!(
        snapshot["resource_prepare_breakdown"]["step_admission"]["samples"],
        0
    );
    assert_eq!(
        snapshot["resource_prepare_breakdown"]["step_admission_breakdown"]["demand_evaluate"]
            ["samples"],
        0
    );
    assert_eq!(
        snapshot["resource_prepare_breakdown"]["submission_wave_prepare"]["samples"],
        0
    );
    assert_eq!(snapshot["submitted_wave_total"]["samples"], 0);
    assert_eq!(
        snapshot["host_encode_submit_breakdown"]["collection"],
        "profile_attached_only"
    );
    assert_eq!(
        snapshot["host_encode_submit_breakdown"]["wave_identity_bind"]["samples"],
        0
    );
    assert_eq!(
        snapshot["host_encode_submit_breakdown"]["provider_encode_submit_breakdown"]
            ["provider_node_encode"]["samples"],
        0
    );
    assert_eq!(
        snapshot["host_encode_submit_breakdown"]["provider_encode_submit_breakdown"]
            ["lane_reserve_submit_arm_breakdown"]["device_runtime_submit"]["samples"],
        0
    );
    assert_eq!(
        snapshot["host_encode_submit_breakdown"]["provider_encode_submit_breakdown"]
            ["lane_reserve_submit_arm_breakdown"]["device_runtime_submit_breakdown"]
            ["enqueue_commands"]["samples"],
        0
    );
    assert_eq!(
        snapshot["host_encode_submit_breakdown"]["provider_encode_submit_breakdown"]
            ["lane_reserve_submit_arm_breakdown"]["device_runtime_submit_breakdown"]
            ["reusable_execution"]["replayed_commands"],
        0
    );
    assert!(snapshot["limitations"]
        .as_array()
        .unwrap()
        .iter()
        .any(|entry| entry.as_str().unwrap().contains("not kernel")));
}

#[test]
fn wave_timing_enqueue_calls_preserve_cpu_availability_phase_and_reset() {
    use ferrum_runtime::{DeviceEnqueueStage, DeviceSubmissionStage};

    let aggregate = VNextWaveTimingMetrics::default();
    let decode = VNextWaveTimingMetrics::default();
    let prefill = VNextWaveTimingMetrics::default();
    let sink = VNextWaveTimingSink {
        aggregate: &aggregate,
        phase: &decode,
    };
    sink.record_device_submission(
        DeviceSubmissionStage::EnqueueCommands,
        Duration::from_nanos(900),
    );
    sink.record_device_enqueue(
        DeviceEnqueueStage::GraphLaunch,
        Duration::from_nanos(100),
        Some(Duration::from_nanos(40)),
    );
    sink.record_device_enqueue(
        DeviceEnqueueStage::GraphLaunch,
        Duration::from_nanos(300),
        None,
    );
    // An available zero CPU interval is a sample, distinct from unavailable.
    sink.record_device_enqueue(
        DeviceEnqueueStage::GraphLaunch,
        Duration::ZERO,
        Some(Duration::ZERO),
    );
    sink.record_device_enqueue(
        DeviceEnqueueStage::EagerCommand,
        Duration::from_nanos(70),
        None,
    );
    sink.record_device_enqueue(
        DeviceEnqueueStage::DeferredSnapshotReadback,
        Duration::from_nanos(80),
        None,
    );

    for metrics in [&aggregate, &decode] {
        let snapshot = metrics.snapshot();
        let submit = &snapshot["host_encode_submit_breakdown"]["provider_encode_submit_breakdown"]
            ["lane_reserve_submit_arm_breakdown"]["device_runtime_submit_breakdown"];
        let children = &submit["enqueue_commands_breakdown"];
        assert_eq!(children["scope"], "per_call_nested_in_enqueue_commands");
        let graph = &children["graph_launch"];
        assert_eq!(graph["wall"]["samples"], 3);
        assert_eq!(graph["wall"]["total_ns"], 400);
        assert_eq!(graph["thread_cpu"]["samples"], 2);
        assert_eq!(graph["thread_cpu"]["total_ns"], 40);
        assert_eq!(graph["thread_cpu_paired_wall"]["samples"], 2);
        assert_eq!(graph["thread_cpu_paired_wall"]["total_ns"], 100);
        assert_eq!(graph["thread_cpu_unavailable_samples"], 1);
        for (field, wall_ns) in [("eager_command", 70), ("deferred_snapshot_readback", 80)] {
            assert_eq!(children[field]["wall"]["samples"], 1);
            assert_eq!(children[field]["wall"]["total_ns"], wall_ns);
            assert!(children[field]["thread_cpu"].is_null());
            assert!(children[field]["thread_cpu_paired_wall"].is_null());
            assert_eq!(children[field]["thread_cpu_unavailable_samples"], 1);
        }
        // Nested calls neither synthesize a wave nor add to its parent.
        assert_eq!(submit["enqueue_commands"]["samples"], 1);
        assert_eq!(submit["enqueue_commands"]["total_ns"], 900);
        assert_eq!(snapshot["submitted_wave_total"]["samples"], 0);
        metrics.reset();
        assert_eq!(
            metrics.enqueue_commands_breakdown(),
            prefill.enqueue_commands_breakdown()
        );
    }
    let untouched = prefill.enqueue_commands_breakdown();
    for field in [
        "graph_launch",
        "eager_command",
        "deferred_snapshot_readback",
    ] {
        assert_eq!(untouched[field]["wall"]["samples"], 0);
        assert_eq!(untouched[field]["wall"]["total_ns"], 0);
        assert!(untouched[field]["thread_cpu"].is_null());
        assert!(untouched[field]["thread_cpu_paired_wall"].is_null());
        assert_eq!(untouched[field]["thread_cpu_unavailable_samples"], 0);
    }
}

#[test]
fn wave_timing_node_encode_children_are_phase_scoped_and_reset() {
    use super::{SubmissionWaveDispatchStage, SubmissionWaveDispatchTimingSink};

    let aggregate = VNextWaveTimingMetrics::default();
    let decode = VNextWaveTimingMetrics::default();
    let other_phase = VNextWaveTimingMetrics::default();
    let sink = VNextWaveTimingSink {
        aggregate: &aggregate,
        phase: &decode,
    };
    let stages = [
        (
            SubmissionWaveDispatchStage::NodeIdentityMaterialize,
            "identity_materialize",
        ),
        (
            SubmissionWaveDispatchStage::NodeInvocationConstruct,
            "invocation_construct",
        ),
        (
            SubmissionWaveDispatchStage::ProviderDynamicBindingEncode,
            "dynamic_binding_encode",
        ),
        (
            SubmissionWaveDispatchStage::BindingValidateAndCoalesce,
            "binding_validate_coalesce",
        ),
        (
            SubmissionWaveDispatchStage::SegmentFreshAuthorityAndWindows,
            "segment_binding_prepare_encode_breakdown/fresh_authority_and_windows",
        ),
        (
            SubmissionWaveDispatchStage::SegmentBackingPermitAndMetadata,
            "segment_binding_prepare_encode_breakdown/backing_permit_and_metadata",
        ),
        (
            SubmissionWaveDispatchStage::SegmentBackingSnapshotLookup,
            "segment_binding_prepare_encode_breakdown/backing_permit_and_metadata_breakdown/snapshot_lookup",
        ),
        (
            SubmissionWaveDispatchStage::SegmentBackingDedupReserveAndPoolResolution,
            "segment_binding_prepare_encode_breakdown/backing_permit_and_metadata_breakdown/dedup_reserve_and_pool_resolution",
        ),
        (
            SubmissionWaveDispatchStage::SegmentBackingLockAcquisition,
            "segment_binding_prepare_encode_breakdown/backing_permit_and_metadata_breakdown/lock_acquisition",
        ),
        (
            SubmissionWaveDispatchStage::SegmentBackingLockedValidation,
            "segment_binding_prepare_encode_breakdown/backing_permit_and_metadata_breakdown/locked_validation",
        ),
        (
            SubmissionWaveDispatchStage::SegmentBackingWindowIntersections,
            "segment_binding_prepare_encode_breakdown/backing_permit_and_metadata_breakdown/window_intersections",
        ),
        (
            SubmissionWaveDispatchStage::SegmentBackingImmutableMetadataValidation,
            "segment_binding_prepare_encode_breakdown/backing_permit_and_metadata_breakdown/immutable_metadata_validation",
        ),
        (
            SubmissionWaveDispatchStage::SegmentNodeDependenciesAndRegions,
            "segment_binding_prepare_encode_breakdown/node_dependencies_and_regions",
        ),
        (
            SubmissionWaveDispatchStage::SegmentBackendEncodeAndValidate,
            "segment_binding_prepare_encode_breakdown/backend_encode_and_validate",
        ),
    ];
    for (index, (stage, _)) in stages.iter().enumerate() {
        sink.record(*stage, Duration::from_nanos(100 + index as u64));
        sink.record(*stage, Duration::from_nanos(200 + index as u64));
    }
    let child = |metrics: &VNextWaveTimingMetrics| {
        metrics.snapshot()["host_encode_submit_breakdown"]["provider_encode_submit_breakdown"]
            ["provider_node_encode_breakdown"]
            .clone()
    };
    for metrics in [&aggregate, &decode] {
        let snapshot = child(metrics);
        assert_eq!(snapshot["collection"], "profile_attached_only");
        for (index, (_, field)) in stages.iter().enumerate() {
            let sample = snapshot.pointer(&format!("/{field}")).unwrap();
            assert_eq!(sample["samples"], 2);
            assert_eq!(sample["total_ns"], 300 + 2 * index as u64);
        }
        // Recording a nested interval does not invent a parent wave sample.
        assert_eq!(metrics.snapshot()["submitted_wave_total"]["samples"], 0);
        metrics.reset();
        for (_, field) in stages {
            let snapshot = child(metrics);
            let sample = snapshot.pointer(&format!("/{field}")).unwrap();
            assert_eq!(sample["samples"], 0);
            assert_eq!(sample["total_ns"], 0);
        }
    }
    for (_, field) in stages {
        assert_eq!(
            child(&other_phase).pointer(&format!("/{field}/samples")),
            Some(&serde_json::json!(0))
        );
    }
}

#[test]
fn wave_timing_backing_partial_observations_keep_independent_parent_samples() {
    use super::{SubmissionWaveDispatchStage, SubmissionWaveDispatchTimingSink};

    let metrics = VNextWaveTimingMetrics::default();
    metrics.record(
        SubmissionWaveDispatchStage::SegmentBackingSnapshotLookup,
        Duration::from_nanos(11),
    );
    metrics.record(
        SubmissionWaveDispatchStage::SegmentBackingPermitAndMetadata,
        Duration::from_nanos(100),
    );
    metrics.record(
        SubmissionWaveDispatchStage::SegmentBackingPermitAndMetadata,
        Duration::from_nanos(200),
    );

    let snapshot = metrics.segment_binding_prepare_encode_breakdown();
    assert_eq!(snapshot["backing_permit_and_metadata"]["samples"], 2);
    assert_eq!(snapshot["backing_permit_and_metadata"]["total_ns"], 300);
    let children = &snapshot["backing_permit_and_metadata_breakdown"];
    assert_eq!(children["snapshot_lookup"]["samples"], 1);
    assert_eq!(children["snapshot_lookup"]["total_ns"], 11);
    assert_eq!(children["lock_acquisition"]["samples"], 0);
    assert_eq!(children["immutable_metadata_validation"]["samples"], 0);
}

#[test]
fn wave_timing_reset_clears_resource_prepare_breakdown() {
    let metrics = VNextWaveTimingMetrics::default();
    metrics
        .resource_step_request_prepare
        .record(Duration::from_micros(11));
    metrics
        .resource_step_admission
        .record(Duration::from_micros(13));
    metrics.resource_step_admission_breakdown.record(
        StepResourceAdmissionProfilePhase::DemandEvaluate,
        Duration::from_micros(7),
    );
    metrics
        .resource_submission_wave_prepare
        .record(Duration::from_micros(17));

    let snapshot = metrics.snapshot();
    assert_eq!(
        snapshot["resource_prepare_breakdown"]["step_request_prepare"]["samples"],
        1
    );
    assert_eq!(
        snapshot["resource_prepare_breakdown"]["step_admission"]["average_us"],
        13.0
    );
    assert_eq!(
        snapshot["resource_prepare_breakdown"]["step_admission_breakdown"]["demand_evaluate"]
            ["average_us"],
        7.0
    );
    assert_eq!(
        snapshot["resource_prepare_breakdown"]["submission_wave_prepare"]["average_us"],
        17.0
    );

    metrics.reset();
    let snapshot = metrics.snapshot();
    assert_eq!(
        snapshot["resource_prepare_breakdown"]["step_request_prepare"]["samples"],
        0
    );
    assert_eq!(
        snapshot["resource_prepare_breakdown"]["step_admission"]["samples"],
        0
    );
    assert_eq!(
        snapshot["resource_prepare_breakdown"]["step_admission_breakdown"]["demand_evaluate"]
            ["samples"],
        0
    );
    assert_eq!(
        snapshot["resource_prepare_breakdown"]["submission_wave_prepare"]["samples"],
        0
    );
}

#[test]
fn device_timing_snapshot_distinguishes_device_and_host_clocks() {
    let snapshot = VNextDeviceTimingMetrics::default().snapshot();

    assert_eq!(snapshot["device_execution"]["samples"], 0);
    assert_eq!(snapshot["fence_wait_host"]["samples"], 0);
    assert_eq!(snapshot["readback_host"]["samples"], 0);
    assert_eq!(
        snapshot["clocks"]["device_execution"],
        "backend_device_event_elapsed"
    );
    assert!(snapshot["limitations"]
        .as_array()
        .unwrap()
        .iter()
        .any(|entry| entry.as_str().unwrap().contains("must not be added")));
}

#[test]
fn physical_span_metrics_group_replay_time_by_executable_fingerprint() {
    let eager = DeviceSubmissionExecutionSpan::measured(
        0,
        1,
        DeviceExecutionSpanKind::EagerCommand,
        vec![DeviceExecutionInterval::new(DeviceExecutionIntervalKind::Transfer, 0, 10).unwrap()],
    )
    .unwrap();
    let replay = DeviceSubmissionExecutionSpan::measured(
        1,
        2,
        DeviceExecutionSpanKind::ReusableExecutable,
        vec![DeviceExecutionInterval::new(DeviceExecutionIntervalKind::Compute, 10, 50).unwrap()],
    )
    .unwrap()
    .with_reusable_executable_fingerprint("a".repeat(64))
    .unwrap();
    let timing = DeviceSubmissionExecutionTiming::from_spans(2, vec![eager, replay]).unwrap();
    let metrics = VNextPhysicalSpanTimingMetrics::default();

    metrics.record(&DeviceTimingMeasurement::Measured(timing));
    let snapshot = metrics.snapshot();

    assert_eq!(snapshot["measured_submissions"], 1);
    assert_eq!(snapshot["eager_commands"]["total_ns"], 10);
    assert_eq!(snapshot["reusable_executables"]["total_ns"], 40);
    assert_eq!(
        snapshot["reusable_by_fingerprint"][0]["reusable_executable_fingerprint"],
        "a".repeat(64)
    );
    assert_eq!(
        snapshot["reusable_by_fingerprint"][0]["timing"]["total_ns"],
        40
    );

    metrics.reset();
    assert_eq!(metrics.snapshot()["measured_submissions"], 0);
}

#[test]
fn product_sequence_fit_policy_maps_exhaustively_to_runtime_contract() {
    assert_eq!(
        resolved_sequence_fit_policy(SequenceFitPolicy::ImmediateOnly),
        AdmissionFitPolicy::ImmediateOnly
    );
    assert_eq!(
        resolved_sequence_fit_policy(SequenceFitPolicy::FullInputMustFit),
        AdmissionFitPolicy::FullInputMustFit
    );
}

#[test]
fn allocated_memory_does_not_count_static_claim_twice() {
    assert_eq!(reported_allocated_bytes(Some(64), 64), 64);
    assert_eq!(reported_allocated_bytes(None, 64), 64);
}

#[test]
fn monotonic_wall_anchor_uses_sample_midpoint_and_bounds_full_capture_span() {
    assert_eq!(bounded_wall_anchor(1_000, 1_100), (1_050, 100));
    assert_eq!(bounded_wall_anchor(1_101, 1_000), (1_050, 101));
    assert_eq!(bounded_wall_anchor(7, 7), (7, 0));
}

#[test]
fn journal_clock_anchor_is_kernel_profile_only() {
    assert!(journal_clock_anchor_required(DeviceTimingMode::Kernel));
    for timing_mode in [
        DeviceTimingMode::Off,
        DeviceTimingMode::Completion,
        DeviceTimingMode::Replay,
        DeviceTimingMode::Verification,
    ] {
        assert!(!journal_clock_anchor_required(timing_mode));
    }
}

#[test]
fn completion_readback_policy_declares_only_canonical_greedy_scalar_batches() {
    use super::{ElementType, VNextTerminalReadbacks};
    use ferrum_runtime::{
        CompletionReadbackBatchRequest, CompletionReadbackCollectionRequest,
        CompletionReadbackRequest, CompletionReadbackSelectionRequest, HostTransferLayout, NodeId,
        ResourceId,
    };
    use ferrum_types::CompletionReadbackPolicy::{BatchedU32, Synchronous};
    let batch = |count: u32, element, elements| {
        CompletionReadbackBatchRequest::new(
            (0..count)
                .map(|participant| {
                    CompletionReadbackRequest::new(
                        NodeId::new("node.token").unwrap(),
                        participant,
                        ResourceId::new("output.token").unwrap(),
                        u64::from(participant) * 16,
                        HostTransferLayout::new(element, elements).unwrap(),
                    )
                    .unwrap()
                })
                .collect(),
        )
        .unwrap()
    };
    for count in [1, 8, 32] {
        let expected = batch(count, ElementType::U32, 1);
        let readbacks = VNextTerminalReadbacks::Batch(expected.clone());
        assert_eq!(
            readbacks.terminal_packet_request(
                BatchedU32,
                VNextProductOutputMode::GreedyToken,
                false,
            ),
            Some(&expected)
        );
        assert!(readbacks
            .terminal_packet_request(Synchronous, VNextProductOutputMode::GreedyToken, false,)
            .is_none());
        assert!(readbacks
            .terminal_packet_request(BatchedU32, VNextProductOutputMode::FullLogits, false,)
            .is_none());
        assert!(readbacks
            .terminal_packet_request(BatchedU32, VNextProductOutputMode::GreedyToken, true,)
            .is_none());
    }
    for request in [
        batch(33, ElementType::U32, 1),
        batch(2, ElementType::U32, 2),
        batch(2, ElementType::F32, 1),
    ] {
        assert!(VNextTerminalReadbacks::Batch(request)
            .terminal_packet_request(BatchedU32, VNextProductOutputMode::GreedyToken, false,)
            .is_none());
    }
    let collection =
        CompletionReadbackCollectionRequest::new(vec![batch(2, ElementType::U32, 1)]).unwrap();
    assert!(VNextTerminalReadbacks::Collection(collection)
        .terminal_packet_request(BatchedU32, VNextProductOutputMode::GreedyToken, false,)
        .is_none());
    let selection = CompletionReadbackSelectionRequest::new(
        vec![batch(2, ElementType::F16, 4), batch(2, ElementType::U32, 1)],
        vec![0, 1],
    )
    .unwrap();
    assert!(VNextTerminalReadbacks::Selection(selection)
        .terminal_packet_request(BatchedU32, VNextProductOutputMode::GreedyToken, false)
        .is_none());
}

#[test]
fn product_output_mode_requires_a_uniform_exact_greedy_decode_wave() {
    let greedy = VNextParticipantOutputRole::Decode(LogitsReturnPolicy::GreedyArgmax {
        token_mask: None,
        repetition_penalty: None,
    });
    let full = VNextParticipantOutputRole::Decode(LogitsReturnPolicy::FullLogits);
    let repetition = VNextParticipantOutputRole::Decode(LogitsReturnPolicy::GreedyArgmax {
        token_mask: None,
        repetition_penalty: Some(GreedyRepetitionPenalty::new(1.1, vec![7, 11])),
    });

    assert_eq!(
        product_output_mode_for_roles(VNextExecutionWaveKind::Decode, [&greedy, &greedy],),
        VNextProductOutputMode::GreedyToken
    );
    assert_eq!(
        product_output_mode_for_roles(VNextExecutionWaveKind::Decode, [&greedy, &repetition],),
        VNextProductOutputMode::GreedyToken
    );
    assert_eq!(
        product_output_mode_for_roles(VNextExecutionWaveKind::Decode, [&greedy, &full],),
        VNextProductOutputMode::FullLogits
    );
    assert_eq!(
        product_output_mode_for_roles(VNextExecutionWaveKind::Prefill, [&greedy]),
        VNextProductOutputMode::FullLogits
    );
    assert_eq!(
        product_output_mode_for_roles(VNextExecutionWaveKind::Decode, std::iter::empty()),
        VNextProductOutputMode::FullLogits
    );
}

#[test]
fn teacher_forcing_masks_only_the_engine_facing_logits_copy() {
    let mut outputs = vec![ExecutorSamplingOutput::full_logits(vec![1.0, 2.0, 3.0]).unwrap()];
    apply_teacher_forced_decision(
        &mut outputs,
        VNextTeacherForcedDecision::new(7, TokenId::new(1)),
    )
    .unwrap();

    assert_eq!(
        outputs,
        [ExecutorSamplingOutput::FullLogits(vec![
            f32::NEG_INFINITY,
            0.0,
            f32::NEG_INFINITY,
        ])]
    );
    assert!(apply_teacher_forced_decision(
        &mut [ExecutorSamplingOutput::greedy_token(TokenId::new(1))],
        VNextTeacherForcedDecision::new(0, TokenId::new(1)),
    )
    .is_err());
    assert!(apply_teacher_forced_decision(
        &mut [ExecutorSamplingOutput::full_logits(vec![0.0]).unwrap()],
        VNextTeacherForcedDecision::new(0, TokenId::new(2)),
    )
    .is_err());
}

#[test]
fn product_repetition_input_is_typed_and_neutral_outside_greedy_decode() {
    let policy = LogitsReturnPolicy::GreedyArgmax {
        token_mask: None,
        repetition_penalty: Some(GreedyRepetitionPenalty::new(1.25, vec![3, 9])),
    };
    let active = product_repetition_input(Some(&policy), VNextProductOutputMode::GreedyToken);
    assert_eq!(active.token_ids, [3, 9]);
    assert_eq!(active.penalty, 1.25);
    assert!(active.is_active());

    let neutral = product_repetition_input(Some(&policy), VNextProductOutputMode::FullLogits);
    assert!(neutral.token_ids.is_empty());
    assert_eq!(neutral.penalty, 1.0);
    assert!(!neutral.is_active());
}

#[test]
fn repetition_token_ids_are_zero_padded_to_the_typed_participant_capacity() {
    let bytes = padded_repetition_token_id_bytes(&[3, 9], 4).unwrap();
    assert_eq!(
        bytes,
        [
            3_u32.to_le_bytes(),
            9_u32.to_le_bytes(),
            0_u32.to_le_bytes(),
            0_u32.to_le_bytes(),
        ]
        .concat()
    );
    assert!(padded_repetition_token_id_bytes(&[3, 9], 1).is_err());
}

#[test]
fn product_token_mask_preserves_short_mask_semantics_without_hidden_defaults() {
    let policy = LogitsReturnPolicy::GreedyArgmax {
        token_mask: Some(TokenSelectionMask::new(vec![1, -7, 0])),
        repetition_penalty: None,
    };
    assert_eq!(
        normalized_product_token_mask(Some(&policy), VNextProductOutputMode::GreedyToken, 5,),
        [1, 1, 0, 0, 0]
    );
    assert_eq!(
        normalized_product_token_mask(Some(&policy), VNextProductOutputMode::FullLogits, 5,),
        [1, 1, 1, 1, 1]
    );
    assert_eq!(
        normalized_product_token_mask(None, VNextProductOutputMode::GreedyToken, 3),
        [1, 1, 1]
    );
}

fn test_token_mask_target(
    slot_id: u64,
    participant_index: usize,
) -> VNextProductTokenMaskSlotTarget {
    VNextProductTokenMaskSlotTarget {
        identity: VNextProductTokenMaskSlotIdentity::Test(slot_id),
        participant_index,
    }
}

fn test_selection_content(mask: &TokenSelectionMask) -> VNextProductTokenMaskContent {
    let policy = LogitsReturnPolicy::GreedyArgmax {
        token_mask: Some(mask.clone()),
        repetition_penalty: None,
    };
    VNextProductTokenMaskContent::from_policy(Some(&policy), VNextProductOutputMode::GreedyToken, 5)
}

#[test]
fn product_token_mask_residency_requires_exact_slot_participant_and_content() {
    let first_mask = TokenSelectionMask::new(vec![1, 0, 1]);
    let first_content = test_selection_content(&first_mask);
    let target = test_token_mask_target(7, 0);
    let mut residency = VNextProductTokenMaskResidency::default();

    let first = residency.prepare(Some(target.clone()), first_content.clone());
    assert!(first.upload_required);
    residency.publish(std::slice::from_ref(&first));

    assert!(
        !residency
            .prepare(Some(target.clone()), first_content.clone())
            .upload_required
    );
    assert!(
        residency
            .prepare(Some(test_token_mask_target(7, 1)), first_content.clone())
            .upload_required
    );
    assert!(
        residency
            .prepare(Some(test_token_mask_target(8, 0)), first_content.clone())
            .upload_required
    );

    // Distinct Arcs with byte-identical masks may safely share residency.
    let identical = TokenSelectionMask::new(vec![1, 0, 1]);
    assert!(
        !residency
            .prepare(Some(target.clone()), test_selection_content(&identical))
            .upload_required
    );

    // The public 64-bit fingerprint is a fast filter, not correctness
    // authority: an exact byte mismatch must still upload.
    let mut forged_collision = TokenSelectionMask::new(vec![0, 1, 0]);
    forged_collision.fingerprint = first_mask.fingerprint;
    assert!(
        residency
            .prepare(Some(target), test_selection_content(&forged_collision))
            .upload_required
    );
}

#[test]
fn product_token_mask_residency_overwrite_and_failed_transactions_are_fail_closed() {
    let residency = parking_lot::Mutex::new(VNextProductTokenMaskResidency::default());
    let first = test_selection_content(&TokenSelectionMask::new(vec![1, 0, 1]));
    let changed = test_selection_content(&TokenSelectionMask::new(vec![1, 1, 0]));

    {
        let mut transaction = VNextProductTokenMaskResidencyTransaction::prepare_for_test(
            &residency,
            Some(7),
            [first.clone()],
        );
        assert!(transaction.plans()[0].upload_required);
        transaction.publish();
        transaction.settle_success();
    }
    {
        let mut transaction = VNextProductTokenMaskResidencyTransaction::prepare_for_test(
            &residency,
            Some(7),
            [changed.clone()],
        );
        assert!(transaction.plans()[0].upload_required);
        // Definitely-not-submitted or any earlier failure cannot publish.
        transaction.invalidate_before_slot_release();
        assert!(residency.lock().entries.is_empty());
        drop(transaction);
    }
    {
        let transaction = VNextProductTokenMaskResidencyTransaction::prepare_for_test(
            &residency,
            Some(7),
            [first.clone()],
        );
        assert!(transaction.plans()[0].upload_required);
    }
    {
        let mut transaction = VNextProductTokenMaskResidencyTransaction::prepare_for_test(
            &residency,
            Some(7),
            [first.clone()],
        );
        transaction.publish();
        // An interruption between publication and typed settlement must
        // still fail closed. Production settles immediately after terminal
        // device success.
    }
    let transaction =
        VNextProductTokenMaskResidencyTransaction::prepare_for_test(&residency, Some(7), [first]);
    assert!(transaction.plans()[0].upload_required);
}

#[test]
fn product_token_mask_residency_tracks_participant_reordering_by_physical_range() {
    let mask_a = TokenSelectionMask::new(vec![1, 0, 1]);
    let mask_b = TokenSelectionMask::new(vec![0, 1, 1]);
    let content_a = test_selection_content(&mask_a);
    let content_b = test_selection_content(&mask_b);
    let target_zero = test_token_mask_target(7, 0);
    let target_one = test_token_mask_target(7, 1);
    let mut residency = VNextProductTokenMaskResidency::default();

    let original = [
        residency.prepare(Some(target_zero.clone()), content_a.clone()),
        residency.prepare(Some(target_one.clone()), content_b.clone()),
    ];
    assert!(original.iter().all(|plan| plan.upload_required));
    residency.publish(&original);

    let reordered = [
        residency.prepare(Some(target_zero.clone()), content_b.clone()),
        residency.prepare(Some(target_one.clone()), content_a.clone()),
    ];
    assert!(reordered.iter().all(|plan| plan.upload_required));
    residency.publish(&reordered);

    assert!(
        !residency
            .prepare(Some(target_zero), content_b)
            .upload_required
    );
    assert!(
        !residency
            .prepare(Some(target_one), content_a)
            .upload_required
    );
}

#[test]
fn product_token_mask_residency_rejects_copy_on_write_mutation() {
    let mut mask = TokenSelectionMask::new(vec![1, 0, 1]);
    let target = test_token_mask_target(7, 0);
    let mut residency = VNextProductTokenMaskResidency::default();
    let original = residency.prepare(Some(target.clone()), test_selection_content(&mask));
    residency.publish(std::slice::from_ref(&original));

    assert!(mask.set_tokens_validity(&[1], true));
    assert!(
        residency
            .prepare(Some(target), test_selection_content(&mask))
            .upload_required,
        "copy-on-write mutation must not inherit the prior device residency proof"
    );
}

#[test]
fn product_token_mask_residency_without_stable_slot_always_uploads() {
    let residency = parking_lot::Mutex::new(VNextProductTokenMaskResidency::default());
    let content = VNextProductTokenMaskContent::AllValid { vocabulary_size: 5 };
    for _ in 0..2 {
        let mut transaction = VNextProductTokenMaskResidencyTransaction::prepare_for_test(
            &residency,
            None,
            [content.clone()],
        );
        assert!(transaction.plans()[0].upload_required);
        transaction.publish();
        transaction.settle_success();
    }
    assert!(residency.lock().entries.is_empty());
}

#[test]
fn product_token_mask_residency_is_entry_bounded_and_does_not_retain_masks() {
    let mut residency = VNextProductTokenMaskResidency::default();
    for slot_id in 0..=MAX_PRODUCT_TOKEN_MASK_SLOT_CACHE_ENTRIES as u64 {
        let plan = residency.prepare(
            Some(test_token_mask_target(slot_id, 0)),
            VNextProductTokenMaskContent::AllValid { vocabulary_size: 5 },
        );
        residency.publish(std::slice::from_ref(&plan));
        assert!(residency.entries.len() <= MAX_PRODUCT_TOKEN_MASK_SLOT_CACHE_ENTRIES);
    }

    residency.clear();
    let target = test_token_mask_target(17, 0);
    {
        let content = test_selection_content(&TokenSelectionMask::new(vec![1, 0, 1]));
        let plan = residency.prepare(Some(target.clone()), content);
        residency.publish(std::slice::from_ref(&plan));
    }
    assert!(
        residency
            .prepare(
                Some(target),
                test_selection_content(&TokenSelectionMask::new(vec![1, 0, 1])),
            )
            .upload_required,
        "a dead request mask must not be retained solely by the residency ledger"
    );
}

#[test]
fn selected_token_readback_rejects_out_of_vocabulary_values() {
    assert_eq!(
        decode_selected_token(&3_u32.to_le_bytes(), 8).unwrap(),
        TokenId::new(3)
    );
    assert!(decode_selected_token(&8_u32.to_le_bytes(), 8).is_err());
    assert!(decode_selected_token(&u32::MAX.to_le_bytes(), 8).is_err());
    assert!(decode_selected_token(&[0, 1, 2], 8).is_err());
}

#[test]
fn recompute_completion_preserves_product_usage_and_replay_baseline() {
    let request_id = RequestId::new();
    let valid =
        ExecutorSequenceCompletion::new(request_id.clone(), "cache-valid".into(), 2, 3).unwrap();
    validate_sequence_completion_accounting(&request_id, 2, 1, &valid).unwrap();

    let wrong_prompt =
        ExecutorSequenceCompletion::new(request_id.clone(), "cache-prompt".into(), 3, 3).unwrap();
    assert!(validate_sequence_completion_accounting(&request_id, 2, 1, &wrong_prompt).is_err());

    let before_replay =
        ExecutorSequenceCompletion::new(request_id.clone(), "cache-output".into(), 2, 0).unwrap();
    assert!(validate_sequence_completion_accounting(&request_id, 2, 1, &before_replay).is_err());

    let other_request =
        ExecutorSequenceCompletion::new(RequestId::new(), "cache-other".into(), 2, 3).unwrap();
    assert!(validate_sequence_completion_accounting(&request_id, 2, 1, &other_request).is_err());
}
