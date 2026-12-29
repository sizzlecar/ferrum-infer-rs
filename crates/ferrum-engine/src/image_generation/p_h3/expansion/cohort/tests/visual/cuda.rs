//! Actual CUDA visual replacement, explicit RoPE and separate paged KV owners.
//! Same nonzero hidden/head-width-2 fixture as CPU: Portable attention accepts
//! this width and selects TokenMajorPages, without a vLLM head-width assumption.
//! Run the exact ignored test alone with the pinned native operator set. Missing
//! CUDA/providers or unsupported shapes are failures, never successful skips.
use super::*;
use ferrum_kernels::backend::cuda::{
    vnext_ops::{
        cuda_tensor_and_dense_f16_visual_causal_runtime_config,
        cuda_vnext_dense_f16_visual_causal_contracts, cuda_vnext_dense_f16_visual_causal_providers,
    },
    vnext_runtime::{CudaDeviceRuntime, CudaTensorRuntimeConfig},
    CudaDenseF16CausalProfile, CudaTensorAndCausalRuntimeConfig,
};
use ferrum_runtime::{
    CapabilityId, ContractVersion, DeviceId, EngineProviderDescriptor, OperationRuntimeRegistry,
    ProviderId, WeightMaterializerRegistry, DEVICE_ON_DEMAND_REUSABLE_EXECUTION_CAPABILITY_ID,
    DEVICE_REUSABLE_EXECUTION_CAPABILITY_ID,
};

fn composition(
    replay: bool,
) -> (
    RuntimeComposition<CudaDeviceRuntime>,
    Arc<CudaDeviceRuntime>,
) {
    let mut device = cuda_tensor_and_dense_f16_visual_causal_runtime_config(
        0,
        DeviceId::new("device.cuda.0").unwrap(),
    )
    .unwrap();
    let mut causal =
        CudaDenseF16CausalProfile::new(64 << 20, "unqualified-tiny-visual-cohort-modules-v1")
            .unwrap()
            .with_visual_prompt_v1();
    if replay {
        causal = causal.with_decode_replay(1024, 64 << 20).unwrap();
        for capability in [
            DEVICE_REUSABLE_EXECUTION_CAPABILITY_ID,
            DEVICE_ON_DEMAND_REUSABLE_EXECUTION_CAPABILITY_ID,
        ] {
            device
                .capabilities
                .insert(CapabilityId::new(capability).unwrap());
        }
    }
    let runtime = Arc::new(
        CudaDeviceRuntime::new_tensor_and_causal_eager(CudaTensorAndCausalRuntimeConfig {
            tensor: CudaTensorRuntimeConfig {
                device,
                usable_memory_bytes: 1 << 30,
                bootstrap_memory_bytes: 128 << 20,
                stream_memory_bytes: 16 << 20,
                maximum_streams: 3,
                maximum_in_flight_per_stream: 1,
                maximum_commands_per_submission: 1024,
                opaque_memory_profile: "unqualified-tiny-visual-cohort-runtime-v1".into(),
            },
            causal,
        })
        .expect("visual cohort requires the actual CUDA tensor+visual causal runtime"),
    );
    let registry = OperationRuntimeRegistry::new(
        cuda_vnext_dense_f16_visual_causal_contracts().unwrap(),
        cuda_vnext_dense_f16_visual_causal_providers(&runtime)
            .expect("actual original dense F16 visual providers must initialize"),
    )
    .unwrap();
    let materializers = WeightMaterializerRegistry::identity_only().unwrap();
    let descriptor = runtime.descriptor();
    let engine = EngineProviderDescriptor::new(
        ProviderId::new("provider.engine.cuda.visual-cohort-fixture").unwrap(),
        ContractVersion::new(1, 0),
        descriptor.runtime_implementation_fingerprint.clone(),
        descriptor.id.clone(),
        descriptor.capabilities.clone(),
    )
    .unwrap();
    let catalog = materializers
        .augment_catalog(
            registry
                .capability_catalog(descriptor.clone(), vec![engine])
                .unwrap(),
        )
        .unwrap();
    ferrum_kernels::native_ops::validate_compiled_native_operator_provider_catalog_for_units(
        &catalog
            .native_operator_provider_catalog(ferrum_types::NativeOperatorBackend::Cuda)
            .unwrap(),
        ferrum_kernels::native_ops::compiled_native_operator_artifacts(),
        &[],
    )
    .expect("selected CUDA providers require their original compiled operator set");
    (
        RuntimeComposition::new(Arc::clone(&runtime), registry, materializers, catalog),
        runtime,
    )
}

async fn run(
    fixture: &VisualFixture,
    composition: &RuntimeComposition<CudaDeviceRuntime>,
    cases: &[VisualCase],
    cancel: Option<(usize, bool)>,
) -> Observed {
    run_on(
        fixture,
        cases,
        cancel,
        host(),
        composition,
        ferrum_types::Device::CUDA(0),
        // CUDA retains its declared provider/context allowance across cases;
        // actual owner release is checked by Weak after the suite below.
        || {},
    )
    .await
}

async fn check(replay: bool) -> Vec<Vec<u32>> {
    let fixture = if replay {
        VisualFixture::new().with_decode_replay()
    } else {
        VisualFixture::new()
    };
    let (composition, runtime) = composition(replay);
    let original_runtime = Arc::downgrade(&runtime);
    let a = run(&fixture, &composition, &[MIXED], None).await;
    let b = run(&fixture, &composition, &[OTHER], None).await;
    // Hard numerical outcomes reject zero attention, missing visual replacement
    // and ignored explicit RoPE, even if both B1 and B2 share that defect.
    assert_eq!(a.tokens, [vec![SECOND_ANSWER_ID, EOS_ID]]);
    assert_eq!(b.tokens, [vec![ANSWER_ID, EOS_ID]]);
    assert_eq!(a.text, [Some(NEGATIVE_TEXT.to_owned())]);
    assert_eq!(b.text, [Some(POSITIVE_TEXT.to_owned())]);
    let pair = run(&fixture, &composition, &[MIXED, OTHER], None).await;
    assert_eq!(pair.tokens, [a.tokens[0].clone(), b.tokens[0].clone()]);
    assert_eq!(pair.text, [a.text[0].clone(), b.text[0].clone()]);
    let reverse = run(&fixture, &composition, &[OTHER, MIXED], None).await;
    assert_eq!(reverse.tokens, [b.tokens[0].clone(), a.tokens[0].clone()]);
    assert_eq!(reverse.text, [b.text[0].clone(), a.text[0].clone()]);
    for changed in [
        VisualCase {
            signs: &[1., 1.],
            ..MIXED
        },
        VisualCase {
            quarter_turn: -1.,
            ..MIXED
        },
    ] {
        let single = run(&fixture, &composition, &[changed], None).await;
        assert_eq!(single.tokens, [vec![ANSWER_ID, EOS_ID]]);
        assert_ne!(single.tokens[0], a.tokens[0]);
        let changed_pair = run(&fixture, &composition, &[changed, OTHER], None).await;
        assert_eq!(changed_pair.tokens[0], single.tokens[0]);
        assert_eq!(changed_pair.text[0], single.text[0]);
        assert_eq!(changed_pair.tokens[1], b.tokens[0]);
        assert_eq!(changed_pair.text[1], b.text[0]);
    }
    let cancel_cases = [MIXED, VisualCase { chunk: 2, ..OTHER }];
    let baseline = run(&fixture, &composition, &cancel_cases, None).await;
    assert_eq!(baseline, pair);
    for index in 0..2 {
        for after_visual_kv in [false, true] {
            let actual = run(
                &fixture,
                &composition,
                &cancel_cases,
                Some((index, after_visual_kv)),
            )
            .await;
            let survivor = 1 - index;
            assert!(actual.tokens[index].is_empty());
            assert_eq!(actual.text[index], None);
            assert_eq!(actual.tokens[survivor], baseline.tokens[survivor]);
            assert_eq!(actual.text[survivor], baseline.text[survivor]);
        }
    }
    let (repeated, metrics) = super::replay::run(
        &fixture,
        &composition,
        ferrum_types::Device::CUDA(0),
        &[MIXED, OTHER],
        None,
    )
    .await;
    let direct = metrics["counters"]["reusable_execution"]["direct_waves"]
        .as_u64()
        .unwrap();
    if replay {
        assert!(
            direct > 0,
            "visual decode must use actual replay: {metrics}"
        );
    } else {
        assert_eq!(direct, 0);
    }
    let reversed = super::replay::run(
        &fixture,
        &composition,
        ferrum_types::Device::CUDA(0),
        &[OTHER, MIXED],
        None,
    )
    .await
    .0;
    assert_eq!(repeated, [reversed[1].clone(), reversed[0].clone()]);
    for index in 0..2 {
        let cancelled = super::replay::run(
            &fixture,
            &composition,
            ferrum_types::Device::CUDA(0),
            &[MIXED, OTHER],
            Some(index),
        )
        .await
        .0;
        assert_eq!(cancelled[index], repeated[index][..5]);
        assert_eq!(cancelled[1 - index], repeated[1 - index]);
    }
    let probes = super::replay::probe_tables_and_history(
        &fixture,
        &composition,
        ferrum_types::Device::CUDA(0),
    )
    .await;
    // Every run above certified its original executor Retired and refunded its
    // original Host account. Now release the one provider/context composition;
    // driver context caching is not misreported as a physical VRAM zero proof.
    drop(composition);
    drop(runtime);
    assert!(
        original_runtime.upgrade().is_none(),
        "original CUDA runtime still retained"
    );
    eprintln!(
        "{}",
        serde_json::json!({
            "diagnostic": "nonzero_cuda_visual_cohort",
            "decode_replay": replay,
            "repeated_decode_tokens": repeated,
            "replay_metrics": metrics,
            "independent_tokens": [a.tokens, b.tokens],
            "batch_tokens": pair.tokens,
            "reversed_tokens": reverse.tokens,
            "feature_and_rope_changes": "each changes only the selected member",
            "cancellation": "both members before admission and after actual visual KV",
            "original_runtime_released": true,
            "scope": "tiny actual CUDA causal fixture; no vision encoder or performance claim"
        })
    );
    repeated.into_iter().chain(probes).collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires exclusive actual CUDA and pinned native operators"]
async fn cuda_visual_resident_weights_isolate_positions_and_kv_across_widths() {
    let (composition, runtime) = composition(false);
    let original_runtime = Arc::downgrade(&runtime);
    // CUDA retains its provider/context allocation until composition teardown.
    for backing in [
        PH3ImagePromptExpansionSourceBacking::BoundedStreaming,
        PH3ImagePromptExpansionSourceBacking::DoubleBufferedStreaming,
    ] {
        residency::check(&composition, ferrum_types::Device::CUDA(0), backing, |_| {}).await;
    }
    drop(composition);
    drop(runtime);
    assert!(original_runtime.upgrade().is_none());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires exclusive actual CUDA and pinned native operators; nonzero synthetic visual causal correctness, not official image/performance qualification"]
async fn cuda_visual_cohort_nonzero_attention_isolates_features_rope_kv_and_cancellation() {
    let eager = check(false).await;
    let replay = check(true).await;
    assert_eq!(
        eager, replay,
        "every current visual/KV decode product must match eager"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires exclusive actual CUDA and pinned native operators"]
async fn cuda_visual_late_join_after_decode_cancels_either_live_sequence() {
    use crate::image_generation::p_h3::expansion::{
        PH3ImagePromptExpansionCohortSelection, PH3ImagePromptExpansionWeightResidency,
    };

    let mut fixture = VisualFixture::with_decode_tail(true);
    let assets = Arc::get_mut(&mut fixture.assets).unwrap();
    assets.cohort_selection = PH3ImagePromptExpansionCohortSelection::BeforePrefillWithLateJoin;
    assets.weight_residency = PH3ImagePromptExpansionWeightResidency::Adaptive;
    assets
        .configure_source_backing(PH3ImagePromptExpansionSourceBacking::BoundedStreaming)
        .unwrap();
    let (composition, runtime) = composition(false);
    let original_runtime = Arc::downgrade(&runtime);
    // One prefill each. The leader holds its first decode frontier while
    // the peer consumes its visual rows, then both decode together.
    let prepare = |case: VisualCase| {
        fixture.prepare_with_limit(
            VisualCase { chunk: 64, ..case },
            ferrum_types::Device::CUDA(0),
            4,
        )
    };
    let at = |p: &ExpansionParticipant, n| matches!(&p.state, Some(ParticipantState::Tokens(c)) if c.frontier_tokens() == n);
    for cancelled in [[true, false], [false, true]] {
        let mut slot = ResidentProgram::default();
        let first = prepare(OTHER);
        let prompt = first.tokens.len();
        let mut sizing = cohort(
            &fixture,
            vec![
                first.candidate_metadata().unwrap(),
                first.candidate_metadata().unwrap(),
            ],
        );
        sizing.reserve_late_members(1, 64).unwrap();
        let mut head = cohort(&fixture, vec![first]);
        let (host, phase) = residency::reserve(&fixture, &composition, &head, None);
        bind(&mut head.requests[0], &phase.account(), OTHER);
        let phase = fixture
            .assets
            .publish_before_prefill(&composition, &head, phase, &mut slot, None)
            .unwrap();
        assert!(slot.bytes() > 0);
        // The original input stays charged across the exchange. Neither
        // copy of the sizing input belongs in the new wave grant.
        let requirements = fixture
            .assets
            .cohort_host_requirements(&composition, &sizing, &host)
            .unwrap();
        let mut grant = requirements.attached_budget();
        let original_input = head.requests[0].retained_visual_input_bytes(&host).unwrap();
        grant.input = grant.input.checked_sub(2 * original_input).unwrap();
        let phase = host.exchange_scope(phase, &grant.claims()).unwrap();
        sizing.try_reserve_prefix(&mut head).unwrap();
        let mut owner = NativeExpansionCohort::initialize_prepared(
            fixture.assets.clone(),
            &composition,
            head,
            phase,
            vec![None],
            Some(&mut slot),
        )
        .unwrap();
        advance_until_observed(&mut owner, &[false], |c| at(&c.participants[0], prompt + 1)).await;
        let mut peer = prepare(MIXED);
        let late_prompt = peer.tokens.len();
        assert!(owner.can_append_late_member(&peer));
        let late_input = peer.retained_visual_input_bytes(&host).unwrap();
        let extra = host
            .reserve_scope(&[(HostMemoryClass::InputPreprocess, late_input)])
            .unwrap();
        bind(&mut peer, &extra.account(), MIXED);
        extra.close().unwrap();
        owner.append_late_member(peer, None).unwrap();
        assert!(at(&owner.participants[0], prompt + 1));
        assert_ne!(owner.participants[0].request, owner.participants[1].request);
        advance_until_observed(&mut owner, &[false, false], |c| {
            at(&c.participants[1], late_prompt)
        })
        .await;
        assert!(at(&owner.participants[0], prompt + 1));
        assert_eq!(owner.wave_members(), [0, 1]);
        advance_until_observed(&mut owner, &[false, false], |c| {
            at(&c.participants[0], prompt + 2) && at(&c.participants[1], late_prompt + 1)
        })
        .await;
        let lost = usize::from(cancelled[1]);
        let survivor = 1 - lost;
        advance_until_observed(&mut owner, &cancelled, |c| {
            c.participants[lost].ended.is_some()
        })
        .await;
        assert!(matches!(
            owner.participants[lost].result,
            Some(ExpansionParticipantResult::Cancelled)
        ));
        assert!(at(
            &owner.participants[survivor],
            [prompt + 2, late_prompt + 1][survivor]
        ));
        advance_until_observed(&mut owner, &cancelled, |c| {
            matches!(c.state, Some(CohortState::Retiring { .. }))
        })
        .await;
        let done = owner.participants[survivor].completed.as_ref().unwrap();
        let answer = [ANSWER_ID, SECOND_ANSWER_ID][survivor];
        assert_eq!(
            done.history.ids(),
            &[answer, WRITE_VALUE, WRITE_VALUE + 1, EOS_ID]
        );
        let results = complete(&mut owner, &cancelled).await.unwrap();
        assert!(matches!(
            results[lost],
            ExpansionParticipantResult::Cancelled
        ));
        let expected = format!("{} Keep details.", [POSITIVE_TEXT, NEGATIVE_TEXT][survivor]);
        assert!(
            matches!(&results[survivor], ExpansionParticipantResult::Expanded(text) if text == &expected)
        );
        assert_eq!(
            owner.cleanup().snapshot().phase(),
            ExecutorShutdownPhase::Retired
        );
        drop((owner, requirements));
        assert!(matches!(slot.retire(), Ok(true)));
        assert_eq!(slot.bytes(), 0);
        assert_eq!(host.usage().unwrap().allocated_bytes(), 0);
        assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    }
    drop((composition, runtime));
    assert!(original_runtime.upgrade().is_none());
}
