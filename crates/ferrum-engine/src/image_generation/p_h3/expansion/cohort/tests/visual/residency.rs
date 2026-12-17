//! A single native weight snapshot with fresh visual inputs, KV and decode
//! frontiers at each width. Exercise the same numerical probes on CPU and CUDA.
use super::*;

pub(super) fn reserve<R: DeviceRuntime>(
    fixture: &VisualFixture,
    composition: &RuntimeComposition<R>,
    prepared: &PreparedExpansionCohort,
    slot: Option<&ResidentProgram<R>>,
) -> (HostMemoryAccount, HostMemoryScope) {
    let mut account = host();
    let requirements = fixture
        .assets
        .cohort_host_requirements(composition, prepared, &account)
        .unwrap();
    let budget = if let Some(weights) = slot.and_then(ResidentProgram::ready) {
        let hot = requirements.attached_budget();
        assert_eq!((hot.weights, hot.staging), (0, 0));
        // Enforce zero at the parent as well as at this executor's phase.
        account = HostMemoryAccount::with_allocation_alignment(
            HostMemoryLimits::new(
                hot.input + hot.output,
                HostMemoryClassLimits {
                    input_preprocess_bytes: hot.input,
                    output_bytes: hot.output,
                    weight_backing_bytes: 0,
                    transfer_staging_bytes: 0,
                },
            )
            .unwrap(),
            account.allocation_alignment(),
        )
        .unwrap();
        assert!(account
            .check_scope_capacity(&requirements.claims())
            .is_err());
        assert!(fixture
            .assets
            .can_attach(
                composition,
                ExpansionPlanRef::Cohort(prepared),
                &account,
                weights
            )
            .unwrap());
        hot
    } else {
        requirements.budget
    };
    let phase = account.reserve_scope(&budget.claims()).unwrap();
    (account, phase)
}

pub(super) async fn check<R: DeviceRuntime>(
    composition: &RuntimeComposition<R>,
    device: ferrum_types::Device,
    backing: PH3ImagePromptExpansionSourceBacking,
    observe_retired: impl Fn(u64),
) {
    let mut fixture = VisualFixture::new();
    Arc::get_mut(&mut fixture.assets)
        .unwrap()
        .configure_source_backing(backing)
        .unwrap();

    // Independent private executors are the per-step oracle. Only RoPE
    // continuation changes in SHIFTED. ZERO_VALUE suppresses one KV write.
    let mut expected = Vec::new();
    for case in [MIXED, OTHER, SHIFTED, ZERO_VALUE] {
        let (mut row, _) = replay::run(&fixture, composition, device.clone(), &[case], None).await;
        expected.push(row.pop().unwrap());
        observe_retired(0);
    }
    let [mixed, other, shifted, zero] = expected.as_slice() else {
        unreachable!()
    };
    assert_eq!((mixed[0], other[0]), (SECOND_ANSWER_ID, ANSWER_ID));
    assert_eq!(mixed[0], shifted[0]);
    assert_ne!(mixed[1..5], shifted[1..5]);
    assert_eq!(mixed[..4], zero[..4]);
    assert_ne!(mixed[5..], zero[5..]);

    let mut slot = ResidentProgram::default();
    // Publish from A before deciding the final width. Its admission, KV
    // and Host phase are gone before the first real executor is started.
    {
        let request = fixture.prepare_with_limit(MIXED, device.clone(), 12);
        let mut prepared = cohort(&fixture, vec![request]);
        let (host, phase) = reserve(&fixture, composition, &prepared, None);
        bind_varying_positions(&mut prepared.requests[0], &phase.account(), MIXED);
        let phase = fixture
            .assets
            .publish_before_prefill(composition, &prepared, phase, &mut slot, None)
            .unwrap();
        drop((prepared, phase));
        assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    }
    let evidence = slot
        .ready()
        .expect("published without an executor")
        .evidence()
        .clone();
    observe_retired(evidence.physical_bytes());
    let original = evidence;
    for (cases, oracle) in [
        (&[MIXED][..], &expected[..1]),
        (&[OTHER, SHIFTED][..], &expected[1..3]),
        (&[ZERO_VALUE][..], &expected[3..]),
    ] {
        let (rows, _) = replay::run_with_slot(
            &fixture,
            composition,
            device.clone(),
            cases,
            None,
            Some(&mut slot),
        )
        .await;
        assert_eq!(rows, oracle);
        let evidence = slot.ready().expect("published visual program").evidence();
        assert!(evidence.physical_bytes() > 0);
        assert_eq!(&original, evidence);
        observe_retired(evidence.physical_bytes());
    }
    assert!(matches!(slot.retire(), Ok(true)));
    observe_retired(0);
}

#[tokio::test]
async fn cpu_visual_resident_weights_isolate_positions_and_kv_across_widths() {
    let (composition, runtime) = composition();
    // CPU copies from staging, without direct managed static source uploads.
    check(
        &composition,
        ferrum_types::Device::CPU,
        PH3ImagePromptExpansionSourceBacking::ReusableSingleSlot,
        |bytes| assert_eq!(runtime.resident_bytes() as u64, bytes),
    )
    .await;
}
