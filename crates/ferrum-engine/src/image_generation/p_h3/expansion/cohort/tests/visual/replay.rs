//! Current visual inputs and KV through repeated typed decode work. The real
//! EOS suite remains separate: teacher forcing makes enough live work for a
//! capture and subsequent hit without weakening its EOS assertions.
use super::*;
use ferrum_execution::{
    model_executor::{
        ExecutorPrefillAdmission, ExecutorSamplingOutput, LogitsReturnPolicy, PrefillChunk,
    },
    token_execution::*,
};

#[derive(Debug, Clone, Copy)]
struct ReplayCounts {
    waves: u64,
    bindings: u64,
}

impl ReplayCounts {
    fn from_metrics(metrics: &serde_json::Value) -> Self {
        let counters = &metrics["counters"]["reusable_execution"];
        Self {
            waves: counters["direct_waves"].as_u64().unwrap(),
            bindings: counters["direct_binding_nodes"].as_u64().unwrap(),
        }
    }

    fn assert_attention_hit_since(self, start: Self) {
        // Only the fixture's GDN and explicit attention bind mutable state.
        // GDN alone can contribute at most one binding per direct wave.
        let waves = self.waves.checked_sub(start.waves).unwrap();
        let bindings = self.bindings.checked_sub(start.bindings).unwrap();
        assert!(
            waves > 0 && bindings > waves,
            "missing explicit attention replay between {start:?} and {self:?}"
        );
    }
}

pub(super) async fn run<R: DeviceRuntime>(
    fixture: &VisualFixture,
    composition: &RuntimeComposition<R>,
    device: ferrum_types::Device,
    cases: &[VisualCase],
    cancel_after_four: Option<usize>,
) -> (Vec<Vec<u32>>, serde_json::Value) {
    run_with_slot(fixture, composition, device, cases, cancel_after_four, None).await
}

pub(super) async fn run_with_slot<R: DeviceRuntime>(
    fixture: &VisualFixture,
    composition: &RuntimeComposition<R>,
    device: ferrum_types::Device,
    cases: &[VisualCase],
    cancel_after_four: Option<usize>,
    slot: Option<&mut ResidentProgram<R>>,
) -> (Vec<Vec<u32>>, serde_json::Value) {
    let mut prepared = cohort(
        fixture,
        cases
            .iter()
            .map(|&case| {
                let mut request = fixture.prepare_with_limit(case, device.clone(), 12);
                // Prefill each prompt in full before the shared decode.
                request.prefill_chunk_tokens = request.tokens.len();
                request.engine.batching.max_num_batched_tokens = request.tokens.len();
                request
            })
            .collect(),
    );
    let (host, phase) = residency::reserve(fixture, composition, &prepared, slot.as_deref());
    for (request, &case) in prepared.requests.iter_mut().zip(cases) {
        bind_varying_positions(request, &phase.account(), case);
    }
    let owner = fixture
        .assets
        .initialize_owned_with_engine(
            composition,
            &prepared.requests[0],
            &prepared.engine,
            phase,
            slot,
        )
        .unwrap();
    let scope = owner.scope().unwrap();
    assert!(scope.status().is_ready);
    let mut frontiers = Vec::new();
    for request in &prepared.requests {
        let id = RequestId::new();
        let frontier = tokio::time::timeout(std::time::Duration::from_secs(10), async {
            loop {
                let context = ExecutorPrefillAdmission::for_product_request(
                    &id, &request.tokens, request.tokens.len() + 12, request.tokens.len(), 0,
                ).unwrap();
                match scope.admit_tokens_with_inputs(
                    ExecutionAdmission { context, adapter: None },
                    Arc::clone(request.causal_inputs.as_ref().unwrap()),
                ).await.unwrap() {
                    TokenAdmissionOutcome::Admitted(frontier) => break frontier,
                    TokenAdmissionOutcome::MaintenanceDeferred(_) => {
                        assert!(matches!(scope.maintain_prefill_backing(&id).unwrap(),
                            ferrum_execution::model_executor::ExecutorPrefillMaintenanceOutcome::Maintained { .. }
                            | ferrum_execution::model_executor::ExecutorPrefillMaintenanceOutcome::RetryAdmission { .. }));
                    }
                    other => panic!("visual admission failed: {other:?}"),
                }
            }
        }).await.expect("original visual admission must complete");
        frontiers.push(Some(frontier));
    }
    let policy = LogitsReturnPolicy::GreedyArgmax {
        token_mask: None,
        repetition_penalty: None,
    };
    let mut tokens = vec![Vec::new(); cases.len()];
    let mut interval = None;
    // Only the last wave before cancellation can write a nonzero projected
    // value. All subsequent inputs match the zero-value control exactly.
    let decode_tokens = [0, 1, 2, WRITE_VALUE, 0, 1, 2, 3, 0];
    // The tiny model's canonical token axis can be shorter than three
    // complete prompts. Bound each prefill wave and keep every row live
    // until the first joint decode.
    let longest = prepared
        .requests
        .iter()
        .map(|r| r.tokens.len())
        .max()
        .unwrap();
    let prefill_width = prepared.engine.runtime.max_model_len.unwrap() / longest;
    let prefill_waves = cases.len().div_ceil(prefill_width);
    for wave in 0..prefill_waves + decode_tokens.len() {
        let step = (wave + 1).saturating_sub(prefill_waves);
        if step == 1 && prepared.engine.backend.enable_reusable_execution && cases.len() > 1 {
            interval = Some(ReplayCounts::from_metrics(
                &scope.cache_metrics_snapshot().unwrap(),
            ));
        }
        if step == 5 {
            if let Some(index) = cancel_after_four {
                if let Some(start) = interval.take() {
                    let before =
                        ReplayCounts::from_metrics(&scope.cache_metrics_snapshot().unwrap());
                    before.assert_attention_hit_since(start);
                    // A lone survivor deliberately remains eager in this provider.
                    interval = (cases.len() > 2).then_some(before);
                }
                let frontier = frontiers[index].take().unwrap();
                assert!(matches!(
                    scope
                        .cancel_tokens(frontier.sequence())
                        .unwrap()
                        .disposition,
                    ExecutionCloseDisposition::Ended(_)
                ));
            }
        }
        let live: Vec<_> = frontiers
            .iter()
            .enumerate()
            .filter(|(i, _)| step != 0 || *i / prefill_width == wave)
            .filter_map(|(i, f)| f.as_ref().map(|f| (i, f)))
            .collect();
        let work: Vec<_> = live
            .iter()
            .map(|&(index, frontier)| {
                let prompt = prepared.requests[index].tokens.len();
                let work = if step == 0 {
                    TokenWork::Prefill(PrefillChunk::new(0, prompt, prompt).unwrap())
                } else {
                    let token = match decode_tokens[step - 1] {
                        WRITE_VALUE if !cases[index].write_value => 3,
                        token => token,
                    };
                    TokenWork::Decode {
                        token: TokenId::new(token),
                        position: prompt + step - 1,
                    }
                };
                ExecutionWork::new(frontier, work, &policy).unwrap()
            })
            .collect();
        let outcome = scope.execute_tokens(&work).await.unwrap();
        let ExecutionBatchOutcome::Completed(batch) = outcome else {
            panic!(
                "visual replay failed at step {step} with {} live rows: {outcome:?}",
                live.len()
            )
        };
        let completions = batch.into_completions();
        assert_eq!(completions.len(), live.len());
        let indices: Vec<_> = live.iter().map(|&(i, _)| i).collect();
        drop(work);
        drop(live);
        for (index, completed) in indices.into_iter().zip(completions) {
            let ExecutionProduct::Sampling(ExecutorSamplingOutput::GreedyToken(token)) =
                completed.product()
            else {
                panic!("original managed greedy readback required")
            };
            tokens[index].push(token.get());
            frontiers[index] = Some(completed.next_frontier().clone());
        }
    }
    let metrics = scope.cache_metrics_snapshot().unwrap();
    if let Some(start) = interval {
        ReplayCounts::from_metrics(&metrics).assert_attention_hit_since(start);
    }
    for frontier in frontiers.into_iter().flatten() {
        assert!(matches!(
            scope
                .cancel_tokens(frontier.sequence())
                .unwrap()
                .disposition,
            ExecutionCloseDisposition::Ended(_)
        ));
    }
    drop(scope);
    owner.begin_shutdown().wait().await.result().unwrap();
    drop(prepared);
    assert_eq!(host.usage().unwrap().allocated_bytes(), 0);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    (tokens, metrics)
}

pub(super) async fn probe_tables_and_history<R: DeviceRuntime>(
    fixture: &VisualFixture,
    composition: &RuntimeComposition<R>,
    device: ferrum_types::Device,
) -> Vec<Vec<u32>> {
    let rows = [MIXED, OTHER, SHIFTED];
    let (all, _) = run(fixture, composition, device.clone(), &rows, None).await;
    let (survivors, _) = run(fixture, composition, device.clone(), &rows, Some(1)).await;
    // The final row changes packed index as its middle peer leaves.
    assert_eq!(survivors[0], all[0]);
    assert_eq!(survivors[1], all[1][..5]);
    assert_eq!(survivors[2], all[2]);
    // Change only row 2's decode tables, at identical request and wave order.
    let (same_phase, _) = run(
        fixture,
        composition,
        device.clone(),
        &[MIXED, OTHER, MIXED],
        Some(1),
    )
    .await;
    assert_eq!(same_phase[..2], survivors[..2]);
    assert_eq!(same_phase[0], same_phase[2]);
    assert_eq!(same_phase[2][0], survivors[2][0]);
    assert_ne!(same_phase[2][1..5], survivors[2][1..5]);
    assert_ne!(same_phase[2][5..], survivors[2][5..]);
    let (control, _) = run(
        fixture,
        composition,
        device,
        &[ZERO_VALUE, OTHER, SHIFTED],
        Some(1),
    )
    .await;
    assert_eq!(control[0][..4], survivors[0][..4]);
    assert_ne!(
        control[0][5..],
        survivors[0][5..],
        "a previous decode KV must affect the survivor"
    );
    assert_eq!(control[1..], survivors[1..]);
    all.into_iter().chain(control).chain(same_phase).collect()
}

#[test]
fn visual_decode_replay_preparation_keeps_original_inputs_and_precision() {
    let eager = VisualFixture::new();
    let replay = VisualFixture::new().with_decode_replay();
    let a = eager.prepare(MIXED);
    let b = replay.prepare(MIXED);
    assert!(!a.engine.backend.enable_reusable_execution);
    assert!(b.engine.backend.enable_reusable_execution);
    assert_eq!(a.tokens, b.tokens);
    assert_eq!(a.generation.eos_token_id, b.generation.eos_token_id);
    assert_eq!(a.engine.numerical_execution, b.engine.numerical_execution);
    assert_eq!(
        a.visual.as_ref().unwrap().schema(),
        b.visual.as_ref().unwrap().schema()
    );
}

#[tokio::test]
async fn visual_multi_decode_retains_original_inputs_and_survivor_after_cancellation() {
    let fixture = VisualFixture::new();
    let (composition, runtime) = super::composition();
    probe_tables_and_history(&fixture, &composition, ferrum_types::Device::CPU).await;
    let pair = run(
        &fixture,
        &composition,
        ferrum_types::Device::CPU,
        &[MIXED, OTHER],
        None,
    )
    .await
    .0;
    let reverse = run(
        &fixture,
        &composition,
        ferrum_types::Device::CPU,
        &[OTHER, MIXED],
        None,
    )
    .await
    .0;
    assert_eq!(pair, [reverse[1].clone(), reverse[0].clone()]);
    assert_ne!(
        pair[0], pair[1],
        "different visual inputs must affect actual greedy outputs"
    );
    for index in 0..2 {
        let cancelled = run(
            &fixture,
            &composition,
            ferrum_types::Device::CPU,
            &[MIXED, OTHER],
            Some(index),
        )
        .await
        .0;
        assert_eq!(cancelled[index], pair[index][..5]);
        assert_eq!(cancelled[1 - index], pair[1 - index]);
    }
    assert_eq!(runtime.resident_bytes(), 0);
}
