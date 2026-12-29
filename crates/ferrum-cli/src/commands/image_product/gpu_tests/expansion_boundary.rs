//! Exclusive CUDA diagnostic. Drive real edits at completed-wave boundaries.
//! An integer append_after schedules the last sample. An array schedules
//! successive tail samples. Only the final probe may be rejected.
//! With expect_queued, expect_decode_close checks that the window was
//! still open immediately before the first decode closed it.
//! The fixture is a bench-images dataset plus an ordered list of cases.
//! Include a standalone case for a sample to check its expansion against
//! every admitted occurrence of that sample, regardless of case order.
//! The result concerns expansion only. No image latency is measured here.
use super::{required_path, source};
use crate::commands::image_product::{
    expansion_schedule::{check_step, expected_members, Case},
    factory::{PreparedAssets, PreparedBackend, PreparedPipeline},
    p_h3::PH3ImageProductConfig,
    run::read_image,
};
use anyhow::{ensure, Context, Result};
use ferrum_bench_core::images::{sha256, ImageDataset};
use ferrum_engine::image_generation::{
    continuous_trace::{ImageContinuousTraceHandle, ImageContinuousTraceLimits},
    p_h3::{PH3ImagePipeline, PH3ImagePromptExpansionCohortSelection},
    service::{
        ImageDenoisingGenerator, ImageInitializationCohortGenerator,
        ImageInitializationCohortMember, ImageInitializationCohortOutcome,
        ImageInitializationCohortRequest, ImagePreparationResources, ImageRequestRef,
    },
    ImageEditRequest, ImageGenerationRequest,
};
use ferrum_kernels::backend::cuda::vnext_runtime::CudaDeviceRuntime;
use ferrum_types::ImageRequestCorrelation;
use serde_json::{json, Value};
use std::{fs, path::Path, task::Poll, time::Duration};

type Pipeline = PH3ImagePipeline<CudaDeviceRuntime>;

fn requests(
    pipeline: &Pipeline,
    path: &Path,
    dataset: &ImageDataset,
    case: &Case,
) -> Result<Vec<ImageEditRequest>> {
    let root = path.parent().context("missing input directory")?;
    case.samples
        .iter()
        .map(|&index| {
            let sample = dataset.samples.get(index).context("missing sample")?;
            ensure!(sample.num_inference_steps.is_none());
            let mut inputs = sample
                .effective_mode(&dataset.mode)
                .references()
                .iter()
                .map(|reference| {
                    let file = fs::File::open(root.join(&reference.path))?;
                    let length = usize::try_from(file.metadata()?.len())?;
                    ensure!(length <= 32 << 20);
                    let bytes = read_image(pipeline.host_account(), file, length)?;
                    ensure!(reference.encoded_sha256.as_ref() == Some(&sha256(bytes.as_ref())));
                    Ok(bytes)
                })
                .collect::<Result<Vec<_>>>()?;
            ensure!(!inputs.is_empty(), "an edit input is required");
            Ok(ImageEditRequest {
                generation: ImageGenerationRequest {
                    prompt: sample.prompt.clone(),
                    width: sample.width,
                    height: sample.height,
                    seed: sample.seed,
                    n: 1,
                },
                image: inputs.remove(0),
                references: inputs,
            })
        })
        .collect()
}

// Only inspect an already-published trace prefix at a quiescent boundary.
// A progress notification may be for installation, admission or retirement.
fn next_wave(
    trace: &ImageContinuousTraceHandle,
    start: usize,
    members: &[uuid::Uuid],
) -> Result<u64> {
    let mut prefix = Vec::new();
    let status = trace.write_jsonl(&mut prefix)?;
    ensure!(!status.truncated && status.dropped == 0);
    let mut next = 0u64;
    let mut row_index = 0;
    let mut width = 0;
    for row in prefix[start..status.used_bytes]
        .split(|&b| b == b'\n')
        .filter(|row| !row.is_empty())
    {
        let record: Value = serde_json::from_slice(row)?;
        let event = &record["event"];
        if event["kind"] == "prompt_expansion_token_wave" {
            // A shorter request can sit out a prefill wave, even at the
            // head of the queue. Count every submitted row in the group.
            let id: uuid::Uuid = serde_json::from_value(event["request_id"].clone())?;
            ensure!(members.contains(&id) && event["outcome"] == "completed");
            if row_index == 0 {
                width = event["participants"]
                    .as_u64()
                    .context("missing wave width")?;
                ensure!(width > 0 && width <= members.len() as u64);
            }
            ensure!(
                event["wave"] == next
                    && event["participants"] == width
                    && event["input_index"] == row_index
            );
            row_index += 1;
            if row_index == width {
                row_index = 0;
                next += 1;
            }
        }
    }
    ensure!(row_index == 0, "incomplete wave at admission boundary");
    Ok(next)
}

async fn run_case(
    pipeline: &mut Pipeline,
    trace: &ImageContinuousTraceHandle,
    edits: &[ImageEditRequest],
    case: &Case,
) -> Result<Vec<uuid::Uuid>> {
    let probes = case.probes()?;
    ensure!(edits.len() == case.samples.len());
    let start = trace.status().used_bytes;
    let mut members = edits
        .iter()
        .map(|edit| {
            let correlation = ImageRequestCorrelation::new(None);
            let mut preparation = pipeline
                .prepare_image_request(ImageRequestRef::Edit(edit))
                .unwrap();
            pipeline.bind_request_correlation(&mut preparation, correlation);
            ImageInitializationCohortMember {
                request_id: correlation.request_id,
                preparation,
                resources: ImagePreparationResources::default(),
            }
        })
        .collect::<Vec<_>>();
    let ids = members
        .iter()
        .map(|member| member.request_id)
        .collect::<Vec<_>>();
    let views = edits
        .iter()
        .zip(&ids)
        .map(|(edit, &request_id)| ImageInitializationCohortRequest {
            request_id,
            request: ImageRequestRef::Edit(edit),
            cancelled: false,
        })
        .collect::<Vec<_>>();
    let initial = members.len() - probes.len();
    let mut first = members.remove(0);
    let (others, late) = members.split_at_mut(initial - 1);
    ensure!(pipeline.stage_before_cohort_selection(&mut first.preparation));
    ensure!(pipeline
        .stage_initialization_candidate(&mut first.preparation, first.resources)
        .unwrap());
    let (mut prepared, added) = pipeline.prepare_staged_cohort(&mut first, others).unwrap();
    ensure!(added == others.len(), "initial members declined");
    let mut owner = pipeline
        .begin_initialization_cohort(&mut prepared, &views[..initial])
        .unwrap();
    let mut width = initial;
    let mut next = 0;
    let mut open_before_decode = false;
    let result = std::future::poll_fn(|cx| {
        while let Some(&target) = probes.get(next) {
            let accepts = pipeline.accepts_late_member(&owner);
            let queued = case.expect_queued && next + 1 == probes.len();
            if !accepts && !queued {
                break;
            }
            let boundary = next_wave(trace, start, &ids[..width]).unwrap();
            assert!(boundary <= target, "missed the requested boundary");
            if boundary < target {
                if queued && case.expect_decode_close && boundary + 1 == target {
                    open_before_decode |= accepts;
                }
                break;
            }
            if queued && case.expect_decode_close {
                assert!(open_before_decode, "already closed before the first decode");
            }
            assert_eq!(accepts, !queued, "admission window at wave {target}");
            let candidate = &mut late[next];
            assert_eq!(candidate.request_id, ids[width]);
            let joined = pipeline
                .try_append_late_member(&mut owner, candidate)
                .unwrap();
            assert_eq!(joined, !queued, "probe {next} at wave {target}");
            if joined {
                width += 1;
            } else {
                assert_eq!(candidate.request_id, ids[width]);
            }
            next += 1;
        }
        let progress = pipeline
            .advance_initialization_cohort(&mut owner, &views[..width], cx.waker())
            .unwrap();
        if progress.finished {
            Poll::Ready(progress)
        } else {
            assert!(progress.completed.is_empty());
            if progress.made_progress {
                cx.waker().wake_by_ref();
            }
            Poll::Pending
        }
    })
    .await;
    ensure!(
        next == probes.len(),
        "attempted {next} out of {} requested probes",
        probes.len()
    );
    ensure!(result.completed.len() == width);
    ensure!(width + usize::from(case.expect_queued) == ids.len());
    for (completion, &id) in result.completed.iter().zip(&ids) {
        ensure!(
            completion.request_id == id
                && matches!(
                    completion.outcome,
                    ImageInitializationCohortOutcome::Pending(_)
                )
        );
    }
    Ok(ids[..width].to_vec())
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Expansion {
    digest: String,
    tokens_including_eos: u64,
}

fn verify_case(
    trace: &ImageContinuousTraceHandle,
    start: usize,
    ids: &[uuid::Uuid],
    case: &Case,
    selection: PH3ImagePromptExpansionCohortSelection,
    chunk: u64,
) -> Result<Vec<Expansion>> {
    use ferrum_bench_core::images::continuous_trace::{
        ImageTraceExpansionPromptCapture, ImageTracePromptExpansionObservation,
    };
    let mut prefix = Vec::new();
    let status = trace.write_jsonl(&mut prefix)?;
    ensure!(!status.truncated && status.dropped == 0);
    let mut outputs = vec![None; ids.len()];
    let mut owner = None;
    let mut frontiers = vec![0; ids.len()];
    let mut waves = vec![0u64; ids.len()];
    let mut prompts = vec![0u64; ids.len()];
    let mut calls = std::collections::BTreeMap::<u64, Vec<(usize, u64, u64, u64)>>::new();
    let separate = selection == PH3ImagePromptExpansionCohortSelection::BeforePrefillWithMultiJoin;
    // The caller removes rejected probes. A peer accepted at wave zero
    // belongs to the initial group, so neither member may skip a wave.
    let admissions = case.admissions()?;
    ensure!(admissions.len() == ids.len());
    let single_join = admissions.last().copied().filter(|&wave| {
        wave > 0
            && ((separate && ids.len() == 2)
                || matches!(
                    selection,
                    PH3ImagePromptExpansionCohortSelection::BeforePrefillWithLateJoin
                        | PH3ImagePromptExpansionCohortSelection::BeforePrefillWithShortJoin
                ))
    });
    if single_join.is_some() {
        ensure!(
            ids.len() == 2,
            "expected exactly one original and one late member"
        );
    }
    waves.copy_from_slice(&admissions);
    for row in prefix[start..status.used_bytes]
        .split(|&b| b == b'\n')
        .filter(|r| !r.is_empty())
    {
        let mut record: Value = serde_json::from_slice(row)?;
        let event = &mut record["event"];
        if event["kind"] == "prompt_expansion_token_wave" {
            let id: uuid::Uuid = serde_json::from_value(event["request_id"].take())?;
            let i = ids
                .iter()
                .position(|v| v == &id)
                .context("unexpected member")?;
            let ordinal = event["wave"].as_u64().context("invalid wave")?;
            let may_pause = (separate && (frontiers[i] > 0 || admissions[i] > 0))
                || (frontiers[i] > 0 && single_join.is_some_and(|start| waves[i] >= start));
            ensure!(
                (ordinal == waves[i] || (may_pause && ordinal > waves[i]))
                    && event["before_consumed_tokens"] == frontiers[i]
                    && event["outcome"] == "completed"
            );
            ensure!(
                event["shared_owner"]["participants"]
                    == admissions.partition_point(|&at| at <= ordinal),
                "owner extent disagrees with admissions at wave {ordinal}"
            );
            let call = calls.entry(ordinal).or_default();
            ensure!(event["input_index"] == call.len());
            let after = event["after_consumed_tokens"]
                .as_u64()
                .context("missing frontier")?;
            ensure!(after > frontiers[i]);
            call.push((
                i,
                frontiers[i],
                event["participants"].as_u64().context("width")?,
                after,
            ));
            frontiers[i] = after;
            waves[i] = ordinal.checked_add(1).context("wave overflow")?;
            let shared: uuid::Uuid = serde_json::from_value(event["shared_owner"]["id"].take())?;
            ensure!(*owner.get_or_insert(shared) == shared);
        } else if event["kind"] == "prompt_expansion_observed" {
            event.as_object_mut().unwrap().remove("kind");
            let observed: ImageTracePromptExpansionObservation =
                serde_json::from_value(event.take())?;
            let id = observed.request_id.context("no request ID")?;
            let i = ids
                .iter()
                .position(|v| v == &id)
                .context("unexpected completion")?;
            let producer = observed.vision_binding.context("no visual binding")?;
            prompts[i] = observed.prompt_tokens;
            ensure!(
                !producer.reused
                    && producer.producer_request_id == Some(id)
                    && producer.producer_job == observed.job
            );
            let shared = observed.shared_owner.context("no shared owner")?;
            ensure!(Some(shared.id) == owner && shared.participants == ids.len());
            ensure!(observed.executor_retired && observed.outcome == "expanded");
            let history = observed.token_history.context("missing token history")?;
            ensure!(
                history.protocol_eos_observed
                    && frontiers[i] + 1
                        == observed.prompt_tokens + history.output_tokens_including_eos
            );
            let ImageTraceExpansionPromptCapture::Captured { text } = observed.capture else {
                anyhow::bail!("test requires capture_effective_prompt")
            };
            let digest = sha256(text.as_bytes());
            ensure!(
                Some(text.len()) == observed.effective_prompt_utf8_bytes
                    && Some(&digest) == observed.effective_prompt_sha256.as_ref()
            );
            let expansion = Expansion {
                digest,
                tokens_including_eos: history.output_tokens_including_eos,
            };
            ensure!(
                outputs[i].replace(expansion).is_none(),
                "duplicate completion"
            );
        }
    }
    let mut decoding = false;
    let mut first_decode = None;
    let mut position = vec![0u64; ids.len()];
    for (index, (&ordinal, call)) in calls.iter().enumerate() {
        ensure!(
            ordinal == index as u64
                && call
                    .iter()
                    .all(|&(_, _, size, _)| size == call.len() as u64)
        );
        if let Some(start) = single_join {
            // A singleton can pause decoding once for its reserved peer.
            // The new prefill must start exactly at this admission boundary.
            if ordinal == start {
                decoding = false;
            }
            if ordinal >= start {
                // Only the peer may prefill, then only the leader may
                // finish its prompt. Every live decoder must then run.
                let pending = [1, 0].into_iter().find(|&i| position[i] < prompts[i]);
                let expected = (0..2)
                    .filter(|&i| pending.map_or(position[i] < frontiers[i], |member| member == i));
                ensure!(
                    call.iter().map(|&(i, ..)| i).eq(expected),
                    "unexpected single-join membership at wave {ordinal}"
                );
            }
        }
        if separate {
            let expected = expected_members(&admissions, ordinal, &position, &prompts, &frontiers);
            ensure!(
                call.iter().map(|&(i, ..)| i).eq(expected.iter().copied()),
                "expected members {expected:?} at wave {ordinal}, got {call:?}"
            );
            let prefilling = call
                .iter()
                .filter(|&&(i, before, ..)| before < prompts[i])
                .count();
            ensure!(
                prefilling == 0 || prefilling == call.len(),
                "mixed prompt and decode rows"
            );
            ensure!(!decoding || prefilling == 0, "new prefill after decode");
            decoding |= prefilling == 0;
        }
        for &(i, before, _, after) in call {
            check_step(before, after, prompts[i], chunk)
                .with_context(|| format!("wave {ordinal} member {i}"))?;
            if before >= prompts[i] {
                first_decode.get_or_insert(ordinal);
            }
            position[i] = after;
        }
    }
    if case.expect_decode_close {
        let target = case.probes()?.last().copied();
        ensure!(
            first_decode.and_then(|n| n.checked_add(1)) == target,
            "rejection at {target:?}, first decode at {first_decode:?}"
        );
    }
    outputs
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .context("missing completion")
}

// A rejected late member has no output here. A group reduced to one by
// rejection is still a probe, not an independent reference execution.
fn compare_singletons(cases: &[Case], results: &[Vec<Expansion>]) -> Result<()> {
    ensure!(cases.len() == results.len(), "missing case results");
    let mut references = std::collections::BTreeMap::new();
    for (case, outputs) in cases.iter().zip(results) {
        ensure!(
            outputs.len() + usize::from(case.expect_queued) == case.samples.len(),
            "missing admitted expansion"
        );
        if let ([sample], [output]) = (case.samples.as_slice(), outputs.as_slice()) {
            references.entry(*sample).or_insert(output);
        }
    }
    for (index, (case, outputs)) in cases.iter().zip(results).enumerate() {
        for (sample, output) in case.samples.iter().zip(outputs) {
            if let Some(&reference) = references.get(sample) {
                ensure!(
                    output == reference,
                    "case {index}, dataset sample {sample} differs from standalone expansion: {output:?} vs {reference:?}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn standalone_comparison_tracks_admitted_samples_across_positions() {
    let case = |samples, expect_queued: bool| Case {
        samples,
        append_after: expect_queued
            .then_some(crate::commands::image_product::expansion_schedule::AppendAfter::One(2)),
        expect_queued,
        expect_decode_close: false,
    };
    let cases = [
        case(vec![1, 0, 2], true),
        case(vec![0], false),
        case(vec![2], false),
    ];
    let expansion = |text: &str, tokens_including_eos| Expansion {
        digest: sha256(text.as_bytes()),
        tokens_including_eos,
    };
    let reference = expansion("red mug", 3);
    let mut results = [
        vec![expansion("blue mug", 3), reference.clone()],
        vec![reference],
        vec![expansion("green cup", 3)],
    ];
    compare_singletons(&cases, &results).unwrap();
    results[0][1] = expansion("red mug", 4);
    assert!(compare_singletons(&cases, &results).is_err());
    results[0][1] = expansion("red cup", 3);
    assert!(compare_singletons(&cases, &results).is_err());
    results[0].pop();
    assert!(compare_singletons(&cases, &results).is_err());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "exclusive CUDA, real H3 product config, digest-pinned edit dataset, cohort cases and new artifact directory"]
async fn cuda_h3_edit_join_at_observed_wave() -> Result<()> {
    use crate::commands::image_product::p_h3::PH3ImagePromptExpansionConfig;
    let config = PH3ImageProductConfig::load(&required_path("FERRUM_TEST_IMAGE_PRODUCT_CONFIG")?)?;
    let PH3ImagePromptExpansionConfig::Enabled(options) = &config.prompt_expansion else {
        anyhow::bail!("expected prompt expansion")
    };
    let selection = options.cohort_selection;
    let path = required_path("FERRUM_TEST_IMAGE_REQUESTS_JSON")?;
    let dataset: ImageDataset = serde_json::from_slice(&source::read_bounded(&path, 2 << 20)?)?;
    dataset.validate(&Default::default())?;
    let cases: Vec<Case> = serde_json::from_slice(&source::read_bounded(
        &required_path("FERRUM_TEST_IMAGE_COHORT_CASES")?,
        1 << 20,
    )?)?;
    ensure!(!cases.is_empty());
    for case in &cases {
        case.probes()?;
    }
    let dir = required_path("FERRUM_TEST_IMAGE_ARTIFACT_DIR")?;
    fs::create_dir(&dir)?;
    let assets = config.prepare_assets()?;
    let (prepared, receipt) = PreparedBackend::from_p_h3_config(&config, None)?
        .create(PreparedAssets::PH3Image(assets))?;
    let PreparedPipeline::PH3Cuda(mut pipeline) = prepared else {
        anyhow::bail!("expected CUDA image pipeline")
    };
    let host = pipeline.host_account().clone();
    let trace = pipeline.enable_continuous_trace(
        ImageContinuousTraceLimits {
            maximum_bytes: 64 << 20,
        },
        &receipt,
    )?;
    pipeline.set_prompt_expansion_diagnostics(config.prompt_expansion_diagnostics)?;
    let mut runs = Vec::new();
    let mut results = Vec::new();
    for case in &cases {
        let start = trace.status().used_bytes;
        let edits = requests(&pipeline, &path, &dataset, case)?;
        let ids = tokio::time::timeout(
            Duration::from_secs(180),
            run_case(&mut pipeline, &trace, &edits, case),
        )
        .await??;
        // A refused probe remains the caller's responsibility. Count only
        // the accepted group here. HTTP replay checks actual requeue/delivery.
        let probes = case.probes()?;
        let accepted = &probes[..probes.len() - usize::from(case.expect_queued)];
        let joined = match accepted {
            [] => Value::Null,
            [single] => json!(single),
            waves => json!(waves),
        };
        let outputs = verify_case(
            &trace,
            start,
            &ids,
            case,
            selection,
            options.prefill_chunk_tokens as u64,
        )?;
        let summary = json!({"samples":case.samples[..ids.len()], "append_after":joined,
            "probed":case.samples,"probe_wave":case.append_after,"queued":case.expect_queued,
            "decode_close_verified":case.expect_decode_close,
            "ids":ids, "prompts":outputs.iter().map(|o| &o.digest).collect::<Vec<_>>(),
            "output_tokens_including_eos":outputs.iter().map(|o| o.tokens_including_eos).collect::<Vec<_>>()});
        eprintln!("{summary}");
        runs.push(summary);
        results.push(outputs);
    }
    pipeline.shutdown().unwrap();
    drop(pipeline);
    let status = trace.write_jsonl(&mut fs::File::create_new(dir.join("trace.jsonl"))?)?;
    ensure!(status.sealed && !status.truncated && status.dropped == 0);
    drop(trace);
    ensure!(host.usage()?.committed_bytes() == 0);
    fs::write(dir.join("cases.json"), serde_json::to_vec(&runs)?)?;
    // Preserve both outputs and shutdown evidence even on a mismatch.
    compare_singletons(&cases, &results)
}
