use super::*;
use ferrum_execution::{
    component::{
        CompiledTensorComponent, ComponentInitializationConfig, ComponentWeightSource,
        TensorComponentPolicy,
    },
    TensorExecutorConfig,
};
use ferrum_kernels::backend::reference::ReferenceVNextComposition;
use ferrum_quantization::SafetensorsArchive;
use ferrum_runtime::*;
use half::f16;
use safetensors::{
    tensor::{serialize_to_file, TensorView},
    Dtype,
};

fn weight(name: &str, i: usize, cols: usize) -> f32 {
    if name == checkpoint::CLASS {
        return (i as f32 - 3.) / 8.;
    }
    if name == checkpoint::POSITION {
        return (i % 7) as f32 / 8.;
    }
    if name.contains("norm") && name.ends_with(".weight") {
        return 1.;
    }
    if name.ends_with("fc2.bias") {
        return 0.125;
    }
    if name.ends_with("bias") || i / cols != i % cols {
        return 0.;
    }
    if name.contains("q_proj") {
        0.5
    } else if name.contains("k_proj") {
        -0.25
    } else if name.contains("v_proj") {
        0.75
    } else if name.contains("out_proj") {
        1.25
    } else if name.contains("fc1") {
        -0.5
    } else if name.contains("fc2") {
        0.25
    } else {
        1.
    }
}
fn archive() -> (tempfile::TempDir, SafetensorsArchive) {
    let entries = checkpoint::inventory(TEST_ARCH)
        .into_iter()
        .map(|w| {
            let shape = w.shape.into_iter().map(|d| d as usize).collect::<Vec<_>>();
            let (dtype, bytes) = if w.name.ends_with("position_ids") {
                (
                    Dtype::I64,
                    (0..TEST_ARCH.tokens() as i64)
                        .flat_map(i64::to_le_bytes)
                        .collect::<Vec<_>>(),
                )
            } else {
                let cols = shape.iter().skip(1).product();
                (
                    Dtype::F16,
                    (0..shape.iter().product())
                        .flat_map(|i| f16::from_f32(weight(&w.name, i, cols)).to_le_bytes())
                        .collect(),
                )
            };
            (w.name, dtype, shape, bytes)
        })
        .collect::<Vec<_>>();
    let dir = tempfile::tempdir().unwrap();
    serialize_to_file(
        entries.iter().map(|(name, dtype, shape, bytes)| {
            (name, TensorView::new(*dtype, shape.clone(), bytes).unwrap())
        }),
        &None,
        &dir.path().join("clip.safetensors"),
    )
    .unwrap();
    let archive = SafetensorsArchive::open_single_file(dir.path(), "clip.safetensors").unwrap();
    (dir, archive)
}
fn norm(row: &[f64]) -> Vec<f64> {
    let mean = row.iter().sum::<f64>() / row.len() as f64;
    let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / row.len() as f64;
    row.iter()
        .map(|v| (v - mean) / (var + 0.00001).sqrt())
        .collect()
}
/// Independent scalar model for the diagonal fixture. Every head attends to
/// all tokens and the two active MLP blocks retain both residual paths.
fn expected(pixels: &[f32]) -> Vec<f64> {
    let a = TEST_ARCH;
    let h = a.hidden;
    let grid = a.image / a.patch;
    let mut x = (0..a.tokens())
        .map(|r| {
            let row = (0..h)
                .map(|c| {
                    let embedding = if r == 0 {
                        (c as f64 - 3.) / 8.
                    } else {
                        let y = (r - 1) / grid * a.patch + c / a.patch % a.patch;
                        let x = (r - 1) % grid * a.patch + c % a.patch;
                        let ch = c / (a.patch * a.patch);
                        f64::from(pixels[(ch * a.image + y) * a.image + x])
                    };
                    embedding + ((r * h + c) % 7) as f64 / 8.
                })
                .collect::<Vec<_>>();
            norm(&row)
        })
        .collect::<Vec<_>>();
    for _ in 0..a.layers - 1 {
        let n = x.iter().map(|row| norm(row)).collect::<Vec<_>>();
        let d = h / a.heads;
        for r in 0..a.tokens() {
            for head in 0..a.heads {
                let dims = head * d..(head + 1) * d;
                let scores = n
                    .iter()
                    .map(|key| {
                        (dims
                            .clone()
                            .map(|j| n[r][j] * 0.5 * key[j] * (-0.25))
                            .sum::<f64>()
                            / (d as f64).sqrt())
                        .exp()
                    })
                    .collect::<Vec<_>>();
                let total = scores.iter().sum::<f64>();
                for j in dims {
                    x[r][j] += n
                        .iter()
                        .zip(&scores)
                        .map(|(v, s)| v[j] * s / total * 0.75 * 1.25)
                        .sum::<f64>();
                }
            }
            let normalized = norm(&x[r]);
            for (v, normalized) in x[r].iter_mut().zip(normalized) {
                let fc = normalized * (-0.5);
                *v += 0.125 + 0.25 * fc * 0.5 * (1. + libm::erf(fc / std::f64::consts::SQRT_2));
            }
        }
    }
    x.into_iter().flatten().collect()
}
#[test]
fn original_f16_patch_cls_attention_mlp_and_penultimate_readback_match_scalar_model() {
    let config = ClipVisionConfig::TinyFixture;
    let (_dir, archive) = archive();
    let cp = ClipVisionCheckpoint::for_architecture(&archive, TEST_ARCH).unwrap();
    let runtime =
        ReferenceVNextComposition::create(DeviceId::new("device.clip_vision.reference").unwrap())
            .unwrap();
    let family = TypedFamilyRegistration::new(ClipVisionFamily::new().unwrap())
        .prepare_with_profile(
            &serde_json::to_value(config).unwrap(),
            &NumericalProfileId::new(ClipVisionFamily::PROFILE_ID).unwrap(),
        )
        .unwrap();
    let desc = runtime.runtime().descriptor();
    let policy = TensorComponentPolicy::new(
        desc.total_memory_bytes,
        desc.dynamic_storage_profiles.iter().copied().collect(),
    )
    .unwrap();
    let compiled = CompiledTensorComponent::compile(
        family,
        runtime.registry(),
        runtime.catalog(),
        &policy,
        runtime.weight_materializers(),
        &config.compile_options().unwrap(),
    )
    .unwrap();
    let limit = 2 << 20;
    let host = HostMemoryAccount::new(
        HostMemoryLimits::new(
            limit,
            HostMemoryClassLimits {
                input_preprocess_bytes: limit,
                output_bytes: limit,
                transfer_staging_bytes: limit,
                weight_backing_bytes: limit,
            },
        )
        .unwrap(),
    );
    let source = cp.weight_source(&host).unwrap();
    let initialization = ComponentInitializationConfig {
        run_id: RunId::new("run.clip_vision.init").unwrap(),
        request_id: RequestIdentity::new("request.clip_vision.init").unwrap(),
        transaction_id: TransactionId::new("transaction.clip_vision.init").unwrap(),
        static_policy: StaticInitializationPolicy::new(1 << 20, 256).unwrap(),
        executor: TensorExecutorConfig::default(),
    };
    let (mut session, weights) = compiled
        .initialize_shared_weights(
            runtime.runtime().clone(),
            host.clone(),
            ComponentWeightSource::Stored(&source),
            initialization,
        )
        .unwrap();
    let patch_operands = (0..3 * TEST_ARCH.image.pow(2))
        .map(|i| ((i * 7) % 23) as f32 / 4. - 2.)
        .collect::<Vec<_>>();
    // Move a quarter of the way to the next TF32 value. Correct rounding
    // recovers the original operands used by the independent scalar model.
    let pixels: Vec<_> = patch_operands
        .iter()
        .map(|&p| {
            if p == 0.0 {
                p
            } else {
                f32::from_bits(p.to_bits() + 0x800)
            }
        })
        .collect();
    let input = family::patch_input(
        TEST_ARCH,
        ClipVisionPatchPrecision::default(),
        &host,
        &pixels,
    )
    .unwrap();
    let outputs = session
        .execute(
            RunId::new("run.clip_vision.forward").unwrap(),
            RequestIdentity::new("request.clip_vision.forward").unwrap(),
            vec![input],
        )
        .unwrap();
    assert_eq!(outputs.len(), 1);
    let hidden = family::batched_output(TEST_ARCH, &outputs[0]).unwrap();
    assert_eq!(hidden.tensor().dimensions(), [1, 5, 8]);
    assert_eq!(
        hidden.bytes().bytes().as_ptr(),
        outputs[0].bytes().bytes().as_ptr()
    );
    for (i, (raw, expected)) in hidden
        .bytes()
        .bytes()
        .chunks_exact(4)
        .zip(expected(&patch_operands))
        .enumerate()
    {
        let actual = f32::from_le_bytes(raw.try_into().unwrap()) as f64;
        assert!(
            (actual - expected).abs() < 2e-5,
            "cell {i}: actual {actual}, expected {expected}"
        );
    }
    assert!(matches!(
        session
            .close()
            .unwrap_or_else(|e| panic!("close: {:?}", e.failure())),
        PlanRuntimeCloseOutcome::Closed(_)
    ));
    drop((outputs, hidden, weights));
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}
