use super::*;
use half::bf16;

fn attributes(context: u64, budget: u64) -> BTreeMap<AttributeId, SemanticValue> {
    let mut a = super::super::tests::attributes(true);
    for (k, v) in [
        ("maximum_context_tokens", context),
        ("indexer_budget", budget),
    ] {
        a.insert(AttributeId::new(k).unwrap(), SemanticValue::Unsigned(v));
    }
    a
}

#[test]
fn qsa_admits_only_complete_history_within_the_indexer_budget() {
    let semantics = CausalAttentionSemantics::QsaWithinBudget;
    let shape = CausalAttentionShape::from_attributes_for(&attributes(4, 4), semantics).unwrap();
    assert!(shape.qsa && !shape.mxfp8);
    assert_eq!(semantics.projection_ports(), [1, 2, 3, 4]);
    assert_eq!(semantics.kv_port(), 7);
    assert!(CausalAttentionShape::from_attributes_for(&attributes(5, 4), semantics).is_err());
    let mut wrong = attributes(4, 4);
    wrong.insert(
        AttributeId::new("output_gate").unwrap(),
        SemanticValue::Bool(false),
    );
    assert!(CausalAttentionShape::from_attributes_for(&wrong, semantics).is_err());
}

#[test]
#[ignore = "requires an actual CUDA device"]
fn qsa_bf16_prepare_uses_unit_offset_norm_and_preserves_gate_head_stride() {
    let device = cudarc::driver::CudaContext::new(0).unwrap();
    let stream = device.default_stream();
    let module = device
        .load_module(Ptx::from_src(crate::ptx::VNEXT_CAUSAL_ATTENTION))
        .unwrap();
    let f = module.load_function("vnext_causal_prepare_bf16").unwrap();
    let shape = CausalAttentionShape::from_attributes_for(
        &attributes(8, 8),
        CausalAttentionSemantics::QsaWithinBudget,
    )
    .unwrap();
    let width = shape.head_dim as usize;
    let qheads = shape.query_heads as usize;
    let kvheads = shape.key_value_heads as usize;
    let position = 3;
    let sentinel = bf16::from_f32(-94.0);
    let sample =
        |i: usize, salt: usize| bf16::from_f32((((i * 13 + salt) % 29) as f32 - 14.0) / 11.0);
    let q = (0..2 * qheads * width)
        .map(|i| sample(i, 8))
        .collect::<Vec<_>>();
    let k = (0..kvheads * width)
        .map(|i| sample(i, 4))
        .collect::<Vec<_>>();
    let v = (0..kvheads * width)
        .map(|i| sample(i, 7))
        .collect::<Vec<_>>();
    let norms = (0..width)
        .map(|i| bf16::from_f32((i as f32 % 7.0 - 3.0) / 16.0))
        .collect::<Vec<_>>();
    let dev = |v: &[bf16]| Guarded::new(&stream, v, sentinel);
    let (qg, kg, vg, ng) = (dev(&q), dev(&k), dev(&v), dev(&norms));
    let queries = dev(&vec![sentinel; qheads * width]);
    let page = dev(&vec![sentinel; VNEXT_KV_PAGE_BYTES as usize / 2]);
    let table = Guarded::new(&stream, &[page.pointer(&stream)], 0u64);
    let controls = Guarded::new(
        &stream,
        &[1, position as i32, 1, position as i32 + 1, 0],
        -1,
    );
    launch_prepare(
        &stream,
        &f,
        qg.pointer(&stream),
        kg.pointer(&stream),
        vg.pointer(&stream),
        ng.pointer(&stream),
        ng.pointer(&stream),
        queries.pointer(&stream),
        controls.pointer(&stream),
        table.pointer(&stream),
        launch(shape, position, 1),
        shape.cuda_shape().unwrap(),
        0,
        None,
    )
    .unwrap();
    let actual_q = queries.read(&stream);
    let actual_page = page.read(&stream);
    let expected = |x: &[bf16]| {
        let rms = (x.iter().map(|v| v.to_f64().powi(2)).sum::<f64>() / width as f64
            + f64::from(shape.epsilon))
        .sqrt();
        let norm = x
            .iter()
            .zip(&norms)
            .map(|(v, w)| bf16::from_f64(v.to_f64() / rms * (1.0 + w.to_f64())).to_f64())
            .collect::<Vec<_>>();
        let mut out = norm.clone();
        let half = (shape.rope_dim / 2) as usize;
        for i in 0..half {
            let angle = position as f64
                * (shape.rope_theta as f64).powf(-2.0 * i as f64 / shape.rope_dim as f64);
            let (s, c) = angle.sin_cos();
            let (s, c) = (bf16::from_f64(s).to_f64(), bf16::from_f64(c).to_f64());
            out[i] = bf16::from_f64(norm[i] * c - norm[i + half] * s).to_f64();
            out[i + half] = bf16::from_f64(norm[i + half] * c + norm[i] * s).to_f64();
        }
        out
    };
    for head in 0..qheads {
        let e = expected(&q[head * 2 * width..head * 2 * width + width]);
        for (&a, &b) in actual_q[head * width..(head + 1) * width].iter().zip(&e) {
            assert!((a.to_f64() - b).abs() <= 0.008 * b.abs().max(1.0));
        }
    }
    let start = position * kvheads * 2 * width;
    for head in 0..kvheads {
        let e = expected(&k[head * width..(head + 1) * width]);
        for (&a, &b) in actual_page[start + head * width..start + (head + 1) * width]
            .iter()
            .zip(&e)
        {
            assert!((a.to_f64() - b).abs() <= 0.008 * b.abs().max(1.0));
        }
    }
    assert_eq!(
        actual_page[start + kvheads * width..start + 2 * kvheads * width],
        v
    );
    assert!(actual_page[..start].iter().all(|&v| v == sentinel));
}
