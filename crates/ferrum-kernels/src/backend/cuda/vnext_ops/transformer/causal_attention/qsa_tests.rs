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
fn portable_qsa_batches_single_token_decode_at_the_qualified_head_width() {
    let mut attrs = attributes(4096, 4096);
    for (name, value) in [
        ("head_dim", 256),
        ("query_features", 4096),
        ("query_projection_features", 8192),
        ("kv_features", 512),
    ] {
        attrs.insert(
            AttributeId::new(name).unwrap(),
            SemanticValue::Unsigned(value),
        );
    }
    let shape = CausalAttentionShape::from_attributes_for(
        &attrs,
        CausalAttentionSemantics::QsaWithinBudget,
    )
    .unwrap();
    let path = |active, prefix| {
        CausalAttentionKernelPath::select(AttentionExecutionPolicy::Portable, shape, active, prefix)
            .unwrap()
    };
    assert_eq!(path(1, 137), CausalAttentionKernelPath::QsaDecode256);
    assert_eq!(path(1, 2048), CausalAttentionKernelPath::QsaDecode256);
    assert_ne!(path(1, 2049), CausalAttentionKernelPath::QsaDecode256);
    assert_ne!(path(2, 137), CausalAttentionKernelPath::QsaDecode256);
    // A changing logical frontier uses the same captured address and decode
    // envelope. Single-token prompt initialization and partial chunks stay eager.
    for end in [15, 17, 2048] {
        assert!(single_mrope_decode(path(1, end), end - 1..end, end));
    }
    assert!(!single_mrope_decode(path(1, 1), 0..1, 1));
    assert!(!single_mrope_decode(path(1, 17), 16..17, 40));
    assert!(!single_mrope_decode(path(2, 17), 15..17, 17));
    assert!(!single_mrope_decode(path(1, 2049), 2048..2049, 2049));
    let captured_path = path(1, 15);
    let topology = CausalAttentionReplayTopology::new(shape, captured_path, 15).unwrap();
    assert!(topology.is_partition_stable());
    assert_eq!(topology.envelope().sequence_capacity_tokens, 2048);
    let captured = ResidentCausalReplayTopology::CapturedRow {
        path: captured_path,
        topology,
    };
    let accepts = |prefix| {
        captured
            .accepts(AttentionExecutionPolicy::Portable, shape, 1, prefix)
            .unwrap()
    };
    assert!(accepts(17));
    assert!(accepts(2048));
    assert!(!accepts(2049));
    assert_eq!(
        physical_dispatch_count([path(1, 32), path(1, 137)], true, false, true, None),
        9
    );
}

#[test]
fn indexed_qsa_dispatches_the_mask_reader_for_prefill_and_decode() {
    let mut attrs = attributes(4096, 2048);
    for (name, value) in [("indexer_compress_ratio", 4), ("indexer_mask_words", 32)] {
        attrs.insert(
            AttributeId::new(name).unwrap(),
            SemanticValue::Unsigned(value),
        );
    }
    let shape =
        CausalAttentionShape::from_attributes_for(&attrs, CausalAttentionSemantics::QsaIndexed)
            .unwrap();
    for active in [1, 12] {
        assert_eq!(
            CausalAttentionKernelPath::select(
                AttentionExecutionPolicy::Portable,
                shape,
                active,
                2500
            )
            .unwrap(),
            CausalAttentionKernelPath::VllmAddressedFallback
        );
    }
}

#[test]
#[ignore = "requires an actual CUDA device"]
fn qsa_bf16_prepare_uses_unit_offset_norm_and_preserves_gate_head_stride() {
    check_qsa_prepare(None);
}

#[test]
#[ignore = "requires an actual CUDA device"]
fn qsa_mrope_uses_time_height_width_for_qk_and_absolute_positions_for_kv() {
    check_qsa_prepare(Some([8, -2, 4]));
}

fn check_qsa_prepare(axis_offsets: Option<[i32; 3]>) {
    let device = cudarc::driver::CudaContext::new(0).unwrap();
    let stream = device.default_stream();
    let module = device
        .load_module(Ptx::from_src(crate::ptx::VNEXT_CAUSAL_ATTENTION))
        .unwrap();
    let symbol = if axis_offsets.is_some() {
        "vnext_causal_prepare_mrope_bf16"
    } else {
        "vnext_causal_prepare_bf16"
    };
    let f = module.load_function(symbol).unwrap();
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
    let offsets = Guarded::new(&stream, &axis_offsets.unwrap_or_default(), i32::MIN);
    launch_prepare_with_rope(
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
        axis_offsets.map(|_| RotarySource::ThreeAxis {
            offsets: offsets.pointer(&stream),
            height: 2,
            width: 1,
        }),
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
            // Hugging Face replaces frequency indices 1, 4 for H and 2 for W.
            let axis = match i {
                1 | 4 => 1,
                2 => 2,
                _ => 0,
            };
            let rotary_position = position as i32 + axis_offsets.unwrap_or_default()[axis];
            let angle = f64::from(rotary_position)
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

/// Two adjacent query positions use different group selections. Uniform logits
/// make the exact expected value the mean of the visible value rows.
#[test]
#[ignore = "requires an actual CUDA device"]
fn indexed_qsa_skips_unselected_keys_and_keeps_the_incomplete_tail() {
    let runtime = runtime();
    let provider = CudaCausalPagedAttentionProvider::new_qsa_indexed_bf16(&runtime).unwrap();
    let stream = runtime.context().default_stream();
    let mut attrs = attributes(16, 4);
    for (key, value) in [("indexer_compress_ratio", 4), ("indexer_mask_words", 1)] {
        attrs.insert(
            AttributeId::new(key).unwrap(),
            SemanticValue::Unsigned(value),
        );
    }
    let shape =
        CausalAttentionShape::from_attributes_for(&attrs, CausalAttentionSemantics::QsaIndexed)
            .unwrap();
    let tokens = 2;
    let start = 8;
    let qwidth = shape.query_features as usize;
    let kvwidth = shape.kv_features as usize;
    let queries = Guarded::new(
        &stream,
        &vec![bf16::ZERO; tokens * qwidth],
        bf16::from_f32(-91.0),
    );
    let mut kv = vec![bf16::ZERO; VNEXT_KV_PAGE_BYTES as usize / 2];
    for position in 0..start + tokens {
        let offset = (position * 2 + 1) * kvwidth;
        kv[offset..offset + kvwidth].fill(bf16::from_f32(position as f32));
    }
    let page = Guarded::new(&stream, &kv, bf16::from_f32(-91.0));
    let pages = Guarded::new(&stream, &[page.pointer(&stream)], 0u64);
    let control = Guarded::new(
        &stream,
        &[
            1,
            start as i32,
            tokens as i32,
            (start + tokens) as i32,
            0,
            0,
        ],
        0,
    );
    let mask = Guarded::new(&stream, &[1u32, 2u32], 0);
    let output = Guarded::new(
        &stream,
        &vec![bf16::NAN; tokens * qwidth],
        bf16::from_f32(-91.0),
    );
    launch_attention_scan(
        &stream,
        &provider.functions,
        queries.pointer(&stream),
        queries.pointer(&stream),
        control.pointer(&stream),
        pages.pointer(&stream),
        output.pointer(&stream),
        launch(shape, start, tokens),
        shape.cuda_shape().unwrap(),
        0,
        None,
        Some((mask.pointer(&stream), shape.group_mask.unwrap())),
    )
    .unwrap();
    // At position 8 keys 0..3,8 are visible; at 9 they are 4..7,8,9.
    for (row, expected) in output
        .read(&stream)
        .chunks_exact(qwidth)
        .zip([14. / 5., 39. / 6.])
    {
        assert!(row.iter().all(|&v| v == bf16::from_f32(expected)));
    }
}
