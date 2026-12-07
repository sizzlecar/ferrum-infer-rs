use super::*;

#[test]
#[ignore = "requires a Blackwell CUDA device"]
fn addressed_chunked_scan_matches_recurrence_for_ragged_sequences() {
    let runtime = CudaDeviceRuntime::new(
        cuda_vnext_runtime_config(
            0,
            DeviceId::new("device.test.chunked_gdn").unwrap(),
            AttentionExecutionPolicy::default(),
        )
        .unwrap(),
    )
    .unwrap();
    let provider =
        CudaGatedDeltaRecurrentAttentionProvider::new_sigmoid_block_bf16(&runtime).unwrap();
    let chunked = provider
        .functions
        .chunked_scan
        .as_ref()
        .expect("Blackwell chunk kernels");
    let stream = runtime.context().default_stream();
    let lengths = [37, 337];
    let tokens = lengths.iter().sum::<usize>();
    let shape = AttentionShape {
        key_heads: 1,
        value_heads: 8,
        key_head_dim: 128,
        value_head_dim: 128,
        qkv_features: 1280,
        value_features: 1024,
        qkvz_features: 2304,
        ba_features: 16,
        qkvzba_features: 2320,
        ..super::super::tests::test_shape()
    };
    let width = 128;
    let heads = shape.value_heads as usize;
    let features = heads * width;
    let data = |count, salt, scale| {
        (0..count)
            .map(|i| sample(i, salt, scale))
            .collect::<Vec<_>>()
    };
    let q = Guarded::new(&stream, &data(tokens * width, 1, 0.004), 81.0);
    let k = Guarded::new(&stream, &data(tokens * width, 2, 0.004), 82.0);
    let v = Guarded::new(&stream, &data(tokens * features, 3, 0.021), 83.0);
    let g = Guarded::new(&stream, &vec![-0.013; tokens * heads], 84.0);
    let beta = Guarded::new(&stream, &vec![0.73; tokens * heads], 85.0);
    let borders = Guarded::new(&stream, &[0, lengths[0] as u32, tokens as u32], 99);
    let workspace = Guarded::new(
        &stream,
        &vec![0u16; tokens * shape.qkvzba_features as usize],
        611u16,
    );
    let mut versions = Vec::new();
    for is_chunked in [false, true] {
        let output = Guarded::new(&stream, &vec![0f32; tokens * features], 86.0);
        let states =
            [11, 17].map(|salt| Guarded::new(&stream, &data(width * features, salt, 0.003), 87.0));
        let bindings = Guarded::new(
            &stream,
            &[0, states[1].pointer(&stream), 0, states[0].pointer(&stream)],
            119u64,
        );
        let cuda = shape.cuda_shape().unwrap();
        if is_chunked {
            chunked
                .launch(
                    &stream,
                    q.pointer(&stream),
                    k.pointer(&stream),
                    v.pointer(&stream),
                    g.pointer(&stream),
                    beta.pointer(&stream),
                    bindings.pointer(&stream),
                    borders.pointer(&stream),
                    output.pointer(&stream),
                    workspace.pointer(&stream),
                    shape.qkvzba_features,
                    2,
                    lengths[1] as u64,
                    true,
                    cuda,
                )
                .unwrap();
        } else {
            launch_delta(
                &stream,
                &provider.functions,
                q.pointer(&stream),
                k.pointer(&stream),
                v.pointer(&stream),
                g.pointer(&stream),
                beta.pointer(&stream),
                bindings.pointer(&stream),
                borders.pointer(&stream),
                output.pointer(&stream),
                2,
                tokens as i32,
                cuda,
            )
            .unwrap();
        }
        let mut values = output.read(&stream);
        for state in states {
            values.extend(state.read(&stream));
        }
        versions.push(values);
        bindings.assert_unchanged(&stream);
    }
    // The short sequence used the very same FP32 warp kernel.
    assert_eq!(
        versions[0][..lengths[0] * features],
        versions[1][..lengths[0] * features]
    );
    let short_state = tokens * features + width * features;
    assert_eq!(versions[0][short_state..], versions[1][short_state..]);
    borders.assert_unchanged(&stream);
    workspace.read(&stream); // Checks both guards around the borrowed QKVZBA storage.
    let reference = versions[0]
        .iter()
        .map(|&n| f64::from(n))
        .collect::<Vec<_>>();
    assert_close(
        &versions[1],
        &reference,
        "chunked outputs and terminal state",
    );
}
