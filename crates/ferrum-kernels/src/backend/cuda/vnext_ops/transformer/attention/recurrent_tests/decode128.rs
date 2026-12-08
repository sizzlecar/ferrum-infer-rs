use super::*;

#[test]
#[ignore = "requires an actual CUDA device"]
fn addressed_decode128_preserves_recurrent_state_and_packed_sequence_boundaries() {
    let runtime = CudaDeviceRuntime::new(
        cuda_vnext_runtime_config(
            0,
            DeviceId::new("device.test.decode128").unwrap(),
            AttentionExecutionPolicy::default(),
        )
        .unwrap(),
    )
    .unwrap();
    let provider =
        CudaGatedDeltaRecurrentAttentionProvider::new_sigmoid_block_bf16(&runtime).unwrap();
    let stream = runtime.context().default_stream();
    let mut reference = provider.functions.clone();
    assert!(reference.delta_decode128.take().is_some());

    let batch = 4;
    let key_heads = 2;
    let value_heads = 4;
    let width = 128;
    let state_elements = value_heads * width * width;
    let buffer = |len, salt, scale| {
        let data = (0..len).map(|i| sample(i, salt, scale)).collect::<Vec<_>>();
        Guarded::new(&stream, &data, 191.0_f32)
    };
    let q = buffer(batch * key_heads * width, 1, 0.003);
    let k = buffer(batch * key_heads * width, 2, 0.007);
    let v = buffer(batch * value_heads * width, 3, 0.02);
    let g = buffer(batch * value_heads, 4, 0.01);
    let beta = buffer(batch * value_heads, 5, 0.04);
    let offsets = Guarded::new(&stream, &[0, 0, 2, 3, 4], u32::MAX);

    for mapping in GatedDeltaValueHeadMapping::ALL {
        let shape = AttentionShape {
            key_heads: key_heads as u64,
            value_heads: value_heads as u64,
            key_head_dim: width as u64,
            value_head_dim: width as u64,
            value_head_mapping: mapping,
            ..super::super::tests::test_shape()
        };
        let run = |functions| {
            // Odd strides alternate aligned and unaligned state pointers.
            let stride = state_elements + 1;
            let state = buffer(batch * stride, 6, 0.01);
            let output = buffer(batch * value_heads * width, 7, 0.1);
            let pointers = [2, 0, 3, 1]
                .into_iter()
                .flat_map(|slot| [0, state.pointer(&stream) + (slot * stride * 4) as u64])
                .collect::<Vec<_>>();
            let bindings = Guarded::new(&stream, &pointers, u64::MAX);
            launch_delta(
                &stream,
                functions,
                q.pointer(&stream),
                k.pointer(&stream),
                v.pointer(&stream),
                g.pointer(&stream),
                beta.pointer(&stream),
                bindings.pointer(&stream),
                offsets.pointer(&stream),
                output.pointer(&stream),
                batch as i32,
                batch as i32,
                shape.cuda_shape().unwrap(),
            )
            .unwrap();
            (output.read(&stream), state.read(&stream))
        };
        assert_eq!(run(&provider.functions), run(&reference));
    }
}
