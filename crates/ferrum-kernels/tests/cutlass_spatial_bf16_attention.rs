//! Exercise the locked native NCHW boundary across samples and partial Q/K tiles.
#![cfg(feature = "cuda-cutlass-spatial-bf16-attention")]

use cudarc::driver::{CudaContext, DevicePtr, DevicePtrMut};
use ferrum_native_ops::cutlass_spatial_bf16::{Bindings, Info, Request, Span, OPERATOR};
use half::bf16;
use std::ffi::{c_int, c_void};

unsafe extern "C" {
    fn ferrum_cutlass_spatial_bf16_prepare_v1(request: &Request, info: &mut Info) -> c_int;
    fn ferrum_cutlass_spatial_bf16_run_v1(
        request: &Request,
        bindings: &Bindings,
        stream: *mut c_void,
    ) -> c_int;
}

#[test]
#[ignore = "requires the locked SM120 CUDA spatial attention artifact"]
fn nchw_batches_preserve_channels_and_cover_partial_query_and_key_tiles() {
    assert!(
        ferrum_kernels::native_ops::compiled_native_operator_artifacts()
            .iter()
            .any(|artifact| artifact.operator == OPERATOR)
    );
    let (batches, channels, tokens) = (2, 384, 137);
    let n = tokens * channels;
    let r = Request::new(batches as u64, tokens as u64, channels as u64, 1.).unwrap();
    let mut qkv = vec![0u16; batches * 3 * n];
    let mut expected = vec![0u16; batches * n];
    for batch in 0..batches {
        let start = batch * 3 * n;
        for token in 0..tokens {
            let sign = if token % 2 == 0 { 1. } else { -1. };
            qkv[start + token] = bf16::from_f32(sign).to_bits();
        }
        qkv[start + n] = bf16::from_f32(128.).to_bits();
        qkv[start + n + tokens - 1] = bf16::from_f32(-128.).to_bits();
        for channel in 0..channels {
            let first = (channel % 47 + batch * 49 + 1) as f32;
            let last = -first;
            let offset = start + 2 * n + channel * tokens;
            qkv[offset] = bf16::from_f32(first).to_bits();
            qkv[offset + tokens - 1] = bf16::from_f32(last).to_bits();
            for token in 0..tokens {
                let value = if token % 2 == 0 { first } else { last };
                expected[batch * n + channel * tokens + token] = bf16::from_f32(value).to_bits();
            }
        }
    }
    let context = CudaContext::new(0).unwrap();
    let stream = context.new_stream().unwrap();
    let input = stream.clone_htod(&qkv).unwrap();
    let mut output = stream.alloc_zeros::<u16>(expected.len()).unwrap();
    let mut workspace = stream
        .alloc_zeros::<u8>(r.workspace_bytes() as usize)
        .unwrap();
    let mut info = Info::default();
    assert_eq!(
        unsafe { ferrum_cutlass_spatial_bf16_prepare_v1(&r, &mut info) },
        0
    );
    assert_eq!(info.workspace_bytes, r.workspace_bytes());
    {
        let (input_ptr, _input_guard) = input.device_ptr(&stream);
        let (out_ptr, _out_guard) = output.device_ptr_mut(&stream);
        let (scratch_ptr, _scratch_guard) = workspace.device_ptr_mut(&stream);
        let mut bindings = Bindings {
            qkv: Span {
                address: input_ptr,
                bytes: (qkv.len() * 2) as u64,
            },
            output: Span {
                address: out_ptr,
                bytes: (expected.len() * 2) as u64,
            },
            workspace: Span {
                address: scratch_ptr,
                bytes: r.workspace_bytes() - 1,
            },
        };
        let stream_ptr = stream.cu_stream().cast();
        assert_ne!(
            unsafe { ferrum_cutlass_spatial_bf16_run_v1(&r, &bindings, stream_ptr) },
            0
        );
        bindings.workspace.bytes = info.workspace_bytes;
        assert_eq!(
            unsafe { ferrum_cutlass_spatial_bf16_run_v1(&r, &bindings, stream_ptr) },
            0
        );
    }
    let actual = stream.clone_dtoh(&output).unwrap();
    for (i, (value, expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(*value, expected, "NCHW offset {i}");
    }
}
