//! Compare identical Q/K/V values with and without KV rows split across pages.
//! Drive the native ABI directly so a short physical page exercises scalar
//! addressing without changing the reduction order or the production page size.
use super::*;

const PAGE: usize = VNEXT_KV_PAGE_BYTES as usize / 2;
const WIDTH: usize = 256;
const KV_HEADS: usize = 4;
const QUERY_HEADS: usize = 16;
const KV_ROW: usize = 2 * KV_HEADS * WIDTH;

fn decode_bits<T: AttentionScalar>(
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
    lengths: &[usize],
    gate: bool,
    window: i32,
    addressed: bool,
    page_elements: usize,
) -> Vec<u32> {
    let longest = *lengths.iter().max().unwrap();
    let layout = tests::goal_shape(
        QUERY_HEADS as u64,
        KV_HEADS as u64,
        WIDTH as u64,
        longest as u64,
    );
    let stride = BINDING_CONTROL_BYTES as usize + (longest * KV_ROW).div_ceil(page_elements) * 8;
    let mut binding = vec![0_u8; stride * lengths.len()];
    let mut pages = Vec::new();
    for (row, (&len, slot)) in lengths
        .iter()
        .zip(binding.chunks_exact_mut(stride))
        .enumerate()
    {
        let count = (len * KV_ROW).div_ceil(page_elements);
        let words = [count as i32, len as i32 - 1, 1, len as i32, row as i32, 0];
        for (bytes, word) in slot.chunks_exact_mut(4).zip(words) {
            bytes.copy_from_slice(&word.to_le_bytes());
        }
        // Four 256-wide KV heads fill one 64 KiB block every 16 tokens.
        let mut values = vec![T::from_f32(-73.0); count * page_elements];
        for i in 0..len * KV_ROW {
            let index = if addressed {
                addressed_index(
                    layout,
                    i / KV_ROW,
                    i % KV_ROW >= KV_ROW / 2,
                    (i / WIDTH) % KV_HEADS,
                    i % WIDTH,
                )
            } else {
                i
            };
            values[index] = sample_scalar(i, row + 11);
        }
        for (index, page) in values.chunks_exact(page_elements).enumerate().rev() {
            let page = Guarded::new(stream, page, T::from_f32(71.0));
            let start = BINDING_CONTROL_BYTES as usize + index * 8;
            slot[start..start + 8].copy_from_slice(&page.pointer(stream).to_le_bytes());
            pages.push(page);
        }
    }
    let binding = Guarded::new(stream, &binding, 0xBA_u8);
    let width = QUERY_HEADS * WIDTH;
    let stride_q = width * if gate { 2 } else { 1 };
    let input = |n, salt| {
        let data = (0..n)
            .map(|i| sample_scalar::<T>(i, salt))
            .collect::<Vec<_>>();
        Guarded::new(stream, &data, T::from_f32(73.0))
    };
    let query = input(lengths.len() * width, 3);
    let raw = input(lengths.len() * stride_q, 5);
    let output = Guarded::new(
        stream,
        &vec![T::NAN; lengths.len() * width],
        T::from_f32(75.0),
    );
    let pointers = [
        query.pointer(stream),
        raw.pointer(stream),
        binding.pointer(stream),
        binding.pointer(stream) + BINDING_CONTROL_BYTES,
        output.pointer(stream),
    ];
    let dimensions = [
        page_elements as i32,
        i32::from(addressed),
        QUERY_HEADS as i32,
        KV_HEADS as i32,
        WIDTH as i32,
        stride_q as i32,
        i32::from(gate),
    ];
    let slot_bytes = if lengths.len() == 1 { 0 } else { stride as u64 };
    let mut args = stream.launch_builder(kernel);
    for pointer in &pointers {
        args.arg(pointer);
    }
    for dimension in &dimensions {
        args.arg(dimension);
    }
    args.arg(&layout.attention_scale)
        .arg(&window)
        .arg(&slot_bytes);
    // All allocations remain alive through the synchronized output read.
    unsafe {
        args.launch(LaunchConfig {
            grid_dim: (1, QUERY_HEADS as u32, lengths.len() as u32),
            block_dim: (16 * WARP_THREADS, 1, 1),
            shared_mem_bytes: 16 * (WIDTH as u32 + 2) * 4,
        })
    }
    .unwrap();
    let result = output.read(stream);
    assert!(result.iter().all(|x| x.to_f32().is_finite()));
    query.assert_unchanged(stream);
    raw.assert_unchanged(stream);
    binding.assert_unchanged(stream);
    for page in pages {
        page.assert_unchanged(stream);
    }
    // Both 16-bit types widen exactly, preserving the sign of zero.
    result.into_iter().map(|x| x.to_f32().to_bits()).collect()
}

fn check_pages<T: AttentionScalar>(stream: &Arc<CudaStream>, kernel: &CudaFunction) {
    for (lengths, gate, window) in [
        (&[1002][..], false, 0),
        (&[255, 256, 257, 1025][..], false, 0),
        (&[256, 1025][..], true, 259),
    ] {
        let scan = |addressed, elements| {
            decode_bits::<T>(stream, kernel, lengths, gate, window, addressed, elements)
        };
        let expected = scan(false, PAGE - 7);
        for addressed in [false, true] {
            let actual = scan(addressed, PAGE);
            for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(
                    a,
                    b,
                    "BF16={} addressed={addressed} lengths={lengths:?} index={i}",
                    T::BF16
                );
            }
        }
    }
}

#[test]
#[ignore = "requires an actual CUDA device"]
fn causal_decode_page_layouts_match_bitwise_on_cuda() {
    let device = cudarc::driver::CudaContext::new(0).unwrap();
    let stream = device.default_stream();
    let module = device
        .load_module(Ptx::from_src(crate::ptx::VNEXT_CAUSAL_ATTENTION))
        .unwrap();
    check_pages::<f16>(&stream, &module.load_function(ATTENTION_FUNCTION).unwrap());
    check_pages::<half::bf16>(
        &stream,
        &module.load_function("vnext_causal_attention_bf16").unwrap(),
    );
}
