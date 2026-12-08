//! Independent scalar oracle for two tokens that route to different experts.
//! The two inputs exercise both nibbles of the packed matrix representation.
use super::*;
use cudarc::driver::{CudaContext, DevicePtr};
use half::bf16;

const WIDTH: usize = 16;
const EXPERTS: usize = 3;
const AMP: [f32; 3] = [0.5, 1.0, 2.0];
fn bf(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}
fn bytes(values: impl IntoIterator<Item = f32>) -> Vec<u8> {
    values
        .into_iter()
        .flat_map(|v| bf16::from_f32(v).to_le_bytes())
        .collect()
}
fn scalar_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn diagonal(value: f32) -> Vec<f32> {
    (0..WIDTH * WIDTH)
        .map(|i| if i / WIDTH == i % WIDTH { value } else { 0. })
        .collect()
}

fn fixture(weights: Weights) -> Vec<Vec<u8>> {
    let mut input = vec![0.; 2 * WIDTH];
    input[0] = 6.;
    input[WIDTH + 3] = -6.;
    let mut router = vec![0.; EXPERTS * WIDTH];
    for (e, factor) in [-0.125, 0., 0.125].into_iter().enumerate() {
        router[e * WIDTH] = factor;
        router[e * WIDTH + 3] = factor;
    }
    let mut parts = vec![bytes(input), bytes(router)];
    if weights == Weights::Dense {
        parts
            .push(bytes(AMP.into_iter().flat_map(|s| {
                diagonal(s).into_iter().chain(diagonal(0.5 * s))
            })));
        parts.push(bytes(AMP.into_iter().flat_map(|s| diagonal(1.5 * s))));
    } else {
        for (code, block) in [(2u8, 0x38u8), (2, 0x30), (3, 0x38)] {
            let mut matrix = vec![0u8; EXPERTS * WIDTH * WIDTH / 2];
            for e in 0..EXPERTS {
                for row in 0..WIDTH {
                    let i = (e * WIDTH + row) * WIDTH + row;
                    matrix[i / 2] |= code << (4 * (i % 2));
                }
            }
            parts.extend([
                matrix,
                vec![block; EXPERTS * WIDTH],
                scalar_bytes(&AMP),
                scalar_bytes(&[1.; EXPERTS]),
            ]);
        }
    }
    parts.extend([
        bytes(vec![0.125; WIDTH]),
        bytes(diagonal(0.25).into_iter().chain(diagonal(0.75))),
        bytes(diagonal(0.5)),
    ]);
    parts
}

fn nearest(x: f32, values: &[f32]) -> f32 {
    *values
        .iter()
        .enumerate()
        .min_by(|(a, av), (b, bv)| {
            (x - **av)
                .abs()
                .total_cmp(&(x - **bv).abs())
                .then((a % 2).cmp(&(b % 2)))
        })
        .unwrap()
        .1
}
fn round_nvfp4(x: f32) -> f32 {
    let e4m3 = (0..127)
        .map(|code| {
            let exp = code / 8;
            let mant = code % 8;
            if exp == 0 {
                mant as f32 / 512.
            } else {
                (1. + mant as f32 / 8.) * 2f32.powi(exp - 7)
            }
        })
        .collect::<Vec<_>>();
    let scale = nearest(x.abs() / 6., &e4m3);
    if scale == 0. {
        return 0.;
    }
    nearest(x.abs() / scale, &[0., 0.5, 1., 1.5, 2., 3., 4., 6.]).copysign(x) * scale
}
fn reference(x: f32, packed: bool, normalize: bool) -> f32 {
    let silu = |x: f32| bf(x / (1. + (-x).exp()));
    let quant = |v| if packed { round_nvfp4(v) } else { v };
    let logits = [-0.125 * x, 0., 0.125 * x];
    let mut ids = [0, 1, 2];
    ids.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    let count = if normalize { 2 } else { 3 };
    let denom: f32 = ids[..count].iter().map(|&idx| logits[idx].exp()).sum();
    let sum: f32 = ids[..2]
        .iter()
        .map(|&e| {
            let p = bf(logits[e].exp() / denom);
            let gate = bf(quant(x) * AMP[e]);
            let up = bf(quant(x) * 0.5 * AMP[e]);
            let hidden = bf(silu(gate) * up);
            let output = bf(quant(hidden) * 1.5 * AMP[e]);
            bf(p * output)
        })
        .sum();
    let shared = bf(bf(silu(bf(x * 0.25)) * bf(x * 0.75)) * 0.5);
    bf(bf(sum) + bf(shared * bf(1. / (1. + (-bf(x * 0.125)).exp()))))
}

#[test]
#[ignore = "requires an actual CUDA device and compiled BF16 MoE kernels"]
fn selected_experts_and_shared_swiglu_match_scalar_reference() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.default_stream();
    let blas = CudaBlas::new(stream.clone()).unwrap();
    let module = ctx
        .load_module(Ptx::from_src(crate::ptx::ROUTED_SHARED_BF16))
        .unwrap();
    let load = |name| module.load_function(name).unwrap();
    let kernels = Kernels {
        topk: load("qmoe_topk"),
        swiglu: load("qmoe_swiglu"),
        quant: load("qmoe_quant"),
        project: load("qmoe_project"),
        scalar_gate_up: load("qmoe_gate_up_scalar_swiglu"),
        group_routes: load("qmoe_group_routes"),
        project_grouped: load("qmoe_project_grouped"),
        group_pairs: load("qmoe_group_routes2"),
        project_pairs: load("qmoe_project_pairs"),
        group_native: load("qmoe_group_routes8"),
        quant_raw: load("qmoe_quant_raw"),
        native: None,
        combine: load("qmoe_combine"),
    };
    for weights in [Weights::Dense, Weights::Packed] {
        let sources = fixture(weights);
        let device = sources
            .iter()
            .map(|v| stream.clone_htod(v).unwrap())
            .collect::<Vec<_>>();
        let ptrs = device
            .iter()
            .map(|d| d.device_ptr(&stream).0)
            .collect::<Vec<_>>();
        for normalize in [true, false] {
            let g = Geometry {
                shared_gate_up: None,
                h: WIDTH as i32,
                i: WIDTH as i32,
                s: WIDTH as i32,
                e: EXPERTS as i32,
                k: 2,
                normalize,
                fragments: false,
                weights,
            };
            let size = g.bytes_per_token().unwrap() * 2;
            let scratch = stream.alloc_zeros::<u8>(size as usize).unwrap();
            let out = stream.clone_htod(&vec![0xffu16; 2 * WIDTH]).unwrap();
            launch::run(
                &kernels,
                &stream,
                &blas,
                &ptrs,
                launch::Ports {
                    input: ptrs[0],
                    output: out.device_ptr(&stream).0,
                    scratch: scratch.device_ptr(&stream).0,
                    scratch_bytes: size,
                },
                g,
                2,
            )
            .unwrap();
            stream.synchronize().unwrap();
            let result = stream.clone_dtoh(&out).unwrap();
            for (position, bits) in result.into_iter().enumerate() {
                let expected = match position {
                    0 => reference(6., weights == Weights::Packed, normalize),
                    i if i == WIDTH + 3 => reference(-6., weights == Weights::Packed, normalize),
                    _ => 0.,
                };
                let actual = bf16::from_bits(bits).to_f32();
                assert!((actual-expected).abs()<=expected.abs()/128.+1e-6,"position={position} packed={} normalize={normalize} actual={actual} expected={expected}",weights==Weights::Packed);
            }
        }
    }
}
