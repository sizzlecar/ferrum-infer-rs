//! CUDA-event comparison of the three existing operations and the mixed-storage
//! LayerNorm. Uses the provider's built-in PTX and the linked native package.
//! Transfer, allocation and compilation are outside timing.
#[cfg(not(feature = "cuda-layer-norm-f32-affine-bf16-io"))]
fn main() {
    eprintln!("enable cuda-layer-norm-f32-affine-bf16-io for LayerNorm qualification");
}

#[cfg(feature = "cuda-layer-norm-f32-affine-bf16-io")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use cudarc::driver::{sys, CudaContext, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};
    use cudarc::nvrtc::Ptx;
    use ferrum_kernels::native_ops::layer_norm_f32_affine_bf16_io::launch as launch_native;
    use ferrum_native_ops::layer_norm_f32_affine_bf16_io::{Bindings, Request, Span};
    use half::bf16;
    use serde_json::json;
    use sha2::{Digest, Sha256};

    let args: Vec<_> = std::env::args().skip(1).collect();
    let [rows, width, repeats] = args.as_slice() else {
        return Err("usage: qualify_layer_norm_bf16_io ROWS WIDTH REPETITIONS".into());
    };
    let rows: u64 = rows.parse()?;
    let width: u32 = width.parse()?;
    let repeats: u32 = repeats.parse()?;
    if rows == 0 || width == 0 || width > 1 << 24 || repeats == 0 {
        return Err("invalid LayerNorm geometry or repetition count".into());
    }
    let elements = rows.checked_mul(u64::from(width)).ok_or("shape overflow")?;
    let len = usize::try_from(elements)?;
    let bf16_bytes = elements.checked_mul(2).ok_or("BF16 size overflow")?;
    let parameter_bytes = u64::from(width) * 4;
    let w = width as usize;
    let epsilon = 1e-6_f32;
    let mut seed = 9301u32;
    let input: Vec<u16> = (0..len)
        .map(|i| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let x = match i / w % 37 {
                0 => -2.0, // Constant row exposes exact midway biases, below.
                1 => [-1.0, -1.0, -1.0, 3.0][(i % w) % 4],
                2 => bf16::from_bits(0x3f80 + (i % w % 3) as u16).to_f32(),
                3 => f32::from_bits((i as u32 % 8) << 16),
                4 if rows < 32 && i % w == 0 => f32::NAN,
                5 if rows < 32 && i % w == 0 => f32::NEG_INFINITY,
                _ => 6.0 * (seed as i32 as f32) / (i32::MAX as f32),
            };
            bf16::from_f32(x).to_bits()
        })
        .collect();
    let gamma: Vec<_> = (0..w)
        .map(|c| f32::from_bits(0x3f80_0001 + (c % 7) as u32 * 0x2000))
        .collect();
    let beta: Vec<_> = (0..w)
        .map(|c| {
            // Alternate even/odd lower significands, both signs, and one ULP
            // on either side of the midpoint to detect early BF16 stores.
            let sign = u32::from(c % 2 == 1) << 31;
            let midpoint = 0x3f80_8000 + (c as u32 % 2) * 0x1_0000;
            f32::from_bits(sign | (midpoint - 1 + (c as u32 / 2 % 3)))
        })
        .collect();
    let ctx = CudaContext::new(0)?;
    let stream = ctx.new_stream()?;
    let ptx = include_str!(concat!(env!("OUT_DIR"), "/vnext_bf16_silu.ptx"));
    let control_ptx_sha256 = format!("{:x}", Sha256::digest(ptx.as_bytes()));
    let module = ctx.load_module(Ptx::from_src(ptx))?;
    let cast = module.load_function("ferrum_vnext_float_cast")?;
    let norm = module.load_function("ferrum_vnext_layer_norm_f32")?;
    let req = Request::new(rows, u64::from(width), epsilon)?;
    let x = stream.clone_htod(&input)?;
    drop(input);
    let g = stream.clone_htod(&gamma)?;
    let b = stream.clone_htod(&beta)?;
    let mut wide = stream.alloc_zeros::<f32>(len)?;
    let mut normalized = stream.alloc_zeros::<f32>(len)?;
    let mut staged_out = stream.alloc_zeros::<u16>(len)?;
    let mut mixed_out = stream.alloc_zeros::<u16>(len)?;
    let config = |blocks: u64| LaunchConfig {
        grid_dim: (blocks.min(65_535) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let cast_config = config(elements.div_ceil(256));
    let norm_config = config(rows);
    let mut reference: Option<Vec<u16>> = None;
    let mut digest = String::new();
    for fused in [false, true, true, false] {
        let (xp, x_guard) = x.device_ptr(&stream);
        let (gp, g_guard) = g.device_ptr(&stream);
        let (bp, b_guard) = b.device_ptr(&stream);
        let (yp, y_guard) = mixed_out.device_ptr_mut(&stream);
        let (wide_ptr, wide_guard) = wide.device_ptr_mut(&stream);
        let (norm_ptr, norm_guard) = normalized.device_ptr_mut(&stream);
        let (staged_ptr, staged_guard) = staged_out.device_ptr_mut(&stream);
        let bindings = Bindings {
            input: Span {
                address: xp,
                bytes: bf16_bytes,
            },
            scale: Span {
                address: gp,
                bytes: parameter_bytes,
            },
            bias: Span {
                address: bp,
                bytes: parameter_bytes,
            },
            output: Span {
                address: yp,
                bytes: bf16_bytes,
            },
        };
        let launch = || -> Result<(), Box<dyn std::error::Error>> {
            if fused {
                unsafe { launch_native(&req, &bindings, stream.cu_stream().cast()) }
                    .map_err(|status| format!("native LayerNorm launch status {status}"))?;
            } else {
                let widen = 1i32;
                let narrow = 0i32;
                let mut k = stream.launch_builder(&cast);
                k.arg(&xp).arg(&wide_ptr).arg(&elements).arg(&widen);
                unsafe { k.launch(cast_config)? };
                let mut k = stream.launch_builder(&norm);
                k.arg(&wide_ptr)
                    .arg(&gp)
                    .arg(&bp)
                    .arg(&norm_ptr)
                    .arg(&rows)
                    .arg(&width)
                    .arg(&epsilon);
                unsafe { k.launch(norm_config)? };
                let mut k = stream.launch_builder(&cast);
                k.arg(&norm_ptr)
                    .arg(&staged_ptr)
                    .arg(&elements)
                    .arg(&narrow);
                unsafe { k.launch(cast_config)? };
            }
            Ok(())
        };
        launch()?;
        let start = ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
        let end = ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
        start.record(&stream)?;
        for _ in 0..repeats {
            launch()?;
        }
        end.record(&stream)?;
        end.synchronize()?;
        let stream_event_ms = start.elapsed_ms(&end)? / repeats as f32;
        drop((
            x_guard,
            g_guard,
            b_guard,
            y_guard,
            wide_guard,
            norm_guard,
            staged_guard,
        ));
        let actual = stream.clone_dtoh(if fused { &mixed_out } else { &staged_out })?;
        if let Some(expected) = &reference {
            if let Some(i) = actual.iter().zip(expected).position(|(a, e)| a != e) {
                return Err(format!(
                    "BF16 mismatch at row {} col {}: {:04x} != {:04x}",
                    i / w,
                    i % w,
                    actual[i],
                    expected[i]
                )
                .into());
            }
        } else {
            for (&word, &bias) in actual[..w].iter().zip(&beta) {
                if word != bf16::from_f32(bias).to_bits() {
                    return Err("constant row failed round-to-nearest-even".into());
                }
            }
            let mut hash = Sha256::new();
            for word in &actual {
                hash.update(word.to_le_bytes());
            }
            digest = format!("{:x}", hash.finalize());
            reference = Some(actual);
        }
        println!(
            "{}",
            json!({
                "shape":[rows,width], "kernels":if fused {1} else {3},
                "epsilon":epsilon, "iterations":repeats, "checked_words":elements,
                "stream_event_ms":stream_event_ms, "output_sha256":digest,
                "control_ptx_sha256":control_ptx_sha256,
            })
        );
    }
    Ok(())
}
