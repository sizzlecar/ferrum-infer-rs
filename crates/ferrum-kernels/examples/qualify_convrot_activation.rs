//! Compare the staged and fused CUDA H256 activation preparers, including every
//! signed byte and the pre-BF16 maximum-derived FP32 scale for each row.
#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("enable the cuda feature to qualify the ConvRot activation kernels");
}

#[cfg(feature = "cuda")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use cudarc::driver::{sys, CudaContext, LaunchConfig, PushKernelArg};
    use cudarc::nvrtc::Ptx;
    use half::bf16;
    use serde_json::json;
    use sha2::{Digest, Sha256};

    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [module, rows, width, activation, repeats, rest @ ..] = &args[..] else {
        return Err("usage: qualify_convrot_activation PTX ROWS K plain|gelu REPETITIONS [THREADS] [FIXTURE.safetensors]".into());
    };
    let number = |arg: &std::ffi::OsString| -> Result<u32, Box<dyn std::error::Error>> {
        Ok(arg.to_str().ok_or("invalid number")?.parse()?)
    };
    let (rows, width, repeats) = (number(rows)?, number(width)?, number(repeats)?);
    let threads = rest
        .first()
        .map(number)
        .transpose()?
        .unwrap_or(if width <= 6144 { 256 } else { 512 });
    if rows == 0
        || repeats == 0
        || width == 0
        || width > 16_384
        || width % 256 != 0
        || threads < 32
        || threads > 1024
        || threads % 32 != 0
        || rest.len() > 2
    {
        return Err("invalid H256 row geometry, thread count or iteration count".into());
    }
    let gelu = match activation.to_str() {
        Some("gelu") => true,
        Some("plain") => false,
        _ => return Err("expected plain or gelu".into()),
    };
    let ctx = CudaContext::new(0)?;
    let st = ctx.new_stream()?;
    let ptx = ctx.load_module(Ptx::from_src(std::fs::read_to_string(module)?))?;
    let rotate = ptx.load_function(if gelu {
        "ferrum_comfy_gelu_tanh_convrot_bf16_f32"
    } else {
        "ferrum_comfy_convrot_bf16_f32"
    })?;
    let quant = ptx.load_function("ferrum_comfy_quantize_activation_bf16_i8")?;
    let fused = ptx.load_function(if gelu {
        "ferrum_comfy_gelu_convrot_quantize_bf16_i8"
    } else {
        "ferrum_comfy_convrot_quantize_bf16_i8"
    })?;
    let elements = usize::try_from(u64::from(rows) * u64::from(width))?;
    let mut seed = 3301u32;
    let mut input: Vec<u16> = (0..elements)
        .map(|i| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let value = match i / width as usize % 31 {
                0 => 0.0,
                1 => {
                    if i % 256 == 0 {
                        8192.0
                    } else {
                        0.05
                    }
                }
                2 => f32::from_bits(1 << 20) * (i % 16) as f32,
                _ => 6.0 * (seed as i32 as f32) / (i32::MAX as f32),
            };
            bf16::from_f32(value).to_bits()
        })
        .collect();
    if let Some(f) = rest.get(1) {
        let bytes = std::fs::read(f)?;
        let tensors = safetensors::SafeTensors::deserialize(&bytes)?;
        let x = tensors.tensor("input")?;
        if x.shape() != [rows as usize, width as usize] || x.dtype() != safetensors::Dtype::BF16 {
            return Err("fixture input must be a BF16 matrix matching ROWS and K".into());
        }
        for (out, pair) in input.iter_mut().zip(x.data().chunks_exact(2)) {
            *out = u16::from_le_bytes([pair[0], pair[1]]);
        }
    }
    let x = st.clone_htod(&input)?;
    let mut rotated = st.alloc_zeros::<f32>(elements)?;
    let mut codes = st.alloc_zeros::<i8>(elements)?;
    let mut scales = st.alloc_zeros::<f32>(rows as usize)?;
    let (m, k) = (u64::from(rows), u64::from(width));
    let group_count = m * k / 256;
    let config = |grid: u64, block, bytes| LaunchConfig {
        grid_dim: (grid.min(65535) as u32, 1, 1),
        block_dim: (block, 1, 1),
        shared_mem_bytes: bytes,
    };
    let mut cpu_reference = None;
    for mode in ["staged", "fused", "fused", "staged"] {
        let mut launch = || -> Result<(), Box<dyn std::error::Error>> {
            if mode == "fused" {
                let mut kernel = st.launch_builder(&fused);
                kernel
                    .arg(&x)
                    .arg(&mut codes)
                    .arg(&mut scales)
                    .arg(&m)
                    .arg(&k);
                unsafe {
                    kernel.launch(config(m, threads, width * 2))?;
                }
            } else {
                let mut r = st.launch_builder(&rotate);
                r.arg(&x).arg(&mut rotated).arg(&group_count);
                unsafe {
                    r.launch(config(group_count, 256, 0))?;
                }
                let mut q = st.launch_builder(&quant);
                q.arg(&rotated)
                    .arg(&mut codes)
                    .arg(&mut scales)
                    .arg(&m)
                    .arg(&k);
                unsafe {
                    q.launch(config(m, 256, 0))?;
                }
            }
            Ok(())
        };
        launch()?;
        let start = ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
        let stop = ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
        start.record(&st)?;
        for _ in 0..repeats {
            launch()?;
        }
        stop.record(&st)?;
        stop.synchronize()?;
        let ms = start.elapsed_ms(&stop)? / repeats as f32;
        let q: Vec<u8> = st
            .clone_dtoh(&codes)?
            .into_iter()
            .map(|value| value as u8)
            .collect();
        let s = st.clone_dtoh(&scales)?;
        let scale_bytes: Vec<u8> = s.iter().flat_map(|value| value.to_le_bytes()).collect();
        let mut hasher = Sha256::new();
        hasher.update(&q[..]);
        hasher.update(&scale_bytes[..]);
        let digest = format!("{:x}", hasher.finalize());
        if let Some((ref_q, ref_s)) = &cpu_reference {
            if &q != ref_q || &s != ref_s {
                return Err(format!("staged mismatch ({mode}, {digest})").into());
            }
        } else {
            if s.iter().any(|v| !v.is_finite() || *v <= 0.0) {
                return Err("invalid row scale".into());
            }
            if let Some(f) = rest.get(1) {
                let bytes = std::fs::read(f)?;
                let t = safetensors::SafeTensors::deserialize(&bytes)?;
                let (qc, sc) = (t.tensor("codes")?, t.tensor("scales")?);
                if qc.dtype() != safetensors::Dtype::I8
                    || qc.shape() != [rows as usize, width as usize]
                    || sc.dtype() != safetensors::Dtype::F32
                    || sc.shape() != [rows as usize, 1]
                    || qc.data() != &q[..]
                    || sc.data() != &scale_bytes[..]
                {
                    return Err("frozen upstream codes or scales differ".into());
                }
            }
            cpu_reference = Some((q, s));
        }
        println!(
            "{}",
            json!({"shape":[rows,width],"gelu":gelu,"mode":mode,"threads":threads,"iterations":repeats,"stream_event_ms":ms,"codes_and_scales_sha256":digest})
        );
    }
    Ok(())
}
