//! Verify an SM120 native qualification library against saved SageAttention
//! 1.0.6 Q/K codes, scales and BF16 outputs. Each capture is evaluated in full.
#[cfg(feature = "cuda")]
#[path = "qualify_sage_dense/group.rs"]
mod group;
#[cfg(feature = "cuda")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use cudarc::driver::{CudaContext, DevicePtr, DevicePtrMut};
    use ferrum_native_ops::sage_dense::{Bindings, Info, Request, Span};
    use half::bf16;
    use safetensors::{Dtype, SafeTensors};
    use serde_json::json;
    type Prepare = unsafe extern "C" fn(*const Request, *mut Info) -> i32;
    type Run = unsafe extern "C" fn(*const Request, *const Bindings, *mut std::ffi::c_void) -> i32;
    let mut args = std::env::args_os().skip(1);
    let lib = args
        .next()
        .ok_or("usage: qualify_sage_dense LIBRARY CAPTURE...")?;
    let captures: Vec<_> = args.collect();
    if captures.is_empty() {
        return Err("expected at least one capture".into());
    }
    let lib = unsafe { libloading::Library::new(lib)? };
    let prepare = unsafe { *lib.get::<Prepare>(b"ferrum_sage_dense_prepare_v1\0")? };
    let run = unsafe { *lib.get::<Run>(b"ferrum_sage_dense_run_v1\0")? };
    let ctx = CudaContext::new(0)?;
    let stream = ctx.new_stream()?;
    for path in captures {
        let raw = std::fs::read(&path)?;
        let file = SafeTensors::deserialize(&raw)?;
        if file.names().iter().any(|name| name.as_str() == "sk") {
            let report = group::compare(&stream, &lib, &file)?;
            println!("{}", report);
            if report["passed"] != true {
                return Err(
                    "grouped outputs differ from the frozen per-group SageAttention calls".into(),
                );
            }
            continue;
        }
        let q = file.tensor("q")?;
        let [b, nq, h, d] = *q.shape() else {
            return Err("expected Q in B,N,H,D".into());
        };
        let k = file.tensor("k")?;
        let v = file.tensor("v")?;
        let gold = file.tensor("y")?;
        let nk = *k.shape().get(1).ok_or("missing K length")?;
        if [q.dtype(), k.dtype(), v.dtype(), gold.dtype()] != [Dtype::BF16; 4]
            || gold.shape() != q.shape()
            || k.shape() != [b, nk, h, d]
            || k.shape() != v.shape()
        {
            return Err("incompatible oracle shapes/dtypes".into());
        }
        let req = Request::new(
            b.try_into()?,
            h.try_into()?,
            nq.try_into()?,
            nk.try_into()?,
            d.try_into()?,
            (d as f32).sqrt().recip(),
        )?;
        let mut info = Info::default();
        if unsafe { prepare(&req, &mut info) } != 0
            || info.workspace_bytes != req.workspace_bytes()?
        {
            return Err("native workspace preparation mismatch".into());
        }
        let dq = stream.clone_htod(q.data())?;
        let dk = stream.clone_htod(k.data())?;
        let dv = stream.clone_htod(v.data())?;
        let mut dy = stream.alloc_zeros::<u8>(q.data().len())?;
        let mut work = stream.alloc_zeros::<u8>(usize::try_from(info.workspace_bytes)?)?;
        let status = {
            let (q_ptr, _q) = dq.device_ptr(&stream);
            let (k_ptr, _k) = dk.device_ptr(&stream);
            let (v_ptr, _v) = dv.device_ptr(&stream);
            let (y_ptr, _y) = dy.device_ptr_mut(&stream);
            let (ws, _w) = work.device_ptr_mut(&stream);
            let span = |address, bytes: usize| Span {
                address,
                bytes: bytes as u64,
            };
            let bindings = Bindings {
                q: span(q_ptr, q.data().len()),
                k: span(k_ptr, k.data().len()),
                v: span(v_ptr, v.data().len()),
                y: span(y_ptr, q.data().len()),
                workspace: Span {
                    address: ws,
                    bytes: info.workspace_bytes,
                },
            };
            unsafe { run(&req, &bindings, stream.cu_stream().cast()) }
        };
        if let Err(e) = stream.synchronize() {
            std::mem::forget((dq, dk, dv, dy, work, stream, lib));
            return Err(format!("unknown device completion: {e}").into());
        }
        if status != 0 {
            return Err(format!("dense SageAttention returned {status}").into());
        }
        let y = stream.clone_dtoh(&dy)?;
        let scratch = stream.clone_dtoh(&work)?;
        let mut diff = 0.;
        let mut norm = 0.;
        let mut max_abs = 0f64;
        for (a, e) in y.chunks_exact(2).zip(gold.data().chunks_exact(2)) {
            let f = |s: &[u8]| f64::from(bf16::from_le_bytes([s[0], s[1]]).to_f32());
            let (a, e) = (f(a), f(e));
            if !a.is_finite() || !e.is_finite() {
                return Err("nonfinite attention output".into());
            }
            diff += (a - e).powi(2);
            norm += e * e;
            max_abs = max_abs.max((a - e).abs());
        }
        let qb = nq.div_ceil(128);
        let kb = nk.div_ceil(64);
        let q_len = b * h * qb * 128 * d;
        let k_len = b * h * kb * 64 * d;
        let mut code_mismatches = 0;
        for (key, offset, n, padded) in [("qi", 0, nq, qb * 128), ("ki", q_len, nk, kb * 64)] {
            let gold = file.tensor(key)?;
            if gold.dtype() != Dtype::I8 || gold.shape() != [b, n, h, d] {
                return Err("unexpected captured quantized tensor".into());
            }
            for z in 0..b {
                for row in 0..n {
                    for head in 0..h {
                        let begin = offset + ((z * h + head) * padded + row) * d;
                        let original = ((z * n + row) * h + head) * d;
                        code_mismatches += scratch[begin..begin + d]
                            .iter()
                            .zip(&gold.data()[original..original + d])
                            .filter(|(a, e)| a != e)
                            .count();
                    }
                }
            }
        }
        let mut scale_relative = 0f64;
        let scales_offset = q_len + 3 * k_len;
        let qs_bytes = b * h * qb * 4;
        for (key, offset, blocks) in [
            ("qs", scales_offset, qb),
            ("ks", scales_offset + qs_bytes, kb),
        ] {
            let gold = file.tensor(key)?;
            if gold.dtype() != Dtype::F32 || gold.shape() != [b, h, blocks, 1] {
                return Err("unexpected captured scale shape".into());
            }
            for (a, e) in scratch[offset..offset + gold.data().len()]
                .chunks_exact(4)
                .zip(gold.data().chunks_exact(4))
            {
                let a = f32::from_le_bytes(a.try_into()?);
                let e = f32::from_le_bytes(e.try_into()?);
                scale_relative =
                    scale_relative.max(f64::from((a - e).abs() / e.abs().max(f32::MIN_POSITIVE)));
            }
        }
        // Compare every code and scale independently of the final BF16 result.
        let rel = (diff / norm.max(f64::MIN_POSITIVE)).sqrt();
        println!(
            "{}",
            json!({"capture":path.to_string_lossy(),"shape":[b,nq,nk,h,d],"rel_l2":rel,"max_abs":max_abs,"quant_code_mismatches":code_mismatches,"max_scale_relative":scale_relative,"scratch_bytes":info.workspace_bytes})
        );
        if rel > 0.005 || scale_relative > 1e-6 || code_mismatches > 0 {
            return Err("dense SageAttention differs from its frozen profile".into());
        }
    }
    Ok(())
}
#[cfg(not(feature = "cuda"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    Err("qualification requires CUDA".into())
}
