use cudarc::driver::{CudaSlice, CudaStream, DevicePtr, DevicePtrMut};
use ferrum_native_ops::sage_dense::{GroupBindings, GroupRequest, Info, Span};
use half::bf16;
use safetensors::{Dtype, SafeTensors};
use serde_json::{json, Value};
use std::{error::Error, sync::Arc};
type Prepare = unsafe extern "C" fn(*const GroupRequest, *mut Info) -> i32;
type Run =
    unsafe extern "C" fn(*const GroupRequest, *const GroupBindings, *mut std::ffi::c_void) -> i32;
pub(super) fn compare(
    stream: &Arc<CudaStream>,
    lib: &libloading::Library,
    file: &SafeTensors<'_>,
) -> Result<Value, Box<dyn Error>> {
    let q = file.tensor("q")?;
    let k = file.tensor("k")?;
    let sk = file.tensor("sk")?;
    let [g, n, h, d] = *q.shape() else {
        return Err("expected grouped Q [F,Q,H,D]".into());
    };
    let &[1, p, _, _] = k.shape() else {
        return Err("expected shared K [1,P,H,D]".into());
    };
    let &[_, s, _, _] = sk.shape() else {
        return Err("expected suffix K [F-1,S,H,D]".into());
    };
    let req = GroupRequest::new(
        g.try_into()?,
        h.try_into()?,
        n.try_into()?,
        p.try_into()?,
        s.try_into()?,
        d.try_into()?,
        (d as f32).sqrt().recip(),
    )?;
    let prepare = unsafe { *lib.get::<Prepare>(b"ferrum_sage_dense_group_prepare_v1\0")? };
    let run = unsafe { *lib.get::<Run>(b"ferrum_sage_dense_group_run_v1\0")? };
    let mut info = Info::default();
    if unsafe { prepare(&req, &mut info) } != 0 || info.workspace_bytes != req.workspace_bytes()? {
        return Err("grouped native preparation mismatch".into());
    }
    let mut inputs = Vec::<CudaSlice<u8>>::new();
    for (name, shape) in [
        ("q", [g, n, h, d]),
        ("k", [1, p, h, d]),
        ("v", [1, p, h, d]),
        ("sk", [g - 1, s, h, d]),
        ("sv", [g - 1, s, h, d]),
    ] {
        let t = file.tensor(name)?;
        if t.shape() != shape || t.dtype() != Dtype::BF16 {
            return Err(format!("invalid grouped input {name}").into());
        }
        inputs.push(stream.clone_htod(t.data())?);
    }
    let y = file.tensor("y")?;
    if y.shape() != q.shape() || y.dtype() != Dtype::BF16 {
        return Err("unexpected grouped reference output".into());
    }
    let mut out = stream.alloc_zeros::<u8>(y.data().len())?;
    let mut ws = stream.alloc_zeros::<u8>(info.workspace_bytes.try_into()?)?;
    let status = {
        let ptrs: Vec<_> = inputs.iter().map(|b| b.device_ptr(stream)).collect();
        let span = |i: usize| Span {
            address: ptrs[i].0,
            bytes: inputs[i].len() as u64,
        };
        let (op, _o) = out.device_ptr_mut(stream);
        let (sp, _w) = ws.device_ptr_mut(stream);
        let b = GroupBindings {
            q: span(0),
            prefix_k: span(1),
            prefix_v: span(2),
            suffix_k: span(3),
            suffix_v: span(4),
            y: Span {
                address: op,
                bytes: y.data().len() as u64,
            },
            workspace: Span {
                address: sp,
                bytes: info.workspace_bytes,
            },
        };
        unsafe { run(&req, &b, stream.cu_stream().cast()) }
    };
    if let Err(e) = stream.synchronize() {
        std::mem::forget((inputs, out, ws, Arc::clone(stream)));
        return Err(format!("unknown grouped device completion: {e}").into());
    }
    if status != 0 {
        return Err(format!("grouped native status {status}").into());
    }
    let native = stream.clone_dtoh(&out)?;
    let mut error = 0.;
    let mut norm = 0.;
    let mut max_abs = 0f64;
    for (a, e) in native.chunks_exact(2).zip(y.data().chunks_exact(2)) {
        let f = |b: &[u8]| f64::from(bf16::from_le_bytes([b[0], b[1]]).to_f32());
        let (a, e) = (f(a), f(e));
        if !a.is_finite() || !e.is_finite() {
            return Err("nonfinite grouped output".into());
        }
        error += (a - e).powi(2);
        norm += e * e;
        max_abs = max_abs.max((a - e).abs());
    }
    let rel = (error / norm.max(f64::MIN_POSITIVE)).sqrt();
    Ok(
        json!({"passed":rel<=0.005,"shape":[g,n,p,s,h,d],"rel_l2":rel,"max_abs":max_abs,"shared_full_k64":p/64,"per_group_tail_k64":(p%64+s).div_ceil(64),"scratch_bytes":info.workspace_bytes}),
    )
}
