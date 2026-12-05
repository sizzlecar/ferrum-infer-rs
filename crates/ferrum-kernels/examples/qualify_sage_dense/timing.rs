//! Compare grouped native owners on identical finite BF16 inputs, with packing
//! included in CUDA-event times. Geometry and native libraries come from the caller.
use super::boundary::Boundary;
use cudarc::driver::{sys, CudaContext, CudaSlice, DevicePtr, DevicePtrMut};
use ferrum_native_ops::sage_dense::{GroupBindings, GroupRequest, Info, Span};
use half::bf16;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{error::Error, ffi::OsString};

pub(super) fn run(args: &[OsString]) -> Result<(), Box<dyn Error>> {
    let (numbers, libraries) = args
        .split_at_checked(6)
        .ok_or("usage: --time-group GROUPS QUERIES PREFIX SUFFIX HEADS ITERATIONS LIBRARY...")?;
    let sizes = numbers
        .iter()
        .map(|n| Ok(n.to_str().ok_or("invalid dimension")?.parse::<u32>()?))
        .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
    let [groups, queries, prefix, suffix, heads, iterations] = sizes[..] else {
        unreachable!()
    };
    if libraries.is_empty() || iterations == 0 {
        return Err("at least one native owner and timing iteration are required".into());
    }
    let req = GroupRequest::new(
        groups,
        heads,
        queries,
        prefix,
        suffix,
        128,
        128f32.sqrt().recip(),
    )?;
    let ctx = CudaContext::new(0)?;
    let st = ctx.new_stream()?;
    let rows = [
        u64::from(groups) * u64::from(queries),
        prefix.into(),
        prefix.into(),
        u64::from(groups - 1) * u64::from(suffix),
        u64::from(groups - 1) * u64::from(suffix),
    ];
    let mut inputs = Vec::<CudaSlice<u16>>::new();
    for (i, count) in rows.iter().enumerate() {
        let elements = count
            .checked_mul(u64::from(heads) * 128)
            .ok_or("input size overflow")?;
        let mut seed = 3301_u32 + i as u32;
        let h = (0..usize::try_from(elements)?)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                bf16::from_f32((seed as i32) as f32 / (i32::MAX as f32)).to_bits()
            })
            .collect::<Vec<_>>();
        inputs.push(st.clone_htod(&h)?);
    }
    let mut y = st.alloc_zeros::<u8>(inputs[0].len() * 2)?;
    let mut workspace = st.alloc_zeros::<u8>(req.workspace_bytes()?.try_into()?)?;
    let mut reference = None::<Vec<u8>>;
    for path in libraries {
        let owner = Boundary::load(path)?;
        let prepare = owner.group_prepare.ok_or("missing grouped preparation")?;
        let enqueue = owner.group_run.ok_or("missing grouped execution")?;
        let mut info = Info::default();
        if unsafe { prepare(&req, &mut info) } != 0
            || info.workspace_bytes != req.workspace_bytes()?
        {
            return Err("grouped workspace differs from the typed boundary".into());
        }
        let start = ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
        let end = ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
        let elapsed = {
            let ptrs = inputs.iter().map(|p| p.device_ptr(&st)).collect::<Vec<_>>();
            let span = |i: usize| Span {
                address: ptrs[i].0,
                bytes: (2 * inputs[i].len()) as u64,
            };
            let (yp, _y) = y.device_ptr_mut(&st);
            let (wp, _ws) = workspace.device_ptr_mut(&st);
            let b = GroupBindings {
                q: span(0),
                prefix_k: span(1),
                prefix_v: span(2),
                suffix_k: span(3),
                suffix_v: span(4),
                y: Span {
                    address: yp,
                    bytes: span(0).bytes,
                },
                workspace: Span {
                    address: wp,
                    bytes: info.workspace_bytes,
                },
            };
            let launch = || -> Result<(), Box<dyn Error>> {
                let status = unsafe { enqueue(&req, &b, st.cu_stream().cast()) };
                if status != 0 {
                    return Err(format!("grouped native status {status}").into());
                }
                Ok(())
            };
            launch()?;
            start.record(&st)?;
            for _ in 0..iterations {
                launch()?;
            }
            end.record(&st)?;
            end.synchronize()?;
            start.elapsed_ms(&end)? / iterations as f32
        };
        let actual = st.clone_dtoh(&y)?;
        let expected = reference.as_deref().unwrap_or(&actual);
        let mut wrong = 0;
        let mut error = 0.;
        let mut norm = 0.;
        if reference.is_none() || actual != expected {
            for (a, e) in actual.chunks_exact(2).zip(expected.chunks_exact(2)) {
                let decode = |v: &[u8]| bf16::from_le_bytes([v[0], v[1]]).to_f32() as f64;
                let (x, z) = (decode(a), decode(e));
                if !x.is_finite() || !z.is_finite() {
                    return Err("nonfinite output".into());
                }
                wrong += usize::from(a != e);
                error += (x - z) * (x - z);
                norm += z * z;
            }
        }
        let hash = Sha256::digest(&actual);
        println!(
            "{}",
            json!({"library":path.to_string_lossy(),"shape":[groups,queries,prefix,suffix,heads,128],"iterations":iterations,"stream_event_ms":elapsed,
            "different_bf16":wrong,"rel_l2":(error/norm.max(f64::MIN_POSITIVE)).sqrt(),"sha256":format!("{hash:x}")})
        );
        if reference.is_none() {
            reference = Some(actual);
        }
    }
    Ok(())
}
