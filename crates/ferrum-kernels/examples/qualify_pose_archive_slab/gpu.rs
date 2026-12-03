use super::Geometry;
use cudarc::driver::{sys, CudaContext, CudaEvent, CudaStream, DevicePtr, DevicePtrMut};
use ferrum_kernels::backend::cuda::{
    vnext_ops::cuda_tensor_runtime_config,
    vnext_runtime::{
        CudaDeviceRuntime, CudaPinnedWeightUploadConfig, CudaTensorRuntimeConfig,
        CudaTensorRuntimeOptions,
    },
};
use ferrum_runtime::{
    DeviceId, HostMemoryAccount, HostMemoryClass, HostMemoryClassLimits, HostMemoryLimits,
    ManagedHostBuffer,
};
use serde_json::json;
use std::{
    error::Error,
    sync::Arc,
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Default)]
struct Timings {
    alloc: Duration,
    touch: Duration,
    pin: Duration,
    registers: usize,
    cold: Duration,
    cold_event_ms: f64,
    hot: Duration,
    hot_event_ms: f64,
}

struct Transfer {
    stream: Arc<CudaStream>,
    start: CudaEvent,
    stop: CudaEvent,
}
impl Transfer {
    // The two DMA ports share a fence. The owners on both sides stay in scope
    // until that fence completes, including when a later enqueue fails.
    fn measure(&self, submit: impl FnOnce() -> Result<()>) -> Result<f64> {
        self.start.record(&self.stream)?;
        let submitted = submit();
        let recorded = self.stop.record(&self.stream);
        if let Err(e) = self.stream.synchronize() {
            eprintln!("cannot retire DMA backing after CUDA stream failure: {e}");
            std::process::abort();
        }
        submitted?;
        recorded?;
        Ok(f64::from(self.start.elapsed_ms(&self.stop)?))
    }
    fn read(&self, device: u64, dst: &mut [u8]) -> Result<()> {
        unsafe {
            sys::cuMemcpyDtoHAsync_v2(
                dst.as_mut_ptr().cast(),
                device,
                dst.len(),
                self.stream.cu_stream(),
            )
            .result()?
        };
        Ok(())
    }
    fn write(&self, src: &[u8], device: u64) -> Result<()> {
        unsafe {
            sys::cuMemcpyHtoDAsync_v2(
                device,
                src.as_ptr().cast(),
                src.len(),
                self.stream.cu_stream(),
            )
            .result()?
        };
        Ok(())
    }
    fn read_sync(device: u64, dst: &mut [u8]) -> Result<()> {
        // Both product publications use synchronous D2H after the producer
        // fence. Their destinations differ in prior page registration.
        unsafe { sys::cuMemcpyDtoH_v2(dst.as_mut_ptr().cast(), device, dst.len()).result()? };
        Ok(())
    }
    fn device_copy(&self, source: u64, destination: u64, bytes: usize) -> Result<()> {
        unsafe {
            sys::cuMemcpyDtoDAsync_v2(destination, source, bytes, self.stream.cu_stream())
                .result()?
        };
        Ok(())
    }
}

struct Host<'a> {
    account: HostMemoryAccount,
    runtime: &'a CudaDeviceRuntime,
    page: usize,
    pretouch: bool,
}
impl Host<'_> {
    fn allocate(&self, bytes: usize, t: &mut Timings) -> Result<ManagedHostBuffer> {
        let start = Instant::now();
        let mut buffer = self
            .account
            .allocate_zeroed(HostMemoryClass::InputPreprocess, bytes)?;
        t.alloc += start.elapsed();
        if self.pretouch {
            let start = Instant::now();
            for page in buffer.as_mut().chunks_mut(self.page) {
                // Force the first physical store on every OS page. The demand
                // mode leaves these faults inside pageable D2H or registration.
                unsafe { page.as_mut_ptr().write_volatile(0) }
            }
            t.touch += start.elapsed();
        }
        Ok(buffer)
    }
    fn pin(&self, buffer: ManagedHostBuffer, t: &mut Timings) -> Result<ManagedHostBuffer> {
        let start = Instant::now();
        let bytes = buffer.freeze();
        self.runtime.pin_tensor_input(&bytes)?;
        let buffer = bytes
            .try_thaw()
            .map_err(|_| "registered buffer has another owner")?;
        t.pin += start.elapsed();
        t.registers += 1;
        Ok(buffer)
    }
}

enum Archive {
    PerLayer(Vec<(ManagedHostBuffer, ManagedHostBuffer)>),
    Slab(ManagedHostBuffer),
}
impl Archive {
    fn get(&self, g: Geometry, i: usize) -> (&[u8], &[u8]) {
        match self {
            Self::PerLayer(pairs) => (pairs[i].0.as_ref(), pairs[i].1.as_ref()),
            Self::Slab(buffer) => {
                let o = i * g.stride;
                let bytes = buffer.as_ref();
                (
                    &bytes[o..o + g.codes],
                    &bytes[o + g.scale_offset..o + g.scale_offset + g.scales],
                )
            }
        }
    }
}

fn archive(
    host: &Host<'_>,
    g: Geometry,
    slab: bool,
    t: &mut Timings,
    mut read: impl FnMut(usize, &mut [u8], &mut [u8], &mut Timings) -> Result<()>,
) -> Result<Archive> {
    if slab {
        let slab = host.allocate(g.slab, t)?;
        let mut slab = host.pin(slab, t)?;
        for (i, layer) in slab.as_mut().chunks_exact_mut(g.stride).enumerate() {
            let (codes, scales) = layer.split_at_mut(g.scale_offset);
            read(i, &mut codes[..g.codes], &mut scales[..g.scales], t)?;
        }
        Ok(Archive::Slab(slab))
    } else {
        let mut layers = Vec::with_capacity(g.layers);
        for i in 0..g.layers {
            let mut codes = host.allocate(g.codes, t)?;
            let mut scales = host.allocate(g.scales, t)?;
            read(i, codes.as_mut(), scales.as_mut(), t)?;
            layers.push((host.pin(codes, t)?, host.pin(scales, t)?));
        }
        Ok(Archive::PerLayer(layers))
    }
}

pub(super) fn run() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let [mode, rows, width, layers, limit_mib, touch] = args.as_slice() else {
        return Err("usage: qualify_pose_archive_slab per-layer|slab|slab-async ROWS WIDTH LAYERS HOST_LIMIT_MIB demand|pretouch".into());
    };
    let slab = match mode.as_str() {
        "per-layer" => false,
        "slab" | "slab-async" => true,
        _ => return Err("unknown registration mode".into()),
    };
    let pretouch = match touch.as_str() {
        "demand" => false,
        "pretouch" => true,
        _ => return Err("unknown first-touch mode".into()),
    };
    let async_publication = mode == "slab-async";
    let limit = limit_mib
        .parse::<usize>()?
        .checked_mul(1 << 20)
        .ok_or("host limit overflow")?;
    let page = CudaDeviceRuntime::pinned_weight_upload_alignment()?;
    let g = Geometry::new(rows.parse()?, width.parse()?, layers.parse()?)?;
    let account = HostMemoryAccount::with_allocation_alignment(
        HostMemoryLimits::new(
            limit,
            HostMemoryClassLimits {
                input_preprocess_bytes: limit,
                weight_backing_bytes: 0,
                transfer_staging_bytes: 0,
                output_bytes: 0,
            },
        )?,
        page,
    )?;
    let physical = if slab {
        account.backing_bytes(g.slab)?
    } else {
        account
            .backing_bytes(g.codes)?
            .checked_add(account.backing_bytes(g.scales)?)
            .and_then(|bytes| bytes.checked_mul(g.layers))
            .ok_or("window registration size overflow")?
    };
    if physical > limit {
        return Err(format!("requires {physical} charged bytes, host limit {limit}").into());
    }
    let ctx = CudaContext::new(0)?;
    let stream = ctx.new_stream()?;
    let transfer = Transfer {
        stream: stream.clone(),
        start: ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?,
        stop: ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?,
    };
    let runtime = CudaDeviceRuntime::new_tensor_eager_with_options(
        CudaTensorRuntimeConfig {
            device: cuda_tensor_runtime_config(
                0,
                DeviceId::new("device.cuda.pose_archive.fixture")?,
            )?,
            usable_memory_bytes: 1 << 30,
            bootstrap_memory_bytes: 256 << 20,
            stream_memory_bytes: 16 << 20,
            maximum_streams: 2,
            maximum_in_flight_per_stream: 1,
            maximum_commands_per_submission: 16,
            opaque_memory_profile: "qualification.pose_archive".into(),
        },
        CudaTensorRuntimeOptions {
            pinned_weight_upload: Some(CudaPinnedWeightUploadConfig {
                minimum_allocation_bytes: page,
                maximum_allocation_bytes: page.try_into()?,
                maximum_registered_bytes: (page * 2).try_into()?,
            }),
            pinned_tensor_input_bytes: Some(limit.try_into()?),
            ..Default::default()
        },
    )?;
    let host = Host {
        account,
        runtime: &runtime,
        page,
        pretouch,
    };
    let layer_bytes = g.codes + g.scales;
    let mut expected = Vec::with_capacity(layer_bytes);
    expected.extend((0..g.codes).map(|i| (i ^ (i >> 7) ^ (i >> 19)).wrapping_mul(73) as u8));
    for i in 0..g.rows {
        expected.extend_from_slice(&(0.001_f32 + (i % 251) as f32 / 1024.).to_le_bytes());
    }
    let marker_words = (0..g.layers).flat_map(|i| g.marker(i)).collect::<Vec<_>>();
    let markers = stream.clone_htod(&marker_words)?;
    let mut gpu = stream.clone_htod(&expected)?;
    let (ptr, _gpu) = gpu.device_ptr_mut(&stream);
    let (marker, _markers) = markers.device_ptr(&stream);
    stream.synchronize()?;
    let mut t = Timings::default();
    let all = Instant::now();
    let store = archive(&host, g, slab, &mut t, |i, codes, scales, t| {
        let wall = Instant::now();
        let elapsed = transfer.measure(|| {
            transfer.device_copy(marker + (8 * i) as u64, ptr, 4)?;
            transfer.device_copy(marker + (8 * i + 4) as u64, ptr + g.codes as u64, 4)?;
            if async_publication {
                transfer.read(ptr, codes)?;
                transfer.read(ptr + g.codes as u64, scales)
            } else {
                stream.synchronize()?;
                Transfer::read_sync(ptr, codes)?;
                Transfer::read_sync(ptr + g.codes as u64, scales)
            }
        })?;
        t.cold += wall.elapsed();
        t.cold_event_ms += elapsed;
        Ok(())
    })?;
    let cold_lifecycle = all.elapsed();
    let registered = runtime
        .pinned_host_registered_bytes()
        .ok_or("missing pin registry")?;
    let allocated = host.account.usage()?.committed_bytes();
    if registered != physical || registered != allocated {
        return Err(format!(
            "expected {physical} bytes, registry {registered}, account {allocated}"
        )
        .into());
    }
    for layer in 0..g.layers {
        let (codes, scales) = store.get(g, layer);
        let wall = Instant::now();
        t.hot_event_ms += transfer.measure(|| {
            transfer.write(codes, ptr)?;
            transfer.write(scales, ptr + g.codes as u64)
        })?;
        t.hot += wall.elapsed();
    }
    // Verify separately from cache timing. Upload each retained slice, read
    // back the entire GPU layer and compare both ports against their source.
    let before_verify = all.elapsed();
    let verify = Instant::now();
    let mut returned = vec![0; layer_bytes];
    for layer in 0..g.layers {
        let (codes, scales) = store.get(g, layer);
        transfer.measure(|| {
            // The return buffer is the original source allocation. Poison it
            // here so its previous data cannot hide a missing H2D transfer.
            unsafe { sys::cuMemsetD8Async(ptr, 0xa5, layer_bytes, stream.cu_stream()).result()? };
            transfer.write(codes, ptr)?;
            transfer.write(scales, ptr + g.codes as u64)?;
            transfer.read(ptr, &mut returned)
        })?;
        let [code, scale] = g.marker(layer);
        expected[..4].copy_from_slice(&code.to_le_bytes());
        expected[g.codes..g.codes + 4].copy_from_slice(&scale.to_le_bytes());
        if returned != expected {
            let i = returned
                .iter()
                .zip(&expected)
                .position(|(a, b)| a != b)
                .unwrap();
            return Err(format!("roundtrip mismatch layer {layer} byte {i}").into());
        }
    }
    let verified = verify.elapsed();
    let retire = Instant::now();
    drop(store);
    let retired = retire.elapsed();
    if runtime.pinned_host_registered_bytes() != Some(0)
        || host.account.usage()?.committed_bytes() != 0
    {
        return Err("retirement retained backing or registered capacity".into());
    }
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    let registration_extent = registered - (page - 1) * t.registers;
    println!(
        "{}",
        json!({"mode":mode,"cold_copy":if async_publication {"cuMemcpyDtoHAsync_v2"} else {"cuMemcpyDtoH_v2"},"first_touch_mode":touch,"rows":g.rows,"width":g.width,"layers":g.layers,"logical_bytes":g.payload,
            "diagnostic_host_layer_bytes":layer_bytes, "registration_page":page,"packed_layer_stride":g.stride,"native_registered_span_bytes":registration_extent,"host_limit_bytes":limit,"registry_peak_bytes":registered,"charged_peak_bytes":allocated,"registered_after_retire":0,
        "register_calls":t.registers,"first_touch_ms":ms(t.touch),"allocation_ms":ms(t.alloc),"register_ms":ms(t.pin),
        "cold_d2h_fenced_wall_ms":ms(t.cold),"cold_d2h_with_device_marker_event_ms":t.cold_event_ms,"cold_archive_wall_ms":ms(cold_lifecycle),
        "hot_h2d_fenced_wall_ms":ms(t.hot),"hot_h2d_event_ms":t.hot_event_ms,"retire_ms":ms(retired),"lifecycle_excluding_verification_ms":ms(before_verify+retired),
        "verified_roundtrip_bytes":g.payload,"verification_ms":ms(verified),"total_including_verification_ms":ms(all.elapsed())})
    );
    Ok(())
}
