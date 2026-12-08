use super::*;

// All pointwise kernels address a flat row-major span. The one-block
// normalization kernel uses exactly this many entries in shared memory.
const THREADS: u32 = 256;

fn grid(blocks: u64) -> Result<LaunchConfig, CudaDeviceRuntimeError> {
    if blocks == 0 || blocks > i32::MAX as u64 {
        return Err(CudaDeviceRuntimeError::contract(
            "hyper-connection launch grid out of range",
        ));
    }
    Ok(LaunchConfig {
        grid_dim: (blocks as u32, 1, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
    })
}

pub(super) fn residual(
    op: HyperConnectionOp,
    k: &Kernels,
    stream: &CudaStream,
    b: &[CudaBufferRegion],
    g: Geometry,
    rows: i32,
) -> Result<(), CudaDeviceRuntimeError> {
    let count = rows as u64 * g.hyper as u64;
    let config = grid(count.div_ceil(u64::from(THREADS)))?;
    let input = b[0].device_ptr();
    let output = b[1].device_ptr();
    if op == HyperConnectionOp::Expand {
        let mut launch = stream.launch_builder(&k.expand);
        launch
            .arg(&input)
            .arg(&output)
            .arg(&g.width)
            .arg(&g.streams)
            .arg(&count);
        unsafe { launch.launch(config) }
            .map_err(|e| CudaDeviceRuntimeError::driver("expand residual streams", e))?;
    } else {
        let block = b[2].device_ptr();
        let gates = b[3].device_ptr();
        let mut launch = stream.launch_builder(&k.apply);
        launch
            .arg(&input)
            .arg(&block)
            .arg(&gates)
            .arg(&output)
            .arg(&g.width)
            .arg(&g.streams)
            .arg(&count);
        unsafe { launch.launch(config) }
            .map_err(|e| CudaDeviceRuntimeError::driver("apply hyper-connection residual", e))?;
    }
    Ok(())
}

fn activate(
    stream: &CudaStream,
    kernel: &CudaFunction,
    ptr: u64,
    streams: i32,
    count: u64,
) -> Result<(), CudaDeviceRuntimeError> {
    let mut launch = stream.launch_builder(kernel);
    launch.arg(&ptr).arg(&streams).arg(&count);
    unsafe { launch.launch(grid(count.div_ceil(u64::from(THREADS)))?) }
        .map_err(|e| CudaDeviceRuntimeError::driver("activate hyper-connection gates", e))?;
    Ok(())
}

pub(super) fn mix(
    k: &Kernels,
    stream: &CudaStream,
    blas: &CudaBlas,
    b: &[CudaBufferRegion],
    g: Geometry,
    rows: i32,
) -> Result<(), CudaDeviceRuntimeError> {
    let n = rows as u64;
    let hyper_bytes = n * g.hyper as u64 * 2;
    let scratch = &b[5];
    if g.scratch_per_row()
        .checked_mul(n)
        .is_none_or(|bytes| bytes > scratch.length_bytes())
    {
        return Err(CudaDeviceRuntimeError::contract(
            "insufficient admitted hyper-connection scratch",
        ));
    }
    let norm = scratch.device_ptr();
    let logits = norm.checked_add(hyper_bytes).ok_or_else(|| {
        CudaDeviceRuntimeError::contract("hyper-connection logits pointer overflow")
    })?;
    let lowrank = logits.checked_add(hyper_bytes).ok_or_else(|| {
        CudaDeviceRuntimeError::contract("hyper-connection low-rank pointer overflow")
    })?;
    let x = b[0].device_ptr();
    let y = b[1].device_ptr();
    let gamma = b[2].device_ptr();
    let mut norm_launch = stream.launch_builder(&k.norm);
    norm_launch
        .arg(&x)
        .arg(&gamma)
        .arg(&norm)
        .arg(&g.width)
        .arg(&g.streams)
        .arg(&g.epsilon);
    unsafe { norm_launch.launch(grid(n * g.streams as u64)?) }
        .map_err(|e| CudaDeviceRuntimeError::driver("normalize residual streams", e))?;
    launch_gemm_bf16(
        blas,
        norm,
        b[3].device_ptr(),
        lowrank,
        rows,
        g.rank,
        g.hyper,
        "hyper-connection down projection",
    )?;
    activate(stream, &k.silu, lowrank, g.streams, n * g.rank as u64)?;
    launch_gemm_bf16(
        blas,
        lowrank,
        b[4].device_ptr(),
        logits,
        rows,
        g.hyper,
        g.rank,
        "hyper-connection up projection",
    )?;
    let count = n * g.width as u64;
    let mut mix_launch = stream.launch_builder(&k.mix);
    mix_launch
        .arg(&norm)
        .arg(&logits)
        .arg(&y)
        .arg(&g.width)
        .arg(&g.streams)
        .arg(&count);
    unsafe { mix_launch.launch(grid(count.div_ceil(u64::from(THREADS)))?) }
        .map_err(|e| CudaDeviceRuntimeError::driver("mix residual streams", e))?;
    if let [inject_weight, gate] = &b[6..] {
        launch_gemm_bf16(
            blas,
            norm,
            inject_weight.device_ptr(),
            gate.device_ptr(),
            rows,
            g.streams,
            g.hyper,
            "hyper-connection injection projection",
        )?;
        activate(
            stream,
            &k.gate,
            gate.device_ptr(),
            g.streams,
            n * g.streams as u64,
        )?;
    }
    Ok(())
}
