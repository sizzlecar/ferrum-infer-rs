use super::*;

const THREADS: u32 = 256;
fn grid(blocks: u64) -> Result<LaunchConfig, CudaDeviceRuntimeError> {
    if blocks == 0 || blocks > i32::MAX as u64 {
        return Err(CudaDeviceRuntimeError::contract(
            "PLE launch grid out of range",
        ));
    }
    Ok(LaunchConfig {
        grid_dim: (blocks as u32, 1, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
    })
}

#[derive(Clone, Copy)]
struct Scratch {
    keys: u64,
    values: u64,
    normed: u64,
}

impl Scratch {
    fn new(
        buffer: &CudaBufferRegion,
        total: i32,
        g: Geometry,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        let rows = total as u64;
        let needed = rows
            .checked_mul(g.scratch_per_row())
            .ok_or_else(|| CudaDeviceRuntimeError::contract("PLE scratch overflows"))?;
        if needed > buffer.length_bytes() || buffer.device_ptr().checked_add(needed).is_none() {
            return Err(CudaDeviceRuntimeError::contract(
                "PLE scratch range exceeds the admitted region",
            ));
        }
        let keys = buffer.device_ptr();
        let values = keys + rows * g.hyper as u64 * 2;
        let normed = values + rows * g.width as u64 * 2;
        Ok(Self {
            keys,
            values,
            normed,
        })
    }
    fn at(self, row: u64, g: Geometry) -> Self {
        Self {
            keys: self.keys + row * g.hyper as u64 * 2,
            values: self.values + row * g.width as u64 * 2,
            normed: self.normed + row * g.hyper as u64 * 2,
        }
    }
}

fn project(
    k: &Kernels,
    stream: &CudaStream,
    blas: &CudaBlas,
    b: &[CudaBufferRegion],
    g: Geometry,
    rows: i32,
    x: u64,
    embedding: u64,
    s: Scratch,
) -> Result<(), CudaDeviceRuntimeError> {
    launch_gemm_bf16(
        blas,
        embedding,
        b[0].device_ptr(),
        s.keys,
        rows,
        g.hyper,
        g.embed,
        "PLE key projection",
    )?;
    launch_gemm_bf16(
        blas,
        embedding,
        b[1].device_ptr(),
        s.values,
        rows,
        g.width,
        g.embed,
        "PLE value projection",
    )?;
    let [nk, nq, nc] = [b[2].device_ptr(), b[3].device_ptr(), b[4].device_ptr()];
    let mut gate = stream.launch_builder(&k.gate);
    gate.arg(&x)
        .arg(&s.keys)
        .arg(&s.values)
        .arg(&nk)
        .arg(&nq)
        .arg(&nc)
        .arg(&s.normed)
        .arg(&g.width)
        .arg(&g.streams)
        .arg(&g.eps);
    unsafe { gate.launch(grid(rows as u64 * g.streams as u64)?) }
        .map_err(|e| CudaDeviceRuntimeError::driver("PLE normalized gates", e))?;
    Ok(())
}

pub(super) fn batch(
    k: &Kernels,
    stream: &CudaStream,
    blas: &CudaBlas,
    b: &[CudaBufferRegion],
    g: Geometry,
    total: i32,
    packed: bool,
    indirect: bool,
    seqs: &[Sequence],
) -> Result<(), CudaDeviceRuntimeError> {
    let scratch = Scratch::new(&b[6], total, g)?;
    if packed {
        project(
            k,
            stream,
            blas,
            b,
            g,
            total,
            b[7].device_ptr(),
            b[8].device_ptr(),
            scratch,
        )?;
    }
    let weight = b[5].device_ptr();
    if indirect {
        let residual = b[7].device_ptr();
        let output = b[9].device_ptr();
        let states = b[10].device_ptr();
        let count = total as u64 * g.hyper as u64;
        let mut decode = stream.launch_builder(&k.decode);
        decode
            .arg(&residual)
            .arg(&scratch.keys)
            .arg(&scratch.normed)
            .arg(&weight)
            .arg(&states)
            .arg(&output)
            .arg(&g.hyper)
            .arg(&g.taps)
            .arg(&g.dilation)
            .arg(&g.history)
            .arg(&count);
        unsafe { decode.launch(grid(count.div_ceil(u64::from(THREADS)))?) }
            .map_err(|e| CudaDeviceRuntimeError::driver("PLE packed decode history", e))?;
        return Ok(());
    }
    for seq in seqs {
        let s = scratch.at(seq.offset, g);
        let x = b[seq.region].device_ptr();
        let embedding = b[seq.region + 1].device_ptr();
        let out = b[seq.region + 2].device_ptr();
        let state = b[seq.region + 3].device_ptr();
        if !packed {
            project(k, stream, blas, b, g, seq.rows, x, embedding, s)?;
        }
        let count = seq.rows as u64 * g.hyper as u64;
        let mut conv = stream.launch_builder(&k.convolve);
        conv.arg(&x)
            .arg(&s.keys)
            .arg(&s.normed)
            .arg(&weight)
            .arg(&state)
            .arg(&out)
            .arg(&g.hyper)
            .arg(&g.taps)
            .arg(&g.dilation)
            .arg(&g.history)
            .arg(&count);
        unsafe { conv.launch(grid(count.div_ceil(u64::from(THREADS)))?) }
            .map_err(|e| CudaDeviceRuntimeError::driver("PLE dilated convolution", e))?;
        let mut commit = stream.launch_builder(&k.commit);
        commit
            .arg(&s.normed)
            .arg(&state)
            .arg(&g.hyper)
            .arg(&g.history)
            .arg(&seq.rows);
        unsafe { commit.launch(grid((g.hyper as u64).div_ceil(u64::from(THREADS)))?) }
            .map_err(|e| CudaDeviceRuntimeError::driver("PLE history commit", e))?;
    }
    Ok(())
}
