use super::*;

fn grid(blocks: u64) -> Result<LaunchConfig, CudaDeviceRuntimeError> {
    if blocks == 0 || blocks > i32::MAX as u64 {
        return Err(CudaDeviceRuntimeError::contract(
            "QSA index launch exceeds CUDA grid",
        ));
    }
    Ok(LaunchConfig {
        grid_dim: (blocks as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    })
}

pub(super) fn batch(
    k: &Kernels,
    s: &CudaStream,
    blas: &CudaBlas,
    b: &[CudaBufferRegion],
    g: Geometry,
    total: i32,
    packed: bool,
    seqs: &[Sequence],
) -> Result<(), CudaDeviceRuntimeError> {
    let scratch = &b[3];
    let bytes = (total as u64)
        .checked_mul(g.scratch_per_row())
        .ok_or_else(|| CudaDeviceRuntimeError::contract("QSA index scratch overflows"))?;
    if bytes > scratch.length_bytes() || scratch.device_ptr().checked_add(bytes).is_none() {
        return Err(CudaDeviceRuntimeError::contract(
            "QSA index scratch outside admitted region",
        ));
    }
    let score_base = scratch.device_ptr();
    let qk_base = score_base + total as u64 * g.groups as u64 * 4;
    let [w, qnorm, knorm] = [b[0].device_ptr(), b[1].device_ptr(), b[2].device_ptr()];
    if packed {
        launch_gemm_bf16(
            blas,
            b[4].device_ptr(),
            w,
            qk_base,
            total,
            g.features,
            g.hidden,
            "QSA index QK projection",
        )?;
    }
    for &seq in seqs {
        let scores = score_base + seq.offset * g.groups as u64 * 4;
        let qk = qk_base + seq.offset * g.features as u64 * 2;
        let cache = b[seq.buffers + 1].device_ptr();
        let mask = b[seq.buffers + 2].device_ptr();
        let (offsets, anchor) = if g.mrope.is_some() {
            (
                b[seq.buffers + 3].device_ptr(),
                b[seq.buffers + 4].device_ptr(),
            )
        } else {
            (0, 0)
        };
        if !packed {
            launch_gemm_bf16(
                blas,
                b[seq.buffers].device_ptr(),
                w,
                qk,
                seq.rows,
                g.features,
                g.hidden,
                "QSA index QK projection",
            )?;
        }
        let new_groups = seq.new_groups(g);
        if new_groups > 0 {
            let mut k = s.launch_builder(&k.compress);
            k.arg(&qk)
                .arg(&knorm)
                .arg(&cache)
                .arg(&g.heads)
                .arg(&g.dim)
                .arg(&g.ratio)
                .arg(&g.rope)
                .arg(&seq.start)
                .arg(&g.theta)
                .arg(&g.eps);
            if let Some([height, width]) = &g.mrope {
                k.arg(&offsets).arg(&anchor).arg(height).arg(width);
            }
            unsafe { k.launch(grid(new_groups as u64)?) }
                .map_err(|e| CudaDeviceRuntimeError::driver("QSA index group pooling", e))?;
        }
        let tail = seq.tail_rows(g);
        if tail > 0 {
            let mut k = s.launch_builder(&k.tail);
            k.arg(&qk)
                .arg(&cache)
                .arg(&g.heads)
                .arg(&g.dim)
                .arg(&g.ratio)
                .arg(&seq.start)
                .arg(&seq.rows);
            if g.mrope.is_some() {
                k.arg(&offsets).arg(&anchor);
            }
            unsafe { k.launch(grid(tail as u64)?) }
                .map_err(|e| CudaDeviceRuntimeError::driver("QSA index raw key tail", e))?;
        }
        let group_budget = g.budget / g.ratio;
        let scored = seq.scored_rows(g);
        if scored > 0 {
            let first = seq.rows - scored;
            let first_position = seq.start + first;
            let qk_first = qk + first as u64 * g.features as u64 * 2;
            let first_offsets = offsets + first as u64 * 12;
            let mut prepare = s.launch_builder(&k.queries);
            prepare
                .arg(&qk_first)
                .arg(&qnorm)
                .arg(&g.heads)
                .arg(&g.dim)
                .arg(&g.rope)
                .arg(&first_position)
                .arg(&g.theta)
                .arg(&g.eps);
            if let Some([height, width]) = &g.mrope {
                prepare.arg(&first_offsets).arg(height).arg(width);
            }
            unsafe { prepare.launch(grid(scored as u64 * g.heads as u64)?) }.map_err(|e| {
                CudaDeviceRuntimeError::driver("QSA index query normalization and RoPE", e)
            })?;
            let mut score = s.launch_builder(&k.scores);
            score
                .arg(&qk)
                .arg(&cache)
                .arg(&scores)
                .arg(&g.heads)
                .arg(&g.dim)
                .arg(&g.ratio)
                .arg(&group_budget)
                .arg(&g.groups)
                .arg(&seq.start)
                .arg(&first)
                .arg(&scored);
            let blocks = (seq.complete(g) as u64).div_ceil(8) * scored as u64;
            unsafe { score.launch(grid(blocks)?) }
                .map_err(|e| CudaDeviceRuntimeError::driver("QSA index group scores", e))?;
        }
        let mut select = s.launch_builder(&k.select);
        select
            .arg(&scores)
            .arg(&mask)
            .arg(&g.ratio)
            .arg(&group_budget)
            .arg(&g.groups)
            .arg(&g.words)
            .arg(&seq.start);
        unsafe { select.launch(grid(seq.rows as u64)?) }
            .map_err(|e| CudaDeviceRuntimeError::driver("QSA index top-k group mask", e))?;
    }
    Ok(())
}
