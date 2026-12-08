use super::*;

pub(super) struct Scratch {
    ids: u64,
    coeffs: u64,
    router: u64,
    shared_gate: u64,
    shared_up: u64,
    shared_act: u64,
    shared_down: u64,
    gate: u64,
    up: u64,
    down: u64,
    packed: u64,
    scales: u64,
    pub(super) end: u64,
}
impl Scratch {
    pub(super) fn new(g: Geometry, tokens: u64, base: u64) -> Result<Self, String> {
        let (e, k, h, i, s) = (g.e as u64, g.k as u64, g.h as u64, g.i as u64, g.s as u64);
        let mut cursor = base;
        // Pad each region's per-token allowance. This keeps every cuBLAS
        // destination aligned even for a single odd-sized expert/token batch.
        let mut take = |dims: &[u64]| -> Result<u64, String> {
            let start = cursor;
            let n = dims
                .iter()
                .try_fold(1u64, |a, b| a.checked_mul(*b))
                .and_then(|n| n.checked_add(15))
                .and_then(|n| (n & !15).checked_mul(tokens))
                .ok_or("MoE scratch size overflow")?;
            cursor = cursor
                .checked_add(n)
                .ok_or("MoE scratch address overflow")?;
            Ok(start)
        };
        let ids = take(&[k, 4])?;
        let coeffs = take(&[k, 2])?;
        let router = take(&[e, 2])?;
        let shared_gate = take(&[2])?;
        let shared_up = take(&[2, s, 2])?;
        let shared_act = take(&[s, 2])?;
        let shared_down = take(&[h, 2])?;
        let gate = take(&[k, i, 2])?;
        let up = take(&[k, i, 2])?;
        let down = take(&[k, h, 2])?;
        let (packed, scales) = if g.weights == Weights::Packed {
            let w = h.max(i);
            (take(&[k, w / 2])?, take(&[k, w / 16, 4])?)
        } else {
            (0, 0)
        };
        Ok(Self {
            ids,
            coeffs,
            router,
            shared_gate,
            shared_up,
            shared_act,
            shared_down,
            gate,
            up,
            down,
            packed,
            scales,
            end: cursor,
        })
    }
}

type LaunchResult = Result<(), CudaDeviceRuntimeError>;

fn grid(elements: u64, threads_per_element: u64) -> Result<LaunchConfig, CudaDeviceRuntimeError> {
    let blocks = elements
        .checked_mul(threads_per_element)
        .map(|n| n.div_ceil(256))
        .filter(|&n| n > 0 && n <= i32::MAX as u64)
        .ok_or_else(|| CudaDeviceRuntimeError::contract("MoE launch grid exceeds device limits"))?;
    Ok(LaunchConfig {
        grid_dim: (blocks as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    })
}

fn swiglu(
    stream: &CudaStream,
    k: &Kernels,
    gate: u64,
    up: u64,
    out: u64,
    width: i32,
    stride: u64,
    count: u64,
) -> LaunchResult {
    let mut l = stream.launch_builder(&k.swiglu);
    l.arg(&gate)
        .arg(&up)
        .arg(&out)
        .arg(&width)
        .arg(&stride)
        .arg(&count);
    unsafe { l.launch(grid(count, 1)?) }
        .map_err(|e| CudaDeviceRuntimeError::driver("MoE SwiGLU", e))?;
    Ok(())
}

struct Matrix {
    values: u64,
    block_scales: u64,
    weight_global: u64,
    input_global: u64,
    expert_stride: u64,
}
impl Matrix {
    fn validate_fragments(&self) -> LaunchResult {
        if self.values % 16 != 0 || self.block_scales % 4 != 0 {
            return Err(CudaDeviceRuntimeError::contract(
                "unaligned native NVFP4 weight fragments",
            ));
        }
        Ok(())
    }

    fn dense(values: u64, stride: u64) -> Self {
        Self {
            values,
            block_scales: 0,
            weight_global: 0,
            input_global: 0,
            expert_stride: stride,
        }
    }
    fn packed(weights: &[u64], base: usize, stride: u64) -> Self {
        Self {
            values: weights[base],
            block_scales: weights[base + 1],
            weight_global: weights[base + 2],
            input_global: weights[base + 3],
            expert_stride: stride,
        }
    }
}

/// Quantize one row per input token when calibration is uniform, otherwise one
/// row per route using the originally selected expert's calibration scalar.
fn quantize(
    stream: &CudaStream,
    k: &Kernels,
    raw_scales: bool,
    s: &Scratch,
    input: u64,
    global: u64,
    width: i32,
    routes_per_input: i32,
    rows: u64,
) -> LaunchResult {
    let elements = rows * width as u64;
    // Each vector lane reads eight BF16 values and writes a packed 32-bit word.
    // The scalar kernel wins for small matrices, including ordinary decode.
    let (kernel, lanes) = if let Some(native) = k.native.as_ref().filter(|_| {
        raw_scales && elements >= 262_144 && width % 16 == 0 && input % 16 == 0 && s.packed % 4 == 0
    }) {
        (&native.quant_raw_vector, elements / 8)
    } else if raw_scales {
        (&k.quant_raw, elements)
    } else {
        (&k.quant, elements)
    };
    let mut l = stream.launch_builder(kernel);
    l.arg(&input)
        .arg(&s.ids)
        .arg(&global)
        .arg(&s.packed)
        .arg(&s.scales)
        .arg(&width)
        .arg(&routes_per_input)
        .arg(&elements);
    unsafe { l.launch(grid(lanes, 1)?) }
        .map_err(|e| CudaDeviceRuntimeError::driver("quantize selected expert activations", e))?;
    Ok(())
}
struct ExpertProjection {
    input: u64,
    output: u64,
    width: i32,
    out_width: i32,
    routes_per_input: i32,
}

#[derive(Clone, Copy)]
struct GroupedRoutes {
    owners: u64,
    routes: u64,
    tiles: i32,
    layout: RouteGroup,
}

impl GroupedRoutes {
    fn build(
        stream: &CudaStream,
        kernels: &Kernels,
        scratch: &Scratch,
        (layout, tiles): (RouteGroup, i32),
        routes: u64,
        experts: i32,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        let groups = Self {
            owners: scratch.router,
            routes: scratch.router + tiles as u64 * 4,
            tiles,
            layout,
        };
        let count = i32::try_from(routes)
            .map_err(|_| CudaDeviceRuntimeError::contract("MoE grouped route count overflow"))?;
        let kernel = match layout {
            RouteGroup::Pairs => &kernels.group_pairs,
            RouteGroup::Mma16 | RouteGroup::Native16 => &kernels.group_routes,
            RouteGroup::Native8 => &kernels.group_native,
        };
        let mut l = stream.launch_builder(kernel);
        l.arg(&scratch.ids)
            .arg(&groups.owners)
            .arg(&groups.routes)
            .arg(&count)
            .arg(&experts)
            .arg(&tiles);
        unsafe { l.launch(grid(256, 1)?) }
            .map_err(|e| CudaDeviceRuntimeError::driver("group selected expert routes", e))?;
        Ok(groups)
    }
}

#[derive(Clone, Copy, Default)]
struct ActivationPack {
    reuse: bool,
    per_token: bool,
}
impl ExpertProjection {
    fn run(
        &self,
        stream: &CudaStream,
        k: &Kernels,
        s: &Scratch,
        weights: Matrix,
        routes: u64,
        packed: bool,
        fragments: bool,
        groups: Option<GroupedRoutes>,
        activation: ActivationPack,
    ) -> LaunchResult {
        // Byte-aligned checkpoint views remain valid. Vectorized word loads in
        // the pair and native kernels require their stronger alignment here.
        if fragments {
            weights.validate_fragments()?;
        }
        let groups = groups.filter(|groups| match groups.layout {
            RouteGroup::Pairs => weights.values % 8 == 0,
            RouteGroup::Native8 | RouteGroup::Native16 => {
                (weights.values | weights.block_scales) % 4 == 0
            }
            RouteGroup::Mma16 => true,
        });
        let use_native = groups.is_some_and(|g| g.layout.is_native());
        if packed && !activation.reuse {
            let (rows, input_routes) = if activation.per_token {
                (routes / self.routes_per_input as u64, 1)
            } else {
                (routes, self.routes_per_input)
            };
            quantize(
                stream,
                k,
                use_native,
                s,
                self.input,
                weights.input_global,
                self.width,
                input_routes,
                rows,
            )?;
        }
        if let Some(groups) = groups {
            let width = self.out_width as u64;
            let (kernel, stripes) = match groups.layout {
                RouteGroup::Pairs => (&k.project_pairs, width.div_ceil(8)),
                RouteGroup::Mma16 => (&k.project_grouped, width.div_ceil(64)),
                RouteGroup::Native8 | RouteGroup::Native16 => (
                    {
                        let native = k.native.as_ref().ok_or_else(|| {
                            CudaDeviceRuntimeError::contract("native MoE projection unavailable")
                        })?;
                        if groups.layout == RouteGroup::Native16 {
                            &native.fragments16
                        } else if activation.per_token {
                            &native.token_fragments
                        } else if fragments {
                            &native.fragments
                        } else {
                            &native.row_major
                        }
                    },
                    width.div_ceil(32),
                ),
            };
            let mut l = stream.launch_builder(kernel);
            l.arg(&groups.owners)
                .arg(&groups.routes)
                .arg(&weights.values)
                .arg(&weights.block_scales)
                .arg(&weights.weight_global)
                .arg(&s.packed)
                .arg(&s.scales);
            if groups.layout != RouteGroup::Mma16 {
                l.arg(&weights.input_global);
            }
            l.arg(&self.output).arg(&self.width).arg(&self.out_width);
            if activation.per_token {
                l.arg(&self.routes_per_input);
            }
            unsafe { l.launch(grid(stripes * groups.tiles as u64, 256)?) }
                .map_err(|e| CudaDeviceRuntimeError::driver("project grouped expert routes", e))?;
            return Ok(());
        }
        let elements = routes * self.out_width as u64;
        let packed = if fragments { 2 } else { packed as i32 };
        let packed = if activation.per_token {
            -packed
        } else {
            packed
        };
        let mut l = stream.launch_builder(&k.project);
        l.arg(&self.input)
            .arg(&s.ids)
            .arg(&weights.values)
            .arg(&weights.block_scales)
            .arg(&weights.weight_global)
            .arg(&s.packed)
            .arg(&s.scales)
            .arg(&self.output)
            .arg(&packed)
            .arg(&self.width)
            .arg(&self.out_width)
            .arg(&self.routes_per_input)
            .arg(&weights.expert_stride)
            .arg(&elements);
        unsafe { l.launch(grid(elements, 32)?) }
            .map_err(|e| CudaDeviceRuntimeError::driver("project selected experts", e))?;
        Ok(())
    }
}

fn gate_up_swiglu(
    stream: &CudaStream,
    k: &Kernels,
    s: &Scratch,
    g: Geometry,
    groups: Option<GroupedRoutes>,
    input: u64,
    tokens: u64,
    gate: Matrix,
    up: Matrix,
) -> LaunchResult {
    gate.validate_fragments()?;
    up.validate_fragments()?;
    quantize(
        stream,
        k,
        groups.is_some(),
        s,
        input,
        gate.input_global,
        g.h,
        1,
        tokens,
    )?;
    let Some(groups) = groups else {
        let elements = tokens * g.k as u64 * g.i as u64;
        let mut l = stream.launch_builder(&k.scalar_gate_up);
        l.arg(&s.ids)
            .arg(&gate.values)
            .arg(&gate.block_scales)
            .arg(&gate.weight_global)
            .arg(&up.values)
            .arg(&up.block_scales)
            .arg(&up.weight_global)
            .arg(&s.packed)
            .arg(&s.scales)
            .arg(&s.gate)
            .arg(&g.h)
            .arg(&g.i)
            .arg(&g.k)
            .arg(&elements);
        unsafe { l.launch(grid(elements, 32)?) }
            .map_err(|e| CudaDeviceRuntimeError::driver("scalar NVFP4 gate/up SwiGLU", e))?;
        return Ok(());
    };
    let native = k
        .native
        .as_ref()
        .ok_or_else(|| CudaDeviceRuntimeError::contract("missing native gate/up projection"))?;
    let kernel = if groups.layout == RouteGroup::Native16 {
        &native.gate_up16_swiglu
    } else {
        &native.gate_up_swiglu
    };
    let mut l = stream.launch_builder(kernel);
    l.arg(&groups.owners)
        .arg(&groups.routes)
        .arg(&gate.values)
        .arg(&gate.block_scales)
        .arg(&gate.weight_global)
        .arg(&up.values)
        .arg(&up.block_scales)
        .arg(&up.weight_global)
        .arg(&s.packed)
        .arg(&s.scales)
        .arg(&gate.input_global)
        .arg(&s.gate)
        .arg(&g.h)
        .arg(&g.i)
        .arg(&g.k);
    let blocks = (g.i as u64).div_ceil(32) * groups.tiles as u64;
    unsafe { l.launch(grid(blocks, 256)?) }
        .map_err(|e| CudaDeviceRuntimeError::driver("native NVFP4 gate/up SwiGLU", e))?;
    Ok(())
}

pub(super) struct Ports {
    pub(super) input: u64,
    pub(super) output: u64,
    pub(super) scratch: u64,
    pub(super) scratch_bytes: u64,
}

pub(super) fn run(
    k: &Kernels,
    stream: &CudaStream,
    blas: &CudaBlas,
    b: &[u64],
    ports: Ports,
    g: Geometry,
    rows: i32,
) -> LaunchResult {
    let n = rows as u64;
    let routes = n * g.k as u64;
    let base = g.weights.shared_gate() as usize;
    let x = ports.input;
    let y = ports.output;
    let s = Scratch::new(g, n, ports.scratch).map_err(CudaDeviceRuntimeError::contract)?;
    if s.end - ports.scratch > ports.scratch_bytes {
        return Err(CudaDeviceRuntimeError::contract(
            "insufficient admitted MoE scratch",
        ));
    }
    launch_gemm_bf16(blas, x, b[1], s.router, rows, g.e, g.h, "MoE router")?;
    let normalize = g.normalize as i32;
    let mut l = stream.launch_builder(&k.topk);
    l.arg(&s.router)
        .arg(&s.ids)
        .arg(&s.coeffs)
        .arg(&g.e)
        .arg(&g.k)
        .arg(&normalize)
        .arg(&rows);
    unsafe { l.launch(grid(n, 32)?) }
        .map_err(|e| CudaDeviceRuntimeError::driver("select top-k experts", e))?;
    let groups = g
        .grouped_tiles(rows, k.native.is_some())
        .map(|tiles| GroupedRoutes::build(stream, k, &s, tiles, routes, g.e))
        .transpose()?;
    launch_gemm_bf16(
        blas,
        x,
        b[base],
        s.shared_gate,
        rows,
        1,
        g.h,
        "shared expert gate",
    )?;
    launch_gemm_bf16(
        blas,
        x,
        b[base + 1],
        s.shared_up,
        rows,
        2 * g.s,
        g.h,
        "shared expert gate/up",
    )?;
    swiglu(
        stream,
        k,
        s.shared_up,
        s.shared_up + g.s as u64 * 2,
        s.shared_act,
        g.s,
        g.s as u64 * 2,
        n * g.s as u64,
    )?;
    launch_gemm_bf16(
        blas,
        s.shared_act,
        b[base + 2],
        s.shared_down,
        rows,
        g.h,
        g.s,
        "shared expert down",
    )?;

    let size = g.i as u64 * g.h as u64;
    let packed = g.weights == Weights::Packed;
    let (gate, up, down) = if packed {
        (
            Matrix::packed(b, 2, size),
            Matrix::packed(b, 6, size),
            Matrix::packed(b, 10, size),
        )
    } else {
        (
            Matrix::dense(b[2], 2 * size),
            Matrix::dense(b[2] + 2 * size, 2 * size),
            Matrix::dense(b[3], size),
        )
    };
    if g.fused_gate_up(groups.map(|batch| batch.layout), rows) {
        gate_up_swiglu(stream, k, &s, g, groups, x, n, gate, up)?;
    } else {
        let shared = g.shared_pack(groups.map(|group| group.layout));
        for (matrix, output, second) in [(gate, s.gate, false), (up, s.up, true)] {
            let activation = ActivationPack {
                reuse: shared.is_some() && second,
                per_token: shared == Some(Nvfp4GateUpCalibration::Uniform),
            };
            ExpertProjection {
                input: x,
                output,
                width: g.h,
                out_width: g.i,
                routes_per_input: g.k,
            }
            .run(
                stream,
                k,
                &s,
                matrix,
                routes,
                packed,
                g.fragments,
                groups,
                activation,
            )?;
        }
        swiglu(
            stream,
            k,
            s.gate,
            s.up,
            s.gate,
            g.i,
            g.i as u64,
            routes * g.i as u64,
        )?;
    }
    ExpertProjection {
        input: s.gate,
        output: s.down,
        width: g.i,
        out_width: g.h,
        routes_per_input: 1,
    }
    .run(
        stream,
        k,
        &s,
        down,
        routes,
        packed,
        g.fragments,
        groups,
        ActivationPack::default(),
    )?;
    let count = n * g.h as u64;
    let mut l = stream.launch_builder(&k.combine);
    l.arg(&s.down)
        .arg(&s.coeffs)
        .arg(&s.shared_down)
        .arg(&s.shared_gate)
        .arg(&y)
        .arg(&g.k)
        .arg(&g.h)
        .arg(&count);
    unsafe { l.launch(grid(count, 1)?) }.map_err(|e| {
        CudaDeviceRuntimeError::driver("combine routed and gated shared experts", e)
    })?;
    Ok(())
}
