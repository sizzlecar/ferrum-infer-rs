//! Blackwell SM121a BF16 GDN prefill. The linked native package supplies only
//! device code. The owning CUDA context controls module lifetime and streams.
use super::*;
use cudarc::driver::{sys, DeviceRepr};

unsafe extern "C" {
    fn ferrum_flashinfer_gdn_sm121a_cubin_v1(bytes: *mut usize) -> *const u8;
}
const ENTRY: &str = concat!(
    "kernel_cutlass_kernel_flashinfergdn_kernelsdelta_rule_dsldelta_rule_sm120_",
    "FullyFusedDeltaRuleSm120_object_at__tensorptrf32gmemalign16o1_tensorptrf32gmemalign16o1_",
    "CopyAtom_ThrID10_TVLayout_0"
);
const SHARED: u32 = 100_608;

#[derive(Clone)]
pub(super) struct Functions {
    scan: CudaFunction,
    pack: CudaFunction,
    norm_pack: CudaFunction,
    unpack: CudaFunction,
    gated_output: CudaFunction,
    sms: u32,
}

#[repr(transparent)]
#[derive(Clone, Copy)]
struct TensorMap(sys::CUtensorMap);
// CUtensorMap is the driver's fixed CUDA kernel-parameter representation.
unsafe impl DeviceRepr for TensorMap {}

#[repr(C)]
#[derive(Clone, Copy)]
struct Tensor {
    address: u64,
    extent: i32,
    pad: i32,
}
unsafe impl DeviceRepr for Tensor {}
impl Tensor {
    fn new(address: u64, extent: i32) -> Self {
        Self {
            address,
            extent,
            pad: 0,
        }
    }
}

fn map(
    address: u64,
    heads: u32,
    rows: u32,
    output: bool,
) -> Result<TensorMap, CudaDeviceRuntimeError> {
    let mut descriptor = TensorMap(sys::CUtensorMap { opaque: [0; 16] });
    let shape = [128, u64::from(rows), u64::from(heads)];
    let strides = [u64::from(heads) * 256, 256];
    let tile = [if output { 16 } else { 64 }, 64, 1];
    let swizzle = if output {
        sys::CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B
    } else {
        sys::CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B
    };
    unsafe {
        sys::cuTensorMapEncodeTiled(
            &mut descriptor.0,
            sys::CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
            3,
            address as *mut _,
            shape.as_ptr(),
            strides.as_ptr(),
            tile.as_ptr(),
            [1, 1, 1].as_ptr(),
            sys::CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE,
            swizzle,
            sys::CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_NONE,
            sys::CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
    }
    .result()
    .map_err(|e| CudaDeviceRuntimeError::driver("encode GDN prefill tensor map", e))?;
    Ok(descriptor)
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Run {
    first_row: u64,
    rows: u64,
    first_sequence: usize,
    sequences: usize,
}

#[derive(Clone, Copy)]
pub(super) struct GatedOutput {
    pub z: u64,
    pub weight: u64,
    pub destination: u64,
}

pub(super) fn supports_shape(shape: CudaAttentionShape) -> bool {
    (
        shape.key_heads,
        shape.value_heads,
        shape.key_head_dim,
        shape.value_head_dim,
    ) == (16, 32, 128, 128)
}

// Each long request keeps the BF16 path it uses in isolation. Consecutive
// long requests can share one batched kernel even in a wave with short rows.
pub(super) fn runs(lengths: &[u64]) -> Vec<Run> {
    let mut result: Vec<Run> = Vec::new();
    let mut first_row = 0;
    for (sequence, &rows) in lengths.iter().enumerate() {
        if rows >= chunked_scan::MIN_PREFILL_TOKENS {
            if let Some(run) = result
                .last_mut()
                .filter(|r| r.first_sequence + r.sequences == sequence)
            {
                run.sequences += 1;
                run.rows += rows;
            } else {
                result.push(Run {
                    first_row,
                    rows,
                    first_sequence: sequence,
                    sequences: 1,
                });
            }
        }
        first_row += rows;
    }
    result
}

impl Functions {
    pub(super) fn new(
        runtime: &CudaDeviceRuntime,
        natural: &Arc<cudarc::driver::CudaModule>,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        let mut len = 0;
        let ptr = unsafe { ferrum_flashinfer_gdn_sm121a_cubin_v1(&mut len) };
        if ptr.is_null() || len == 0 || len > isize::MAX as usize {
            return Err(CudaDeviceRuntimeError::contract(
                "invalid linked GDN prefill module",
            ));
        }
        // The package export owns an immutable, statically linked byte array.
        let image = unsafe { std::slice::from_raw_parts(ptr, len) };
        let module = runtime
            .context()
            .load_module(Ptx::from_binary(image.to_vec()))
            .map_err(|e| CudaDeviceRuntimeError::driver("load GDN prefill cubin", e))?;
        let scan = load_function(&module, ENTRY, "fused BF16 GDN prefill")?;
        scan.set_attribute(
            sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            SHARED as i32,
        )
        .map_err(|e| CudaDeviceRuntimeError::driver("set GDN prefill shared memory", e))?;
        let sms = runtime
            .context()
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            .map_err(|e| CudaDeviceRuntimeError::driver("query GDN prefill multiprocessors", e))?
            as u32;
        Ok(Self {
            scan,
            sms,
            pack: load_function(
                natural,
                "gated_delta_pack_bf16_prefill",
                "pack fused GDN inputs",
            )?,
            norm_pack: load_function(
                natural,
                "gated_delta_norm_pack_bf16_prefill",
                "normalize and pack fused GDN inputs",
            )?,
            unpack: load_function(
                natural,
                "gated_delta_unpack_bf16_prefill",
                "unpack fused GDN outputs",
            )?,
            gated_output: load_function(
                natural,
                "gated_delta_finish_sigmoid_bf16_prefill",
                "normalize fused GDN output and commit its state",
            )?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch(
        &self,
        stream: &CudaStream,
        run: Run,
        shape: CudaAttentionShape,
        inputs: [u64; 5],
        bindings: u64,
        cu: u64,
        core: u64,
        scratch: u64,
        normalize_in_pack: bool,
        gated_output: Option<GatedOutput>,
    ) -> Result<(), CudaDeviceRuntimeError> {
        // The enclosing packed wave has already validated its i32 row and batch limits.
        let t = run.rows;
        let rows = t as i32;
        let sequences = run.sequences as i32;
        let row_pointer = |base, width| scratch_pointer(base, run.first_row * width * 4);
        let q = row_pointer(inputs[0], 2048)?;
        let k = row_pointer(inputs[1], 2048)?;
        let v = row_pointer(inputs[2], 4096)?;
        let g = row_pointer(inputs[3], 32)?;
        let beta = row_pointer(inputs[4], 32)?;
        let core = row_pointer(core, 4096)?;
        let bindings = scratch_pointer(
            bindings,
            run.first_sequence as u64 * STATE_BINDING_SLOT_BYTES,
        )?;
        let cu = scratch_pointer(cu, run.first_sequence as u64 * 4)?;
        // Every participant contributes at least 256 rows, sufficient for its
        // final state in K and its initial state plus local row bounds in core.
        let local_bounds = scratch_pointer(core, run.sequences as u64 * 32 * 128 * 128 * 4)?;
        let first_row = run.first_row as i32;
        let words = rows
            .checked_mul(32)
            .ok_or_else(|| CudaDeviceRuntimeError::contract("fused GDN gate extent overflow"))?;
        let blocks = u32::try_from(t * 16)
            .map_err(|_| CudaDeviceRuntimeError::contract("fused GDN conversion grid overflow"))?;
        let grid = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // QKVZBA is dead after the convolution. Its 12,352 BF16 columns cover
        // packed Q/K/V/output and 32 F32 linear gates with no extra allocation.
        let packed = qkv_regions(scratch, t)?;
        // Once inputs are packed, the old key buffer holds the final [32,128,128]
        // FP32 state and the old value buffer holds three 128-byte TMA maps per SM.
        // The 256-row selection bound guarantees the full state fits in key.
        let map0 = v
            .checked_next_multiple_of(128)
            .ok_or_else(|| CudaDeviceRuntimeError::contract("GDN TMA alignment overflow"))?;
        let map1 = scratch_pointer(map0, u64::from(self.sms) * 128)?;
        let map_end = scratch_pointer(map0, u64::from(self.sms) * 384)?;
        if map_end > scratch_pointer(v, t * 4096 * 4)? {
            return Err(CudaDeviceRuntimeError::contract(
                "fused GDN TMA workspace exceeds admitted value buffer",
            ));
        }
        let maps = [
            map(packed[0], 16, rows as u32, false)?,
            map(packed[1], 16, rows as u32, false)?,
            map(packed[2], 32, rows as u32, false)?,
            map(packed[3], 32, rows as u32, true)?,
        ];
        let pack_function = if normalize_in_pack {
            &self.norm_pack
        } else {
            &self.pack
        };
        let mut pack = stream.launch_builder(pack_function);
        pack.arg(&q)
            .arg(&k)
            .arg(&v)
            .arg(&g)
            .arg(&bindings)
            .arg(&scratch)
            .arg(&packed[4])
            .arg(&core)
            .arg(&rows)
            .arg(&sequences)
            .arg(&cu)
            .arg(&local_bounds)
            .arg(&first_row);
        let mut pack_grid = grid;
        if normalize_in_pack {
            pack.arg(&GDN_QK_NORM_EPSILON);
            pack_grid.block_dim.0 = 128;
        }
        unsafe { pack.launch(pack_grid) }
            .map_err(|e| CudaDeviceRuntimeError::driver("pack GDN prefill inputs", e))?;
        let tensors = [
            Tensor::new(packed[4], words),
            Tensor::new(beta, words),
            Tensor::new(k, sequences),
            Tensor::new(core, sequences),
            Tensor::new(map0, (self.sms * 128) as i32),
            Tensor::new(map1, (self.sms * 256) as i32),
            Tensor::new(local_bounds, sequences + 1),
        ];
        let mut scan = stream.launch_builder(&self.scan);
        scan.arg(&tensors[0]).arg(&tensors[1]);
        for m in &maps {
            scan.arg(m).arg(&rows);
        }
        for p in &tensors[2..] {
            scan.arg(p);
        }
        scan.arg(&shape.scale)
            .arg(&16i32)
            .arg(&16i32)
            .arg(&32i32)
            .arg(&32i32)
            .arg(&sequences)
            .arg(&1i32)
            .arg(&0i32);
        unsafe {
            scan.launch(LaunchConfig {
                grid_dim: (sequences as u32 * 32, 1, 1),
                block_dim: (384, 1, 1),
                shared_mem_bytes: SHARED,
            })
        }
        .map_err(|e| CudaDeviceRuntimeError::driver("run fused BF16 GDN prefill", e))?;
        if let Some(output) = gated_output {
            let offset = run.first_row * 4096 * 2;
            let z = scratch_pointer(output.z, offset)?;
            let destination = scratch_pointer(output.destination, offset)?;
            let mut finish = stream.launch_builder(&self.gated_output);
            finish
                .arg(&packed[3])
                .arg(&k)
                .arg(&bindings)
                .arg(&z)
                .arg(&output.weight)
                .arg(&destination)
                .arg(&rows)
                .arg(&sequences)
                .arg(&shape.epsilon);
            unsafe {
                finish.launch(LaunchConfig {
                    grid_dim: (words as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(|e| CudaDeviceRuntimeError::driver("commit gated BF16 GDN prefill", e))?;
            return Ok(());
        }
        let mut unpack = stream.launch_builder(&self.unpack);
        unpack
            .arg(&packed[3])
            .arg(&k)
            .arg(&bindings)
            .arg(&core)
            .arg(&rows)
            .arg(&sequences);
        unsafe { unpack.launch(grid) }
            .map_err(|e| CudaDeviceRuntimeError::driver("commit fused GDN output and state", e))?;
        Ok(())
    }
}
fn qkv_regions(base: u64, rows: u64) -> Result<[u64; 5], CudaDeviceRuntimeError> {
    let mut addresses = [base; 5];
    for (i, words) in [2048, 2048, 4096, 4096].into_iter().enumerate() {
        addresses[i + 1] = scratch_pointer(addresses[i], rows * words * 2)?;
    }
    Ok(addresses)
}
