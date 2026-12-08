//! Single-row, dense BF16 projection for wide Blackwell matrices.
use super::*;

#[derive(Clone)]
pub(in crate::backend::cuda::vnext_ops) struct Bf16Gemv(Option<CudaFunction>);

impl Bf16Gemv {
    pub(in crate::backend::cuda::vnext_ops) fn load(
        runtime: &CudaDeviceRuntime,
        bf16: bool,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        if !bf16 {
            return Ok(Self(None));
        }
        let (major, _) = runtime
            .context()
            .compute_capability()
            .map_err(|e| CudaDeviceRuntimeError::driver("query BF16 projection architecture", e))?;
        if major != 12 {
            return Ok(Self(None));
        }
        let module = runtime
            .context()
            .load_module(Ptx::from_src(crate::ptx::DENSE_GEMV_BF16.to_owned()))
            .map_err(|e| CudaDeviceRuntimeError::driver("load BF16 GEMV module", e))?;
        let f = module
            .load_function("dense_gemv_bf16_warp")
            .map_err(|e| CudaDeviceRuntimeError::driver("load BF16 GEMV kernel", e))?;
        Ok(Self(Some(f)))
    }

    /// The wide-matrix path writes the entire output row. With one row,
    /// output_stride may leave padding or following projection columns after it.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::backend::cuda::vnext_ops) fn project(
        &self,
        stream: &CudaStream,
        blas: &CudaBlas,
        input: u64,
        weight: u64,
        output: u64,
        rows: i32,
        outputs: i32,
        inputs: i32,
        output_stride: i32,
        operation: &'static str,
    ) -> Result<(), CudaDeviceRuntimeError> {
        // Each warp reads 256 coefficients per iteration. Limit the selector
        // to the wide projections qualified with cold weights on Blackwell.
        if let Some(function) = &self.0 {
            if rows == 1
                && outputs >= 2048
                && inputs >= 2048
                && inputs % 256 == 0
                && input.is_multiple_of(16)
                && weight.is_multiple_of(16)
            {
                let mut builder = stream.launch_builder(function);
                builder
                    .arg(&input)
                    .arg(&weight)
                    .arg(&output)
                    .arg(&outputs)
                    .arg(&inputs);
                unsafe {
                    builder.launch(LaunchConfig {
                        grid_dim: ((outputs as u32).div_ceil(8), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(|e| CudaDeviceRuntimeError::driver(operation, e))?;
                return Ok(());
            }
        }
        launch_gemm_dense_16(
            blas,
            input,
            weight,
            output,
            rows,
            outputs,
            inputs,
            output_stride,
            cudaDataType_t::CUDA_R_16BF,
            operation,
        )
    }
}
