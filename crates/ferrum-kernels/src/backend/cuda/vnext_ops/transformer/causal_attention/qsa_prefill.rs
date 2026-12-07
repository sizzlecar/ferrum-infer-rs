use super::*;

pub(super) fn load(
    runtime: &CudaDeviceRuntime,
    semantics: CausalAttentionSemantics,
    precision: CausalPrecision,
) -> Result<Option<CudaFunction>, CudaDeviceRuntimeError> {
    if !semantics.is_qsa() || precision.hidden() != ElementType::Bf16 {
        return Ok(None);
    }
    let (major, _) = runtime
        .context()
        .compute_capability()
        .map_err(|err| CudaDeviceRuntimeError::driver("query QSA prefill architecture", err))?;
    let compiled = option_env!("CUDA_COMPUTE_CAP")
        .and_then(|cap| cap.parse::<u32>().ok())
        .unwrap_or(0);
    if major != 12 || compiled < 80 {
        return Ok(None);
    }
    let module = runtime
        .context()
        .load_module(Ptx::from_src(crate::ptx::QSA_PAGED_PREFILL_256.to_owned()))
        .map_err(|err| CudaDeviceRuntimeError::driver("load paged QSA prefill", err))?;
    load_function(&module, "qsa_paged_prefill_256", "paged QSA prefill").map(Some)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch(
    stream: &CudaStream,
    function: &CudaFunction,
    query: u64,
    control: u64,
    pages: u64,
    output: u64,
    tokens: u64,
    shape: CudaCausalAttentionShape,
) -> Result<(), CudaDeviceRuntimeError> {
    let mut command = stream.launch_builder(function);
    command
        .arg(&query)
        .arg(&control)
        .arg(&pages)
        .arg(&output)
        .arg(&shape.query_heads)
        .arg(&shape.key_value_heads)
        .arg(&shape.head_dim)
        .arg(&shape.attention_scale);
    unsafe {
        command.launch(LaunchConfig {
            grid_dim: (
                shape.query_heads as u32,
                checked_u32_runtime(tokens.div_ceil(16), "QSA prefill query tile count")?,
                1,
            ),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        })
    }
    .map(|_| ())
    .map_err(|err| CudaDeviceRuntimeError::driver("paged QSA prefill", err))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cuda::vnext_ops::cuda_vnext_runtime_config;
    use cudarc::driver::DevicePtr;
    use ferrum_runtime::DeviceId;
    use half::bf16;

    #[test]
    fn paged_tensor_prefill_requires_unmasked_bf16_capability_and_sufficient_work() {
        let mut shape = super::super::tests::goal_shape(16, 2, 256, 4096);
        let select = |shape, q, total| {
            CausalAttentionKernelPath::select(AttentionExecutionPolicy::Portable, shape, q, total)
                .unwrap()
        };
        shape.qsa = true;
        assert_ne!(
            select(shape, 32, 100),
            CausalAttentionKernelPath::QsaPrefill256
        );
        shape.qsa_prefill = true;
        assert_eq!(
            select(shape, 32, 100),
            CausalAttentionKernelPath::QsaPrefill256
        );
        assert_eq!(
            select(shape, 15, 1039),
            CausalAttentionKernelPath::QsaPrefill256
        );
        assert_ne!(
            select(shape, 1, 512),
            CausalAttentionKernelPath::QsaPrefill256
        );
        assert_ne!(
            select(shape, 4, 8),
            CausalAttentionKernelPath::QsaPrefill256
        );
        shape.group_mask = Some(QsaGroupMask {
            group_size: 64,
            words: 2,
        });
        assert_eq!(
            select(shape, 32, 4096),
            CausalAttentionKernelPath::VllmAddressedFallback
        );
    }

    #[test]
    #[ignore = "requires a Blackwell CUDA device"]
    fn tensor_prefill_respects_causality_in_partial_and_noncontiguous_pages() {
        let runtime = CudaDeviceRuntime::new(
            cuda_vnext_runtime_config(
                0,
                DeviceId::new("device.test.qsa_prefill").unwrap(),
                AttentionExecutionPolicy::Portable,
            )
            .unwrap(),
        )
        .unwrap();
        let kernel = load(
            &runtime,
            CausalAttentionSemantics::QsaWithinBudget,
            CausalPrecision::Bf16,
        )
        .unwrap()
        .unwrap();
        let stream = runtime.context().default_stream();
        let (rows, prefix, heads, kv_heads, d, page) =
            (19usize, 17usize, 16usize, 2usize, 256usize, 16usize);
        let total = rows + prefix;
        let stride = 2 * kv_heads * d * page;
        let n_pages = total.div_ceil(page);
        let mut kv = vec![bf16::NAN; n_pages * stride];
        for t in 0..total {
            let base = (n_pages - 1 - t / page) * stride;
            for h in 0..kv_heads {
                for dim in 0..d {
                    kv[base + h * d * page + (dim / 8 * page + t % page) * 8 + dim % 8] =
                        bf16::ZERO;
                    kv[base + stride / 2 + (h * d + dim) * page + t % page] = if t == 25 && dim == 0
                    {
                        bf16::NAN
                    } else {
                        bf16::from_f32((t + h + dim % 7) as f32)
                    };
                }
            }
        }
        let kv = stream.clone_htod(&kv).unwrap();
        let base = kv.device_ptr(&stream).0;
        let addresses = stream
            .clone_htod(
                &(0..n_pages)
                    .map(|p| base + ((n_pages - 1 - p) * stride * 2) as u64)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let control = stream
            .clone_htod(&[n_pages as i32, prefix as i32, rows as i32, total as i32])
            .unwrap();
        let query = stream
            .clone_htod(&vec![bf16::ONE; rows * heads * d])
            .unwrap();
        let output = stream
            .clone_htod(&vec![bf16::NAN; rows * heads * d])
            .unwrap();
        let shape = super::super::tests::goal_shape(heads as u64, kv_heads as u64, d as u64, 4096)
            .cuda_shape()
            .unwrap();
        launch(
            &stream,
            &kernel,
            query.device_ptr(&stream).0,
            control.device_ptr(&stream).0,
            addresses.device_ptr(&stream).0,
            output.device_ptr(&stream).0,
            rows as u64,
            shape,
        )
        .unwrap();
        let actual = stream.clone_dtoh(&output).unwrap();
        for r in 0..rows {
            for h in 0..heads {
                for dim in 0..d {
                    let got = actual[(r * heads + h) * d + dim];
                    if prefix + r >= 25 && dim == 0 {
                        assert!(got.is_nan());
                    } else {
                        let mean =
                            (prefix + r) as f32 * 0.5 + (h / (heads / kv_heads) + dim % 7) as f32;
                        assert_eq!(got, bf16::from_f32(mean));
                    }
                }
            }
        }
    }
}
