//! Variable-length, FP32-state gated delta prefill for grouped Blackwell heads.
use super::*;

const CHUNK_TOKENS: u32 = 32;
const HEAD_WIDTH: u64 = 128;
pub(super) const MIN_PREFILL_TOKENS: u64 = 8 * CHUNK_TOKENS as u64;
// Inverse triangular system, causal QK products, incoming/tail decay and beta.
const COEFFICIENT_FLOATS: u64 = 2 * 32 * 32 + 3 * 32;
const MATRIX_ALIGNMENT: u64 = 32;

#[derive(Clone)]
pub(super) struct Functions {
    coefficients: CudaFunction,
    scan: CudaFunction,
    short_scan: CudaFunction,
}

impl Functions {
    pub(super) fn load(
        runtime: &CudaDeviceRuntime,
        precision: AttentionPrecision,
        recurrent: &Arc<cudarc::driver::CudaModule>,
    ) -> Result<Option<Self>, CudaDeviceRuntimeError> {
        if !precision.sigmoid_block() {
            return Ok(None);
        }
        let (major, _) = runtime
            .context()
            .compute_capability()
            .map_err(|err| CudaDeviceRuntimeError::driver("query chunked GDN architecture", err))?;
        // The WMMA TF32 entry points require PTX compiled for SM80 or newer.
        let compiled_capability = option_env!("CUDA_COMPUTE_CAP")
            .and_then(|cap| cap.parse::<u32>().ok())
            .unwrap_or(0);
        if major != 12 || compiled_capability < 80 {
            return Ok(None);
        }
        let module = runtime
            .context()
            .load_module(Ptx::from_src(crate::ptx::GATED_DELTA_CHUNK32.to_owned()))
            .map_err(|err| CudaDeviceRuntimeError::driver("load chunked GDN", err))?;
        Ok(Some(Self {
            short_scan: load_function(
                recurrent,
                "gated_delta_short_warp128_f32_indirect",
                "mixed-wave short GDN",
            )?,
            coefficients: load_function(
                &module,
                "gated_delta_chunk32_coefficients",
                "chunked GDN coefficients",
            )?,
            scan: load_function(&module, "gated_delta_chunk32_scan", "chunked GDN scan")?,
        }))
    }

    pub(super) fn capabilities(
        loaded: bool,
    ) -> Result<GatedDeltaExecutionCapabilities, CudaDeviceRuntimeError> {
        if loaded {
            GatedDeltaExecutionCapabilities::with_chunked_scan(CHUNK_TOKENS).map_err(contract_error)
        } else {
            Ok(GatedDeltaExecutionCapabilities::recurrent_only())
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch(
        &self,
        stream: &CudaStream,
        query: u64,
        key: u64,
        value: u64,
        g: u64,
        beta: u64,
        state_bindings: u64,
        cu_seqlens: u64,
        output: u64,
        qkvzba: u64,
        qkvzba_features: u64,
        batch: i32,
        max_tokens: u64,
        mixed: bool,
        shape: CudaAttentionShape,
    ) -> Result<(), CudaDeviceRuntimeError> {
        // All QKVZBA reads (including convolution state commit) have finished.
        // Its next consumer, the output projection, runs after both kernels.
        let workspace = qkvzba.next_multiple_of(MATRIX_ALIGNMENT);
        let scratch_stride = i32::try_from(qkvzba_features / 2)
            .map_err(|_| CudaDeviceRuntimeError::contract("GDN workspace stride exceeds i32"))?;
        let max_chunks = max_tokens.div_ceil(u64::from(CHUNK_TOKENS)) as u32;
        let config = |tiles| LaunchConfig {
            grid_dim: (tiles, shape.value_heads as u32, batch as u32),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let cutoff = MIN_PREFILL_TOKENS as i32;
        let mut coefficients = stream.launch_builder(&self.coefficients);
        coefficients
            .arg(&query)
            .arg(&key)
            .arg(&g)
            .arg(&beta)
            .arg(&workspace)
            .arg(&cu_seqlens)
            .arg(&scratch_stride)
            .arg(&shape.key_heads)
            .arg(&shape.value_heads)
            .arg(&shape.scale)
            .arg(&cutoff);
        unsafe { coefficients.launch(config(max_chunks)) }
            .map_err(|err| CudaDeviceRuntimeError::driver("GDN chunk coefficients", err))?;
        let mut scan = stream.launch_builder(&self.scan);
        scan.arg(&query)
            .arg(&key)
            .arg(&value)
            .arg(&state_bindings)
            .arg(&workspace)
            .arg(&cu_seqlens)
            .arg(&output)
            .arg(&scratch_stride)
            .arg(&shape.key_heads)
            .arg(&shape.value_heads)
            .arg(&shape.scale)
            .arg(&cutoff);
        unsafe { scan.launch(config(HEAD_WIDTH as u32 / 16)) }
            .map_err(|err| CudaDeviceRuntimeError::driver("GDN chunked scan", err))?;
        if mixed {
            self.launch_short(
                stream,
                [query, key, value, g, beta],
                state_bindings,
                cu_seqlens,
                output,
                batch,
                shape,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_short(
        &self,
        stream: &CudaStream,
        inputs: [u64; 5],
        state_bindings: u64,
        cu_seqlens: u64,
        output: u64,
        batch: i32,
        shape: CudaAttentionShape,
    ) -> Result<(), CudaDeviceRuntimeError> {
        let [query, key, value, g, beta] = inputs;
        let cutoff = MIN_PREFILL_TOKENS as i32;
        let config = LaunchConfig {
            grid_dim: (
                HEAD_WIDTH as u32 / 16,
                shape.value_heads as u32,
                batch as u32,
            ),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut short = stream.launch_builder(&self.short_scan);
        short
            .arg(&query)
            .arg(&key)
            .arg(&value)
            .arg(&g)
            .arg(&beta)
            .arg(&state_bindings)
            .arg(&cu_seqlens)
            .arg(&output)
            .arg(&shape.key_heads)
            .arg(&shape.value_heads)
            .arg(&shape.scale)
            .arg(&cutoff);
        unsafe { short.launch(config) }
            .map_err(|err| CudaDeviceRuntimeError::driver("GDN mixed-wave short scan", err))?;
        Ok(())
    }
}

pub(super) fn select(
    capabilities: GatedDeltaExecutionCapabilities,
    shape: AttentionShape,
    tokens: impl Iterator<Item = u64>,
) -> Result<GatedDeltaExecutionForm, String> {
    if capabilities.chunked_scan().is_none() {
        return Ok(GatedDeltaExecutionForm::RecurrentScan);
    }
    let bytes_per_token = shape.qkvzba_features.checked_mul(2);
    if shape.key_head_dim != HEAD_WIDTH
        || shape.value_head_dim != HEAD_WIDTH
        || shape.value_head_mapping != GatedDeltaValueHeadMapping::GroupedByKeyHead
        || !bytes_per_token.is_some_and(|n| n.is_multiple_of(MATRIX_ALIGNMENT))
    {
        return Ok(GatedDeltaExecutionForm::RecurrentScan);
    }
    let mut maximum = 0;
    for len in tokens {
        if len < MIN_PREFILL_TOKENS {
            continue;
        }
        let available = bytes_per_token.and_then(|stride| len.checked_mul(stride));
        let needed = len
            .div_ceil(u64::from(CHUNK_TOKENS))
            .checked_mul(shape.value_heads)
            .and_then(|n| n.checked_mul(COEFFICIENT_FLOATS * 4))
            .and_then(|n| n.checked_add(MATRIX_ALIGNMENT - 1));
        // Long participants borrow only their own QKVZBA rows.
        if !needed
            .zip(available)
            .is_some_and(|(required, reserved)| required <= reserved)
        {
            return Ok(GatedDeltaExecutionForm::RecurrentScan);
        }
        maximum = maximum.max(len);
    }
    if maximum == 0 {
        return Ok(GatedDeltaExecutionForm::RecurrentScan);
    }
    capabilities
        .select(maximum, GatedDeltaExecutionPreference::ChunkedScan)
        .map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ragged_prefill_selects_long_sequences_within_their_local_workspace() {
        let shape = AttentionShape {
            key_heads: 16,
            value_heads: 32,
            key_head_dim: 128,
            value_head_dim: 128,
            qkvzba_features: 12_352,
            ..super::super::tests::test_shape()
        };
        let enabled = GatedDeltaExecutionCapabilities::with_chunked_scan(CHUNK_TOKENS).unwrap();
        let ragged = [MIN_PREFILL_TOKENS + 1, MIN_PREFILL_TOKENS + 37];
        let selected = select(enabled, shape, ragged.into_iter()).unwrap();
        let GatedDeltaExecutionForm::ChunkedScan(plan) = selected else {
            panic!("expected a chunk plan")
        };
        assert_eq!(plan.token_count(), ragged[1]);
        assert_eq!(
            plan.chunk_count(),
            ragged[1].div_ceil(u64::from(CHUNK_TOKENS))
        );

        assert!(matches!(
            select(enabled, shape, [ragged[0], 1].into_iter()).unwrap(),
            GatedDeltaExecutionForm::ChunkedScan(_)
        ));
        for (capabilities, shape, lengths) in [
            (enabled, shape, [12, 1]),
            (
                enabled,
                AttentionShape {
                    qkvzba_features: 64,
                    ..shape
                },
                ragged,
            ),
            (
                enabled,
                AttentionShape {
                    value_head_mapping: GatedDeltaValueHeadMapping::InterleavedByKeyHead,
                    ..shape
                },
                ragged,
            ),
            (
                GatedDeltaExecutionCapabilities::recurrent_only(),
                shape,
                ragged,
            ),
        ] {
            assert_eq!(
                select(capabilities, shape, lengths.into_iter()).unwrap(),
                GatedDeltaExecutionForm::RecurrentScan
            );
        }
    }
}
