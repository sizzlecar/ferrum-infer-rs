//! Experimental shared reads of dense F16 weights during small-batch
//! decode. Dispatch only shapes checked against isolated SM120 projections.
use super::{
    CudaDeviceRuntime, CudaDeviceRuntimeError, CudaFunction, CudaStream, LaunchConfig, Ptx,
    PushKernelArg,
};
use cudarc::driver::CudaContext;
use std::sync::Arc;

// Two teams of four F32 activations per K. The largest supported projection
// is 12288 -> 4096. Lifetime is strictly within one invocation's scratch.
const TILE_ROWS: u64 = 8;

/// Provider sources include the device selection, projection rules and PTX.
/// Separate workspace estimators need just the first two.
pub(in super::super) fn fingerprint_sources(enabled: bool) -> [&'static [u8]; 3] {
    if enabled {
        [
            &[1],
            include_bytes!("ordered_rows.rs"),
            crate::ptx::DENSE_SMALL_M_F16.as_bytes(),
        ]
    } else {
        [&[0], &[], &[]]
    }
}

fn projection_lanes(outputs: u64, inputs: u64) -> Option<u32> {
    match (outputs, inputs) {
        (1024 | 4096 | 248320, 4096) => Some(16),
        (8192 | 12352 | 24576, 4096) | (4096, 12288) => Some(32),
        _ => None,
    }
}
pub(in super::super) fn supports_shape(outputs: u64, inputs: u64) -> bool {
    projection_lanes(outputs, inputs).is_some()
}

// Estimation sees immutable operation dimensions, not a wave's actual width.
// Seven rows also write the zero-padded eighth row. Consecutive projections
// share the same suffix on one stream, so reserve only the largest eligible K.
pub(in super::super) fn tile_bytes(enabled: bool, projections: &[(u64, u64)]) -> u64 {
    if !enabled {
        return 0;
    }
    projections
        .iter()
        .filter(|&&(n, k)| supports_shape(n, k))
        .map(|&(_, k)| TILE_ROWS * k * 4)
        .max()
        .unwrap_or(0)
}

pub(in super::super) fn tile_layout(base: u64, bytes: u64) -> Result<(u64, u64), String> {
    if bytes == 0 {
        return Ok((0, base));
    }
    let offset = base
        .checked_next_multiple_of(16)
        .ok_or("ordered F16 alignment overflow")?;
    let required = offset
        .checked_add(bytes)
        .ok_or("ordered F16 scratch overflow")?;
    Ok((offset, required))
}

#[derive(Clone, Copy)]
pub(in super::super) struct Tile {
    pub(super) address: u64,
    pub(super) bytes: u64,
}

pub(in super::super) fn tile_pointer(
    region: &super::CudaBufferRegion,
    offset: u64,
    bytes: u64,
) -> Result<Tile, CudaDeviceRuntimeError> {
    if offset
        .checked_add(bytes)
        .is_none_or(|end| end > region.length_bytes())
    {
        return Err(CudaDeviceRuntimeError::contract(
            "ordered F16 tile exceeds scratch",
        ));
    }
    let address = region
        .device_ptr()
        .checked_add(offset)
        .filter(|p| *p != 0 && p % 16 == 0)
        .ok_or_else(|| CudaDeviceRuntimeError::contract("ordered F16 tile address invalid"))?;
    Ok(Tile { address, bytes })
}

struct Kernels {
    context: Arc<CudaContext>,
    by_width: Vec<[CudaFunction; 2]>,
    tiles: Vec<(CudaFunction, [CudaFunction; 2])>,
}

#[derive(Clone)]
pub(in super::super) struct OrderedRows(Option<Arc<Kernels>>);

impl OrderedRows {
    const WIDTHS: std::ops::RangeInclusive<u32> = 2..=8;
    const TILE_WIDTHS: [u32; 3] = [4, 7, 8];

    fn tile_index(rows: u32) -> Option<usize> {
        Self::TILE_WIDTHS.iter().position(|&width| width == rows)
    }

    pub(in super::super) fn tiled(&self, rows: u32) -> bool {
        self.supports(rows) && Self::tile_index(rows).is_some()
    }

    pub(in super::super) fn enabled(&self) -> bool {
        self.0.is_some()
    }

    pub(super) fn supports(&self, rows: u32) -> bool {
        self.enabled() && Self::WIDTHS.contains(&rows)
    }

    pub(in super::super) fn load(
        runtime: &CudaDeviceRuntime,
        enabled: bool,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        if !enabled {
            return Ok(Self(None));
        }
        Self::from_context(runtime.context())
    }

    #[cfg(test)]
    pub(super) fn for_test(ctx: &Arc<CudaContext>) -> Result<Self, CudaDeviceRuntimeError> {
        Self::from_context(ctx)
    }

    fn from_context(ctx: &Arc<CudaContext>) -> Result<Self, CudaDeviceRuntimeError> {
        let capability = ctx.compute_capability().map_err(|e| {
            CudaDeviceRuntimeError::driver("query ordered F16 projection architecture", e)
        })?;
        if capability != (12, 0) {
            return Ok(Self(None));
        }
        let module = ctx
            .load_module(Ptx::from_src(crate::ptx::DENSE_SMALL_M_F16.to_owned()))
            .map_err(|e| CudaDeviceRuntimeError::driver("load ordered F16 module", e))?;
        let load = |lanes: u32, rows: u32| {
            module
                .load_function(&format!("ordered_rows_f16_{lanes}_{rows}"))
                .map_err(|e| CudaDeviceRuntimeError::driver("load ordered F16 kernel", e))
        };
        let mut by_width = Vec::new();
        for rows in Self::WIDTHS {
            by_width.push([load(16, rows)?, load(32, rows)?]);
        }
        let tile = |name: &str| {
            module
                .load_function(name)
                .map_err(|e| CudaDeviceRuntimeError::driver("load ordered F16 tile", e))
        };
        let mut tiles = Vec::new();
        for rows in Self::TILE_WIDTHS {
            tiles.push((
                tile(&format!("interleave_{rows}"))?,
                [
                    tile(&format!("projection_tile_16_{rows}"))?,
                    tile(&format!("projection_tile_32_{rows}"))?,
                ],
            ));
        }
        Ok(Self(Some(Arc::new(Kernels {
            context: Arc::clone(ctx),
            by_width,
            tiles,
        }))))
    }

    /// The caller binds contiguous [rows, inputs], [outputs, inputs] and
    /// [rows, outputs] regions and retains their owners through completion.
    /// A false result means no work was submitted and the caller can fall back.
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn project(
        &self,
        stream: &CudaStream,
        input: u64,
        weight: u64,
        output: u64,
        rows: i32,
        outputs: i32,
        inputs: i32,
        tile: Option<Tile>,
    ) -> Result<bool, CudaDeviceRuntimeError> {
        let Some(kernels) = &self.0 else {
            return Ok(false);
        };
        let Some(functions) = u32::try_from(rows)
            .ok()
            .and_then(|n| n.checked_sub(*Self::WIDTHS.start()))
            .and_then(|index| kernels.by_width.get(index as usize))
        else {
            return Ok(false);
        };
        let Some(lanes) = projection_lanes(outputs as u64, inputs as u64) else {
            return Ok(false);
        };
        let function = &functions[usize::from(lanes == 32)];
        if !Arc::ptr_eq(stream.context(), &kernels.context) {
            return Err(CudaDeviceRuntimeError::contract(
                "ordered F16 context mismatch",
            ));
        }
        let x_end = matrix_end(input, rows, inputs)?;
        let w_end = matrix_end(weight, outputs, inputs)?;
        let y_end = matrix_end(output, rows, outputs)?;
        if (output < x_end && input < y_end) || (output < w_end && weight < y_end) {
            return Err(CudaDeviceRuntimeError::contract(
                "ordered F16 output aliases a source",
            ));
        }
        const THREADS: u32 = 128;
        let outputs = outputs as u32;
        let inputs = inputs as u32;
        let (input, function, teams) = if let Some(index) = Self::tile_index(rows as u32) {
            let Tile {
                address: temp,
                bytes,
            } = tile
                .ok_or_else(|| CudaDeviceRuntimeError::contract("missing ordered F16 scratch"))?;
            let required = TILE_ROWS * u64::from(inputs) * 4;
            let end = temp
                .checked_add(bytes)
                .ok_or_else(|| CudaDeviceRuntimeError::contract("ordered F16 scratch overflow"))?;
            if bytes < required
                || temp == 0
                || temp % 16 != 0
                || (temp < x_end && input < end)
                || (temp < w_end && weight < end)
                || (temp < y_end && output < end)
            {
                return Err(CudaDeviceRuntimeError::contract(
                    "invalid or aliased ordered F16 scratch",
                ));
            }
            let (prepare, kernels) = &kernels.tiles[index];
            let mut pack = stream.launch_builder(prepare);
            pack.arg(&input).arg(&temp).arg(&inputs);
            // SAFETY: The invocation owns 8 * inputs aligned floats. The
            // producer zero-pads row 8 for 7 participants. Each consumer
            // precedes the next overwrite on this command's CUDA stream.
            unsafe {
                pack.launch(LaunchConfig {
                    grid_dim: (inputs.div_ceil(THREADS), 1, 1),
                    block_dim: (THREADS, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(|e| CudaDeviceRuntimeError::driver("pack ordered F16 tile", e))?;
            (
                temp,
                &kernels[usize::from(lanes == 32)],
                (rows as u32).div_ceil(4),
            )
        } else {
            (input, function, 1)
        };
        let mut launch = stream.launch_builder(function);
        launch
            .arg(&input)
            .arg(&weight)
            .arg(&output)
            .arg(&outputs)
            .arg(&inputs);
        // SAFETY: selected dimensions are positive, inputs are complete tiles of
        // 8 * lanes and each warp covers whole columns. The bound regions have
        // checked F16 alignment, disjoint writes and non-wrapping byte ranges.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (outputs.div_ceil(THREADS / teams / lanes), 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| CudaDeviceRuntimeError::driver("launch ordered F16 projection", e))?;
        Ok(true)
    }
}

fn matrix_end(address: u64, rows: i32, columns: i32) -> Result<u64, CudaDeviceRuntimeError> {
    if address == 0 || !address.is_multiple_of(2) || rows <= 0 || columns <= 0 {
        return Err(CudaDeviceRuntimeError::contract(
            "invalid ordered F16 region",
        ));
    }
    (rows as u64)
        .checked_mul(columns as u64)
        .and_then(|n| n.checked_mul(2))
        .and_then(|bytes| address.checked_add(bytes))
        .ok_or_else(|| CudaDeviceRuntimeError::contract("ordered F16 region overflow"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrum_runtime::{ResourceWorkShape, TokenSpanWork};

    #[test]
    fn ordered_tile_fingerprint_binds_device_selection_and_projection_rules() {
        let [off, no_rules, no_module] = fingerprint_sources(false);
        let [on, rules, module] = fingerprint_sources(true);
        assert_ne!(off, on);
        assert!(no_rules.is_empty() && no_module.is_empty());
        assert!(!rules.is_empty() && !module.is_empty());
    }

    #[test]
    fn ordered_tile_only_reserves_supported_inputs_and_checks_the_aligned_suffix() {
        let head = [(248320, 4096)];
        assert_eq!(tile_bytes(false, &head), 0);
        assert_eq!(tile_bytes(true, &[(1, u64::MAX)]), 0);
        assert_eq!(tile_layout(17, 0).unwrap(), (0, 17));
        let bytes = tile_bytes(true, &head);
        assert_eq!(bytes, 128 << 10);
        assert_eq!(tile_layout(17, bytes).unwrap(), (32, 32 + bytes));
        assert!(tile_layout(u64::MAX, bytes).is_err());
        assert!(tile_layout(u64::MAX - 15, bytes).is_err());
        assert_eq!(
            super::super::swiglu_tile_bytes(true, 4096, 12288),
            384 << 10
        );
        assert_eq!(super::super::swiglu_tile_bytes(false, 4096, 12288), 0);
        assert_eq!(super::super::swiglu_tile_bytes(true, 64, 128), 0);
    }

    #[test]
    fn ordered_tile_head_workspace_covers_gather_and_padding_for_each_tiled_width() {
        let bytes = tile_bytes(true, &[(248320, 4096)]);
        let workspace = super::super::super::last_token_linear_workspace(4096, bytes).unwrap();
        for rows in [4, 7, 8] {
            let work = ResourceWorkShape::from_token_spans(
                (0..rows)
                    .map(|_| TokenSpanWork::from_token_ids(&[1, 2], 1..2).unwrap())
                    .collect(),
            )
            .unwrap();
            let (offset, required) = tile_layout(rows * 4096 * 2, bytes).unwrap();
            assert_eq!(offset, rows * 4096 * 2);
            assert_eq!(workspace.evaluate_bytes(&work).unwrap(), required);
            assert_eq!(required - offset, 8 * 4096 * 4);
        }
    }
}
