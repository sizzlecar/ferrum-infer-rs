//! Projection layout for packed F16 input and decode waves.
use super::ordered_rows::OrderedRows;
use super::{checked_i32, launch_gemm_f16, CudaBlas, CudaDeviceRuntimeError, CudaStream};

#[derive(Default, Clone)]
pub(super) struct ProjectionRows {
    pub(super) parts: Vec<(u64, i32)>,
    pub(super) ordered: Option<OrderedRows>,
    tile_required: bool,
    tile: Option<super::ordered_rows::Tile>,
}

impl ProjectionRows {
    pub(super) fn new(
        kernels: &OrderedRows,
        packed: bool,
        tokens: u64,
        participants: u32,
        ranges: impl Iterator<Item = std::ops::Range<u64>>,
    ) -> Result<Self, String> {
        if packed && kernels.supports(participants) && tokens == u64::from(participants) {
            // A single two-token prompt must keep its ordinary prefill GEMM.
            if !ranges.eq((0..tokens).map(|row| row..row + 1)) {
                return Err("invalid one-row participant layout".into());
            }
            return Ok(Self {
                parts: Vec::new(),
                ordered: Some(kernels.clone()),
                tile_required: kernels.tiled(participants),
                tile: None,
            });
        }
        Ok(Self {
            parts: prefill_projection_parts(packed, tokens, participants, ranges)?,
            ordered: None,
            ..Default::default()
        })
    }

    pub(super) fn tiled(&self) -> bool {
        self.tile_required
    }

    pub(super) fn with_tile(
        &self,
        region: &super::CudaBufferRegion,
        offset: u64,
        bytes: u64,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        let mut layout = self.clone();
        if self.tiled() && bytes != 0 {
            layout.tile = Some(super::ordered_rows::tile_pointer(region, offset, bytes)?);
        }
        Ok(layout)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch(
        &self,
        stream: &CudaStream,
        blas: &CudaBlas,
        input: u64,
        weight: u64,
        output: u64,
        rows: i32,
        outputs: i32,
        inputs: i32,
        operation: &'static str,
    ) -> Result<(), CudaDeviceRuntimeError> {
        if let Some(kernels) = &self.ordered {
            if kernels.project(
                stream, input, weight, output, rows, outputs, inputs, self.tile,
            )? {
                return Ok(());
            }
        }
        launch_partitioned_f16(
            &self.parts,
            blas,
            input,
            weight,
            output,
            rows,
            outputs,
            inputs,
            operation,
        )
    }
}

// Keep the shared command, pointwise kernels and attention batch. Only
// launch prefill projections at the same row counts as an isolated request.
pub(super) fn launch_partitioned_f16(
    parts: &[(u64, i32)],
    blas: &CudaBlas,
    input: u64,
    weight: u64,
    output: u64,
    rows: i32,
    output_features: i32,
    input_features: i32,
    operation: &'static str,
) -> Result<(), CudaDeviceRuntimeError> {
    if parts.is_empty() {
        return launch_gemm_f16(
            blas,
            input,
            weight,
            output,
            rows,
            output_features,
            input_features,
            operation,
        );
    }
    let offset = |addr: u64, r: u64, n: i32| {
        r.checked_mul(n as u64)
            .and_then(|v| v.checked_mul(2))
            .and_then(|v| addr.checked_add(v))
            .ok_or_else(|| CudaDeviceRuntimeError::contract("projection row offset overflow"))
    };
    if rows <= 0 || output_features <= 0 || input_features <= 0 {
        return Err(CudaDeviceRuntimeError::contract(
            "invalid projection dimensions",
        ));
    }
    // Validate full ranges before the first GEMM, including the last span.
    offset(input, rows as u64, input_features)?;
    offset(output, rows as u64, output_features)?;
    let mut count = 0u64;
    for &(first, n) in parts {
        if first != count || n <= 0 || first + (n as u64) > rows as u64 {
            return Err(CudaDeviceRuntimeError::contract(
                "invalid projection partition",
            ));
        }
        count += n as u64;
    }
    if count != rows as u64 {
        return Err(CudaDeviceRuntimeError::contract(
            "incomplete projection partition",
        ));
    }
    for &(first, n) in parts {
        launch_gemm_f16(
            blas,
            offset(input, first, input_features)?,
            weight,
            offset(output, first, output_features)?,
            n,
            output_features,
            input_features,
            operation,
        )?;
    }
    Ok(())
}

pub(super) fn prefill_projection_parts(
    packed: bool,
    tokens: u64,
    participants: u32,
    ranges: impl Iterator<Item = std::ops::Range<u64>>,
) -> Result<Vec<(u64, i32)>, String> {
    if !packed || tokens == u64::from(participants) || participants == 1 {
        // No partition table or extra replay key data on ordinary decode.
        return Ok(Vec::new());
    }
    let mut parts = Vec::new();
    let mut offset = 0;
    for r in ranges {
        if r.start != offset || r.end <= offset || r.end > tokens {
            return Err("invalid prefill projection span".to_owned());
        }
        parts.push((
            r.start,
            checked_i32(r.end - r.start, "sequence projection rows")?,
        ));
        offset = r.end;
    }
    if parts.len() != participants as usize || offset != tokens {
        return Err("incomplete prefill projection".to_owned());
    }
    Ok(parts)
}

#[test]
fn prefill_projection_partition_covers_packed_rows_and_keeps_decode() {
    let ranges = [0..1, 1..17, 17..22];
    assert_eq!(
        prefill_projection_parts(true, 22, 3, ranges.clone().into_iter()).unwrap(),
        [(0, 1), (1, 16), (17, 5)]
    );
    assert!(prefill_projection_parts(false, 22, 3, ranges.into_iter())
        .unwrap()
        .is_empty());
    assert!(
        prefill_projection_parts(true, 2, 2, [0..1, 1..2].into_iter())
            .unwrap()
            .is_empty()
    );
    for bad in [
        [0..4, 3..7],
        [0..4, 5..7],
        [0..4, 4..6],
        [0..4, 4..8],
        [0..0, 0..7],
    ] {
        assert!(prefill_projection_parts(true, 7, 2, bad.into_iter()).is_err());
    }
}
