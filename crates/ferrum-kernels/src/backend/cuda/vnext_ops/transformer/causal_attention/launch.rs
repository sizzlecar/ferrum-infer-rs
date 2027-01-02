//! Per-row launch descriptors, packed geometry and physical dispatch accounting.

use super::*;

#[derive(Debug, Clone, Copy)]
pub(super) enum RotarySource<T> {
    Tables([T; 2]),
    ThreeAxis { offsets: T, height: i32, width: i32 },
}

impl RotarySource<usize> {
    pub(super) fn pointers(self, regions: &[CudaBufferRegion]) -> RotarySource<u64> {
        match self {
            Self::Tables([cos, sin]) => {
                RotarySource::Tables([regions[cos].device_ptr(), regions[sin].device_ptr()])
            }
            Self::ThreeAxis {
                offsets,
                height,
                width,
            } => RotarySource::ThreeAxis {
                offsets: regions[offsets].device_ptr(),
                height,
                width,
            },
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct CausalAttentionLaunch {
    pub(super) input_region: usize,
    pub(super) output_region: usize,
    pub(super) binding_offset: u64,
    pub(super) packed_token_start: u64,
    pub(super) packed_query_raw: u64,
    pub(super) packed_key_raw: u64,
    pub(super) packed_value_raw: u64,
    pub(super) packed_query: u64,
    pub(super) packed_context: u64,
    pub(super) tokens: u64,
    pub(super) tokens_i32: i32,
    pub(super) sequence_tokens: u64,
    pub(super) sequence_tokens_i32: i32,
    pub(super) table_entries_i32: i32,
    pub(super) replay_topology: CausalAttentionReplayTopology,
    pub(super) path: CausalAttentionKernelPath,
    pub(super) rotary: Option<RotarySource<usize>>,
    pub(super) group_mask: Option<(usize, QsaGroupMask)>,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct PackedCausalAttentionLaunch {
    pub(super) parallel_attention: bool,
    pub(super) group_mixed_qsa_decode: bool,
    pub(super) shared_rotary: Option<RotarySource<usize>>,
    pub(super) input_region: usize,
    pub(super) output_region: usize,
    pub(super) tokens: u64,
    pub(super) tokens_i32: i32,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct PackedFallbackLaunch {
    pub(super) token_grid: u64,
    pub(super) packed_token_grid: u64,
    pub(super) participant_grid: u32,
    pub(super) participant_count_i32: i32,
    pub(super) binding_slot_bytes: u64,
    pub(super) path: CausalAttentionKernelPath,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct PackedPrepareLaunch {
    pub(super) token_grid: u64,
    pub(super) participant_grid: u32,
    pub(super) binding_slot_bytes: u64,
}

impl PackedFallbackLaunch {
    pub(super) fn prepare_geometry(self) -> PackedPrepareLaunch {
        PackedPrepareLaunch {
            token_grid: self.token_grid,
            participant_grid: self.participant_grid,
            binding_slot_bytes: self.binding_slot_bytes,
        }
    }
}

// Each one-token row retains its own control record and KV page table.
pub(super) fn adjacent_qsa_decode(a: &CausalAttentionLaunch, b: &CausalAttentionLaunch) -> bool {
    a.path == CausalAttentionKernelPath::QsaDecode256
        && b.path == CausalAttentionKernelPath::QsaDecode256
}

pub(super) fn packed_fallback_launch(
    launches: &[CausalAttentionLaunch],
    binding_layout: BindingLayout,
) -> Result<Option<PackedFallbackLaunch>, String> {
    if launches.iter().any(|launch| {
        matches!(launch.rotary, Some(RotarySource::Tables(_))) || launch.group_mask.is_some()
    }) {
        return Ok(None);
    }
    packed_fallback_geometry(launches, binding_layout)
}

pub(super) fn packed_fallback_geometry(
    launches: &[CausalAttentionLaunch],
    binding_layout: BindingLayout,
) -> Result<Option<PackedFallbackLaunch>, String> {
    let Some(first) = launches.first() else {
        return Err("packed causal attention has no participants".to_owned());
    };
    if launches.len() <= 1
        || launches.len() > 65_535
        || !first.path.supports_packed_portable()
        || launches.iter().any(|launch| launch.path != first.path)
    {
        return Ok(None);
    }
    let token_grid = launches
        .iter()
        .map(|launch| launch.tokens)
        .max()
        .ok_or_else(|| "packed causal fallback has no token grid".to_owned())?;
    let packed_token_grid = launches.iter().try_fold(0_u64, |total, launch| {
        total
            .checked_add(launch.tokens)
            .ok_or_else(|| "packed causal fallback token grid overflows".to_owned())
    })?;
    let participant_grid = u32::try_from(launches.len())
        .map_err(|_| "packed causal fallback participant grid exceeds u32".to_owned())?;
    Ok(Some(PackedFallbackLaunch {
        token_grid,
        packed_token_grid,
        participant_grid,
        participant_count_i32: i32::try_from(participant_grid)
            .map_err(|_| "packed causal fallback participant count exceeds i32".to_owned())?,
        binding_slot_bytes: binding_layout.slot_bytes,
        path: first.path,
    }))
}

pub(super) fn native_projection_extra_dispatches(
    shared: &SharedRegions,
    rows: u64,
) -> Result<u64, String> {
    [
        &shared.query_weight,
        &shared.key_weight,
        &shared.value_weight,
        &shared.output_weight,
    ]
    .into_iter()
    .try_fold(0_u64, |total, weight| {
        let extra = match weight {
            SharedProjectionWeight::Native(matrix) => {
                native_matrix::dispatch_count(weights::dispatches(&matrix.parts) as usize, rows)?
                    - 1
            }
            _ => 0,
        };
        total
            .checked_add(extra)
            .ok_or_else(|| "causal native projection dispatch count overflows".to_owned())
    })
}

pub(super) fn physical_dispatch_count(
    paths: impl IntoIterator<Item = CausalAttentionKernelPath>,
    output_gate: bool,
    post_attention_norm: bool,
    packed: bool,
    packed_work: Option<batch_decode::PackedDecodeWork>,
) -> u64 {
    let paths = paths.into_iter().collect::<Vec<_>>();
    if batch_decode::eligible(paths.iter().copied(), packed) {
        return 6
            + u64::from(post_attention_norm)
            + if packed_work.is_some_and(|work| work.prepare().is_some()) {
                1
            } else {
                paths.len() as u64
            }
            + 1
            + batch_decode::group_ranges(&paths)
                .map(|range| paths[range.start].attention_dispatch_count())
                .sum::<u64>()
            + if !output_gate {
                0
            } else if packed_work.is_some_and(|work| work.gate_tokens().is_some()) {
                1
            } else {
                paths.len() as u64
            };
    }
    let packed_fallback = packed
        && paths.len() > 1
        && paths.len() <= 65_535
        && paths
            .first()
            .is_some_and(|path| path.supports_packed_portable())
        && paths.iter().all(|path| Some(path) == paths.first());
    if packed_fallback {
        return (6 + u64::from(post_attention_norm))
            .saturating_add(2)
            .saturating_add(if !output_gate {
                0
            } else if paths[0] == CausalAttentionKernelPath::QsaDecode256 {
                1
            } else {
                paths.len() as u64
            });
    }
    sequence_local_dispatch_count(paths, output_gate, post_attention_norm, packed)
}

pub(super) fn sequence_local_dispatch_count(
    paths: impl IntoIterator<Item = CausalAttentionKernelPath>,
    output_gate: bool,
    post_attention_norm: bool,
    packed: bool,
) -> u64 {
    paths.into_iter().fold(
        if packed {
            6 + u64::from(post_attention_norm)
        } else {
            0
        },
        |total, path| {
            total.saturating_add(
                (if packed { 1 } else { 7 })
                    + path.attention_dispatch_count()
                    + u64::from(output_gate)
                    + u64::from(post_attention_norm && !packed),
            )
        },
    )
}

pub(super) fn validate_packed_token_ranges(
    ranges: impl IntoIterator<Item = (u64, u64)>,
    total_tokens: u64,
) -> Result<(), String> {
    let mut next_token = 0_u64;
    for (token_start, tokens) in ranges {
        if tokens == 0 || token_start != next_token {
            return Err(
                "packed causal attention token ranges are not one canonical dense span".to_owned(),
            );
        }
        next_token = next_token
            .checked_add(tokens)
            .ok_or_else(|| "packed causal attention token range overflows".to_owned())?;
    }
    if next_token != total_tokens {
        return Err("packed causal attention token ranges do not cover the work shape".to_owned());
    }
    Ok(())
}
