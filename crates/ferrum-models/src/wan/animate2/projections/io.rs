use super::*;
use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};

/// Borrow the admitted little-endian BF16 backing without an untracked activation copy.
pub fn bf16_values(bytes: &ManagedHostBytes) -> Result<&[bf16], VNextError> {
    if cfg!(target_endian = "big") {
        return Err(invalid(
            "Wan CUDA BF16 storage requires a little-endian host",
        ));
    }
    let bits: &[u16] = bytemuck::try_cast_slice(bytes.bytes())
        .map_err(|e| invalid(format!("invalid BF16 backing: {e:?}")))?;
    Ok(bits.reinterpret_cast())
}

/// Borrow encoded model values for a window's content identity on the host.
pub fn bf16_bytes(values: &[bf16]) -> &[u8] {
    bytemuck::cast_slice(values.reinterpret_cast())
}
fn port(
    id: &str,
    dims: Vec<u64>,
    ty: ElementType,
    bytes: ManagedHostBytes,
) -> Result<ManagedHostTensor, VNextError> {
    let id = ProgramValueId::new(id)?;
    let spec = ResolvedTensorSpec::new(dims, ty, ResolvedTensorLayout::Contiguous)?;
    if bytes.class() == HostMemoryClass::Output {
        ManagedHostTensor::from_retained_output(id, spec, bytes)
    } else {
        ManagedHostTensor::new(id, spec, bytes)
    }
}
/// Input to the float32 Conv3d has already been rounded to model dtype.
/// Unlike the final velocity head, Conv3d flattens input channels *before* patch pixels.
pub fn patch_input(
    grid: WanPatchGrid,
    host: &HostMemoryAccount,
    source: &[bf16],
) -> Result<ManagedHostTensor, VNextError> {
    let rows = grid.rows().map_err(invalid)?;
    let count = usize::try_from(
        rows.checked_mul(144)
            .ok_or_else(|| invalid("patch size overflow"))?,
    )
    .map_err(invalid)?;
    if source.len() != count {
        return Err(invalid("expected 36 NCTHW channels for this grid"));
    }
    let nbytes = count
        .checked_mul(4)
        .ok_or_else(|| invalid("patch bytes overflow"))?;
    let mut data = host
        .allocate_zeroed(HostMemoryClass::InputPreprocess, nbytes)
        .map_err(invalid)?;
    let mut dest = data.as_mut().chunks_exact_mut(4);
    let [frames, gh, gw] = [grid.frames, grid.height, grid.width].map(|n| n as usize);
    for t in 0..frames {
        for y in 0..gh {
            for x in 0..gw {
                for c in 0..36 {
                    for dy in 0..2 {
                        let base = (((c * frames + t) * 2 * gh + y * 2 + dy) * 2 * gw) + x * 2;
                        for value in &source[base..base + 2] {
                            dest.next()
                                .expect("checked patch rows")
                                .copy_from_slice(&value.to_f32().to_le_bytes());
                        }
                    }
                }
            }
        }
    }
    port(PATCHES, vec![rows, 144], ElementType::F32, data.freeze())
}
/// The pose branch always supplies 1; the generation branch supplies its model timestep.
pub fn timestep_input(host: &HostMemoryAccount, t: f32) -> Result<ManagedHostTensor, VNextError> {
    if !t.is_finite() {
        return Err(invalid("nonfinite model timestep"));
    }
    let mut data = host
        .allocate_zeroed(HostMemoryClass::InputPreprocess, 512)
        .map_err(invalid)?;
    let (cosines, sines) = data.as_mut().split_at_mut(256);
    for (i, (c, s)) in cosines
        .chunks_exact_mut(2)
        .zip(sines.chunks_exact_mut(2))
        .enumerate()
    {
        let phase = t * 10_000f32.powf(-(i as f32) / 128.);
        let (sin, cos) = phase.sin_cos();
        c.copy_from_slice(&bf16::from_f32(cos).to_le_bytes());
        s.copy_from_slice(&bf16::from_f32(sin).to_le_bytes());
    }
    port(TIMESTEP, vec![1, 256], ElementType::Bf16, data.freeze())
}
/// Materialize just the two compact AdaLN modulation vectors before the
/// selected Core plan broadcasts them. Frozen Wan uses BF16 additions here.
pub fn head_inputs(
    grid: WanPatchGrid,
    checkpoint: &WanAnimate2Checkpoint,
    host: &HostMemoryAccount,
    hidden: ManagedHostBytes,
    time: &[bf16],
) -> Result<Vec<ManagedHostTensor>, VNextError> {
    if !host.owns(&hidden) {
        return Err(invalid("invalid hidden owner"));
    }
    let rows = grid.rows().map_err(invalid)?;
    let mut ports = vec![port(
        HEAD_INPUT,
        vec![rows, WIDTH],
        ElementType::Bf16,
        hidden,
    )?];
    ports.extend(head_modulation_inputs(grid, checkpoint, host, time)?);
    Ok(ports)
}

pub fn head_modulation_inputs(
    grid: WanPatchGrid,
    checkpoint: &WanAnimate2Checkpoint,
    host: &HostMemoryAccount,
    time: &[bf16],
) -> Result<Vec<ManagedHostTensor>, VNextError> {
    if time.len() != WIDTH as usize {
        return Err(invalid("invalid head time embedding"));
    }
    let rows = grid.rows().map_err(invalid)?;
    let raw = checkpoint
        .weight_source()
        .archive()
        .tensor("head.modulation")
        .map_err(invalid)?;
    let mut ports = Vec::new();
    let full_precision = use_fp32_modulation(rows);
    let ty = if full_precision {
        ElementType::F32
    } else {
        ElementType::Bf16
    };
    let element_bytes = if full_precision { 4 } else { 2 };
    let ids: &[_] = if full_precision {
        &[HEAD_SHIFT, HEAD_FACTOR]
    } else {
        &[HEAD_SHIFT, HEAD_FACTOR, UNIT_GAMMA, ZERO_BETA]
    };
    for &id in ids {
        let mut data = host
            .allocate_zeroed(
                HostMemoryClass::InputPreprocess,
                WIDTH as usize * element_bytes,
            )
            .map_err(invalid)?;
        for (j, (chunk, t)) in data
            .as_mut()
            .chunks_exact_mut(element_bytes)
            .zip(time)
            .enumerate()
        {
            let value = match id {
                UNIT_GAMMA => 1.0,
                ZERO_BETA => 0.0,
                _ => {
                    let scale = id == HEAD_FACTOR;
                    let index = usize::from(scale) * WIDTH as usize + j;
                    let pair = &raw.bytes()[index * 2..index * 2 + 2];
                    let learned = bf16::from_le_bytes([pair[0], pair[1]]);
                    let modulation = bf16::from_f32(learned.to_f32() + t.to_f32()).to_f32();
                    if scale {
                        1.0 + modulation
                    } else {
                        modulation
                    }
                }
            };
            if full_precision {
                chunk.copy_from_slice(&value.to_le_bytes());
            } else {
                chunk.copy_from_slice(&bf16::from_f32(value).to_le_bytes());
            }
        }
        let dims = if !full_precision && matches!(id, HEAD_SHIFT | HEAD_FACTOR) {
            vec![1, WIDTH]
        } else {
            vec![WIDTH]
        };
        ports.push(port(id, dims, ty, data.freeze())?);
    }
    Ok(ports)
}
/// Unpatch the head's [T, H/2, W/2, 2, 2, 16] rows to one NCTHW velocity.
pub fn unpack_velocity(
    grid: WanPatchGrid,
    rows: &[bf16],
    dst: &mut [f32],
) -> Result<(), VNextError> {
    let expected = grid
        .rows()
        .map_err(invalid)?
        .checked_mul(64)
        .ok_or_else(|| invalid("head output overflow"))?;
    if u64::try_from(rows.len()).map_err(invalid)? != expected || rows.len() != dst.len() {
        return Err(invalid("incorrect velocity extent"));
    }
    let [frames, gh, gw] = [grid.frames, grid.height, grid.width].map(|n| n as usize);
    for (token, patch) in rows.chunks_exact(64).enumerate() {
        let x = token % gw;
        let y = token / gw % gh;
        let t = token / (gh * gw);
        for dy in 0..2 {
            for dx in 0..2 {
                for c in 0..16 {
                    dst[((c * frames + t) * 2 * gh + 2 * y + dy) * 2 * gw + 2 * x + dx] =
                        patch[(dy * 2 + dx) * 16 + c].to_f32();
                }
            }
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn head_uses_pixel_then_channel_order_and_preserves_frame_axis() {
        let g = WanPatchGrid {
            frames: 2,
            height: 2,
            width: 3,
        };
        let count = g.rows().unwrap() as usize * 64;
        let x: Vec<_> = (0..count).map(|v| bf16::from_f32(v as f32)).collect();
        let mut out = vec![0.; count];
        unpack_velocity(g, &x, &mut out).unwrap();
        assert_eq!(out[0], 0.);
        assert_eq!(out[1], 16.);
        assert_eq!(out[2], 64.);
        assert_eq!(out[6], 32.);
        assert_eq!(out[24], x[6 * 64].to_f32());
        assert_eq!(out[48], 1.);
        assert!(unpack_velocity(g, &x, &mut out[1..]).is_err());
    }
    #[test]
    fn head_normalization_matches_the_frozen_size_transition() {
        let first_wide = (16u64 * 1024 * 1024).div_ceil(WIDTH) as u32;
        for (rows, expected) in [
            (first_wide - 1, AFFINE_LAYER_NORM_BF16_OPERATION_ID),
            (first_wide, LAYER_NORM_F32_OPERATION_ID),
        ] {
            let grid = WanPatchGrid {
                frames: 1,
                height: 1,
                width: rows,
            };
            let (family, _) = (WanProjection::Head { grid }).prepare().unwrap();
            let program = family.program();
            let node = program.blocks()[0]
                .nodes
                .iter()
                .find(|node| node.id.as_str() == "node.wan.projections.head_norm")
                .unwrap();
            assert_eq!(node.operation_id.as_str(), expected);
            let (device, options) = (WanProjection::HeadFromState { grid }).prepare().unwrap();
            let device = device.program();
            assert_eq!(device.blocks(), program.blocks());
            assert_eq!(device.weights(), program.weights());
            assert_eq!(device.outputs(), program.outputs());
            let [state] = device.states() else {
                panic!("expected hidden row state")
            };
            assert_eq!(state.value_id.as_str(), HEAD_INPUT);
            assert!(!device.inputs().contains(&state.value_id));
            assert_eq!(state.tensor, program.input_tensor_specs()[&state.value_id]);
            assert_eq!(state.tensor, options.tensor_specs()[&state.value_id]);
        }
    }
    #[test]
    fn every_projection_stage_prepares_its_full_ports() {
        for c in [
            WanProjection::Patch {
                grid: WanPatchGrid {
                    frames: 3,
                    height: 6,
                    width: 8,
                },
            },
            WanProjection::Head {
                grid: WanPatchGrid {
                    frames: 3,
                    height: 6,
                    width: 8,
                },
            },
            WanProjection::Timestep,
            WanProjection::Context { text_rows: 512 },
        ] {
            let (family, _) = c.prepare().unwrap();
            assert!(!family.program().outputs().is_empty());
        }
    }
}
