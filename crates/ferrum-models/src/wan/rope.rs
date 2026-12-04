//! Three-axis rotary frequencies in temporal, height, width token order.
use anyhow::{ensure, Result};
use ferrum_runtime::{HostMemoryAccount, HostMemoryClass, ManagedHostBytes};
use half::bf16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WanPatchGrid {
    pub frames: u32,
    pub height: u32,
    pub width: u32,
}
impl WanPatchGrid {
    pub fn rows(self) -> Result<u64> {
        ensure!(
            self.frames != 0 && self.height != 0 && self.width != 0,
            "empty Wan patch grid"
        );
        u64::from(self.frames)
            .checked_mul(u64::from(self.height))
            .and_then(|n| n.checked_mul(u64::from(self.width)))
            .ok_or_else(|| anyhow::anyhow!("Wan patch grid rows overflow"))
    }
    pub fn axis_table_rows(self) -> u32 {
        self.frames.max(self.height).max(self.width)
    }

    /// Stores each axis at its local coordinate. A token (t, y, x) selects
    /// pairs 0..22 from row t, 22..43 from row y, and 43..64 from row x.
    pub fn axis_frequencies(
        self,
        host: &HostMemoryAccount,
        time_offset: u32,
        width_offset: u32,
    ) -> Result<ManagedHostBytes> {
        self.rows()?;
        let bytes = usize::try_from(self.axis_table_rows())?
            .checked_mul(512)
            .ok_or_else(|| anyhow::anyhow!("Wan axial rotary table size overflow"))?;
        let mut out = host.allocate_zeroed(HostMemoryClass::InputPreprocess, bytes)?;
        let temporal = angular_frequencies::<22>();
        let spatial = angular_frequencies::<21>();
        for (i, row) in out.as_mut().chunks_exact_mut(512).enumerate() {
            let coordinate = i as u64;
            let (time, rest) = row.split_at_mut(22 * 8);
            let (height, width) = rest.split_at_mut(21 * 8);
            if i < self.frames as usize {
                encode_axis(time, coordinate + u64::from(time_offset), &temporal);
            }
            if i < self.height as usize {
                encode_axis(height, coordinate, &spatial);
            }
            if i < self.width as usize {
                encode_axis(width, coordinate + u64::from(width_offset), &spatial);
            }
        }
        Ok(out.freeze())
    }

    /// Compact cosine/sine pairs for Comfy's [44,42,42] head dimensions,
    /// theta=10000. The upstream coordinate tensor uses the model's BF16 dtype.
    pub fn frequencies(
        self,
        host: &HostMemoryAccount,
        time_offset: u32,
        width_offset: u32,
    ) -> Result<ManagedHostBytes> {
        let rows = usize::try_from(self.rows()?)?;
        const T: usize = 22 * 8;
        const Y: usize = 21 * 8;
        const ROW: usize = T + Y + 21 * 8;
        let bytes = rows
            .checked_mul(ROW)
            .ok_or_else(|| anyhow::anyhow!("Wan rotary table size overflow"))?;
        let mut out = host.allocate_zeroed(HostMemoryClass::InputPreprocess, bytes)?;
        let line_bytes = self.width as usize * ROW;
        let plane_bytes = self.height as usize * line_bytes;
        let (first_plane, later_planes) = out.as_mut().split_at_mut(plane_bytes);
        let (first_line, later_lines) = first_plane.split_at_mut(line_bytes);
        let time_omega = angular_frequencies::<22>();
        let spatial_omega = angular_frequencies::<21>();
        let mut time = [0; T];
        let mut height = [0; Y];
        encode_axis(&mut time, u64::from(time_offset), &time_omega);
        encode_axis(&mut height, 0, &spatial_omega);
        for (x, row) in first_line.chunks_exact_mut(ROW).enumerate() {
            row[..T].copy_from_slice(&time);
            row[T..T + Y].copy_from_slice(&height);
            encode_axis(
                &mut row[T + Y..],
                x as u64 + u64::from(width_offset),
                &spatial_omega,
            );
        }
        // The first line contains every encoded X coordinate. Later lines
        // add their Y coordinate in the final, already charged allocation.
        for (y, line) in later_lines.chunks_exact_mut(line_bytes).enumerate() {
            encode_axis(&mut height, y as u64 + 1, &spatial_omega);
            for (dst, src) in line.chunks_exact_mut(ROW).zip(first_line.chunks_exact(ROW)) {
                dst[..T].copy_from_slice(&time);
                dst[T..T + Y].copy_from_slice(&height);
                dst[T + Y..].copy_from_slice(&src[T + Y..]);
            }
        }
        // Every frame has the spatial coordinates of the first plane.
        for (t, plane) in later_planes.chunks_exact_mut(plane_bytes).enumerate() {
            encode_axis(
                &mut time,
                u64::from(time_offset) + t as u64 + 1,
                &time_omega,
            );
            for (dst, src) in plane
                .chunks_exact_mut(ROW)
                .zip(first_plane.chunks_exact(ROW))
            {
                dst[..T].copy_from_slice(&time);
                dst[T..].copy_from_slice(&src[T..]);
            }
        }
        Ok(out.freeze())
    }
}

fn angular_frequencies<const N: usize>() -> [f64; N] {
    std::array::from_fn(|k| 1.0 / 10_000f64.powf(k as f64 / N as f64))
}

fn encode_axis(out: &mut [u8], coordinate: u64, omega: &[f64]) {
    let position = f64::from(bf16::from_f32(coordinate as f32).to_f32());
    for (pair, &omega) in out.chunks_exact_mut(8).zip(omega) {
        let (s, c) = (position * omega).sin_cos();
        pair[..4].copy_from_slice(&(c as f32).to_le_bytes());
        pair[4..].copy_from_slice(&(s as f32).to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrum_runtime::{HostMemoryClassLimits, HostMemoryLimits};

    #[test]
    fn axis_table_addresses_match_the_entire_dense_table() {
        for (t, y, x, t_offset, x_offset) in [
            (10, 36, 64, 0, 0),
            (9, 36, 64, 1, 64),
            (22, 52, 30, 1, 30),
            (5, 3, 2, 255, u32::MAX),
            (1, 1, 1, 0, 0),
        ] {
            let grid = WanPatchGrid {
                frames: t,
                height: y,
                width: x,
            };
            let bytes = (grid.rows().unwrap() as usize + grid.axis_table_rows() as usize) * 512;
            let host = HostMemoryAccount::new(
                HostMemoryLimits::new(
                    bytes,
                    HostMemoryClassLimits {
                        input_preprocess_bytes: bytes,
                        transfer_staging_bytes: 0,
                        output_bytes: 0,
                        weight_backing_bytes: 0,
                    },
                )
                .unwrap(),
            );
            let dense = grid.frequencies(&host, t_offset, x_offset).unwrap();
            let packed = grid.axis_frequencies(&host, t_offset, x_offset).unwrap();
            for (token, row) in dense.bytes().chunks_exact(512).enumerate() {
                let plane = y as usize * x as usize;
                for (coordinate, start, end) in [
                    (token / plane, 0, 22 * 8),
                    (token / x as usize % y as usize, 22 * 8, 43 * 8),
                    (token % x as usize, 43 * 8, 512),
                ] {
                    let base = coordinate * 512;
                    assert_eq!(&row[start..end], &packed.bytes()[base + start..base + end]);
                }
            }
            drop((dense, packed));
            assert_eq!(host.usage().unwrap().committed_bytes(), 0);
        }
    }

    #[test]
    fn repeated_axes_preserve_scalar_pairs_and_rounded_offsets() {
        for (frames, height, width, time_offset, width_offset) in [
            (1, 1, 1, 0, 0),
            (3, 2, 5, 255, 259),
            (2, 1, 2, u32::MAX, u32::MAX),
        ] {
            let grid = WanPatchGrid {
                frames,
                height,
                width,
            };
            let bytes = grid.rows().unwrap() as usize * 512;
            let host = HostMemoryAccount::new(
                HostMemoryLimits::new(
                    bytes,
                    HostMemoryClassLimits {
                        input_preprocess_bytes: bytes,
                        transfer_staging_bytes: 0,
                        output_bytes: 0,
                        weight_backing_bytes: 0,
                    },
                )
                .unwrap(),
            );
            let out = grid.frequencies(&host, time_offset, width_offset).unwrap();
            let mut pairs = out.bytes().chunks_exact(8);
            for t in 0..frames {
                for y in 0..height {
                    for x in 0..width {
                        for (coordinate, n) in [
                            (u64::from(time_offset) + u64::from(t), 22),
                            (u64::from(y), 21),
                            (u64::from(width_offset) + u64::from(x), 21),
                        ] {
                            let pos = f64::from(bf16::from_f32(coordinate as f32).to_f32());
                            for k in 0..n {
                                let w = 1.0 / 10_000f64.powf(f64::from(k) / f64::from(n));
                                let (s, c) = (pos * w).sin_cos();
                                let p = pairs.next().unwrap();
                                assert_eq!(p[..4], (c as f32).to_le_bytes());
                                assert_eq!(p[4..], (s as f32).to_le_bytes());
                            }
                        }
                    }
                }
            }
            assert!(pairs.next().is_none());
        }
    }
}
