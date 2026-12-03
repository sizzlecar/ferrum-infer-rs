//! Measure a full CPU INT8 pose-cache window with per-port or window-wide page
//! registration. The GPU holds one packed layer and a table of distinct markers.
#[cfg(all(feature = "cuda", target_os = "linux"))]
#[path = "qualify_pose_archive_slab/gpu.rs"]
mod gpu;

#[cfg(any(all(feature = "cuda", target_os = "linux"), test))]
#[derive(Clone, Copy)]
struct Geometry {
    rows: usize,
    width: usize,
    layers: usize,
    codes: usize,
    scales: usize,
    scale_offset: usize,
    stride: usize,
    slab: usize,
    payload: usize,
}

#[cfg(any(all(feature = "cuda", target_os = "linux"), test))]
impl Geometry {
    fn new(rows: usize, width: usize, layers: usize, page: usize) -> Result<Self, &'static str> {
        if rows == 0
            || width == 0
            || layers == 0
            || layers > u32::MAX as usize
            || !page.is_power_of_two()
        {
            return Err("invalid row, width, layer count or registration page size");
        }
        let codes = rows.checked_mul(width).ok_or("code size overflow")?;
        let scales = rows.checked_mul(4).ok_or("scale size overflow")?;
        if codes < 4 {
            return Err("codes do not fit the per-layer marker");
        }
        let align = |n: usize| {
            n.checked_add(page - 1)
                .map(|x| x & !(page - 1))
                .ok_or("alignment overflow")
        };
        let scale_offset = align(codes)?;
        let stride = scale_offset
            .checked_add(align(scales)?)
            .ok_or("stride overflow")?;
        let slab = stride.checked_mul(layers).ok_or("window size overflow")?;
        let payload = codes
            .checked_add(scales)
            .and_then(|n| n.checked_mul(layers))
            .ok_or("payload overflow")?;
        Ok(Self {
            rows,
            width,
            layers,
            codes,
            scales,
            scale_offset,
            stride,
            slab,
            payload,
        })
    }
    fn marker(self, layer: usize) -> [u32; 2] {
        [
            0x9e37_79b9u32.wrapping_mul(layer as u32 + 1),
            ((layer + 1) as f32 * 0.125).to_bits(),
        ]
    }
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    gpu::run()
}

#[cfg(not(all(feature = "cuda", target_os = "linux")))]
fn main() {
    eprintln!("qualify_pose_archive_slab requires the cuda feature on Linux");
}

#[cfg(test)]
#[test]
fn ports_are_disjoint_and_every_layer_fits_the_window() {
    let g = Geometry::new(7, 19, 3, 64).unwrap();
    assert_eq!(
        (g.rows, g.width, g.layers, g.codes, g.scales),
        (7, 19, 3, 133, 28)
    );
    assert_eq!(
        (g.scale_offset, g.stride, g.slab, g.payload),
        (192, 256, 768, 483)
    );
    assert_ne!(g.marker(0), g.marker(1));
    assert!(Geometry::new(usize::MAX, 2, 40, 4096).is_err());
}
